/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box GPU reactor unit & fault-injection tests covering:
//   1. WorkerCudaContextCache & WorkerEventPool (host-only 0-CUDA, grouped, 64-direct + >=64
//      slot-owned uncached, callback-dirty re-verify, driver-dead teardown)
//   2. gpu_staging_planner (O_DIRECT align/fallback, fixed buffers, H2D segments, pinned check)
//   3. DMA safety under non-fatal H2D launch / EventRecord / EventQuery errors (StreamQuery drain)
//   4. Fatal context/driver death immediate safe settle + fatal-report priority over EIO / code 4
//   5. Independent copy polling with disk _inflight == 0, staging backpressure yield, T1 fatal
//      ring exit drain while COPYING, null observer 0-pool usage, and combined stop+shutdown cancel

#include <liburing.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/gpu_staging_planner.hpp"
#include "experimental/io_uring/host_staging.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/worker_cuda_context.hpp"
#include "experimental/local_file.hpp"
#include "experimental/request.hpp"
#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

namespace {

std::atomic<int> g_wrap_submit_wait_timeout_err{0};
std::atomic<std::size_t> g_wrap_submit_wait_timeout_calls{0};

}  // namespace

extern "C" {
int __real_io_uring_submit_and_wait_timeout(struct io_uring* ring,
                                            struct io_uring_cqe** cqe_ptr,
                                            unsigned wait_nr,
                                            struct __kernel_timespec* ts,
                                            sigset_t* sigmask);

int __wrap_io_uring_submit_and_wait_timeout(struct io_uring* ring,
                                            struct io_uring_cqe** cqe_ptr,
                                            unsigned wait_nr,
                                            struct __kernel_timespec* ts,
                                            sigset_t* sigmask)
{
  g_wrap_submit_wait_timeout_calls.fetch_add(1, std::memory_order_relaxed);
  if (int const err = g_wrap_submit_wait_timeout_err.exchange(0, std::memory_order_acq_rel);
      err != 0) {
    return -err;
  }
  return __real_io_uring_submit_and_wait_timeout(ring, cqe_ptr, wait_nr, ts, sigmask);
}
}

namespace {

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

using kvikio::test::AlignedBuffer;
using kvikio::test::copy_device_elsewhere;
using kvikio::test::ExternalStagingSlab;
using kvikio::test::extract_cuda_error;
using kvikio::test::fill_device_sync;
using kvikio::test::has_cuda_gpu;
using kvikio::test::holds_pattern;
using kvikio::test::PatternFile;
using kvikio::test::ScopedCudaFault;
using kvikio::test::ScopedDeviceBuffer;
using kvikio::test::ScopedMemcpyBatchAsyncFault;
using kvikio::test::ScopedPinnedBuffer;
using kvikio::test::ScopedPrimaryContext;
using kvikio::test::ScopedStream;
using kvikio::test::StreamGate;
using kvikio::test::wait_until;

/// Compact white-box request harness driving `IoUringReactor::enqueue()` directly.
struct DirectRun : kd::RequestCore, kd::SliceObserver {
  std::mutex mutex;
  std::condition_variable cv;
  bool done{false};
  std::atomic<std::size_t> terminal_count{0};
  std::atomic<std::size_t>* order_seq{nullptr};
  std::atomic<std::size_t> finish_order{0};
  std::size_t completed_bytes{0};
  std::exception_ptr error;
  bool stopped{false};
  std::vector<kx::ReadyChunk> ready;
  kd::RequestNode node{};
  bool pass_observer{true};

  void resolved(std::exception_ptr e, bool was_stopped) noexcept override
  {
    if (order_seq != nullptr) {
      finish_order.store(order_seq->fetch_add(1, std::memory_order_acq_rel) + 1U,
                         std::memory_order_release);
    }
    terminal_count.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard lock(mutex);
    if (was_stopped) {
      stopped = true;
    } else if (e != nullptr) {
      error = std::move(e);
    } else {
      completed_bytes = bytes_requested();
    }
    done = true;
    cv.notify_all();
  }

  void on_slice_progress(std::size_t slice_index,
                         kx::ReadSlice const& slice,
                         kx::ByteRange,
                         kd::ChunkRange chunks,
                         bool success) noexcept override
  {
    if (!success) { return; }
    std::lock_guard lock(mutex);
    if (slice.host_chunks.empty()) {
      ready.push_back(kx::ReadyChunk{
        slice_index, slice.id, slice.range, kx::MemoryKind::HOST, slice.host_buffer});
    } else {
      for (std::size_t i = 0; i < chunks.count; ++i) {
        auto const& c = slice.host_chunks[chunks.begin + i];
        ready.push_back(kx::ReadyChunk{slice_index, c.id, c.range, kx::MemoryKind::HOST, c.data});
      }
    }
  }

  void on_ready_batch(std::span<kx::ReadyChunk const> batch) noexcept override
  {
    std::lock_guard lock(mutex);
    ready.insert(ready.end(), batch.begin(), batch.end());
  }

  void submit_to(kd::IoUringReactor& reactor,
                 kd::LocalFile const& file,
                 std::span<kx::ReadSlice const> slices,
                 CUstream stream,
                 int device_id       = 0,
                 kx::IoPriority prio = kx::IoPriority::HIGH)
  {
    std::size_t total     = 0;
    std::size_t non_empty = 0;
    for (auto const& s : slices) {
      total += s.range.size;
      if (s.range.size != 0) { ++non_empty; }
    }
    reset_core(total, 1);
    node.init(*this,
              file,
              pass_observer ? this : nullptr,
              slices.data(),
              0,
              slices.size(),
              total,
              non_empty,
              prio,
              device_id,
              stream);
    reactor.enqueue(&node);
  }

  void reset_for_unit(std::size_t total, std::size_t initial_tasks) noexcept
  {
    reset_core(total, initial_tasks);
  }

  [[nodiscard]] bool wait(std::chrono::milliseconds timeout = std::chrono::seconds{5})
  {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, timeout, [this] { return done; });
  }

  [[nodiscard]] std::size_t count_ready(kx::MemoryKind kind)
  {
    std::lock_guard lock(mutex);
    return static_cast<std::size_t>(std::count_if(
      ready.begin(), ready.end(), [kind](auto const& c) { return c.memory_kind == kind; }));
  }
};

/// RAII helper redirecting synthetic GPU ordinal 64 to real GPU 0 to exercise the uncached
/// `slot_owned` primary-context path on single-GPU hosts.
struct ScopedDeviceGetRedirect {
  kvikio::cudaAPI& api;
  decltype(kvikio::cudaAPI::DeviceGet) saved;
  static inline decltype(kvikio::cudaAPI::DeviceGet) s_real{nullptr};
  explicit ScopedDeviceGetRedirect(kvikio::cudaAPI& a) : api{a}, saved{a.DeviceGet}
  {
    s_real = saved;
    api.DeviceGet =
      +[](CUdevice* d, int ordinal) -> CUresult { return s_real(d, ordinal == 64 ? 0 : ordinal); };
  }
  ~ScopedDeviceGetRedirect() { api.DeviceGet = saved; }
};

class IoUringGpuReactorTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  }
};

}  // namespace

// -------------------------------------------------------------------------------------------------
// 1. WorkerCudaContextCache & WorkerEventPool

TEST_F(IoUringGpuReactorTest, worker_cuda_context_cache_modes_overflow_and_driver_dead)
{
  // Host-only cache (`enable_cache == false`) makes 0 CUDA calls on teardown.
  {
    ScopedCudaFault<&kvikio::cudaAPI::Init> init_cnt;
    ScopedCudaFault<&kvikio::cudaAPI::CtxSetCurrent> set_cnt;
    kd::WorkerCudaContextCache host_only{-1, /*enable_cache=*/false};
    EXPECT_EQ(host_only.cached_count(), 0U);
    host_only.release_all();
    EXPECT_EQ(init_cnt.script.total_calls.load(), 0U);
    EXPECT_EQ(set_cnt.script.total_calls.load(), 0U);
  }

  // Grouped worker caches its own device (0 hot-path CtxSetCurrent when bound & clean),
  // re-verifies via CtxGetCurrent after mark_user_callback_ran(), and releases cleanly.
  {
    kd::WorkerCudaContextCache grouped{/*grouped_device_id=*/0, /*enable_cache=*/true};
    auto const b1 = grouped.bind_primary(0);
    ASSERT_EQ(b1.rc, CUDA_SUCCESS);
    EXPECT_FALSE(b1.slot_owned);
    EXPECT_EQ(grouped.cached_count(), 1U);

    ScopedCudaFault<&kvikio::cudaAPI::CtxGetCurrent> get_cnt;
    ScopedCudaFault<&kvikio::cudaAPI::CtxSetCurrent> set_cnt;
    auto const b2 = grouped.bind_context(b1.ctx, 0);
    EXPECT_EQ(b2.rc, CUDA_SUCCESS);
    EXPECT_FALSE(b2.freshly_bound);
    EXPECT_EQ(get_cnt.script.total_calls.load(), 0U);
    EXPECT_EQ(set_cnt.script.total_calls.load(), 0U);

    grouped.mark_user_callback_ran();
    auto const b3 = grouped.bind_context(b1.ctx, 0);
    EXPECT_EQ(b3.rc, CUDA_SUCCESS);
    EXPECT_TRUE(b3.freshly_bound);
    EXPECT_EQ(get_cnt.script.total_calls.load(), 1U);
    EXPECT_EQ(set_cnt.script.total_calls.load(), 0U);

    // Driver-dead during bind clears cache without calling DevicePrimaryCtxRelease.
    ScopedCudaFault<&kvikio::cudaAPI::DevicePrimaryCtxRelease> rel_cnt;
    set_cnt.script.set_error(CUDA_ERROR_DEINITIALIZED, /*max_failures=*/1);
    auto const dead = grouped.bind_context(reinterpret_cast<CUcontext>(0x1234), 0);
    EXPECT_EQ(dead.rc, CUDA_ERROR_DEINITIALIZED);
    EXPECT_TRUE(dead.driver_dead);
    EXPECT_EQ(grouped.cached_count(), 0U);
    set_cnt.script.clear();
    grouped.release_all();
    EXPECT_EQ(rel_cnt.script.total_calls.load(), 0U);

    // Release the real primary ref we bypassed when simulating driver-dead.
    CUdevice dev{0};
    ASSERT_EQ(kvikio::cudaAPI::instance().DeviceGet(&dev, 0), CUDA_SUCCESS);
    (void)kvikio::cudaAPI::instance().DevicePrimaryCtxRelease(dev);
    (void)kvikio::cudaAPI::instance().CtxSetCurrent(nullptr);
  }

  // Ungrouped cache: ordinal >= 64 bypasses direct-indexed table via slot_owned retain/release.
  {
    ScopedPrimaryContext primary{0};
    auto& cuda = kvikio::cudaAPI::instance();
    CUdevice dev0{0};
    ASSERT_EQ(cuda.DeviceGet(&dev0, 0), CUDA_SUCCESS);

    kd::WorkerCudaContextCache ungrouped{-1, /*enable_cache=*/true};
    EXPECT_EQ(ungrouped.acquire_primary(-1).rc, CUDA_ERROR_INVALID_DEVICE);
    auto const acq0 = ungrouped.acquire_primary(0);
    ASSERT_EQ(acq0.rc, CUDA_SUCCESS);
    EXPECT_FALSE(acq0.slot_owned);
    EXPECT_EQ(ungrouped.cached_count(), 1U);

    auto const acq64 = [&] {
      ScopedDeviceGetRedirect redirect{cuda};
      return ungrouped.acquire_primary(64);
    }();
    ASSERT_EQ(acq64.rc, CUDA_SUCCESS);
    EXPECT_TRUE(acq64.slot_owned);
    EXPECT_EQ(ungrouped.cached_count(), 1U);  // Did not grow direct cache.
    EXPECT_EQ(ungrouped.release_slot_primary(acq64.ctx, acq64.device), CUDA_SUCCESS);
    ungrouped.release_all();
  }
}

TEST_F(IoUringGpuReactorTest, worker_event_pool_reuse_cap_and_teardown)
{
  kd::WorkerCudaContextCache ctx_cache{0, /*enable_cache=*/true};
  ASSERT_EQ(ctx_cache.bind_primary(0).rc, CUDA_SUCCESS);

  kd::WorkerEventPool pool{1};
  CUevent e1{nullptr};
  CUevent e2{nullptr};
  ASSERT_EQ(pool.acquire(0, e1), CUDA_SUCCESS);
  ASSERT_NE(e1, nullptr);
  pool.release(0, e1);

  // Reuse pooled event with 0 EventCreate calls.
  {
    ScopedCudaFault<&kvikio::cudaAPI::EventCreate> create_cnt;
    ASSERT_EQ(pool.acquire(0, e2), CUDA_SUCCESS);
    EXPECT_EQ(e2, e1);
    EXPECT_EQ(create_cnt.script.total_calls.load(), 0U);
  }
  pool.release(0, e2);

  // destroy_all destroys pooled event cleanly.
  {
    ScopedCudaFault<&kvikio::cudaAPI::EventDestroy> destroy_cnt;
    pool.destroy_all(ctx_cache);
    EXPECT_EQ(destroy_cnt.script.total_calls.load(), 1U);
  }
  ctx_cache.release_all();
}

// -------------------------------------------------------------------------------------------------
// 2. gpu_staging_planner

TEST_F(IoUringGpuReactorTest, gpu_staging_planner_segments_and_endpoint_pinned_check)
{
  ScopedPrimaryContext primary{0};
  auto& cuda = kvikio::cudaAPI::instance();

  constexpr std::size_t blk = 64UL << 10;
  PatternFile file{2 * blk};
  auto const lf = kd::LocalFile::open_read(file.path(), /*use_direct_io=*/true);
  ExternalStagingSlab slab{2, blk};
  std::vector<int> free_blocks{1, 0};
  kd::StagingPoolView pool{slab.blocks, blk, 64, /*use_direct_io=*/true, &free_blocks};

  ScopedDeviceBuffer dev{blk};
  std::array<kx::ReadSlice, 1> const slices{
    kx::ReadSlice{{137, 20'000}, nullptr, {}, dev.data(), 7}};

  DirectRun run;
  run.node.init(run, *lf, &run, slices.data(), 0, 1, 20'000, 1, kx::IoPriority::HIGH, 0, nullptr);
  kd::IoUringOp op;
  kd::GpuSlotState gpu;
  auto const step = kd::plan_staged_device_op(run.node, op, gpu, pool, 20'000);
  EXPECT_EQ(step.bytes, 20'000U);
  EXPECT_TRUE(step.finished_slice);
  EXPECT_TRUE(gpu.needs_h2d);
  EXPECT_TRUE(gpu.is_staged());
  EXPECT_EQ(gpu.device_copy_range, (kx::ByteRange{137, 20'000}));

  std::vector<void*> dsts;
  std::vector<void const*> srcs;
  std::vector<std::size_t> sizes;
  kd::build_h2d_segments(op, gpu, dsts, srcs, sizes);
  ASSERT_EQ(dsts.size(), 1U);
  EXPECT_EQ(dsts[0], dev.data());
  EXPECT_EQ(sizes[0], 20'000U);
  EXPECT_EQ(kd::check_h2d_srcs_pinned(cuda, srcs, sizes), CUDA_SUCCESS);

  // Pageable host source rejected with CUDA_ERROR_INVALID_VALUE.
  AlignedBuffer pageable{4096};
  std::array<void const*, 1> const bad_srcs{pageable.data()};
  std::array<std::size_t, 1> const bad_sizes{4096};
  EXPECT_EQ(kd::check_h2d_srcs_pinned(cuda, bad_srcs, bad_sizes), CUDA_ERROR_INVALID_VALUE);

  gpu.staging_block_indices.clear();
  gpu.reset();
}

// -------------------------------------------------------------------------------------------------
// 3. DMA safety under non-fatal H2D launch / EventRecord / EventQuery errors

TEST_F(IoUringGpuReactorTest,
       nonfatal_launch_record_and_event_query_errors_drain_stream_before_free)
{
  ScopedPrimaryContext primary{0};

  constexpr std::size_t blk = 64UL << 10;
  PatternFile file{blk};
  auto const lf = kd::LocalFile::open_read(file.path(), /*use_direct_io=*/true);
  ExternalStagingSlab slab{2, blk};

  ScopedDeviceBuffer dev{blk};
  ScopedPinnedBuffer pinned{blk, 0xEE};

  // Helper RAII guard that releases any StreamGate and stops the reactor BEFORE buffers/faults/run
  // unwind even on ASSERT_* failure.
  struct GateGuard {
    StreamGate& gate;
    ~GateGuard() { gate.release(); }
  };

  auto make_reactor_cfg = [&] {
    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.staging_blocks      = slab.blocks;
    cfg.staging_block_bytes = blk;
    return cfg;
  };

  // (a) Non-fatal MemcpyBatchAsync / MemcpyAsync failure AFTER real launch behind StreamGate:
  //     slot MUST NOT settle until StreamGate releases and StreamQuery returns CUDA_SUCCESS.
  {
    ScopedStream stream;
    StreamGate gate;
    ScopedMemcpyBatchAsyncFault batch_fault;
    ScopedCudaFault<&kvikio::cudaAPI::MemcpyAsync> single_fault;
    DirectRun run;
    kd::IoUringReactor reactor{make_reactor_cfg(), "gpu-dma-safe-a"};
    reactor.start();
    GateGuard gate_guard{gate};

    gate.enqueue_on(stream.stream);
    if (batch_fault.has_batch_api()) {
      batch_fault.script.set_error(
        CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1, /*on_call=*/0, /*run_real_first=*/true);
    } else {
      single_fault.script.set_error(
        CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1, /*on_call=*/0, /*run_real_first=*/true);
    }

    std::array<kx::ReadSlice, 1> const dual{
      kx::ReadSlice{{0, blk}, pinned.data(), {}, dev.data(), 1}};
    run.submit_to(reactor, *lf, dual, stream.stream);

    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] {
      return (batch_fault.has_batch_api() ? batch_fault.script.injected_calls.load()
                                          : single_fault.script.injected_calls.load()) >= 1U;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds{25});
    EXPECT_EQ(run.terminal_count.load(), 0U);

    gate.release();
    ASSERT_TRUE(run.wait());
    reactor.shutdown();
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_INVALID_VALUE);
    EXPECT_EQ(run.count_ready(kx::MemoryKind::HOST), 1U);
    EXPECT_EQ(run.count_ready(kx::MemoryKind::DEVICE), 0U);
    EXPECT_TRUE(holds_pattern(pinned.data(), 0, blk));
  }

  // (b) Non-fatal EventRecord error behind StreamGate -> drains stream before settling.
  {
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventRecord> rec_fault;
    DirectRun run;
    kd::IoUringReactor reactor{make_reactor_cfg(), "gpu-dma-safe-b"};
    reactor.start();
    GateGuard gate_guard{gate};

    gate.enqueue_on(stream.stream);
    rec_fault.script.set_error(CUDA_ERROR_UNKNOWN, /*max_failures=*/1);

    std::array<kx::ReadSlice, 1> const pure{kx::ReadSlice{{0, blk}, nullptr, {}, dev.data(), 2}};
    run.submit_to(reactor, *lf, pure, stream.stream);

    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return rec_fault.script.injected_calls.load() >= 1U; }));
    std::this_thread::sleep_for(std::chrono::milliseconds{25});
    EXPECT_EQ(run.terminal_count.load(), 0U);

    gate.release();
    ASSERT_TRUE(run.wait());
    reactor.shutdown();
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_UNKNOWN);
    EXPECT_EQ(run.count_ready(kx::MemoryKind::DEVICE), 0U);
  }

  // (c) Stale `INVALID_CONTEXT (201)` once recovers via re-bind and succeeds cleanly; persistent
  //     non-fatal EventQuery errors (`INVALID_CONTEXT` 201, `911`, `UNKNOWN` 999) behind
  //     StreamGate NEVER release staging while DMA is busy, drain via StreamQuery, and fail closed
  //     with the exact injected error once gate opens.
  {
    fill_device_sync(dev.data(), blk, 0xCC);
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_fault;
    DirectRun run;
    kd::IoUringReactor reactor{make_reactor_cfg(), "gpu-dma-safe-c1"};
    reactor.start();
    GateGuard gate_guard{gate};

    gate.enqueue_on(stream.stream);
    eq_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    std::array<kx::ReadSlice, 1> const pure{kx::ReadSlice{{0, blk}, nullptr, {}, dev.data(), 3}};
    run.submit_to(reactor, *lf, pure, stream.stream);

    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return eq_fault.script.injected_calls.load() >= 1U; }));
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
    EXPECT_EQ(run.terminal_count.load(), 0U);

    gate.release();
    ASSERT_TRUE(run.wait());
    reactor.shutdown();
    EXPECT_EQ(run.error, nullptr);
    EXPECT_EQ(run.count_ready(kx::MemoryKind::DEVICE), 1U);
    auto const host = copy_device_elsewhere(dev.data(), blk);
    EXPECT_TRUE(holds_pattern(host.data(), 0, blk));
  }
  for (CUresult const qerr :
       {CUDA_ERROR_INVALID_CONTEXT, static_cast<CUresult>(911), CUDA_ERROR_UNKNOWN}) {
    SCOPED_TRACE(static_cast<int>(qerr));
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_fault;
    DirectRun run;
    kd::IoUringReactor reactor{make_reactor_cfg(), "gpu-dma-safe-c2"};
    reactor.start();
    GateGuard gate_guard{gate};

    gate.enqueue_on(stream.stream);
    eq_fault.script.set_error(qerr, /*max_failures=*/-1);

    std::array<kx::ReadSlice, 1> const pure{kx::ReadSlice{{0, blk}, nullptr, {}, dev.data(), 4}};
    run.submit_to(reactor, *lf, pure, stream.stream);

    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return eq_fault.script.injected_calls.load() >= 1U; }));
    std::this_thread::sleep_for(std::chrono::milliseconds{25});
    EXPECT_EQ(run.terminal_count.load(), 0U);

    gate.release();
    ASSERT_TRUE(run.wait());
    reactor.shutdown();
    EXPECT_EQ(extract_cuda_error(run.error), qerr);
    EXPECT_EQ(run.count_ready(kx::MemoryKind::DEVICE), 0U);
  }
}

// -------------------------------------------------------------------------------------------------
// 4. Fatal context/driver death immediate settle + fatal-report priority

TEST_F(IoUringGpuReactorTest, fatal_context_and_driver_death_settle_immediately_with_priority)
{
  ScopedPrimaryContext primary{0};

  constexpr std::size_t blk = 64UL << 10;
  PatternFile file{2 * blk};
  auto const lf = kd::LocalFile::open_read(file.path(), /*use_direct_io=*/true);
  ExternalStagingSlab slab{2, blk};

  // (a) Context-dead (700) and driver-dead (810) on EventQuery settle immediately even while
  //     StreamGate is still held (DMA confirmed dead); driver-dead skips EventDestroy.
  for (CUresult const fatal_rc : {CUDA_ERROR_ILLEGAL_ADDRESS, CUDA_ERROR_MPS_CLIENT_TERMINATED}) {
    SCOPED_TRACE(static_cast<int>(fatal_rc));
    ScopedDeviceBuffer dev{blk};
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_fault;
    ScopedCudaFault<&kvikio::cudaAPI::EventDestroy> ed_cnt;
    DirectRun run;

    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.staging_blocks      = slab.blocks;
    cfg.staging_block_bytes = blk;
    kd::IoUringReactor reactor{cfg, "gpu-fatal"};
    reactor.start();
    struct Cleanup {
      StreamGate& gate;
      CUstream stream;
      kd::IoUringReactor& reactor;
      ~Cleanup()
      {
        gate.release();
        (void)kvikio::cudaAPI::instance().StreamSynchronize(stream);
        reactor.shutdown();
      }
    } cleanup{gate, stream.stream, reactor};

    gate.enqueue_on(stream.stream);
    eq_fault.script.set_error(fatal_rc, /*max_failures=*/1);

    std::array<kx::ReadSlice, 1> const pure{kx::ReadSlice{{0, blk}, nullptr, {}, dev.data(), 1}};
    run.submit_to(reactor, *lf, pure, stream.stream);

    // Must settle BEFORE releasing gate.
    ASSERT_TRUE(run.wait());
    EXPECT_EQ(extract_cuda_error(run.error), fatal_rc);
    EXPECT_EQ(run.count_ready(kx::MemoryKind::DEVICE), 0U);
    if (kd::is_driver_dead_cuda_error(fatal_rc)) {
      EXPECT_EQ(ed_cnt.script.total_calls.load(), 0U);
    }

    eq_fault.script.clear();
  }

  // (b) Fatal-report priority: ordinary error (`CUDA_ERROR_DEINITIALIZED` 4) landing first is
  //     overridden by fatal device-health error (`CUDA_ERROR_ILLEGAL_ADDRESS` 700) on the same
  //     RequestCore.
  {
    DirectRun run;
    run.reset_for_unit(2 * blk, 2);
    run.report_error(std::make_exception_ptr(kx::CudaError(CUDA_ERROR_DEINITIALIZED, "first")),
                     /*fatal=*/false);
    run.report_error(std::make_exception_ptr(kx::CudaError(CUDA_ERROR_ILLEGAL_ADDRESS, "second")),
                     /*fatal=*/true);
    ASSERT_TRUE(run.wait());
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_ILLEGAL_ADDRESS);
  }
}

// -------------------------------------------------------------------------------------------------
// 5. Independent progress, staging backpressure yield, T1 fatal exit drain, F06 null observer

TEST_F(IoUringGpuReactorTest, independent_progress_backpressure_null_observer_and_fatal_exit_drain)
{
  ScopedPrimaryContext primary{0};

  constexpr std::size_t blk = 64UL << 10;
  PatternFile file{2 * blk};
  auto const lf = kd::LocalFile::open_read(file.path(), /*use_direct_io=*/true);

  // (a) 1-block staging pool: gated pure-device read holds the sole staging block; host-only AND
  //     pinned dual-target reads still finish immediately without deadlock; null observer uses 0
  //     SliceDeviceStatePool entries; releasing gate completes pure-device read independently with
  //     disk `_inflight == 0`.
  {
    ExternalStagingSlab slab{1, blk};
    ScopedDeviceBuffer dev1{2 * blk};
    ScopedDeviceBuffer dev2{blk};
    ScopedPinnedBuffer dual_host{blk, 0xEE};
    AlignedBuffer plain_host{blk, 0xEE};
    ScopedStream gated_stream;
    ScopedStream free_stream;
    StreamGate gate;
    DirectRun pure_run;
    DirectRun host_run;
    DirectRun dual_run;

    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.staging_blocks      = slab.blocks;
    cfg.staging_block_bytes = blk;
    kd::IoUringReactor reactor{cfg, "gpu-bp"};
    reactor.start();
    struct GateGuard {
      StreamGate& gate;
      ~GateGuard() { gate.release(); }
    } gate_guard{gate};

    gate.enqueue_on(gated_stream.stream);

    // Pure-device 2-slice read with `pass_observer = false` must use 0 pool nodes.
    std::array<kx::ReadSlice, 2> const pure_slices{
      kx::ReadSlice{{0, blk}, nullptr, {}, dev1.data(), 1},
      kx::ReadSlice{{blk, blk}, nullptr, {}, static_cast<std::uint8_t*>(dev1.data()) + blk, 2},
    };
    pure_run.pass_observer = false;
    pure_run.submit_to(reactor, *lf, pure_slices, gated_stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    // While sole staging block is held by pure_run's COPYING slot, host-only & pinned dual-target
    // reads complete immediately!
    std::array<kx::ReadSlice, 1> const host_slice{kx::ReadSlice{{0, blk}, plain_host.data()}};
    host_run.submit_to(reactor, *lf, host_slice, nullptr);
    ASSERT_TRUE(host_run.wait());
    EXPECT_EQ(host_run.error, nullptr);
    EXPECT_TRUE(holds_pattern(plain_host.data(), 0, blk));

    std::array<kx::ReadSlice, 1> const dual_slice{
      kx::ReadSlice{{0, blk}, dual_host.data(), {}, dev2.data(), 10}};
    dual_run.submit_to(reactor, *lf, dual_slice, free_stream.stream);
    ASSERT_TRUE(dual_run.wait());
    EXPECT_EQ(dual_run.error, nullptr);
    EXPECT_EQ(dual_run.count_ready(kx::MemoryKind::DEVICE), 1U);
    EXPECT_EQ(dual_run.count_ready(kx::MemoryKind::HOST), 1U);
    EXPECT_TRUE(holds_pattern(dual_host.data(), 0, blk));

    EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 0U);

    // Release gate with zero disk ops in flight -> independent copy polling finishes pure_run.
    gate.release();
    ASSERT_TRUE(pure_run.wait());
    EXPECT_EQ(pure_run.error, nullptr);
    EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 0U);
    auto const dev1_copy = copy_device_elsewhere(dev1.data(), 2 * blk);
    EXPECT_TRUE(holds_pattern(dev1_copy.data(), 0, 2 * blk));

    reactor.shutdown();
  }

  // (b) Combined stop_token + shutdown() cancellation while COPYING drains DMA safely and settles
  //     every request exactly once.
  {
    ExternalStagingSlab slab{2, blk};
    ScopedDeviceBuffer dev{2 * blk};
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_cnt;
    DirectRun run;

    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.staging_blocks      = slab.blocks;
    cfg.staging_block_bytes = blk;
    kd::IoUringReactor reactor{cfg, "gpu-cancel"};
    reactor.start();
    struct GateGuard {
      StreamGate& gate;
      ~GateGuard() { gate.release(); }
    } gate_guard{gate};

    gate.enqueue_on(stream.stream);
    std::array<kx::ReadSlice, 2> const slices{
      kx::ReadSlice{{0, blk}, nullptr, {}, dev.data(), 1},
      kx::ReadSlice{{blk, blk}, nullptr, {}, static_cast<std::uint8_t*>(dev.data()) + blk, 2},
    };
    run.submit_to(reactor, *lf, slices, stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return eq_cnt.script.total_calls.load() >= 1U; }));

    run.request_stop();
    std::atomic<bool> shutdown_done{false};
    std::jthread stopper([&] {
      reactor.shutdown();
      shutdown_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds{25});
    EXPECT_FALSE(shutdown_done.load(std::memory_order_acquire));  // DMA still in flight!

    gate.release();
    stopper.join();
    ASSERT_TRUE(run.wait());
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 0U);
  }

  // (c) Context-dead `CtxSetCurrent` (709) during EventQuery polling settles immediately (no
  //     infinite poll hang) and surfaces the fatal CudaError.
  {
    ExternalStagingSlab slab{2, blk};
    ScopedDeviceBuffer dev{blk};
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::CtxGetCurrent> get_fault;
    ScopedCudaFault<&kvikio::cudaAPI::CtxSetCurrent> set_fault;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_fault;
    DirectRun run;

    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.staging_blocks      = slab.blocks;
    cfg.staging_block_bytes = blk;
    kd::IoUringReactor reactor{cfg, "gpu-ctx-dead"};
    reactor.start();
    struct Cleanup {
      StreamGate& gate;
      CUstream stream;
      kd::IoUringReactor& reactor;
      ~Cleanup()
      {
        gate.release();
        (void)kvikio::cudaAPI::instance().StreamSynchronize(stream);
        reactor.shutdown();
      }
    } cleanup{gate, stream.stream, reactor};

    gate.enqueue_on(stream.stream);
    std::array<kx::ReadSlice, 1> const pure{kx::ReadSlice{{0, blk}, nullptr, {}, dev.data(), 1}};
    run.submit_to(reactor, *lf, pure, stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return eq_fault.script.total_calls.load() >= 1U; }));

    // Force bind_context() to call CtxSetCurrent (CtxGetCurrent reports mismatch) and inject
    // CONTEXT_IS_DESTROYED on CtxSetCurrent.
    get_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);
    set_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED, /*max_failures=*/1);
    eq_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    bool const settled = run.wait();
    eq_fault.script.clear();
    get_fault.script.clear();
    set_fault.script.clear();

    ASSERT_TRUE(settled);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_CONTEXT_IS_DESTROYED);
  }

  // (d) T1 fatal io_uring wait error while a GPU slot is COPYING behind StreamGate: worker must
  //     keep draining `_pending_copies` until DMA finishes (never frees staging early).
  {
    ExternalStagingSlab slab{2, blk};
    ScopedDeviceBuffer dev{blk};
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_cnt;
    DirectRun run;

    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.staging_blocks      = slab.blocks;
    cfg.staging_block_bytes = blk;
    kd::IoUringReactor reactor{cfg, "gpu-t1-fatal"};
    reactor.start();
    struct GateGuard {
      StreamGate& gate;
      ~GateGuard()
      {
        g_wrap_submit_wait_timeout_err.store(0, std::memory_order_release);
        gate.release();
      }
    } gate_guard{gate};

    gate.enqueue_on(stream.stream);
    std::array<kx::ReadSlice, 1> const pure{kx::ReadSlice{{0, blk}, nullptr, {}, dev.data(), 1}};
    run.submit_to(reactor, *lf, pure, stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return eq_cnt.script.total_calls.load() >= 2U; }));

    // Steady-state polling with 1 COPYING slot behind StreamGate invokes `poll_copy_completions()`
    // once per `wait_cqe_timeout` wakeup (1:1 ratio, not 2:1).
    auto const w0  = g_wrap_submit_wait_timeout_calls.load(std::memory_order_relaxed);
    auto const eq0 = eq_cnt.script.total_calls.load(std::memory_order_relaxed);
    ASSERT_TRUE(wait_until([&] {
      return g_wrap_submit_wait_timeout_calls.load(std::memory_order_relaxed) - w0 >= 20U;
    }));
    auto const dw  = g_wrap_submit_wait_timeout_calls.load(std::memory_order_relaxed) - w0;
    auto const deq = eq_cnt.script.total_calls.load(std::memory_order_relaxed) - eq0;
    EXPECT_LE(deq, dw + 2U);

    g_wrap_submit_wait_timeout_err.store(EIO, std::memory_order_release);
    ASSERT_TRUE(wait_until(
      [&] { return g_wrap_submit_wait_timeout_err.load(std::memory_order_acquire) == 0; }));
    std::this_thread::sleep_for(std::chrono::milliseconds{25});
    EXPECT_EQ(run.terminal_count.load(), 0U);  // Still draining real DMA!

    gate.release();
    ASSERT_TRUE(run.wait());
    reactor.shutdown();
    EXPECT_EQ(run.error, nullptr);
    auto const host = copy_device_elsewhere(dev.data(), blk);
    EXPECT_TRUE(holds_pattern(host.data(), 0, blk));
  }

  // (e) LOW-priority head stalled on staging under armed trigger_grant: runnable HIGH still
  //     finishes, non-head LOW bypasses without stealing `low_service_grants`, and dual stalled
  //     LOW device requests preserve strict FIFO order once staging frees.
  {
    ExternalStagingSlab slab{1, blk};
    ScopedDeviceBuffer dev_hold{blk};
    ScopedDeviceBuffer dev_low_head{blk};
    ScopedDeviceBuffer dev_low_tail{blk};
    AlignedBuffer host_high_turn{blk, 0xEE};
    AlignedBuffer host_high{blk, 0xEE};
    AlignedBuffer host_low{blk, 0xEE};
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_cnt;
    std::atomic<std::size_t> order_seq{0};
    DirectRun hold_run;
    DirectRun high_turn_run;
    DirectRun high_run;
    DirectRun low_head_run;
    DirectRun low_tail_run;
    DirectRun low_bypass_run;
    low_head_run.order_seq = &order_seq;
    low_tail_run.order_seq = &order_seq;

    kd::ReactorConfig cfg;
    cfg.device_id            = 0;
    cfg.staging_blocks       = slab.blocks;
    cfg.staging_block_bytes  = blk;
    cfg.low_service_interval = 1;
    kd::IoUringReactor reactor{cfg, "gpu-low-grant"};
    reactor.start();
    struct GateGuard {
      StreamGate& gate;
      ~GateGuard() { gate.release(); }
    } gate_guard{gate};

    gate.enqueue_on(stream.stream);
    std::array<kx::ReadSlice, 1> const hold_slice{
      kx::ReadSlice{{0, blk}, nullptr, {}, dev_hold.data(), 1}};
    hold_run.submit_to(reactor, *lf, hold_slice, stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return eq_cnt.script.total_calls.load() >= 1U; }));

    // Queue two stalled LOW device requests so `any_low` is true and both sit behind staging.
    std::array<kx::ReadSlice, 1> const low_head_slice{
      kx::ReadSlice{{0, blk}, nullptr, {}, dev_low_head.data(), 2}};
    std::array<kx::ReadSlice, 1> const low_tail_slice{
      kx::ReadSlice{{0, blk}, nullptr, {}, dev_low_tail.data(), 3}};
    low_head_run.submit_to(reactor, *lf, low_head_slice, stream.stream, 0, kx::IoPriority::LOW);
    low_tail_run.submit_to(reactor, *lf, low_tail_slice, stream.stream, 0, kx::IoPriority::LOW);
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().queued_requests >= 2U; }));

    // Complete 1 HIGH turn while LOW is queued -> `_high_turns_over_low >= low_service_interval`,
    // arming `trigger_grant` for subsequent passes.
    std::array<kx::ReadSlice, 1> const high_turn_slice{
      kx::ReadSlice{{0, blk}, host_high_turn.data()}};
    high_turn_run.submit_to(reactor, *lf, high_turn_slice, nullptr, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(high_turn_run.wait());
    EXPECT_EQ(high_turn_run.error, nullptr);

    // Under armed `trigger_grant` with stalled LOW head, runnable HIGH and non-head LOW host
    // bypass both complete without consuming `low_service_grants`.
    std::array<kx::ReadSlice, 1> const low_host_slice{kx::ReadSlice{{0, blk}, host_low.data()}};
    std::array<kx::ReadSlice, 1> const high_host_slice{kx::ReadSlice{{0, blk}, host_high.data()}};
    low_bypass_run.submit_to(reactor, *lf, low_host_slice, nullptr, 0, kx::IoPriority::LOW);
    high_run.submit_to(reactor, *lf, high_host_slice, nullptr, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(high_run.wait());
    ASSERT_TRUE(low_bypass_run.wait());
    EXPECT_EQ(high_run.error, nullptr);
    EXPECT_EQ(low_bypass_run.error, nullptr);
    EXPECT_EQ(low_head_run.terminal_count.load(), 0U);
    EXPECT_EQ(low_tail_run.terminal_count.load(), 0U);
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 0U);

    // Release staging: `low_head_run` claims the preserved grant and finishes strictly before
    // `low_tail_run`.
    gate.release();
    ASSERT_TRUE(hold_run.wait());
    ASSERT_TRUE(low_head_run.wait());
    ASSERT_TRUE(low_tail_run.wait());
    EXPECT_GE(reactor.take_gauges().low_service_grants, 1U);
    EXPECT_EQ(low_head_run.error, nullptr);
    EXPECT_EQ(low_tail_run.error, nullptr);
    EXPECT_GT(low_head_run.finish_order.load(), 0U);
    EXPECT_LT(low_head_run.finish_order.load(), low_tail_run.finish_order.load());
    reactor.shutdown();
  }

  // (f) Uncached `device_id >= 64` rejected before H2D (`finish_device_copy_invalid_arg`): a fatal
  //     CUDA error during `cuCtxSetCurrent(nullptr)` detach is escalated rather than masked by
  //     `std::invalid_argument`.
  {
    ExternalStagingSlab slab{1, blk};
    AlignedBuffer pageable_host{blk, 0xEE};
    ScopedDeviceBuffer dev{blk};
    ScopedStream stream;
    DirectRun run;

    auto& cuda = kvikio::cudaAPI::instance();
    ScopedDeviceGetRedirect redirect{cuda};

    ScopedCudaFault<&kvikio::cudaAPI::CtxSetCurrent> set_fault;
    // Call #1 binds primary ctx for device 64; call #2 detaches (`nullptr`) inside
    // `finish_device_copy_invalid_arg` — run real detach first then return fatal CUDA error.
    set_fault.script.set_error(
      CUDA_ERROR_ILLEGAL_ADDRESS, /*max_failures=*/1, /*on_call=*/2, /*run_real_first=*/true);

    kd::ReactorConfig cfg;
    cfg.device_id           = -1;
    cfg.staging_blocks      = slab.blocks;
    cfg.staging_block_bytes = blk;
    kd::IoUringReactor reactor{cfg, "gpu-invalid-arg-detach"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const unpinned_dual{
      kx::ReadSlice{{0, blk}, pageable_host.data(), {}, dev.data(), 7}};
    run.submit_to(reactor, *lf, unpinned_dual, stream.stream, /*device_id=*/64);
    ASSERT_TRUE(run.wait());
    set_fault.script.clear();
    reactor.shutdown();

    EXPECT_EQ(set_fault.script.injected_calls.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_ILLEGAL_ADDRESS);
  }
}
