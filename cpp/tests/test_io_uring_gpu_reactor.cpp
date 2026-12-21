/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box GPU reactor contract tests covering:
//   1. D2 CUDA fault semantics, DMA safety, F01/F02/F03/F11/F12 reporting & non-primary detach
//   2. D1 context/event ownership, sparse-63/overflow-64/grouped ordinals & F13 no-staging rules
//   3. D3 SQE opcodes, dual-target unified completion, truncation, interleaving & F05/F06 pool
//   bound
//   4. D4 progress, DEFER_TASKRUN flush, scheduling/cancellation & F07/F14/F15 preemption accuracy
//   5. T1 x COPYING fatal drain safety & T2 graceful close / wait-timeout teardown ordering

#include <fcntl.h>
#include <liburing.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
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

#include <stdexec/execution.hpp>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/host_staging.hpp"
#include "experimental/io_uring/io_uring_planner.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"
#include "experimental/io_uring/worker_cuda_context.hpp"
#include "experimental/local_file.hpp"
#include "experimental/read_request.hpp"
#include "experimental/request.hpp"
#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_reactor_test_utils.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

using kvikio::test::AlignedBuffer;
using kvikio::test::copy_device_elsewhere;
using kvikio::test::DirectReactorRun;
using kvikio::test::extract_cuda_error;
using kvikio::test::fill_device_sync;
using kvikio::test::GuardedBytesOp;
using kvikio::test::has_cuda_gpu;
using kvikio::test::holds_pattern;
using kvikio::test::PatternFile;
using kvikio::test::ReadyRecord;
using kvikio::test::run_borrowed_batch_read;
using kvikio::test::run_guarded_read;
using kvikio::test::ScopedDeviceBuffer;
using kvikio::test::ScopedNonPrimaryContext;
using kvikio::test::ScopedPinnedBuffer;
using kvikio::test::ScopedPrimaryContext;
using kvikio::test::ScopedStream;
using kvikio::test::ScopedStreamCapture;
using kvikio::test::SlowPipe;
using kvikio::test::StreamGate;
using kvikio::test::wait_slice_device_pool_idle;
using kvikio::test::wait_until;
using kvikio::test::WorkerPlug;

namespace {

// -------------------------------------------------------------------------------------------------
// __wrap_io_uring_* SQE recorder, pre-submit barrier, and one-shot submit error injector

struct CapturedSqe {
  std::uint8_t opcode{0};
  int fd{-1};
  std::uint64_t off{0};
  std::uint64_t addr{0};
  std::uint32_t len{0};
  std::uint16_t buf_index{0};
  std::uint64_t submit_batch{0};
  std::vector<iovec> iovecs;
};

struct SqeRecorder {
  std::mutex mutex;
  std::vector<CapturedSqe> records;
  std::uint64_t next_batch{0};
  bool hold_off_set{false};
  std::uint64_t hold_offset{0};
  bool hold_fd_set{false};
  int hold_fd{-1};
  std::function<void()> on_hold;
  bool held_once{false};
  std::function<void(io_uring*)> on_before_submit;
  std::function<void(io_uring*)> on_after_submit;
  // Optional one-shot submit failure: when an SQE matches `fail_submit_offset`, return
  // `fail_submit_rc` (< 0) without calling `__real_io_uring_submit`.
  bool fail_submit_armed{false};
  std::uint64_t fail_submit_offset{0};
  int fail_submit_rc{0};
  std::atomic<unsigned> real_submit_calls{0};
  std::atomic<unsigned> injected_submit_failures{0};
  std::atomic<unsigned> get_events_calls{0};
  std::atomic<unsigned> submit_and_wait_calls{0};
  std::atomic<unsigned> submit_and_wait_returns{0};
  std::atomic<unsigned> timed_wait_calls{0};
  std::atomic<bool> residual_submit{false};

  void check_wait(io_uring* ring) noexcept
  {
    if (injected_submit_failures.load() && io_uring_sq_ready(ring) != 0) {
      residual_submit.store(true);
    }
  }

  void reset()
  {
    std::lock_guard lock(mutex);
    records.clear();
    next_batch         = 0;
    hold_off_set       = false;
    hold_offset        = 0;
    hold_fd_set        = false;
    hold_fd            = -1;
    on_hold            = nullptr;
    held_once          = false;
    on_before_submit   = nullptr;
    on_after_submit    = nullptr;
    fail_submit_armed  = false;
    fail_submit_offset = 0;
    fail_submit_rc     = 0;
    real_submit_calls.store(0, std::memory_order_relaxed);
    injected_submit_failures.store(0, std::memory_order_relaxed);
    get_events_calls.store(0, std::memory_order_relaxed);
    submit_and_wait_calls.store(0, std::memory_order_relaxed);
    submit_and_wait_returns.store(0, std::memory_order_relaxed);
    timed_wait_calls.store(0, std::memory_order_relaxed);
    residual_submit.store(false, std::memory_order_relaxed);
  }

  std::vector<CapturedSqe> snapshot()
  {
    std::lock_guard lock(mutex);
    return records;
  }
};

std::atomic<SqeRecorder*> g_sqe_recorder{nullptr};

extern "C" int __real_io_uring_submit(io_uring*);
extern "C" int __wrap_io_uring_submit(io_uring* ring)
{
  std::function<void(io_uring*)> after_fn;
  int fail_rc = 0;
  if (auto* const rec = g_sqe_recorder.load(std::memory_order_acquire); rec != nullptr) {
    std::function<void()> hold_fn;
    std::function<void(io_uring*)> before_fn;
    {
      std::lock_guard lock(rec->mutex);
      auto const batch    = ++rec->next_batch;
      unsigned const mask = ring->sq.ring_mask;
      for (unsigned idx = ring->sq.sqe_head; idx != ring->sq.sqe_tail; ++idx) {
        auto const& sqe = ring->sq.sqes[idx & mask];
        if (sqe.opcode != IORING_OP_READ && sqe.opcode != IORING_OP_READV &&
            sqe.opcode != IORING_OP_READ_FIXED) {
          continue;
        }
        if (rec->fail_submit_armed && sqe.off == rec->fail_submit_offset) {
          rec->fail_submit_armed = false;
          fail_rc                = rec->fail_submit_rc;
          rec->injected_submit_failures.fetch_add(1, std::memory_order_acq_rel);
          break;
        }
        CapturedSqe cap;
        cap.opcode       = sqe.opcode;
        cap.fd           = sqe.fd;
        cap.off          = sqe.off;
        cap.addr         = sqe.addr;
        cap.len          = sqe.len;
        cap.buf_index    = sqe.buf_index;
        cap.submit_batch = batch;
        if (sqe.opcode == IORING_OP_READV && sqe.addr != 0 && sqe.len > 0) {
          auto const* iovs = reinterpret_cast<iovec const*>(static_cast<std::uintptr_t>(sqe.addr));
          cap.iovecs.assign(iovs, iovs + sqe.len);
        }
        bool const match_off = rec->hold_off_set && sqe.off == rec->hold_offset;
        bool const match_fd  = rec->hold_fd_set && sqe.fd == rec->hold_fd;
        if (!rec->held_once && (match_off || match_fd) && rec->on_hold) {
          rec->held_once = true;
          hold_fn        = rec->on_hold;
        }
        rec->records.push_back(std::move(cap));
      }
      if (fail_rc == 0) {
        before_fn = rec->on_before_submit;
        after_fn  = rec->on_after_submit;
      }
    }
    if (fail_rc != 0) { return fail_rc; }
    if (before_fn) { before_fn(ring); }
    if (hold_fn) { hold_fn(); }
    rec->real_submit_calls.fetch_add(1, std::memory_order_acq_rel);
  }
  int const rc = __real_io_uring_submit(ring);
  if (after_fn) { after_fn(ring); }
  return rc;
}

extern "C" int __real_io_uring_get_events(io_uring*);
extern "C" int __wrap_io_uring_get_events(io_uring* ring)
{
  if (auto* const rec = g_sqe_recorder.load(std::memory_order_acquire); rec != nullptr) {
    rec->get_events_calls.fetch_add(1, std::memory_order_acq_rel);
  }
  return __real_io_uring_get_events(ring);
}

extern "C" int __real_io_uring_submit_and_wait(io_uring*, unsigned);
extern "C" int __wrap_io_uring_submit_and_wait(io_uring* ring, unsigned wait_nr)
{
  auto* const rec = g_sqe_recorder.load(std::memory_order_acquire);
  if (rec != nullptr) {
    rec->check_wait(ring);
    rec->submit_and_wait_calls.fetch_add(1, std::memory_order_acq_rel);
  }
  int const rc = __real_io_uring_submit_and_wait(ring, wait_nr);
  if (rec != nullptr) { rec->submit_and_wait_returns.fetch_add(1, std::memory_order_acq_rel); }
  return rc;
}

extern "C" int __real_io_uring_submit_and_wait_timeout(
  io_uring*, io_uring_cqe**, unsigned, __kernel_timespec*, sigset_t*);
extern "C" int __wrap_io_uring_submit_and_wait_timeout(
  io_uring* ring, io_uring_cqe** cqe, unsigned wait_nr, __kernel_timespec* ts, sigset_t* mask)
{
  if (auto* const rec = g_sqe_recorder.load(std::memory_order_acquire); rec != nullptr) {
    rec->check_wait(ring);
    rec->timed_wait_calls.fetch_add(1, std::memory_order_release);
  }
  return __real_io_uring_submit_and_wait_timeout(ring, cqe, wait_nr, ts, mask);
}

struct ScopedSqeRecorder {
  SqeRecorder recorder;

  ScopedSqeRecorder()
  {
    auto* const prev = g_sqe_recorder.exchange(&recorder, std::memory_order_acq_rel);
    EXPECT_EQ(prev, nullptr);
  }
  ~ScopedSqeRecorder() { g_sqe_recorder.store(nullptr, std::memory_order_release); }
  ScopedSqeRecorder(ScopedSqeRecorder const&)            = delete;
  ScopedSqeRecorder& operator=(ScopedSqeRecorder const&) = delete;
};

class SqeHoldState {
 public:
  void hold_on(SqeRecorder& recorder, std::uint64_t offset)
  {
    std::lock_guard lock(recorder.mutex);
    recorder.hold_off_set = true;
    recorder.hold_offset  = offset;
    recorder.hold_fd_set  = false;
    recorder.hold_fd      = -1;
    recorder.held_once    = false;
    recorder.on_hold      = [this] { on_held(); };
  }

  void hold_on_fd(SqeRecorder& recorder, int fd)
  {
    std::lock_guard lock(recorder.mutex);
    recorder.hold_off_set = false;
    recorder.hold_offset  = 0;
    recorder.hold_fd_set  = true;
    recorder.hold_fd      = fd;
    recorder.held_once    = false;
    recorder.on_hold      = [this] { on_held(); };
  }

  [[nodiscard]] bool wait_entered(std::chrono::milliseconds timeout = std::chrono::seconds{5})
  {
    std::unique_lock lock(_mutex);
    return _cv.wait_for(lock, timeout, [&] { return _entered; });
  }

  void release()
  {
    std::lock_guard lock(_mutex);
    _released = true;
    _cv.notify_all();
  }

  ~SqeHoldState() { release(); }

 private:
  void on_held()
  {
    std::unique_lock lock(_mutex);
    _entered = true;
    _cv.notify_all();
    _cv.wait_for(lock, std::chrono::seconds{15}, [&] { return _released; });
  }

  std::mutex _mutex;
  std::condition_variable _cv;
  bool _entered{false};
  bool _released{false};
};

[[nodiscard]] bool wait_for_timed_roundtrip(SqeRecorder& rec)
{
  auto const before = rec.timed_wait_calls.load(std::memory_order_acquire);
  return wait_until(
    [&] { return rec.timed_wait_calls.load(std::memory_order_acquire) >= before + 2U; });
}

[[nodiscard]] bool wait_in_submit_and_wait(kd::IoUringReactor& reactor,
                                           SqeRecorder& rec,
                                           unsigned min_returns = 0)
{
  return wait_until([&] {
    auto const returns = rec.submit_and_wait_returns.load(std::memory_order_acquire);
    auto const calls   = rec.submit_and_wait_calls.load(std::memory_order_acquire);
    return returns >= min_returns && calls > returns && reactor.take_gauges().sleeping;
  });
}

[[nodiscard]] bool verify_pure_wake_roundtrip(kd::IoUringReactor& reactor, SqeRecorder& rec)
{
  for (int i = 0; i < 2; ++i) {
    if (!wait_in_submit_and_wait(reactor, rec)) { return false; }
    auto const before_calls = rec.submit_and_wait_calls.load(std::memory_order_acquire);
    reactor.wake();
    if (!wait_in_submit_and_wait(reactor, rec, before_calls)) { return false; }
  }
  return true;
}

[[nodiscard]] bool has_system_error(std::exception_ptr const& error, std::errc expected)
{
  return error != nullptr &&
         kvikio::test::throws_system_error([&] { std::rethrow_exception(error); }, expected);
}

class IoUringGpuReactorTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    if (!has_cuda_gpu()) { GTEST_SKIP() << "CUDA GPU not available"; }
  }
};

}  // namespace

// =================================================================================================
// 1. D2 CUDA Fault Semantics, DMA Safety, F01/F02/F03/F11/F12 Reporting & Non-Primary Detach
// =================================================================================================

TEST_F(IoUringGpuReactorTest, fault_copy_queued_then_later_read_fails_waits_for_copy_before_error)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t slice_sz = 64UL << 10;
  PatternFile const file{2 * slice_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);
  ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(slice_sz)), 0);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{2 * slice_sz, slice_sz}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.slices_per_pass     = 1;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-q-then-eio"};
  reactor.start();

  ScopedStream stream;
  ScopedDeviceBuffer const d0{slice_sz};
  ScopedDeviceBuffer const d1{slice_sz};
  fill_device_sync(d0.data(), 0xAA, slice_sz);

  StreamGate gate;
  gate.enqueue_on(stream.stream);

  kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
  kvikio::test::ScopedMemcpyAsyncFault async_obs;

  std::array<kx::ReadSlice, 2> const slices{{
    {{0, slice_sz}, nullptr, {}, d0.data(), 1},
    {{slice_sz, slice_sz}, nullptr, {}, d1.data(), 2},
  }};
  DirectReactorRun run;
  kvikio::detail::ScopeExit stop_reactor([&]() noexcept {
    gate.release();
    reactor.shutdown();
  });
  run.submit(reactor, *local_file, slices, stream.stream);
  ASSERT_TRUE(gate.wait_entered());
  // Wait deterministically for Slice 0 H2D to queue AND Slice 1 EOF read to settle (tasks 2 -> 1).
  ASSERT_TRUE(wait_until([&] {
    return (batch_obs.script.total_calls.load() + async_obs.script.total_calls.load()) >= 1U &&
           run.tasks_remaining() == 1U;
  }));

  EXPECT_FALSE(run.wait(std::chrono::milliseconds{40}));
  EXPECT_EQ(run.terminal_count.load(), 0U);

  gate.release();
  ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
  EXPECT_EQ(run.terminal_count.load(), 1U);
  ASSERT_NE(run.error, nullptr);
  EXPECT_TRUE(has_system_error(run.error, std::errc::io_error));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), slice_sz).data(), 0, slice_sz));
  EXPECT_EQ(run.ready_count(0, kx::MemoryKind::DEVICE), 1U);
  EXPECT_EQ(run.ready_count(1, kx::MemoryKind::DEVICE), 0U);
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest,
       fault_launch_and_event_record_failures_drain_stream_before_release_and_error)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // A. EventRecord failure on dual-target drains gated stream before delivering HOST + CudaError.
  {
    constexpr std::size_t bytes = 32UL << 10;
    PatternFile const file{bytes};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    ScopedStream stream;
    ScopedPinnedBuffer const host_buf{bytes};
    ScopedDeviceBuffer const dev_buf{bytes};
    kvikio::test::ScopedEventRecordFault ev_record_fault;
    ev_record_fault.script.set_target_handle(stream.stream);
    ev_record_fault.script.set_error(CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-evrec-dual"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, bytes}, host_buf.data(), {}, dev_buf.data(), 7}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_record_fault.script.clear();
      gate.release();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(wait_until([&] { return ev_record_fault.script.injected_calls.load() >= 1U; }));
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{50}));
    EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 0U);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 0U);

    gate.release();
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_INVALID_VALUE);
    ASSERT_EQ(run.ready_log.size(), 1U);
    EXPECT_EQ(run.ready_log[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(run.ready_log[0].id, 7U);
    EXPECT_TRUE(holds_pattern(host_buf.data(), 0, bytes));
    reactor.shutdown();
  }

  // B. BATCH_API / MEMCPY_ASYNC / EVENT_RECORD failure followed by non-fatal stream query error
  //    keeps sole staging block held until stream error clears, then delivers exact original code.
  {
    constexpr std::size_t bytes = 32UL << 10;
    PatternFile const file{bytes};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    ScopedStream custom_stream;
    ScopedStream free_stream;

    enum class Mode { BATCH_API, MEMCPY_ASYNC, EVENT_RECORD };
    for (Mode const mode : {Mode::BATCH_API, Mode::MEMCPY_ASYNC, Mode::EVENT_RECORD}) {
      SCOPED_TRACE(static_cast<int>(mode));
      kvikio::test::ScopedMemcpyBatchAsyncFault batch_fault;
      kvikio::test::ScopedMemcpyAsyncFault memcpy_fault;
      kvikio::test::ScopedEventCreateFault ev_create_obs;
      kvikio::test::ScopedEventDestroyObserver ev_destroy_obs;
      kvikio::test::ScopedEventRecordFault ev_record_fault;
      kvikio::test::ScopedStreamQueryFault st_query_fault;
      if (mode == Mode::BATCH_API && !batch_fault.has_batch_api()) { continue; }

      CUstream const target_stream =
        (mode == Mode::MEMCPY_ASYNC) ? CU_STREAM_LEGACY : custom_stream.stream;
      st_query_fault.script.set_target_handle(target_stream);
      st_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
      if (mode == Mode::BATCH_API) {
        batch_fault.script.set_target_handle(target_stream);
        batch_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
      } else if (mode == Mode::MEMCPY_ASYNC) {
        memcpy_fault.script.set_target_handle(target_stream);
        memcpy_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
      } else {
        ev_record_fault.script.set_target_handle(target_stream);
        ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
      }

      auto staging =
        kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
      kd::ReactorConfig cfg;
      cfg.use_direct_io       = true;
      cfg.device_id           = 0;
      cfg.staging_blocks      = staging.blocks_for_reactor(0);
      cfg.staging_block_bytes = staging.block_bytes();
      kd::IoUringReactor reactor{cfg, "kv-launch-drain"};
      reactor.start();

      ScopedDeviceBuffer const d_fail{bytes};
      ScopedDeviceBuffer const d_next{bytes};
      std::array<kx::ReadSlice, 1> const sl_fail{{{{0, bytes}, nullptr, {}, d_fail.data(), 1}}};
      std::array<kx::ReadSlice, 1> const sl_next{{{{0, bytes}, nullptr, {}, d_next.data(), 2}}};
      DirectReactorRun r_fail;
      DirectReactorRun r_next;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        st_query_fault.script.clear();
        batch_fault.script.clear();
        memcpy_fault.script.clear();
        ev_record_fault.script.clear();
        reactor.shutdown();
      });

      r_fail.submit(reactor, *local_file, sl_fail, target_stream);
      ASSERT_TRUE(wait_until([&] { return st_query_fault.script.injected_calls.load() >= 3U; }));

      // Failed EventRecord MUST retain its event until DMA stops (never destroy prematurely or
      // return a failed-record handle back to the pool).
      if (mode == Mode::EVENT_RECORD) { EXPECT_EQ(ev_destroy_obs.total_calls.load(), 0U); }

      r_next.submit(reactor, *local_file, sl_next, free_stream.stream);
      EXPECT_FALSE(r_fail.wait(std::chrono::milliseconds{40}));
      EXPECT_FALSE(r_next.wait(std::chrono::milliseconds{40}));

      st_query_fault.script.clear();
      ASSERT_TRUE(r_fail.wait(std::chrono::seconds{10}));
      EXPECT_EQ(r_fail.terminal_count.load(), 1U);
      EXPECT_EQ(extract_cuda_error(r_fail.error), CUDA_ERROR_OUT_OF_MEMORY);
      EXPECT_EQ(r_fail.ready_count(kx::MemoryKind::DEVICE), 0U);
      if (mode == Mode::EVENT_RECORD) { EXPECT_EQ(ev_destroy_obs.total_calls.load(), 1U); }

      ASSERT_TRUE(r_next.wait(std::chrono::seconds{10}));
      EXPECT_EQ(r_next.terminal_count.load(), 1U);
      EXPECT_EQ(r_next.error, nullptr);
      if (mode == Mode::EVENT_RECORD) { EXPECT_EQ(ev_create_obs.success_calls.load(), 2U); }
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_next.data(), bytes).data(), 0, bytes));
      reactor.shutdown();
    }
  }

  // C. Multi-segment legacy MemcpyAsync failing on segment 2 drains segment 1 before releasing
  //    staging. A later fatal detach error takes precedence over the launch OOM.
  for (bool const fail_detach : {false, true}) {
    SCOPED_TRACE(fail_detach);
    constexpr std::size_t block_sz = 64UL << 10;
    constexpr std::size_t total_sz = 2 * block_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    ScopedStream free_stream;
    std::vector<std::uint8_t> pageable_host(total_sz, 0xEE);
    ScopedDeviceBuffer const d1{total_sz};
    ScopedDeviceBuffer const d2{block_sz};

    kvikio::test::ScopedDeviceGetFault dev_get;
    dev_get.remap_from.store(64);
    kvikio::test::ScopedEventDestroyObserver destroy;
    kvikio::test::ScopedCtxSetCurrentFault ctx_set;
    kvikio::test::ScopedDevicePrimaryCtxReleaseFault release;
    std::atomic<int> seq{0};
    release.order_seq = &seq;
    destroy.order_seq = &seq;
    kvikio::test::ScopedMemcpyAsyncFault memcpy_fault;
    memcpy_fault.script.set_target_handle(CU_STREAM_LEGACY);
    memcpy_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1, /*on_call=*/2);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{total_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-seg2-drain"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl1{
      {{{0, total_sz}, pageable_host.data(), {}, d1.data(), 41}}};
    std::array<kx::ReadSlice, 1> const sl2{{{{0, block_sz}, nullptr, {}, d2.data(), 42}}};
    StreamGate gate;
    DirectReactorRun run1;
    DirectReactorRun run2;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      memcpy_fault.script.clear();
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(CU_STREAM_LEGACY);
    ASSERT_TRUE(gate.wait_entered());
    run1.submit(reactor, *local_file, sl1, CU_STREAM_LEGACY, /*device_id=*/64);
    ASSERT_TRUE(wait_until([&] { return memcpy_fault.script.injected_calls.load() >= 1U; }));

    run2.submit(reactor, *local_file, sl2, free_stream.stream);
    EXPECT_FALSE(run1.wait(std::chrono::milliseconds{50}));
    EXPECT_FALSE(run2.wait(std::chrono::milliseconds{50}));
    EXPECT_EQ(run1.ready_count(kx::MemoryKind::HOST), 0U);

    EXPECT_EQ(destroy.total_calls.load(), 0U);
    auto const probe_releases = release.script.total_calls.load();
    // A terminal detach failure must upgrade an ordinary launch error even on uncached primaries.
    if (fail_detach) {
      ctx_set.null_script.set_error(CUDA_ERROR_UNKNOWN, 1, 0, /*run_real_first=*/true);
    }
    gate.release();
    ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run1.terminal_count.load(), 1U);
    EXPECT_EQ(destroy.total_calls.load(), 1U);
    EXPECT_EQ(release.script.total_calls.load(), probe_releases + 1U);
    EXPECT_LT(destroy.last_seq.load(), release.last_seq.load());
    EXPECT_EQ(ctx_set.null_script.injected_calls.load(), fail_detach ? 1U : 0U);
    EXPECT_EQ(extract_cuda_error(run1.error),
              fail_detach ? CUDA_ERROR_UNKNOWN : CUDA_ERROR_OUT_OF_MEMORY);
    ASSERT_EQ(run1.ready_log.size(), 1U);
    EXPECT_EQ(run1.ready_log[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(run1.ready_log[0].id, 41U);
    EXPECT_TRUE(holds_pattern(pageable_host.data(), 0, total_sz));

    ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run2.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), block_sz).data(), 0, block_sz));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest,
       fault_non_fatal_query_and_post_launch_unproven_errors_preserve_dma_safety)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  constexpr std::size_t bytes    = 32UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // A. Transient CUDA_ERROR_UNKNOWN (999) on EventQuery + StreamQuery stays pending and recovers
  //    to clean SUCCESS once cleared (never recorded as a persistent op error).
  {
    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{bytes};
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
    st_query_fault.script.set_target_handle(stream.stream);
    st_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-999-rec"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      st_query_fault.script.clear();
      ev_query_fault.script.clear();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(wait_until([&] { return st_query_fault.script.injected_calls.load() >= 3U; }));
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{40}));

    st_query_fault.script.clear();
    ev_query_fault.script.clear();
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(run.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // B. Persistent EventQuery(201) keeps staging & event intact while gated, re-binds original ctx
  //    on next tick, and confirms completion via the same original stream once gate opens.
  {
    ScopedStream stream;
    ScopedStream other_stream;
    ScopedDeviceBuffer const d1{bytes};
    ScopedDeviceBuffer const d2{bytes};
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_obs;
    st_query_obs.script.set_target_handle(stream.stream);
    ev_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-evq-201"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, nullptr, {}, d1.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, nullptr, {}, d2.data(), 2}}};
    DirectReactorRun r1;
    DirectReactorRun r2;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_query_fault.script.clear();
      gate.release();
      reactor.shutdown();
    });

    r1.submit(reactor, *local_file, sl1, stream.stream);
    ASSERT_TRUE(wait_until([&] {
      return ev_query_fault.script.injected_calls.load() >= 2U &&
             st_query_obs.script.matched_calls.load() >= 1U;
    }));
    // Staging stays held while gate is closed; event remains intact (EventQuery keeps firing).
    r2.submit(reactor, *local_file, sl2, other_stream.stream);
    EXPECT_FALSE(r1.wait(std::chrono::milliseconds{40}));
    EXPECT_FALSE(r2.wait(std::chrono::milliseconds{40}));
    auto const ev_calls_mid = ev_query_fault.script.injected_calls.load();
    ASSERT_TRUE(
      wait_until([&] { return ev_query_fault.script.injected_calls.load() > ev_calls_mid; }));

    gate.release();
    ASSERT_TRUE(r1.wait(std::chrono::seconds{10}));
    EXPECT_EQ(r1.terminal_count.load(), 1U);
    EXPECT_EQ(r1.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), bytes).data(), 0, bytes));

    ev_query_fault.script.clear();
    ASSERT_TRUE(r2.wait(std::chrono::seconds{10}));
    EXPECT_EQ(r2.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // C. F01/O1/F03: 1 staging block, 2 staged GPU requests + 1 independent HOST request.
  //    Post-launch resolvable bind 201 / unattributed bind 709 / query 911 MUST hold staging,
  //    suppress overlapping ready/terminal, NEVER query wrong default stream on unverified bind,
  //    and let independent HOST complete freely. Clearing recovers cleanly.
  enum class UnprovenFault { BIND_201, BIND_709, QUERY_911 };
  for (auto const kind :
       {UnprovenFault::BIND_201, UnprovenFault::BIND_709, UnprovenFault::QUERY_911}) {
    SCOPED_TRACE(static_cast<int>(kind));
    ScopedStream stream_a;
    ScopedStream stream_b;
    ScopedDeviceBuffer const dev_a{bytes};
    ScopedDeviceBuffer const dev_b{bytes};
    AlignedBuffer host_indep{4096};

    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;  // ungrouped so bind happens on submit/poll
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f01-unproven"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(CU_STREAM_LEGACY);
    ASSERT_TRUE(gate.wait_entered());
    std::array<kx::ReadSlice, 1> const sl_a{{{{0, bytes}, nullptr, {}, dev_a.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_b{{{{0, bytes}, nullptr, {}, dev_b.data(), 2}}};
    std::array<kx::ReadSlice, 1> const sl_h{{{{0, 4096}, host_indep.data(), {}, nullptr, 3}}};
    DirectReactorRun run_a;
    DirectReactorRun run_b;
    DirectReactorRun run_h;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.script.clear();
      ev_query_fault.script.clear();
      st_query_fault.script.clear();
      gate.release();
      reactor.shutdown();
    });

    run_a.submit(reactor, *local_file, sl_a, CU_STREAM_LEGACY, 0);
    ASSERT_TRUE(wait_until([&] {
      return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
             1U;
    }));

    st_query_fault.script.reset_counters();
    if (kind == UnprovenFault::BIND_201) {
      ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
      ctx_set_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT);
    } else if (kind == UnprovenFault::BIND_709) {
      ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
      ctx_set_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED);
    } else {
      ev_query_fault.script.set_error(CUDA_ERROR_EXTERNAL_DEVICE);
      st_query_fault.script.set_target_handle(CU_STREAM_LEGACY);
      st_query_fault.script.set_error(CUDA_ERROR_EXTERNAL_DEVICE);
    }

    // Independent HOST request completes freely while GPU request A is fault-stalled, and its
    // callback drops the worker's current context (simulating a user callback that changes thread
    // CUDA context) so the next poll must call `cuCtxSetCurrent(copy_ctx)` to rebind.
    run_h.on_ready_hook = [&](std::span<kx::ReadyChunk const>) {
      if (kind != UnprovenFault::QUERY_911) {
        (void)kvikio::cudaAPI::instance().CtxSetCurrent(nullptr);
      }
    };
    run_h.submit(reactor, *local_file, sl_h, nullptr, -1);
    ASSERT_TRUE(run_h.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_h.error, nullptr);
    EXPECT_TRUE(holds_pattern(host_indep.data(), 0, 4096));

    if (kind == UnprovenFault::QUERY_911) {
      ASSERT_TRUE(wait_until([&] { return st_query_fault.script.injected_calls.load() >= 2U; }));
    } else {
      ASSERT_TRUE(wait_until([&] { return ctx_set_fault.script.injected_calls.load() >= 2U; }));
      // Unverified bind MUST NOT query default stream!
      EXPECT_EQ(st_query_fault.script.total_calls.load(), 0U);
    }

    // Second staged GPU read stays blocked on sole staging block; no overlapping ready/terminal.
    run_b.submit(reactor, *local_file, sl_b, stream_b.stream, 0);
    EXPECT_FALSE(run_a.wait(std::chrono::milliseconds{40}));
    EXPECT_FALSE(run_b.wait(std::chrono::milliseconds{40}));
    EXPECT_EQ(run_a.ready_count(kx::MemoryKind::DEVICE), 0U);
    EXPECT_EQ(run_a.terminal_count.load(), 0U);

    ctx_set_fault.script.clear();
    ev_query_fault.script.clear();
    st_query_fault.script.clear();
    gate.release();

    ASSERT_TRUE(run_a.wait(std::chrono::seconds{10}));
    ASSERT_TRUE(run_b.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run_a.terminal_count.load(), 1U);
    EXPECT_EQ(run_b.terminal_count.load(), 1U);
    EXPECT_EQ(run_a.error, nullptr);
    EXPECT_EQ(run_b.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_a.data(), bytes).data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_b.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // C2. Inline-callback context switch to LIVE IDLE non-primary context B during `CU_STREAM_LEGACY`
  //     drain (`EventRecord(OOM)` -> `StreamQuery(CU_STREAM_LEGACY)`, R:4144): `StreamQuery` MUST
  //     restore Primary A before querying `CU_STREAM_LEGACY`, NOT falsely observe `CUDA_SUCCESS` on
  //     B's idle legacy stream and free staging prematurely while A's gated DMA is still in flight!
  {
    ScopedNonPrimaryContext idle_b{0};
    ASSERT_EQ(kvikio::cudaAPI::instance().CtxSetCurrent(primary_ctx.ctx), CUDA_SUCCESS);
    ScopedDeviceBuffer const dev_a{bytes};
    ScopedDeviceBuffer const dev_b{bytes};
    ScopedStream stream_b;
    std::vector<std::uint8_t> host_indep(4096, 0xCC);

    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedStreamQueryFault st_query_obs;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    ev_record_fault.script.set_target_handle(CU_STREAM_LEGACY);
    ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-leg-ctxb"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(CU_STREAM_LEGACY);
    ASSERT_TRUE(gate.wait_entered());

    std::array<kx::ReadSlice, 1> const sl_a{{{{0, bytes}, nullptr, {}, dev_a.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_h{{{{0, 4096}, host_indep.data(), {}, nullptr, 2}}};
    std::array<kx::ReadSlice, 1> const sl_b{{{{0, bytes}, nullptr, {}, dev_b.data(), 3}}};
    DirectReactorRun run_a;
    DirectReactorRun run_h;
    DirectReactorRun run_b;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_record_fault.script.clear();
      gate.release();
      reactor.shutdown();
    });

    run_a.submit(reactor, *local_file, sl_a, CU_STREAM_LEGACY, 0);
    ASSERT_TRUE(wait_until([&] { return ev_record_fault.script.injected_calls.load() >= 1U; }));

    // Concurrent HOST callback switches worker thread to LIVE IDLE non-primary context B.
    run_h.on_ready_hook = [&](std::span<kx::ReadyChunk const>) {
      (void)kvikio::cudaAPI::instance().CtxSetCurrent(idle_b.ctx);
    };
    run_h.submit(reactor, *local_file, sl_h, nullptr, -1);
    ASSERT_TRUE(run_h.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_h.error, nullptr);

    // Wait for at least 2 StreamQuery polls AFTER callback switched to idle_b: Primary A's legacy
    // stream is still gated so A MUST NOT settle and B MUST NOT steal the sole staging block!
    auto const sq_after_h = st_query_obs.script.total_calls.load();
    ASSERT_TRUE(
      wait_until([&] { return st_query_obs.script.total_calls.load() >= sq_after_h + 2U; }));
    run_b.submit(reactor, *local_file, sl_b, stream_b.stream, 0);
    EXPECT_FALSE(run_a.wait(std::chrono::milliseconds{40}));
    EXPECT_FALSE(run_b.wait(std::chrono::milliseconds{40}));
    EXPECT_EQ(run_a.terminal_count.load(), 0U);

    gate.release();
    ASSERT_TRUE(run_a.wait(std::chrono::seconds{10}));
    ASSERT_TRUE(run_b.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run_a.terminal_count.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run_a.error), CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(run_b.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_b.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // D. Pre-launch CtxSetCurrent(201) & EventCreate(911) fail immediately with exact code;
  //    post-launch EventRecord(911) drains DMA then delivers standalone 911.
  for (int phase = 0; phase < 3; ++phase) {
    SCOPED_TRACE(phase);
    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{bytes};
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedEventCreateFault ev_create_fault;
    kvikio::test::ScopedEventRecordFault ev_record_fault;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = (phase == 0) ? -1 : 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-prelaunch-911"};
    reactor.start();

    if (phase == 0) {
      ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
      ctx_set_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT);
    } else if (phase == 1) {
      ev_create_fault.script.set_error(CUDA_ERROR_EXTERNAL_DEVICE, /*max_failures=*/1);
    } else {
      ev_record_fault.script.set_target_handle(stream.stream);
      ev_record_fault.script.set_error(CUDA_ERROR_EXTERNAL_DEVICE, /*max_failures=*/1);
    }

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.script.clear();
      ev_create_fault.script.clear();
      ev_record_fault.script.clear();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream, 0);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_FALSE(run.stopped);
    EXPECT_EQ(extract_cuda_error(run.error),
              phase == 0 ? CUDA_ERROR_INVALID_CONTEXT : CUDA_ERROR_EXTERNAL_DEVICE);
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, fault_confirmed_death_and_same_slot_drain_tier_preservation)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t slice_sz = 64UL << 10;
  constexpr std::size_t bytes    = 32UL << 10;
  PatternFile const file{2 * slice_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);
  ScopedStream stream;

  // A. Direct 700 on verified stream terminates with 700; sticky 700 escalates over earlier EIO.
  {
    PatternFile const trunc_file{2 * slice_sz};
    auto const trunc_local = kd::LocalFile::open_read(trunc_file.path(), true);
    ASSERT_EQ(::truncate(trunc_file.path().c_str(), static_cast<off_t>(slice_sz)), 0);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{2 * slice_sz, slice_sz}, 1);
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
    st_query_fault.script.set_target_handle(stream.stream);
    st_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-700-esc"};
    reactor.start();

    ScopedDeviceBuffer const d0{slice_sz};
    ScopedDeviceBuffer const d1{slice_sz};
    std::array<kx::ReadSlice, 2> const slices{{
      {{0, slice_sz}, nullptr, {}, d0.data(), 1},
      {{slice_sz, slice_sz}, nullptr, {}, d1.data(), 2},
    }};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      st_query_fault.script.clear();
      ev_query_fault.script.clear();
      reactor.shutdown();
    });

    run.submit(reactor, *trunc_local, slices, stream.stream);
    ASSERT_TRUE(wait_until([&] {
      return st_query_fault.script.injected_calls.load() >= 3U && run.tasks_remaining() == 1U;
    }));
    ASSERT_EQ(cuda.StreamSynchronize(stream.stream), CUDA_SUCCESS);

    st_query_fault.script.set_error(CUDA_ERROR_ILLEGAL_ADDRESS);
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_ILLEGAL_ADDRESS);
    reactor.shutdown();
  }

  // B. 709 (CONTEXT_IS_DESTROYED) on verified EventQuery / StreamQuery drain / pre-launch ungrouped
  //    CtxSetCurrent terminates promptly with exact 709 and bounded shutdown.
  enum class Path709 { EVENT_QUERY, STREAM_QUERY_DRAIN, CTX_SET_UNGROUPED };
  for (Path709 const path :
       {Path709::EVENT_QUERY, Path709::STREAM_QUERY_DRAIN, Path709::CTX_SET_UNGROUPED}) {
    SCOPED_TRACE(static_cast<int>(path));
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    if (path == Path709::EVENT_QUERY) {
      ev_query_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED);
    } else if (path == Path709::STREAM_QUERY_DRAIN) {
      ev_record_fault.script.set_target_handle(stream.stream);
      ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
      st_query_fault.script.set_target_handle(stream.stream);
      st_query_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED);
    } else {
      ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
      ctx_set_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED);
    }

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{slice_sz, slice_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = (path == Path709::CTX_SET_UNGROUPED) ? -1 : 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-709-dead"};
    reactor.start();

    ScopedDeviceBuffer const dev_buf{bytes};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.script.clear();
      st_query_fault.script.clear();
      ev_query_fault.script.clear();
      ev_record_fault.script.clear();
      (void)cuda.StreamSynchronize(stream.stream);
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream, 0);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_CONTEXT_IS_DESTROYED);
    ASSERT_EQ(cuda.StreamSynchronize(stream.stream), CUDA_SUCCESS);
    auto const t0 = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds{5});
  }

  // C. Same-slot drain error tier preservation (R:876–920 + F11):
  //    1) Transient query 999 -> StreamQuery(4) delivers 4 promptly.
  //    2) Ordinary EventRecord(2=OOM) -> StreamQuery(4) delivers 4 promptly.
  //    3) Top-tier EventRecord(999) -> StreamQuery(4) terminates promptly AND preserves 999!
  enum class Drain4Case { QUERY_999_THEN_4, OP_OOM_THEN_4, OP_999_THEN_4 };
  for (auto const mode :
       {Drain4Case::QUERY_999_THEN_4, Drain4Case::OP_OOM_THEN_4, Drain4Case::OP_999_THEN_4}) {
    SCOPED_TRACE(static_cast<int>(mode));
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{slice_sz, slice_sz}, 1);
    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedEventDestroyObserver ev_destroy_obs;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    st_query_fault.script.set_target_handle(stream.stream);
    st_query_fault.script.set_error(CUDA_ERROR_DEINITIALIZED);
    if (mode == Drain4Case::QUERY_999_THEN_4) {
      ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
    } else if (mode == Drain4Case::OP_OOM_THEN_4) {
      ev_record_fault.script.set_target_handle(stream.stream);
      ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
    } else {
      ev_record_fault.script.set_target_handle(stream.stream);
      ev_record_fault.script.set_error(CUDA_ERROR_UNKNOWN, /*max_failures=*/1);
    }

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-drain4-tier"};
    reactor.start();

    ScopedDeviceBuffer const dev_buf{bytes};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 3}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      st_query_fault.script.clear();
      ev_query_fault.script.clear();
      ev_record_fault.script.clear();
      (void)cuda.StreamSynchronize(stream.stream);
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_GE(st_query_fault.script.injected_calls.load(), 1U);
    if (mode != Drain4Case::QUERY_999_THEN_4) {
      EXPECT_EQ(ev_record_fault.script.injected_calls.load(), 1U);
    }
    // Driver-dead `StreamQuery(4)` MUST skip `cuEventDestroy` on the dead driver.
    EXPECT_EQ(ev_destroy_obs.total_calls.load(), 0U);
    CUresult const expected =
      (mode == Drain4Case::OP_999_THEN_4) ? CUDA_ERROR_UNKNOWN : CUDA_ERROR_DEINITIALIZED;
    EXPECT_EQ(extract_cuda_error(run.error), expected);
    ASSERT_EQ(cuda.StreamSynchronize(stream.stream), CUDA_SUCCESS);
    auto const t0 = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds{5});
  }

  // D. Deferred detach error (999) on a borrowed non-primary context followed by rebind
  //    confirming driver death `DEINITIALIZED (4)` -> terminates promptly AND preserves 999!
  {
    ScopedNonPrimaryContext non_primary{0};
    ScopedStream np_stream;
    ScopedDeviceBuffer const dev_buf{bytes};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{slice_sz, slice_sz}, 1);
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    // First detach (`nullptr`) fails with 999 -> stored as deferred_detach_error; next rebind of
    // `non_primary.ctx` returns driver-dead `4` -> terminates promptly preserving 999.
    ctx_set_fault.null_script.set_error(CUDA_ERROR_UNKNOWN, /*max_failures=*/1, /*on_call=*/1);
    ctx_set_fault.script.set_target_handle(non_primary.ctx);
    ctx_set_fault.script.set_error(CUDA_ERROR_DEINITIALIZED, /*max_failures=*/1, /*on_call=*/2);

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-detach999-rebind4"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(np_stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 4}}};
    DirectReactorRun run;
    bool balanced_primary_retain = false;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.null_script.clear();
      ctx_set_fault.script.clear();
      gate.release();
      (void)cuda.StreamSynchronize(np_stream.stream);
      reactor.shutdown();
      if (!balanced_primary_retain && ctx_set_fault.script.injected_calls.load() >= 1U) {
        CUdevice dev0{0};
        if (cuda.DeviceGet(&dev0, 0) == CUDA_SUCCESS) { (void)cuda.DevicePrimaryCtxRelease(dev0); }
        balanced_primary_retain = true;
      }
    });

    run.submit(reactor, *local_file, slices, np_stream.stream, 0);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(ctx_set_fault.null_script.injected_calls.load(), 1U);
    EXPECT_EQ(ctx_set_fault.script.injected_calls.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_UNKNOWN);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 0U);
    gate.release();
    ASSERT_EQ(cuda.StreamSynchronize(np_stream.stream), CUDA_SUCCESS);
    reactor.shutdown();
    // Simulated driver-dead rebind skips `DevicePrimaryCtxRelease` in `clear_cache_without_release`
    // by design; balance the real startup primary-context retain on device 0.
    CUdevice dev0{0};
    ASSERT_EQ(cuda.DeviceGet(&dev0, 0), CUDA_SUCCESS);
    (void)cuda.DevicePrimaryCtxRelease(dev0);
    balanced_primary_retain = true;
  }
}

TEST_F(IoUringGpuReactorTest, f11_classifier_and_two_credit_merge_matrix_with_live_reactor)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // A. Exact classifier alignment with cuCascade/Sirius 15-code device-health set (F11).
  EXPECT_TRUE(kd::is_context_dead_cuda_error(CUDA_ERROR_MPS_CLIENT_TERMINATED));
  EXPECT_TRUE(kd::is_driver_dead_cuda_error(CUDA_ERROR_MPS_CLIENT_TERMINATED));
  EXPECT_TRUE(kd::is_fatal_report_cuda_error(CUDA_ERROR_MPS_CLIENT_TERMINATED));
  EXPECT_FALSE(kd::is_context_dead_cuda_error(CUDA_ERROR_MPS_CONNECTION_FAILED));
  EXPECT_FALSE(kd::is_driver_dead_cuda_error(CUDA_ERROR_MPS_CONNECTION_FAILED));
  EXPECT_FALSE(kd::is_fatal_report_cuda_error(CUDA_ERROR_MPS_CONNECTION_FAILED));

  for (int code : {214, 226, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 721, 810, 999}) {
    EXPECT_TRUE(kd::is_fatal_report_cuda_error(static_cast<CUresult>(code))) << code;
  }
  for (CUresult rc : {CUDA_ERROR_NOT_INITIALIZED,
                      CUDA_ERROR_DEINITIALIZED,
                      CUDA_ERROR_NO_DEVICE,
                      CUDA_ERROR_INVALID_DEVICE,
                      CUDA_ERROR_INVALID_CONTEXT,
                      CUDA_ERROR_MPS_CONNECTION_FAILED,
                      CUDA_ERROR_EXTERNAL_DEVICE}) {
    EXPECT_FALSE(kd::is_fatal_report_cuda_error(rc)) << static_cast<int>(rc);
  }

  // B. Two-credit merge matrix using the real `is_fatal_report_cuda_error` classifier:
  //    - EIO <-> 810 -> 810 in both orders
  //    - {3, 4, 100, 101, 805} <-> 700 -> 700 in both orders
  //    - EIO/911 -> 999 -> 999; 911 -> 700 -> 700; standalone 4 / 911; ordinary first-error wins.
  struct MergeReq : kd::RequestCore {
    std::exception_ptr err;
    std::size_t calls{0};
    void resolved(std::exception_ptr e, bool) noexcept override
    {
      err = std::move(e);
      ++calls;
    }
    void init_two() noexcept { reset_core(4096, 2); }
  };
  auto run_pair = [](auto first_fn, auto second_fn) {
    MergeReq req;
    req.init_two();
    first_fn(req);
    second_fn(req);
    EXPECT_EQ(req.calls, 1U);
    return req.err;
  };
  auto const eio_err = [](MergeReq& r) {
    r.report_error(std::make_error_code(std::errc::io_error), false);
  };
  auto const cuda_err = [](CUresult rc) {
    return [rc](MergeReq& r) {
      r.report_error(std::make_exception_ptr(kx::CudaError(rc, "test")),
                     kd::is_fatal_report_cuda_error(rc));
    };
  };

  EXPECT_EQ(extract_cuda_error(run_pair(eio_err, cuda_err(CUDA_ERROR_MPS_CLIENT_TERMINATED))),
            CUDA_ERROR_MPS_CLIENT_TERMINATED);
  EXPECT_EQ(extract_cuda_error(run_pair(cuda_err(CUDA_ERROR_MPS_CLIENT_TERMINATED), eio_err)),
            CUDA_ERROR_MPS_CLIENT_TERMINATED);
  for (CUresult low : {CUDA_ERROR_NOT_INITIALIZED,
                       CUDA_ERROR_DEINITIALIZED,
                       CUDA_ERROR_NO_DEVICE,
                       CUDA_ERROR_INVALID_DEVICE,
                       CUDA_ERROR_MPS_CONNECTION_FAILED,
                       CUDA_ERROR_EXTERNAL_DEVICE}) {
    EXPECT_EQ(extract_cuda_error(run_pair(cuda_err(low), cuda_err(CUDA_ERROR_ILLEGAL_ADDRESS))),
              CUDA_ERROR_ILLEGAL_ADDRESS);
    EXPECT_EQ(extract_cuda_error(run_pair(cuda_err(CUDA_ERROR_ILLEGAL_ADDRESS), cuda_err(low))),
              CUDA_ERROR_ILLEGAL_ADDRESS);
  }
  EXPECT_EQ(extract_cuda_error(run_pair(eio_err, cuda_err(CUDA_ERROR_UNKNOWN))),
            CUDA_ERROR_UNKNOWN);
  EXPECT_EQ(extract_cuda_error(
              run_pair(cuda_err(CUDA_ERROR_EXTERNAL_DEVICE), cuda_err(CUDA_ERROR_UNKNOWN))),
            CUDA_ERROR_UNKNOWN);
  EXPECT_EQ(extract_cuda_error(run_pair(cuda_err(CUDA_ERROR_DEINITIALIZED), eio_err)),
            CUDA_ERROR_DEINITIALIZED);
  EXPECT_EQ(extract_cuda_error(run_pair(cuda_err(CUDA_ERROR_EXTERNAL_DEVICE), eio_err)),
            CUDA_ERROR_EXTERNAL_DEVICE);

  // C. Live 2-slot reactor test: Slot A queues gated H2D then EventRecord fails storing 999;
  //    Slot B settles FIRST with (1) truncated EIO or (2) pre-launch 911.
  //    While gate is held: A's staging unborrowable, no overlapping ready or batch terminal.
  //    When gate opens: exact 999 delivered once in both cases!
  for (bool const b_uses_prelaunch_911 : {false, true}) {
    SCOPED_TRACE(b_uses_prelaunch_911 ? "prelaunch_911_then_drained_999" : "eio_then_drained_999");
    constexpr std::size_t block_sz = 64UL << 10;
    PatternFile const file{2 * block_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    if (!b_uses_prelaunch_911) {
      ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(block_sz)), 0);
    }

    ScopedStream stream_a;
    ScopedStream stream_free;
    ScopedPinnedBuffer const pinned_b{block_sz};
    ScopedDeviceBuffer const d0{block_sz};
    ScopedDeviceBuffer const d1{block_sz};
    ScopedDeviceBuffer const d_probe{block_sz};

    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedStreamIsCapturingFault cap_fault;
    ev_record_fault.script.set_target_handle(stream_a.stream);
    ev_record_fault.script.set_error(CUDA_ERROR_UNKNOWN, /*max_failures=*/1);
    if (b_uses_prelaunch_911) {
      // Slice 0 passes capture check #1 and launches gated H2D holding the sole staging block;
      // Slice 1 (pinned dual-target, 0 staging blocks needed) hits capture check #2 -> pre-launch
      // 911 without launching DMA!
      cap_fault.script.set_target_handle(stream_a.stream);
      cap_fault.script.set_error(CUDA_ERROR_EXTERNAL_DEVICE, /*max_failures=*/1, /*on_call=*/2);
    }

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f11-live"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(stream_a.stream);
    ASSERT_TRUE(gate.wait_entered());

    std::array<kx::ReadSlice, 2> const slices{{
      {{0, block_sz}, nullptr, {}, d0.data(), 1},
      {{block_sz, block_sz}, pinned_b.data(), {}, d1.data(), 2},
    }};
    std::array<kx::ReadSlice, 1> const sl_probe{{{{0, block_sz}, nullptr, {}, d_probe.data(), 3}}};
    DirectReactorRun run;
    DirectReactorRun probe;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_record_fault.script.clear();
      cap_fault.script.clear();
      gate.release();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream_a.stream, 0);
    ASSERT_TRUE(wait_until([&] {
      return ev_record_fault.script.injected_calls.load() >= 1U && run.tasks_remaining() == 1U;
    }));
    // Slot B already settled (tasks_remaining dropped 2 -> 1), while Slot A still holds the sole
    // staging block and gated H2D -> batch must NOT terminate yet!
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{40}));
    EXPECT_EQ(run.terminal_count.load(), 0U);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 0U);

    // Probe requesting 1 block cannot complete while Slot A still owns the sole staging block
    // (holds true for BOTH EIO and pre-launch 911 controls).
    probe.submit(reactor, *local_file, sl_probe, stream_free.stream, 0);
    EXPECT_FALSE(probe.wait(std::chrono::milliseconds{40}));

    gate.release();
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    if (b_uses_prelaunch_911) { EXPECT_EQ(cap_fault.script.injected_calls.load(), 1U); }
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_UNKNOWN);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 0U);

    ASSERT_TRUE(probe.wait(std::chrono::seconds{10}));
    EXPECT_EQ(probe.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_probe.data(), block_sz).data(), 0, block_sz));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, f02_f12_non_primary_scoped_detach_cross_request_and_detach_failures)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  constexpr std::size_t bytes    = 32UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // A. Cross-request isolation (F02): A uses borrowed non-primary C on gated stream; unrelated
  //    pure-HOST request B's ready & terminal callbacks NEVER observe C. After A completes and C
  //    is destroyed, subsequent primary read & reactor shutdown have ZERO touches on C.
  {
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_obs;
    kvikio::test::ScopedEventCreateFault ev_create_obs;
    kvikio::test::ScopedEventDestroyObserver ev_destroy_obs;
    kvikio::test::ScopedMemcpyAsyncFault memcpy_obs;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f02-cross"};
    reactor.start();

    CUcontext raw_non_primary{nullptr};
    {
      ScopedNonPrimaryContext non_primary{0};
      raw_non_primary = non_primary.ctx;
      ev_destroy_obs.watch_ctx.store(reinterpret_cast<std::uintptr_t>(raw_non_primary),
                                     std::memory_order_release);
      ev_destroy_obs.watch_ctx_hits.store(0, std::memory_order_release);
      ScopedStream np_stream;
      ScopedDeviceBuffer const dev_a{bytes};
      AlignedBuffer host_b{4096};
      StreamGate gate;
      gate.enqueue_on(np_stream.stream);
      ASSERT_TRUE(gate.wait_entered());

      std::array<kx::ReadSlice, 1> const sl_a{{{{0, bytes}, nullptr, {}, dev_a.data(), 1}}};
      std::array<kx::ReadSlice, 1> const sl_b{{{{0, 4096}, host_b.data(), {}, nullptr, 2}}};
      DirectReactorRun run_a;
      DirectReactorRun run_b;
      auto const detached = [&] {
        CUcontext cur{nullptr};
        return cuda.CtxGetCurrent(&cur) == CUDA_SUCCESS && cur == nullptr;
      };
      bool a_ready_detached = false;
      bool a_done_detached  = false;
      bool b_ready_detached = false;
      bool b_done_detached  = false;
      run_a.on_ready_hook   = [&](auto) { a_ready_detached = detached(); };
      run_a.on_done_hook    = [&] { a_done_detached = detached(); };
      run_b.on_ready_hook   = [&](auto) { b_ready_detached = detached(); };
      run_b.on_done_hook    = [&] { b_done_detached = detached(); };
      bool np_settled       = false;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        gate.release();
        if (!np_settled) { reactor.shutdown(); }
      });

      run_a.submit(reactor, *local_file, sl_a, np_stream.stream, 0, kx::IoPriority::HIGH);
      ASSERT_TRUE(wait_until([&] {
        return batch_obs.script.completed_calls.load() + memcpy_obs.script.completed_calls.load() >=
               1U;
      }));

      // While A's H2D is still pending on C, submit pure-HOST request B on the same worker.
      run_b.submit(reactor, *local_file, sl_b, nullptr, -1);
      ASSERT_TRUE(run_b.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run_b.error, nullptr);
      EXPECT_TRUE(b_ready_detached);
      EXPECT_TRUE(b_done_detached);
      EXPECT_TRUE(holds_pattern(host_b.data(), 0, 4096));

      gate.release();
      ASSERT_TRUE(run_a.wait(std::chrono::seconds{10}));
      np_settled = true;
      EXPECT_EQ(run_a.terminal_count.load(), 1U);
      EXPECT_EQ(run_a.error, nullptr);
      EXPECT_FALSE(run_a.stopped);
      EXPECT_TRUE(a_ready_detached);
      EXPECT_TRUE(a_done_detached);
      EXPECT_EQ(ev_destroy_obs.watch_ctx_hits.load(), 1U);
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_a.data(), bytes).data(), 0, bytes));
    }  // `non_primary` destroyed immediately after A's terminal callback while reactor stays live!

    // Watch C: subsequent primary GPU read + reactor shutdown MUST have ZERO touches on C.
    ctx_set_obs.watch_ctx.store(reinterpret_cast<std::uintptr_t>(raw_non_primary),
                                std::memory_order_release);
    ctx_set_obs.watch_hits.store(0, std::memory_order_release);
    ev_create_obs.watch_ctx.store(reinterpret_cast<std::uintptr_t>(raw_non_primary),
                                  std::memory_order_release);
    ev_create_obs.watch_ctx_hits.store(0, std::memory_order_release);
    ev_destroy_obs.watch_ctx.store(reinterpret_cast<std::uintptr_t>(raw_non_primary),
                                   std::memory_order_release);
    ev_destroy_obs.watch_ctx_hits.store(0, std::memory_order_release);

    ScopedStream prim_stream;
    ScopedDeviceBuffer const dev_p{bytes};
    std::array<kx::ReadSlice, 1> const sl_p{{{{0, bytes}, nullptr, {}, dev_p.data(), 3}}};
    DirectReactorRun run_p;
    kvikio::detail::ScopeExit stop_outer([&]() noexcept { reactor.shutdown(); });
    run_p.submit(reactor, *local_file, sl_p, prim_stream.stream, 0);
    ASSERT_TRUE(run_p.wait(std::chrono::seconds{5}));
    EXPECT_FALSE(run_p.stopped);
    EXPECT_EQ(run_p.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_p.data(), bytes).data(), 0, bytes));
    reactor.shutdown();

    EXPECT_EQ(ctx_set_obs.watch_hits.load(), 0U);
    EXPECT_EQ(ev_create_obs.watch_ctx_hits.load(), 0U);
    EXPECT_EQ(ev_destroy_obs.watch_ctx_hits.load(), 0U);
  }

  // B. CtxSetCurrent(C) failing with and without actually switching still detaches C before
  //    callbacks and never leaves C bound.
  for (bool const switched_before_error : {false, true}) {
    SCOPED_TRACE(switched_before_error);
    ScopedNonPrimaryContext non_primary{0};
    ScopedStream np_stream;
    ScopedDeviceBuffer const dev_buf{bytes};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedCtxPopCurrentFault ctx_pop_obs;
    ctx_set_fault.script.set_target_handle(non_primary.ctx);
    ctx_set_fault.script.set_error(
      CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1, /*on_call=*/0, switched_before_error);

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f02-bindfail"};
    reactor.start();

    std::atomic<bool> cb_saw_c{false};
    DirectReactorRun run;
    run.on_done_hook = [&]() {
      CUcontext cur{nullptr};
      if (cuda.CtxGetCurrent(&cur) == CUDA_SUCCESS && cur == non_primary.ctx) {
        cb_saw_c.store(true, std::memory_order_release);
      }
    };
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.script.clear();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, np_stream.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_INVALID_CONTEXT);
    EXPECT_FALSE(cb_saw_c.load());
    EXPECT_EQ(ctx_pop_obs.script.total_calls.load(), 0U);
    EXPECT_GE(ctx_set_fault.null_total_calls.load(), 1U);
    reactor.shutdown();
  }

  // C. F12 detach failure (`cuCtxSetCurrent(nullptr)` -> 201 or 999) injected at:
  //    (1) initial NOT_READY poll (deferred detach error checked by EventQuery==SUCCESS AND
  //        StreamQuery==SUCCESS fallback)
  //    (2) terminal completion poll
  //    on both pure-device and dual-target slices -> waits for DMA stop, delivers valid HOST,
  //    suppresses affected DEVICE (0), single terminal exact code, 0 extra CtxPopCurrent.
  enum class DetachPhase { DEFERRED_EVENT_OK, DEFERRED_STREAM_OK, TERMINAL_POLL };
  for (bool const dual_target : {false, true}) {
    for (CUresult const detach_code : {CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_UNKNOWN}) {
      for (auto const phase : {DetachPhase::DEFERRED_EVENT_OK,
                               DetachPhase::DEFERRED_STREAM_OK,
                               DetachPhase::TERMINAL_POLL}) {
        SCOPED_TRACE(testing::Message()
                     << "dual=" << dual_target << " rc=" << static_cast<int>(detach_code)
                     << " phase=" << static_cast<int>(phase));
        ScopedNonPrimaryContext non_primary{0};
        ScopedStream np_stream;
        ScopedPinnedBuffer const host_buf{bytes};
        ScopedDeviceBuffer const dev_buf{bytes};

        auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
        kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
        kvikio::test::ScopedCtxPopCurrentFault ctx_pop_obs;
        kvikio::test::ScopedEventQueryFault ev_query_fault;
        kvikio::test::ScopedStreamQueryFault stream_query;
        stream_query.script.set_target_handle(np_stream.stream);
        std::size_t queries_before_release = 0;

        if (phase == DetachPhase::DEFERRED_EVENT_OK || phase == DetachPhase::DEFERRED_STREAM_OK) {
          // First detach (right after start_device_copy while gate holds DMA) fails once.
          ctx_set_fault.null_script.set_error(detach_code, /*max_failures=*/1, /*on_call=*/1);
        }

        kd::ReactorConfig cfg;
        cfg.use_direct_io       = true;
        cfg.device_id           = 0;
        cfg.staging_blocks      = staging.blocks_for_reactor(0);
        cfg.staging_block_bytes = staging.block_bytes();
        kd::IoUringReactor reactor{cfg, "kv-f12-detach"};
        reactor.start();

        StreamGate gate;
        gate.enqueue_on(np_stream.stream);
        ASSERT_TRUE(gate.wait_entered());

        AlignedBuffer plug_buf{4096};
        std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 99}}};
        WorkerPlug plug;
        DirectReactorRun run_plug;
        run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };

        std::array<kx::ReadSlice, 1> const slices{
          {{{0, bytes}, dual_target ? host_buf.data() : nullptr, {}, dev_buf.data(), 17}}};
        DirectReactorRun run;
        kvikio::detail::ScopeExit cleanup([&]() noexcept {
          ctx_set_fault.null_script.clear();
          ev_query_fault.script.clear();
          plug.release();
          gate.release();
          reactor.shutdown();
        });

        run.submit(reactor, *local_file, slices, np_stream.stream, 0, kx::IoPriority::HIGH);

        std::size_t ev_calls_before_terminal = 0;
        if (phase == DetachPhase::TERMINAL_POLL) {
          // Wait for at least one NOT_READY poll, then freeze the worker thread via WorkerPlug so
          // DMA finishes cleanly before arming the one-shot terminal detach fault (zero race with
          // NOT_READY polls).
          ASSERT_TRUE(wait_until([&] { return ev_query_fault.script.total_calls.load() >= 1U; }));
          run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
          ASSERT_TRUE(plug.wait_entered());
          gate.release();
          ASSERT_EQ(cuda.StreamSynchronize(np_stream.stream), CUDA_SUCCESS);
          ev_calls_before_terminal = ev_query_fault.script.total_calls.load();
          ctx_set_fault.null_script.set_error(detach_code, /*max_failures=*/1);
          plug.release();
          ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));
        } else {
          ASSERT_TRUE(
            wait_until([&] { return ctx_set_fault.null_script.injected_calls.load() >= 1U; }));
          // While gate is still closed, deferred detach error MUST NOT prematurely release/settle!
          EXPECT_FALSE(run.wait(std::chrono::milliseconds{40}));
          EXPECT_EQ(run.terminal_count.load(), 0U);
          if (phase == DetachPhase::DEFERRED_STREAM_OK) {
            // Force EventQuery to return non-terminal 999 so completion goes via
            // StreamQuery==SUCCESS.
            ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
            ASSERT_TRUE(wait_until([&] {
              return ev_query_fault.script.injected_calls.load() > 0 &&
                     stream_query.script.matched_calls.load() > 0;
            }));
            queries_before_release = stream_query.script.completed_calls.load();
          }
          gate.release();
        }

        ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
        EXPECT_EQ(run.terminal_count.load(), 1U);
        EXPECT_EQ(ctx_set_fault.null_script.injected_calls.load(), 1U);
        if (phase == DetachPhase::TERMINAL_POLL) {
          EXPECT_GE(ev_query_fault.script.total_calls.load(), ev_calls_before_terminal + 1U);
        }
        if (phase == DetachPhase::DEFERRED_STREAM_OK) {
          EXPECT_GT(stream_query.script.completed_calls.load(), queries_before_release);
        }
        EXPECT_EQ(extract_cuda_error(run.error), detach_code);
        EXPECT_EQ(ctx_pop_obs.script.total_calls.load(), 0U);
        EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 0U);
        if (dual_target) {
          ASSERT_EQ(run.ready_count(kx::MemoryKind::HOST), 1U);
          EXPECT_TRUE(holds_pattern(host_buf.data(), 0, bytes));
        } else {
          EXPECT_TRUE(run.ready_log.empty());
        }
        reactor.shutdown();
      }
    }
  }

  // C2. F12 multi-slice independent-target preservation: slice 0 completes & delivers DEVICE on
  //     non-primary context; slice 1 then fails detach -> slice 0's prior DEVICE notification and
  //     data remain valid while slice 1's DEVICE is suppressed and exact detach_code is delivered.
  {
    ScopedNonPrimaryContext non_primary{0};
    ScopedStream np_stream;
    ScopedDeviceBuffer const d0{bytes};
    ScopedDeviceBuffer const d1{bytes};
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f12-multi"};
    reactor.start();

    std::array<kx::ReadSlice, 2> const slices{{
      {{0, bytes}, nullptr, {}, d0.data(), 101},
      {{bytes, bytes}, nullptr, {}, d1.data(), 102},
    }};
    DirectReactorRun run;
    // Arm one-shot detach failure right after slice 0 legitimately delivers DEVICE.
    run.on_ready_hook = [&](std::span<kx::ReadyChunk const> batch) {
      for (auto const& c : batch) {
        if (c.slice_index == 0 && c.memory_kind == kx::MemoryKind::DEVICE) {
          ctx_set_fault.null_script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);
        }
      }
    };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.null_script.clear();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, np_stream.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(ctx_set_fault.null_script.injected_calls.load(), 1U);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_INVALID_CONTEXT);
    EXPECT_EQ(run.ready_count(0, kx::MemoryKind::DEVICE), 1U);
    EXPECT_EQ(run.ready_count(1, kx::MemoryKind::DEVICE), 0U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // D. Error-teardown detach(999) upgrades ordinary op error (OOM=2) to 999, while preserving
  //    top-tier op error (700) over detach(999) (F11 + F12).
  for (CUresult const op_err : {CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_ILLEGAL_ADDRESS}) {
    SCOPED_TRACE(static_cast<int>(op_err));
    ScopedNonPrimaryContext non_primary{0};
    ScopedStream np_stream;
    ScopedDeviceBuffer const dev_buf{bytes};

    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    ev_record_fault.script.set_target_handle(np_stream.stream);
    ev_record_fault.script.set_error(op_err, /*max_failures=*/1);
    ctx_set_fault.null_script.set_error(CUDA_ERROR_UNKNOWN);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f12-upg"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.null_script.clear();
      ev_record_fault.script.clear();
      (void)cuda.StreamSynchronize(np_stream.stream);
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, np_stream.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(ev_record_fault.script.injected_calls.load(), 1U);
    EXPECT_GE(ctx_set_fault.null_script.injected_calls.load(), 1U);
    CUresult const expected =
      (op_err == CUDA_ERROR_OUT_OF_MEMORY) ? CUDA_ERROR_UNKNOWN : CUDA_ERROR_ILLEGAL_ADDRESS;
    EXPECT_EQ(extract_cuda_error(run.error), expected);
    ctx_set_fault.null_script.clear();
    // Simulated context-dead 700 settles without draining `np_stream.stream`; synchronize real DMA
    // before shutting down reactor or freeing `staging`/`dev_buf`/`np_stream`/`non_primary`.
    ASSERT_EQ(cuda.StreamSynchronize(np_stream.stream), CUDA_SUCCESS);
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, stream_routing_and_capture_rejection_on_worker)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  constexpr std::size_t total_sz = 2 * block_sz;
  PatternFile const file{total_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // A. nullptr, CU_STREAM_LEGACY, and unbridged CU_STREAM_PER_THREAD route strictly to MemcpyAsync
  //    with 0 MemcpyBatchAsync calls; named stream uses batch when available.
  {
    ScopedStream named_stream;
    ScopedDeviceBuffer const dev_buf{total_sz};
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{total_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-stream-route"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, total_sz}, nullptr, {}, dev_buf.data(), 1}}};
    for (CUstream s : {static_cast<CUstream>(nullptr), CU_STREAM_LEGACY, CU_STREAM_PER_THREAD}) {
      async_obs.script.reset_counters();
      batch_obs.script.reset_counters();
      DirectReactorRun run;
      bool settled = false;
      kvikio::detail::ScopeExit stop([&]() noexcept {
        if (!settled) { reactor.shutdown(); }
      });
      run.submit(reactor, *local_file, slices, s, 0);
      ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
      settled = true;
      EXPECT_EQ(run.error, nullptr);
      EXPECT_EQ(batch_obs.script.total_calls.load(), 0U);
      EXPECT_GE(async_obs.script.total_calls.load(), 1U);
      EXPECT_TRUE(
        holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));
    }

    async_obs.script.reset_counters();
    batch_obs.script.reset_counters();
    DirectReactorRun run_named;
    kvikio::detail::ScopeExit stop_named([&]() noexcept { reactor.shutdown(); });
    run_named.submit(reactor, *local_file, slices, named_stream.stream, 0);
    ASSERT_TRUE(run_named.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_named.error, nullptr);
    if (batch_obs.has_batch_api()) {
      EXPECT_GE(batch_obs.script.total_calls.load(), 1U);
    } else {
      EXPECT_GE(async_obs.script.total_calls.load(), 1U);
    }
    reactor.shutdown();
  }

  // B. Capture rejection on worker: ACTIVE, INVALIDATED, borrowed non-primary capture, and
  //    2nd-slice capture query failure -> 0 H2D on affected slice, slice 0 notification kept,
  //    slice 1 sentinel untouched, exact CudaError, sole staging block reusable.
  enum class CapCase {
    ACTIVE,
    INVALIDATED,
    BORROWED_ACTIVE,
    BORROWED_INVALIDATED,
    SECOND_SLICE_QUERY_FAIL,
  };
  for (auto const mode : {CapCase::ACTIVE,
                          CapCase::INVALIDATED,
                          CapCase::BORROWED_ACTIVE,
                          CapCase::BORROWED_INVALIDATED,
                          CapCase::SECOND_SLICE_QUERY_FAIL}) {
    SCOPED_TRACE(static_cast<int>(mode));
    bool const borrowed =
      (mode == CapCase::BORROWED_ACTIVE || mode == CapCase::BORROWED_INVALIDATED);
    // Create primary-context reuse resources BEFORE activating any borrowed non-primary context,
    // so `non_primary` can be destroyed BEFORE `reuse` executes on primary context (R:5223).
    ScopedStream ok_stream;
    ScopedDeviceBuffer const d_reuse{block_sz};

    std::optional<ScopedNonPrimaryContext> non_primary;
    if (borrowed) { non_primary.emplace(0); }
    std::optional<ScopedStream> stream;
    stream.emplace();
    std::optional<ScopedDeviceBuffer> d0;
    d0.emplace(block_sz);
    std::optional<ScopedDeviceBuffer> d1;
    d1.emplace(block_sz);
    fill_device_sync(d0->data(), 0xAA, block_sz);
    fill_device_sync(d1->data(), 0xBB, block_sz);

    kvikio::test::ScopedStreamIsCapturingFault cap_fault;
    kvikio::test::ScopedEventCreateFault ev_create_obs;
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;

    ScopedStreamCapture capture;
    if (mode == CapCase::ACTIVE || mode == CapCase::BORROWED_ACTIVE) {
      ASSERT_EQ(capture.begin(stream->stream), CUDA_SUCCESS);
    } else if (mode == CapCase::INVALIDATED || mode == CapCase::BORROWED_INVALIDATED) {
      cap_fault.script.set_target_handle(stream->stream);
      cap_fault.override_status.store(static_cast<int>(CU_STREAM_CAPTURE_STATUS_INVALIDATED),
                                      std::memory_order_release);
    } else {
      cap_fault.script.set_target_handle(stream->stream);
      cap_fault.script.set_error(CUDA_ERROR_STREAM_CAPTURE_ISOLATION,
                                 /*max_failures=*/1,
                                 /*on_call=*/2);
    }

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-cap-rej"};
    reactor.start();

    std::array<kx::ReadSlice, 2> const two_slices{{
      {{0, block_sz}, nullptr, {}, d0->data(), 1},
      {{block_sz, block_sz}, nullptr, {}, d1->data(), 2},
    }};
    std::array<kx::ReadSlice, 1> const one_slice{{{{0, block_sz}, nullptr, {}, d0->data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_reuse{{{{0, block_sz}, nullptr, {}, d_reuse.data(), 9}}};
    DirectReactorRun run;
    DirectReactorRun reuse;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      cap_fault.script.clear();
      (void)capture.end();
      reactor.shutdown();
    });

    if (mode == CapCase::SECOND_SLICE_QUERY_FAIL) {
      run.submit(reactor, *local_file, two_slices, stream->stream, 0);
      ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run.terminal_count.load(), 1U);
      EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_STREAM_CAPTURE_ISOLATION);
      EXPECT_EQ(run.ready_count(0, kx::MemoryKind::DEVICE), 1U);
      EXPECT_EQ(run.ready_count(1, kx::MemoryKind::DEVICE), 0U);
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0->data(), block_sz).data(), 0, block_sz));
      auto const untouched = copy_device_elsewhere(d1->data(), block_sz);
      EXPECT_TRUE(
        std::all_of(untouched.begin(), untouched.end(), [](auto b) { return b == 0xBB; }));
    } else {
      run.submit(reactor, *local_file, one_slice, stream->stream, 0, kx::IoPriority::HIGH);
      ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run.terminal_count.load(), 1U);
      EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
      EXPECT_EQ(ev_create_obs.script.total_calls.load(), 0U);
      EXPECT_EQ(async_obs.script.total_calls.load() + batch_obs.script.total_calls.load(), 0U);
      if (borrowed) { EXPECT_GE(ctx_set_obs.null_total_calls.load(), 1U); }
      auto const untouched = copy_device_elsewhere(d0->data(), block_sz);
      EXPECT_TRUE(
        std::all_of(untouched.begin(), untouched.end(), [](auto b) { return b == 0xAA; }));
    }

    (void)capture.end();
    cap_fault.script.clear();
    cap_fault.override_status.store(-1, std::memory_order_release);

    // Destroy borrowed non-primary context & its allocations BEFORE verifying post-destroy
    // isolation on an unrelated HOST callback + primary-context GPU reuse (R:5223).
    CUcontext const destroyed_np_ctx = borrowed ? non_primary->ctx : nullptr;
    d1.reset();
    d0.reset();
    stream.reset();
    non_primary.reset();

    if (borrowed) {
      std::vector<std::uint8_t> h_chk(4096, 0xCC);
      std::array<kx::ReadSlice, 1> const sl_h{{{{0, 4096}, h_chk.data(), {}, nullptr, 77}}};
      std::atomic<bool> hook_ran{false};
      std::atomic<int> ctx_get_rc{-1};
      std::atomic<std::uintptr_t> seen_ctx{0};
      DirectReactorRun host_chk;
      bool host_settled = false;
      kvikio::detail::ScopeExit stop_host([&]() noexcept {
        if (!host_settled) { reactor.shutdown(); }
      });
      host_chk.on_ready_hook = [&](std::span<kx::ReadyChunk const>) {
        CUcontext cur{nullptr};
        auto const rc = kvikio::cudaAPI::instance().CtxGetCurrent(&cur);
        ctx_get_rc.store(static_cast<int>(rc), std::memory_order_relaxed);
        seen_ctx.store(reinterpret_cast<std::uintptr_t>(cur), std::memory_order_relaxed);
        hook_ran.store(true, std::memory_order_release);
      };
      host_chk.submit(reactor, *local_file, sl_h, nullptr, -1);
      ASSERT_TRUE(host_chk.wait(std::chrono::seconds{5}));
      host_settled = true;
      EXPECT_EQ(host_chk.error, nullptr);
      EXPECT_TRUE(hook_ran.load(std::memory_order_acquire));
      EXPECT_EQ(ctx_get_rc.load(std::memory_order_relaxed), static_cast<int>(CUDA_SUCCESS));
      EXPECT_NE(seen_ctx.load(std::memory_order_relaxed),
                reinterpret_cast<std::uintptr_t>(destroyed_np_ctx));
    }

    // Sole staging block MUST be immediately reusable on primary context after `non_primary` died.
    reuse.submit(reactor, *local_file, sl_reuse, ok_stream.stream, 0);
    ASSERT_TRUE(reuse.wait(std::chrono::seconds{5}));
    EXPECT_EQ(reuse.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_reuse.data(), block_sz).data(), 0, block_sz));
    reactor.shutdown();
  }
}

// =================================================================================================
// 2. D1 Context Table, Ownership, Event Pool & F13 No-Staging Precedence
// =================================================================================================

TEST_F(IoUringGpuReactorTest, d1_sparse_63_overflow_64_grouped_high_ordinal_and_ownership_cleanup)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  constexpr std::size_t bytes    = 16UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // A. Ungrouped sparse ordinal 63 (cached in 64-entry direct table) + overflow ordinal 64 (slot-
  //    owned single retain + one-shot event destroyed strictly BEFORE release) + two interleaved
  //    overflow-64 slots where finishing slot 0 does not disturb gated slot 1.
  {
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{2 * block_sz, block_sz}, 1);

    kvikio::test::ScopedDeviceGetFault dev_get;
    dev_get.remap_min_ordinal.store(1, std::memory_order_release);
    dev_get.remap_to.store(0, std::memory_order_release);

    std::atomic<int> order_seq{0};
    kvikio::test::ScopedDevicePrimaryCtxRetainFault retain_obs;
    kvikio::test::ScopedDevicePrimaryCtxReleaseFault release_obs;
    kvikio::test::ScopedEventCreateFault ev_create_obs;
    kvikio::test::ScopedEventDestroyObserver ev_destroy_obs;
    release_obs.order_seq    = &order_seq;
    ev_destroy_obs.order_seq = &order_seq;

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;  // ungrouped
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-d1-sparse63"};
    reactor.start();

    ScopedStream s0;
    ScopedStream s1;
    ScopedDeviceBuffer const d0{bytes};
    ScopedDeviceBuffer const d1{bytes};

    // 1) Sparse ordinal 63 caches once and reuses both primary ctx & pooled event across reads.
    std::array<kx::ReadSlice, 1> const sl0{{{{0, bytes}, nullptr, {}, d0.data(), 1}}};
    for (int i = 0; i < 2; ++i) {
      DirectReactorRun r;
      bool settled = false;
      kvikio::detail::ScopeExit stop([&]() noexcept {
        if (!settled) { reactor.shutdown(); }
      });
      r.submit(reactor, *local_file, sl0, s0.stream, /*device_id=*/63);
      ASSERT_TRUE(r.wait(std::chrono::seconds{5}));
      settled = true;
      EXPECT_EQ(r.error, nullptr);
    }
    EXPECT_EQ(retain_obs.success_calls.load(), 1U);
    EXPECT_EQ(release_obs.script.total_calls.load(), 0U);
    EXPECT_EQ(ev_create_obs.success_calls.load(), 1U);
    EXPECT_EQ(ev_destroy_obs.total_calls.load(), 0U);

    // 2) Two interleaved overflow-64 slots: slot A gated on s0, slot B runs & finishes on s1.
    //    Slot B must release ONLY its own retain after destroying its one-shot event; slot A stays
    //    retained until gate opens.
    StreamGate gate;
    std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, nullptr, {}, d1.data(), 2}}};
    DirectReactorRun r_a;
    DirectReactorRun r_b;
    kvikio::detail::ScopeExit stop_all([&]() noexcept {
      gate.release();
      reactor.shutdown();
    });
    gate.enqueue_on(s0.stream);
    ASSERT_TRUE(gate.wait_entered());

    r_a.submit(reactor, *local_file, sl0, s0.stream, /*device_id=*/64);
    ASSERT_TRUE(wait_until([&] { return retain_obs.success_calls.load() >= 2U; }));
    EXPECT_EQ(release_obs.script.total_calls.load(), 0U);

    r_b.submit(reactor, *local_file, sl1, s1.stream, /*device_id=*/64);
    ASSERT_TRUE(r_b.wait(std::chrono::seconds{5}));
    EXPECT_EQ(r_b.error, nullptr);
    EXPECT_EQ(retain_obs.success_calls.load(), 3U);        // 1 (ord 63) + 2 (ord 64 x 2)
    EXPECT_EQ(release_obs.script.total_calls.load(), 1U);  // only slot B released
    EXPECT_EQ(ev_destroy_obs.total_calls.load(), 1U);
    EXPECT_LT(ev_destroy_obs.last_seq.load(), release_obs.last_seq.load());
    EXPECT_FALSE(r_a.wait(std::chrono::milliseconds{30}));

    gate.release();
    ASSERT_TRUE(r_a.wait(std::chrono::seconds{5}));
    EXPECT_EQ(r_a.error, nullptr);
    EXPECT_EQ(release_obs.script.total_calls.load(), 2U);
    EXPECT_EQ(ev_destroy_obs.total_calls.load(), 2U);
    EXPECT_LT(ev_destroy_obs.last_seq.load(), release_obs.last_seq.load());

    // 2b) F04 overflow ordinal 64 with a NON-PRIMARY stream: temporary probe primary-context
    //     retain (`acquire_primary(64)`) MUST be released in-place BEFORE DMA completes, and NO
    //     second `DevicePrimaryCtxRelease` may fire when the non-primary slot finishes!
    {
      ScopedNonPrimaryContext non_primary{0};
      ScopedStream np_stream;
      ScopedDeviceBuffer const d_np{bytes};
      StreamGate np_gate;
      std::array<kx::ReadSlice, 1> const sl_np{{{{0, bytes}, nullptr, {}, d_np.data(), 3}}};
      DirectReactorRun r_np;
      bool np_settled = false;
      kvikio::detail::ScopeExit stop_np([&]() noexcept {
        np_gate.release();
        if (!np_settled) { reactor.shutdown(); }
      });
      np_gate.enqueue_on(np_stream.stream);
      ASSERT_TRUE(np_gate.wait_entered());

      auto const retain_before  = retain_obs.success_calls.load();
      auto const release_before = release_obs.script.total_calls.load();
      auto const ev_dest_before = ev_destroy_obs.total_calls.load();
      r_np.submit(reactor, *local_file, sl_np, np_stream.stream, /*device_id=*/64);
      ASSERT_TRUE(wait_until([&] {
        return retain_obs.success_calls.load() == retain_before + 1U &&
               release_obs.script.total_calls.load() == release_before + 1U;
      }));
      // Still gated: probe retain was already balanced in-place while DMA is still in flight!
      EXPECT_FALSE(r_np.wait(std::chrono::milliseconds{30}));
      EXPECT_EQ(ev_destroy_obs.total_calls.load(), ev_dest_before);

      np_gate.release();
      ASSERT_TRUE(r_np.wait(std::chrono::seconds{5}));
      np_settled = true;
      EXPECT_EQ(r_np.error, nullptr);
      EXPECT_EQ(retain_obs.success_calls.load(), retain_before + 1U);
      EXPECT_EQ(release_obs.script.total_calls.load(), release_before + 1U);  // no double-release!
      EXPECT_EQ(ev_destroy_obs.total_calls.load(), ev_dest_before + 1U);  // one-shot event freed
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_np.data(), bytes).data(), 0, bytes));
    }

    // 3) Shutdown scans full 0..63 table: destroys cached event for 63 strictly BEFORE
    // releasing 63.
    reactor.shutdown();
    EXPECT_EQ(retain_obs.success_calls.load(), 4U);
    EXPECT_EQ(release_obs.script.total_calls.load(), 4U);
    EXPECT_EQ(ev_destroy_obs.total_calls.load(), 4U);
    EXPECT_LT(ev_destroy_obs.last_seq.load(), release_obs.last_seq.load());
  }

  // B. Grouped high ordinal (device_id = 70 >= 64) uses fixed 1-entry 1-bucket cache; startup bind
  //    failure rolls back retain cleanly.
  {
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);

    kvikio::test::ScopedDeviceGetFault dev_get;
    dev_get.remap_min_ordinal.store(1, std::memory_order_release);
    dev_get.remap_to.store(0, std::memory_order_release);

    std::atomic<int> order_seq{0};
    kvikio::test::ScopedDevicePrimaryCtxRetainFault retain_obs;
    kvikio::test::ScopedDevicePrimaryCtxReleaseFault release_obs;
    kvikio::test::ScopedEventCreateFault ev_create_obs;
    kvikio::test::ScopedEventDestroyObserver ev_destroy_obs;
    release_obs.order_seq    = &order_seq;
    ev_destroy_obs.order_seq = &order_seq;

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 70;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-d1-grp70"};
    reactor.start();

    ScopedStream s;
    ScopedDeviceBuffer const d{bytes};
    std::array<kx::ReadSlice, 1> const sl{{{{0, bytes}, nullptr, {}, d.data(), 1}}};
    for (int i = 0; i < 2; ++i) {
      DirectReactorRun r;
      bool settled = false;
      kvikio::detail::ScopeExit stop([&]() noexcept {
        if (!settled) { reactor.shutdown(); }
      });
      r.submit(reactor, *local_file, sl, s.stream, /*device_id=*/70);
      ASSERT_TRUE(r.wait(std::chrono::seconds{5}));
      settled = true;
      EXPECT_EQ(r.error, nullptr);
    }
    kvikio::detail::ScopeExit stop_outer([&]() noexcept { reactor.shutdown(); });
    EXPECT_EQ(retain_obs.success_calls.load(), 1U);
    EXPECT_EQ(ev_create_obs.success_calls.load(), 1U);
    EXPECT_EQ(release_obs.script.total_calls.load(), 0U);

    reactor.shutdown();
    EXPECT_EQ(release_obs.script.total_calls.load(), 1U);
    EXPECT_EQ(ev_destroy_obs.total_calls.load(), 1U);
    EXPECT_LT(ev_destroy_obs.last_seq.load(), release_obs.last_seq.load());
  }

  // C. Startup bind failure on grouped staged worker (single reactor & multi-worker transport)
  //    fails cleanly, rolls back worker 0 & retains, and triggers worker_exited() (R:3123).
  {
    struct ExitCounter final : kd::WorkerExitListener {
      std::atomic<std::size_t> exits{0};
      void worker_exited() noexcept override { exits.fetch_add(1, std::memory_order_acq_rel); }
    };
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    {
      ExitCounter exit_counter;
      kvikio::test::ScopedDevicePrimaryCtxRetainFault retain_obs;
      kvikio::test::ScopedDevicePrimaryCtxReleaseFault release_obs;
      kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
      ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
      ctx_set_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT);

      kd::ReactorConfig cfg;
      cfg.use_direct_io       = true;
      cfg.device_id           = 0;
      cfg.staging_blocks      = staging.blocks_for_reactor(0);
      cfg.staging_block_bytes = staging.block_bytes();
      kd::IoUringReactor reactor{cfg, "kv-d1-startfail", &exit_counter};
      EXPECT_THROW(reactor.start(), kx::CudaError);
      EXPECT_EQ(exit_counter.exits.load(), 1U);
      EXPECT_EQ(retain_obs.success_calls.load(), release_obs.script.total_calls.load());
    }
    // A later member allocation may fail before the worker constructor returns. Only the
    // already-constructed cache (not the worker destructor) can release this primary.
    {
      kvikio::test::ScopedDevicePrimaryCtxRetainFault retain;
      kvikio::test::ScopedDevicePrimaryCtxReleaseFault release;
      auto const build = [] {
        kd::WorkerCudaContextCache cache{0, true};
        ASSERT_EQ(cache.bind_primary(0).rc, CUDA_SUCCESS);
        throw std::bad_alloc{};
      };
      auto& cuda = kvikio::cudaAPI::instance();
      ASSERT_EQ(cuda.CtxPushCurrent(primary_ctx.ctx), CUDA_SUCCESS);
      EXPECT_THROW(build(), std::bad_alloc);
      EXPECT_EQ(retain.success_calls.load(), 1U);
      EXPECT_EQ(release.script.total_calls.load(), 1U);
      CUcontext current{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&current), CUDA_SUCCESS);
      EXPECT_EQ(current, primary_ctx.ctx);
    }
    // Multi-worker grouped IoUringTransport: worker 0 starts & binds, worker 1 fails bind -> both
    // workers exit cleanly and retains balance.
    {
      auto& cuda = kvikio::cudaAPI::instance();
      void* slab = nullptr;
      ASSERT_EQ(cuda.MemHostAlloc(&slab, 2 * block_sz, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
      kvikio::detail::ScopeExit free_slab([&]() noexcept { (void)cuda.MemFreeHost(slab); });
      auto* const base = static_cast<std::uint8_t*>(slab);

      ExitCounter exit_counter;
      kvikio::test::ScopedDevicePrimaryCtxRetainFault retain_obs;
      kvikio::test::ScopedDevicePrimaryCtxReleaseFault release_obs;
      kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
      ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
      ctx_set_fault.script.set_error(
        CUDA_ERROR_CONTEXT_IS_DESTROYED, /*max_failures=*/1, /*on_call=*/2);

      kx::IoUringOptions uring_opts;
      kx::HostStagingOptions top_staging;
      kx::ReactorGroup group;
      group.device_id                 = 0;
      group.num_read_reactors         = 2;
      group.host_staging              = kx::HostStagingOptions{};
      group.host_staging->block_bytes = block_sz;
      group.host_staging->blocks      = {base, base + block_sz};
      std::array<kx::ReactorGroup, 1> const groups{group};
      try {
        kd::IoUringTransport transport{uring_opts, top_staging, groups, &exit_counter};
        ADD_FAILURE() << "expected CudaError when grouped transport worker 1 fails startup bind";
      } catch (kx::CudaError const& e) {
        EXPECT_EQ(e.code(), CUDA_ERROR_CONTEXT_IS_DESTROYED);
      }
      EXPECT_EQ(exit_counter.exits.load(), 2U);
      EXPECT_EQ(retain_obs.success_calls.load(), release_obs.script.total_calls.load());
    }
  }

  // D. Direct WorkerCudaContextCache unit invariants (R:3482): single-call `cuCtxSetCurrent`
  //    switching (0 push/pop), deferred release until `release_all()`, driver-dead clears without
  //    release, non-driver-dead bind error keeps cached entry & sets `driver_dead == false`.
  std::thread cache_worker([] {
    kvikio::test::ScopedDeviceGetFault dev_get_fault;
    kvikio::test::ScopedDevicePrimaryCtxReleaseFault release_obs;
    kvikio::test::ScopedCtxPopCurrentFault pop_obs;
    kvikio::test::ScopedCtxPushCurrentFault push_obs;
    kvikio::test::ScopedCtxSetCurrentFault set_fault;
    dev_get_fault.remap_from.store(1, std::memory_order_release);
    dev_get_fault.remap_to.store(0, std::memory_order_relaxed);

    {
      kd::WorkerCudaContextCache cache;
      ASSERT_EQ(cache.bind_primary(0).rc, CUDA_SUCCESS);
      ASSERT_EQ(cache.bind_primary(1).rc, CUDA_SUCCESS);
      ASSERT_EQ(cache.bind_primary(0).rc, CUDA_SUCCESS);
      EXPECT_EQ(cache.bound_device_id(), 0);
      EXPECT_TRUE(cache.is_cached(0));
      EXPECT_TRUE(cache.is_cached(1));
      EXPECT_EQ(pop_obs.script.total_calls.load(), 0U);
      EXPECT_EQ(push_obs.script.total_calls.load(), 0U);
      EXPECT_EQ(release_obs.script.total_calls.load(), 0U);

      cache.release_all();
      EXPECT_EQ(release_obs.script.total_calls.load(), 2U);
      CUcontext cur{nullptr};
      EXPECT_EQ(kvikio::cudaAPI::instance().CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);

      // Driver-dead `DEINITIALIZED` clears cache without releasing.
      ASSERT_EQ(cache.bind_primary(0).rc, CUDA_SUCCESS);
      auto& cuda = kvikio::cudaAPI::instance();
      (void)cuda.CtxSetCurrent(nullptr);
      cache.mark_user_callback_ran();
      set_fault.script.set_error(CUDA_ERROR_DEINITIALIZED, /*max_failures=*/1);
      auto const r_dead = cache.bind_primary(1);
      EXPECT_EQ(r_dead.rc, CUDA_ERROR_DEINITIALIZED);
      EXPECT_TRUE(r_dead.driver_dead);
      EXPECT_EQ(cache.cached_count(), 0U);
      EXPECT_EQ(release_obs.script.total_calls.load(), 2U);
      set_fault.script.clear();
      // Balance the two physical retains left before simulated driver death.
      (void)cuda.CtxSetCurrent(nullptr);
      CUdevice dev0{0};
      ASSERT_EQ(cuda.DeviceGet(&dev0, 0), CUDA_SUCCESS);
      (void)cuda.DevicePrimaryCtxRelease(dev0);
      (void)cuda.DevicePrimaryCtxRelease(dev0);
    }

    // Non-driver-dead `INVALID_CONTEXT` keeps cached entry and does NOT mark `driver_dead`.
    {
      release_obs.script.reset_counters();
      set_fault.script.reset_counters();
      kd::WorkerCudaContextCache cache;
      set_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);
      auto const r_bad = cache.bind_primary(0);
      EXPECT_EQ(r_bad.rc, CUDA_ERROR_INVALID_CONTEXT);
      EXPECT_FALSE(r_bad.driver_dead);
      EXPECT_TRUE(cache.is_cached(0));
      EXPECT_EQ(release_obs.script.total_calls.load(), 0U);
      set_fault.script.clear();
      cache.release_all();
      EXPECT_EQ(release_obs.script.total_calls.load(), 1U);
    }
  });
  cache_worker.join();
}

TEST_F(IoUringGpuReactorTest,
       f13_host_only_and_stagingless_group_reject_device_with_enotsup_and_zero_cuda)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 4096;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  for (int const cfg_device_id : {-1, 0}) {
    SCOPED_TRACE(cfg_device_id);
    ScopedStream stream;
    ScopedPinnedBuffer const pinned{bytes, 0xEE};
    ScopedDeviceBuffer const dev{bytes};
    AlignedBuffer host_only{bytes};
    fill_device_sync(dev.data(), 0x5A, bytes);

    kvikio::test::ScopedDeviceGetFault dev_get_obs;
    kvikio::test::ScopedDevicePrimaryCtxRetainFault retain_obs;
    kvikio::test::ScopedMemHostGetFlagsFault flags_obs;

    kd::ReactorConfig cfg;
    cfg.use_direct_io = false;
    cfg.device_id     = cfg_device_id;  // no staging_blocks -> F13: 0 buckets, 0 CUDA bind
    kd::IoUringReactor reactor{cfg, "kv-f13-nostg"};
    reactor.start();

    // Host read succeeds normally with zero CUDA calls.
    std::array<kx::ReadSlice, 1> const sl_h{{{{0, bytes}, host_only.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 1> const sl_d{{{{0, bytes}, pinned.data(), {}, dev.data(), 2}}};
    DirectReactorRun r_h;
    DirectReactorRun r_d;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });
    r_h.submit(reactor, *local_file, sl_h, nullptr, -1);
    ASSERT_TRUE(r_h.wait(std::chrono::seconds{5}));
    EXPECT_EQ(r_h.error, nullptr);
    EXPECT_TRUE(holds_pattern(host_only.data(), 0, bytes));

    // Pinned dual-target read rejected with ENOTSUP before any CUDA query/bind; buffers untouched.
    r_d.submit(reactor, *local_file, sl_d, stream.stream, 0);
    ASSERT_TRUE(r_d.wait(std::chrono::seconds{5}));
    EXPECT_EQ(r_d.terminal_count.load(), 1U);
    EXPECT_FALSE(r_d.stopped);
    EXPECT_TRUE(has_system_error(r_d.error, std::errc::operation_not_supported));
    EXPECT_TRUE(r_d.ready_log.empty());
    EXPECT_TRUE(
      std::all_of(pinned.data(), pinned.data() + bytes, [](auto b) { return b == 0xEE; }));
    auto const untouched = copy_device_elsewhere(dev.data(), bytes);
    EXPECT_TRUE(std::all_of(untouched.begin(), untouched.end(), [](auto b) { return b == 0x5A; }));

    reactor.shutdown();
    EXPECT_EQ(dev_get_obs.script.total_calls.load(), 0U);
    EXPECT_EQ(retain_obs.script.total_calls.load(), 0U);
    EXPECT_EQ(flags_obs.script.total_calls.load(), 0U);
  }
}

// =================================================================================================
// 3. D3 SQE Opcodes, Dual-Target Semantics, Truncation, Interleaving & F05/F06 Pool Bound
// =================================================================================================

TEST_F(IoUringGpuReactorTest,
       d3_sqe_opcodes_fixed_16x1mib_wide_pinned_pageable_and_cross_block_short_read)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;
  ScopedSqeRecorder sqe_rec;

  // A. Single-block registered staged read -> IORING_OP_READ_FIXED with buf_index 0.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    PatternFile const file{block_sz};
    ScopedDeviceBuffer const dev_buf{block_sz};
    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = block_sz;
    opts.host_staging.budget_bytes = block_sz;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    sqe_rec.recorder.reset();
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;
    auto const res =
      run_guarded_read(context, object, {{0, block_sz}, nullptr, {}, dev_buf.data()}, ropts);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
    EXPECT_EQ(*res.outcome.value, block_sz);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), block_sz).data(), 0, block_sz));

    auto const sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(sqes.size(), 1U);
    EXPECT_EQ(sqes[0].opcode, IORING_OP_READ_FIXED);
    EXPECT_EQ(sqes[0].off, 0U);
    EXPECT_EQ(sqes[0].len, block_sz);
    EXPECT_EQ(sqes[0].buf_index, 0U);
  }

  // B. 16 x 1 MiB non-contiguous external pinned blocks -> IORING_OP_READV with 16 distinct bases.
  {
    constexpr std::size_t block_sz   = 1UL << 20;
    constexpr std::size_t num_blocks = 16;
    constexpr std::size_t total_sz   = block_sz * num_blocks;
    PatternFile const file{total_sz};
    ScopedDeviceBuffer const dev_buf{total_sz};

    std::vector<void*> ext_blocks;
    ext_blocks.reserve(num_blocks);
    kvikio::detail::ScopeExit free_ext([&] {
      for (void* p : ext_blocks) {
        (void)cuda.MemHostUnregister(p);
        (void)::munmap(p, block_sz);
      }
    });
    for (std::size_t i = 0; i < num_blocks; ++i) {
      void* p =
        ::mmap(nullptr, block_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      ASSERT_NE(p, MAP_FAILED);
      ASSERT_EQ(cuda.MemHostRegister(
                  p, block_sz, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP),
                CUDA_SUCCESS);
      ext_blocks.push_back(p);
    }

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors    = 1;
    opts.host_staging.block_bytes = block_sz;
    opts.host_staging.blocks      = ext_blocks;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    sqe_rec.recorder.reset();
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;
    auto const res =
      run_guarded_read(context, object, {{0, total_sz}, nullptr, {}, dev_buf.data()}, ropts);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
    EXPECT_EQ(*res.outcome.value, total_sz);

    auto const sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(sqes.size(), 1U);
    EXPECT_EQ(sqes[0].opcode, IORING_OP_READV);
    ASSERT_EQ(sqes[0].iovecs.size(), num_blocks);
    std::vector<void*> used_ptrs;
    for (auto const& iov : sqes[0].iovecs) {
      EXPECT_EQ(iov.iov_len, block_sz);
      EXPECT_NE(std::find(ext_blocks.begin(), ext_blocks.end(), iov.iov_base), ext_blocks.end());
      used_ptrs.push_back(iov.iov_base);
    }
    std::sort(used_ptrs.begin(), used_ptrs.end());
    EXPECT_EQ(std::unique(used_ptrs.begin(), used_ptrs.end()), used_ptrs.end());
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));
  }

  // C. Pinned vs pageable dual-target scatter with unaligned sub-range `device_range`:
  //    pinned -> READV directly into caller pointers; pageable -> READ_FIXED avoiding caller addr
  //    on BOTH MemcpyBatchAsync & MemcpyAsync.
  {
    constexpr std::size_t chunk_sz   = 8192;
    constexpr std::size_t num_chunks = 4;
    constexpr std::size_t total_sz   = chunk_sz * num_chunks;
    constexpr kx::ByteRange sub_rng{3000, 18000};
    PatternFile const file{total_sz};

    // Pinned direct
    {
      std::deque<ScopedPinnedBuffer> h_bufs;
      std::vector<kx::HostChunk> chunks;
      for (std::size_t i = 0; i < num_chunks; ++i) {
        h_bufs.emplace_back(chunk_sz);
        chunks.push_back({{i * chunk_sz, chunk_sz}, h_bufs.back().data(), 10 + i});
      }
      ScopedDeviceBuffer const dev_buf{sub_rng.size};
      std::array<kx::ReadSlice, 1> const slices{
        {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 99, sub_rng}}};

      kx::IoContextOptions opts;
      opts.io_uring.num_reactors     = 1;
      opts.host_staging.block_bytes  = 64UL << 10;
      opts.host_staging.budget_bytes = 64UL << 10;
      kx::IoContext context{opts};
      auto const object = context.open(file.path());

      sqe_rec.recorder.reset();
      kx::ReadOptions ropts;
      ropts.stream    = stream.stream;
      ropts.device_id = 0;
      auto const res  = run_borrowed_batch_read(context, object, slices, ropts);
      ASSERT_TRUE(res.completed_in_time);
      ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
      auto const sqes = sqe_rec.recorder.snapshot();
      ASSERT_EQ(sqes.size(), 1U);
      EXPECT_EQ(sqes[0].opcode, IORING_OP_READV);
      ASSERT_EQ(sqes[0].iovecs.size(), num_chunks);
      for (std::size_t i = 0; i < num_chunks; ++i) {
        EXPECT_EQ(sqes[0].iovecs[i].iov_base, h_bufs[i].data());
        EXPECT_TRUE(holds_pattern(h_bufs[i].data(), i * chunk_sz, chunk_sz));
      }
      EXPECT_TRUE(holds_pattern(
        copy_device_elsewhere(dev_buf.data(), sub_rng.size).data(), sub_rng.offset, sub_rng.size));
    }

    // Pageable staged (checked on both named stream / batch and legacy stream / async)
    for (bool const use_legacy : {false, true}) {
      SCOPED_TRACE(use_legacy);
      AlignedBuffer contiguous_host{total_sz};
      ScopedDeviceBuffer const dev_buf{sub_rng.size};
      std::array<kx::ReadSlice, 1> const slices{
        {{{0, total_sz}, contiguous_host.data(), {}, dev_buf.data(), 100, sub_rng}}};

      kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
      kvikio::test::ScopedMemcpyAsyncFault async_obs;
      batch_obs.src_observer.set_forbidden_range(contiguous_host.data(), total_sz);
      async_obs.src_observer.set_forbidden_range(contiguous_host.data(), total_sz);

      kx::IoContextOptions opts;
      opts.io_uring.num_reactors     = 1;
      opts.host_staging.block_bytes  = 64UL << 10;
      opts.host_staging.budget_bytes = 64UL << 10;
      kx::IoContext context{opts};
      auto const object = context.open(file.path());

      sqe_rec.recorder.reset();
      kx::ReadOptions ropts;
      ropts.stream    = use_legacy ? CU_STREAM_LEGACY : stream.stream;
      ropts.device_id = 0;
      auto const res  = run_borrowed_batch_read(context, object, slices, ropts);
      ASSERT_TRUE(res.completed_in_time);
      ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
      EXPECT_FALSE(batch_obs.src_observer.saw_forbidden.load());
      EXPECT_FALSE(async_obs.src_observer.saw_forbidden.load());
      auto const sqes = sqe_rec.recorder.snapshot();
      // D3-A intersection splitting: [0, 3000) host-only, [3000, 21000) staged READ_FIXED,
      // [21000, 32768) host-only.
      ASSERT_EQ(sqes.size(), 3U);
      EXPECT_EQ(sqes[1].opcode, IORING_OP_READ_FIXED);
      EXPECT_LE(sqes[1].off, sub_rng.offset);
      EXPECT_GE(sqes[1].off + sqes[1].len, sub_rng.end());
      EXPECT_TRUE(holds_pattern(contiguous_host.data(), 0, total_sz));
      EXPECT_TRUE(holds_pattern(
        copy_device_elsewhere(dev_buf.data(), sub_rng.size).data(), sub_rng.offset, sub_rng.size));
    }
  }

  // D. Cross-block short read continuation via `submission_cap` verifies exact offset & len.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    constexpr std::size_t total_sz = 2 * block_sz;
    constexpr std::size_t cap_sz   = 40UL << 10;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    ScopedDeviceBuffer const dev_buf{total_sz};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{total_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.submission_cap      = cap_sz;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-short-xblk"};
    reactor.start();

    sqe_rec.recorder.reset();
    std::array<kx::ReadSlice, 1> const slices{{{{0, total_sz}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.error, nullptr);
    EXPECT_EQ(run.completed_bytes, total_sz);

    auto const sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(sqes.size(), 4U);
    ASSERT_EQ(sqes[1].opcode, IORING_OP_READV);
    ASSERT_EQ(sqes[1].iovecs.size(), 2U);
    EXPECT_EQ(sqes[1].iovecs[0].iov_len, block_sz - cap_sz);
    EXPECT_EQ(sqes[1].iovecs[1].iov_len, 2 * cap_sz - block_sz);
    std::uint64_t expected_off = 0;
    for (auto const& s : sqes) {
      EXPECT_EQ(s.off, expected_off);
      std::size_t sqe_bytes = 0;
      if (s.opcode == IORING_OP_READV) {
        for (auto const& iv : s.iovecs) {
          sqe_bytes += iv.iov_len;
        }
      } else {
        sqe_bytes = s.len;
      }
      EXPECT_EQ(sqe_bytes, std::min(cap_sz, total_sz - expected_off));
      expected_off += sqe_bytes;
    }
    EXPECT_EQ(expected_off, total_sz);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest,
       d3_dual_target_unified_completion_truncation_subrange_cancel_and_early_slice)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;
  ScopedSqeRecorder sqe_rec;

  // A. Unified completion: pre-gate intersecting chunks = 0 ready; post-gate exact per-target once,
  //    overwriting HOST inside callback does not corrupt GPU, logical bytes counted once; disjoint
  //    segment bypasses even while sole staging block is held.
  for (bool const split : {false, true}) {
    SCOPED_TRACE(split);
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t total_sz = 4 * chunk_sz;
    kx::ByteRange const dev_rng{split ? 2 * chunk_sz : chunk_sz, 2 * chunk_sz};
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});
    kvikio::test::ScopedEventQueryFault query;
    ScopedPinnedBuffer const slab{total_sz + 4096};
    std::vector<kx::HostChunk> chunks;
    for (std::size_t i = 0; i < 4; ++i) {
      auto* data = slab.data() + i * chunk_sz + (split && i >= 2 ? 512 : 0);
      chunks.push_back({{i * chunk_sz, chunk_sz}, data, 100 + i});
    }
    ScopedDeviceBuffer const dev_buf{dev_rng.size};
    fill_device_sync(dev_buf.data(), 0xAA, dev_rng.size);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-dual-unif"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 500, dev_rng}}};
    DirectReactorRun run;
    run.on_ready_hook = [&](std::span<kx::ReadyChunk const> batch) {
      for (auto const& r : batch) {
        if (r.memory_kind == kx::MemoryKind::HOST && r.data != nullptr) {
          // Overwrite HOST bytes inside callback: GPU H2D MUST already be complete!
          std::memset(r.data, 0xCC, r.range.size);
        }
      }
    };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      gate.release();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(wait_until([&] {
      return query.script.completed_calls.load() > 0 &&
             (!split || run.ready_count(kx::MemoryKind::HOST) >= 2);
    }));
    EXPECT_EQ(run.terminal_count.load(), 0U);
    {
      std::lock_guard lock(run.mutex);
      ASSERT_EQ(run.ready_log.size(), split ? 2U : 0U);
      if (split) {
        EXPECT_EQ(run.ready_log[0].id, 100U);
        EXPECT_EQ(run.ready_log[1].id, 101U);
      }
    }

    gate.release();
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(run.error, nullptr);
    EXPECT_EQ(run.completed_bytes, total_sz);  // logical bytes counted once
    EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 4U);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 1U);
    ASSERT_EQ(run.ready_log.size(), 5U);
    for (std::size_t i = 0; i < chunks.size(); ++i) {
      auto const& ready = run.ready_log[i];
      EXPECT_EQ(ready.memory_kind, kx::MemoryKind::HOST);
      EXPECT_EQ(ready.id, chunks[i].id);
      EXPECT_EQ(ready.data, chunks[i].data);
      EXPECT_EQ(ready.range.offset, chunks[i].range.offset);
      EXPECT_EQ(ready.range.size, chunk_sz);
    }
    auto const& device = run.ready_log.back();
    EXPECT_EQ(device.memory_kind, kx::MemoryKind::DEVICE);
    EXPECT_EQ(device.id, 500U);
    EXPECT_EQ(device.data, dev_buf.data());
    EXPECT_EQ(device.range.offset, dev_rng.offset);
    EXPECT_EQ(device.range.size, dev_rng.size);
    EXPECT_TRUE(holds_pattern(
      copy_device_elsewhere(dev_buf.data(), dev_rng.size).data(), dev_rng.offset, dev_rng.size));
    reactor.shutdown();
  }

  // A short read must not publish the first complete chunk while the rest of its shared
  // physical op is pending. Duplicate IDs require checking addresses and ranges as well.
  {
    constexpr std::size_t chunk_bytes = 8192;
    constexpr std::size_t bytes       = 3 * chunk_bytes;
    PatternFile const file{bytes};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    AlignedBuffer host{bytes};
    ScopedDeviceBuffer const dev{bytes};
    std::array<kx::HostChunk, 3> chunks{};
    for (std::size_t i = 0; i < chunks.size(); ++i) {
      chunks[i] = {{i * chunk_bytes, chunk_bytes}, host.data() + i * chunk_bytes, 200};
    }
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, chunks, dev.data(), 300}}};
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.submission_cap      = chunk_bytes;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    SqeHoldState hold;
    sqe_rec.recorder.reset();
    hold.hold_on(sqe_rec.recorder, chunk_bytes);
    kd::IoUringReactor reactor{cfg, "kv-dual-short"};
    reactor.start();
    DirectReactorRun run;
    std::atomic<unsigned> batches{0};
    run.on_ready_hook = [&](auto) { ++batches; };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      hold.release();
      reactor.shutdown();
      sqe_rec.recorder.reset();
    });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(hold.wait_entered());
    EXPECT_EQ(batches.load(), 0U);
    EXPECT_EQ(run.terminal_count.load(), 0U);
    hold.release();
    ASSERT_TRUE(run.wait());
    ASSERT_EQ(run.error, nullptr);
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(sqe_rec.recorder.snapshot().size(), 3U);
    EXPECT_EQ(batches.load(), 1U);
    ASSERT_EQ(run.ready_log.size(), 4U);
    for (std::size_t i = 0; i < run.ready_log.size(); ++i) {
      bool const device = i == chunks.size();
      auto const& ready = run.ready_log[i];
      EXPECT_EQ(ready.slice_index, 0U);
      EXPECT_EQ(ready.memory_kind, device ? kx::MemoryKind::DEVICE : kx::MemoryKind::HOST);
      EXPECT_EQ(ready.id, device ? 300U : 200U);
      EXPECT_EQ(ready.data, device ? dev.data() : chunks[i].data);
      EXPECT_EQ(ready.range.offset, device ? 0 : i * chunk_bytes);
      EXPECT_EQ(ready.range.size, device ? bytes : chunk_bytes);
    }
    EXPECT_TRUE(holds_pattern(host.data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev.data(), bytes).data(), 0, bytes));
  }

  // B. Disjoint segment bypass while sole staging block is held by another gated GPU read.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    PatternFile const file{block_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    ScopedStream s0;
    ScopedStream s1;
    ScopedDeviceBuffer const d_hold{block_sz};
    AlignedBuffer h_disjoint{8192};
    ScopedDeviceBuffer const d_sub{4096};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-disjoint-byp"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(s0.stream);
    ASSERT_TRUE(gate.wait_entered());
    std::array<kx::ReadSlice, 1> const sl_hold{{{{0, block_sz}, nullptr, {}, d_hold.data(), 1}}};
    std::vector<kx::HostChunk> chunks{
      {{0, 4096}, h_disjoint.data(), 10},
      {{4096, 4096}, h_disjoint.data() + 4096, 11},
    };
    std::array<kx::ReadSlice, 1> const sl_dual{
      {{{0, 8192}, nullptr, chunks, d_sub.data(), 20, kx::ByteRange{4096, 4096}}}};
    DirectReactorRun r_hold;
    DirectReactorRun r_dual;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      gate.release();
      reactor.shutdown();
    });

    r_hold.submit(reactor, *local_file, sl_hold, s0.stream);
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted >= block_sz; }));

    // Disjoint first chunk [0, 4096) bypasses staging exhaustion and publishes HOST id 10 while
    // `r_hold` still holds the sole staging block!
    r_dual.submit(reactor, *local_file, sl_dual, s1.stream);
    ASSERT_TRUE(wait_until([&] { return r_dual.ready_count(kx::MemoryKind::HOST) >= 1U; }));
    {
      std::lock_guard lock(r_dual.mutex);
      ASSERT_EQ(r_dual.ready_log.size(), 1U);
      EXPECT_EQ(r_dual.ready_log[0].id, 10U);
      EXPECT_EQ(r_dual.ready_log[0].memory_kind, kx::MemoryKind::HOST);
    }
    EXPECT_TRUE(holds_pattern(h_disjoint.data(), 0, 4096));

    gate.release();
    ASSERT_TRUE(r_hold.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(r_dual.wait(std::chrono::seconds{5}));
    EXPECT_EQ(r_dual.error, nullptr);
    EXPECT_EQ(r_dual.ready_count(kx::MemoryKind::HOST), 2U);
    EXPECT_EQ(r_dual.ready_count(kx::MemoryKind::DEVICE), 1U);
    EXPECT_TRUE(holds_pattern(h_disjoint.data() + 4096, 4096, 4096));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_sub.data(), 4096).data(), 4096, 4096));
    reactor.shutdown();
  }

  // C. Multi-slice batch publishes slice 0 HOST+DEVICE early while slice 1's disk SQE is held.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t slice_sz = 2 * chunk_sz;
    constexpr std::size_t total_sz = 2 * slice_sz;
    PatternFile const file{total_sz};
    ScopedPinnedBuffer const h_slab{total_sz};
    std::vector<kx::HostChunk> s0_chunks{
      {{0, chunk_sz}, h_slab.data(), 100},
      {{chunk_sz, chunk_sz}, h_slab.data() + chunk_sz, 101},
    };
    std::vector<kx::HostChunk> s1_chunks{
      {{slice_sz, chunk_sz}, h_slab.data() + slice_sz, 200},
      {{slice_sz + chunk_sz, chunk_sz}, h_slab.data() + slice_sz + chunk_sz, 201},
    };
    ScopedDeviceBuffer const d0{slice_sz};
    ScopedDeviceBuffer const d1{slice_sz};
    std::array<kx::ReadSlice, 2> const slices{{
      {{0, slice_sz}, nullptr, s0_chunks, d0.data(), 1000},
      {{slice_sz, slice_sz}, nullptr, s1_chunks, d1.data(), 2000},
    }};

    struct EarlyState {
      std::mutex m;
      std::condition_variable cv;
      std::vector<ReadyRecord> log;
      std::size_t s0_host{0};
      std::size_t s0_dev{0};
    } st;
    kx::ReadyChunkCallback const cb{
      +[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
        auto* p = static_cast<EarlyState*>(ud);
        {
          std::lock_guard lock(p->m);
          for (auto const& r : batch) {
            p->log.push_back(ReadyRecord{r.slice_index, r.memory_kind, r.id, r.range, r.data});
            if (r.slice_index == 0) {
              if (r.memory_kind == kx::MemoryKind::HOST) { ++p->s0_host; }
              if (r.memory_kind == kx::MemoryKind::DEVICE) { ++p->s0_dev; }
            }
          }
        }
        p->cv.notify_all();
      },
      &st};

    SqeHoldState hold;
    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 2;
    opts.host_staging.block_bytes  = 64UL << 10;
    opts.host_staging.budget_bytes = 64UL << 10;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    sqe_rec.recorder.reset();
    hold.hold_on(sqe_rec.recorder, slice_sz);
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;
    GuardedBytesOp started{context, context.batch_read(object, slices, ropts, cb)};
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      hold.release();
      sqe_rec.recorder.reset();
    });

    ASSERT_TRUE(hold.wait_entered(std::chrono::seconds{5}));
    {
      std::unique_lock lock(st.m);
      ASSERT_TRUE(st.cv.wait_for(
        lock, std::chrono::seconds{5}, [&] { return st.s0_host == 2U && st.s0_dev == 1U; }));
      EXPECT_EQ(st.log.size(), 3U);
    }
    EXPECT_FALSE(started.wait_until_done(std::chrono::milliseconds{30}));
    EXPECT_TRUE(holds_pattern(h_slab.data(), 0, slice_sz));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), slice_sz).data(), 0, slice_sz));
    hold.release();
    ASSERT_TRUE(started.wait_until_done(std::chrono::seconds{10}));
    ASSERT_TRUE(started.outcome().succeeded());
    EXPECT_EQ(*started.outcome().value, total_sz);
    ASSERT_EQ(st.log.size(), 6U);
    for (std::size_t i = 0; i < 2; ++i) {
      auto const count = [&](kx::MemoryKind kind) {
        return std::count_if(st.log.begin(), st.log.end(), [&](auto const& r) {
          return r.slice_index == i && r.memory_kind == kind;
        });
      };
      EXPECT_EQ(count(kx::MemoryKind::HOST), 2);
      EXPECT_EQ(count(kx::MemoryKind::DEVICE), 1);
    }
    EXPECT_TRUE(holds_pattern(h_slab.data() + slice_sz, slice_sz, slice_sz));
    EXPECT_TRUE(
      holds_pattern(copy_device_elsewhere(d1.data(), slice_sz).data(), slice_sz, slice_sz));
  }

  // D. Truncation variants: H0/H1 complete (4 KiB each), H2 truncated (file truncated to 8 KiB).
  //    Variant 1: D covers H0 only -> 2 HOST + 1 DEVICE + EIO.
  //    Variant 2: D covers full slice -> 2 HOST + 0 DEVICE + EIO.
  enum class Truncation { PINNED_PREFIX, PINNED_FULL, PAGEABLE_FULL };
  for (auto mode :
       {Truncation::PINNED_PREFIX, Truncation::PINNED_FULL, Truncation::PAGEABLE_FULL}) {
    SCOPED_TRACE(static_cast<int>(mode));
    bool const d_covers_h0_only = mode == Truncation::PINNED_PREFIX;
    constexpr std::size_t csz   = 4096;
    PatternFile const file{3 * csz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});
    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(2 * csz)), 0);

    // Offset H1 by +512 inside a pinned slab so O_DIRECT alignment flip splits H0 into its own
    // physical op (which completes + runs H2D before H2 hits EOF).
    ScopedPinnedBuffer const slab{3 * csz + 4096};
    std::vector<kx::HostChunk> chunks{
      {{0, csz}, slab.data(), 10},
      {{csz, csz}, slab.data() + csz + 512, 11},
      {{2 * csz, csz}, slab.data() + 2 * csz + 512, 12},
    };
    // With pageable storage all three chunks share one staged op. EOF must copy back
    // exactly the filled prefix even though the device target cannot complete.
    std::vector<std::uint8_t> pageable;
    if (mode == Truncation::PAGEABLE_FULL) {
      pageable.resize(3 * csz, 0xEE);
      for (auto& chunk : chunks) {
        chunk.data = pageable.data() + chunk.range.offset;
      }
    }
    kx::ByteRange const dev_rng =
      d_covers_h0_only ? kx::ByteRange{0, csz} : kx::ByteRange{0, 3 * csz};
    ScopedDeviceBuffer const dev_buf{dev_rng.size};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;
    cfg.submission_cap      = csz;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-trunc-var"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{
      {{{0, 3 * csz}, nullptr, chunks, dev_buf.data(), 99, dev_rng}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_TRUE(has_system_error(run.error, std::errc::io_error));
    EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 2U);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), d_covers_h0_only ? 1U : 0U);
    for (auto const& chunk : chunks) {
      auto const hits =
        std::count_if(run.ready_log.begin(), run.ready_log.end(), [&](auto const& r) {
          return r.slice_index == 0 && r.memory_kind == kx::MemoryKind::HOST && r.id == chunk.id &&
                 r.data == chunk.data && r.range.offset == chunk.range.offset &&
                 r.range.size == csz;
        });
      EXPECT_EQ(hits, chunk.id == 12 ? 0 : 1);
    }
    EXPECT_TRUE(holds_pattern(chunks[0].data, 0, csz));
    EXPECT_TRUE(holds_pattern(chunks[1].data, csz, csz));
    if (d_covers_h0_only) {
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), csz).data(), 0, csz));
    }
    EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
    reactor.shutdown();
  }

  // E. Partial-slice cancel exercising BOTH intersecting pure-device tail AND non-intersecting
  //    prefix + intersecting scatter sub-chunk tail -> zero false partial DEVICE & zero pool leak.
  {
    constexpr std::size_t block_sz = 16UL << 10;
    constexpr std::size_t slice_sz = 2 * block_sz;
    PatternFile const file{2 * slice_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-cancel-tail"};
    reactor.start();

    // E1: 2-op pure-device slice cancelled while op 1 H2D is gated & op 2 unexpanded (R:2304 A).
    {
      ScopedDeviceBuffer const d_pure{slice_sz};
      fill_device_sync(d_pure.data(), 0xAA, slice_sz);
      StreamGate gate;
      std::array<kx::ReadSlice, 1> const sl_pure{{{{0, slice_sz}, nullptr, {}, d_pure.data(), 10}}};
      DirectReactorRun run;
      bool settled = false;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        gate.release();
        if (!settled) { reactor.shutdown(); }
      });
      gate.enqueue_on(stream.stream);
      ASSERT_TRUE(gate.wait_entered());
      run.submit(reactor, *local_file, sl_pure, stream.stream);
      ASSERT_TRUE(wait_until([&] {
        return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
               1U;
      }));
      run.request_stop();
      reactor.wake();
      EXPECT_FALSE(run.wait(std::chrono::milliseconds{40}));
      gate.release();
      ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
      settled = true;
      EXPECT_EQ(run.terminal_count.load(), 1U);
      EXPECT_TRUE(run.stopped);
      EXPECT_EQ(run.error, nullptr);
      EXPECT_TRUE(run.ready_log.empty());
      EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
    }

    // E2: Scatter dual-target sub-chunk with INTERSECTING cancel tail (3 blocks: op 1 [0, b)
    //     non-intersecting prefix, op 2 [b, 2b) gated H2D, op 3 [2b, 3b) unexpanded intersecting
    //     tail) -> cancel suppresses incomplete DEVICE and incomplete split HostChunk, 0 pool leak.
    {
      constexpr std::size_t three_blk = 3 * block_sz;
      PatternFile const file3{three_blk};
      auto const local_file3 = kd::LocalFile::open_read(file3.path(), true);
      std::vector<std::uint8_t> h1(three_blk, 0xEE);
      std::vector<kx::HostChunk> s1_chunks{{{0, three_blk}, h1.data(), 21}};
      ScopedDeviceBuffer const d1{2 * block_sz};
      StreamGate gate;
      std::array<kx::ReadSlice, 1> const sl_sc{{
        {{0, three_blk}, nullptr, s1_chunks, d1.data(), 20, kx::ByteRange{block_sz, 2 * block_sz}},
      }};
      DirectReactorRun run;
      bool settled = false;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        gate.release();
        if (!settled) { reactor.shutdown(); }
      });
      auto const h2d_before =
        batch_obs.script.total_calls.load() + async_obs.script.total_calls.load();
      gate.enqueue_on(stream.stream);
      ASSERT_TRUE(gate.wait_entered());
      run.submit(reactor, *local_file3, sl_sc, stream.stream);
      ASSERT_TRUE(wait_until([&] {
        return batch_obs.script.total_calls.load() + async_obs.script.total_calls.load() >=
               h2d_before + 1U;
      }));
      run.request_stop();
      reactor.wake();
      gate.release();
      ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
      settled = true;
      EXPECT_EQ(run.terminal_count.load(), 1U);
      EXPECT_TRUE(run.stopped);
      EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 0U);
      EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 0U);
      EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
    }

    // E3: Scatter dual-target with NON-INTERSECTING cancel tail (2 blocks: chunk 0 [0, b) covers
    //     100% of device_range behind gate, chunk 1 [b, 2b) is unexpanded non-intersecting tail).
    //     Fill 63 of 64 reactor slots with pinned dual-target H2D ops behind `gate` so chunk 0
    //     takes slot 64/64 and chunk 1 is mathematically impossible to expand before
    //     `request_stop()`. `cancel_node` must cancel chunk 1 WITHOUT suppressing chunk 0's
    //     complete DEVICE delivery.
    {
      constexpr std::size_t filler_ops   = 63;
      constexpr std::size_t filler_chunk = 4096;
      PatternFile const filler_file{filler_ops * filler_chunk};
      auto const local_filler = kd::LocalFile::open_read(filler_file.path(), true);
      ScopedPinnedBuffer const filler_h{filler_ops * filler_chunk};
      ScopedDeviceBuffer const filler_d{filler_ops * filler_chunk};
      std::vector<kx::ReadSlice> filler_slices;
      filler_slices.reserve(filler_ops);
      for (std::size_t i = 0; i < filler_ops; ++i) {
        auto const off = i * filler_chunk;
        filler_slices.push_back(kx::ReadSlice{
          {off, filler_chunk},
          filler_h.data() + off,
          {},
          static_cast<std::byte*>(filler_d.data()) + off,
          100 + i,
        });
      }

      std::vector<std::uint8_t> h0(block_sz, 0xEE);
      std::vector<std::uint8_t> h1(block_sz, 0xEE);
      std::vector<kx::HostChunk> chunks{
        {{0, block_sz}, h0.data(), 31},
        {{block_sz, block_sz}, h1.data(), 32},
      };
      ScopedDeviceBuffer const d0{block_sz};
      StreamGate gate;
      std::array<kx::ReadSlice, 1> const sl_nonisect{{
        {{0, slice_sz}, nullptr, chunks, d0.data(), 30, kx::ByteRange{0, block_sz}},
      }};

      DirectReactorRun filler_run;
      DirectReactorRun run;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        gate.release();
        reactor.shutdown();
      });
      auto const h2d_before =
        batch_obs.script.total_calls.load() + async_obs.script.total_calls.load();
      gate.enqueue_on(stream.stream);
      ASSERT_TRUE(gate.wait_entered());
      filler_run.submit(reactor, *local_filler, filler_slices, stream.stream);
      ASSERT_TRUE(wait_until([&] {
        return batch_obs.script.total_calls.load() + async_obs.script.total_calls.load() >=
               h2d_before + filler_ops;
      }));
      run.submit(reactor, *local_file, sl_nonisect, stream.stream);
      ASSERT_TRUE(wait_until([&] {
        return batch_obs.script.total_calls.load() + async_obs.script.total_calls.load() >=
               h2d_before + filler_ops + 1U;
      }));
      run.request_stop();
      reactor.wake();
      // Wait for `cancel_node` to cancel unexpanded chunk 1 strictly BEFORE releasing `gate`
      // (tasks_remaining drops 2 -> 1 while chunk 0's H2D is still gated).
      ASSERT_TRUE(wait_until([&] { return run.tasks_remaining() == 1U; }));
      gate.release();
      ASSERT_TRUE(filler_run.wait(std::chrono::seconds{10}));
      ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
      EXPECT_EQ(filler_run.terminal_count.load(), 1U);
      EXPECT_FALSE(filler_run.stopped);
      EXPECT_EQ(filler_run.error, nullptr);
      EXPECT_EQ(run.terminal_count.load(), 1U);
      EXPECT_TRUE(run.stopped);
      EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 1U);
      EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 1U);
      EXPECT_TRUE(holds_pattern(h0.data(), 0, block_sz));
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), block_sz).data(), 0, block_sz));
      EXPECT_TRUE(std::all_of(h1.begin(), h1.end(), [](auto b) { return b == 0xEE; }));
      EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
      reactor.shutdown();
    }

    // E4: Dual-target scatter short-read + cancellation (R:1356 E): cancel while H0's short-read
    //     SQE (`submission_cap == chunk_sz`) is held before submission so `resubmit_incomplete()`
    //     observes stop and submits 0 H1 SQEs; only completed prefix H0 fires HOST, 0 DEVICE.
    {
      constexpr std::size_t chunk_sz = 8192;
      constexpr std::size_t total_sz = 3 * chunk_sz;
      PatternFile const file_sc{total_sz};
      auto const local_file_sc = kd::LocalFile::open_read(file_sc.path(), true);

      SqeHoldState hold;
      auto staging_sc =
        kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
      kd::ReactorConfig cfg_sc;
      cfg_sc.use_direct_io       = true;
      cfg_sc.submission_cap      = chunk_sz;
      cfg_sc.device_id           = 0;
      cfg_sc.staging_blocks      = staging_sc.blocks_for_reactor(0);
      cfg_sc.staging_block_bytes = staging_sc.block_bytes();
      kd::IoUringReactor reactor_sc{cfg_sc, "kv-sc-short-cncl"};
      reactor_sc.start();

      std::deque<AlignedBuffer> bufs;
      std::vector<kx::HostChunk> chunks;
      for (std::size_t i = 0; i < 3; ++i) {
        bufs.emplace_back(chunk_sz);
        std::memset(bufs.back().data(), 0xEE, chunk_sz);
        chunks.push_back({{i * chunk_sz, chunk_sz}, bufs.back().data(), 800 + i});
      }
      ScopedDeviceBuffer const dev_sc{total_sz};
      fill_device_sync(dev_sc.data(), 0xAA, total_sz);
      std::array<kx::ReadSlice, 1> const slices_sc{{
        {{0, total_sz}, nullptr, chunks, dev_sc.data(), 900},
      }};

      DirectReactorRun run_sc;
      kvikio::detail::ScopeExit stop_sc([&]() noexcept {
        hold.release();
        sqe_rec.recorder.reset();
        reactor_sc.shutdown();
      });
      sqe_rec.recorder.reset();
      hold.hold_on(sqe_rec.recorder, /*offset=*/0);

      run_sc.submit(reactor_sc, *local_file_sc, slices_sc, stream.stream);
      ASSERT_TRUE(hold.wait_entered());
      EXPECT_EQ(run_sc.ready_count(kx::MemoryKind::HOST), 0U);
      EXPECT_EQ(run_sc.ready_count(kx::MemoryKind::DEVICE), 0U);

      run_sc.request_stop();
      EXPECT_FALSE(run_sc.wait(std::chrono::milliseconds{20}));
      EXPECT_EQ(run_sc.ready_count(kx::MemoryKind::HOST), 0U);

      hold.release();
      ASSERT_TRUE(run_sc.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run_sc.terminal_count.load(), 1U);
      EXPECT_TRUE(run_sc.stopped);
      EXPECT_EQ(run_sc.error, nullptr);
      auto const sqes = sqe_rec.recorder.snapshot();
      ASSERT_EQ(sqes.size(), 1U);
      EXPECT_EQ(sqes[0].off, 0U);
      EXPECT_EQ(run_sc.ready_count(kx::MemoryKind::HOST), 1U);
      EXPECT_EQ(run_sc.ready_count(kx::MemoryKind::DEVICE), 0U);
      {
        std::lock_guard lock(run_sc.mutex);
        ASSERT_EQ(run_sc.ready_log.size(), 1U);
        EXPECT_EQ(run_sc.ready_log[0].memory_kind, kx::MemoryKind::HOST);
        EXPECT_EQ(run_sc.ready_log[0].id, 800U);
      }
      EXPECT_TRUE(holds_pattern(bufs[0].data(), 0, chunk_sz));
      EXPECT_TRUE(
        std::all_of(bufs[1].data(), bufs[1].data() + chunk_sz, [](auto b) { return b == 0xEE; }));
      EXPECT_TRUE(wait_slice_device_pool_idle(reactor_sc));
      reactor_sc.shutdown();
    }
  }

  // F. Contiguous pageable dual-target spanning 3 staging blocks AND single pageable HostChunk
  //    larger than staging budget (`staged_subchunk`, R:2436): 1 HOST + 1 DEVICE on success,
  //    0 HOST + 0 DEVICE on mid-flight truncation EIO.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    for (bool const subchunk_mode : {false, true}) {
      SCOPED_TRACE(subchunk_mode ? "staged_subchunk" : "contiguous_3block");
      std::size_t const total_sz = subchunk_mode ? (2 * block_sz) : (3 * block_sz);
      PatternFile const file{total_sz};
      auto const local_file = kd::LocalFile::open_read(file.path(), true);

      auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
      kd::ReactorConfig cfg;
      cfg.use_direct_io       = true;
      cfg.device_id           = 0;
      cfg.staging_blocks      = staging.blocks_for_reactor(0);
      cfg.staging_block_bytes = staging.block_bytes();
      kd::IoUringReactor reactor{cfg, "kv-p03-pageable"};
      reactor.start();

      std::vector<std::uint8_t> pageable_host(total_sz, 0xEE);
      std::array<kx::HostChunk, 1> const chunks{{{{0, total_sz}, pageable_host.data(), 77}}};
      ScopedDeviceBuffer const dev_buf{total_sz};
      fill_device_sync(dev_buf.data(), 0xAA, total_sz);
      std::array<kx::ReadSlice, 1> const slices{
        subchunk_mode ? kx::ReadSlice{{0, total_sz}, nullptr, chunks, dev_buf.data(), 88}
                      : kx::ReadSlice{{0, total_sz}, pageable_host.data(), {}, dev_buf.data(), 31}};

      DirectReactorRun run_ok;
      DirectReactorRun run_eio;
      kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });

      run_ok.submit(reactor, *local_file, slices, stream.stream);
      ASSERT_TRUE(run_ok.wait(std::chrono::seconds{10}));
      ASSERT_EQ(run_ok.error, nullptr);
      EXPECT_EQ(run_ok.ready_count(kx::MemoryKind::HOST), 1U);
      EXPECT_EQ(run_ok.ready_count(kx::MemoryKind::DEVICE), 1U);
      if (subchunk_mode) {
        ASSERT_EQ(run_ok.ready_log.size(), 2U);
        EXPECT_EQ(run_ok.ready_log[0].id, 77U);
        EXPECT_EQ(run_ok.ready_log[1].id, 88U);
      }
      EXPECT_TRUE(holds_pattern(pageable_host.data(), 0, total_sz));
      EXPECT_TRUE(
        holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));

      ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(block_sz + 16384)), 0);
      run_eio.submit(reactor, *local_file, slices, stream.stream);
      ASSERT_TRUE(run_eio.wait(std::chrono::seconds{10}));
      EXPECT_TRUE(has_system_error(run_eio.error, std::errc::io_error));
      EXPECT_TRUE(run_eio.ready_log.empty());
      EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
      reactor.shutdown();
    }
  }

  // G. 3 interleaved multi-op dual-target slices overflowing SliceDeviceTracker into
  //    SliceDeviceStatePool (R:2304 B): 6 HOST + 3 DEVICE on success, 0 slice-2 DEVICE on EIO,
  //    zero pool leak on both paths.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t slice_sz = 2 * chunk_sz;
    constexpr std::size_t total_sz = 3 * slice_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});

    ScopedPinnedBuffer const slab{total_sz + 16384};
    std::array<std::vector<kx::HostChunk>, 3> chunks;
    std::array<ScopedDeviceBuffer, 3> dev_bufs{
      ScopedDeviceBuffer{slice_sz}, ScopedDeviceBuffer{slice_sz}, ScopedDeviceBuffer{slice_sz}};
    std::array<kx::ReadSlice, 3> slices{};
    for (std::size_t s = 0; s < 3; ++s) {
      std::size_t const base_off = s * slice_sz;
      std::size_t const slab_off = s * (slice_sz + 4096);
      chunks[s]                  = {
        {{base_off, chunk_sz}, slab.data() + slab_off, s * 10 + 1},
        {{base_off + chunk_sz, chunk_sz}, slab.data() + slab_off + chunk_sz + 512, s * 10 + 2},
      };
      slices[s] = {{base_off, slice_sz}, nullptr, chunks[s], dev_bufs[s].data(), 100 + s};
    }

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 6;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p02-ovf"};
    reactor.start();

    DirectReactorRun run_ok;
    DirectReactorRun run_eio;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });

    run_ok.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run_ok.wait(std::chrono::seconds{10}));
    ASSERT_EQ(run_ok.error, nullptr);
    EXPECT_EQ(run_ok.ready_count(kx::MemoryKind::HOST), 6U);
    EXPECT_EQ(run_ok.ready_count(kx::MemoryKind::DEVICE), 3U);
    EXPECT_TRUE(wait_slice_device_pool_idle(reactor));

    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(5 * chunk_sz)), 0);
    run_eio.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run_eio.wait(std::chrono::seconds{10}));
    EXPECT_TRUE(has_system_error(run_eio.error, std::errc::io_error));
    EXPECT_EQ(run_eio.ready_count(2, kx::MemoryKind::DEVICE), 0U);
    EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, d3_interleaving_stitched_nonportable_and_f06_null_observer_pool_bound)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  // A. Deterministic single-worker A0/B0/A1/B1 interleaving via ScopedEventHoldFault (R:2836):
  //    Pinned +512 alignment flip splits each 16 KiB slice into 2 physical ops (A0+A1 / B0+B1).
  //    Holding A1 and B1 proves A0 & B0 finish 2 HOST / 0 DEVICE with `slice_device_pool_in_use ==
  //    1U`; releasing A1 emits ONLY Slice 0 DEVICE and returns the overflow pool node (`1 -> 0`);
  //    releasing B1 completes Slice 1 with 0 pool leak.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t slice_sz = 2 * chunk_sz;
    PatternFile const file{2 * slice_sz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});

    ScopedPinnedBuffer const slab{2 * slice_sz + 8192};
    std::vector<kx::HostChunk> a_chunks{
      {{0, chunk_sz}, slab.data() + 0, 1000},
      {{chunk_sz, chunk_sz}, slab.data() + chunk_sz + 512, 1001},
    };
    std::vector<kx::HostChunk> b_chunks{
      {{slice_sz, chunk_sz}, slab.data() + 2 * chunk_sz + 4096, 2000},
      {{slice_sz + chunk_sz, chunk_sz}, slab.data() + 3 * chunk_sz + 4096 + 512, 2001},
    };
    ScopedDeviceBuffer const da{slice_sz};
    ScopedDeviceBuffer const db{slice_sz};
    fill_device_sync(da.data(), 0xAA, slice_sz);
    fill_device_sync(db.data(), 0xBB, slice_sz);

    kvikio::test::ScopedEventHoldFault hold_fault;
    hold_fault.hold_destination(0, static_cast<std::uint8_t*>(da.data()) + chunk_sz);
    hold_fault.hold_destination(1, static_cast<std::uint8_t*>(db.data()) + chunk_sz);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 4;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-ab-interlv"};
    reactor.start();

    std::array<kx::ReadSlice, 2> const slices{{
      {{0, slice_sz}, nullptr, a_chunks, da.data(), 10000},
      {{slice_sz, slice_sz}, nullptr, b_chunks, db.data(), 20000},
    }};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      hold_fault.release_all();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(wait_until([&] {
      return run.ready_count(kx::MemoryKind::HOST) >= 2U &&
             hold_fault.entries[0].held_queries.load() >= 1U &&
             hold_fault.entries[1].held_queries.load() >= 1U &&
             reactor.take_gauges().slice_device_pool_in_use == 1U;
    }));
    EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 2U);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 0U);
    EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 1U);

    // Release A1 first -> Slice 0 fires DEVICE, Slice 1 stays pending, overflow pool drops 1 -> 0!
    hold_fault.release(0);
    ASSERT_TRUE(wait_until([&] {
      return run.ready_count(0, kx::MemoryKind::DEVICE) == 1U &&
             reactor.take_gauges().slice_device_pool_in_use == 0U;
    }));
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{40}));
    EXPECT_EQ(run.ready_count(0, kx::MemoryKind::DEVICE), 1U);
    EXPECT_EQ(run.ready_count(1, kx::MemoryKind::DEVICE), 0U);
    EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 0U);

    hold_fault.release(1);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(run.error, nullptr);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 4U);
    EXPECT_EQ(run.ready_count(0, kx::MemoryKind::DEVICE), 1U);
    EXPECT_EQ(run.ready_count(1, kx::MemoryKind::DEVICE), 1U);
    for (std::size_t i = 0; i < slices.size(); ++i) {
      EXPECT_EQ(run.ready_count(i, kx::MemoryKind::HOST), 2U);
      EXPECT_EQ(std::count_if(run.ready_log.begin(),
                              run.ready_log.end(),
                              [&](auto const& r) {
                                return r.slice_index == i &&
                                       r.memory_kind == kx::MemoryKind::DEVICE &&
                                       r.id == slices[i].id && r.data == slices[i].device_buffer &&
                                       r.range.offset == slices[i].range.offset &&
                                       r.range.size == slice_sz;
                              }),
                1);
    }
    EXPECT_TRUE(holds_pattern(slab.data() + 0, 0, chunk_sz));
    EXPECT_TRUE(holds_pattern(slab.data() + chunk_sz + 512, chunk_sz, chunk_sz));
    EXPECT_TRUE(holds_pattern(slab.data() + 2 * chunk_sz + 4096, slice_sz, chunk_sz));
    EXPECT_TRUE(
      holds_pattern(slab.data() + 3 * chunk_sz + 4096 + 512, slice_sz + chunk_sz, chunk_sz));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(da.data(), slice_sz).data(), 0, slice_sz));
    EXPECT_TRUE(
      holds_pattern(copy_device_elsewhere(db.data(), slice_sz).data(), slice_sz, slice_sz));
    EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
    reactor.shutdown();
  }

  // B. Stitched discontinuous device pointer & non-portable host flags (on a non-primary stream)
  //    route dual-target safely through staging (never direct H2D from user address).
  for (bool const test_non_portable : {false, true}) {
    SCOPED_TRACE(test_non_portable ? "non_portable_flags" : "stitched_discontinuous_dptr");
    constexpr std::size_t page_bytes = 4096;
    constexpr std::size_t total_sz   = 2 * page_bytes;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    std::optional<ScopedNonPrimaryContext> non_primary;
    if (test_non_portable) { non_primary.emplace(0); }
    ScopedStream target_stream;

    void* const raw =
      ::mmap(nullptr, total_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(raw, MAP_FAILED);
    auto* const base = static_cast<std::uint8_t*>(raw);
    std::memset(base, 0xEE, total_sz);
    constexpr unsigned int reg_flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
    if (!test_non_portable) {
      ASSERT_EQ(cuda.MemHostRegister(base, page_bytes, reg_flags), CUDA_SUCCESS);
      ASSERT_EQ(cuda.MemHostRegister(base + page_bytes, page_bytes, reg_flags), CUDA_SUCCESS);
    } else {
      ASSERT_EQ(cuda.MemHostRegister(base, total_sz, reg_flags), CUDA_SUCCESS);
    }
    kvikio::detail::ScopeExit free_stitched([&]() noexcept {
      if (!test_non_portable) { (void)cuda.MemHostUnregister(base + page_bytes); }
      (void)cuda.MemHostUnregister(base);
      (void)::munmap(raw, total_sz);
    });

    ScopedDeviceBuffer const dev_buf{total_sz};
    kvikio::test::ScopedMemHostGetDevicePointerFault dev_ptr_fault;
    kvikio::test::ScopedMemHostGetFlagsFault flags_fault;
    if (!test_non_portable) {
      dev_ptr_fault.perturb_delta.store(page_bytes, std::memory_order_relaxed);
      dev_ptr_fault.perturb_from.store(reinterpret_cast<std::uintptr_t>(base + page_bytes),
                                       std::memory_order_relaxed);
      dev_ptr_fault.perturb_end.store(reinterpret_cast<std::uintptr_t>(base + total_sz),
                                      std::memory_order_release);
    } else {
      flags_fault.clear_from.store(reinterpret_cast<std::uintptr_t>(base),
                                   std::memory_order_relaxed);
      flags_fault.clear_mask.store(CU_MEMHOSTREGISTER_PORTABLE, std::memory_order_release);
    }

    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    batch_obs.src_observer.set_forbidden_range(base, total_sz);
    async_obs.src_observer.set_forbidden_range(base, total_sz);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-d3-stitch"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, total_sz}, base, {}, dev_buf.data(), 7}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, target_stream.stream, 0);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.error, nullptr);
    EXPECT_FALSE(batch_obs.src_observer.saw_forbidden.load());
    EXPECT_FALSE(async_obs.src_observer.saw_forbidden.load());
    EXPECT_TRUE(holds_pattern(base, 0, total_sz));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));
    reactor.shutdown();
  }

  // A pageable last page forces staging. Splitting into single-page reads must not rescan
  // the registered prefix on every continuation.
  {
    constexpr std::size_t page  = 4096;
    constexpr std::size_t pages = 64;
    constexpr std::size_t bytes = pages * page;
    PatternFile const file{bytes};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    AlignedBuffer host{bytes};
    ASSERT_EQ(cuda.MemHostRegister(host.data(), bytes - page, CU_MEMHOSTREGISTER_PORTABLE),
              CUDA_SUCCESS);
    kvikio::detail::ScopeExit unregister(
      [&]() noexcept { (void)cuda.MemHostUnregister(host.data()); });
    ScopedDeviceBuffer const dev{bytes};
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{page, page}, 1);
    kvikio::test::ScopedMemHostGetFlagsFault flags;
    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-pinned-tail"};
    reactor.start();
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, host.data(), {}, dev.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait());
    ASSERT_EQ(run.error, nullptr);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 1U);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 1U);
    EXPECT_TRUE(holds_pattern(host.data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev.data(), bytes).data(), 0, bytes));
    EXPECT_LE(flags.script.total_calls.load(), 2 * pages);
  }

  // B2. Mixed intersecting pinned + pageable HostChunks in one scatter slice (D3 / findings:93):
  //     pinned chunk 0 performs direct H2D from the caller's pinned address (no staging copy),
  //     while pageable chunk 1 routes through staging and NEVER passes its caller address to H2D.
  {
    constexpr std::size_t chunk_sz = 16UL << 10;
    constexpr std::size_t total_sz = 2 * chunk_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    ScopedPinnedBuffer const pinned_c0{chunk_sz};
    std::vector<std::uint8_t> pageable_c1(chunk_sz, 0xEE);
    ScopedDeviceBuffer const dev_buf{total_sz};
    std::vector<kx::HostChunk> chunks{
      {{0, chunk_sz}, pinned_c0.data(), 41},
      {{chunk_sz, chunk_sz}, pageable_c1.data(), 42},
    };

    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    batch_obs.src_observer.set_forbidden_range(pageable_c1.data(), chunk_sz);
    async_obs.src_observer.set_forbidden_range(pageable_c1.data(), chunk_sz);
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{chunk_sz, chunk_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-d3-mix-pp"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 40}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });
    sqe_rec.recorder.reset();
    run.submit(reactor, *local_file, slices, stream.stream, 0);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(run.error, nullptr);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 2U);
    EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 1U);
    // Pageable chunk 1 NEVER reached H2D directly; pinned chunk 0 used non-fixed read straight into
    // `pinned_c0` while pageable chunk 1 used `IORING_OP_READ_FIXED` into the staging block!
    EXPECT_FALSE(batch_obs.src_observer.saw_forbidden.load());
    EXPECT_FALSE(async_obs.src_observer.saw_forbidden.load());
    auto const sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(sqes.size(), 2U);
    EXPECT_NE(sqes[0].opcode, IORING_OP_READ_FIXED);
    EXPECT_EQ(sqes[1].opcode, IORING_OP_READ_FIXED);
    EXPECT_TRUE(holds_pattern(pinned_c0.data(), 0, chunk_sz));
    EXPECT_TRUE(holds_pattern(pageable_c1.data(), chunk_sz, chunk_sz));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));
    EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
    reactor.shutdown();
  }

  // C. F06 explicit null-observer SliceDeviceStatePool bound (findings.md:92):
  //    Slice 0 = 4 KiB DEVICE gated behind `gate`; Slices 1..3 = 8 KiB contiguous dual-target with
  //    `device_range = [4K, 8K)` reading the same file truncated to 4 KiB. Marking SQE #1 with
  //    `IOSQE_IO_DRAIN` guarantees Slice 0's CQE is reaped first (entering `COPYING` behind `gate`)
  //    while all 6 SQEs of Slices 1..3 finish in flight before `gate` opens:
  //    - Pre-F06 bug: with `pass_observer = false`, `[0, 4K)` skipped `device_tracker` while
  //      `[4K, 8K)` EOF still called `suppress_split_host`, leaking 3 entries (1 inline + 2
  //      overflow) until Slice 0 drained! With F06, overflow pool usage drops from 2 -> 0.
  //    - With `pass_observer = true`, both `[0, 4K)` and `[4K, 8K)` are tracked & retired cleanly
  //      (overflow pool also 0 before gate opens) and per-target notifications are exact.
  for (bool const with_observer : {false, true}) {
    SCOPED_TRACE(with_observer ? "with_observer" : "null_observer_f06");
    constexpr std::size_t k4k = 4096;
    PatternFile const file{2 * k4k};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(k4k)), 0);

    ScopedDeviceBuffer const d0{k4k};
    ScopedDeviceBuffer const d1{k4k};
    ScopedDeviceBuffer const d2{k4k};
    ScopedDeviceBuffer const d3{k4k};
    AlignedBuffer h1{2 * k4k};
    AlignedBuffer h2{2 * k4k};
    AlignedBuffer h3{2 * k4k};
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    ScopedSqeRecorder sqe_rec;
    std::atomic<bool> drained_once{false};
    sqe_rec.recorder.on_before_submit = [&](io_uring* ring) {
      if (drained_once.load(std::memory_order_acquire)) { return; }
      unsigned const head = ring->sq.sqe_head;
      unsigned const tail = ring->sq.sqe_tail;
      if (tail - head >= 2U && !drained_once.exchange(true, std::memory_order_acq_rel)) {
        ring->sq.sqes[(head + 1U) & ring->sq.ring_mask].flags |= IOSQE_IO_DRAIN;
      }
    };

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{8 * k4k, k4k}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 7;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f06-nullobs"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    std::array<kx::ReadSlice, 4> const slices{{
      {{0, k4k}, nullptr, {}, d0.data(), 1},
      {{0, 2 * k4k}, h1.data(), {}, d1.data(), 2, kx::ByteRange{k4k, k4k}},
      {{0, 2 * k4k}, h2.data(), {}, d2.data(), 3, kx::ByteRange{k4k, k4k}},
      {{0, 2 * k4k}, h3.data(), {}, d3.data(), 4, kx::ByteRange{k4k, k4k}},
    }};
    DirectReactorRun run;
    run.pass_observer = with_observer;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      sqe_rec.recorder.reset();
      gate.release();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(wait_until([&] {
      return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
               1U &&
             run.tasks_remaining() == 1U;
    }));
    EXPECT_TRUE(drained_once.load());
    EXPECT_EQ(sqe_rec.recorder.snapshot().size(), 7U);
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{30}));
    EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 0U);

    gate.release();
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_TRUE(has_system_error(run.error, std::errc::io_error));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), k4k).data(), 0, k4k));
    if (!with_observer) {
      EXPECT_TRUE(run.ready_log.empty());
    } else {
      ASSERT_EQ(run.ready_log.size(), 1U);
      EXPECT_EQ(run.ready_count(0, kx::MemoryKind::DEVICE), 1U);
      EXPECT_EQ(run.ready_log.front().data, d0.data());
      EXPECT_EQ(run.ready_log.front().id, 1U);
      EXPECT_EQ(run.ready_log.front().range.offset, 0U);
      EXPECT_EQ(run.ready_log.front().range.size, k4k);
    }
    EXPECT_TRUE(wait_slice_device_pool_idle(reactor));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest,
       staging_backpressure_statx_8192_fallback_multi_reactor_and_cpu_affinity)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // A. 1-block staging backpressure.
  {
    constexpr std::size_t bytes = 64UL << 10;
    PatternFile const file{bytes};
    ScopedStream s1;
    ScopedStream s2;
    ScopedDeviceBuffer const d1{bytes};
    ScopedDeviceBuffer const d2{bytes};
    StreamGate gate;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = bytes;
    opts.host_staging.budget_bytes = bytes;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    gate.enqueue_on(s1.stream);
    kx::ReadOptions o1;
    o1.stream    = s1.stream;
    o1.device_id = 0;
    kx::ReadOptions o2;
    o2.stream    = s2.stream;
    o2.device_id = 0;

    GuardedBytesOp r1{
      context, context.read(object, {{0, bytes}, nullptr, {}, d1.data()}, o1), &gate};
    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] {
      return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
             1U;
    }));
    GuardedBytesOp r2{
      context, context.read(object, {{0, bytes}, nullptr, {}, d2.data()}, o2), &gate};
    EXPECT_FALSE(r2.wait_until_done(std::chrono::milliseconds{40}));

    gate.release();
    ASSERT_TRUE(r1.wait_until_done(std::chrono::seconds{10}));
    ASSERT_TRUE(r2.wait_until_done(std::chrono::seconds{10}));
    ASSERT_TRUE(r1.outcome().succeeded());
    ASSERT_TRUE(r2.outcome().succeeded());
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), bytes).data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), bytes).data(), 0, bytes));
  }

  // B. statx alignment 8192 with 4 KiB-aligned staging block -> automatic buffered fallback.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    PatternFile const file{block_sz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{8192, 8192, true});

    void* const raw =
      ::mmap(nullptr, block_sz + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(raw, MAP_FAILED);
    ASSERT_EQ(cuda.MemHostRegister(
                raw, block_sz + 4096, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP),
              CUDA_SUCCESS);
    kvikio::detail::ScopeExit cleanup([&] {
      (void)cuda.MemHostUnregister(raw);
      (void)::munmap(raw, block_sz + 4096);
    });
    std::size_t const shift   = (reinterpret_cast<std::uintptr_t>(raw) % 8192 == 4096) ? 0U : 4096U;
    void* const misaligned_8k = static_cast<std::uint8_t*>(raw) + shift;
    kx::HostStagingOptions st_opts;
    st_opts.block_bytes = block_sz;
    st_opts.blocks      = {misaligned_8k};
    auto pool           = kd::HostStagingPool::from_external(st_opts, 1);

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = pool.blocks_for_reactor(0);
    cfg.staging_block_bytes = pool.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-statx8k"};
    reactor.start();

    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{block_sz};
    std::array<kx::ReadSlice, 1> const slices{{{{0, block_sz}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait());
    ASSERT_EQ(run.error, nullptr);
    EXPECT_EQ(reactor.take_gauges().direct_ops_submitted, 0U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), block_sz).data(), 0, block_sz));
    reactor.shutdown();
  }

  // C. Per-GPU group with 2 read reactors distributes GPU reads across both workers.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    PatternFile const file{block_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    kx::ReactorGroup g0;
    g0.device_id         = 0;
    g0.num_read_reactors = 2;
    g0.host_staging      = kx::HostStagingOptions{block_sz, block_sz};
    std::array<kx::ReactorGroup, 1> const groups{g0};

    kd::IoUringTransport transport{kx::IoUringOptions{}, kx::HostStagingOptions{}, groups, nullptr};
    auto const reactors = transport.reactors();
    ASSERT_EQ(reactors.size(), 2U);

    ScopedStream s0;
    ScopedStream s1;
    StreamGate gate;
    gate.enqueue_on(s0.stream);
    ScopedDeviceBuffer const d0{block_sz};
    ScopedDeviceBuffer const d1{block_sz};
    std::array<kx::ReadSlice, 1> const sl0{{{{0, block_sz}, nullptr, {}, d0.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl1{{{{0, block_sz}, nullptr, {}, d1.data(), 2}}};
    std::array<kd::RequestNode, kd::max_dispatch_fanout> nodes0{};
    std::array<kd::RequestNode, kd::max_dispatch_fanout> nodes1{};
    DirectReactorRun run0;
    DirectReactorRun run1;
    kvikio::detail::ScopeExit drain([&]() noexcept {
      gate.release();
      transport.request_stop();
      transport.join();
    });
    run0.reset_for_transport(block_sz);
    run1.reset_for_transport(block_sz);
    transport.submit(
      run0, *local_file, &run0, sl0, block_sz, 1, kx::IoPriority::HIGH, nodes0, 0, s0.stream, true);
    ASSERT_TRUE(gate.wait_entered());
    transport.submit(
      run1, *local_file, &run1, sl1, block_sz, 1, kx::IoPriority::HIGH, nodes1, 0, s1.stream, true);
    gate.release();
    ASSERT_TRUE(run0.wait());
    ASSERT_TRUE(run1.wait());
    for (auto const* run : {&run0, &run1}) {
      EXPECT_EQ(run->error, nullptr);
      EXPECT_FALSE(run->stopped);
      EXPECT_EQ(run->completed_bytes, block_sz);
    }
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), block_sz).data(), 0, block_sz));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), block_sz).data(), 0, block_sz));
    EXPECT_GT(reactors[0]->take_gauges().requests_started, 0U);
    EXPECT_GT(reactors[1]->take_gauges().requests_started, 0U);
    transport.join();
  }

  // D. Inherited CPU affinity subset & disjoint rejection.
  {
    cpu_set_t orig_mask{};
    ASSERT_EQ(::sched_getaffinity(0, sizeof(orig_mask), &orig_mask), 0);
    int allowed_cpu   = -1;
    int forbidden_cpu = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
      if (CPU_ISSET(c, &orig_mask)) {
        if (allowed_cpu < 0) {
          allowed_cpu = c;
        } else if (forbidden_cpu < 0) {
          forbidden_cpu = c;
        }
      }
    }
    ASSERT_GE(allowed_cpu, 0);
    cpu_set_t restricted{};
    CPU_ZERO(&restricted);
    CPU_SET(allowed_cpu, &restricted);
    ASSERT_EQ(::sched_setaffinity(0, sizeof(restricted), &restricted), 0);
    kvikio::detail::ScopeExit restore(
      [&] { (void)::sched_setaffinity(0, sizeof(orig_mask), &orig_mask); });

    if (forbidden_cpu >= 0) {
      kx::IoContextOptions bad_opts;
      kx::ReactorGroup bad_group{0};
      bad_group.cpus         = {forbidden_cpu};
      bad_group.host_staging = kx::HostStagingOptions{64UL << 10, 64UL << 10};
      bad_opts.reactor_groups.push_back(std::move(bad_group));
      EXPECT_THROW((void)kx::IoContext(bad_opts), std::invalid_argument);
    }

    PatternFile const file{4096};
    AlignedBuffer h_buf{4096};
    std::atomic<int> worker_cpu{-1};
    std::atomic<bool> mask_subset{false};
    std::pair<std::atomic<int>*, std::atomic<bool>*> ud{&worker_cpu, &mask_subset};
    kx::ReadyChunkCallback const bound_cb{
      +[](std::span<kx::ReadyChunk const>, void* user_data) noexcept {
        auto* pair = static_cast<std::pair<std::atomic<int>*, std::atomic<bool>*>*>(user_data);
        cpu_set_t wmask{};
        if (::pthread_getaffinity_np(::pthread_self(), sizeof(wmask), &wmask) == 0) {
          pair->first->store(::sched_getcpu(), std::memory_order_relaxed);
          bool only_allowed = true;
          for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &wmask) && c != ::sched_getcpu()) { only_allowed = false; }
          }
          pair->second->store(only_allowed, std::memory_order_relaxed);
        }
      },
      &ud};
    std::array<kx::ReadSlice, 1> const slices{{{{0, 4096}, h_buf.data()}}};

    kx::IoContextOptions ok_opts;
    kx::ReactorGroup ok_group{0};
    ok_group.cpus         = forbidden_cpu >= 0 ? std::vector<int>{allowed_cpu, forbidden_cpu}
                                               : std::vector<int>{allowed_cpu};
    ok_group.host_staging = kx::HostStagingOptions{64UL << 10, 64UL << 10};
    ok_opts.reactor_groups.push_back(std::move(ok_group));
    kx::IoContext context{ok_opts};
    auto const object = context.open(file.path());
    auto const res    = run_borrowed_batch_read(context, object, slices, {}, bound_cb);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_TRUE(res.outcome.succeeded());
    EXPECT_EQ(worker_cpu.load(), allowed_cpu);
    EXPECT_TRUE(mask_subset.load());
  }
}

// =================================================================================================
// 4. D4 Progress, DEFER_TASKRUN Flush, Scheduling/Cancellation & F07/F14/F15 Preemption Accuracy
// =================================================================================================

TEST_F(IoUringGpuReactorTest,
       d4_independent_progress_defer_taskrun_flush_and_post_submit_copy_completion)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  constexpr std::size_t host_sz  = 4096;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  // A. Independent GPU read progress: disk empty, zero extra wakes/requests/close.
  {
    ScopedStream s;
    ScopedDeviceBuffer const d{block_sz};
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = false;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-indep-prog"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl{{{{0, block_sz}, nullptr, {}, d.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop([&]() noexcept { reactor.shutdown(); });
    run.submit(reactor, *local_file, sl, s.stream);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_EQ(run.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d.data(), block_sz).data(), 0, block_sz));
    reactor.shutdown();
  }

  auto const expect_copy = [&](DirectReactorRun const& request, kx::ReadSlice const& slice) {
    EXPECT_EQ(request.error, nullptr);
    EXPECT_FALSE(request.stopped);
    EXPECT_EQ(request.completed_bytes, block_sz);
    EXPECT_TRUE(
      holds_pattern(copy_device_elsewhere(slice.device_buffer, block_sz).data(), 0, block_sz));
  };

  // B. DEFER_TASKRUN flush: when IORING_SQ_TASKRUN is set without a CQE and D0's H2D finishes
  //    making D1 expandable, wait_for_events() must flush via zero-submit io_uring_get_events
  //    BEFORE submitting D1.
  {
    ScopedStream stream0;
    ScopedStream stream1;
    ScopedDeviceBuffer const d0{block_sz};
    ScopedDeviceBuffer const d1{block_sz};
    fill_device_sync(d0.data(), 0xAA, block_sz);
    fill_device_sync(d1.data(), 0xBB, block_sz);
    AlignedBuffer host_buf{host_sz};
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 1;
    cfg.low_service_interval = 0;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp01-gpu"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_d0{{{{0, block_sz}, nullptr, {}, d0.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_d1{{{{0, block_sz}, nullptr, {}, d1.data(), 2}}};
    std::array<kx::ReadSlice, 1> const sl_host{{{{0, host_sz}, host_buf.data(), {}, nullptr, 3}}};
    StreamGate gate;
    DirectReactorRun run_d0;
    DirectReactorRun run_d1;
    DirectReactorRun run_host;

    std::mutex sync_mu;
    std::condition_variable sync_cv;
    bool taskrun_ready{false};
    bool d0_synced{false};
    std::atomic<bool> arm_async{false};
    std::atomic<bool> async_submitted{false};
    std::atomic<bool> after_hook_ran{false};
    std::atomic<bool> sampled_after_async{false};
    bool deferred            = false;
    bool pending_without_cqe = false;
    [[maybe_unused]] std::uint64_t host_tag{};
    std::atomic<unsigned> get_events_before_d1{0};

    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      {
        std::lock_guard lock(sync_mu);
        d0_synced = true;
        sync_cv.notify_all();
      }
      {
        std::lock_guard lock(sqe_rec.recorder.mutex);
        sqe_rec.recorder.on_before_submit = nullptr;
        sqe_rec.recorder.on_after_submit  = nullptr;
      }
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream0.stream);
    ASSERT_TRUE(gate.wait_entered());
    run_d0.submit(reactor, *local_file, sl_d0, stream0.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_until([&] {
      return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
             1U;
    }));
    run_d1.submit(reactor, *local_file, sl_d1, stream1.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().requests_started == 2U; }));

    {
      std::lock_guard lock(sqe_rec.recorder.mutex);
      sqe_rec.recorder.on_before_submit = [&](io_uring* ring) {
        for (unsigned idx = ring->sq.sqe_head; idx != ring->sq.sqe_tail; ++idx) {
          auto& sqe = ring->sq.sqes[idx & ring->sq.ring_mask];
          if (sqe.opcode != IORING_OP_READ && sqe.opcode != IORING_OP_READV &&
              sqe.opcode != IORING_OP_READ_FIXED)
            continue;
          if (arm_async.exchange(false, std::memory_order_acq_rel)) {
            sqe.flags |= IOSQE_ASYNC;
            host_tag = sqe.user_data;
            sqe_rec.recorder.get_events_calls.store(0, std::memory_order_release);
            async_submitted.store(true, std::memory_order_release);
          } else if (async_submitted.load(std::memory_order_acquire) &&
                     !sampled_after_async.exchange(true, std::memory_order_acq_rel)) {
            get_events_before_d1.store(sqe_rec.recorder.get_events_calls.load(),
                                       std::memory_order_release);
          }
          break;
        }
      };
      sqe_rec.recorder.on_after_submit = [&](io_uring* ring) {
        if (!async_submitted.load(std::memory_order_acquire) ||
            after_hook_ran.exchange(true, std::memory_order_acq_rel)) {
          return;
        }
#if defined(IORING_SQ_TASKRUN) && defined(IORING_SETUP_DEFER_TASKRUN)
        deferred = (ring->flags & IORING_SETUP_DEFER_TASKRUN) != 0;
        if (deferred) {
          pending_without_cqe = wait_until([&] {
            return (std::atomic_ref<unsigned>{*ring->sq.kflags}.load(std::memory_order_relaxed) &
                    IORING_SQ_TASKRUN) != 0U;
          });
          unsigned head;
          io_uring_cqe* cqe;
          io_uring_for_each_cqe(ring, head, cqe)
          {
            if (cqe->user_data == host_tag) { pending_without_cqe = false; }
          }
        }
#else
        (void)ring;
#endif
        std::unique_lock lock(sync_mu);
        taskrun_ready = true;
        sync_cv.notify_all();
        sync_cv.wait(lock, [&] { return d0_synced; });
      };
    }

    arm_async.store(true, std::memory_order_release);
    run_host.submit(reactor, *local_file, sl_host, nullptr, -1, kx::IoPriority::HIGH);
    {
      std::unique_lock lock(sync_mu);
      ASSERT_TRUE(sync_cv.wait_for(lock, std::chrono::seconds{5}, [&] { return taskrun_ready; }));
    }
    gate.release();
    ASSERT_EQ(cuda.StreamSynchronize(stream0.stream), CUDA_SUCCESS);
    {
      std::lock_guard lock(sync_mu);
      d0_synced = true;
      sync_cv.notify_all();
    }

    ASSERT_TRUE(run_d0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_d1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_host.wait(std::chrono::seconds{5}));
    expect_copy(run_d0, sl_d0[0]);
    expect_copy(run_d1, sl_d1[0]);
    EXPECT_EQ(run_host.error, nullptr);
    EXPECT_FALSE(run_host.stopped);
    EXPECT_TRUE(holds_pattern(host_buf.data(), 0, host_sz));
    EXPECT_TRUE(sampled_after_async.load());
    if (deferred) {
      EXPECT_TRUE(pending_without_cqe);
      EXPECT_GE(get_events_before_d1.load(), 1U);
    }
    reactor.shutdown();
  }

  // C. Post-submit copy completion launches queued GPU read D1 ahead of slow pipe without wake.
  {
    ScopedStream stream0;
    ScopedStream stream1;
    ScopedDeviceBuffer const dev_d0{block_sz};
    ScopedDeviceBuffer const dev_d1{block_sz};
    fill_device_sync(dev_d0.data(), 0xAA, block_sz);
    fill_device_sync(dev_d1.data(), 0xBB, block_sz);
    AlignedBuffer pipe_buf{16};
    SlowPipe slow_pipe{64};
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    ScopedSqeRecorder sqe_rec;
    SqeHoldState hold;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 1;
    cfg.low_service_interval = 0;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp05-copy"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_d0{{{{0, block_sz}, nullptr, {}, dev_d0.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_d1{{{{0, block_sz}, nullptr, {}, dev_d1.data(), 2}}};
    std::array<kx::ReadSlice, 1> const sl_pipe{{{{0, 16}, pipe_buf.data(), {}, nullptr, 3}}};
    StreamGate gate;
    DirectReactorRun run_d0;
    DirectReactorRun run_d1;
    DirectReactorRun run_pipe;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      hold.release();
      gate.release();
      slow_pipe.close_writer();
      reactor.shutdown();
    });

    gate.enqueue_on(stream0.stream);
    ASSERT_TRUE(gate.wait_entered());
    run_d0.submit(reactor, *local_file, sl_d0, stream0.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_until([&] {
      return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
             1U;
    }));
    run_d1.submit(reactor, *local_file, sl_d1, stream1.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().requests_started == 2U; }));

    hold.hold_on_fd(sqe_rec.recorder, slow_pipe.read_fd());
    run_pipe.submit(reactor, *slow_pipe.file, sl_pipe, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(hold.wait_entered());

    gate.release();
    ASSERT_EQ(cuda.StreamSynchronize(stream0.stream), CUDA_SUCCESS);
    hold.release();

    ASSERT_TRUE(run_d0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_d1.wait(std::chrono::seconds{5}));
    expect_copy(run_d0, sl_d0[0]);
    expect_copy(run_d1, sl_d1[0]);
    EXPECT_FALSE(run_pipe.wait(std::chrono::milliseconds{0}));

    ASSERT_TRUE(slow_pipe.write_bytes(16, 0xA5));
    ASSERT_TRUE(run_pipe.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_pipe.error, nullptr);
    EXPECT_FALSE(run_pipe.stopped);
    EXPECT_TRUE(
      std::all_of(pipe_buf.data(), pipe_buf.data() + 16, [](auto b) { return b == 0xA5; }));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, d4_high_stall_64of64_grants_and_low_grant_bypass_pass_limit)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  // A. HIGH GPU staging-stalled & cancelled does not starve LOW host; plus 64/64 per-slot grant
  //    progression (all 64 slots granted deterministically across passes).
  {
    ScopedStream stream0;
    ScopedDeviceBuffer const d_hold{block_sz};
    ScopedDeviceBuffer const d_stall{block_sz};
    AlignedBuffer low_buf{4096};
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 1;
    cfg.low_service_interval = 1;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-d4-starve"};
    reactor.start();

    StreamGate gate;
    gate.enqueue_on(stream0.stream);
    ASSERT_TRUE(gate.wait_entered());
    std::array<kx::ReadSlice, 1> const sl_hold{{{{0, block_sz}, nullptr, {}, d_hold.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_stall{{{{0, block_sz}, nullptr, {}, d_stall.data(), 2}}};
    std::array<kx::ReadSlice, 1> const sl_low{{{{0, 4096}, low_buf.data(), {}, nullptr, 3}}};
    DirectReactorRun r_hold;
    DirectReactorRun r_stall;
    DirectReactorRun r_low;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      gate.release();
      reactor.shutdown();
    });

    r_hold.submit(reactor, *local_file, sl_hold, stream0.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted >= block_sz; }));
    r_stall.submit(reactor, *local_file, sl_stall, stream0.stream, 0, kx::IoPriority::HIGH);
    r_low.submit(reactor, *local_file, sl_low, nullptr, -1, kx::IoPriority::LOW);
    ASSERT_TRUE(r_low.wait(std::chrono::seconds{5}));
    EXPECT_EQ(r_low.error, nullptr);
    EXPECT_TRUE(holds_pattern(low_buf.data(), 0, 4096));

    r_stall.request_stop();
    reactor.wake();
    ASSERT_TRUE(r_stall.wait(std::chrono::seconds{5}));
    EXPECT_TRUE(r_stall.stopped);
    gate.release();
    ASSERT_TRUE(r_hold.wait(std::chrono::seconds{5}));
    EXPECT_EQ(r_hold.error, nullptr);
    reactor.shutdown();
  }

  // B. 64/64 per-slot grant progression: 64 HIGH + 64 LOW requests with spp=1, interval=1 ->
  //    exact 64/64 low_service_grants.
  {
    constexpr std::size_t kCount = 64;
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 1;
    cfg.low_service_interval = 1;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-d4-64"};
    reactor.start();

    std::deque<AlignedBuffer> h_bufs;
    std::deque<AlignedBuffer> l_bufs;
    std::vector<std::array<kx::ReadSlice, 1>> h_sl(kCount);
    std::vector<std::array<kx::ReadSlice, 1>> l_sl(kCount);
    std::deque<DirectReactorRun> h_runs;
    std::deque<DirectReactorRun> l_runs;
    AlignedBuffer plug_buf{4096};
    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 999}}};
    WorkerPlug plug;
    DirectReactorRun r_plug;
    r_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      reactor.shutdown();
    });

    r_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    for (std::size_t i = 0; i < kCount; ++i) {
      h_bufs.emplace_back(4096);
      l_bufs.emplace_back(4096);
      h_sl[i] = {{{{0, 4096}, h_bufs.back().data(), {}, nullptr, i}}};
      l_sl[i] = {{{{0, 4096}, l_bufs.back().data(), {}, nullptr, 100 + i}}};
      h_runs.emplace_back();
      l_runs.emplace_back();
      h_runs.back().submit(reactor, *local_file, h_sl[i], nullptr, -1, kx::IoPriority::HIGH);
      l_runs.back().submit(reactor, *local_file, l_sl[i], nullptr, -1, kx::IoPriority::LOW);
    }
    plug.release();
    ASSERT_TRUE(r_plug.wait(std::chrono::seconds{5}));
    for (auto& r : h_runs) {
      ASSERT_TRUE(r.wait(std::chrono::seconds{10}));
      EXPECT_EQ(r.error, nullptr);
    }
    for (auto& r : l_runs) {
      ASSERT_TRUE(r.wait(std::chrono::seconds{10}));
      EXPECT_EQ(r.error, nullptr);
    }
    EXPECT_EQ(reactor.take_gauges().low_service_grants, kCount);
    reactor.shutdown();
  }

  // C1. `[D, M]` grant handoff under `spp = interval = 4` with sole staging held by gated `G0`
  //     (R:5670–5816): 4 HIGHs -> D stalls (0-op, keeps grant due) -> M runs host slice 0 (gets
  //     grant, rem=3, deferred to front) -> H5 -> after G0 releases staging, M slice 1 runs BEFORE
  //     D using its preserved grant (`low_service_grants == 1`, `preemptions == 0`).
  {
    ScopedStream stream0, stream1;
    ScopedDeviceBuffer const dev_g0{block_sz}, dev_d{40960}, dev_m{32768};
    AlignedBuffer plug_buf{4096}, h1_buf{4096}, h2_buf{8192}, h3_buf{12288}, h4_buf{16384},
      h5_buf{20480}, m_host_buf{24576};
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 4;
    cfg.low_service_interval = 4;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp02-dm"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_g0{{{{0, block_sz}, nullptr, {}, dev_g0.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 2}}};
    std::array<kx::ReadSlice, 1> const sl_h1{{{{0, 4096}, h1_buf.data(), {}, nullptr, 11}}};
    std::array<kx::ReadSlice, 1> const sl_h2{{{{0, 8192}, h2_buf.data(), {}, nullptr, 12}}};
    std::array<kx::ReadSlice, 1> const sl_h3{{{{0, 12288}, h3_buf.data(), {}, nullptr, 13}}};
    std::array<kx::ReadSlice, 1> const sl_h4{{{{0, 16384}, h4_buf.data(), {}, nullptr, 14}}};
    std::array<kx::ReadSlice, 1> const sl_h5{{{{0, 20480}, h5_buf.data(), {}, nullptr, 15}}};
    std::array<kx::ReadSlice, 1> const sl_d{{{{0, 40960}, nullptr, {}, dev_d.data(), 21}}};
    std::array<kx::ReadSlice, 2> const sl_m{{
      {{0, 24576}, m_host_buf.data(), {}, nullptr, 22},
      {{0, 32768}, nullptr, {}, dev_m.data(), 23},
    }};

    StreamGate gate;
    WorkerPlug plug;
    DirectReactorRun run_g0, run_plug, run_h1, run_h2, run_h3, run_h4, run_h5, run_d, run_m;
    std::atomic<int> m_host_ready{0};
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    run_m.on_ready_hook    = [&](std::span<kx::ReadyChunk const> batch) {
      for (auto const& c : batch) {
        if (c.memory_kind == kx::MemoryKind::HOST) {
          m_host_ready.fetch_add(1, std::memory_order_release);
        }
      }
    };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream0.stream);
    ASSERT_TRUE(gate.wait_entered());
    run_g0.submit(reactor, *local_file, sl_g0, stream0.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_until([&] {
      return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
             1U;
    }));
    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    sqe_rec.recorder.reset();
    run_h1.submit(reactor, *local_file, sl_h1, nullptr, -1, kx::IoPriority::HIGH);
    run_h2.submit(reactor, *local_file, sl_h2, nullptr, -1, kx::IoPriority::HIGH);
    run_h3.submit(reactor, *local_file, sl_h3, nullptr, -1, kx::IoPriority::HIGH);
    run_h4.submit(reactor, *local_file, sl_h4, nullptr, -1, kx::IoPriority::HIGH);
    run_h5.submit(reactor, *local_file, sl_h5, nullptr, -1, kx::IoPriority::HIGH);
    run_d.submit(reactor, *local_file, sl_d, stream1.stream, 0, kx::IoPriority::LOW);
    run_m.submit(reactor, *local_file, sl_m, stream1.stream, 0, kx::IoPriority::LOW);
    plug.release();

    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h2.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h3.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h4.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h5.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(wait_until([&] { return m_host_ready.load(std::memory_order_acquire) == 1; }));
    EXPECT_FALSE(run_d.wait(std::chrono::milliseconds{30}));
    EXPECT_FALSE(run_m.wait(std::chrono::milliseconds{0}));

    auto const before_rel = sqe_rec.recorder.snapshot();
    ASSERT_EQ(before_rel.size(), 6U);
    EXPECT_EQ(before_rel[4].len, 24576U);  // M slice 0 (host)
    EXPECT_EQ(before_rel[5].len, 20480U);  // H5
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);
    EXPECT_EQ(reactor.take_gauges().preemptions, 0U);

    gate.release();
    ASSERT_TRUE(run_g0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_m.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));
    auto const after_rel = sqe_rec.recorder.snapshot();
    ASSERT_EQ(after_rel.size(), 8U);
    EXPECT_EQ(after_rel[6].len, 32768U);  // M slice 1 beat D via preserved grant
    EXPECT_EQ(after_rel[7].len, 40960U);  // D
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);
    EXPECT_EQ(reactor.take_gauges().preemptions, 0U);
    reactor.shutdown();
  }

  // C2. Preserved 1-op grant bypass, at-most-one non-grant bypass per pass, AND 0-op failure
  //     (`L_fail`) does not consume the per-pass bypass slot (R:5818–5949).
  {
    ScopedStream stream0;
    ScopedStream stream1;
    ScopedDeviceBuffer const dev_d{48};
    ScopedDeviceBuffer const dev_h2{16384};
    AlignedBuffer plug_buf{4096};
    AlignedBuffer h_buf{16};
    AlignedBuffer l1_buf{4096};
    AlignedBuffer l2_buf{8192};
    SlowPipe pipe_h{64};
    SlowPipe pipe_d{64};
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 2;
    cfg.low_service_interval = 1;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp02-grant"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 1> const sl_h{{{{0, 16}, h_buf.data(), {}, nullptr, 2}}};
    std::array<kx::ReadSlice, 2> const sl_d{{
      {{0, 24}, nullptr, {}, dev_d.data(), 3},
      {{0, 24}, nullptr, {}, static_cast<std::uint8_t*>(dev_d.data()) + 24, 4},
    }};
    std::array<kx::ReadSlice, 1> const sl_fail{{{{0, 4096}, nullptr, {}, nullptr, 5}}};
    std::array<kx::ReadSlice, 1> const sl_l1{{{{0, 4096}, l1_buf.data(), {}, nullptr, 6}}};
    std::array<kx::ReadSlice, 1> const sl_l2{{{{0, 8192}, l2_buf.data(), {}, nullptr, 7}}};
    std::array<kx::ReadSlice, 1> const sl_h2{{{{0, 16384}, nullptr, {}, dev_h2.data(), 8}}};

    WorkerPlug plug;
    DirectReactorRun run_plug, run_h, run_d, run_fail, run_l1, run_l2, run_h2;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_h.close_writer();
      pipe_d.close_writer();
      reactor.shutdown();
    });

    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    sqe_rec.recorder.reset();
    run_h.submit(reactor, *pipe_h.file, sl_h, nullptr, -1, kx::IoPriority::HIGH);
    run_d.submit(reactor, *pipe_d.file, sl_d, stream0.stream, 0, kx::IoPriority::LOW);
    run_fail.submit(reactor, *local_file, sl_fail, nullptr, -1, kx::IoPriority::LOW);
    run_l1.submit(reactor, *local_file, sl_l1, nullptr, -1, kx::IoPriority::LOW);
    run_l2.submit(reactor, *local_file, sl_l2, nullptr, -1, kx::IoPriority::LOW);
    plug.release();

    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_fail.wait(std::chrono::seconds{5}));
    EXPECT_NE(run_fail.error, nullptr);
    EXPECT_FALSE(run_fail.stopped);
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l2.wait(std::chrono::seconds{5}));
    auto const mid_sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(mid_sqes.size(), 4U);
    EXPECT_EQ(mid_sqes[2].len, 4096U);
    EXPECT_EQ(mid_sqes[3].len, 8192U);
    EXPECT_EQ(mid_sqes[0].submit_batch, mid_sqes[1].submit_batch);
    EXPECT_EQ(mid_sqes[1].submit_batch, mid_sqes[2].submit_batch);
    EXPECT_GT(mid_sqes[3].submit_batch, mid_sqes[2].submit_batch);
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);

    // Queue competing device HIGH H2 while D slice 0 holds sole staging -> D slice 1 beats H2 via
    // preserved grant (`low_service_grants == 1U`).
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder));
    auto const before_h2 = sqe_rec.recorder.submit_and_wait_returns.load();
    run_h2.submit(reactor, *local_file, sl_h2, stream1.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_h2 + 1U));
    EXPECT_EQ(reactor.take_gauges().queued_requests, 2U);
    EXPECT_EQ(sqe_rec.recorder.snapshot().size(), 4U);
    EXPECT_EQ(run_d.tasks_remaining(), 2U);
    EXPECT_EQ(run_d.terminal_count.load(), 0U);
    EXPECT_EQ(run_h2.terminal_count.load(), 0U);
    ASSERT_TRUE(pipe_d.write_bytes(24, 0x33));
    ASSERT_TRUE(pipe_d.write_bytes(24, 0x44));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h2.wait(std::chrono::seconds{5}));
    auto const after_sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(after_sqes.size(), 6U);
    EXPECT_EQ(after_sqes[4].fd, pipe_d.read_fd());
    EXPECT_EQ(after_sqes[5].len, 16384U);
    for (auto const* run : {&run_l1, &run_l2, &run_d, &run_h2}) {
      EXPECT_EQ(run->error, nullptr);
      EXPECT_FALSE(run->stopped);
    }
    EXPECT_TRUE(holds_pattern(l1_buf.data(), 0, 4096));
    EXPECT_TRUE(holds_pattern(l2_buf.data(), 0, 8192));
    auto const got_d = copy_device_elsewhere(dev_d.data(), 48);
    EXPECT_TRUE(std::all_of(got_d.begin(), got_d.begin() + 24, [](auto b) { return b == 0x33; }));
    EXPECT_TRUE(std::all_of(got_d.begin() + 24, got_d.end(), [](auto b) { return b == 0x44; }));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_h2.data(), 16384).data(), 0, 16384));
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);
    ASSERT_TRUE(pipe_h.write_bytes(16, 0x55));
    ASSERT_TRUE(run_h.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }

  // D. Five First-node pass-limit & preemption modes `{LOW, LOW_AT_LIMIT, HIGH_AT_LIMIT,
  //    MIXED_HIGH, MIXED_LOW}` (R:5955–6057).
  enum class First { LOW, LOW_AT_LIMIT, HIGH_AT_LIMIT, MIXED_HIGH, MIXED_LOW };
  for (auto const first : {First::LOW,
                           First::LOW_AT_LIMIT,
                           First::HIGH_AT_LIMIT,
                           First::MIXED_HIGH,
                           First::MIXED_LOW}) {
    SCOPED_TRACE(static_cast<int>(first));
    bool const grant = first == First::MIXED_LOW;
    bool const high  = first == First::HIGH_AT_LIMIT || first == First::MIXED_HIGH || grant;
    ScopedStream stream0;
    ScopedDeviceBuffer const dev_d{48};
    ScopedDeviceBuffer const dev_m{16};
    AlignedBuffer plug_buf{4096}, l_buf{4096}, h_buf{4096}, m_buf{16}, h0_buf{16};
    SlowPipe pipe_d{64}, pipe_m{64};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = first == First::LOW ? 4 : 1;
    cfg.low_service_interval = grant ? 1 : 0;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp02-first5"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 2> const sl_d{{
      {{0, 24}, nullptr, {}, dev_d.data(), 2},
      {{0, 24}, nullptr, {}, static_cast<std::uint8_t*>(dev_d.data()) + 24, 3},
    }};
    std::array<kx::ReadSlice, 1> const sl_l{{{{0, 4096}, l_buf.data(), {}, nullptr, 4}}};
    std::array<kx::ReadSlice, 1> const sl_h{{{{0, 4096}, h_buf.data(), {}, nullptr, 5}}};
    std::array<kx::ReadSlice, 2> const sl_m{{
      {{0, 16}, m_buf.data(), {}, nullptr, 6},
      {{0, 16}, nullptr, {}, dev_m.data(), 7},
    }};
    std::array<kx::ReadSlice, 1> const sl_h0{{{{0, 16}, h0_buf.data(), {}, nullptr, 8}}};

    WorkerPlug plug;
    DirectReactorRun run_plug, run_h0, run_m, run_d, run_l, run_h;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_d.close_writer();
      pipe_m.close_writer();
      reactor.shutdown();
    });

    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    if (grant) { run_h0.submit(reactor, *pipe_m.file, sl_h0, nullptr, -1, kx::IoPriority::HIGH); }
    if (first == First::MIXED_HIGH || grant) {
      run_m.submit(reactor,
                   *pipe_m.file,
                   sl_m,
                   stream0.stream,
                   0,
                   grant ? kx::IoPriority::LOW : kx::IoPriority::HIGH);
    }
    run_d.submit(reactor,
                 *pipe_d.file,
                 sl_d,
                 stream0.stream,
                 0,
                 high ? kx::IoPriority::HIGH : kx::IoPriority::LOW);
    run_l.submit(reactor, *local_file, sl_l, nullptr, -1, kx::IoPriority::LOW);
    plug.release();

    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l.wait(std::chrono::seconds{5}));
    run_h.submit(reactor, *local_file, sl_h, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(run_h.wait(std::chrono::seconds{5}));
    EXPECT_EQ(reactor.take_gauges().preemptions, high ? 0U : 1U);
    EXPECT_EQ(run_d.tasks_remaining(), 2U);
    EXPECT_EQ(run_d.terminal_count.load(), 0U);

    if (first == First::MIXED_HIGH || grant) { ASSERT_TRUE(pipe_m.write_bytes(grant ? 48 : 32)); }
    ASSERT_TRUE(pipe_d.write_bytes(48, 0x66));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));
    if (grant) { ASSERT_TRUE(run_h0.wait(std::chrono::seconds{5})); }
    if (first == First::MIXED_HIGH || grant) { ASSERT_TRUE(run_m.wait(std::chrono::seconds{5})); }
    for (auto const* run : {&run_h, &run_l, &run_d}) {
      EXPECT_EQ(run->error, nullptr);
      EXPECT_FALSE(run->stopped);
    }
    auto const copied = copy_device_elsewhere(dev_d.data(), 48);
    EXPECT_TRUE(std::all_of(copied.begin(), copied.end(), [](auto b) { return b == 0x66; }));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, d4_f07_f14_precise_cancel_unblock_and_combined_cancel_predicate)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  // A. Cancel real blocker L0 vs unrelated L_tail & pure wake (R:6069–6184).
  for (bool const d_in_high : {true, false}) {
    SCOPED_TRACE(d_in_high ? "a1_d_in_high" : "a2_d_in_low");
    ScopedStream stream0;
    ScopedDeviceBuffer const dev_g0{block_sz};
    ScopedDeviceBuffer const dev_d{block_sz};
    AlignedBuffer plug_buf{4096}, l0_buf{32}, l1_buf{4096}, tail_buf{4096};
    SlowPipe pipe_l0{64};
    ScopedSqeRecorder sqe_rec;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 1;
    cfg.low_service_interval = 0;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp04-a"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_g0{{{{0, block_sz}, nullptr, {}, dev_g0.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 2}}};
    std::array<kx::ReadSlice, 1> const sl_d{{{{0, block_sz}, nullptr, {}, dev_d.data(), 3}}};
    std::array<kx::ReadSlice, 2> const sl_l0{{
      {{0, 16}, l0_buf.data(), {}, nullptr, 4},
      {{0, 16}, l0_buf.data() + 16, {}, nullptr, 5},
    }};
    std::array<kx::ReadSlice, 1> const sl_l1{{{{0, 4096}, l1_buf.data(), {}, nullptr, 6}}};
    std::array<kx::ReadSlice, 1> const sl_tail{{{{0, 4096}, tail_buf.data(), {}, nullptr, 7}}};

    StreamGate gate;
    WorkerPlug plug;
    DirectReactorRun run_g0, run_plug, run_d, run_l0, run_l1, run_tail;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_l0.close_writer();
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream0.stream);
    ASSERT_TRUE(gate.wait_entered());
    run_g0.submit(reactor, *local_file, sl_g0, stream0.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_until([&] {
      return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
             1U;
    }));
    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    run_d.submit(reactor,
                 *local_file,
                 sl_d,
                 stream0.stream,
                 0,
                 d_in_high ? kx::IoPriority::HIGH : kx::IoPriority::LOW);
    run_l0.submit(reactor, *pipe_l0.file, sl_l0, nullptr, -1, kx::IoPriority::LOW);
    run_l1.submit(reactor, *local_file, sl_l1, nullptr, -1, kx::IoPriority::LOW);
    run_tail.submit(reactor, *local_file, sl_tail, nullptr, -1, kx::IoPriority::LOW);
    plug.release();
    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));

    auto const base_bytes = block_sz + 4096U + 16U;
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted == base_bytes; }));
    ASSERT_TRUE(wait_for_timed_roundtrip(sqe_rec.recorder));
    // Cancelling unrelated tail L_tail must NOT advance L1.
    run_tail.request_stop();
    reactor.wake();
    ASSERT_TRUE(run_tail.wait(std::chrono::seconds{5}));
    EXPECT_TRUE(run_tail.stopped);
    ASSERT_TRUE(wait_for_timed_roundtrip(sqe_rec.recorder));
    EXPECT_FALSE(run_l1.wait(std::chrono::milliseconds{0}));
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, base_bytes);

    // Cancelling true blocker L0 immediately completes L1 while gate & pipe stay held.
    run_l0.request_stop();
    reactor.wake();
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_l1.error, nullptr);
    EXPECT_FALSE(run_l0.wait(std::chrono::milliseconds{0}));

    ASSERT_TRUE(pipe_l0.write_bytes(16, 0x77));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    EXPECT_TRUE(run_l0.stopped);
    gate.release();
    ASSERT_TRUE(run_g0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }

  // A2. Mixed HIGH cancel `(b1)` & `(b2)` (R:6185–6303):
  //     - (b1) `HIGH=[D(stalled), H(2-op pipe)]`, `LOW=[L(host)]`: cancelling H leaves only
  //            staging-stalled D -> L completes immediately while gate & pipe stay held.
  //     - (b2) `HIGH=[D(stalled), H(2-op pipe), H2(2-op pipe)]`, `LOW=[L(host)]`: cancelling H
  //            still leaves runnable H2 -> neither H2 slice 1 nor L is submitted.
  for (bool const keep_second_high : {false, true}) {
    SCOPED_TRACE(keep_second_high ? "b2_keep_h2" : "b1_last_runnable_high");
    ScopedStream stream0, stream1;
    ScopedDeviceBuffer const dev_g0{block_sz}, dev_d{block_sz};
    AlignedBuffer plug_buf{4096}, h_buf{32}, h2_buf{32}, l_buf{4096};
    SlowPipe pipe_h{64}, pipe_h2{64};
    ScopedSqeRecorder sqe_rec;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 1;
    cfg.low_service_interval = 0;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp04-b"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_g0{{{{0, block_sz}, nullptr, {}, dev_g0.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 2}}};
    std::array<kx::ReadSlice, 1> const sl_d{{{{0, block_sz}, nullptr, {}, dev_d.data(), 3}}};
    std::array<kx::ReadSlice, 2> const sl_h{{
      {{0, 16}, h_buf.data(), {}, nullptr, 4},
      {{0, 16}, h_buf.data() + 16, {}, nullptr, 5},
    }};
    std::array<kx::ReadSlice, 2> const sl_h2{{
      {{0, 16}, h2_buf.data(), {}, nullptr, 6},
      {{0, 16}, h2_buf.data() + 16, {}, nullptr, 7},
    }};
    std::array<kx::ReadSlice, 1> const sl_l{{{{0, 4096}, l_buf.data(), {}, nullptr, 8}}};

    StreamGate gate;
    WorkerPlug plug;
    DirectReactorRun run_g0, run_plug, run_d, run_h, run_h2, run_l;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_h.close_writer();
      pipe_h2.close_writer();
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream0.stream);
    ASSERT_TRUE(gate.wait_entered());
    run_g0.submit(reactor, *local_file, sl_g0, stream0.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_until([&] {
      return batch_obs.script.completed_calls.load() + async_obs.script.completed_calls.load() >=
             1U;
    }));
    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    run_d.submit(reactor, *local_file, sl_d, stream1.stream, 0, kx::IoPriority::HIGH);
    run_h.submit(reactor, *pipe_h.file, sl_h, nullptr, -1, kx::IoPriority::HIGH);
    if (keep_second_high) {
      run_h2.submit(reactor, *pipe_h2.file, sl_h2, nullptr, -1, kx::IoPriority::HIGH);
    }
    run_l.submit(reactor, *local_file, sl_l, nullptr, -1, kx::IoPriority::LOW);
    plug.release();
    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));

    auto const expected_bytes = block_sz + 4096U + (keep_second_high ? 32U : 16U);
    ASSERT_TRUE(
      wait_until([&] { return reactor.take_gauges().bytes_submitted == expected_bytes; }));
    ASSERT_TRUE(wait_for_timed_roundtrip(sqe_rec.recorder));
    EXPECT_FALSE(run_l.wait(std::chrono::milliseconds{0}));

    run_h.request_stop();
    reactor.wake();
    if (!keep_second_high) {
      ASSERT_TRUE(run_l.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run_l.error, nullptr);
      EXPECT_TRUE(holds_pattern(l_buf.data(), 0, 4096));
      EXPECT_FALSE(run_h.wait(std::chrono::milliseconds{0}));
      EXPECT_FALSE(run_g0.wait(std::chrono::milliseconds{0}));
    } else {
      ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().queued_requests == 3U; }));
      ASSERT_TRUE(wait_for_timed_roundtrip(sqe_rec.recorder));
      EXPECT_FALSE(run_l.wait(std::chrono::milliseconds{0}));
      EXPECT_EQ(reactor.take_gauges().bytes_submitted, expected_bytes);
      ASSERT_TRUE(pipe_h2.write_bytes(32, 0x88));
      ASSERT_TRUE(run_h2.wait(std::chrono::seconds{5}));
      ASSERT_TRUE(run_l.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run_l.error, nullptr);
    }

    ASSERT_TRUE(pipe_h.write_bytes(16, 0x99));
    ASSERT_TRUE(run_h.wait(std::chrono::seconds{5}));
    EXPECT_TRUE(run_h.stopped);
    gate.release();
    ASSERT_TRUE(run_g0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }

  // B. Reverse check on `{DEVICE, HOST, PINNED, PAGEABLE}` (R:6304–6429).
  enum class Target { DEVICE, HOST, PINNED, PAGEABLE };
  for (auto const target : {Target::DEVICE, Target::HOST, Target::PINNED, Target::PAGEABLE}) {
    SCOPED_TRACE(static_cast<int>(target));
    bool const runnable = target == Target::HOST || target == Target::PINNED;
    ScopedStream stream0, stream1;
    ScopedDeviceBuffer const dev_l0{32}, dev_l1{block_sz};
    AlignedBuffer plug_buf{4096}, h0_buf{16}, h1_buf{48}, l1_host_buf{4096};
    ScopedPinnedBuffer const pinned{4096, 0xEE};
    auto* const host = target == Target::PINNED ? pinned.data() : l1_host_buf.data();
    SlowPipe pipe_h0{64}, pipe_h1{64}, pipe_l0{64};
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 2;
    cfg.low_service_interval = 1;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp04-c"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 1> const sl_h0{{{{0, 16}, h0_buf.data(), {}, nullptr, 2}}};
    std::array<kx::ReadSlice, 3> const sl_h1{{
      {{0, 16}, h1_buf.data(), {}, nullptr, 3},
      {{0, 16}, h1_buf.data() + 16, {}, nullptr, 4},
      {{0, 16}, h1_buf.data() + 32, {}, nullptr, 5},
    }};
    std::array<kx::ReadSlice, 2> const sl_l0{{
      {{0, 16}, nullptr, {}, dev_l0.data(), 6},
      {{0, 16}, nullptr, {}, static_cast<std::uint8_t*>(dev_l0.data()) + 16, 7},
    }};
    std::array<kx::ReadSlice, 1> const sl_l1{{{{0, 4096},
                                               target == Target::DEVICE ? nullptr : host,
                                               {},
                                               target == Target::HOST ? nullptr : dev_l1.data(),
                                               9}}};

    WorkerPlug plug;
    DirectReactorRun run_plug, run_h0, run_h1, run_l0, run_l1;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_h0.close_writer();
      pipe_h1.close_writer();
      pipe_l0.close_writer();
      reactor.shutdown();
    });

    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    run_h0.submit(reactor, *pipe_h0.file, sl_h0, nullptr, -1, kx::IoPriority::HIGH);
    run_h1.submit(reactor, *pipe_h1.file, sl_h1, nullptr, -1, kx::IoPriority::HIGH);
    run_l0.submit(reactor, *pipe_l0.file, sl_l0, stream0.stream, 0, kx::IoPriority::LOW);
    run_l1.submit(reactor,
                  *local_file,
                  sl_l1,
                  target == Target::HOST ? nullptr : stream1.stream,
                  target == Target::HOST ? -1 : 0,
                  kx::IoPriority::LOW);
    plug.release();
    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));

    auto const pass1_bytes = 4096U + 64U;
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted == pass1_bytes; }));
    ASSERT_TRUE(verify_pure_wake_roundtrip(reactor, sqe_rec.recorder));
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);

    auto const before_cancel = sqe_rec.recorder.submit_and_wait_returns.load();
    run_l0.request_stop();
    reactor.wake();
    if (!runnable) {
      ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_cancel + 1U));
      EXPECT_EQ(reactor.take_gauges().bytes_submitted, pass1_bytes);
      EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);
    } else {
      ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
      EXPECT_EQ(reactor.take_gauges().low_service_grants, 2U);
    }

    ASSERT_TRUE(pipe_h0.write_bytes(16, 0x11));
    ASSERT_TRUE(pipe_h1.write_bytes(48, 0x22));
    ASSERT_TRUE(pipe_l0.write_bytes(16, 0x33));
    ASSERT_TRUE(run_h0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }

  // C. F07 regression (`GRANTED`, `ORDINARY`, `BOTH_STALLED` + zero-progress pass -> preemptions=1)
  //    (R:6431–6539).
  enum class Head { GRANTED, ORDINARY, BOTH_STALLED };
  for (auto const mode : {Head::GRANTED, Head::ORDINARY, Head::BOTH_STALLED}) {
    SCOPED_TRACE(static_cast<int>(mode));
    bool const grant   = mode == Head::GRANTED;
    bool const stalled = mode == Head::BOTH_STALLED;
    ScopedStream stream0;
    ScopedDeviceBuffer const dev_l0{32}, dev_l1{16};
    AlignedBuffer plug_buf{4096}, h0_buf{16}, l1_buf{64};
    SlowPipe pipe_h0{64}, pipe_l0{64}, pipe_l1{128};
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = stalled ? 3 : 2;
    cfg.low_service_interval = 1;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f07-d"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 1> const sl_h0{{{{0, 16}, h0_buf.data(), {}, nullptr, 2}}};
    std::array<kx::ReadSlice, 2> const sl_l0{{
      {{0, 16}, nullptr, {}, dev_l0.data(), 3},
      {{0, 16}, nullptr, {}, static_cast<std::uint8_t*>(dev_l0.data()) + 16, 4},
    }};
    std::array<kx::ReadSlice, 4> const sl_l1{{
      {{0, 16}, l1_buf.data(), {}, nullptr, 5},
      {{0, 16}, l1_buf.data() + 16, {}, nullptr, 6},
      {{0, 16}, stalled ? nullptr : l1_buf.data() + 32, {}, stalled ? dev_l1.data() : nullptr, 7},
      {{0, 16}, l1_buf.data() + 48, {}, nullptr, 8},
    }};

    WorkerPlug plug;
    DirectReactorRun run_plug, run_h0, run_l0, run_l1;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_h0.close_writer();
      pipe_l0.close_writer();
      pipe_l1.close_writer();
      reactor.shutdown();
    });

    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    if (grant) { run_h0.submit(reactor, *pipe_h0.file, sl_h0, nullptr, -1, kx::IoPriority::HIGH); }
    run_l0.submit(reactor, *pipe_l0.file, sl_l0, stream0.stream, 0, kx::IoPriority::LOW);
    run_l1.submit(reactor,
                  *pipe_l1.file,
                  sl_l1,
                  stalled ? stream0.stream : nullptr,
                  stalled ? 0 : -1,
                  kx::IoPriority::LOW);
    plug.release();
    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));

    auto const pass1_bytes = 4096U + (grant ? 64U : 48U);
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted == pass1_bytes; }));
    if (stalled) {
      // Complete 1 pipe read of L1 to force a 0-op pass before cancelling L0 (F07 exact trigger!).
      ASSERT_TRUE(pipe_l1.write_bytes(16, 0x33));
      ASSERT_TRUE(wait_until([&] { return run_l1.ready_count(kx::MemoryKind::HOST) >= 1U; }));
    }
    ASSERT_TRUE(verify_pure_wake_roundtrip(reactor, sqe_rec.recorder));

    auto const before_cancel = sqe_rec.recorder.submit_and_wait_returns.load();
    run_l0.request_stop();
    reactor.wake();
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_cancel + 1U));
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, pass1_bytes);

    if (!grant) {
      auto const calls = sqe_rec.recorder.submit_and_wait_calls.load();
      run_h0.submit(reactor, *pipe_h0.file, sl_h0, nullptr, -1, kx::IoPriority::HIGH);
      ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, calls));
      EXPECT_EQ(reactor.take_gauges().preemptions, 1U);
    }
    ASSERT_TRUE(pipe_h0.write_bytes(16, 0x11));
    ASSERT_TRUE(pipe_l0.write_bytes(16, 0x22));
    ASSERT_TRUE(pipe_l1.write_bytes(stalled ? 48 : 64, 0x33));
    ASSERT_TRUE(run_h0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }

  // D. F14 combined-cancel predicate & two negative controls:
  //    `spp = 2, interval = 1` (quantum = 2): H0 (3-op pipe), L0 (2-op device pipe), H1 (3-op pipe)
  //    advance so H0x2 (1 left), L0x1 (holds sole staging, grant=1, rem=1), H1x2 (1 left, due=true)
  //    are in flight while H0/H1/L0/L1 remain queued.
  //    - Case 0 (POSITIVE): same-sweep cancel H0 + L0 while H1 runnable & due -> L1 gets grant=2!
  //    - Case 1 (NEG 1): cancel ONLY H0 while L0 stays alive -> NO extra expansion!
  //    - Case 2 (NEG 2): interval=2 so H0/H1 runnable & NOT due, cancel L0 -> NO extra expansion!
  enum class F14Case { COMBINED_CANCEL_GRANTS, CANCEL_H0_ONLY_NEG, NOT_DUE_NEG };
  for (auto const mode :
       {F14Case::COMBINED_CANCEL_GRANTS, F14Case::CANCEL_H0_ONLY_NEG, F14Case::NOT_DUE_NEG}) {
    SCOPED_TRACE(static_cast<int>(mode));
    ScopedStream stream0;
    ScopedDeviceBuffer const dev_l0{32};
    AlignedBuffer plug_buf{4096}, h0_buf{48}, h1_buf{48}, l1_buf{4096};
    SlowPipe pipe_h0{64}, pipe_h1{64}, pipe_l0{64};
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 2;
    cfg.low_service_interval = (mode == F14Case::NOT_DUE_NEG) ? 2 : 1;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f14-comb"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 3> const sl_h0{{
      {{0, 16}, h0_buf.data(), {}, nullptr, 2},
      {{0, 16}, h0_buf.data() + 16, {}, nullptr, 3},
      {{0, 16}, h0_buf.data() + 32, {}, nullptr, 9},
    }};
    std::array<kx::ReadSlice, 2> const sl_l0{{
      {{0, 16}, nullptr, {}, dev_l0.data(), 4},
      {{0, 16}, nullptr, {}, static_cast<std::uint8_t*>(dev_l0.data()) + 16, 5},
    }};
    std::array<kx::ReadSlice, 3> const sl_h1{{
      {{0, 16}, h1_buf.data(), {}, nullptr, 6},
      {{0, 16}, h1_buf.data() + 16, {}, nullptr, 7},
      {{0, 16}, h1_buf.data() + 32, {}, nullptr, 10},
    }};
    std::array<kx::ReadSlice, 1> const sl_l1{{{{0, 4096}, l1_buf.data(), {}, nullptr, 8}}};

    WorkerPlug plug;
    DirectReactorRun run_plug, run_h0, run_l0, run_h1, run_l1;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_h0.close_writer();
      pipe_h1.close_writer();
      pipe_l0.close_writer();
      reactor.shutdown();
    });

    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    run_h0.submit(reactor, *pipe_h0.file, sl_h0, nullptr, -1, kx::IoPriority::HIGH);
    run_l0.submit(reactor, *pipe_l0.file, sl_l0, stream0.stream, 0, kx::IoPriority::LOW);
    run_h1.submit(reactor, *pipe_h1.file, sl_h1, nullptr, -1, kx::IoPriority::HIGH);
    run_l1.submit(reactor, *local_file, sl_l1, nullptr, -1, kx::IoPriority::LOW);
    plug.release();
    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));

    // Wait for pass 1: H0x2 (32) + L0x1 (16, grant=1, rem=1) + H1x2 (32) = 4096 + 80.
    auto const pass1_bytes = 4096U + 80U;
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted == pass1_bytes; }));
    ASSERT_TRUE(verify_pure_wake_roundtrip(reactor, sqe_rec.recorder));
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);

    auto const before_cancel = sqe_rec.recorder.submit_and_wait_returns.load();
    if (mode == F14Case::COMBINED_CANCEL_GRANTS) {
      run_h0.request_stop();
      run_l0.request_stop();
    } else if (mode == F14Case::CANCEL_H0_ONLY_NEG) {
      run_h0.request_stop();
    } else {
      run_l0.request_stop();
    }
    reactor.wake();

    if (mode == F14Case::COMBINED_CANCEL_GRANTS) {
      ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run_l1.error, nullptr);
      EXPECT_EQ(reactor.take_gauges().low_service_grants, 2U);
    } else {
      ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_cancel + 1U));
      EXPECT_FALSE(run_l1.wait(std::chrono::milliseconds{0}));
      EXPECT_EQ(reactor.take_gauges().bytes_submitted, pass1_bytes);
      EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);
    }

    ASSERT_TRUE(pipe_h0.write_bytes(48, 0x11));
    ASSERT_TRUE(pipe_h1.write_bytes(48, 0x22));
    ASSERT_TRUE(pipe_l0.write_bytes(32, 0x33));
    ASSERT_TRUE(run_h0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, f15_zero_progress_grant_multi_bypass_cancel_and_uint32_wraparound)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  // A. F15 zero-progress grant attempt (`spp=2, interval=1`, sole staging block):
  //    H0 advances -> L0 granted & takes sole block (rem=1) -> H1 advances making next grant due ->
  //    L1 bypasses HOST & stalls on DEVICE leaving mark -> cancel L0 queued tail (first op stays in
  //    flight holding staging!) -> H2 arrives: L1's first grant attempt yields ops_done==0 & kept
  //    -> old mark preserved -> H2 progresses -> `preemptions` 0->1 and `low_service_grants == 1`.
  {
    ScopedStream stream0;
    ScopedDeviceBuffer const dev_l0{32}, dev_l1{16};
    AlignedBuffer plug_buf{4096}, h0_buf{16}, h1_buf{16}, h2_buf{16}, l1_buf{16};
    SlowPipe pipe_h0{64}, pipe_h1{64}, pipe_h2{64}, pipe_l0{64}, pipe_l1{64};
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 2;
    cfg.low_service_interval = 1;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f15-0prog"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 1> const sl_h0{{{{0, 16}, h0_buf.data(), {}, nullptr, 2}}};
    std::array<kx::ReadSlice, 1> const sl_h1{{{{0, 16}, h1_buf.data(), {}, nullptr, 3}}};
    std::array<kx::ReadSlice, 1> const sl_h2{{{{0, 16}, h2_buf.data(), {}, nullptr, 4}}};
    std::array<kx::ReadSlice, 2> const sl_l0{{
      {{0, 16}, nullptr, {}, dev_l0.data(), 5},
      {{0, 16}, nullptr, {}, static_cast<std::uint8_t*>(dev_l0.data()) + 16, 6},
    }};
    std::array<kx::ReadSlice, 2> const sl_l1{{
      {{0, 16}, l1_buf.data(), {}, nullptr, 7},
      {{0, 16}, nullptr, {}, dev_l1.data(), 8},
    }};

    WorkerPlug plug;
    DirectReactorRun run_plug, run_h0, run_h1, run_h2, run_l0, run_l1;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_h0.close_writer();
      pipe_h1.close_writer();
      pipe_h2.close_writer();
      pipe_l0.close_writer();
      pipe_l1.close_writer();
      reactor.shutdown();
    });

    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    run_h0.submit(reactor, *pipe_h0.file, sl_h0, nullptr, -1, kx::IoPriority::HIGH);
    run_l0.submit(reactor, *pipe_l0.file, sl_l0, stream0.stream, 0, kx::IoPriority::LOW);
    run_h1.submit(reactor, *pipe_h1.file, sl_h1, nullptr, -1, kx::IoPriority::HIGH);
    run_l1.submit(reactor, *pipe_l1.file, sl_l1, stream0.stream, 0, kx::IoPriority::LOW);
    plug.release();
    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));

    // Pass 1 submits H0(16) + L0_0(16, grant=1) + H1(16, due!) + L1_0(16, bypass & stalled on
    // L1_1 device -> marked!).
    auto const pass1_bytes = 4096U + 64U;
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted == pass1_bytes; }));
    ASSERT_TRUE(verify_pure_wake_roundtrip(reactor, sqe_rec.recorder));
    EXPECT_EQ(reactor.take_gauges().preemptions, 0U);
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);

    // Cancel L0's queued tail (slice 0 stays in flight holding sole staging block).
    auto const before_cancel = sqe_rec.recorder.submit_and_wait_returns.load();
    run_l0.request_stop();
    reactor.wake();
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_cancel + 1U));
    EXPECT_EQ(reactor.take_gauges().preemptions, 0U);

    // H2 arrives: due grant tries L1 first -> 0 ops_done (staging still held by L0_0) -> mark MUST
    // be preserved -> H2 submits 16 bytes -> preemptions transitions 0 -> 1, grants stays 1!
    auto const calls = sqe_rec.recorder.submit_and_wait_calls.load();
    run_h2.submit(reactor, *pipe_h2.file, sl_h2, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, calls));
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, pass1_bytes + 16U);
    EXPECT_EQ(reactor.take_gauges().preemptions, 1U);
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);

    ASSERT_TRUE(pipe_h0.write_bytes(16, 0x11));
    ASSERT_TRUE(pipe_h1.write_bytes(16, 0x22));
    ASSERT_TRUE(pipe_h2.write_bytes(16, 0x33));
    ASSERT_TRUE(pipe_l0.write_bytes(16, 0x44));
    ASSERT_TRUE(pipe_l1.write_bytes(32, 0x55));
    ASSERT_TRUE(run_h0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h2.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }

  // B. Multi-pass bypass cancellation orders: L0 holds sole block; L1 and L2 bypass across two
  //    passes and both leave marks. Cancel (1) L0+L1 -> HIGH sees preemptions==1; (2) L0+L2 ->
  //    HIGH sees preemptions==1; (3) L0+L1+L2 -> HIGH sees preemptions==0.
  enum class CancelSet { L0_L1, L0_L2, ALL_THREE };
  for (auto const cset : {CancelSet::L0_L1, CancelSet::L0_L2, CancelSet::ALL_THREE}) {
    SCOPED_TRACE(static_cast<int>(cset));
    ScopedStream stream0;
    ScopedDeviceBuffer const dev_l0{32}, dev_l1{16}, dev_l2{16};
    AlignedBuffer plug_buf{4096}, l1_buf{16}, l2_buf{16}, h_buf{16};
    SlowPipe pipe_l0{64}, pipe_l1{64}, pipe_l2{64}, pipe_h{64};
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = 2;
    cfg.low_service_interval = 0;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f15-multi"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 2> const sl_l0{{
      {{0, 16}, nullptr, {}, dev_l0.data(), 2},
      {{0, 16}, nullptr, {}, static_cast<std::uint8_t*>(dev_l0.data()) + 16, 3},
    }};
    std::array<kx::ReadSlice, 2> const sl_l1{{
      {{0, 16}, l1_buf.data(), {}, nullptr, 4},
      {{0, 16}, nullptr, {}, dev_l1.data(), 5},
    }};
    std::array<kx::ReadSlice, 2> const sl_l2{{
      {{0, 16}, l2_buf.data(), {}, nullptr, 6},
      {{0, 16}, nullptr, {}, dev_l2.data(), 7},
    }};
    std::array<kx::ReadSlice, 1> const sl_h{{{{0, 16}, h_buf.data(), {}, nullptr, 8}}};

    WorkerPlug plug;
    DirectReactorRun run_plug, run_l0, run_l1, run_l2, run_h;
    run_plug.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { plug.hold(); };
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      plug.release();
      pipe_l0.close_writer();
      pipe_l1.close_writer();
      pipe_l2.close_writer();
      pipe_h.close_writer();
      reactor.shutdown();
    });

    // Pass 1: L0 takes sole block, L1 bypasses HOST & stalls on DEVICE (marked!).
    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    run_l0.submit(reactor, *pipe_l0.file, sl_l0, stream0.stream, 0, kx::IoPriority::LOW);
    run_l1.submit(reactor, *pipe_l1.file, sl_l1, stream0.stream, 0, kx::IoPriority::LOW);
    plug.release();
    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted == 4096U + 32U; }));

    // Pass 2: L2 arrives, bypasses HOST & stalls on DEVICE (both L1 & L2 now marked!).
    run_l2.submit(reactor, *pipe_l2.file, sl_l2, stream0.stream, 0, kx::IoPriority::LOW);
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted == 4096U + 48U; }));
    ASSERT_TRUE(verify_pure_wake_roundtrip(reactor, sqe_rec.recorder));

    auto const before_cancel = sqe_rec.recorder.submit_and_wait_returns.load();
    run_l0.request_stop();
    if (cset == CancelSet::L0_L1 || cset == CancelSet::ALL_THREE) { run_l1.request_stop(); }
    if (cset == CancelSet::L0_L2 || cset == CancelSet::ALL_THREE) { run_l2.request_stop(); }
    reactor.wake();
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_cancel + 1U));

    auto const calls = sqe_rec.recorder.submit_and_wait_calls.load();
    run_h.submit(reactor, *pipe_h.file, sl_h, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, calls));
    EXPECT_EQ(reactor.take_gauges().preemptions, cset == CancelSet::ALL_THREE ? 0U : 1U);

    ASSERT_TRUE(pipe_h.write_bytes(16, 0x11));
    ASSERT_TRUE(pipe_l0.write_bytes(16, 0x22));
    ASSERT_TRUE(pipe_l1.write_bytes(32, 0x33));
    ASSERT_TRUE(pipe_l2.write_bytes(32, 0x44));
    ASSERT_TRUE(run_h.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l2.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }

  // C. F15 `UINT32_MAX` wraparound:
  //    (1) Direct `LowPreemptTracker` dual-chain whitebox proof: stale epoch-1 nodes in BOTH
  //        `_local_low` and `deferred_low` + live `UINT32_MAX` mark -> HIGH progress (even `!kept`)
  //        counts once, zeros count, clears BOTH chains before reusing epoch 1 -> new LOW marks 1
  //        -> cancelling old stale nodes from both chains does NOT decrement count -> next HIGH
  //        counts once!
  {
    kd::LowPreemptTracker tracker{std::numeric_limits<std::uint32_t>::max()};
    kd::RequestNode live_node{};
    kd::RequestNode stale_local{};
    kd::RequestNode stale_deferred{};
    kd::RequestNode new_low{};
    stale_local.quantum_ops_used    = 1U;
    stale_deferred.quantum_ops_used = 1U;
    tracker.mark(live_node);
    EXPECT_EQ(tracker.count(), 1U);
    EXPECT_EQ(live_node.quantum_ops_used, std::numeric_limits<std::uint32_t>::max());

    stale_local.next    = &live_node;
    live_node.next      = nullptr;
    stale_deferred.next = nullptr;

    EXPECT_TRUE(tracker.on_high_progress(&stale_local, &stale_deferred));
    EXPECT_EQ(tracker.epoch(), 1U);
    EXPECT_EQ(tracker.count(), 0U);
    EXPECT_EQ(stale_local.quantum_ops_used, 0U);
    EXPECT_EQ(live_node.quantum_ops_used, 0U);
    EXPECT_EQ(stale_deferred.quantum_ops_used, 0U);

    // New LOW marks epoch 1; cancelling stale nodes from both lists must NOT decrement count.
    tracker.mark(new_low);
    EXPECT_EQ(tracker.count(), 1U);
    tracker.clear_mark(stale_local);
    tracker.clear_mark(stale_deferred);
    EXPECT_EQ(tracker.count(), 1U);
    EXPECT_TRUE(tracker.on_high_progress(&new_low, nullptr));
    EXPECT_EQ(tracker.count(), 0U);
  }

  //    (2) Live `IoUringReactor` configured with `initial_low_preempt_epoch = UINT32_MAX`:
  //        preemption #1 wraps epoch `UINT32_MAX -> 1`, subsequent LOW bypass + HIGH records
  //        preemption #2 cleanly!
  {
    ScopedStream stream0;
    ScopedDeviceBuffer const dev_l0{32}, dev_l1{32};
    AlignedBuffer plug_buf{4096}, h1_buf{16}, h2_buf{16};
    SlowPipe pipe_l0{64}, pipe_l1{64};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io             = false;
    cfg.slices_per_pass           = 1;
    cfg.low_service_interval      = 0;
    cfg.initial_low_preempt_epoch = std::numeric_limits<std::uint32_t>::max();
    cfg.device_id                 = 0;
    cfg.staging_blocks            = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes       = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-f15-wrap"};
    reactor.start();

    std::array<kx::ReadSlice, 2> const sl_l0{{
      {{0, 16}, nullptr, {}, dev_l0.data(), 1},
      {{0, 16}, nullptr, {}, static_cast<std::uint8_t*>(dev_l0.data()) + 16, 2},
    }};
    std::array<kx::ReadSlice, 2> const sl_l1{{
      {{0, 16}, nullptr, {}, dev_l1.data(), 3},
      {{0, 16}, nullptr, {}, static_cast<std::uint8_t*>(dev_l1.data()) + 16, 4},
    }};
    std::array<kx::ReadSlice, 1> const sl_h1{{{{0, 16}, h1_buf.data(), {}, nullptr, 5}}};
    std::array<kx::ReadSlice, 1> const sl_h2{{{{0, 16}, h2_buf.data(), {}, nullptr, 6}}};
    DirectReactorRun run_l0, run_l1, run_h1, run_h2;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      pipe_l0.close_writer();
      pipe_l1.close_writer();
      reactor.shutdown();
    });

    run_l0.submit(reactor, *pipe_l0.file, sl_l0, stream0.stream, 0, kx::IoPriority::LOW);
    ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().bytes_submitted >= 16U; }));
    run_h1.submit(reactor, *local_file, sl_h1, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(run_h1.wait(std::chrono::seconds{5}));
    EXPECT_EQ(reactor.take_gauges().preemptions, 1U);

    // Finish L0 so L1 takes staging & marks epoch 1, then H2 records preemption #2!
    ASSERT_TRUE(pipe_l0.write_bytes(32, 0x11));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    auto const before_l1_bytes = reactor.take_gauges().bytes_submitted;
    run_l1.submit(reactor, *pipe_l1.file, sl_l1, stream0.stream, 0, kx::IoPriority::LOW);
    ASSERT_TRUE(
      wait_until([&] { return reactor.take_gauges().bytes_submitted >= before_l1_bytes + 16U; }));
    run_h2.submit(reactor, *local_file, sl_h2, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(run_h2.wait(std::chrono::seconds{5}));
    EXPECT_EQ(reactor.take_gauges().preemptions, 2U);

    ASSERT_TRUE(pipe_l1.write_bytes(32, 0x22));
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    reactor.shutdown();
  }
}

// =================================================================================================
// 5. T1 x COPYING Fatal Drain Safety & T2 Graceful Close / Wait-Timeout Teardown Ordering
// =================================================================================================

TEST_F(IoUringGpuReactorTest,
       t1_fatal_submit_during_copying_drains_dma_without_submitting_residual_sqe)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  PatternFile const file{2 * block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  ScopedStream stream;
  // Pageable host buffers force both slices through registered staging (`IORING_OP_READ_FIXED`) so
  // slice 0 holds a registered staging block in `COPYING` while slice 1 fails before submission,
  // exercising fatal `drain_on_exit` staging retention and post-DMA `_ring.unregister_buffers()`.
  std::vector<std::uint8_t> host0(block_sz, 0xCC);
  std::vector<std::uint8_t> host1(block_sz, 0xDD);
  ScopedDeviceBuffer const d0{block_sz};
  ScopedDeviceBuffer const d1{block_sz};
  fill_device_sync(d0.data(), 0xAA, block_sz);
  fill_device_sync(d1.data(), 0xBB, block_sz);

  std::atomic<int> order_seq{0};
  kvikio::test::ScopedEventDestroyObserver ev_destroy_obs;
  kvikio::test::ScopedDevicePrimaryCtxReleaseFault release_obs;
  kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
  kvikio::test::ScopedMemcpyAsyncFault async_obs;
  ev_destroy_obs.order_seq = &order_seq;
  release_obs.order_seq    = &order_seq;

  ScopedSqeRecorder sqe_rec;
  {
    std::lock_guard lock(sqe_rec.recorder.mutex);
    sqe_rec.recorder.fail_submit_armed  = true;
    sqe_rec.recorder.fail_submit_offset = block_sz;  // inject -EIO BEFORE accepting slice 1!
    sqe_rec.recorder.fail_submit_rc     = -EIO;
  }

  // `slices_per_pass = 1`, 2 staging blocks: pass 1 reads slice 0 and queues gated H2D (`COPYING`);
  // pass 2 attempts to submit slice 1 and hits `-EIO` before kernel acceptance.
  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{2 * block_sz, block_sz}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.slices_per_pass     = 1;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-t1-copying"};
  reactor.start();

  StreamGate gate;
  gate.enqueue_on(stream.stream);
  ASSERT_TRUE(gate.wait_entered());

  std::array<kx::ReadSlice, 2> const slices{{
    {{0, block_sz}, host0.data(), {}, d0.data(), 1},
    {{block_sz, block_sz}, host1.data(), {}, d1.data(), 2},
  }};
  DirectReactorRun run;
  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    gate.release();
    reactor.shutdown();
  });

  run.submit(reactor, *local_file, slices, stream.stream);
  ASSERT_TRUE(wait_until([&] {
    return sqe_rec.recorder.injected_submit_failures.load() == 1U &&
           (batch_obs.script.total_calls.load() + async_obs.script.total_calls.load()) >= 1U;
  }));
  auto const submits_at_fault = sqe_rec.recorder.real_submit_calls.load();

  // While gate holds slice 0's live H2D:
  // - Residual slice 1 SQE MUST NOT be implicitly submitted (`real_submit_calls` unchanged).
  // - No overlapping ready, no terminal callback, reactor thread stays alive draining safely (T1).
  EXPECT_FALSE(run.wait(std::chrono::milliseconds{60}));
  EXPECT_EQ(run.terminal_count.load(), 0U);
  EXPECT_EQ(run.ready_count(kx::MemoryKind::HOST), 0U);
  EXPECT_EQ(run.ready_count(kx::MemoryKind::DEVICE), 0U);
  EXPECT_EQ(sqe_rec.recorder.real_submit_calls.load(), submits_at_fault);
  EXPECT_EQ(release_obs.script.total_calls.load(), 0U);

  // Release gate: slice 0 H2D drains cleanly, exact EIO delivered once, pool empty, and cached
  // event destroyed strictly BEFORE primary context release on worker exit!
  gate.release();
  ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
  EXPECT_EQ(run.terminal_count.load(), 1U);
  EXPECT_TRUE(has_system_error(run.error, std::errc::io_error));
  EXPECT_EQ(sqe_rec.recorder.real_submit_calls.load(), submits_at_fault);
  auto const sqes = sqe_rec.recorder.snapshot();
  ASSERT_EQ(sqes.size(), 1U);
  EXPECT_EQ(sqes[0].opcode, IORING_OP_READ_FIXED);
  EXPECT_EQ(sqes[0].off, 0U);
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), block_sz).data(), 0, block_sz));
  auto const d1_untouched = copy_device_elsewhere(d1.data(), block_sz);
  EXPECT_TRUE(
    std::all_of(d1_untouched.begin(), d1_untouched.end(), [](auto b) { return b == 0xBB; }));

  reactor.shutdown();
  EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 0U);
  EXPECT_FALSE(sqe_rec.recorder.residual_submit.load());
  EXPECT_GE(ev_destroy_obs.total_calls.load(), 1U);
  EXPECT_EQ(release_obs.script.total_calls.load(), 1U);
  EXPECT_LT(ev_destroy_obs.last_seq.load(), release_obs.first_seq.load());
}

TEST_F(IoUringGpuReactorTest, t2_async_close_from_ready_callback_and_named_stream_teardown_ordering)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // A1. T2 graceful close initiated asynchronously inside `on_chunk_ready` on a 2-slice pure-device
  //     read with 1 staging block: slice 0 holds the sole staging block until H2D completes and
  //     triggers `context.close()` inside `on_chunk_ready`; unsubmitted slice 1 stops with ZERO
  //     SQEs submitted for slice 1, `d1` sentinel stays untouched, and `close()` settles cleanly.
  {
    constexpr std::size_t slice_sz = 64UL << 10;
    PatternFile const file{2 * slice_sz};
    ScopedStream stream;
    ScopedDeviceBuffer const d0{slice_sz};
    ScopedDeviceBuffer const d1{slice_sz};
    fill_device_sync(d1.data(), 0xAA, slice_sz);
    ScopedSqeRecorder sqe_rec;

    struct CloseState {
      std::atomic<bool> close_started{false};
      std::mutex m;
      std::condition_variable cv;
      bool close_done{false};
      bool close_succeeded{false};
    } cs{};

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.io_uring.slices_per_pass  = 1;
    opts.host_staging.block_bytes  = slice_sz;
    opts.host_staging.budget_bytes = slice_sz;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    auto close_op = stdexec::connect(
      context.close(),
      kvikio::test::ManualCloseReceiver{&cs.m, &cs.cv, &cs.close_done, &cs.close_succeeded});
    using CloseOpT = decltype(close_op);
    std::pair<CloseState*, CloseOpT*> close_ud{&cs, &close_op};
    // Ensure `close_op` settles strictly BEFORE unwinding destroys `close_op` or `cs`.
    kvikio::detail::ScopeExit wait_close([&]() noexcept {
      if (cs.close_started.load(std::memory_order_acquire)) {
        std::unique_lock lock(cs.m);
        cs.cv.wait(lock, [&] { return cs.close_done; });
      }
    });

    kx::ReadyChunkCallback const cb{
      +[](std::span<kx::ReadyChunk const>, void* ud) noexcept {
        auto* p = static_cast<std::pair<CloseState*, CloseOpT*>*>(ud);
        if (!p->first->close_started.exchange(true, std::memory_order_acq_rel)) {
          stdexec::start(*p->second);
        }
      },
      &close_ud};

    std::array<kx::ReadSlice, 2> const slices{{
      {{0, slice_sz}, nullptr, {}, d0.data(), 1},
      {{slice_sz, slice_sz}, nullptr, {}, d1.data(), 2},
    }};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    sqe_rec.recorder.reset();
    auto const res = run_borrowed_batch_read(context, object, slices, ropts, cb);
    ASSERT_TRUE(res.completed_in_time);
    EXPECT_EQ(res.terminal_calls, 1U);
    EXPECT_TRUE(res.outcome.stopped());
    EXPECT_TRUE(cs.close_started.load());
    {
      std::unique_lock lock(cs.m);
      ASSERT_TRUE(cs.cv.wait_for(lock, std::chrono::seconds{10}, [&] { return cs.close_done; }));
      EXPECT_TRUE(cs.close_succeeded);
    }
    for (auto const& sqe : sqe_rec.recorder.snapshot()) {
      EXPECT_LT(sqe.off, slice_sz);
    }
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), slice_sz).data(), 0, slice_sz));
    auto const untouched = copy_device_elsewhere(d1.data(), slice_sz);
    EXPECT_TRUE(std::all_of(untouched.begin(), untouched.end(), [](auto b) { return b == 0xAA; }));
  }

  // A2. T2 positive short read during shutdown MUST NOT resubmit a second SQE.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    ScopedStream stream;
    ScopedDeviceBuffer const dev{32};
    SlowPipe pipe{64};
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = false;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-t2-short"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, 32}, nullptr, {}, dev.data(), 1}}};
    DirectReactorRun run;
    std::thread shutdown_thread;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      pipe.close_writer();
      if (shutdown_thread.joinable()) { shutdown_thread.join(); }
      reactor.shutdown();
    });

    sqe_rec.recorder.reset();
    run.submit(reactor, *pipe.file, slices, stream.stream, 0);
    ASSERT_TRUE(wait_until([&] { return sqe_rec.recorder.snapshot().size() == 1U; }));

    // Initiate shutdown while the 32-byte pipe SQE is in flight, then feed a 16-byte short read.
    shutdown_thread = std::thread([&] { reactor.shutdown(); });
    ASSERT_TRUE(wait_until([&] { return !reactor.is_accepting(); }));
    ASSERT_TRUE(pipe.write_bytes(16, 0x5A));

    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run.terminal_count.load(), 1U);
    EXPECT_TRUE(run.stopped);
    EXPECT_EQ(run.error, nullptr);
    EXPECT_EQ(sqe_rec.recorder.snapshot().size(), 1U);  // zero resubmission after short read!
    shutdown_thread.join();
  }

  // A3. Hold both accepted copies, one with a failed record. Let the successful copy
  // start close() in its ready callback, then allow the error to drain. Disk completion
  // order is unspecified, so either slice may be the one that starts close().
  {
    constexpr std::size_t slice_sz = 64UL << 10;
    PatternFile const file{2 * slice_sz};
    ScopedStream s0;
    ScopedDeviceBuffer const d0{slice_sz};
    ScopedDeviceBuffer const d1{slice_sz};
    kvikio::test::ScopedEventRecordFault ev_record_fault;
    ev_record_fault.script.set_target_handle(s0.stream);
    ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1, /*on_call=*/2);

    kvikio::test::ScopedEventQueryFault event_query;
    kvikio::test::ScopedStreamQueryFault stream_query;
    event_query.script.set_error(CUDA_ERROR_NOT_READY);
    stream_query.script.set_target_handle(s0.stream);
    stream_query.script.set_error(CUDA_ERROR_NOT_READY);

    struct CloseState {
      std::atomic<bool> close_submitted{false};
      std::atomic<bool> close_started{false};
      std::mutex m;
      std::condition_variable cv;
      bool close_done{false};
      bool close_succeeded{false};
    } cs{};

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.io_uring.slices_per_pass  = 2;
    opts.host_staging.block_bytes  = slice_sz;
    opts.host_staging.budget_bytes = 2 * slice_sz;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    auto close_op = stdexec::connect(
      context.close(),
      kvikio::test::ManualCloseReceiver{&cs.m, &cs.cv, &cs.close_done, &cs.close_succeeded});
    using CloseOpT = decltype(close_op);
    std::pair<CloseState*, CloseOpT*> close_ud{&cs, &close_op};
    // Ensure `close_op` settles strictly BEFORE unwinding destroys `close_op` or `cs`.
    kvikio::detail::ScopeExit wait_close([&]() noexcept {
      if (cs.close_started.load(std::memory_order_acquire)) {
        std::unique_lock lock(cs.m);
        cs.cv.wait(lock, [&] { return cs.close_done; });
      }
    });

    kx::ReadyChunkCallback const cb{
      +[](std::span<kx::ReadyChunk const>, void* ud) noexcept {
        auto* p = static_cast<std::pair<CloseState*, CloseOpT*>*>(ud);
        if (!p->first->close_started.exchange(true, std::memory_order_acq_rel)) {
          stdexec::start(*p->second);
          p->first->close_submitted.store(true, std::memory_order_release);
        }
      },
      &close_ud};

    std::array<kx::ReadSlice, 2> const slices{{
      {{0, slice_sz}, nullptr, {}, d0.data(), 1},
      {{slice_sz, slice_sz}, nullptr, {}, d1.data(), 2},
    }};
    kx::ReadOptions ropts;
    ropts.stream    = s0.stream;
    ropts.device_id = 0;

    GuardedBytesOp read{context, context.batch_read(object, slices, ropts, cb)};
    kvikio::detail::ScopeExit unblock([&]() noexcept {
      event_query.script.clear();
      stream_query.script.clear();
    });
    ASSERT_TRUE(wait_until([&] {
      return event_query.script.injected_calls.load() && stream_query.script.injected_calls.load();
    }));
    EXPECT_FALSE(cs.close_started.load());
    event_query.script.clear();
    ASSERT_TRUE(wait_until([&] { return cs.close_submitted.load(); }));
    EXPECT_FALSE(read.wait_until_done(std::chrono::milliseconds{0}));
    stream_query.script.clear();
    ASSERT_TRUE(read.wait_until_done());
    EXPECT_EQ(read.terminal_calls(), 1U);
    EXPECT_TRUE(cs.close_started.load());
    EXPECT_EQ(ev_record_fault.script.injected_calls.load(), 1U);
    EXPECT_NE(read.outcome().error, nullptr);
    EXPECT_FALSE(read.outcome().stopped());
    EXPECT_FALSE(read.outcome().succeeded());
    EXPECT_EQ(extract_cuda_error(read.outcome().error), CUDA_ERROR_OUT_OF_MEMORY);
    {
      std::unique_lock lock(cs.m);
      ASSERT_TRUE(cs.cv.wait_for(lock, std::chrono::seconds{10}, [&] { return cs.close_done; }));
      EXPECT_TRUE(cs.close_succeeded);
    }
  }

  // B. Simulate an early return from a timed-out wait. The scope guard has to join the
  // worker before the first borrowed object (the node) or any of the CUDA hooks can die.
  struct ExitListener final : kd::WorkerExitListener {
    std::atomic<unsigned> exits{0};
    void worker_exited() noexcept override { ++exits; }
  };
  for (bool const borrowed : {false, true}) {
    SCOPED_TRACE(borrowed);
    constexpr std::size_t bytes = 64UL << 10;
    PatternFile const file{bytes};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    auto staging          = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    ExitListener listener;
    kvikio::test::ScopedEventQueryFault query;
    kd::ReactorConfig cfg;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-timeout", &listener};
    reactor.start();
    std::optional<ScopedNonPrimaryContext> non_primary;
    if (borrowed) { non_primary.emplace(0); }
    ScopedStream stream;
    ScopedDeviceBuffer const dev{bytes};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev.data(), 1}}};
    StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    DirectReactorRun run;
    kvikio::detail::ScopeExit before_destruction([&]() noexcept {
      EXPECT_EQ(listener.exits.load(), 1U);
      EXPECT_EQ(run.terminal_count.load(), 1U);
      EXPECT_EQ(run.error, nullptr);
      EXPECT_FALSE(run.stopped);
    });
    kvikio::detail::ScopeExit drain([&]() noexcept {
      gate.release();
      reactor.shutdown();
    });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(wait_until([&] { return query.script.completed_calls.load() != 0; }));
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{20}));
    EXPECT_EQ(listener.exits.load(), 0U);
  }

  // C. Public operation storage also survives timeout until its terminal notification.
  for (bool const borrowed : {false, true}) {
    SCOPED_TRACE(borrowed);
    std::optional<ScopedNonPrimaryContext> non_primary;
    if (borrowed) { non_primary.emplace(0); }
    kvikio::test::ScopedEventQueryFault query;
    constexpr std::size_t bytes = 64UL << 10;
    PatternFile const file{bytes};
    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{bytes};

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = bytes;
    opts.host_staging.budget_bytes = bytes;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    std::atomic<int> seq{0};
    std::atomic<int> completion_seq{0};
    std::size_t terminal_calls{0};
    std::mutex done_m;
    std::condition_variable done_cv;
    bool done{false};
    kvikio::test::Outcome<std::size_t> outcome{};

    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    {
      auto op = stdexec::connect(
        context.read(object, {{0, bytes}, nullptr, {}, dev_buf.data()}, ropts),
        kvikio::test::ManualBytesReceiver{
          &done_m, &done_cv, &done, &outcome, &seq, &completion_seq, &terminal_calls});
      kvikio::test::ScopedContextOpDrain drain{context, done_m, done_cv, done, &gate};
      stdexec::start(op);
      ASSERT_TRUE(wait_until([&] { return query.script.completed_calls.load() != 0; }));
      std::unique_lock lock(done_m);
      bool const timed_ok =
        done_cv.wait_for(lock, std::chrono::milliseconds{30}, [&] { return done; });
      EXPECT_FALSE(timed_ok);
    }  // The guard releases the gate and drains the operation if still pending.

    int const after_teardown_seq = seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    EXPECT_TRUE(done);
    EXPECT_EQ(terminal_calls, 1U);
    EXPECT_GT(completion_seq.load(), 0);
    EXPECT_LT(completion_seq.load(), after_teardown_seq);
    ASSERT_TRUE(outcome.succeeded()) << outcome.what();
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));
  }
}
