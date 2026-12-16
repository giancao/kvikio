/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box GPU reactor tests: CUDA fault injection (Plan B), SQE opcode/iovec inspection
// (`READ_FIXED` / `READV` / `READ`), cross-block short reads, dual-target unified completion
// boundaries (disjoint early, truncation variants, cancel, multi-slice interleaving), staging
// backpressure, statx >4 KiB fallback, per-GPU multi-reactor routing, and CPU affinity.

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

#include "experimental/io_uring/host_staging.hpp"
#include "experimental/io_uring/io_uring_planner.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"
#include "experimental/local_file.hpp"
#include "experimental/read_request.hpp"
#include "experimental/request.hpp"
#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

using kvikio::test::AlignedBuffer;
using kvikio::test::extract_cuda_error;
using kvikio::test::fill_device_sync;
using kvikio::test::GuardedBytesOp;
using kvikio::test::has_cuda_gpu;
using kvikio::test::holds_pattern;
using kvikio::test::PatternFile;
using kvikio::test::run_borrowed_batch_read;
using kvikio::test::run_guarded_read;
using kvikio::test::ScopedDeviceBuffer;
using kvikio::test::ScopedPinnedBuffer;
using kvikio::test::ScopedPrimaryContext;
using kvikio::test::ScopedStream;
using kvikio::test::StreamGate;

namespace {

// -------------------------------------------------------------------------------------------------
// __wrap_io_uring_submit SQE recorder & optional per-offset pre-submit barrier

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
  // Optional barrier: if `hold_off_set` and an SQE starts at `hold_offset` (or if `hold_fd_set`
  // and an SQE targets `hold_fd`), invoke `on_hold` once before submitting to the kernel.
  bool hold_off_set{false};
  std::uint64_t hold_offset{0};
  bool hold_fd_set{false};
  int hold_fd{-1};
  std::function<void()> on_hold;
  bool held_once{false};
  std::function<void(io_uring*)> on_before_submit;
  std::function<void(io_uring*)> on_after_submit;
  std::atomic<unsigned> get_events_calls{0};
  std::atomic<unsigned> submit_and_wait_calls{0};
  std::atomic<unsigned> submit_and_wait_returns{0};
  std::atomic<unsigned> timed_wait_calls{0};

  void reset()
  {
    std::lock_guard lock(mutex);
    records.clear();
    next_batch       = 0;
    hold_off_set     = false;
    hold_offset      = 0;
    hold_fd_set      = false;
    hold_fd          = -1;
    on_hold          = nullptr;
    held_once        = false;
    on_before_submit = nullptr;
    on_after_submit  = nullptr;
    get_events_calls.store(0, std::memory_order_relaxed);
    submit_and_wait_calls.store(0, std::memory_order_relaxed);
    submit_and_wait_returns.store(0, std::memory_order_relaxed);
    timed_wait_calls.store(0, std::memory_order_relaxed);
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
      before_fn = rec->on_before_submit;
      after_fn  = rec->on_after_submit;
    }
    if (before_fn) { before_fn(ring); }
    if (hold_fn) { hold_fn(); }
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
  if (rec != nullptr) { rec->submit_and_wait_calls.fetch_add(1, std::memory_order_acq_rel); }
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
    rec->timed_wait_calls.fetch_add(1, std::memory_order_release);
  }
  return __real_io_uring_submit_and_wait_timeout(ring, cqe, wait_nr, ts, mask);
}

struct ScopedSqeRecorder {
  SqeRecorder recorder;

  ScopedSqeRecorder() { g_sqe_recorder.store(&recorder, std::memory_order_release); }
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

  ~SqeHoldState()
  {
    std::unique_lock lock(_mutex);
    _released = true;
    _cv.notify_all();
    _cv.wait(lock, [&] { return !_entered || _exited; });
  }

 private:
  void on_held()
  {
    std::unique_lock lock(_mutex);
    _entered = true;
    _cv.notify_all();
    _cv.wait(lock, [&] { return _released; });
    _exited = true;
    _cv.notify_all();
  }

  std::mutex _mutex;
  std::condition_variable _cv;
  bool _entered{false};
  bool _released{false};
  bool _exited{false};
};

// -------------------------------------------------------------------------------------------------
// CUDA helpers

[[nodiscard]] std::vector<std::uint8_t> copy_device_elsewhere(void const* dev_ptr,
                                                              std::size_t bytes)
{
  ScopedStream readback_stream;
  return kvikio::test::copy_device_to_host(dev_ptr, bytes, readback_stream.stream);
}

/// Helper to run one white-box `RequestNode` directly against an `IoUringReactor`.
struct DirectReactorRun : kd::RequestCore, kd::SliceObserver {
  std::mutex mutex;
  std::condition_variable cv;
  bool done{false};
  bool stopped{false};
  std::exception_ptr error;
  std::vector<kx::ReadyChunk> ready_log;
  std::function<void(std::span<kx::ReadyChunk const>)> on_ready_hook;
  std::function<void()> on_resolved_hook;
  kd::RequestNode node{};

  void resolved(std::exception_ptr ep, bool was_stopped) noexcept override
  {
    std::function<void()> hook;
    {
      std::lock_guard lock(mutex);
      hook = on_resolved_hook;
    }
    if (hook) { hook(); }
    std::lock_guard lock(mutex);
    error   = std::move(ep);
    stopped = was_stopped;
    done    = true;
    cv.notify_all();
  }

  void on_slice_progress(std::size_t slice_index,
                         kx::ReadSlice const& slice,
                         kx::ByteRange,
                         kd::ChunkRange chunks,
                         bool success) noexcept override
  {
    if (!success) { return; }
    std::vector<kx::ReadyChunk> batch;
    if (slice.host_chunks.empty()) {
      batch.push_back(kx::ReadyChunk{
        slice_index, slice.id, slice.range, kx::MemoryKind::HOST, slice.host_buffer});
    } else {
      for (std::size_t i = 0; i < chunks.count; ++i) {
        auto const& c = slice.host_chunks[chunks.begin + i];
        batch.push_back(kx::ReadyChunk{slice_index, c.id, c.range, kx::MemoryKind::HOST, c.data});
      }
    }
    on_ready_batch(batch);
  }

  void on_ready_batch(std::span<kx::ReadyChunk const> batch) noexcept override
  {
    std::function<void(std::span<kx::ReadyChunk const>)> hook;
    {
      std::lock_guard lock(mutex);
      ready_log.insert(ready_log.end(), batch.begin(), batch.end());
      hook = on_ready_hook;
    }
    if (hook) { hook(batch); }
  }

  void reset_for_transport(std::size_t bytes) noexcept { reset_core(bytes, 0); }

  void submit(kd::IoUringReactor& reactor,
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
              this,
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

  [[nodiscard]] bool wait(std::chrono::milliseconds timeout = std::chrono::seconds{10})
  {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, timeout, [&] { return done; });
  }
};

/// Wait until the worker publishes `slice_device_pool_in_use == 0` at the end of its loop pass.
[[nodiscard]] std::size_t wait_slice_device_pool_idle(
  kd::IoUringReactor& reactor, std::chrono::milliseconds timeout = std::chrono::seconds{5})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  auto in_use         = reactor.take_gauges().slice_device_pool_in_use;
  while (in_use != 0U && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
    in_use = reactor.take_gauges().slice_device_pool_in_use;
  }
  return in_use;
}

class IoUringGpuReactorTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
    if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }
  }
};

}  // namespace

// =================================================================================================
// 6 CUDA Fault-Injection & Stream Ordering Tests (Plan B)
// =================================================================================================

TEST_F(IoUringGpuReactorTest, fault_copy_queued_then_later_read_fails_waits_for_copy_before_error)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t slice_sz = 64UL << 10;
  PatternFile const file{2 * slice_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);
  // Truncate the second half so slice 0 finishes disk + queues H2D (pass 1) before slice 1 fails
  // with EIO (pass 2, under `slices_per_pass = 1`).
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

  // While slice 0's queued H2D is held by the gate, slice 1's EIO MUST NOT settle the request yet.
  EXPECT_FALSE(run.wait(std::chrono::milliseconds{80}));

  gate.release();
  ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
  ASSERT_NE(run.error, nullptr);
  try {
    std::rethrow_exception(run.error);
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), std::errc::io_error);
  }
  // Slice 0's queued H2D landed cleanly before error delivery.
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), slice_sz).data(), 0, slice_sz));
}

TEST_F(IoUringGpuReactorTest,
       fault_event_record_failure_drains_stream_before_error_and_preserves_dual_host)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  ScopedStream stream;

  kvikio::test::ScopedEventRecordFault ev_record_fault;

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 64UL << 10;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  {
    ev_record_fault.script.set_target_handle(stream.stream);
    ev_record_fault.script.set_error(CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1);

    // Use a pinned host buffer so H2D returns asynchronously and hits cuEventRecord while the
    // stream is still held by StreamGate.
    ScopedPinnedBuffer const host_buf{bytes};
    ScopedDeviceBuffer const dev_buf{bytes};
    StreamGate gate;
    kvikio::detail::ScopeExit release_gate([&] { gate.release(); });
    gate.enqueue_on(stream.stream);

    struct CbState {
      std::mutex mutex;
      std::vector<kx::ReadyChunk> log;
    } cb_state;
    kx::ReadyChunkCallback const cb{+[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
                                      auto* st = static_cast<CbState*>(ud);
                                      std::lock_guard lock(st->mutex);
                                      st->log.insert(st->log.end(), batch.begin(), batch.end());
                                    },
                                    &cb_state};

    std::array<kx::ReadSlice, 1> const slices{
      {{{0, bytes}, host_buf.data(), {}, dev_buf.data(), 7}}};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    GuardedBytesOp started{context, context.batch_read(object, slices, ropts, cb), &gate};
    kvikio::detail::ScopeExit release_on_exit([&]() noexcept {
      ev_record_fault.script.clear();
      gate.release();
    });
    ASSERT_TRUE(gate.wait_entered());

    // Wait until EventRecord fault has been triggered, then verify stream drain holds completion.
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_record_fault.script.injected_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    ASSERT_EQ(ev_record_fault.script.injected_calls.load(), 1U);
    EXPECT_FALSE(started.wait_until_done(std::chrono::milliseconds{60}));
    {
      std::lock_guard lock(cb_state.mutex);
      EXPECT_TRUE(cb_state.log.empty());
    }

    gate.release();
    ASSERT_TRUE(started.wait_until_done(std::chrono::seconds{10}));
    auto const& res = started.outcome();
    ASSERT_EQ(res.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(extract_cuda_error(res.error), CUDA_ERROR_INVALID_VALUE) << res.what();

    // After stream drained: completed HOST chunk emitted once with valid bytes, DEVICE omitted.
    {
      std::lock_guard lock(cb_state.mutex);
      ASSERT_EQ(cb_state.log.size(), 1U);
      EXPECT_EQ(cb_state.log[0].memory_kind, kx::MemoryKind::HOST);
      EXPECT_EQ(cb_state.log[0].id, 7U);
    }
    EXPECT_TRUE(holds_pattern(host_buf.data(), 0, bytes));

    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
  }
}

TEST_F(IoUringGpuReactorTest,
       fault_non_fatal_event_and_stream_query_error_keeps_pending_until_cleared)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 16UL << 10;
  PatternFile const file{bytes};
  ScopedStream stream;

  kvikio::test::ScopedEventQueryFault ev_query_fault;
  kvikio::test::ScopedStreamQueryFault st_query_fault;

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 64UL << 10;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  {
    ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
    st_query_fault.script.set_target_handle(stream.stream);
    st_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);

    ScopedDeviceBuffer const dev_buf{bytes};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    GuardedBytesOp started{context,
                           context.read(object, {{0, bytes}, nullptr, {}, dev_buf.data()}, ropts)};
    kvikio::detail::ScopeExit clear_faults([&]() noexcept {
      st_query_fault.script.clear();
      ev_query_fault.script.clear();
    });

    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (st_query_fault.script.injected_calls.load(std::memory_order_acquire) < 3 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    ASSERT_GE(st_query_fault.script.injected_calls.load(), 3U);
    EXPECT_FALSE(started.wait_until_done(std::chrono::milliseconds{40}));

    // Atomically clear both injected errors while worker continues polling -> normal completion.
    st_query_fault.script.clear();
    ev_query_fault.script.clear();

    ASSERT_TRUE(started.wait_until_done(std::chrono::seconds{10}));
    auto const& res = started.outcome();
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(*res.value, bytes);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));

    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
  }
}

TEST_F(IoUringGpuReactorTest,
       fault_context_invalidated_terminates_with_illegal_address_and_escalates)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t slice_sz = 64UL << 10;
  PatternFile const file{2 * slice_sz};
  ScopedStream stream;

  // 1. Direct query reporting CUDA_ERROR_ILLEGAL_ADDRESS terminates with that exact CUresult.
  {
    ScopedDeviceBuffer const dev_buf{slice_sz};
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
    st_query_fault.script.set_target_handle(stream.stream);
    st_query_fault.script.set_error(CUDA_ERROR_ILLEGAL_ADDRESS);

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = slice_sz;
    opts.host_staging.budget_bytes = slice_sz;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    auto const res =
      run_guarded_read(context, object, {{0, slice_sz}, nullptr, {}, dev_buf.data()}, ropts);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_EQ(res.outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(extract_cuda_error(res.outcome.error), CUDA_ERROR_ILLEGAL_ADDRESS)
      << res.outcome.what();

    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
  }

  // 2. Sticky CUDA_ERROR_ILLEGAL_ADDRESS escalates over an earlier ordinary EIO error.
  {
    PatternFile const trunc_file{2 * slice_sz};
    auto const local_file = kd::LocalFile::open_read(trunc_file.path(), true);
    ASSERT_EQ(::truncate(trunc_file.path().c_str(), static_cast<off_t>(slice_sz)), 0);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{2 * slice_sz, slice_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;  // Pass 1 launches slice 0's H2D before pass 2 hits EIO on slice 1
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-escalate"};
    reactor.start();

    {
      kvikio::test::ScopedEventQueryFault ev_query_fault;
      kvikio::test::ScopedStreamQueryFault st_query_fault;
      ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
      st_query_fault.script.set_target_handle(stream.stream);
      st_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);

      ScopedDeviceBuffer const d0{slice_sz};
      ScopedDeviceBuffer const d1{slice_sz};
      std::array<kx::ReadSlice, 2> const slices{{
        {{0, slice_sz}, nullptr, {}, d0.data(), 1},
        {{slice_sz, slice_sz}, nullptr, {}, d1.data(), 2},
      }};

      DirectReactorRun run;
      kvikio::detail::ScopeExit stop_reactor([&] {
        st_query_fault.script.clear();
        ev_query_fault.script.clear();
        reactor.shutdown();
      });
      run.submit(reactor, *local_file, slices, stream.stream);

      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (st_query_fault.script.injected_calls.load(std::memory_order_acquire) < 3 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{2});
      }
      ASSERT_GE(st_query_fault.script.injected_calls.load(), 3U);

      // Now simulate context death on slice 0's stream: sticky error MUST replace slice 1's EIO.
      st_query_fault.script.set_error(CUDA_ERROR_ILLEGAL_ADDRESS);
      ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
      ASSERT_NE(run.error, nullptr);
      EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_ILLEGAL_ADDRESS);
    }
  }
}

TEST_F(IoUringGpuReactorTest,
       fault_terminal_cuda_context_and_driver_errors_terminate_and_shutdown_promptly)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);
  ScopedStream stream;

  // 1a. CUDA_ERROR_INVALID_CONTEXT from cuEventQuery alone is ambiguous after DMA launch: the
  //     worker must NOT prematurely release staging while the stream is still busy; after a fresh
  //     re-bind it queries cuStreamQuery and completes cleanly once the stream finishes.
  {
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-inv-evq-safe"};
    reactor.start();

    ScopedDeviceBuffer const dev_buf{bytes};
    fill_device_sync(dev_buf.data(), 0x33, bytes);
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    {
      StreamGate gate;
      kvikio::test::ScopedEventQueryFault ev_query_fault;
      ev_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT);
      DirectReactorRun run;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        gate.release();
        ev_query_fault.script.clear();
        reactor.shutdown();
      });

      gate.enqueue_on(stream.stream);
      run.submit(reactor, *local_file, slices, stream.stream);
      ASSERT_TRUE(gate.wait_entered());
      // While the GPU copy is still blocked behind `gate`, INVALID_CONTEXT on cuEventQuery must
      // NOT settle the request or free staging blocks.
      EXPECT_FALSE(run.wait(std::chrono::milliseconds{120}));
      EXPECT_GE(ev_query_fault.script.injected_calls.load(), 1U);

      gate.release();
      ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
      EXPECT_FALSE(run.stopped);
      EXPECT_EQ(run.error, nullptr);
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));
      reactor.shutdown();
    }
  }

  // 1b. Proven-dead target context (`CUDA_ERROR_CONTEXT_IS_DESTROYED`, `CUDA_ERROR_DEINITIALIZED`,
  //     `CUDA_ERROR_ILLEGAL_ADDRESS`, and probe-confirmed poisoned `CUDA_ERROR_EXTERNAL_DEVICE`
  //     (911)) terminates promptly with exact CUresult and reactor.shutdown() completes promptly.
  for (CUresult const terminal_rc : {CUDA_ERROR_CONTEXT_IS_DESTROYED,
                                     CUDA_ERROR_DEINITIALIZED,
                                     CUDA_ERROR_ILLEGAL_ADDRESS,
                                     static_cast<CUresult>(911)}) {
    SCOPED_TRACE(static_cast<int>(terminal_rc));
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-dead-evq"};
    reactor.start();

    ScopedDeviceBuffer const dev_buf{bytes};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    {
      kvikio::test::ScopedEventCreateFault ev_create_fault;
      kvikio::test::ScopedEventQueryFault ev_query_fault;
      kvikio::test::ScopedStreamQueryFault stream_query_fault;
      ev_query_fault.script.set_error(terminal_rc);
      stream_query_fault.script.set_error(terminal_rc);
      if (static_cast<int>(terminal_rc) == 911) {
        // Confirm context poisoning on `cuEventCreate` probe (unconfirmed 911 must NOT settle).
        ev_create_fault.script.set_error(terminal_rc);
      }
      DirectReactorRun run;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        ev_create_fault.script.clear();
        stream_query_fault.script.clear();
        ev_query_fault.script.clear();
        reactor.shutdown();
        // Fault injection simulates context death on a live test GPU; drain the real stream
        // before `staging` unmaps pinned memory on scope exit.
        (void)cuda.StreamSynchronize(stream.stream);
      });

      run.submit(reactor, *local_file, slices, stream.stream);
      ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
      EXPECT_FALSE(run.stopped);
      EXPECT_EQ(extract_cuda_error(run.error), terminal_rc);

      auto const shutdown_begin = std::chrono::steady_clock::now();
      reactor.shutdown();
      EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
    }
  }

  // 2. CUDA_ERROR_INVALID_CONTEXT from cuCtxSetCurrent on an ungrouped worker terminates promptly,
  //    re-retains cleanly so a subsequent read succeeds once cleared, and shuts down cleanly even
  //    if cuCtxSetCurrent is still failing at teardown.
  {
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;  // Ungrouped: binds lazily on the worker during start_device_copy
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-inv-set"};
    reactor.start();

    ScopedDeviceBuffer const dev_buf{bytes};
    fill_device_sync(dev_buf.data(), 0xAA, bytes);
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 2}}};
    {
      kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
      ctx_set_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT);
      DirectReactorRun run_fail;
      DirectReactorRun run_ok;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        ctx_set_fault.script.clear();
        reactor.shutdown();
      });

      run_fail.submit(reactor, *local_file, slices, stream.stream);
      ASSERT_TRUE(run_fail.wait(std::chrono::seconds{5}));
      EXPECT_FALSE(run_fail.stopped);
      EXPECT_EQ(extract_cuda_error(run_fail.error), CUDA_ERROR_INVALID_CONTEXT);
      EXPECT_GE(ctx_set_fault.script.injected_calls.load(), 1U);

      // Clear fault: cached primary context binds cleanly and the next GPU read succeeds.
      ctx_set_fault.script.clear();
      run_ok.submit(reactor, *local_file, slices, stream.stream);
      ASSERT_TRUE(run_ok.wait(std::chrono::seconds{5}));
      EXPECT_FALSE(run_ok.stopped);
      EXPECT_EQ(run_ok.error, nullptr);
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));

      // Re-arm fault during teardown to verify prompt exit.
      ctx_set_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT);
      auto const shutdown_begin = std::chrono::steady_clock::now();
      reactor.shutdown();
      EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
    }
  }

  // 3. CUDA_ERROR_DEINITIALIZED from cuStreamQuery terminates promptly on both EVENT_QUERY fallback
  //    and STREAM_QUERY drain paths, and reactor.shutdown() returns promptly without hanging.
  for (bool const use_stream_drain_mode : {false, true}) {
    SCOPED_TRACE(use_stream_drain_mode);
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-deinit"};
    reactor.start();

    ScopedDeviceBuffer const dev_buf{bytes};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 3}}};
    {
      kvikio::test::ScopedEventRecordFault ev_record_fault;
      kvikio::test::ScopedEventQueryFault ev_query_fault;
      kvikio::test::ScopedStreamQueryFault st_query_fault;
      st_query_fault.script.set_target_handle(stream.stream);
      st_query_fault.script.set_error(CUDA_ERROR_DEINITIALIZED);
      if (use_stream_drain_mode) {
        ev_record_fault.script.set_target_handle(stream.stream);
        ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
      } else {
        ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
      }
      DirectReactorRun run;
      kvikio::detail::ScopeExit cleanup([&]() noexcept {
        st_query_fault.script.clear();
        ev_query_fault.script.clear();
        ev_record_fault.script.clear();
        reactor.shutdown();
      });

      run.submit(reactor, *local_file, slices, stream.stream);
      ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
      EXPECT_FALSE(run.stopped);
      EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_DEINITIALIZED);
      EXPECT_GE(st_query_fault.script.injected_calls.load(), 1U);

      ASSERT_EQ(cuda.StreamSynchronize(stream.stream), CUDA_SUCCESS);
      auto const shutdown_begin = std::chrono::steady_clock::now();
      reactor.shutdown();
      EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
    }
  }
}

TEST_F(IoUringGpuReactorTest,
       fault_copy_launch_and_event_record_drain_non_fatal_stream_error_before_releasing_staging)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  ScopedStream custom_stream;

  enum class Mode { BATCH_API, MEMCPY_ASYNC, EVENT_RECORD };
  for (Mode const mode : {Mode::BATCH_API, Mode::MEMCPY_ASYNC, Mode::EVENT_RECORD}) {
    SCOPED_TRACE(static_cast<int>(mode));

    kvikio::test::ScopedMemcpyBatchAsyncFault batch_fault;
    kvikio::test::ScopedMemcpyAsyncFault memcpy_fault;
    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;

    if (mode == Mode::BATCH_API && !batch_fault.has_batch_api()) { continue; }

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = 64UL << 10;
    opts.host_staging.budget_bytes = 64UL << 10;  // Exactly 1 staging block -> proves hold/release
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    {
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

      ScopedDeviceBuffer const d_fail{bytes};
      ScopedDeviceBuffer const d_next{bytes};
      kx::ReadOptions ropts_fail;
      ropts_fail.stream    = target_stream;
      ropts_fail.device_id = 0;

      ScopedStream free_stream;
      kx::ReadOptions ropts_next;
      ropts_next.stream    = free_stream.stream;
      ropts_next.device_id = 0;

      GuardedBytesOp s_fail{
        context, context.read(object, {{0, bytes}, nullptr, {}, d_fail.data()}, ropts_fail)};
      kvikio::detail::ScopeExit clear_fail_faults([&]() noexcept {
        st_query_fault.script.clear();
        batch_fault.script.clear();
        memcpy_fault.script.clear();
        ev_record_fault.script.clear();
      });
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (st_query_fault.script.injected_calls.load(std::memory_order_acquire) < 3 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{2});
      }
      ASSERT_GE(st_query_fault.script.injected_calls.load(), 3U);

      // Submit a second pure-device read while the sole staging block is still held by draining:
      // neither request may complete until the non-fatal stream error clears.
      GuardedBytesOp s_next{
        context, context.read(object, {{0, bytes}, nullptr, {}, d_next.data()}, ropts_next)};
      kvikio::detail::ScopeExit clear_next_faults(
        [&]() noexcept { st_query_fault.script.clear(); });
      EXPECT_FALSE(s_fail.wait_until_done(std::chrono::milliseconds{40}));
      EXPECT_FALSE(s_next.wait_until_done(std::chrono::milliseconds{40}));

      // Clear the non-fatal stream error: draining finishes, staging releases, s_fail reports
      // CUDA_ERROR_OUT_OF_MEMORY, and s_next acquires the freed block and succeeds.
      st_query_fault.script.clear();

      ASSERT_TRUE(s_fail.wait_until_done(std::chrono::seconds{10}));
      auto const& fail_res = s_fail.outcome();
      ASSERT_EQ(fail_res.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
      EXPECT_EQ(extract_cuda_error(fail_res.error), CUDA_ERROR_OUT_OF_MEMORY) << fail_res.what();

      ASSERT_TRUE(s_next.wait_until_done(std::chrono::seconds{10}));
      auto const& next_res = s_next.outcome();
      ASSERT_TRUE(next_res.succeeded()) << next_res.what();
      EXPECT_EQ(*next_res.value, bytes);
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_next.data(), bytes).data(), 0, bytes));

      ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
    }
  }
}

TEST_F(IoUringGpuReactorTest,
       default_and_legacy_streams_route_to_memcpy_async_and_never_call_memcpy_batch_async)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 128UL << 10;
  PatternFile const file{bytes};
  ScopedStream custom_stream;

  kvikio::test::ScopedMemcpyAsyncFault memcpy_counter;
  kvikio::test::ScopedMemcpyBatchAsyncFault batch_counter;
  ScopedDeviceBuffer const dev_buf{bytes};

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 128UL << 10;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  // 1. nullptr -> converted to CU_STREAM_LEGACY -> MemcpyAsync only, 0 MemcpyBatchAsync calls.
  {
    memcpy_counter.script.reset_counters();
    batch_counter.script.reset_counters();
    kx::ReadOptions ropts;
    ropts.stream    = nullptr;
    ropts.device_id = 0;
    auto const res =
      run_guarded_read(context, object, {{0, bytes}, nullptr, {}, dev_buf.data()}, ropts);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
    EXPECT_GT(memcpy_counter.script.total_calls.load(), 0U);
    EXPECT_EQ(batch_counter.script.total_calls.load(), 0U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));
  }

  // 2. Explicit CU_STREAM_LEGACY -> MemcpyAsync only, 0 MemcpyBatchAsync calls.
  {
    memcpy_counter.script.reset_counters();
    batch_counter.script.reset_counters();
    kx::ReadOptions ropts;
    ropts.stream    = CU_STREAM_LEGACY;
    ropts.device_id = 0;
    auto const res =
      run_guarded_read(context, object, {{0, bytes}, nullptr, {}, dev_buf.data()}, ropts);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
    EXPECT_GT(memcpy_counter.script.total_calls.load(), 0U);
    EXPECT_EQ(batch_counter.script.total_calls.load(), 0U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));
  }

  // 3. Named non-blocking stream -> uses MemcpyBatchAsync when supported (CUDA >= 12.8).
  {
    memcpy_counter.script.reset_counters();
    batch_counter.script.reset_counters();
    kx::ReadOptions ropts;
    ropts.stream    = custom_stream.stream;
    ropts.device_id = 0;
    auto const res =
      run_guarded_read(context, object, {{0, bytes}, nullptr, {}, dev_buf.data()}, ropts);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
    if (batch_counter.has_batch_api()) {
      EXPECT_GT(batch_counter.script.total_calls.load(), 0U);
      EXPECT_EQ(memcpy_counter.script.total_calls.load(), 0U);
    } else {
      EXPECT_GT(memcpy_counter.script.total_calls.load(), 0U);
    }
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));
  }

  ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
}

// =================================================================================================
// SQE Opcode / Iovec Inspection & Cross-Block Short Reads
// =================================================================================================

TEST_F(IoUringGpuReactorTest,
       sqe_opcodes_and_iovecs_for_fixed_single_16x1mib_wide_dual_target_and_cross_block_short_read)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;
  ScopedSqeRecorder sqe_rec;

  // A. Single-block registered staged read -> IORING_OP_READ_FIXED.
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

  // B. 16 x 1 MiB non-contiguous external pinned blocks for one contiguous 16 MiB file range ->
  //    IORING_OP_READV with 16 distinct non-contiguous iov_base pointers of 1 MiB each.
  {
    constexpr std::size_t block_sz   = 1UL << 20;
    constexpr std::size_t num_blocks = 16;
    constexpr std::size_t total_sz   = block_sz * num_blocks;
    PatternFile const file{total_sz};
    ScopedDeviceBuffer const dev_buf{total_sz};

    // Allocate 16 separate mmap regions so blocks are genuinely non-contiguous.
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
    EXPECT_EQ(sqes[0].off, 0U);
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

  // C. Multi-HOST-chunk + unaligned device_range dual-target read -> IORING_OP_READV with exact
  // C1. Pinned dual-target scatter ReadSlice + sub-range device_range: single READV directly into
  //     caller pinned HostChunk buffers (zero staging) and exact HOST + GPU bytes.
  {
    constexpr std::size_t chunk_sz   = 8192;
    constexpr std::size_t num_chunks = 4;
    constexpr std::size_t total_sz   = chunk_sz * num_chunks;
    constexpr kx::ByteRange sub_rng{3000, 18000};
    PatternFile const file{total_sz};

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
    EXPECT_EQ(*res.outcome.value, total_sz);

    auto const sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(sqes.size(), 1U);
    EXPECT_EQ(sqes[0].opcode, IORING_OP_READV);
    ASSERT_EQ(sqes[0].iovecs.size(), num_chunks);
    for (std::size_t i = 0; i < num_chunks; ++i) {
      EXPECT_EQ(sqes[0].iovecs[i].iov_base, h_bufs[i].data());
      EXPECT_EQ(sqes[0].iovecs[i].iov_len, chunk_sz);
      EXPECT_TRUE(holds_pattern(h_bufs[i].data(), i * chunk_sz, chunk_sz));
    }
    EXPECT_TRUE(holds_pattern(
      copy_device_elsewhere(dev_buf.data(), sub_rng.size).data(), sub_rng.offset, sub_rng.size));
  }

  // C2. Pageable dual-target scatter ReadSlice + sub-range device_range: stages through pinned
  //     staging blocks (IORING_OP_READ_FIXED) so cuMemcpyAsync never blocks on pageable memory,
  //     and delivers exact HOST + GPU bytes.
  {
    constexpr std::size_t chunk_sz   = 8192;
    constexpr std::size_t num_chunks = 4;
    constexpr std::size_t total_sz   = chunk_sz * num_chunks;
    constexpr kx::ByteRange sub_rng{3000, 18000};
    PatternFile const file{total_sz};

    std::deque<AlignedBuffer> h_bufs;
    std::vector<kx::HostChunk> chunks;
    for (std::size_t i = 0; i < num_chunks; ++i) {
      h_bufs.emplace_back(chunk_sz);
      chunks.push_back({{i * chunk_sz, chunk_sz}, h_bufs.back().data(), 20 + i});
    }
    ScopedDeviceBuffer const dev_buf{sub_rng.size};
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 100, sub_rng}}};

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
    EXPECT_EQ(*res.outcome.value, total_sz);

    auto const sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(sqes.size(), 1U);
    EXPECT_TRUE(sqes[0].opcode == IORING_OP_READ_FIXED || sqes[0].opcode == IORING_OP_READ);
    for (std::size_t i = 0; i < num_chunks; ++i) {
      EXPECT_TRUE(holds_pattern(h_bufs[i].data(), i * chunk_sz, chunk_sz));
    }
    EXPECT_TRUE(holds_pattern(
      copy_device_elsewhere(dev_buf.data(), sub_rng.size).data(), sub_rng.offset, sub_rng.size));
  }

  // D. Cross-block short read on multi-block staged read: resumes ONLY remaining range.
  {
    constexpr std::size_t block_sz  = 64UL << 10;
    constexpr std::size_t total_sz  = 3 * block_sz;
    constexpr std::size_t cap_bytes = 100UL << 10;  // Crosses block 0 -> middle of block 1
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{3 * block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.submission_cap      = cap_bytes;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-short"};
    reactor.start();

    sqe_rec.recorder.reset();
    ScopedDeviceBuffer const dev_buf{total_sz};
    std::array<kx::ReadSlice, 1> const slices{{{{0, total_sz}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait());
    ASSERT_EQ(run.error, nullptr);
    EXPECT_FALSE(run.stopped);

    auto const sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(sqes.size(), 2U);
    EXPECT_EQ(sqes[0].off, 0U);
    EXPECT_EQ(sqes[1].off, cap_bytes);  // Resumed strictly from where short read ended!
    std::size_t len0 = 0;
    for (auto const& iov : sqes[0].iovecs) {
      len0 += iov.iov_len;
    }
    if (sqes[0].opcode != IORING_OP_READV) { len0 = sqes[0].len; }
    std::size_t len1 = 0;
    for (auto const& iov : sqes[1].iovecs) {
      len1 += iov.iov_len;
    }
    if (sqes[1].opcode != IORING_OP_READV) { len1 = sqes[1].len; }
    EXPECT_EQ(len0, cap_bytes);
    EXPECT_EQ(len1, total_sz - cap_bytes);

    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));
    reactor.shutdown();
  }
}

// =================================================================================================
// Dual-Target Unified Completion Boundaries
// =================================================================================================

TEST_F(IoUringGpuReactorTest,
       dual_target_unified_completion_disjoint_early_short_read_truncation_cancel_and_interleaved)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;
  ScopedSqeRecorder sqe_rec;

  // A. Disjoint pure-HOST physical segment publishes BEFORE gated H2D finishes; intersecting
  //    segment does NOT publish until gate opens.
  {
    // Force a clean 2-op split via O_DIRECT eligibility flip: chunks 0..1 use 4 KiB-aligned pinned
    // buffers (`O_DIRECT` -> op 1 = [0, 16 KiB), disjoint from device_range), chunks 2..3 use a
    // +512-shifted pinned buffer (buffered -> op 2 = [16 KiB, 32 KiB), equals device_range).
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t total_sz = 4 * chunk_sz;
    constexpr kx::ByteRange dev_rng{2 * chunk_sz, 2 * chunk_sz};
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-disjoint"};
    reactor.start();

    ScopedPinnedBuffer const pinned_slab{total_sz + 4096};
    std::vector<kx::HostChunk> chunks{
      {{0 * chunk_sz, chunk_sz}, pinned_slab.data() + 0 * chunk_sz, 10},
      {{1 * chunk_sz, chunk_sz}, pinned_slab.data() + 1 * chunk_sz, 11},
      {{2 * chunk_sz, chunk_sz}, pinned_slab.data() + 2 * chunk_sz + 512, 12},
      {{3 * chunk_sz, chunk_sz}, pinned_slab.data() + 3 * chunk_sz + 512, 13},
    };
    ScopedDeviceBuffer const dev_buf{dev_rng.size};
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 50, dev_rng}}};

    StreamGate gate;
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&] {
      gate.release();
      reactor.shutdown();
    });
    gate.enqueue_on(stream.stream);

    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    // Wait for disjoint op 1's 2 HOST chunks to notify while op 2's H2D is still blocked.
    auto const deadline     = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    std::size_t early_count = 0;
    while (std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard lock(run.mutex);
        early_count = run.ready_log.size();
      }
      if (early_count >= 2) { break; }
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{40});
    {
      std::lock_guard lock(run.mutex);
      ASSERT_EQ(run.ready_log.size(), 2U);
      EXPECT_EQ(run.ready_log[0].memory_kind, kx::MemoryKind::HOST);
      EXPECT_EQ(run.ready_log[0].id, 10U);
      EXPECT_EQ(run.ready_log[1].memory_kind, kx::MemoryKind::HOST);
      EXPECT_EQ(run.ready_log[1].id, 11U);
    }

    gate.release();
    ASSERT_TRUE(run.wait());
    ASSERT_EQ(run.error, nullptr);
    ASSERT_EQ(run.ready_log.size(), 5U);  // 4 HOST + 1 DEVICE
    EXPECT_EQ(run.ready_log[2].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(run.ready_log[2].id, 12U);
    EXPECT_EQ(run.ready_log[3].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(run.ready_log[3].id, 13U);
    EXPECT_EQ(run.ready_log[4].memory_kind, kx::MemoryKind::DEVICE);
    EXPECT_EQ(run.ready_log[4].id, 50U);
    EXPECT_TRUE(holds_pattern(
      copy_device_elsewhere(dev_buf.data(), dev_rng.size).data(), dev_rng.offset, dev_rng.size));
  }

  // B. Short-read continuation on dual-target scatter [H0][H1][H2]: H0 does NOT fire early or
  // twice.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t total_sz = 3 * chunk_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.submission_cap      = chunk_sz;  // Forces 3 sequential reads for [H0][H1][H2]
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-dual-short"};
    reactor.start();

    std::deque<AlignedBuffer> bufs;
    std::vector<kx::HostChunk> chunks;
    for (std::size_t i = 0; i < 3; ++i) {
      bufs.emplace_back(chunk_sz);
      chunks.push_back({{i * chunk_sz, chunk_sz}, bufs.back().data(), 200 + i});
    }
    ScopedDeviceBuffer const dev_buf{total_sz};
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 300}}};

    std::atomic<int> cb_batches{0};
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop_reactor([&] { reactor.shutdown(); });
    run.on_ready_hook = [&](std::span<kx::ReadyChunk const>) { cb_batches.fetch_add(1); };
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait());
    ASSERT_EQ(run.error, nullptr);
    EXPECT_EQ(cb_batches.load(), 1);  // Single unified batch after full read + H2D!
    ASSERT_EQ(run.ready_log.size(), 4U);
    EXPECT_EQ(run.ready_log[0].id, 200U);
    EXPECT_EQ(run.ready_log[1].id, 201U);
    EXPECT_EQ(run.ready_log[2].id, 202U);
    EXPECT_EQ(run.ready_log[3].memory_kind, kx::MemoryKind::DEVICE);
    EXPECT_EQ(run.ready_log[3].id, 300U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));
  }

  // C. Truncation Variant 1: device_range covers ONLY op 1 ([0, 16 KiB)) which launches H2D in
  //    pass 1 before op 2 ([16 KiB, 32 KiB) = [H1][H2]) short-reads H1 then hits EOF in pass 2 ->
  //    H0a, H0b, H1 get 1 HOST each, DEVICE fires 1x, sender fails with EIO.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t total_sz = 4 * chunk_sz;  // 32 KiB
    constexpr kx::ByteRange dev_rng{0, 2 * chunk_sz};
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});
    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(3 * chunk_sz)), 0);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io   = true;
    cfg.slices_per_pass = 1;  // Pass 1 finishes op 1 disk & launches H2D before pass 2 runs op 2
    cfg.device_id       = 0;
    cfg.staging_blocks  = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-trunc-v1"};
    reactor.start();

    ScopedPinnedBuffer const pinned_slab{total_sz + 4096};
    std::vector<kx::HostChunk> chunks{
      {{0 * chunk_sz, chunk_sz}, pinned_slab.data() + 0 * chunk_sz, 400},
      {{1 * chunk_sz, chunk_sz}, pinned_slab.data() + 1 * chunk_sz, 401},
      {{2 * chunk_sz, chunk_sz}, pinned_slab.data() + 2 * chunk_sz + 512, 402},
      {{3 * chunk_sz, chunk_sz}, pinned_slab.data() + 3 * chunk_sz + 512, 403},
    };
    ScopedDeviceBuffer const dev_buf{dev_rng.size};
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 500, dev_rng}}};

    DirectReactorRun run;
    kvikio::detail::ScopeExit stop_reactor([&] { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait());
    ASSERT_NE(run.error, nullptr);
    try {
      std::rethrow_exception(run.error);
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::io_error);
    }

    int dev_count = 0;
    std::array<int, 4> host_counts{};
    for (auto const& r : run.ready_log) {
      if (r.memory_kind == kx::MemoryKind::DEVICE) {
        ++dev_count;
      } else {
        ASSERT_GE(r.id, 400U);
        ASSERT_LT(r.id, 404U);
        ++host_counts[r.id - 400U];
      }
    }
    EXPECT_EQ(host_counts[0], 1);
    EXPECT_EQ(host_counts[1], 1);
    EXPECT_EQ(host_counts[2], 1);  // H1 completely filled before EOF!
    EXPECT_EQ(host_counts[3], 0);  // H2 beyond truncation -> never notified!
    EXPECT_EQ(dev_count, 1);       // Earlier completed device_range stays valid!
    EXPECT_TRUE(holds_pattern(
      copy_device_elsewhere(dev_buf.data(), dev_rng.size).data(), dev_rng.offset, dev_rng.size));
  }

  // D. Truncation Variant 2: device_range covers [H0..H2], file truncated after H1 ->
  //    H0, H1 each fire 1x HOST, DEVICE fires 0x, sender fails EIO.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t total_sz = 3 * chunk_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(2 * chunk_sz)), 0);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.submission_cap      = chunk_sz;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-trunc-v2"};
    reactor.start();

    std::deque<AlignedBuffer> bufs;
    std::vector<kx::HostChunk> chunks;
    for (std::size_t i = 0; i < 3; ++i) {
      bufs.emplace_back(chunk_sz);
      chunks.push_back({{i * chunk_sz, chunk_sz}, bufs.back().data(), 600 + i});
    }
    ScopedDeviceBuffer const dev_buf{total_sz};
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 700}}};

    DirectReactorRun run;
    kvikio::detail::ScopeExit stop_reactor([&] { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait());
    ASSERT_NE(run.error, nullptr);
    try {
      std::rethrow_exception(run.error);
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::io_error);
    }
    ASSERT_EQ(run.ready_log.size(), 2U);
    EXPECT_EQ(run.ready_log[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(run.ready_log[0].id, 600U);
    EXPECT_EQ(run.ready_log[1].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(run.ready_log[1].id, 601U);
    EXPECT_TRUE(holds_pattern(bufs[0].data(), 0, chunk_sz));
    EXPECT_TRUE(holds_pattern(bufs[1].data(), chunk_sz, chunk_sz));
  }

  // E. Short-read + cancellation on dual-target scatter: cancel while the 1st SQE (H0) is held so
  //    H0 completes a short read and `resubmit_incomplete()` observes stop before submitting H1.
  //    Only completed prefix H0 fires HOST, 0 DEVICE, result is stopped.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t total_sz = 3 * chunk_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.submission_cap      = chunk_sz;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    SqeHoldState hold;
    kd::IoUringReactor reactor{cfg, "kv-cancel"};
    reactor.start();

    std::deque<AlignedBuffer> bufs;
    std::vector<kx::HostChunk> chunks;
    for (std::size_t i = 0; i < 3; ++i) {
      bufs.emplace_back(chunk_sz);
      chunks.push_back({{i * chunk_sz, chunk_sz}, bufs.back().data(), 800 + i});
    }
    ScopedDeviceBuffer const dev_buf{total_sz};
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 900}}};

    DirectReactorRun run;
    kvikio::detail::ScopeExit stop_reactor([&] {
      hold.release();
      sqe_rec.recorder.reset();
      reactor.shutdown();
    });
    sqe_rec.recorder.reset();
    hold.hold_on(sqe_rec.recorder, /*offset=*/0);

    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(hold.wait_entered());

    // While H0's short read is held before submission, no chunk may have been notified yet.
    {
      std::lock_guard lock(run.mutex);
      EXPECT_TRUE(run.ready_log.empty());
    }
    run.request_stop();
    // Before H0 completes and cancellation settles, ready_log must still remain empty.
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{20}));
    {
      std::lock_guard lock(run.mutex);
      EXPECT_TRUE(run.ready_log.empty());
    }

    hold.release();
    ASSERT_TRUE(run.wait());
    EXPECT_TRUE(run.stopped);
    EXPECT_EQ(run.error, nullptr);

    // Only the 1st SQE (offset 0, H0) was ever submitted; H1 was never submitted.
    auto const sqes = sqe_rec.recorder.snapshot();
    EXPECT_EQ(sqes.size(), 1U);
    if (!sqes.empty()) { EXPECT_EQ(sqes[0].off, 0U); }

    int dev_count = 0;
    for (auto const& r : run.ready_log) {
      if (r.memory_kind == kx::MemoryKind::DEVICE) { ++dev_count; }
    }
    ASSERT_EQ(run.ready_log.size(), 1U);
    EXPECT_EQ(run.ready_log[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(run.ready_log[0].id, 800U);
    EXPECT_EQ(dev_count, 0);
    EXPECT_TRUE(holds_pattern(bufs[0].data(), 0, chunk_sz));
  }

  // F. Multi-slice interleaved completion on a single reactor: 2 dual-target slices each split into
  //    2 physical ops -> isolated `(request, slice_index)` counters, 2 DEVICE events exactly once.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t slice_sz =
      2 * chunk_sz;  // 16 KiB -> 2 x 8 KiB ops per slice via align flip
    PatternFile const file{2 * slice_sz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-interleave"};
    reactor.start();

    ScopedPinnedBuffer const slab{2 * slice_sz + 8192};
    std::vector<kx::HostChunk> h0_chunks{
      {{0, chunk_sz}, slab.data() + 0, 1000},
      {{chunk_sz, chunk_sz}, slab.data() + chunk_sz + 512, 1001},
    };
    std::vector<kx::HostChunk> h1_chunks{
      {{slice_sz, chunk_sz}, slab.data() + 2 * chunk_sz + 4096, 2000},
      {{slice_sz + chunk_sz, chunk_sz}, slab.data() + 3 * chunk_sz + 4096 + 512, 2001},
    };
    ScopedDeviceBuffer const d0{slice_sz};
    ScopedDeviceBuffer const d1{slice_sz};
    std::array<kx::ReadSlice, 2> const slices{{
      {{0, slice_sz}, nullptr, h0_chunks, d0.data(), 10000},
      {{slice_sz, slice_sz}, nullptr, h1_chunks, d1.data(), 20000},
    }};

    sqe_rec.recorder.reset();
    DirectReactorRun run;
    kvikio::detail::ScopeExit stop_reactor([&] { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait());
    ASSERT_EQ(run.error, nullptr);

    // Confirm all 4 physical ops were actually issued (2 per slice).
    EXPECT_EQ(sqe_rec.recorder.snapshot().size(), 4U);

    std::array<int, 2> host_cnt{};
    std::array<int, 2> dev_cnt{};
    for (auto const& r : run.ready_log) {
      ASSERT_LT(r.slice_index, 2U);
      if (r.memory_kind == kx::MemoryKind::HOST) {
        ++host_cnt[r.slice_index];
      } else {
        ++dev_cnt[r.slice_index];
      }
    }
    EXPECT_EQ(host_cnt[0], 2);
    EXPECT_EQ(host_cnt[1], 2);
    EXPECT_EQ(dev_cnt[0], 1);
    EXPECT_EQ(dev_cnt[1], 1);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), slice_sz).data(), 0, slice_sz));
    EXPECT_TRUE(
      holds_pattern(copy_device_elsewhere(d1.data(), slice_sz).data(), slice_sz, slice_sz));
  }
}

TEST_F(IoUringGpuReactorTest,
       multi_slice_batch_notifies_slice0_host_and_device_while_slice1_disk_sqe_is_held)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;
  ScopedSqeRecorder sqe_rec;

  constexpr std::size_t chunk_sz = 8192;
  constexpr std::size_t slice_sz = 2 * chunk_sz;  // 16 KiB per slice
  constexpr std::size_t total_sz = 2 * slice_sz;  // 32 KiB total
  PatternFile const file{total_sz};

  struct ReadyState {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<kx::ReadyChunk> log;
    std::size_t slice0_host{0};
    std::size_t slice0_dev{0};
  } ready_state;

  ScopedPinnedBuffer const h_slab{total_sz};
  std::vector<kx::HostChunk> s0_chunks{
    {{0, chunk_sz}, h_slab.data() + 0, 100},
    {{chunk_sz, chunk_sz}, h_slab.data() + chunk_sz, 101},
  };
  std::vector<kx::HostChunk> s1_chunks{
    {{slice_sz, chunk_sz}, h_slab.data() + slice_sz, 200},
    {{slice_sz + chunk_sz, chunk_sz}, h_slab.data() + slice_sz + chunk_sz, 201},
  };
  ScopedDeviceBuffer const d0{slice_sz};
  ScopedDeviceBuffer const d1{slice_sz};
  fill_device_sync(d0.data(), 0xAA, slice_sz);
  fill_device_sync(d1.data(), 0xBB, slice_sz);

  std::array<kx::ReadSlice, 2> const slices{{
    {{0, slice_sz}, nullptr, s0_chunks, d0.data(), 1000},
    {{slice_sz, slice_sz}, nullptr, s1_chunks, d1.data(), 2000},
  }};

  kx::ReadyChunkCallback const cb{+[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
                                    auto* st = static_cast<ReadyState*>(ud);
                                    {
                                      std::lock_guard lock(st->mutex);
                                      for (auto const& r : batch) {
                                        st->log.push_back(r);
                                        if (r.slice_index == 0) {
                                          if (r.memory_kind == kx::MemoryKind::HOST) {
                                            ++st->slice0_host;
                                          } else if (r.memory_kind == kx::MemoryKind::DEVICE) {
                                            ++st->slice0_dev;
                                          }
                                        }
                                      }
                                    }
                                    st->cv.notify_all();
                                  },
                                  &ready_state};

  // Two reactors fan Slice 0 and Slice 1 onto independent workers so holding Slice 1's disk SQE
  // lets Slice 0 finish its disk read, H2D copy, and on_chunk_ready notification freely.
  SqeHoldState hold;
  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 2;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 64UL << 10;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  sqe_rec.recorder.reset();
  hold.hold_on(sqe_rec.recorder, /*offset=*/slice_sz);

  kx::ReadOptions ropts;
  ropts.stream    = stream.stream;
  ropts.device_id = 0;

  GuardedBytesOp started{context, context.batch_read(object, slices, ropts, cb)};
  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    hold.release();
    sqe_rec.recorder.reset();
  });

  // Wait until Slice 1's disk SQE is actively held BEFORE submission.
  ASSERT_TRUE(hold.wait_entered(std::chrono::seconds{5}));

  // BEFORE releasing Slice 1, Slice 0's ReadyChunks (both HOST and DEVICE) must arrive early.
  {
    std::unique_lock lock(ready_state.mutex);
    ASSERT_TRUE(ready_state.cv.wait_for(lock, std::chrono::seconds{5}, [&] {
      return ready_state.slice0_host == 2 && ready_state.slice0_dev == 1;
    }));
    EXPECT_EQ(ready_state.log.size(), 3U);
    for (auto const& r : ready_state.log) {
      EXPECT_EQ(r.slice_index, 0U);
    }
  }
  EXPECT_FALSE(started.wait_until_done(std::chrono::milliseconds{30}));
  EXPECT_TRUE(holds_pattern(h_slab.data(), 0, slice_sz));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), slice_sz).data(), 0, slice_sz));

  // Release Slice 1 and verify the full batch finishes cleanly with exact per-target counts.
  hold.release();
  ASSERT_TRUE(started.wait_until_done(std::chrono::seconds{10}));
  auto const& res = started.outcome();
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(*res.value, total_sz);

  std::array<int, 2> host_cnt{};
  std::array<int, 2> dev_cnt{};
  {
    std::lock_guard lock(ready_state.mutex);
    ASSERT_EQ(ready_state.log.size(), 6U);
    for (auto const& r : ready_state.log) {
      ASSERT_LT(r.slice_index, 2U);
      if (r.memory_kind == kx::MemoryKind::HOST) {
        ++host_cnt[r.slice_index];
      } else {
        ++dev_cnt[r.slice_index];
      }
    }
  }
  EXPECT_EQ(host_cnt[0], 2);
  EXPECT_EQ(host_cnt[1], 2);
  EXPECT_EQ(dev_cnt[0], 1);
  EXPECT_EQ(dev_cnt[1], 1);
  EXPECT_TRUE(holds_pattern(h_slab.data() + slice_sz, slice_sz, slice_sz));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), slice_sz).data(), slice_sz, slice_sz));
}

// =================================================================================================
// Staging Backpressure, statx 8192 Fallback, Per-GPU Multi-Reactor Distribution, CPU Affinity
// =================================================================================================

TEST_F(IoUringGpuReactorTest,
       staging_backpressure_statx_8192_fallback_multi_reactor_distribution_and_cpu_affinity)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // A. Staging backpressure: 1 staging block, 2 concurrent GPU reads; second waits until first
  //    releases its block after H2D completes.
  {
    constexpr std::size_t bytes = 64UL << 10;
    PatternFile const file{bytes};
    ScopedStream s1;
    ScopedStream s2;

    ScopedDeviceBuffer const d1{bytes};
    ScopedDeviceBuffer const d2{bytes};
    StreamGate gate;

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
    std::this_thread::sleep_for(std::chrono::milliseconds{30});

    // Submit r2 on an ungated stream: it must wait because r1 owns the only staging block.
    GuardedBytesOp r2{
      context, context.read(object, {{0, bytes}, nullptr, {}, d2.data()}, o2), &gate};
    EXPECT_FALSE(r2.wait_until_done(std::chrono::milliseconds{50}));

    gate.release();
    ASSERT_TRUE(r1.wait_until_done(std::chrono::seconds{10}));
    ASSERT_TRUE(r2.wait_until_done(std::chrono::seconds{10}));
    auto const& res1 = r1.outcome();
    auto const& res2 = r2.outcome();
    ASSERT_TRUE(res1.succeeded()) << res1.what();
    ASSERT_TRUE(res2.succeeded()) << res2.what();
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), bytes).data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), bytes).data(), 0, bytes));
  }

  // B. File statx alignment injected as 8192 while staging block is only 4 KiB-aligned
  //    (addr % 8192 == 4096) -> automatically falls back to buffered read (0 direct ops).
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
    // Choose the 4 KiB-aligned pointer inside `raw` that is NOT 8 KiB-aligned (addr % 8192 ==
    // 4096).
    std::size_t const shift   = (reinterpret_cast<std::uintptr_t>(raw) % 8192 == 4096) ? 0U : 4096U;
    void* const misaligned_8k = static_cast<std::uint8_t*>(raw) + shift;
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(misaligned_8k) % 4096, 0U);
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(misaligned_8k) % 8192, 4096U);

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
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });
    run.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run.wait());
    ASSERT_EQ(run.error, nullptr);

    auto const gauges = reactor.take_gauges();
    EXPECT_EQ(gauges.direct_ops_submitted, 0U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), block_sz).data(), 0, block_sz));
    reactor.shutdown();
  }

  // C. Per-GPU group with 2 read reactors distributes GPU reads across both reactors.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    PatternFile const file{block_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    kx::IoUringOptions io_uring;
    kx::HostStagingOptions top_staging;
    kx::ReactorGroup g0;
    g0.device_id         = 0;
    g0.num_read_reactors = 2;
    g0.host_staging      = kx::HostStagingOptions{block_sz, block_sz};
    std::array<kx::ReactorGroup, 1> const groups{g0};

    kd::IoUringTransport transport{io_uring, top_staging, groups, nullptr};
    auto const reactors = transport.reactors();
    ASSERT_EQ(reactors.size(), 2U);

    // Gate a large request on reactor 0 so backlog shifts the next request onto reactor 1.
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
    kvikio::detail::ScopeExit drain_transport_initial([&]() noexcept {
      gate.release();
      transport.request_stop();
      transport.join();
    });
    run0.reset_for_transport(block_sz);
    run1.reset_for_transport(block_sz);

    transport.submit(
      run0, *local_file, &run0, sl0, block_sz, 1, kx::IoPriority::HIGH, nodes0, 0, s0.stream, true);
    ASSERT_TRUE(gate.wait_entered());
    // Submit several concurrent reads while r0 is busy (or alternating backlog) to hit both
    // reactors.
    transport.submit(
      run1, *local_file, &run1, sl1, block_sz, 1, kx::IoPriority::HIGH, nodes1, 0, s1.stream, true);

    gate.release();
    ASSERT_TRUE(run0.wait());
    ASSERT_TRUE(run1.wait());
    ASSERT_EQ(run0.error, nullptr);
    ASSERT_EQ(run1.error, nullptr);

    // Even if r0 finished disk before submit 2, burst 8 concurrent requests so both reactors serve.
    std::array<ScopedDeviceBuffer, 8> burst_bufs{ScopedDeviceBuffer{block_sz},
                                                 ScopedDeviceBuffer{block_sz},
                                                 ScopedDeviceBuffer{block_sz},
                                                 ScopedDeviceBuffer{block_sz},
                                                 ScopedDeviceBuffer{block_sz},
                                                 ScopedDeviceBuffer{block_sz},
                                                 ScopedDeviceBuffer{block_sz},
                                                 ScopedDeviceBuffer{block_sz}};
    std::array<std::array<kx::ReadSlice, 1>, 8> burst_slices;
    std::array<std::array<kd::RequestNode, kd::max_dispatch_fanout>, 8> burst_nodes{};
    std::deque<DirectReactorRun> burst_runs;
    kvikio::detail::ScopeExit drain_transport_burst([&]() noexcept {
      transport.request_stop();
      transport.join();
    });
    for (std::size_t i = 0; i < 8; ++i) {
      burst_slices[i] = {{{{0, block_sz}, nullptr, {}, burst_bufs[i].data(), i}}};
      burst_runs.emplace_back();
      burst_runs.back().reset_for_transport(block_sz);
      transport.submit(burst_runs.back(),
                       *local_file,
                       &burst_runs.back(),
                       burst_slices[i],
                       block_sz,
                       1,
                       kx::IoPriority::HIGH,
                       burst_nodes[i],
                       0,
                       s1.stream,
                       true);
    }
    for (auto& br : burst_runs) {
      ASSERT_TRUE(br.wait());
      ASSERT_EQ(br.error, nullptr);
    }

    auto const g_r0 = reactors[0]->take_gauges();
    auto const g_r1 = reactors[1]->take_gauges();
    EXPECT_GT(g_r0.requests_started, 0U);
    EXPECT_GT(g_r1.requests_started, 0U);
    transport.join();
  }

  // D. Inherited CPU affinity: workers stay within inherited mask, unplaceable group throws.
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
    kvikio::detail::ScopeExit restore_affinity(
      [&] { (void)::sched_setaffinity(0, sizeof(orig_mask), &orig_mask); });

    // Unplaceable group requesting a CPU outside inherited mask must throw std::invalid_argument.
    if (forbidden_cpu >= 0) {
      kx::IoContextOptions bad_opts;
      kx::ReactorGroup bad_group{0};
      bad_group.cpus         = {forbidden_cpu};
      bad_group.host_staging = kx::HostStagingOptions{64UL << 10, 64UL << 10};
      bad_opts.reactor_groups.push_back(std::move(bad_group));
      EXPECT_THROW((void)kx::IoContext(bad_opts), std::invalid_argument);
    }

    // Group whose requested CPUs overlap inherited mask pins worker strictly within inherited mask.
    PatternFile const file{4096};
    AlignedBuffer h_buf{4096};
    std::atomic<int> worker_cpu{-1};
    std::atomic<bool> mask_subset{false};
    std::pair<std::atomic<int>*, std::atomic<bool>*> ud{&worker_cpu, &mask_subset};
    kx::ReadyChunkCallback const bound_cb{
      +[](std::span<kx::ReadyChunk const>, void* user_data) noexcept {
        auto* pair = static_cast<std::pair<std::atomic<int>*, std::atomic<bool>*>*>(user_data);
        cpu_set_t worker_mask{};
        if (::pthread_getaffinity_np(::pthread_self(), sizeof(worker_mask), &worker_mask) == 0) {
          pair->first->store(::sched_getcpu(), std::memory_order_relaxed);
          bool only_allowed = true;
          for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &worker_mask) && c != ::sched_getcpu()) { only_allowed = false; }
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
    ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
    EXPECT_EQ(worker_cpu.load(), allowed_cpu);
    EXPECT_TRUE(mask_subset.load());
  }
}

// =================================================================================================
// Fix Wave B Regression Tests (P0-1, P0-2, P0-3, P1-1, P1-5, P1-7)
// =================================================================================================

TEST_F(IoUringGpuReactorTest,
       p0_1_ctx_pop_failure_preserves_live_gpu_dma_and_ctx_push_invalid_context_retries)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 64UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // A. When `EventQuery` returns `CUDA_ERROR_INVALID_CONTEXT` on a live gated `COPYING` slot and
  //    both `cuCtxSetCurrent(nullptr)` and the first `cuCtxSetCurrent(target_ctx)` return
  //    `INVALID_CONTEXT` or `CONTEXT_IS_DESTROYED` (709) without switching, single-call
  //    `bind_slot_context()` fails closed (zero `CtxPopCurrent` calls, never declares target dead
  //    or releases staging early), then rebinds cleanly on the next poll and completes both reads.
  for (CUresult const set_err : {CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_CONTEXT_IS_DESTROYED}) {
    SCOPED_TRACE(static_cast<int>(set_err));
    ScopedStream stream1;
    ScopedStream stream2;
    ScopedDeviceBuffer const d1{bytes};
    ScopedDeviceBuffer const d2{bytes};
    fill_device_sync(d1.data(), 0xAA, bytes);
    fill_device_sync(d2.data(), 0xBB, bytes);

    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedCtxPopCurrentFault ctx_pop_obs;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;  // Ungrouped: exercises dynamic context bind/invalidate/rebind
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p01-set"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, nullptr, {}, d1.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, nullptr, {}, d2.data(), 2}}};
    StreamGate gate;
    DirectReactorRun run1;
    DirectReactorRun run2;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_query_fault.script.clear();
      ctx_set_fault.script.clear();
      ctx_set_fault.null_script.clear();
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream1.stream);
    ASSERT_TRUE(gate.wait_entered());
    run1.submit(reactor, *local_file, sl1, stream1.stream, /*device_id=*/0);

    // Wait until run1's H2D is queued and actively polled in COPYING.
    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.total_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_fault.script.total_calls.load(), 1U);

    // Trigger detach + rebind via 1x INVALID_CONTEXT on EventQuery while injecting 1x `set_err`
    // on both `CtxSetCurrent(nullptr)` and `CtxSetCurrent(primary_ctx)` (`run_real_first=false`).
    ctx_set_fault.null_script.set_error(set_err, /*max_failures=*/1);
    ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
    ctx_set_fault.script.set_error(set_err, /*max_failures=*/1);
    ev_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    auto const wait_set = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while ((ctx_set_fault.null_script.injected_calls.load(std::memory_order_acquire) == 0 ||
            ctx_set_fault.script.injected_calls.load(std::memory_order_acquire) == 0) &&
           std::chrono::steady_clock::now() < wait_set) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_EQ(ctx_set_fault.null_script.injected_calls.load(), 1U);
    ASSERT_EQ(ctx_set_fault.script.injected_calls.load(), 1U);
    ASSERT_EQ(ev_query_fault.script.injected_calls.load(), 1U);
    EXPECT_EQ(ctx_pop_obs.script.total_calls.load(std::memory_order_acquire), 0U);

    // Confirm run1 resumed polling on a subsequent tick after the transient bind fault cleared.
    auto const queries_after = ev_query_fault.script.total_calls.load(std::memory_order_acquire);
    auto const wait_repoll   = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.total_calls.load(std::memory_order_acquire) <= queries_after + 1 &&
           std::chrono::steady_clock::now() < wait_repoll) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    EXPECT_GT(ev_query_fault.script.total_calls.load(std::memory_order_acquire), queries_after);

    // Enqueue run2 on an ungated stream: run1 must still hold the sole staging block and neither
    // request may finish while stream1 remains gated.
    run2.submit(reactor, *local_file, sl2, stream2.stream, /*device_id=*/0);
    EXPECT_FALSE(run1.wait(std::chrono::milliseconds{60}));
    EXPECT_FALSE(run2.wait(std::chrono::milliseconds{60}));

    gate.release();
    ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
    ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
    EXPECT_FALSE(run1.stopped);
    EXPECT_EQ(run1.error, nullptr);
    EXPECT_FALSE(run2.stopped);
    EXPECT_EQ(run2.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), bytes).data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // B. Stale cached context handle: a single `CUDA_ERROR_INVALID_CONTEXT` from `cuCtxSetCurrent`
  //    re-retains, retries `cuCtxSetCurrent`, and succeeds on the very first read without error.
  {
    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{bytes};
    fill_device_sync(dev_buf.data(), 0xCC, bytes);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
    ctx_set_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p01-retry"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 3}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.script.clear();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream, /*device_id=*/0);
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_FALSE(run.stopped);
    EXPECT_EQ(run.error, nullptr);
    EXPECT_EQ(ctx_set_fault.script.injected_calls.load(), 1U);
    EXPECT_GE(ctx_set_fault.script.matched_calls.load(), 2U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, p0_2_partial_slice_cancel_and_multi_slice_overflow_zero_pool_leak)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // A. Cancel a 2-op pure-device slice after op 1 has launched H2D onto a gated stream and op 2
  //    remains unexpanded: cancel_node() must suppress DEVICE so op 1's completion never fires a
  //    false partial DEVICE notification, and SliceDeviceStatePool must report 0 nodes in use.
  {
    constexpr std::size_t block_sz = 64UL << 10;
    constexpr std::size_t total_sz = 2 * block_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{total_sz};
    fill_device_sync(dev_buf.data(), 0xAA, total_sz);

    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.slices_per_pass     = 1;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p02-cancel"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, total_sz}, nullptr, {}, dev_buf.data(), 10}}};
    StreamGate gate;
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    run.submit(reactor, *local_file, slices, stream.stream);

    auto const wait_h2d = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (batch_obs.script.total_calls.load(std::memory_order_acquire) +
               async_obs.script.total_calls.load(std::memory_order_acquire) ==
             0 &&
           std::chrono::steady_clock::now() < wait_h2d) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(batch_obs.script.total_calls.load() + async_obs.script.total_calls.load(), 1U);

    // Cancel while op 1 is still blocked behind gate and op 2 is still unexpanded.
    run.request_stop();
    reactor.wake();
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{50}));

    gate.release();
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_TRUE(run.stopped);
    EXPECT_EQ(run.error, nullptr);
    EXPECT_TRUE(run.ready_log.empty());
    EXPECT_EQ(wait_slice_device_pool_idle(reactor), 0U);
    reactor.shutdown();
  }

  // B. 3 interleaved multi-op dual-target slices overflow SliceDeviceTracker's inline slot into
  //    SliceDeviceStatePool; both normal completion and mid-flight EIO must return all pool nodes.
  {
    constexpr std::size_t chunk_sz = 8192;
    constexpr std::size_t slice_sz = 2 * chunk_sz;  // 16 KiB -> 2 ops via O_DIRECT align flip
    constexpr std::size_t total_sz = 3 * slice_sz;  // 48 KiB
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});

    ScopedStream stream;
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
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

    run_ok.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run_ok.wait(std::chrono::seconds{10}));
    ASSERT_EQ(run_ok.error, nullptr);
    EXPECT_EQ(run_ok.ready_log.size(), 9U);  // 6 HOST + 3 DEVICE
    EXPECT_EQ(wait_slice_device_pool_idle(reactor), 0U);

    // Truncate before slice 2's second op (at 5 * chunk_sz) -> slice 2 fails with EIO.
    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(5 * chunk_sz)), 0);
    run_eio.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run_eio.wait(std::chrono::seconds{10}));
    ASSERT_NE(run_eio.error, nullptr);
    try {
      std::rethrow_exception(run_eio.error);
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::io_error);
    }
    int slice2_dev = 0;
    for (auto const& r : run_eio.ready_log) {
      if (r.slice_index == 2 && r.memory_kind == kx::MemoryKind::DEVICE) { ++slice2_dev; }
    }
    EXPECT_EQ(slice2_dev, 0);
    EXPECT_EQ(wait_slice_device_pool_idle(reactor), 0U);
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest,
       p0_3_staged_pageable_dual_target_split_contiguous_and_subchunk_boundaries)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  constexpr std::size_t block_sz = 64UL << 10;

  // A. Contiguous pageable dual-target slice spanning 3 staging blocks (192 KiB with 1x64 KiB
  //    staging block): emits HOST once and DEVICE once on success; emits 0 HOST & 0 DEVICE on EIO.
  {
    constexpr std::size_t total_sz = 3 * block_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p03-contig"};
    reactor.start();

    std::vector<std::uint8_t> pageable_host(total_sz, 0xEE);
    ScopedDeviceBuffer const dev_buf{total_sz};
    fill_device_sync(dev_buf.data(), 0xAA, total_sz);
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, pageable_host.data(), {}, dev_buf.data(), 31}}};

    DirectReactorRun run_ok;
    DirectReactorRun run_eio;
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

    run_ok.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run_ok.wait(std::chrono::seconds{10}));
    ASSERT_EQ(run_ok.error, nullptr);
    int host_cnt = 0;
    int dev_cnt  = 0;
    for (auto const& r : run_ok.ready_log) {
      if (r.memory_kind == kx::MemoryKind::HOST) { ++host_cnt; }
      if (r.memory_kind == kx::MemoryKind::DEVICE) { ++dev_cnt; }
    }
    EXPECT_EQ(host_cnt, 1);
    EXPECT_EQ(dev_cnt, 1);
    EXPECT_TRUE(holds_pattern(pageable_host.data(), 0, total_sz));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));

    // Truncate midway into op 2 -> contiguous HOST and DEVICE are both suppressed.
    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(block_sz + 32768)), 0);
    run_eio.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run_eio.wait(std::chrono::seconds{10}));
    ASSERT_NE(run_eio.error, nullptr);
    EXPECT_TRUE(run_eio.ready_log.empty());
    reactor.shutdown();
  }

  // B. Single pageable HostChunk larger than staging budget (128 KiB chunk with 1x64 KiB staging
  //    block -> `staged_subchunk` path): 1 HOST + 1 DEVICE on success; 0 HOST + 0 DEVICE on EIO.
  {
    constexpr std::size_t total_sz = 2 * block_sz;
    PatternFile const file{total_sz};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p03-subchk"};
    reactor.start();

    std::vector<std::uint8_t> pageable_chunk(total_sz, 0xEE);
    std::array<kx::HostChunk, 1> const chunks{{{{0, total_sz}, pageable_chunk.data(), 77}}};
    ScopedDeviceBuffer const dev_buf{total_sz};
    fill_device_sync(dev_buf.data(), 0xBB, total_sz);
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_sz}, nullptr, chunks, dev_buf.data(), 88}}};

    DirectReactorRun run_ok;
    DirectReactorRun run_eio;
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

    run_ok.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run_ok.wait(std::chrono::seconds{10}));
    ASSERT_EQ(run_ok.error, nullptr);
    ASSERT_EQ(run_ok.ready_log.size(), 2U);
    EXPECT_EQ(run_ok.ready_log[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(run_ok.ready_log[0].id, 77U);
    EXPECT_EQ(run_ok.ready_log[1].memory_kind, kx::MemoryKind::DEVICE);
    EXPECT_EQ(run_ok.ready_log[1].id, 88U);
    EXPECT_TRUE(holds_pattern(pageable_chunk.data(), 0, total_sz));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));

    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(block_sz + 16384)), 0);
    run_eio.submit(reactor, *local_file, slices, stream.stream);
    ASSERT_TRUE(run_eio.wait(std::chrono::seconds{10}));
    ASSERT_NE(run_eio.error, nullptr);
    EXPECT_TRUE(run_eio.ready_log.empty());
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest,
       p1_1_external_device_error_non_poisoned_drains_and_poisoned_terminates)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr auto kExternalDevice = static_cast<CUresult>(911);
  constexpr std::size_t bytes    = 64UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // A1. Non-poisoned 911 on STREAM_QUERY drain path (`cuEventCreate` probe returns CUDA_SUCCESS):
  //     worker MUST keep holding staging & request pending until fault clears and gate releases.
  {
    ScopedStream stream1;
    ScopedStream stream2;
    std::vector<std::uint8_t> host1(bytes, 0xEE);
    ScopedDeviceBuffer const d1{bytes};
    ScopedDeviceBuffer const d2{bytes};
    fill_device_sync(d1.data(), 0xAA, bytes);
    fill_device_sync(d2.data(), 0xBB, bytes);

    kvikio::test::ScopedEventCreateFault ev_create_obs;
    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    ev_record_fault.script.set_target_handle(stream1.stream);
    ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
    st_query_fault.script.set_target_handle(stream1.stream);
    st_query_fault.script.set_error(kExternalDevice);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p11-nonp"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, host1.data(), {}, d1.data(), 1}}};
    std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, nullptr, {}, d2.data(), 2}}};
    StreamGate gate;
    DirectReactorRun run1;
    DirectReactorRun run2;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      st_query_fault.script.clear();
      ev_record_fault.script.clear();
      ev_create_obs.script.clear();
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream1.stream);
    ASSERT_TRUE(gate.wait_entered());
    run1.submit(reactor, *local_file, sl1, stream1.stream);

    auto const wait_probe = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while ((st_query_fault.script.injected_calls.load(std::memory_order_acquire) < 3 ||
            ev_create_obs.script.total_calls.load(std::memory_order_acquire) < 2) &&
           std::chrono::steady_clock::now() < wait_probe) {
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    ASSERT_GE(st_query_fault.script.injected_calls.load(), 3U);
    ASSERT_GE(ev_create_obs.script.total_calls.load(), 2U);

    // Non-poisoned 911 must NOT release staging or settle run1 while stream1 is still gated.
    run2.submit(reactor, *local_file, sl2, stream2.stream);
    EXPECT_FALSE(run1.wait(std::chrono::milliseconds{50}));
    EXPECT_FALSE(run2.wait(std::chrono::milliseconds{50}));
    {
      std::lock_guard lock(run1.mutex);
      EXPECT_TRUE(run1.ready_log.empty());
    }

    // Clear 911 and release gate -> run1 settles with original OOM + valid HOST; run2 succeeds.
    st_query_fault.script.clear();
    gate.release();
    ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
    EXPECT_EQ(extract_cuda_error(run1.error), CUDA_ERROR_OUT_OF_MEMORY);
    ASSERT_EQ(run1.ready_log.size(), 1U);
    EXPECT_EQ(run1.ready_log[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_TRUE(holds_pattern(host1.data(), 0, bytes));

    ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run2.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // A2. Non-poisoned 911 on EVENT_QUERY fallback (`ev_rc == UNKNOWN`, `stream_rc == 911`,
  //     `cuEventCreate` probe succeeds) keeps pending until cleared, then succeeds cleanly.
  {
    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{bytes};
    fill_device_sync(dev_buf.data(), 0xCC, bytes);

    kvikio::test::ScopedEventCreateFault ev_create_obs;
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    ev_query_fault.script.set_error(CUDA_ERROR_UNKNOWN);
    st_query_fault.script.set_target_handle(stream.stream);
    st_query_fault.script.set_error(kExternalDevice);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p11-evq"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    StreamGate gate;
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      st_query_fault.script.clear();
      ev_query_fault.script.clear();
      ev_create_obs.script.clear();
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    run.submit(reactor, *local_file, slices, stream.stream);

    auto const wait_probe = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while ((st_query_fault.script.injected_calls.load(std::memory_order_acquire) < 3 ||
            ev_create_obs.script.total_calls.load(std::memory_order_acquire) < 2) &&
           std::chrono::steady_clock::now() < wait_probe) {
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    ASSERT_GE(st_query_fault.script.injected_calls.load(), 3U);
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{50}));

    st_query_fault.script.clear();
    ev_query_fault.script.clear();
    gate.release();
    ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // B. Poisoned 911: once `cuEventCreate` probe ALSO returns 911, worker proves context death,
  //    terminates promptly with CudaError(911), and reactor.shutdown() exits cleanly.
  {
    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{bytes};

    kvikio::test::ScopedEventCreateFault ev_create_fault;
    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    ev_record_fault.script.set_target_handle(stream.stream);
    ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
    st_query_fault.script.set_target_handle(stream.stream);
    st_query_fault.script.set_error(kExternalDevice);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p11-pois"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_create_fault.script.clear();
      st_query_fault.script.clear();
      ev_record_fault.script.clear();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream);
    auto const wait_non_poisoned = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (st_query_fault.script.injected_calls.load(std::memory_order_acquire) < 2 &&
           std::chrono::steady_clock::now() < wait_non_poisoned) {
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    ASSERT_GE(st_query_fault.script.injected_calls.load(), 2U);
    EXPECT_FALSE(run.wait(std::chrono::milliseconds{40}));

    // Poison the context probe: worker must now terminate promptly with exact CUresult 911.
    ev_create_fault.script.set_error(kExternalDevice);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_FALSE(run.stopped);
    EXPECT_EQ(extract_cuda_error(run.error), kExternalDevice);
    EXPECT_GE(ev_create_fault.script.injected_calls.load(), 1U);

    ASSERT_EQ(cuda.StreamSynchronize(stream.stream), CUDA_SUCCESS);
    auto const shutdown_begin = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
  }
}

TEST_F(IoUringGpuReactorTest, p1_5_high_gpu_staging_stalled_and_cancelled_does_not_starve_low_host)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  ScopedStream stream1;
  ScopedStream stream2;
  ScopedDeviceBuffer const d1{block_sz};
  ScopedDeviceBuffer const d2{block_sz};
  AlignedBuffer h1{block_sz};
  AlignedBuffer h2{block_sz};
  fill_device_sync(d1.data(), 0xAA, block_sz);
  fill_device_sync(d2.data(), 0xBB, block_sz);

  kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
  kvikio::test::ScopedMemcpyAsyncFault async_obs;

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io        = true;
  cfg.low_service_interval = 0;  // Strict priority so only staging-stall fallback serves LOW!
  cfg.device_id            = 0;
  cfg.staging_blocks       = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes  = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-p15-prio"};
  reactor.start();

  std::array<kx::ReadSlice, 1> const sl_gpu1{{{{0, block_sz}, nullptr, {}, d1.data(), 1}}};
  std::array<kx::ReadSlice, 1> const sl_gpu2{{{{0, block_sz}, nullptr, {}, d2.data(), 2}}};
  std::array<kx::ReadSlice, 1> const sl_host1{{{{0, block_sz}, h1.data(), {}, nullptr, 3}}};
  std::array<kx::ReadSlice, 1> const sl_host2{{{{0, block_sz}, h2.data(), {}, nullptr, 4}}};

  StreamGate gate;
  DirectReactorRun gpu1;
  DirectReactorRun gpu2;
  DirectReactorRun low_host1;
  DirectReactorRun low_host2;
  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    gate.release();
    reactor.shutdown();
  });

  gate.enqueue_on(stream1.stream);
  ASSERT_TRUE(gate.wait_entered());
  gpu1.submit(reactor, *local_file, sl_gpu1, stream1.stream, 0, kx::IoPriority::HIGH);

  auto const wait_h2d = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (batch_obs.script.total_calls.load(std::memory_order_acquire) +
             async_obs.script.total_calls.load(std::memory_order_acquire) ==
           0 &&
         std::chrono::steady_clock::now() < wait_h2d) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_GE(batch_obs.script.total_calls.load() + async_obs.script.total_calls.load(), 1U);

  // Enqueue a second HIGH GPU read (stalls waiting for the sole staging block held by gpu1).
  gpu2.submit(reactor, *local_file, sl_gpu2, stream2.stream, 0, kx::IoPriority::HIGH);
  EXPECT_FALSE(gpu2.wait(std::chrono::milliseconds{30}));

  // Even under strict priority (`low_service_interval = 0`), a LOW HOST-only read must NOT be
  // starved by the staging-stalled HIGH GPU read!
  low_host1.submit(reactor, *local_file, sl_host1, nullptr, -1, kx::IoPriority::LOW);
  ASSERT_TRUE(low_host1.wait(std::chrono::seconds{5}));
  EXPECT_EQ(low_host1.error, nullptr);
  EXPECT_FALSE(low_host1.stopped);
  EXPECT_TRUE(holds_pattern(h1.data(), 0, block_sz));

  // Queue `low_host2` BEFORE cancelling `gpu2` (while `gpu1` holds the sole staging block and
  // `gpu2` is stalled ahead of `low_host2`), then cancel `gpu2` and verify `low_host2` completes
  // with ZERO new submissions while `gpu1` is STILL gated!
  low_host2.submit(reactor, *local_file, sl_host2, nullptr, -1, kx::IoPriority::LOW);
  gpu2.request_stop();
  reactor.wake();
  ASSERT_TRUE(gpu2.wait(std::chrono::seconds{5}));
  EXPECT_TRUE(gpu2.stopped);
  EXPECT_EQ(gpu2.error, nullptr);

  ASSERT_TRUE(low_host2.wait(std::chrono::seconds{5}));
  EXPECT_EQ(low_host2.error, nullptr);
  EXPECT_FALSE(low_host2.stopped);
  EXPECT_TRUE(holds_pattern(h2.data(), 0, block_sz));
  EXPECT_FALSE(gpu1.wait(std::chrono::milliseconds{0}));

  gate.release();
  ASSERT_TRUE(gpu1.wait(std::chrono::seconds{10}));
  EXPECT_EQ(gpu1.error, nullptr);
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), block_sz).data(), 0, block_sz));
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest, p1_7_deterministic_a0_b0_a1_b1_interleaved_dual_target_zero_pool_leak)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  constexpr std::size_t chunk_sz = 8192;
  constexpr std::size_t slice_sz = 2 * chunk_sz;  // 16 KiB -> 2 ops per slice via align flip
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
  ScopedDeviceBuffer const d_a{slice_sz};
  ScopedDeviceBuffer const d_b{slice_sz};
  fill_device_sync(d_a.data(), 0xAA, slice_sz);
  fill_device_sync(d_b.data(), 0xBB, slice_sz);

  std::array<kx::ReadSlice, 2> const slices{{
    {{0, slice_sz}, nullptr, a_chunks, d_a.data(), 10000},
    {{slice_sz, slice_sz}, nullptr, b_chunks, d_b.data(), 20000},
  }};

  // Install ScopedEventHoldFault BEFORE starting reactor: hold A1 (`d_a + chunk_sz`) and B1
  // (`d_b + chunk_sz`) while allowing A0 and B0 to complete immediately.
  kvikio::test::ScopedEventHoldFault hold;
  hold.hold_destination(0, static_cast<std::uint8_t*>(d_a.data()) + chunk_sz);
  hold.hold_destination(1, static_cast<std::uint8_t*>(d_b.data()) + chunk_sz);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.slices_per_pass     = 4;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-p17-abab"};
  reactor.start();

  DirectReactorRun run;
  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    hold.release_all();
    reactor.shutdown();
  });

  run.submit(reactor, *local_file, slices, stream.stream);

  // Step 1: Wait until A0 & B0 have completed (2 HOST chunks) AND A1 & B1 are actively held.
  auto const wait_step1 = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (std::chrono::steady_clock::now() < wait_step1) {
    std::size_t log_sz = 0;
    {
      std::lock_guard lock(run.mutex);
      log_sz = run.ready_log.size();
    }
    if (log_sz >= 2 && hold.entries[0].held_queries.load(std::memory_order_acquire) >= 1 &&
        hold.entries[1].held_queries.load(std::memory_order_acquire) >= 1 &&
        reactor.take_gauges().slice_device_pool_in_use == 1U) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{2});
  }
  {
    std::lock_guard lock(run.mutex);
    ASSERT_EQ(run.ready_log.size(), 2U);
    int dev_cnt = 0;
    for (auto const& r : run.ready_log) {
      if (r.memory_kind == kx::MemoryKind::DEVICE) { ++dev_cnt; }
    }
    EXPECT_EQ(dev_cnt, 0) << "neither slice may fire DEVICE after only A0 and B0";
  }
  EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 1U);

  // Step 2: Release A1 ONLY -> DEVICE == 1 (Slice A only) and overflow pool node is returned!
  hold.release(0);
  auto const wait_step2 = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (std::chrono::steady_clock::now() < wait_step2) {
    int dev_cnt = 0;
    {
      std::lock_guard lock(run.mutex);
      for (auto const& r : run.ready_log) {
        if (r.memory_kind == kx::MemoryKind::DEVICE) { ++dev_cnt; }
      }
    }
    if (dev_cnt >= 1 && reactor.take_gauges().slice_device_pool_in_use == 0U) { break; }
    std::this_thread::sleep_for(std::chrono::milliseconds{2});
  }
  EXPECT_FALSE(run.wait(std::chrono::milliseconds{40}));
  {
    std::lock_guard lock(run.mutex);
    int dev_cnt = 0;
    for (auto const& r : run.ready_log) {
      if (r.memory_kind == kx::MemoryKind::DEVICE) {
        ++dev_cnt;
        EXPECT_EQ(r.slice_index, 0U);
        EXPECT_EQ(r.id, 10000U);
      }
    }
    EXPECT_EQ(dev_cnt, 1);
  }
  EXPECT_EQ(reactor.take_gauges().slice_device_pool_in_use, 0U);

  // Step 3: Release B1 -> DEVICE == 2 (Slice A & B), exact GPU bytes, and 0 leaked pool nodes.
  hold.release(1);
  ASSERT_TRUE(run.wait(std::chrono::seconds{10}));
  ASSERT_EQ(run.error, nullptr);
  EXPECT_FALSE(run.stopped);

  std::array<int, 2> host_cnt{};
  std::array<int, 2> dev_cnt{};
  for (auto const& r : run.ready_log) {
    ASSERT_LT(r.slice_index, 2U);
    if (r.memory_kind == kx::MemoryKind::HOST) {
      ++host_cnt[r.slice_index];
    } else {
      ++dev_cnt[r.slice_index];
    }
  }
  EXPECT_EQ(host_cnt[0], 2);
  EXPECT_EQ(host_cnt[1], 2);
  EXPECT_EQ(dev_cnt[0], 1);
  EXPECT_EQ(dev_cnt[1], 1);
  EXPECT_EQ(wait_slice_device_pool_idle(reactor), 0U);
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_a.data(), slice_sz).data(), 0, slice_sz));
  EXPECT_TRUE(
    holds_pattern(copy_device_elsewhere(d_b.data(), slice_sz).data(), slice_sz, slice_sz));
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest,
       p1_7_multi_segment_legacy_memcpy_async_second_segment_failure_drains_segment_one)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  constexpr std::size_t total_sz = 2 * block_sz;  // 128 KiB -> 2 staging blocks -> 2 H2D segments
  PatternFile const file{total_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  ScopedStream free_stream;
  std::vector<std::uint8_t> pageable_host(total_sz, 0xEE);
  ScopedDeviceBuffer const d1{total_sz};
  ScopedDeviceBuffer const d2{block_sz};
  fill_device_sync(d1.data(), 0xAA, total_sz);
  fill_device_sync(d2.data(), 0xBB, block_sz);

  // Install MemcpyAsync fault BEFORE starting reactor: segment 1 genuinely enqueues onto gated
  // CU_STREAM_LEGACY; segment 2 fails with CUDA_ERROR_OUT_OF_MEMORY.
  kvikio::test::ScopedMemcpyAsyncFault memcpy_fault;
  memcpy_fault.script.set_target_handle(CU_STREAM_LEGACY);
  memcpy_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1, /*on_call=*/2);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{total_sz, block_sz}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-p17-seg2"};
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
  run1.submit(reactor, *local_file, sl1, CU_STREAM_LEGACY);

  auto const wait_seg2 = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (memcpy_fault.script.injected_calls.load(std::memory_order_acquire) == 0 &&
         std::chrono::steady_clock::now() < wait_seg2) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_EQ(memcpy_fault.script.injected_calls.load(), 1U);
  ASSERT_GE(memcpy_fault.script.matched_calls.load(), 2U);

  // While segment 1 is still gated on CU_STREAM_LEGACY, staging blocks MUST NOT be released and
  // HOST MUST NOT be notified yet (run2 on ungated free_stream stays blocked on staging!).
  run2.submit(reactor, *local_file, sl2, free_stream.stream);
  EXPECT_FALSE(run1.wait(std::chrono::milliseconds{60}));
  EXPECT_FALSE(run2.wait(std::chrono::milliseconds{60}));
  {
    std::lock_guard lock(run1.mutex);
    EXPECT_TRUE(run1.ready_log.empty());
  }

  // Release gate: segment 1 drains cleanly, staging releases, run1 delivers HOST + CudaError(OOM)
  // with DEVICE == 0, and run2 acquires staging and completes cleanly.
  gate.release();
  ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
  EXPECT_FALSE(run1.stopped);
  EXPECT_EQ(extract_cuda_error(run1.error), CUDA_ERROR_OUT_OF_MEMORY);
  ASSERT_EQ(run1.ready_log.size(), 1U);
  EXPECT_EQ(run1.ready_log[0].memory_kind, kx::MemoryKind::HOST);
  EXPECT_EQ(run1.ready_log[0].id, 41U);
  EXPECT_TRUE(holds_pattern(pageable_host.data(), 0, total_sz));

  ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
  EXPECT_FALSE(run2.stopped);
  EXPECT_EQ(run2.error, nullptr);
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), block_sz).data(), 0, block_sz));
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest,
       p1_7_context_is_destroyed_fault_terminates_with_exact_code_and_bounded_shutdown)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);
  ScopedStream stream;

  enum class Path { EVENT_QUERY, STREAM_QUERY_DRAIN, CTX_SET_UNGROUPED };
  for (Path const path : {Path::EVENT_QUERY, Path::STREAM_QUERY_DRAIN, Path::CTX_SET_UNGROUPED}) {
    SCOPED_TRACE(static_cast<int>(path));

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedEventRecordFault ev_record_fault;
    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;

    if (path == Path::EVENT_QUERY) {
      ev_query_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED);
    } else if (path == Path::STREAM_QUERY_DRAIN) {
      ev_record_fault.script.set_target_handle(stream.stream);
      ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);
      st_query_fault.script.set_target_handle(stream.stream);
      st_query_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED);
    } else {
      ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
      ctx_set_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED);
    }

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = (path == Path::CTX_SET_UNGROUPED) ? -1 : 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p17-dead"};
    reactor.start();

    ScopedDeviceBuffer const dev_buf{bytes};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 1}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.script.clear();
      st_query_fault.script.clear();
      ev_query_fault.script.clear();
      ev_record_fault.script.clear();
      reactor.shutdown();
    });

    run.submit(reactor, *local_file, slices, stream.stream, /*device_id=*/0);
    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_FALSE(run.stopped);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_CONTEXT_IS_DESTROYED);

    ASSERT_EQ(cuda.StreamSynchronize(stream.stream), CUDA_SUCCESS);
    auto const shutdown_begin = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
  }
}

TEST_F(IoUringGpuReactorTest,
       p1_4_grouped_worker_startup_bind_failure_throws_cuda_error_without_leak_or_hang)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  struct ExitCounter final : kd::WorkerExitListener {
    std::atomic<std::size_t> exits{0};
    void worker_exited() noexcept override { exits.fetch_add(1, std::memory_order_acq_rel); }
  };

  constexpr std::size_t block_sz = 64UL << 10;

  // 1. HostStagingPool succeeds on GPU 0, then grouped IoUringReactor worker startup `bind(0)`
  //    fails via `cuCtxSetCurrent`: `start()` must throw exact CudaError promptly and join
  //    cleanly.
  {
    auto staging =
      kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1, /*device_id=*/0);
    for (CUresult const injected : {CUDA_ERROR_INVALID_DEVICE, CUDA_ERROR_CONTEXT_IS_DESTROYED}) {
      SCOPED_TRACE(static_cast<int>(injected));
      ExitCounter exit_counter;
      kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
      ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
      ctx_set_fault.script.set_error(injected);

      kd::ReactorConfig cfg;
      cfg.use_direct_io       = true;
      cfg.device_id           = 0;
      cfg.staging_blocks      = staging.blocks_for_reactor(0);
      cfg.staging_block_bytes = staging.block_bytes();
      kd::IoUringReactor reactor{cfg, "kv-p14-bind", &exit_counter};

      auto const start_begin = std::chrono::steady_clock::now();
      try {
        reactor.start();
        ADD_FAILURE() << "expected CudaError on grouped worker startup bind failure";
      } catch (kx::CudaError const& e) {
        EXPECT_EQ(e.code(), injected);
      }
      EXPECT_LT(std::chrono::steady_clock::now() - start_begin, std::chrono::seconds{5});
      EXPECT_GE(ctx_set_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
      EXPECT_EQ(exit_counter.exits.load(std::memory_order_acquire), 1U);
    }
  }

  // 2. Multi-worker grouped IoUringTransport: HostStagingPool succeeds, worker 0 starts & binds
  //    cleanly, worker 1 fails startup `bind(0)` -> transport construction tears down worker 0
  //    cleanly (both workers exit & join without hanging) and rethrows exact CudaError.
  {
    void* slab = nullptr;
    ASSERT_EQ(cuda.MemHostAlloc(&slab, 2 * block_sz, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
    kvikio::detail::ScopeExit free_slab([&]() noexcept { (void)cuda.MemFreeHost(slab); });
    auto* const base = static_cast<std::uint8_t*>(slab);

    ExitCounter exit_counter;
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

    auto const ctor_begin = std::chrono::steady_clock::now();
    try {
      kd::IoUringTransport transport{uring_opts, top_staging, groups, &exit_counter};
      ADD_FAILURE() << "expected CudaError when grouped transport worker 1 fails startup bind";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_CONTEXT_IS_DESTROYED);
    }
    EXPECT_LT(std::chrono::steady_clock::now() - ctor_begin, std::chrono::seconds{5});
    EXPECT_EQ(ctx_set_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
    EXPECT_EQ(exit_counter.exits.load(std::memory_order_acquire), 2U);
  }
}

TEST_F(IoUringGpuReactorTest,
       p2_1_stitched_discontinuous_device_pointer_routes_dual_target_through_staging)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  constexpr std::size_t page_bytes = 4096;
  constexpr std::size_t total_sz   = 2 * page_bytes;
  PatternFile const file{total_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  void* const raw =
    ::mmap(nullptr, total_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw, MAP_FAILED);
  auto* const base = static_cast<std::uint8_t*>(raw);
  std::memset(base, 0xEE, total_sz);

  constexpr unsigned int reg_flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
  ASSERT_EQ(cuda.MemHostRegister(base, page_bytes, reg_flags), CUDA_SUCCESS);
  ASSERT_EQ(cuda.MemHostRegister(base + page_bytes, page_bytes, reg_flags), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_stitched([&]() noexcept {
    (void)cuda.MemHostUnregister(base + page_bytes);
    (void)cuda.MemHostUnregister(base);
    (void)::munmap(raw, total_sz);
  });

  // Verify the two stitched registrations do not coalesce into a single 8 KiB address range so
  // `is_host_range_cuda_pinned` exercises its 4 KiB fallback device-pointer contiguity check.
  CUdeviceptr base_dev_ptr{0};
  CUdeviceptr alloc_base{0};
  std::size_t alloc_size{0};
  ASSERT_EQ(cuda.MemHostGetDevicePointer(&base_dev_ptr, base, 0), CUDA_SUCCESS);
  ASSERT_EQ(cuda.MemGetAddressRange(&alloc_base, &alloc_size, base_dev_ptr), CUDA_SUCCESS);
  ASSERT_LT(alloc_size, total_sz);

  ScopedDeviceBuffer const dev_buf{total_sz};
  fill_device_sync(dev_buf.data(), 0xAA, total_sz);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);

  kvikio::test::ScopedMemHostGetDevicePointerFault dev_ptr_fault;
  dev_ptr_fault.perturb_delta.store(page_bytes, std::memory_order_relaxed);
  dev_ptr_fault.perturb_from.store(reinterpret_cast<std::uintptr_t>(base + page_bytes),
                                   std::memory_order_relaxed);
  dev_ptr_fault.perturb_end.store(reinterpret_cast<std::uintptr_t>(base + total_sz),
                                  std::memory_order_release);

  kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
  kvikio::test::ScopedMemcpyAsyncFault async_obs;
  batch_obs.src_observer.set_forbidden_range(base, total_sz);
  async_obs.src_observer.set_forbidden_range(base, total_sz);

  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-p21-stitch"};
  reactor.start();

  std::array<kx::ReadSlice, 1> const slices{{{{0, total_sz}, base, {}, dev_buf.data(), 7}}};
  DirectReactorRun run;
  kvikio::detail::ScopeExit cleanup([&]() noexcept { reactor.shutdown(); });

  run.submit(reactor, *local_file, slices, stream.stream, /*device_id=*/0);
  ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
  EXPECT_EQ(run.error, nullptr);
  EXPECT_FALSE(run.stopped);

  // Discontinuous stitched host range MUST route through pinned staging (never direct H2D!).
  EXPECT_FALSE(batch_obs.src_observer.saw_forbidden.load(std::memory_order_acquire));
  EXPECT_FALSE(async_obs.src_observer.saw_forbidden.load(std::memory_order_acquire));
  EXPECT_GE(batch_obs.script.total_calls.load(std::memory_order_acquire) +
              async_obs.script.total_calls.load(std::memory_order_acquire),
            1U);
  EXPECT_TRUE(holds_pattern(base, 0, total_sz));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_buf.data(), total_sz).data(), 0, total_sz));
  reactor.shutdown();
}

// =================================================================================================
// Fix Wave D Regression Tests (P0-1, P1-1)
// =================================================================================================

TEST_F(IoUringGpuReactorTest,
       wave_d_p0_1_trigger_a_unverified_double_201_keeps_staging_held_until_gate_opens)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 64UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  ScopedStream stream1;
  ScopedStream stream2;
  std::vector<std::uint8_t> host1(bytes, 0xEE);
  ScopedDeviceBuffer const d1{bytes};
  ScopedDeviceBuffer const d2{bytes};
  fill_device_sync(d1.data(), 0xAA, bytes);
  fill_device_sync(d2.data(), 0xBB, bytes);

  kvikio::test::ScopedEventQueryFault ev_query_fault;
  kvikio::test::ScopedStreamQueryFault st_query_fault;
  st_query_fault.script.set_target_handle(stream1.stream);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-wd-trigA"};
  reactor.start();

  std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, host1.data(), {}, d1.data(), 11}}};
  std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, nullptr, {}, d2.data(), 12}}};
  StreamGate gate;
  DirectReactorRun run1;
  DirectReactorRun run2;
  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    st_query_fault.script.clear();
    ev_query_fault.script.clear();
    gate.release();
    reactor.shutdown();
  });

  gate.enqueue_on(stream1.stream);
  ASSERT_TRUE(gate.wait_entered());
  run1.submit(reactor, *local_file, sl1, stream1.stream, /*device_id=*/0);

  auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (ev_query_fault.script.completed_calls.load(std::memory_order_acquire) == 0 &&
         std::chrono::steady_clock::now() < wait_copy) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_GE(ev_query_fault.script.completed_calls.load(std::memory_order_acquire), 1U);

  // Trigger A: one-shot EventQuery -> 201 AND post-rebind StreamQuery -> 201 on a healthy context
  // with live gated DMA. Must NOT settle, notify HOST, or release the sole staging block.
  st_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);
  ev_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

  auto const wait_inj = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while ((ev_query_fault.script.injected_calls.load(std::memory_order_acquire) == 0 ||
          st_query_fault.script.injected_calls.load(std::memory_order_acquire) == 0) &&
         std::chrono::steady_clock::now() < wait_inj) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_EQ(ev_query_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
  ASSERT_EQ(st_query_fault.script.injected_calls.load(std::memory_order_acquire), 1U);

  run2.submit(reactor, *local_file, sl2, stream2.stream, /*device_id=*/0);
  EXPECT_FALSE(run1.wait(std::chrono::milliseconds{60}));
  EXPECT_FALSE(run2.wait(std::chrono::milliseconds{60}));
  {
    std::lock_guard lock(run1.mutex);
    EXPECT_TRUE(run1.ready_log.empty());
  }

  gate.release();
  ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
  ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
  EXPECT_FALSE(run1.stopped);
  EXPECT_EQ(run1.error, nullptr);
  EXPECT_FALSE(run2.stopped);
  EXPECT_EQ(run2.error, nullptr);
  EXPECT_EQ(run1.ready_log.size(), 2U);
  EXPECT_TRUE(holds_pattern(host1.data(), 0, bytes));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), bytes).data(), 0, bytes));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), bytes).data(), 0, bytes));
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest,
       wave_d_p0_1_trigger_b_unpoisoned_double_911_probes_and_keeps_staging_held)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr auto kExternalDevice = static_cast<CUresult>(911);
  constexpr std::size_t bytes    = 64UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  ScopedStream stream1;
  ScopedStream stream2;
  std::vector<std::uint8_t> host1(bytes, 0xEE);
  ScopedDeviceBuffer const d1{bytes};
  ScopedDeviceBuffer const d2{bytes};
  fill_device_sync(d1.data(), 0xAA, bytes);
  fill_device_sync(d2.data(), 0xBB, bytes);

  kvikio::test::ScopedEventCreateFault ev_create_obs;
  kvikio::test::ScopedEventQueryFault ev_query_fault;
  kvikio::test::ScopedStreamQueryFault st_query_fault;
  st_query_fault.script.set_target_handle(stream1.stream);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-wd-trigB"};
  reactor.start();

  std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, host1.data(), {}, d1.data(), 21}}};
  std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, nullptr, {}, d2.data(), 22}}};
  StreamGate gate;
  DirectReactorRun run1;
  DirectReactorRun run2;
  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    st_query_fault.script.clear();
    ev_query_fault.script.clear();
    ev_create_obs.script.clear();
    gate.release();
    reactor.shutdown();
  });

  gate.enqueue_on(stream1.stream);
  ASSERT_TRUE(gate.wait_entered());
  run1.submit(reactor, *local_file, sl1, stream1.stream, /*device_id=*/0);

  auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (ev_query_fault.script.completed_calls.load(std::memory_order_acquire) == 0 &&
         std::chrono::steady_clock::now() < wait_copy) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_GE(ev_query_fault.script.completed_calls.load(std::memory_order_acquire), 1U);
  auto const ev_create_before =
    ev_create_obs.script.completed_calls.load(std::memory_order_acquire);

  // Trigger B: one-shot EventQuery -> 911 AND StreamQuery -> 911 while EventCreate probe succeeds.
  // Must run the EventCreate probe and keep staging held without settling or emitting HOST.
  st_query_fault.script.set_error(kExternalDevice, /*max_failures=*/1);
  ev_query_fault.script.set_error(kExternalDevice, /*max_failures=*/1);

  auto const wait_inj = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (
    (ev_query_fault.script.injected_calls.load(std::memory_order_acquire) == 0 ||
     st_query_fault.script.injected_calls.load(std::memory_order_acquire) == 0 ||
     ev_create_obs.script.completed_calls.load(std::memory_order_acquire) <= ev_create_before) &&
    std::chrono::steady_clock::now() < wait_inj) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_EQ(ev_query_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
  ASSERT_EQ(st_query_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
  ASSERT_GT(ev_create_obs.script.completed_calls.load(std::memory_order_acquire), ev_create_before);

  run2.submit(reactor, *local_file, sl2, stream2.stream, /*device_id=*/0);
  EXPECT_FALSE(run1.wait(std::chrono::milliseconds{60}));
  EXPECT_FALSE(run2.wait(std::chrono::milliseconds{60}));
  {
    std::lock_guard lock(run1.mutex);
    EXPECT_TRUE(run1.ready_log.empty());
  }

  gate.release();
  ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
  ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
  EXPECT_FALSE(run1.stopped);
  EXPECT_EQ(run1.error, nullptr);
  EXPECT_FALSE(run2.stopped);
  EXPECT_EQ(run2.error, nullptr);
  EXPECT_EQ(run1.ready_log.size(), 2U);
  EXPECT_TRUE(holds_pattern(host1.data(), 0, bytes));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), bytes).data(), 0, bytes));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), bytes).data(), 0, bytes));
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest,
       wave_d_p0_1_worker_cuda_context_cache_cross_device_switch_and_non_dead_errors)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // Run on a dedicated thread so the worker cache owns the thread's context stack exclusively.
  std::thread worker([] {
    kvikio::test::ScopedDeviceGetFault dev_get_fault;
    kvikio::test::ScopedDevicePrimaryCtxReleaseFault ctx_release_obs;
    kvikio::test::ScopedCtxPopCurrentFault ctx_pop_obs;
    kvikio::test::ScopedCtxPushCurrentFault ctx_push_obs;
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    // Alias synthetic ordinal 1 -> physical GPU 0 to test genuine A -> B switching on 1-GPU hosts.
    dev_get_fault.remap_from.store(1, std::memory_order_release);
    dev_get_fault.remap_to.store(0, std::memory_order_relaxed);

    // 1. Single-call `cuCtxSetCurrent` cross-device A (0) -> B (1) -> A (0) switching: ZERO
    //    `CtxPopCurrent` / `CtxPushCurrent` calls, context stack depth stays 0 or 1, and
    //    `DevicePrimaryCtxRelease` is deferred until `release_all()`.
    {
      kd::WorkerCudaContextCache cache;
      auto const r0 = cache.bind(0);
      ASSERT_EQ(r0.rc, CUDA_SUCCESS);
      EXPECT_FALSE(r0.target_context_dead);
      EXPECT_EQ(cache.bound_device_id(), 0);
      EXPECT_TRUE(cache.is_cached(0));
      EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 0U);

      auto const r1 = cache.bind(1);
      EXPECT_EQ(r1.rc, CUDA_SUCCESS);
      EXPECT_FALSE(r1.target_context_dead);
      EXPECT_EQ(cache.bound_device_id(), 1);
      EXPECT_TRUE(cache.is_cached(0));
      EXPECT_TRUE(cache.is_cached(1));
      EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 0U);

      auto const r2 = cache.bind(0);
      EXPECT_EQ(r2.rc, CUDA_SUCCESS);
      EXPECT_FALSE(r2.target_context_dead);
      EXPECT_EQ(cache.bound_device_id(), 0);
      EXPECT_TRUE(cache.is_cached(1));
      EXPECT_TRUE(cache.is_cached(0));
      EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 0U);

      EXPECT_EQ(ctx_pop_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(ctx_push_obs.script.total_calls.load(std::memory_order_acquire), 0U);

      cache.release_all();
      EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 2U);
      CUcontext after_release{nullptr};
      EXPECT_EQ(kvikio::cudaAPI::instance().CtxGetCurrent(&after_release), CUDA_SUCCESS);
      EXPECT_EQ(after_release, nullptr);

      // Re-bind device 0 before testing DEINITIALIZED on CtxSetCurrent.
      ASSERT_EQ(cache.bind(0).rc, CUDA_SUCCESS);

      // `CtxSetCurrent` returning `CUDA_ERROR_DEINITIALIZED` must clear cache without calling
      // `DevicePrimaryCtxRelease` and report `target_context_dead`.
      ctx_set_fault.script.reset_counters();
      ctx_set_fault.script.set_error(CUDA_ERROR_DEINITIALIZED, /*max_failures=*/1);
      auto const r_deinit = cache.bind(1);
      EXPECT_EQ(r_deinit.rc, CUDA_ERROR_DEINITIALIZED);
      EXPECT_TRUE(r_deinit.target_context_dead);
      EXPECT_EQ(cache.bound_device_id(), -1);
      EXPECT_EQ(cache.cached_count(), 0U);
      EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 2U);
      ctx_set_fault.script.clear();
      // Release the extra primary ctx retained for device 0 & 1 before deinit cleared the cache,
      // and detach the worker thread's bound primary context.
      auto& cuda = kvikio::cudaAPI::instance();
      (void)cuda.CtxSetCurrent(nullptr);
      CUdevice dev0{0};
      ASSERT_EQ(cuda.DeviceGet(&dev0, 0), CUDA_SUCCESS);
      (void)cuda.DevicePrimaryCtxRelease(dev0);
      (void)cuda.DevicePrimaryCtxRelease(dev0);
    }

    // 2. CtxSetCurrent failing with INVALID_CONTEXT (even after re-retain+retry) must NOT mark
    //    target_context_dead and must NOT call DevicePrimaryCtxRelease until `release_all()`.
    {
      ctx_release_obs.script.reset_counters();
      ctx_set_fault.script.reset_counters();
      kd::WorkerCudaContextCache cache;
      ctx_set_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/2);
      auto const res = cache.bind(0);
      EXPECT_EQ(res.rc, CUDA_ERROR_INVALID_CONTEXT);
      EXPECT_FALSE(res.target_context_dead);
      EXPECT_EQ(ctx_set_fault.script.injected_calls.load(std::memory_order_acquire), 2U);
      EXPECT_TRUE(cache.is_cached(0));
      EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      ctx_set_fault.script.clear();
      cache.release_all();
      EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 2U);
    }

    // 3. DeviceGet non-dead errors must NOT mark target_context_dead; dead errors must.
    {
      kd::WorkerCudaContextCache cache;
      for (CUresult const non_dead :
           {CUDA_ERROR_UNKNOWN, CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_OUT_OF_MEMORY}) {
        dev_get_fault.script.set_error(non_dead, /*max_failures=*/1);
        auto const res = cache.bind(0);
        EXPECT_EQ(res.rc, non_dead);
        EXPECT_FALSE(res.target_context_dead);
      }
      for (CUresult const dead : {CUDA_ERROR_DEINITIALIZED, CUDA_ERROR_INVALID_DEVICE}) {
        dev_get_fault.script.set_error(dead, /*max_failures=*/1);
        auto const res = cache.bind(0);
        EXPECT_EQ(res.rc, dead);
        EXPECT_TRUE(res.target_context_dead);
      }
      dev_get_fault.script.clear();
    }
  });
  worker.join();

  // 4. Regression: `slot_1` is live `COPYING` on device 1 while switching to device 0 (and back to
  //    device 1 during polling) uses single-call `CtxSetCurrent` (zero `CtxPopCurrent` calls).
  //    `DevicePrimaryCtxRelease` stays 0 until `reactor.shutdown()` and `slot_1` completes cleanly
  //    with exact host + device bytes.
  {
    constexpr std::size_t bytes = 64UL << 10;
    PatternFile const file{bytes};
    auto const local_file = kd::LocalFile::open_read(file.path(), true);

    kvikio::test::ScopedNonPrimaryContext const gpu_0_ctx{0};
    ASSERT_TRUE(gpu_0_ctx.active);
    ASSERT_NE(gpu_0_ctx.ctx, primary_ctx.ctx);
    ScopedStream stream0;
    ScopedDeviceBuffer const dev0{bytes};
    fill_device_sync(dev0.data(), 0xAA, bytes);

    ScopedPrimaryContext const restore_gpu_1{0};
    ASSERT_TRUE(restore_gpu_1.active);
    ScopedStream stream1;
    ScopedDeviceBuffer const dev1{bytes};
    std::vector<std::uint8_t> host1(bytes, 0xEE);
    fill_device_sync(dev1.data(), 0xBB, bytes);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{2 * bytes, bytes}, 1);

    kvikio::test::ScopedDeviceGetFault dev_get_fault;
    kvikio::test::ScopedDevicePrimaryCtxRetainFault retain_fault;
    kvikio::test::ScopedDevicePrimaryCtxReleaseFault ctx_release_obs;
    kvikio::test::ScopedCtxPopCurrentFault ctx_pop_obs;
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_obs;
    kvikio::test::ScopedEventQueryFault ev_query_obs;

    // Ordinal 0 -> gpu_0_ctx (distinct real context); ordinal 1 -> physical GPU 0 primary ctx.
    dev_get_fault.remap_from.store(1, std::memory_order_release);
    dev_get_fault.remap_to.store(0, std::memory_order_relaxed);
    retain_fault.override_ctx.store(reinterpret_cast<std::uintptr_t>(gpu_0_ctx.ctx),
                                    std::memory_order_relaxed);
    retain_fault.override_ordinal.store(0, std::memory_order_release);

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p1new1-set"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, host1.data(), {}, dev1.data(), 41}}};
    std::array<kx::ReadSlice, 1> const sl0{{{{0, bytes}, nullptr, {}, dev0.data(), 42}}};
    StreamGate gate1;
    DirectReactorRun run1;
    DirectReactorRun run0;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_obs.script.clear();
      ev_query_obs.script.clear();
      gate1.release();
      reactor.shutdown();
    });

    gate1.enqueue_on(stream1.stream);
    ASSERT_TRUE(gate1.wait_entered());
    run1.submit(reactor, *local_file, sl1, stream1.stream, /*device_id=*/1);

    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_obs.script.completed_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_obs.script.completed_calls.load(std::memory_order_acquire), 1U);
    EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 0U);

    run0.submit(reactor, *local_file, sl0, stream0.stream, /*device_id=*/0);
    ASSERT_TRUE(run0.wait(std::chrono::seconds{10}));
    EXPECT_FALSE(run0.stopped);
    EXPECT_EQ(run0.error, nullptr);
    EXPECT_EQ(ctx_pop_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_FALSE(run1.wait(std::chrono::milliseconds{40}));

    gate1.release();
    ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
    EXPECT_FALSE(run1.stopped);
    EXPECT_EQ(run1.error, nullptr);
    EXPECT_EQ(run1.ready_log.size(), 2U);
    EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_TRUE(holds_pattern(host1.data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev1.data(), bytes).data(), 0, bytes));
    {
      auto& cuda = kvikio::cudaAPI::instance();
      ASSERT_EQ(cuda.CtxPushCurrent(gpu_0_ctx.ctx), CUDA_SUCCESS);
      kvikio::detail::ScopeExit pop_gpu0([&]() noexcept {
        CUcontext popped{nullptr};
        (void)cuda.CtxPopCurrent(&popped);
      });
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev0.data(), bytes).data(), 0, bytes));
    }

    reactor.shutdown();
    EXPECT_EQ(ctx_release_obs.script.total_calls.load(std::memory_order_acquire), 2U);
  }
}

TEST_F(IoUringGpuReactorTest, wave_d_p1_1_rebind_911_recoverable_drains_and_poisoned_terminates)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr auto kExternalDevice = static_cast<CUresult>(911);
  constexpr std::size_t bytes    = 64UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // A. Recoverable persistent rebind 911 (P1-1): EventQuery -> 201 detaches worker binding, then
  //    CtxSetCurrent(primary_ctx) persistently returns 911 with `run_real_first=true` (switch
  //    actually happened and `CtxGetCurrent` confirms `primary_ctx` is current).
  //    `bind_slot_context` verifies `CtxGetCurrent == target_ctx`, runs `EventCreate` probe ON
  //    `primary_ctx` (0 null-ctx calls), restores bound state, and resumes polling `EventQuery`.
  //    Staging stays held while gated; after opening gate, BOTH reads complete cleanly and
  //    `reactor.shutdown()` exits promptly WITHOUT ever clearing `ctx_set_fault`!
  {
    ScopedStream stream1;
    ScopedStream stream2;
    std::vector<std::uint8_t> host1(bytes, 0xEE);
    ScopedDeviceBuffer const d1{bytes};
    ScopedDeviceBuffer const d2{bytes};
    fill_device_sync(d1.data(), 0xAA, bytes);
    fill_device_sync(d2.data(), 0xBB, bytes);

    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedCtxPushCurrentFault ctx_push_obs;
    kvikio::test::ScopedEventCreateFault ev_create_obs;
    kvikio::test::ScopedEventQueryFault ev_query_fault;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-wd-r911-ok"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, host1.data(), {}, d1.data(), 31}}};
    std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, nullptr, {}, d2.data(), 32}}};
    StreamGate gate;
    DirectReactorRun run1;
    DirectReactorRun run2;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.script.clear();
      ev_query_fault.script.clear();
      ev_create_obs.script.clear();
      gate.release();
      reactor.shutdown();
    });

    gate.enqueue_on(stream1.stream);
    ASSERT_TRUE(gate.wait_entered());
    run1.submit(reactor, *local_file, sl1, stream1.stream, /*device_id=*/0);

    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.completed_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_fault.script.completed_calls.load(std::memory_order_acquire), 1U);

    auto const ev_create_success_before =
      ev_create_obs.success_calls.load(std::memory_order_acquire);
    ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
    ctx_set_fault.script.set_error(kExternalDevice,
                                   /*max_failures=*/-1,
                                   /*on_call=*/0,
                                   /*run_real_first=*/true);
    ev_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    auto const wait_rebind = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (
      (ctx_set_fault.script.injected_calls.load(std::memory_order_acquire) == 0 ||
       ev_create_obs.success_calls.load(std::memory_order_acquire) <= ev_create_success_before) &&
      std::chrono::steady_clock::now() < wait_rebind) {
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
    }
    ASSERT_GE(ctx_set_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
    ASSERT_GT(ev_create_obs.success_calls.load(std::memory_order_acquire),
              ev_create_success_before);
    EXPECT_EQ(ctx_push_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ev_create_obs.null_ctx_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ev_create_obs.last_success_ctx.load(std::memory_order_acquire),
              reinterpret_cast<std::uintptr_t>(primary_ctx.ctx));
    EXPECT_EQ(ev_create_obs.last_success_device.load(std::memory_order_acquire),
              static_cast<int>(primary_ctx.device));
    EXPECT_EQ(ev_create_obs.last_rc.load(std::memory_order_acquire),
              static_cast<int>(CUDA_SUCCESS));

    // Confirm EventQuery keeps polling while persistent 911 fault remains armed.
    auto const queries_after = ev_query_fault.script.total_calls.load(std::memory_order_acquire);
    auto const wait_repoll   = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.total_calls.load(std::memory_order_acquire) <= queries_after + 1 &&
           std::chrono::steady_clock::now() < wait_repoll) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    EXPECT_GT(ev_query_fault.script.total_calls.load(std::memory_order_acquire), queries_after);

    run2.submit(reactor, *local_file, sl2, stream2.stream, /*device_id=*/0);
    EXPECT_FALSE(run1.wait(std::chrono::milliseconds{60}));
    EXPECT_FALSE(run2.wait(std::chrono::milliseconds{60}));
    {
      std::lock_guard lock(run1.mutex);
      EXPECT_TRUE(run1.ready_log.empty());
    }

    // Release gate WITHOUT clearing `ctx_set_fault`: both reads complete and shutdown is bounded!
    gate.release();
    ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
    ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
    EXPECT_FALSE(run1.stopped);
    EXPECT_EQ(run1.error, nullptr);
    EXPECT_FALSE(run2.stopped);
    EXPECT_EQ(run2.error, nullptr);
    EXPECT_EQ(run1.ready_log.size(), 2U);
    EXPECT_TRUE(holds_pattern(host1.data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), bytes).data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d2.data(), bytes).data(), 0, bytes));

    auto const shutdown_begin = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
  }

  // B1. Fatal/poisoned rebind 911: CtxSetCurrent establishes `target_ctx` (`run_real_first=true`)
  //     and returns 911, then EventCreate ON verified `target_ctx` returns 911 confirming context
  //     poisoning -> terminates promptly with exact CudaError(911) and bounded reactor.shutdown().
  {
    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{bytes};

    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedEventCreateFault ev_create_fault;
    kvikio::test::ScopedEventQueryFault ev_query_fault;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-wd-r911-b1"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 33}}};
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_create_fault.script.clear();
      ctx_set_fault.script.clear();
      ev_query_fault.script.clear();
      reactor.shutdown();
      (void)cuda.StreamSynchronize(stream.stream);
    });

    // Ensure the worker reaches EventQuery before invalidating and injecting rebind 911.
    StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    kvikio::detail::ScopeExit release_gate([&]() noexcept { gate.release(); });

    run.submit(reactor, *local_file, slices, stream.stream, /*device_id=*/0);
    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.completed_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_fault.script.completed_calls.load(std::memory_order_acquire), 1U);

    ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
    ctx_set_fault.script.set_error(kExternalDevice,
                                   /*max_failures=*/-1,
                                   /*on_call=*/0,
                                   /*run_real_first=*/true);
    ev_create_fault.script.set_error(kExternalDevice);
    ev_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_FALSE(run.stopped);
    EXPECT_EQ(extract_cuda_error(run.error), kExternalDevice);
    EXPECT_GE(ctx_set_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
    EXPECT_GE(ev_create_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
    EXPECT_EQ(ev_create_fault.null_ctx_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ev_create_fault.last_ctx.load(std::memory_order_acquire),
              reinterpret_cast<std::uintptr_t>(primary_ctx.ctx));

    gate.release();
    auto const shutdown_begin = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
  }

  // B2. Transient/unconfirmed rebind 911 (P0-1): CtxSetCurrent returns 911 once WITHOUT switching
  //     (`run_real_first=false`) while the stream gate is closed -> `CtxGetCurrent != target_ctx`,
  //     so no `EventCreate` probe runs and the reactor MUST NOT declare context dead or release
  //     staging early. Verify 0 ready, 0 completion, second staged read blocked while gated; after
  //     opening gate, both reads complete ONCE with exact bytes.
  {
    ScopedStream stream1;
    ScopedStream stream2;
    std::vector<std::uint8_t> host_b1(bytes, 0xEE);
    ScopedDeviceBuffer const dev_b1{bytes};
    ScopedDeviceBuffer const dev_b2{bytes};
    fill_device_sync(dev_b1.data(), 0xAA, bytes);
    fill_device_sync(dev_b2.data(), 0xBB, bytes);

    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedEventCreateFault ev_create_obs;
    kvikio::test::ScopedEventQueryFault ev_query_fault;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-wd-r911-b2"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, host_b1.data(), {}, dev_b1.data(), 34}}};
    std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, nullptr, {}, dev_b2.data(), 38}}};
    DirectReactorRun run1;
    DirectReactorRun run2;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ctx_set_fault.script.clear();
      ev_query_fault.script.clear();
      ev_create_obs.script.clear();
      reactor.shutdown();
      (void)cuda.StreamSynchronize(stream1.stream);
      (void)cuda.StreamSynchronize(stream2.stream);
    });

    StreamGate gate;
    gate.enqueue_on(stream1.stream);
    ASSERT_TRUE(gate.wait_entered());
    kvikio::detail::ScopeExit release_gate([&]() noexcept { gate.release(); });

    run1.submit(reactor, *local_file, sl1, stream1.stream, /*device_id=*/0);
    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.completed_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_fault.script.completed_calls.load(std::memory_order_acquire), 1U);

    auto const ev_create_before =
      ev_create_obs.script.completed_calls.load(std::memory_order_acquire);
    ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
    ctx_set_fault.script.set_error(kExternalDevice, /*max_failures=*/1);
    ev_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    auto const wait_faults = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ctx_set_fault.script.injected_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_faults) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_EQ(ctx_set_fault.script.injected_calls.load(std::memory_order_acquire), 1U);

    // Wait for at least one subsequent poll after the transient set fault cleared.
    auto const queries_after = ev_query_fault.script.total_calls.load(std::memory_order_acquire);
    auto const wait_repoll   = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.total_calls.load(std::memory_order_acquire) <= queries_after + 1 &&
           std::chrono::steady_clock::now() < wait_repoll) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    EXPECT_EQ(ev_create_obs.script.completed_calls.load(std::memory_order_acquire),
              ev_create_before);
    EXPECT_EQ(ev_create_obs.null_ctx_calls.load(std::memory_order_acquire), 0U);

    // Before opening gate: zero ready notifications, zero completion, sole staging block held.
    run2.submit(reactor, *local_file, sl2, stream2.stream, /*device_id=*/0);
    EXPECT_FALSE(run1.wait(std::chrono::milliseconds{60}));
    EXPECT_FALSE(run2.wait(std::chrono::milliseconds{60}));
    {
      std::lock_guard lock(run1.mutex);
      EXPECT_TRUE(run1.ready_log.empty());
    }

    gate.release();
    ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
    ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
    EXPECT_FALSE(run1.stopped);
    EXPECT_EQ(run1.error, nullptr);
    EXPECT_FALSE(run2.stopped);
    EXPECT_EQ(run2.error, nullptr);
    EXPECT_EQ(run1.ready_log.size(), 2U);
    EXPECT_TRUE(holds_pattern(host_b1.data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_b1.data(), bytes).data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_b2.data(), bytes).data(), 0, bytes));

    auto const shutdown_begin = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
  }

  // C. Cross-device P0-1 regression: GPU A (ordinal 0, distinct non-primary context) is poisoned
  //    and left current on the worker thread while GPU B (ordinal 1, primary context) holds the
  //    sole staging block on a gated H2D. The first `CtxSetCurrent(ctxB)` fails with `709`
  //    (`CUDA_ERROR_CONTEXT_IS_DESTROYED`, or `911`) WITHOUT switching (`run_real_first=false`,
  //    leaving GPU A current). Single-call `bind_slot_context` MUST fail closed (never probe A,
  //    never declare B dead, zero `CtxPopCurrent` calls), resume polling B on the next tick, keep
  //    B's sole staging block held while gated, and complete both B reads ONCE with exact bytes.
  for (CUresult const switch_err : {CUDA_ERROR_CONTEXT_IS_DESTROYED, kExternalDevice}) {
    SCOPED_TRACE(static_cast<int>(switch_err));
    kvikio::test::ScopedNonPrimaryContext const gpu_a_ctx{0};
    ASSERT_TRUE(gpu_a_ctx.active);
    ASSERT_NE(gpu_a_ctx.ctx, primary_ctx.ctx);
    ScopedStream stream_a;
    ScopedDeviceBuffer const dev_a{bytes};

    ScopedPrimaryContext const restore_gpu_b{0};
    ASSERT_TRUE(restore_gpu_b.active);
    ScopedStream stream_b1;
    ScopedStream stream_b2;
    std::vector<std::uint8_t> host_b1(bytes, 0xEE);
    ScopedDeviceBuffer const dev_b1{bytes};
    ScopedDeviceBuffer const dev_b2{bytes};
    ScopedPinnedBuffer pinned_a{bytes, 0xDD};
    fill_device_sync(dev_b1.data(), 0xAA, bytes);
    fill_device_sync(dev_b2.data(), 0xBB, bytes);

    kvikio::test::ScopedDeviceGetFault dev_get_fault;
    kvikio::test::ScopedDevicePrimaryCtxRetainFault retain_fault;
    kvikio::test::ScopedCtxPopCurrentFault ctx_pop_obs;
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedEventCreateFault ev_create_fault;
    kvikio::test::ScopedEventQueryFault ev_query_fault;

    // Ordinal 0 -> GPU A's non-primary context; ordinal 1 -> GPU B's primary context.
    dev_get_fault.remap_from.store(1, std::memory_order_release);
    dev_get_fault.remap_to.store(0, std::memory_order_relaxed);
    retain_fault.override_ctx.store(reinterpret_cast<std::uintptr_t>(gpu_a_ctx.ctx),
                                    std::memory_order_relaxed);
    retain_fault.override_ordinal.store(0, std::memory_order_release);

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-wd-p01-xdev"};
    reactor.start();
    // Reset after HostStagingPool allocation on the test thread so `ctx_pop_obs` observes only
    // worker-thread calls during cross-device polling.
    ctx_pop_obs.script.reset_counters();

    std::array<kx::ReadSlice, 1> const sl_b1{{{{0, bytes}, host_b1.data(), {}, dev_b1.data(), 35}}};
    std::array<kx::ReadSlice, 1> const sl_b2{{{{0, bytes}, nullptr, {}, dev_b2.data(), 36}}};
    std::array<kx::ReadSlice, 1> const sl_a{{{{0, bytes}, pinned_a.data(), {}, dev_a.data(), 37}}};
    StreamGate gate_b;
    DirectReactorRun run_b1;
    DirectReactorRun run_b2;
    DirectReactorRun run_a;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_create_fault.script.clear();
      ctx_set_fault.script.clear();
      ctx_set_fault.null_script.clear();
      ev_query_fault.script.clear();
      gate_b.release();
      reactor.shutdown();
    });

    gate_b.enqueue_on(stream_b1.stream);
    ASSERT_TRUE(gate_b.wait_entered());
    run_b1.submit(reactor, *local_file, sl_b1, stream_b1.stream, /*device_id=*/1);

    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.completed_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_fault.script.completed_calls.load(std::memory_order_acquire), 1U);

    // Poison GPU A (`gpu_a_ctx.ctx`) and inject 1x non-switching `switch_err` (709 or 911) on
    // `CtxSetCurrent(ctxB)` while GPU A remains current on the worker thread.
    ctx_set_fault.script.set_target_handle(primary_ctx.ctx);
    ctx_set_fault.script.set_error(switch_err, /*max_failures=*/1);
    ev_create_fault.script.set_target_handle(gpu_a_ctx.ctx);
    ev_create_fault.script.set_error(kExternalDevice);

    // Submit GPU A pinned dual-target read (bypasses staging) to bind GPU A on the worker thread.
    run_a.submit(reactor, *local_file, sl_a, stream_a.stream, /*device_id=*/0);
    ASSERT_TRUE(run_a.wait(std::chrono::seconds{5}));
    EXPECT_FALSE(run_a.stopped);
    EXPECT_EQ(extract_cuda_error(run_a.error), kExternalDevice);
    auto const gpu_a_event_create_hits =
      ev_create_fault.script.injected_calls.load(std::memory_order_acquire);
    ASSERT_EQ(gpu_a_event_create_hits, 1U);

    // Wait until GPU B hits the 1x `CtxSetCurrent(ctxB)` failure AND resumes polling EventQuery.
    auto const wait_hit = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ctx_set_fault.script.injected_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_hit) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_EQ(ctx_set_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
    auto const queries_after = ev_query_fault.script.total_calls.load(std::memory_order_acquire);
    auto const wait_repoll   = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.total_calls.load(std::memory_order_acquire) <= queries_after + 1 &&
           std::chrono::steady_clock::now() < wait_repoll) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    EXPECT_GT(ev_query_fault.script.total_calls.load(std::memory_order_acquire), queries_after);

    // GPU A must NEVER have been probed while trying to bind GPU B, and 0 CtxPopCurrent calls.
    EXPECT_EQ(ev_create_fault.script.injected_calls.load(std::memory_order_acquire),
              gpu_a_event_create_hits);
    EXPECT_EQ(ev_create_fault.null_ctx_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ctx_pop_obs.script.total_calls.load(std::memory_order_acquire), 0U);

    // GPU B's live DMA staging must remain HELD (0 ready, 0 completion, sole block unacquirable).
    run_b2.submit(reactor, *local_file, sl_b2, stream_b2.stream, /*device_id=*/1);
    EXPECT_FALSE(run_b1.wait(std::chrono::milliseconds{60}));
    EXPECT_FALSE(run_b2.wait(std::chrono::milliseconds{60}));
    {
      std::lock_guard lock(run_b1.mutex);
      EXPECT_TRUE(run_b1.ready_log.empty());
    }

    // Clear faults, release gate, and verify BOTH GPU B reads complete ONCE with exact bytes.
    ev_create_fault.script.clear();
    ctx_set_fault.script.clear();
    gate_b.release();

    ASSERT_TRUE(run_b1.wait(std::chrono::seconds{10}));
    ASSERT_TRUE(run_b2.wait(std::chrono::seconds{10}));
    EXPECT_FALSE(run_b1.stopped);
    EXPECT_EQ(run_b1.error, nullptr);
    EXPECT_FALSE(run_b2.stopped);
    EXPECT_EQ(run_b2.error, nullptr);
    EXPECT_EQ(run_b1.ready_log.size(), 2U);
    EXPECT_EQ(run_b2.ready_log.size(), 1U);
    EXPECT_TRUE(holds_pattern(host_b1.data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_b1.data(), bytes).data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_b2.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest,
       p0_6_inline_user_callback_switching_context_never_breaks_legacy_stream_drain)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // Create an idle non-primary context B on the same GPU 0, then restore primary A as current on
  // the test thread so the StreamGate blocks primary A's CU_STREAM_LEGACY.
  kvikio::test::ScopedNonPrimaryContext const idle_ctx_b{0};
  ASSERT_TRUE(idle_ctx_b.active);
  ASSERT_NE(idle_ctx_b.ctx, primary_ctx.ctx);
  ScopedPrimaryContext const active_primary{0};
  ASSERT_TRUE(active_primary.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  std::vector<std::uint8_t> host1(bytes, 0xCC);
  std::vector<std::uint8_t> host2(bytes, 0xDD);
  ScopedDeviceBuffer const dev1{bytes};
  ScopedDeviceBuffer const dev3{bytes};
  ScopedStream stream3;
  fill_device_sync(dev1.data(), 0xAA, bytes);
  fill_device_sync(dev3.data(), 0xBB, bytes);

  kvikio::test::ScopedEventRecordFault ev_record_fault;
  kvikio::test::ScopedStreamQueryFault st_query_obs;

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-p06-ctx"};
  reactor.start();

  // Request 1: dual-target read on primary A's CU_STREAM_LEGACY; EventRecord fails once with OOM
  // so Request 1 drains via `cuStreamQuery(CU_STREAM_LEGACY)` on primary A.
  ev_record_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);

  std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, host1.data(), {}, dev1.data(), 101}}};
  std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, host2.data(), {}, nullptr, 102}}};
  std::array<kx::ReadSlice, 1> const sl3{{{{0, bytes}, nullptr, {}, dev3.data(), 103}}};

  StreamGate gate_a;
  DirectReactorRun run1;
  DirectReactorRun run2;
  DirectReactorRun run3;
  std::atomic<bool> callback_switched{false};
  run2.on_ready_hook =
    [&cuda, ctx_b = idle_ctx_b.ctx, &callback_switched](std::span<kx::ReadyChunk const>) noexcept {
      if (cuda.CtxSetCurrent(ctx_b) == CUDA_SUCCESS) {
        CUcontext cur{nullptr};
        if (cuda.CtxGetCurrent(&cur) == CUDA_SUCCESS && cur == ctx_b) {
          callback_switched.store(true, std::memory_order_release);
        }
      }
    };

  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    ev_record_fault.script.clear();
    st_query_obs.script.clear();
    gate_a.release();
    reactor.shutdown();
    (void)cuda.StreamSynchronize(CU_STREAM_LEGACY);
    (void)cuda.StreamSynchronize(stream3.stream);
  });

  gate_a.enqueue_on(CU_STREAM_LEGACY);
  ASSERT_TRUE(gate_a.wait_entered());
  run1.submit(reactor, *local_file, sl1, CU_STREAM_LEGACY, /*device_id=*/0);

  // Wait until Request 1 has hit EventRecord -> OOM and is actively polling StreamQuery(LEGACY).
  auto const wait_drain = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while ((ev_record_fault.script.injected_calls.load(std::memory_order_acquire) == 0 ||
          st_query_obs.script.total_calls.load(std::memory_order_acquire) == 0) &&
         std::chrono::steady_clock::now() < wait_drain) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_EQ(ev_record_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
  ASSERT_GE(st_query_obs.script.total_calls.load(std::memory_order_acquire), 1U);

  // Request 2: HOST-only read on the SAME worker whose inline callback switches the worker's
  // current CUDA context to idle non-primary context B!
  run2.submit(reactor, *local_file, sl2, nullptr, /*device_id=*/-1);
  ASSERT_TRUE(run2.wait(std::chrono::seconds{5}));
  EXPECT_EQ(run2.error, nullptr);
  ASSERT_TRUE(callback_switched.load(std::memory_order_acquire));

  // Wait for multiple StreamQuery polls AFTER the callback switched context to B. Without context
  // verification/restoration, `cuStreamQuery(CU_STREAM_LEGACY)` would query idle B's legacy stream,
  // see CUDA_SUCCESS, and prematurely release Request 1's staging while A's DMA is still gated!
  auto const polls_after_cb = st_query_obs.script.total_calls.load(std::memory_order_acquire);
  auto const wait_repoll    = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (st_query_obs.script.total_calls.load(std::memory_order_acquire) < polls_after_cb + 3U &&
         std::chrono::steady_clock::now() < wait_repoll) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_GE(st_query_obs.script.total_calls.load(std::memory_order_acquire), polls_after_cb + 3U);

  // Request 3 (staged) must stay blocked on the sole staging block and Request 1 must remain
  // unsettled with zero ready callbacks while primary A's legacy stream is still gated.
  run3.submit(reactor, *local_file, sl3, stream3.stream, /*device_id=*/0);
  EXPECT_FALSE(run1.wait(std::chrono::milliseconds{60}));
  EXPECT_FALSE(run3.wait(std::chrono::milliseconds{60}));
  {
    std::lock_guard lock(run1.mutex);
    EXPECT_TRUE(run1.ready_log.empty());
  }

  // Open primary A's gate: Request 1 drains on A, publishes HOST (not DEVICE), delivers original
  // OOM error once; Request 3 then acquires staging and succeeds with exact bytes.
  gate_a.release();
  ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
  ASSERT_TRUE(run3.wait(std::chrono::seconds{10}));
  EXPECT_FALSE(run1.stopped);
  EXPECT_EQ(extract_cuda_error(run1.error), CUDA_ERROR_OUT_OF_MEMORY);
  EXPECT_EQ(run1.ready_log.size(), 1U);
  EXPECT_EQ(run1.ready_log[0].memory_kind, kx::MemoryKind::HOST);
  EXPECT_TRUE(holds_pattern(host1.data(), 0, bytes));
  EXPECT_FALSE(run3.stopped);
  EXPECT_EQ(run3.error, nullptr);
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev3.data(), bytes).data(), 0, bytes));
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest,
       p1_9_non_primary_named_stream_read_and_post_completion_context_destruction)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);

  // P1-14: declare observation hooks BEFORE `reactor` / `stop_reactor` so `reactor.shutdown()`
  // ALWAYS joins the worker thread before any hook tears down on every exit path.
  kvikio::test::ScopedEventCreateFault ev_create_obs;
  kvikio::test::ScopedEventDestroyObserver ev_destroy_obs;
  kvikio::test::ScopedCtxPushCurrentFault ctx_push_obs;
  kvikio::test::ScopedCtxSetCurrentFault ctx_set_obs;

  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-p19-np"};
  reactor.start();
  kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

  std::uintptr_t destroyed_np_ctx = 0;

  // 1. Run a gated dual-target read on a named stream belonging to a non-primary context `np`.
  {
    kvikio::test::ScopedNonPrimaryContext const np_ctx{0};
    ASSERT_TRUE(np_ctx.active);
    ASSERT_NE(np_ctx.ctx, primary_ctx.ctx);
    destroyed_np_ctx = reinterpret_cast<std::uintptr_t>(np_ctx.ctx);

    ScopedStream stream_np;
    ScopedDeviceBuffer const dev_np{bytes};
    std::vector<std::uint8_t> host_np(bytes, 0xCC);
    fill_device_sync(dev_np.data(), 0xAA, bytes);

    ev_create_obs.watch_ctx.store(destroyed_np_ctx, std::memory_order_release);
    ev_destroy_obs.watch_ctx.store(destroyed_np_ctx, std::memory_order_release);

    std::array<kx::ReadSlice, 1> const sl_np{{{{0, bytes}, host_np.data(), {}, dev_np.data(), 91}}};
    StreamGate gate_np;
    DirectReactorRun run_np;
    bool np_settled = false;
    // P1-14: fail-safe guard runs FIRST on inner scope exit — if any wait/assertion aborts before
    // `np_settled` is set, release the gate and wait for `reactor.shutdown()` BEFORE `run_np`,
    // `sl_np`, buffers, stream, `np_ctx`, or observation hooks are destroyed.
    kvikio::detail::ScopeExit fail_safe_np([&]() noexcept {
      gate_np.release();
      if (!np_settled) { reactor.shutdown(); }
    });

    gate_np.enqueue_on(stream_np.stream);
    ASSERT_TRUE(gate_np.wait_entered());
    run_np.submit(reactor, *local_file, sl_np, stream_np.stream, /*device_id=*/0);

    // Wait until worker created the owned completion event inside `np_ctx`.
    auto const wait_ev = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_create_obs.watch_ctx_hits.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_ev) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_EQ(ev_create_obs.watch_ctx_hits.load(std::memory_order_acquire), 1U);
    EXPECT_FALSE(run_np.wait(std::chrono::milliseconds{40}));

    gate_np.release();
    ASSERT_TRUE(run_np.wait(std::chrono::seconds{10}));
    np_settled = true;
    EXPECT_FALSE(run_np.stopped);
    EXPECT_EQ(run_np.error, nullptr);
    EXPECT_EQ(run_np.ready_log.size(), 2U);
    // Owned non-primary event must have been destroyed inside `np_ctx` BEFORE completion!
    EXPECT_EQ(ev_destroy_obs.watch_ctx_hits.load(std::memory_order_acquire), 1U);
    EXPECT_TRUE(holds_pattern(host_np.data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_np.data(), bytes).data(), 0, bytes));
    ASSERT_EQ(cuda.StreamSynchronize(stream_np.stream), CUDA_SUCCESS);
  }  // stream_np, dev_np, AND np_ctx are ALL DESTROYED here while `reactor` stays alive!

  // 2. Arm watches on destroyed `np_ctx`, run a primary-context read on the SAME worker, and shut
  //    down the reactor -> ZERO driver calls may ever touch destroyed `np_ctx`.
  ctx_push_obs.watch_hits.store(0, std::memory_order_relaxed);
  ctx_set_obs.watch_hits.store(0, std::memory_order_relaxed);
  ev_create_obs.watch_ctx_hits.store(0, std::memory_order_relaxed);
  ev_destroy_obs.watch_ctx_hits.store(0, std::memory_order_relaxed);
  ctx_push_obs.watch_ctx.store(destroyed_np_ctx, std::memory_order_release);
  ctx_set_obs.watch_ctx.store(destroyed_np_ctx, std::memory_order_release);
  ev_create_obs.watch_ctx.store(destroyed_np_ctx, std::memory_order_release);
  ev_destroy_obs.watch_ctx.store(destroyed_np_ctx, std::memory_order_release);

  {
    ScopedStream stream_prim;
    ScopedDeviceBuffer const dev_prim{bytes};
    fill_device_sync(dev_prim.data(), 0xBB, bytes);
    std::array<kx::ReadSlice, 1> const sl_prim{{{{0, bytes}, nullptr, {}, dev_prim.data(), 92}}};
    DirectReactorRun run_prim;
    bool prim_settled = false;
    kvikio::detail::ScopeExit fail_safe_prim([&]() noexcept {
      if (!prim_settled) { reactor.shutdown(); }
    });
    run_prim.submit(reactor, *local_file, sl_prim, stream_prim.stream, /*device_id=*/0);
    ASSERT_TRUE(run_prim.wait(std::chrono::seconds{10}));
    prim_settled = true;
    EXPECT_FALSE(run_prim.stopped);
    EXPECT_EQ(run_prim.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_prim.data(), bytes).data(), 0, bytes));
    ASSERT_EQ(cuda.StreamSynchronize(stream_prim.stream), CUDA_SUCCESS);
  }

  reactor.shutdown();
  EXPECT_EQ(ctx_push_obs.watch_hits.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ctx_set_obs.watch_hits.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ev_create_obs.watch_ctx_hits.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ev_destroy_obs.watch_ctx_hits.load(std::memory_order_acquire), 0U);
}

TEST_F(IoUringGpuReactorTest,
       p1_1_device_get_911_drains_cleanly_and_bound_probe_deinitialized_terminates)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr auto kExternalDevice = static_cast<CUresult>(911);
  constexpr std::size_t bytes    = 32UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // A. Persistent `cuDeviceGet -> 911` during COPYING poll + 1x EventQuery -> 201 rebind:
  //    polling binds `slot.copy_ctx` directly without calling `cuDeviceGet`, holds staging while
  //    gated, and completes cleanly + shuts down promptly WITHOUT ever clearing the DeviceGet
  //    fault.
  {
    ScopedStream stream1;
    ScopedStream stream2;
    ScopedDeviceBuffer const dev1{bytes};
    ScopedDeviceBuffer const dev2{bytes};
    fill_device_sync(dev1.data(), 0xAA, bytes);
    fill_device_sync(dev2.data(), 0xBB, bytes);

    kvikio::test::ScopedDeviceGetFault dev_get_fault;
    kvikio::test::ScopedEventQueryFault ev_query_fault;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p11-devget"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl1{{{{0, bytes}, nullptr, {}, dev1.data(), 111}}};
    std::array<kx::ReadSlice, 1> const sl2{{{{0, bytes}, nullptr, {}, dev2.data(), 112}}};
    StreamGate gate;
    DirectReactorRun run1;
    DirectReactorRun run2;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      dev_get_fault.script.clear();
      ev_query_fault.script.clear();
      gate.release();
      reactor.shutdown();
      (void)cuda.StreamSynchronize(stream1.stream);
      (void)cuda.StreamSynchronize(stream2.stream);
    });

    gate.enqueue_on(stream1.stream);
    ASSERT_TRUE(gate.wait_entered());
    run1.submit(reactor, *local_file, sl1, stream1.stream, /*device_id=*/0);

    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.completed_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_fault.script.completed_calls.load(std::memory_order_acquire), 1U);

    // Arm persistent `cuDeviceGet -> 911` (never cleared until after shutdown!) + 1x EventQuery
    // 201.
    dev_get_fault.script.set_error(kExternalDevice);
    ev_query_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    auto const wait_rebind = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.injected_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_rebind) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_EQ(ev_query_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
    EXPECT_EQ(dev_get_fault.script.injected_calls.load(std::memory_order_acquire), 0U);

    // Staging remains held while gated (run2 cannot acquire sole staging block).
    run2.submit(reactor, *local_file, sl2, stream2.stream, /*device_id=*/0);
    EXPECT_FALSE(run1.wait(std::chrono::milliseconds{60}));
    EXPECT_FALSE(run2.wait(std::chrono::milliseconds{60}));

    // Release gate WITHOUT clearing `dev_get_fault`: both reads complete and shutdown is bounded!
    gate.release();
    ASSERT_TRUE(run1.wait(std::chrono::seconds{10}));
    ASSERT_TRUE(run2.wait(std::chrono::seconds{10}));
    EXPECT_EQ(run1.error, nullptr);
    EXPECT_EQ(run2.error, nullptr);
    EXPECT_EQ(dev_get_fault.script.injected_calls.load(std::memory_order_acquire), 0U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev1.data(), bytes).data(), 0, bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev2.data(), bytes).data(), 0, bytes));

    auto const shutdown_begin = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
  }

  // B. Bound-path driver-global terminal error: while bound to `slot.copy_ctx`, EventQuery &
  //    StreamQuery return 911 and the `cuEventCreate` probe hits `CUDA_ERROR_DEINITIALIZED` ->
  //    terminates promptly with exact `CudaError(CUDA_ERROR_DEINITIALIZED)` and bounded shutdown.
  {
    ScopedStream stream;
    ScopedDeviceBuffer const dev_buf{bytes};

    kvikio::test::ScopedEventQueryFault ev_query_fault;
    kvikio::test::ScopedStreamQueryFault st_query_fault;
    kvikio::test::ScopedEventCreateFault ev_create_fault;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p11-deinit"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, dev_buf.data(), 113}}};
    StreamGate gate;
    DirectReactorRun run;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      ev_create_fault.script.clear();
      st_query_fault.script.clear();
      ev_query_fault.script.clear();
      gate.release();
      reactor.shutdown();
      (void)cuda.StreamSynchronize(stream.stream);
    });

    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    run.submit(reactor, *local_file, slices, stream.stream, /*device_id=*/0);

    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_fault.script.completed_calls.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_fault.script.completed_calls.load(std::memory_order_acquire), 1U);

    ev_query_fault.script.set_error(kExternalDevice);
    st_query_fault.script.set_error(kExternalDevice);
    ev_create_fault.script.set_error(CUDA_ERROR_DEINITIALIZED);

    ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
    EXPECT_FALSE(run.stopped);
    EXPECT_EQ(extract_cuda_error(run.error), CUDA_ERROR_DEINITIALIZED);

    ev_create_fault.script.clear();
    st_query_fault.script.clear();
    ev_query_fault.script.clear();
    gate.release();
    auto const shutdown_begin = std::chrono::steady_clock::now();
    reactor.shutdown();
    EXPECT_LT(std::chrono::steady_clock::now() - shutdown_begin, std::chrono::seconds{5});
  }
}

namespace {

// Mock 33 distinct device ordinals (0..32) with distinct CUdevice and CUcontext handles while
// delegating real GPU execution + balanced primary-ctx refcounts to physical GPU 0.
struct Mock33Devices {
  static constexpr std::size_t kNumDevices = 33;
  static constexpr int kSynthDevBase       = 1000;
  static constexpr std::uintptr_t kCtxBase = 0x100000U;

  CUdevice real_dev0{0};
  CUcontext real_primary_ctx{nullptr};
  CUstream primary_path_stream{nullptr};
  decltype(cuDeviceGet)* orig_dev_get{nullptr};
  decltype(cuDevicePrimaryCtxRetain)* orig_retain{nullptr};
  decltype(cuDevicePrimaryCtxRelease)* orig_release{nullptr};
  decltype(cuCtxSetCurrent)* orig_set{nullptr};
  decltype(cuCtxGetCurrent)* orig_get{nullptr};
  decltype(cuStreamGetCtx)* orig_stream_get_ctx{nullptr};
  decltype(cuEventCreate)* orig_ev_create{nullptr};
  decltype(cuEventDestroy)* orig_ev_destroy{nullptr};

  std::atomic<std::uint64_t> seq{0};
  std::array<std::atomic<std::size_t>, kNumDevices> retain_count{};
  std::array<std::atomic<std::size_t>, kNumDevices> release_count{};
  std::array<std::atomic<std::size_t>, kNumDevices> event_create_count{};
  std::atomic<std::uintptr_t> dev1_first_event{0};
  std::atomic<std::uint64_t> dev1_event_destroy_seq{0};
  std::atomic<std::uintptr_t> dev1_event_destroy_ctx{0};
  std::atomic<std::uint64_t> dev1_release_seq{0};
  std::atomic<std::uint64_t> dev1_revisit_create_seq{0};

  inline static Mock33Devices* active{nullptr};
  inline static thread_local std::uintptr_t virtual_ctx{0};

  static int ord_from_ctx(std::uintptr_t c) noexcept
  {
    if (c >= kCtxBase + 1U && c < kCtxBase + kNumDevices) { return static_cast<int>(c - kCtxBase); }
    return -1;
  }

  static int ord_from_dev(CUdevice d) noexcept
  {
    int const v = static_cast<int>(d);
    if (v >= kSynthDevBase + 1 && v < kSynthDevBase + static_cast<int>(kNumDevices)) {
      return v - kSynthDevBase;
    }
    return v == static_cast<int>(active->real_dev0) ? 0 : -1;
  }

  static CUresult CUDAAPI on_dev_get(CUdevice* out, int ordinal)
  {
    auto* const s = active;
    if (ordinal >= 1 && ordinal < static_cast<int>(kNumDevices)) {
      if (out != nullptr) { *out = static_cast<CUdevice>(kSynthDevBase + ordinal); }
      return CUDA_SUCCESS;
    }
    return s->orig_dev_get(out, ordinal);
  }

  static CUresult CUDAAPI on_retain(CUcontext* pctx, CUdevice dev)
  {
    auto* const s = active;
    int const ord = ord_from_dev(dev);
    CUcontext real_ctx{nullptr};
    auto const rc = s->orig_retain(&real_ctx, s->real_dev0);
    if (rc == CUDA_SUCCESS && ord >= 0 && ord < static_cast<int>(kNumDevices)) {
      s->retain_count[static_cast<std::size_t>(ord)].fetch_add(1, std::memory_order_acq_rel);
      if (pctx != nullptr) {
        *pctx = (ord == 0) ? real_ctx
                           : reinterpret_cast<CUcontext>(kCtxBase + static_cast<unsigned>(ord));
      }
    } else if (pctx != nullptr) {
      *pctx = real_ctx;
    }
    return rc;
  }

  static CUresult CUDAAPI on_release(CUdevice dev)
  {
    auto* const s = active;
    int const ord = ord_from_dev(dev);
    if (ord >= 0 && ord < static_cast<int>(kNumDevices)) {
      auto const tick = s->seq.fetch_add(1, std::memory_order_acq_rel) + 1U;
      if (ord == 1) {
        std::uint64_t expected = 0;
        s->dev1_release_seq.compare_exchange_strong(expected, tick, std::memory_order_acq_rel);
      }
      s->release_count[static_cast<std::size_t>(ord)].fetch_add(1, std::memory_order_acq_rel);
    }
    return s->orig_release(s->real_dev0);
  }

  static CUresult CUDAAPI on_set(CUcontext ctx)
  {
    auto* const s  = active;
    auto const raw = reinterpret_cast<std::uintptr_t>(ctx);
    if (ord_from_ctx(raw) >= 1) {
      auto const rc = s->orig_set(s->real_primary_ctx);
      if (rc == CUDA_SUCCESS) { virtual_ctx = raw; }
      return rc;
    }
    auto const rc = s->orig_set(ctx);
    if (rc == CUDA_SUCCESS) { virtual_ctx = raw; }
    return rc;
  }

  static CUresult CUDAAPI on_get(CUcontext* pctx)
  {
    auto* const s = active;
    CUcontext real_cur{nullptr};
    auto const rc = s->orig_get(&real_cur);
    if (rc == CUDA_SUCCESS && pctx != nullptr) {
      if (real_cur == s->real_primary_ctx && ord_from_ctx(virtual_ctx) >= 1) {
        *pctx = reinterpret_cast<CUcontext>(virtual_ctx);
      } else {
        *pctx = real_cur;
      }
    }
    return rc;
  }

  static CUresult CUDAAPI on_stream_get_ctx(CUstream stream, CUcontext* pctx)
  {
    auto* const s = active;
    if (stream != nullptr && stream == s->primary_path_stream) {
      if (pctx != nullptr) { *pctx = nullptr; }
      return CUDA_SUCCESS;
    }
    return s->orig_stream_get_ctx(stream, pctx);
  }

  static CUresult CUDAAPI on_ev_create(CUevent* pev, unsigned int flags)
  {
    auto* const s = active;
    auto const rc = s->orig_ev_create(pev, flags);
    if (rc == CUDA_SUCCESS && pev != nullptr) {
      int const ord = ord_from_ctx(virtual_ctx);
      if (ord >= 1 && ord < static_cast<int>(kNumDevices)) {
        auto const prev = s->event_create_count[static_cast<std::size_t>(ord)].fetch_add(
          1, std::memory_order_acq_rel);
        auto const tick = s->seq.fetch_add(1, std::memory_order_acq_rel) + 1U;
        if (ord == 1) {
          if (prev == 0U) {
            s->dev1_first_event.store(reinterpret_cast<std::uintptr_t>(*pev),
                                      std::memory_order_release);
          } else {
            s->dev1_revisit_create_seq.store(tick, std::memory_order_release);
          }
        }
      }
    }
    return rc;
  }

  static CUresult CUDAAPI on_ev_destroy(CUevent ev)
  {
    auto* const s       = active;
    auto const first_ev = s->dev1_first_event.load(std::memory_order_acquire);
    if (first_ev != 0U && reinterpret_cast<std::uintptr_t>(ev) == first_ev) {
      auto const tick        = s->seq.fetch_add(1, std::memory_order_acq_rel) + 1U;
      std::uint64_t expected = 0;
      if (s->dev1_event_destroy_seq.compare_exchange_strong(
            expected, tick, std::memory_order_acq_rel)) {
        s->dev1_event_destroy_ctx.store(virtual_ctx, std::memory_order_release);
      }
    }
    return s->orig_ev_destroy(ev);
  }

  Mock33Devices(CUdevice d0, CUcontext p0, CUstream other_stream)
    : real_dev0{d0}, real_primary_ctx{p0}, primary_path_stream{other_stream}
  {
    auto& cuda                   = kvikio::cudaAPI::instance();
    orig_dev_get                 = cuda.DeviceGet;
    orig_retain                  = cuda.DevicePrimaryCtxRetain;
    orig_release                 = cuda.DevicePrimaryCtxRelease;
    orig_set                     = cuda.CtxSetCurrent;
    orig_get                     = cuda.CtxGetCurrent;
    orig_stream_get_ctx          = cuda.StreamGetCtx;
    orig_ev_create               = cuda.EventCreate;
    orig_ev_destroy              = cuda.EventDestroy;
    active                       = this;
    cuda.DeviceGet               = &on_dev_get;
    cuda.DevicePrimaryCtxRetain  = &on_retain;
    cuda.DevicePrimaryCtxRelease = &on_release;
    cuda.CtxSetCurrent           = &on_set;
    cuda.CtxGetCurrent           = &on_get;
    if (cuda.StreamGetCtx != nullptr) { cuda.StreamGetCtx = &on_stream_get_ctx; }
    cuda.EventCreate  = &on_ev_create;
    cuda.EventDestroy = &on_ev_destroy;
  }

  ~Mock33Devices()
  {
    auto& cuda                   = kvikio::cudaAPI::instance();
    cuda.DeviceGet               = orig_dev_get;
    cuda.DevicePrimaryCtxRetain  = orig_retain;
    cuda.DevicePrimaryCtxRelease = orig_release;
    cuda.CtxSetCurrent           = orig_set;
    cuda.CtxGetCurrent           = orig_get;
    cuda.StreamGetCtx            = orig_stream_get_ctx;
    cuda.EventCreate             = orig_ev_create;
    cuda.EventDestroy            = orig_ev_destroy;
    active                       = nullptr;
  }

  Mock33Devices(Mock33Devices const&)            = delete;
  Mock33Devices& operator=(Mock33Devices const&) = delete;
};

}  // namespace

TEST_F(IoUringGpuReactorTest,
       p1_12_primary_cache_eviction_protects_pinned_slot_and_cleans_evicted_events)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t kNumDevices = Mock33Devices::kNumDevices;
  constexpr std::uintptr_t kCtxBase = Mock33Devices::kCtxBase;
  constexpr std::size_t bytes       = 32UL << 10;

  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  ScopedStream stream0;
  ScopedStream stream_other;
  ScopedDeviceBuffer const dev0_buf{bytes};
  ScopedDeviceBuffer const dev_other_buf{bytes};
  fill_device_sync(dev0_buf.data(), 0xAA, bytes);
  fill_device_sync(dev_other_buf.data(), 0xBB, bytes);
  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{2 * bytes, bytes}, 1);

  // Install mock BEFORE reactor so reactor.shutdown() joins the worker before hooks tear down.
  {
    Mock33Devices mock{primary_ctx.device, primary_ctx.ctx, stream_other.stream};

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = -1;  // Ungrouped worker with 32-entry primary context cache
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p112-evict"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl0{{{{0, bytes}, nullptr, {}, dev0_buf.data(), 100}}};
    std::array<kx::ReadSlice, 1> const sl_other{
      {{{0, bytes}, nullptr, {}, dev_other_buf.data(), 101}}};
    StreamGate gate0;
    DirectReactorRun run0;
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      gate0.release();
      reactor.shutdown();
    });

    auto submit_and_wait_other = [&](int dev_id) {
      DirectReactorRun r;
      bool settled = false;
      kvikio::detail::ScopeExit fail_safe([&]() noexcept {
        if (!settled) {
          gate0.release();
          reactor.shutdown();
        }
      });
      r.submit(reactor, *local_file, sl_other, stream_other.stream, dev_id);
      ASSERT_TRUE(r.wait(std::chrono::seconds{10})) << "device " << dev_id;
      settled = true;
      EXPECT_FALSE(r.stopped);
      EXPECT_EQ(r.error, nullptr);
    };

    // 1. Pin device 0 with a live gated COPYING slot on named non-blocking stream0.
    gate0.enqueue_on(stream0.stream);
    ASSERT_TRUE(gate0.wait_entered());
    run0.submit(reactor, *local_file, sl0, stream0.stream, /*device_id=*/0);
    auto const wait_dev0 = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (mock.retain_count[0].load(std::memory_order_acquire) == 0U &&
           std::chrono::steady_clock::now() < wait_dev0) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_EQ(mock.retain_count[0].load(std::memory_order_acquire), 1U);

    // 2. Populate devices 1..31 (each completes -> unpinned with a cached event in _event_pool).
    for (int d = 1; d < 32; ++d) {
      submit_and_wait_other(d);
      if (::testing::Test::HasFatalFailure()) { return; }
    }
    ASSERT_EQ(mock.event_create_count[1].load(std::memory_order_acquire), 1U);
    ASSERT_NE(mock.dev1_first_event.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(mock.release_count[0].load(std::memory_order_acquire), 0U);
    EXPECT_EQ(mock.release_count[1].load(std::memory_order_acquire), 0U);

    // 3. Submit device 32 -> cache full (32/32): must skip pinned device 0, evict unpinned device
    // 1,
    //    destroy device 1's cached event BEFORE `DevicePrimaryCtxRelease(dev_1)`.
    submit_and_wait_other(32);
    if (::testing::Test::HasFatalFailure()) { return; }
    EXPECT_EQ(mock.release_count[0].load(std::memory_order_acquire), 0U);
    EXPECT_EQ(mock.release_count[1].load(std::memory_order_acquire), 1U);
    auto const destroy_seq = mock.dev1_event_destroy_seq.load(std::memory_order_acquire);
    auto const release_seq = mock.dev1_release_seq.load(std::memory_order_acquire);
    EXPECT_GT(destroy_seq, 0U);
    EXPECT_GT(release_seq, 0U);
    EXPECT_LT(destroy_seq, release_seq);
    EXPECT_EQ(mock.dev1_event_destroy_ctx.load(std::memory_order_acquire), kCtxBase + 1U);

    // 4. Revisit evicted device 1 while device 0 is still gated -> must re-retain device 1 and
    //    create a fresh event (never reuse the destroyed pre-eviction event).
    submit_and_wait_other(1);
    if (::testing::Test::HasFatalFailure()) { return; }
    EXPECT_EQ(mock.release_count[0].load(std::memory_order_acquire), 0U);
    EXPECT_EQ(mock.retain_count[1].load(std::memory_order_acquire), 2U);
    EXPECT_EQ(mock.event_create_count[1].load(std::memory_order_acquire), 2U);
    EXPECT_GT(mock.dev1_revisit_create_seq.load(std::memory_order_acquire), destroy_seq);

    // 5. Release gate 0 -> device 0 completes cleanly, then shutdown balances all 33 devices.
    gate0.release();
    ASSERT_TRUE(run0.wait(std::chrono::seconds{10}));
    EXPECT_FALSE(run0.stopped);
    EXPECT_EQ(run0.error, nullptr);
    EXPECT_EQ(mock.release_count[0].load(std::memory_order_acquire), 0U);

    reactor.shutdown();
    for (std::size_t d = 0; d < kNumDevices; ++d) {
      auto const ret = mock.retain_count[d].load(std::memory_order_acquire);
      auto const rel = mock.release_count[d].load(std::memory_order_acquire);
      EXPECT_GE(ret, 1U) << "device " << d;
      EXPECT_EQ(rel, ret) << "unbalanced retain/release for device " << d;
    }
  }

  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev0_buf.data(), bytes).data(), 0, bytes));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_other_buf.data(), bytes).data(), 0, bytes));
}

TEST_F(IoUringGpuReactorTest, p1_13_non_primary_detach_before_callbacks_and_fail_straight_on_201)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  // (a) Normal non-primary completion detaches `C` BEFORE `on_chunk_ready` AND BEFORE terminal
  //     callback (`cuCtxGetCurrent() != C`), caller immediately destroys `C`, and a subsequent
  //     primary read on the same worker succeeds cleanly.
  {
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p113-ok"};
    reactor.start();
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

    std::atomic<std::uintptr_t> ctx_in_ready{1};
    std::atomic<std::uintptr_t> ctx_in_resolved{1};
    std::uintptr_t np_addr = 0;

    {
      kvikio::test::ScopedNonPrimaryContext const np_ctx{0};
      ASSERT_TRUE(np_ctx.active);
      ASSERT_NE(np_ctx.ctx, primary_ctx.ctx);
      np_addr = reinterpret_cast<std::uintptr_t>(np_ctx.ctx);

      ScopedStream stream_np;
      ScopedDeviceBuffer const dev_np{bytes};
      std::vector<std::uint8_t> host_np(bytes, 0xCC);
      fill_device_sync(dev_np.data(), 0xAA, bytes);
      std::array<kx::ReadSlice, 1> const sl_np{
        {{{0, bytes}, host_np.data(), {}, dev_np.data(), 131}}};

      DirectReactorRun run_np;
      bool settled = false;
      kvikio::detail::ScopeExit fail_safe([&]() noexcept {
        if (!settled) { reactor.shutdown(); }
      });
      run_np.on_ready_hook = [&](std::span<kx::ReadyChunk const>) {
        CUcontext cur{nullptr};
        if (cuda.CtxGetCurrent(&cur) == CUDA_SUCCESS) {
          ctx_in_ready.store(reinterpret_cast<std::uintptr_t>(cur), std::memory_order_release);
        }
      };
      run_np.on_resolved_hook = [&]() {
        CUcontext cur{nullptr};
        if (cuda.CtxGetCurrent(&cur) == CUDA_SUCCESS) {
          ctx_in_resolved.store(reinterpret_cast<std::uintptr_t>(cur), std::memory_order_release);
        }
      };

      run_np.submit(reactor, *local_file, sl_np, stream_np.stream, /*device_id=*/0);
      ASSERT_TRUE(run_np.wait(std::chrono::seconds{10}));
      settled = true;
      EXPECT_FALSE(run_np.stopped);
      EXPECT_EQ(run_np.error, nullptr);
      EXPECT_EQ(run_np.ready_log.size(), 2U);
      EXPECT_NE(ctx_in_ready.load(std::memory_order_acquire), np_addr);
      EXPECT_EQ(ctx_in_ready.load(std::memory_order_acquire), 0U);
      EXPECT_NE(ctx_in_resolved.load(std::memory_order_acquire), np_addr);
      EXPECT_EQ(ctx_in_resolved.load(std::memory_order_acquire), 0U);
      EXPECT_TRUE(holds_pattern(host_np.data(), 0, bytes));
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_np.data(), bytes).data(), 0, bytes));
    }  // Caller immediately destroys `C` (`np_ctx`) here.

    ScopedStream stream_prim;
    ScopedDeviceBuffer const dev_prim{bytes};
    fill_device_sync(dev_prim.data(), 0xBB, bytes);
    std::array<kx::ReadSlice, 1> const sl_prim{{{{0, bytes}, nullptr, {}, dev_prim.data(), 132}}};
    DirectReactorRun run_prim;
    bool prim_settled = false;
    kvikio::detail::ScopeExit fail_safe_prim([&]() noexcept {
      if (!prim_settled) { reactor.shutdown(); }
    });
    run_prim.submit(reactor, *local_file, sl_prim, stream_prim.stream, /*device_id=*/0);
    ASSERT_TRUE(run_prim.wait(std::chrono::seconds{10}));
    prim_settled = true;
    EXPECT_FALSE(run_prim.stopped);
    EXPECT_EQ(run_prim.error, nullptr);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_prim.data(), bytes).data(), 0, bytes));
    reactor.shutdown();
  }

  // (b) `CtxSetCurrent(nullptr)` fails with `201` (`run_real_first=false`) -> fail straight:
  //     propagates `CudaError(201)`, keeps `_bound_ctx == C` (verified both at cache unit level
  //     and end-to-end on the reactor), makes 0 speculative `CtxPopCurrent` calls, suppresses
  //     DEVICE ready, and a subsequent primary read still switches atomically via
  //     `CtxSetCurrent(primary)` and succeeds cleanly!
  {
    std::thread unit_check([&] {
      kvikio::test::ScopedNonPrimaryContext const np_ctx{0};
      ASSERT_TRUE(np_ctx.active);
      // Clear test thread's current context before giving control to WorkerCudaContextCache.
      ASSERT_EQ(cuda.CtxSetCurrent(nullptr), CUDA_SUCCESS);

      kvikio::test::ScopedCtxSetCurrentFault set_fault;
      kvikio::test::ScopedCtxPopCurrentFault pop_obs;
      kd::WorkerCudaContextCache cache;
      auto const bind_np = cache.bind_non_primary(np_ctx.ctx);
      ASSERT_EQ(bind_np.rc, CUDA_SUCCESS);
      EXPECT_EQ(cache.bound_ctx(), np_ctx.ctx);

      set_fault.null_script.set_error(
        CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1, /*on_call=*/0, /*run_real_first=*/false);
      EXPECT_EQ(cache.detach_non_primary(np_ctx.ctx), CUDA_ERROR_INVALID_CONTEXT);
      EXPECT_EQ(cache.bound_ctx(), np_ctx.ctx);  // NOT cleared on failure!
      EXPECT_EQ(set_fault.null_script.injected_calls.load(std::memory_order_acquire), 1U);
      EXPECT_EQ(pop_obs.script.total_calls.load(std::memory_order_acquire), 0U);

      // Also verify `run_real_first=true` (where the driver actually detached `np_ctx.ctx` before
      // reporting an error): `_dirty_after_callback` must force `bind_non_primary(np_ctx.ctx,
      // false)` to re-verify via `CtxGetCurrent()` and re-bind `np_ctx.ctx` cleanly!
      set_fault.null_script.set_error(
        CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1, /*on_call=*/0, /*run_real_first=*/true);
      EXPECT_EQ(cache.detach_non_primary(np_ctx.ctx), CUDA_ERROR_INVALID_CONTEXT);
      EXPECT_EQ(cache.bound_ctx(), np_ctx.ctx);
      CUcontext cur_after_real_detach = nullptr;
      ASSERT_EQ(cuda.CtxGetCurrent(&cur_after_real_detach), CUDA_SUCCESS);
      EXPECT_EQ(cur_after_real_detach, nullptr);
      set_fault.null_script.clear();
      auto const rebind_np = cache.bind_non_primary(np_ctx.ctx, /*verify_current=*/false);
      EXPECT_EQ(rebind_np.rc, CUDA_SUCCESS);
      CUcontext cur_after_rebind = nullptr;
      ASSERT_EQ(cuda.CtxGetCurrent(&cur_after_rebind), CUDA_SUCCESS);
      EXPECT_EQ(cur_after_rebind, np_ctx.ctx);

      // Subsequent primary bind switches atomically via CtxSetCurrent(primary) without popping.
      auto const bind_prim = cache.bind(0);
      EXPECT_EQ(bind_prim.rc, CUDA_SUCCESS);
      EXPECT_EQ(cache.bound_ctx(), primary_ctx.ctx);
      EXPECT_EQ(pop_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      cache.release_all();
    });
    unit_check.join();
  }

  {
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);
    kvikio::test::ScopedCtxSetCurrentFault ctx_set_fault;
    kvikio::test::ScopedCtxPopCurrentFault ctx_pop_obs;
    kvikio::test::ScopedEventQueryFault ev_query_obs;

    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-p113-201"};
    reactor.start();
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept {
      ctx_set_fault.null_script.clear();
      reactor.shutdown();
    });

    kvikio::test::ScopedNonPrimaryContext const np_ctx{0};
    ASSERT_TRUE(np_ctx.active);
    ASSERT_NE(np_ctx.ctx, primary_ctx.ctx);
    ScopedStream stream_np;
    ScopedDeviceBuffer const dev_np{bytes};
    fill_device_sync(dev_np.data(), 0xAA, bytes);
    std::array<kx::ReadSlice, 1> const sl_np{{{{0, bytes}, nullptr, {}, dev_np.data(), 133}}};

    StreamGate gate;
    DirectReactorRun run_np;
    bool np_settled = false;
    kvikio::detail::ScopeExit fail_safe_np([&]() noexcept {
      ctx_set_fault.null_script.clear();
      gate.release();
      if (!np_settled) { reactor.shutdown(); }
    });

    gate.enqueue_on(stream_np.stream);
    ASSERT_TRUE(gate.wait_entered());
    run_np.submit(reactor, *local_file, sl_np, stream_np.stream, /*device_id=*/0);

    auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (ev_query_obs.script.completed_calls.load(std::memory_order_acquire) == 0U &&
           std::chrono::steady_clock::now() < wait_copy) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_GE(ev_query_obs.script.completed_calls.load(std::memory_order_acquire), 1U);

    // Arm 1x non-detaching 201 on `CtxSetCurrent(nullptr)`, then open gate so completion runs
    // `detach_non_primary(C)`.
    ctx_set_fault.null_script.set_error(
      CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1, /*on_call=*/0, /*run_real_first=*/false);
    gate.release();

    ASSERT_TRUE(run_np.wait(std::chrono::seconds{10}));
    np_settled = true;
    EXPECT_FALSE(run_np.stopped);
    EXPECT_EQ(extract_cuda_error(run_np.error), CUDA_ERROR_INVALID_CONTEXT);
    EXPECT_EQ(ctx_set_fault.null_script.injected_calls.load(std::memory_order_acquire), 1U);
    EXPECT_EQ(ctx_pop_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_TRUE(run_np.ready_log.empty());

    // Subsequent primary read on the SAME worker switches cleanly via `CtxSetCurrent(primary)`!
    ctx_set_fault.null_script.clear();
    ScopedPrimaryContext const restore_prim{0};
    ASSERT_TRUE(restore_prim.active);
    ScopedStream stream_prim;
    ScopedDeviceBuffer const dev_prim{bytes};
    fill_device_sync(dev_prim.data(), 0xBB, bytes);
    std::array<kx::ReadSlice, 1> const sl_prim{{{{0, bytes}, nullptr, {}, dev_prim.data(), 134}}};
    DirectReactorRun run_prim;
    bool prim_settled = false;
    kvikio::detail::ScopeExit fail_safe_prim([&]() noexcept {
      if (!prim_settled) { reactor.shutdown(); }
    });
    run_prim.submit(reactor, *local_file, sl_prim, stream_prim.stream, /*device_id=*/0);
    ASSERT_TRUE(run_prim.wait(std::chrono::seconds{10}));
    prim_settled = true;
    EXPECT_FALSE(run_prim.stopped);
    EXPECT_EQ(run_prim.error, nullptr);
    EXPECT_EQ(ctx_pop_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_prim.data(), bytes).data(), 0, bytes));

    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, p1_14_named_stream_teardown_ordering_on_wait_timeouts)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  struct ExitSequencer final : kd::WorkerExitListener {
    explicit ExitSequencer(std::atomic<std::uint64_t>* s) noexcept : seq{s} {}
    std::atomic<std::uint64_t>* seq{nullptr};
    std::atomic<std::uint64_t> worker_exited_seq{0};
    void worker_exited() noexcept override
    {
      worker_exited_seq.store(seq->fetch_add(1, std::memory_order_acq_rel) + 1U,
                              std::memory_order_release);
    }
  };

  struct SeqOnDestroy {
    std::atomic<std::uint64_t>* seq{nullptr};
    std::atomic<std::uint64_t>* out{nullptr};
    ~SeqOnDestroy() noexcept
    {
      out->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1U, std::memory_order_release);
    }
  };

  // Force BOTH wait-point timeouts (non-primary scope 1 and primary scope 2) while the worker is
  // actively polling an in-flight gated read, and assert:
  //   worker_exited_seq < {node, req, buf, hook}_destroyed_seq.
  for (int wait_point : {1, 2}) {
    SCOPED_TRACE(wait_point);
    std::atomic<std::uint64_t> seq{0};
    std::atomic<std::uint64_t> hook_destroyed_seq{0};
    std::atomic<std::uint64_t> buf_destroyed_seq{0};
    std::atomic<std::uint64_t> req_destroyed_seq{0};
    std::atomic<std::uint64_t> node_destroyed_seq{0};
    ExitSequencer exit_seq{&seq};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);

    {
      // Observation hooks declared BEFORE reactor, matching `p1_9_*` teardown contract.
      SeqOnDestroy hook_trace{&seq, &hook_destroyed_seq};
      kvikio::test::ScopedEventQueryFault ev_query_obs;

      kd::ReactorConfig cfg;
      cfg.use_direct_io       = true;
      cfg.device_id           = 0;
      cfg.staging_blocks      = staging.blocks_for_reactor(0);
      cfg.staging_block_bytes = staging.block_bytes();
      kd::IoUringReactor reactor{cfg, "kv-p114-order", &exit_seq};
      reactor.start();
      kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

      // Inner scope simulates an `ASSERT_*` early exit on wait timeout while H2D is still gated.
      [&] {
        std::unique_ptr<kvikio::test::ScopedNonPrimaryContext> np_ctx;
        if (wait_point == 1) {
          np_ctx = std::make_unique<kvikio::test::ScopedNonPrimaryContext>(0);
          ASSERT_TRUE(np_ctx->active);
        }
        ScopedStream stream;
        SeqOnDestroy buf_trace{&seq, &buf_destroyed_seq};
        ScopedDeviceBuffer const dev_buf{bytes};
        std::vector<std::uint8_t> host_buf(bytes, 0xCC);
        SeqOnDestroy req_trace{&seq, &req_destroyed_seq};
        std::array<kx::ReadSlice, 1> const slices{
          {{{0, bytes}, host_buf.data(), {}, dev_buf.data(), 141}}};
        StreamGate gate;
        SeqOnDestroy node_trace{&seq, &node_destroyed_seq};
        DirectReactorRun run;
        bool settled = false;
        kvikio::detail::ScopeExit fail_safe([&]() noexcept {
          gate.release();
          if (!settled) { reactor.shutdown(); }
        });

        gate.enqueue_on(stream.stream);
        ASSERT_TRUE(gate.wait_entered());
        run.submit(reactor, *local_file, slices, stream.stream, /*device_id=*/0);

        auto const wait_copy = std::chrono::steady_clock::now() + std::chrono::seconds{5};
        while (ev_query_obs.script.completed_calls.load(std::memory_order_acquire) == 0U &&
               std::chrono::steady_clock::now() < wait_copy) {
          std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        ASSERT_GE(ev_query_obs.script.completed_calls.load(std::memory_order_acquire), 1U);

        // Force wait timeout and exit scope immediately with `settled == false`.
        EXPECT_FALSE(run.wait(std::chrono::milliseconds{20}));
        return;
      }();
    }

    auto const w = exit_seq.worker_exited_seq.load(std::memory_order_acquire);
    auto const n = node_destroyed_seq.load(std::memory_order_acquire);
    auto const r = req_destroyed_seq.load(std::memory_order_acquire);
    auto const b = buf_destroyed_seq.load(std::memory_order_acquire);
    auto const h = hook_destroyed_seq.load(std::memory_order_acquire);
    EXPECT_GT(w, 0U);
    EXPECT_LT(w, n);
    EXPECT_LT(w, r);
    EXPECT_LT(w, b);
    EXPECT_LT(w, h);
  }
}

TEST_F(IoUringGpuReactorTest,
       p0_8_non_primary_capturing_stream_rejects_before_event_and_detaches_context)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 32UL << 10;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{bytes, bytes}, 1);

  kvikio::test::ScopedStreamIsCapturingFault cap_fault;
  kvikio::test::ScopedEventCreateFault ev_create_obs;
  kvikio::test::ScopedCtxSetCurrentFault ctx_set_obs;
  kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
  kvikio::test::ScopedMemcpyAsyncFault async_obs;

  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-p08-np"};
  reactor.start();
  kvikio::detail::ScopeExit stop_reactor([&]() noexcept {
    cap_fault.override_status.store(-1, std::memory_order_release);
    cap_fault.script.clear();
    reactor.shutdown();
  });

  // 1. Non-primary named stream in real RELAXED capture AND overridden INVALIDATED status:
  //    rejected before EventCreate or any H2D copy, non-primary context cleanly detached, sole
  //    staging block released immediately.
  {
    kvikio::test::ScopedNonPrimaryContext const np_ctx{0};
    ASSERT_TRUE(np_ctx.active);
    ASSERT_NE(np_ctx.ctx, primary_ctx.ctx);

    ScopedStream stream_np;
    ScopedDeviceBuffer const dev_np{bytes};
    fill_device_sync(dev_np.data(), 0x5A, bytes);
    std::array<kx::ReadSlice, 1> const sl_np{{{{0, bytes}, nullptr, {}, dev_np.data(), 81}}};

    // 1a. Real RELAXED capture on non-primary stream.
    {
      kvikio::test::ScopedStreamCapture capture;
      ASSERT_EQ(capture.begin(stream_np.stream, CU_STREAM_CAPTURE_MODE_RELAXED), CUDA_SUCCESS);

      DirectReactorRun run_cap;
      bool settled = false;
      kvikio::detail::ScopeExit fail_safe([&]() noexcept {
        (void)capture.end();
        if (!settled) { reactor.shutdown(); }
      });

      run_cap.submit(reactor, *local_file, sl_np, stream_np.stream, /*device_id=*/0);
      ASSERT_TRUE(run_cap.wait(std::chrono::seconds{10}));
      settled = true;

      EXPECT_FALSE(run_cap.stopped);
      EXPECT_EQ(extract_cuda_error(run_cap.error), CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
      EXPECT_TRUE(run_cap.ready_log.empty());
      EXPECT_EQ(ev_create_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(async_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_GE(ctx_set_obs.null_total_calls.load(std::memory_order_acquire), 1U);
      ASSERT_EQ(capture.end(), CUDA_SUCCESS);
    }

    // 1b. Fault-injected `CU_STREAM_CAPTURE_STATUS_INVALIDATED` on non-primary stream.
    {
      auto const null_calls_before = ctx_set_obs.null_total_calls.load(std::memory_order_acquire);
      cap_fault.script.set_target_handle(stream_np.stream);
      cap_fault.override_status.store(static_cast<int>(CU_STREAM_CAPTURE_STATUS_INVALIDATED),
                                      std::memory_order_release);

      DirectReactorRun run_inv;
      bool settled = false;
      kvikio::detail::ScopeExit fail_safe([&]() noexcept {
        cap_fault.override_status.store(-1, std::memory_order_release);
        cap_fault.script.clear();
        if (!settled) { reactor.shutdown(); }
      });

      run_inv.submit(reactor, *local_file, sl_np, stream_np.stream, /*device_id=*/0);
      ASSERT_TRUE(run_inv.wait(std::chrono::seconds{10}));
      settled = true;
      cap_fault.override_status.store(-1, std::memory_order_release);
      cap_fault.script.clear();

      EXPECT_FALSE(run_inv.stopped);
      EXPECT_EQ(extract_cuda_error(run_inv.error), CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
      EXPECT_TRUE(run_inv.ready_log.empty());
      EXPECT_EQ(ev_create_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(async_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_GT(ctx_set_obs.null_total_calls.load(std::memory_order_acquire), null_calls_before);
    }

    auto const untouched = copy_device_elsewhere(dev_np.data(), bytes);
    EXPECT_TRUE(
      std::all_of(untouched.begin(), untouched.end(), [](std::uint8_t b) { return b == 0x5A; }));
  }  // Destroy `np_ctx` while reactor stays alive!

  // 2. Subsequent primary-context read acquires the released sole staging block and succeeds.
  {
    ScopedStream stream_prim;
    ScopedDeviceBuffer const dev_prim{bytes};
    fill_device_sync(dev_prim.data(), 0xBB, bytes);
    std::array<kx::ReadSlice, 1> const sl_prim{{{{0, bytes}, nullptr, {}, dev_prim.data(), 82}}};
    DirectReactorRun run_prim;
    bool settled = false;
    kvikio::detail::ScopeExit fail_safe([&]() noexcept {
      if (!settled) { reactor.shutdown(); }
    });
    run_prim.submit(reactor, *local_file, sl_prim, stream_prim.stream, /*device_id=*/0);
    ASSERT_TRUE(run_prim.wait(std::chrono::seconds{10}));
    settled = true;
    EXPECT_FALSE(run_prim.stopped);
    EXPECT_EQ(run_prim.error, nullptr);
    EXPECT_EQ(run_prim.ready_log.size(), 1U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_prim.data(), bytes).data(), 0, bytes));
  }

  reactor.shutdown();
}

// =================================================================================================
// S1.1.b Scheduler & Liveness Regression Tests (SP-01, SP-02 Option A, SP-04, SP-05)
// =================================================================================================

namespace {

struct SlowPipe {
  std::shared_ptr<kd::LocalFile const> file;
  kd::FileDescriptor writer;

  explicit SlowPipe(std::size_t max_bytes = 64UL << 10)
  {
    std::array<int, 2> ends{};
    if (::pipe2(ends.data(), O_CLOEXEC) != 0) {
      int const error = errno;
      throw std::system_error(error, std::generic_category(), "pipe2");
    }
    kd::FileDescriptor reader{ends[0]};
    writer = kd::FileDescriptor{ends[1]};
    if (::fcntl(writer.get(), F_SETFL, O_NONBLOCK) != 0) {
      int const error = errno;
      throw std::system_error(error, std::generic_category(), "fcntl");
    }
    file = std::make_shared<kd::LocalFile const>("pipe",
                                                 std::move(reader),
                                                 kd::FileDescriptor{},
                                                 max_bytes,
                                                 "",
                                                 kd::DirectIoAlignment{0, 0, false});
  }

  [[nodiscard]] int read_fd() const noexcept { return file->buffered_fd(); }

  [[nodiscard]] bool write_bytes(std::size_t count, std::uint8_t byte = 0x5A) const
  {
    std::vector<std::uint8_t> buf(count, byte);
    std::size_t written = 0;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (written < count) {
      auto const rc = ::write(writer.get(), buf.data() + written, count - written);
      if (rc > 0) {
        written += static_cast<std::size_t>(rc);
        continue;
      }
      if (rc < 0 && errno == EINTR) { continue; }
      if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) &&
          std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        continue;
      }
      return false;
    }
    return true;
  }

  void close_writer() noexcept { writer = kd::FileDescriptor{}; }
};

class WorkerPlug {
 public:
  ~WorkerPlug()
  {
    std::unique_lock lock(_mutex);
    _released = true;
    _cv.notify_all();
    _cv.wait(lock, [&] { return !_entered || _exited; });
  }

  void hold() noexcept
  {
    std::unique_lock lock(_mutex);
    _entered = true;
    _cv.notify_all();
    _cv.wait_for(lock, std::chrono::seconds{15}, [&] { return _released; });
    _exited = true;
    _cv.notify_all();
  }

  [[nodiscard]] bool wait_entered(std::chrono::milliseconds timeout = std::chrono::seconds{5})
  {
    std::unique_lock lock(_mutex);
    return _cv.wait_for(lock, timeout, [&] { return _entered; });
  }

  void release() noexcept
  {
    std::lock_guard lock(_mutex);
    _released = true;
    _cv.notify_all();
  }

 private:
  std::mutex _mutex;
  std::condition_variable _cv;
  bool _entered{false};
  bool _released{false};
  bool _exited{false};
};

template <class Pred>
[[nodiscard]] bool wait_until(Pred&& pred,
                              std::chrono::milliseconds timeout = std::chrono::seconds{5})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) { return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return true;
}

// With a pending H2D the worker uses timed waits. Two entries guarantee it checked
// the epoch after the wake even when the first was about to enter the kernel.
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
  // Run two full wake round-trips so a leftover startup eventfd counter cannot mask the second.
  for (int i = 0; i < 2; ++i) {
    if (!wait_in_submit_and_wait(reactor, rec)) { return false; }
    auto const before_calls = rec.submit_and_wait_calls.load(std::memory_order_acquire);
    reactor.wake();
    if (!wait_in_submit_and_wait(reactor, rec, before_calls)) { return false; }
  }
  return true;
}

}  // namespace

TEST_F(IoUringGpuReactorTest,
       sp01_gpu_copy_completion_flushes_pending_deferred_taskwork_before_early_return)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  constexpr std::size_t host_sz  = 4096;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  ScopedStream stream0;
  ScopedStream stream1;
  ScopedDeviceBuffer const d0{block_sz};
  ScopedDeviceBuffer const d1{block_sz};
  AlignedBuffer host_buf{host_sz};
  fill_device_sync(d0.data(), 0xAA, block_sz);
  fill_device_sync(d1.data(), 0xBB, block_sz);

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

  // 1. Occupy the sole staging block with gated GPU read `D0`, then stall `D1` behind it.
  gate.enqueue_on(stream0.stream);
  ASSERT_TRUE(gate.wait_entered());
  run_d0.submit(reactor, *local_file, sl_d0, stream0.stream, 0, kx::IoPriority::HIGH);
  ASSERT_TRUE(wait_until([&] {
    return batch_obs.script.total_calls.load(std::memory_order_acquire) +
             async_obs.script.total_calls.load(std::memory_order_acquire) >=
           1U;
  }));

  run_d1.submit(reactor, *local_file, sl_d1, stream1.stream, 0, kx::IoPriority::HIGH);
  ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().requests_started == 2U; }));
  EXPECT_FALSE(run_d1.wait(std::chrono::milliseconds{0}));

  // 2. Submit an `IOSQE_ASYNC` host read (`run_host`). Once kernel io-wq raises `IORING_SQ_TASKRUN`
  //    (with the host CQE still pending), release & synchronize `D0`'s H2D on the test
  //    thread so `wait_for_events()` reaps `D0` via `poll_copy_completions()` and sees
  //    `can_expand_local_work() == true` for `D1`. `wait_for_events()` must still flush pending
  //    taskwork via `io_uring_get_events` BEFORE returning early to submit `D1`.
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
          get_events_before_d1.store(
            sqe_rec.recorder.get_events_calls.load(std::memory_order_acquire),
            std::memory_order_release);
        }
        break;
      }
    };
    sqe_rec.recorder.on_after_submit = [&](io_uring* ring) {
      if (!async_submitted.load(std::memory_order_acquire)) { return; }
      if (after_hook_ran.exchange(true, std::memory_order_acq_rel)) { return; }
      // Plain rings still exercise the same gated disk/GPU interleaving.
#if defined(IORING_SQ_TASKRUN) && defined(IORING_SETUP_DEFER_TASKRUN)
      deferred = (ring->flags & IORING_SETUP_DEFER_TASKRUN) != 0;
      if (deferred) {
        pending_without_cqe = wait_until([&] {
          return (std::atomic_ref<unsigned>{*ring->sq.kflags}.load(std::memory_order_relaxed) &
                  IORING_SQ_TASKRUN) != 0U;
        });
        // A wake poll CQE can legitimately be present alongside deferred disk work.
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
  EXPECT_EQ(run_d0.error, nullptr);
  EXPECT_EQ(run_d1.error, nullptr);
  EXPECT_EQ(run_host.error, nullptr);
  EXPECT_TRUE(sampled_after_async.load(std::memory_order_acquire));
  if (deferred) {
    EXPECT_TRUE(pending_without_cqe);
    EXPECT_GE(get_events_before_d1.load(std::memory_order_acquire), 1U);
  }
  EXPECT_TRUE(holds_pattern(host_buf.data(), 0, host_sz));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), block_sz).data(), 0, block_sz));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), block_sz).data(), 0, block_sz));
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest, sp02_low_grant_owner_staging_stall_bypass_and_pass_limit)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  // 1. `[D, M]` under `spp = interval = 4` with sole staging block held by prior gated H2D `G0`:
  //    4 HIGHs -> `D` stalls (0-op, keeps grant due) -> `M` runs host slice 0 (gets grant, rem=3,
  //    pushed to front of `deferred_low`) -> `H5` runs -> after `G0` releases staging, `M` slice 1
  //    runs BEFORE `D` using its preserved grant (`low_service_grants == 1`, `preemptions == 0`).
  {
    ScopedStream stream0;
    ScopedStream stream1;
    ScopedDeviceBuffer const dev_g0{block_sz};
    ScopedDeviceBuffer const dev_d{40960};
    ScopedDeviceBuffer const dev_m{32768};
    AlignedBuffer plug_buf{4096};
    AlignedBuffer h1_buf{4096};
    AlignedBuffer h2_buf{8192};
    AlignedBuffer h3_buf{12288};
    AlignedBuffer h4_buf{16384};
    AlignedBuffer h5_buf{20480};
    AlignedBuffer m_host_buf{24576};
    fill_device_sync(dev_g0.data(), 0xAA, block_sz);
    fill_device_sync(dev_d.data(), 0xBB, 40960);
    fill_device_sync(dev_m.data(), 0xCC, 32768);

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
    DirectReactorRun run_g0;
    DirectReactorRun run_plug;
    DirectReactorRun run_h1;
    DirectReactorRun run_h2;
    DirectReactorRun run_h3;
    DirectReactorRun run_h4;
    DirectReactorRun run_h5;
    DirectReactorRun run_d;
    DirectReactorRun run_m;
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
      return batch_obs.script.total_calls.load(std::memory_order_acquire) +
               async_obs.script.total_calls.load(std::memory_order_acquire) >=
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

    auto const before_release = sqe_rec.recorder.snapshot();
    ASSERT_EQ(before_release.size(), 6U);
    EXPECT_EQ(before_release[0].len, 4096U);   // H1
    EXPECT_EQ(before_release[1].len, 8192U);   // H2
    EXPECT_EQ(before_release[2].len, 12288U);  // H3
    EXPECT_EQ(before_release[3].len, 16384U);  // H4
    EXPECT_EQ(before_release[4].len, 24576U);  // M slice 0 (host)
    EXPECT_EQ(before_release[5].len, 20480U);  // H5

    auto const mid_gauges = reactor.take_gauges();
    EXPECT_EQ(mid_gauges.low_service_grants, 1U);
    EXPECT_EQ(mid_gauges.preemptions, 0U);

    gate.release();
    ASSERT_TRUE(run_g0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_m.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));

    auto const after_release = sqe_rec.recorder.snapshot();
    ASSERT_EQ(after_release.size(), 8U);
    EXPECT_EQ(after_release[6].len, 32768U);  // M slice 1 (preserved grant owner, front of LOW)
    EXPECT_EQ(after_release[7].len, 40960U);  // D
    auto const end_gauges = reactor.take_gauges();
    EXPECT_EQ(end_gauges.low_service_grants, 1U);
    EXPECT_EQ(end_gauges.preemptions, 0U);
    EXPECT_TRUE(holds_pattern(m_host_buf.data(), 0, 24576));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_m.data(), 32768).data(), 0, 32768));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_d.data(), 40960).data(), 0, 40960));
    reactor.shutdown();
  }

  // 2. First-grant staging stall (`spp = 2, interval = 1`, sole staging block initially FREE) +
  //    single-bypass-per-pass cap + 0-op failure does not consume the bypass opportunity:
  //    HIGH=[H(1-op pipe)], LOW=[D(2-op device pipe), L_fail(0-op null), L1(4 KiB), L2(8 KiB)].
  //    Pass 1 submits H, D slice 0 (takes sole block, rem=1), fails L_fail (0-op), and runs L1 as
  //    non-grant bypass in the same submit batch; L2 must run in a strictly later submit batch.
  //    Both L1 and L2 complete while H and D remain blocked (`low_service_grants == 1`), and D
  //    later finishes slice 1 using its preserved grant (`low_service_grants == 1`).
  {
    ScopedStream stream0;
    ScopedStream stream1;
    ScopedDeviceBuffer const dev_d{48};
    ScopedDeviceBuffer const dev_h2{16384};
    AlignedBuffer plug_buf{4096};
    AlignedBuffer h_buf{16};
    AlignedBuffer l1_buf{4096};
    AlignedBuffer l2_buf{8192};
    fill_device_sync(dev_d.data(), 0xAA, 48);
    fill_device_sync(dev_h2.data(), 0xBB, 16384);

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
    kd::IoUringReactor reactor{cfg, "kv-sp02-first"};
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
    DirectReactorRun run_plug;
    DirectReactorRun run_h;
    DirectReactorRun run_d;
    DirectReactorRun run_fail;
    DirectReactorRun run_l1;
    DirectReactorRun run_l2;
    DirectReactorRun run_h2;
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

    // Both L1 and L2 complete while H and D are still blocked on unwritten pipes.
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l2.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_l1.error, nullptr);
    EXPECT_EQ(run_l2.error, nullptr);
    EXPECT_TRUE(holds_pattern(l1_buf.data(), 0, 4096));
    EXPECT_TRUE(holds_pattern(l2_buf.data(), 0, 8192));
    EXPECT_FALSE(run_h.wait(std::chrono::milliseconds{0}));
    EXPECT_FALSE(run_d.wait(std::chrono::milliseconds{20}));

    auto const mid_sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(mid_sqes.size(), 4U);
    EXPECT_EQ(mid_sqes[0].fd, pipe_h.read_fd());
    EXPECT_EQ(mid_sqes[1].fd, pipe_d.read_fd());
    EXPECT_EQ(mid_sqes[2].len, 4096U);  // L1 bypassed in Pass 1
    EXPECT_EQ(mid_sqes[3].len, 8192U);  // L2 deferred to Pass 2
    EXPECT_EQ(mid_sqes[0].submit_batch, mid_sqes[1].submit_batch);
    EXPECT_EQ(mid_sqes[1].submit_batch, mid_sqes[2].submit_batch);
    EXPECT_GT(mid_sqes[3].submit_batch, mid_sqes[2].submit_batch);
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);

    // Queue a competing pure-device HIGH read `H2` while `D` slice 0 still holds the sole staging
    // block. When `D` slice 0 finishes and releases staging, `D` slice 1 must beat `H2` using its
    // preserved 1-op grant (`low_service_grants == 1U`) rather than losing its grant to `L1`/`L2`.
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder));
    auto const before_h2_returns =
      sqe_rec.recorder.submit_and_wait_returns.load(std::memory_order_acquire);
    run_h2.submit(reactor, *local_file, sl_h2, stream1.stream, 0, kx::IoPriority::HIGH);
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_h2_returns + 1U));
    ASSERT_EQ(reactor.take_gauges().queued_requests, 2U);  // D + H2
    ASSERT_EQ(sqe_rec.recorder.snapshot().size(), 4U);

    ASSERT_TRUE(pipe_d.write_bytes(24, 0x33));
    ASSERT_TRUE(pipe_d.write_bytes(24, 0x44));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h2.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_d.error, nullptr);
    EXPECT_EQ(run_h2.error, nullptr);

    auto const after_sqes = sqe_rec.recorder.snapshot();
    ASSERT_EQ(after_sqes.size(), 6U);
    EXPECT_EQ(after_sqes[4].fd, pipe_d.read_fd());  // D slice 1 beat H2 via preserved grant
    EXPECT_EQ(after_sqes[5].len, 16384U);           // H2 ran after D consumed its grant
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);
    auto const got_d = copy_device_elsewhere(dev_d.data(), 48);
    EXPECT_TRUE(std::all_of(got_d.begin(), got_d.begin() + 24, [](auto b) { return b == 0x33; }));
    EXPECT_TRUE(std::all_of(got_d.begin() + 24, got_d.end(), [](auto b) { return b == 0x44; }));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_h2.data(), 16384).data(), 0, 16384));

    ASSERT_TRUE(pipe_h.write_bytes(16, 0x55));
    ASSERT_TRUE(run_h.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_h.error, nullptr);
    reactor.shutdown();
  }

  // 3. Non-grant bypass short read finishing (`!kept`) must NOT overwrite an earlier stalled
  //    node's `_low_in_progress_node`: a subsequent HIGH read still records `preemptions == 1`.
  // Also stop exactly at the pass limit, when a device suffix may already be blocked.
  // A later HIGH can consume the block after an earlier HIGH or granted LOW reached its cap.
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
    AlignedBuffer plug_buf{4096};
    AlignedBuffer l_short_buf{4096};
    AlignedBuffer h_buf{4096};
    SlowPipe pipe_d{64};
    SlowPipe pipe_m{64};
    ScopedDeviceBuffer const dev_m{16};
    AlignedBuffer m_buf{16};

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io        = false;
    cfg.slices_per_pass      = first == First::LOW ? 4 : 1;
    cfg.low_service_interval = grant ? 1 : 0;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp02-preempt"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const sl_plug{{{{0, 4096}, plug_buf.data(), {}, nullptr, 1}}};
    std::array<kx::ReadSlice, 2> const sl_d{{
      {{0, 24}, nullptr, {}, dev_d.data(), 2},
      {{0, 24}, nullptr, {}, static_cast<std::uint8_t*>(dev_d.data()) + 24, 3},
    }};
    std::array<kx::ReadSlice, 1> const sl_l{{{{0, 4096}, l_short_buf.data(), {}, nullptr, 4}}};
    std::array<kx::ReadSlice, 1> const sl_h{{{{0, 4096}, h_buf.data(), {}, nullptr, 5}}};

    std::array<kx::ReadSlice, 2> const sl_m{{
      {{0, 16}, m_buf.data(), {}, nullptr, 6},
      {{0, 16}, nullptr, {}, dev_m.data(), 7},
    }};
    AlignedBuffer h0_buf{16};
    std::array<kx::ReadSlice, 1> const sl_h0{{{{0, 16}, h0_buf.data(), {}, nullptr, 8}}};
    DirectReactorRun run_h0;
    DirectReactorRun run_m;
    WorkerPlug plug;
    DirectReactorRun run_plug;
    DirectReactorRun run_d;
    DirectReactorRun run_l;
    DirectReactorRun run_h;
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
    EXPECT_EQ(run_l.error, nullptr);
    EXPECT_TRUE(holds_pattern(l_short_buf.data(), 0, 4096));
    EXPECT_FALSE(run_d.wait(std::chrono::milliseconds{0}));
    EXPECT_EQ(run_d.tasks_remaining(), 2U);

    run_h.submit(reactor, *local_file, sl_h, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(run_h.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_h.error, nullptr);
    EXPECT_EQ(reactor.take_gauges().preemptions, high ? 0U : 1U);
    if (first == First::MIXED_HIGH || grant) { ASSERT_TRUE(pipe_m.write_bytes(grant ? 48 : 32)); }

    ASSERT_TRUE(pipe_d.write_bytes(48, 0x66));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_d.error, nullptr);
    if (grant) { ASSERT_TRUE(run_h0.wait(std::chrono::seconds{5})); }
    if (first == First::MIXED_HIGH || grant) {
      ASSERT_TRUE(run_m.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run_m.error, nullptr);
    }
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest, sp04_precise_cancel_unblock_with_staging_stalled_queues)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  // (a1) & (a2): `spp = 1, interval = 0`, sole staging block held by gated `G0`:
  //      - (a1) `HIGH=[D(stalled)]`, `LOW=[L0(2-op pipe), L1(host), L_tail(host)]`
  //      - (a2) no HIGH, `LOW=[D(stalled), L0(2-op pipe), L1(host), L_tail(host)]`
  //      Pure wake and cancelling unrelated `L_tail` must not advance depth; cancelling `L0`
  //      must immediately complete `L1` while both gate and pipe stay held, keeping `L0`'s
  //      in-flight slice 0 credit alive.
  for (bool const d_in_high : {true, false}) {
    SCOPED_TRACE(d_in_high ? "a1_d_in_high" : "a2_d_in_low");
    ScopedStream stream0;
    ScopedStream stream1;
    ScopedDeviceBuffer const dev_g0{block_sz};
    ScopedDeviceBuffer const dev_d{block_sz};
    AlignedBuffer plug_buf{4096};
    AlignedBuffer l0_buf{32};
    AlignedBuffer l1_buf{4096};
    AlignedBuffer tail_buf{4096};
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
    DirectReactorRun run_g0;
    DirectReactorRun run_plug;
    DirectReactorRun run_d;
    DirectReactorRun run_l0;
    DirectReactorRun run_l1;
    DirectReactorRun run_tail;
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
      return batch_obs.script.total_calls.load(std::memory_order_acquire) +
               async_obs.script.total_calls.load(std::memory_order_acquire) >=
             1U;
    }));

    run_plug.submit(reactor, *local_file, sl_plug, nullptr, -1, kx::IoPriority::HIGH);
    ASSERT_TRUE(plug.wait_entered());
    auto const d_prio = d_in_high ? kx::IoPriority::HIGH : kx::IoPriority::LOW;
    run_d.submit(reactor, *local_file, sl_d, stream1.stream, 0, d_prio);
    run_l0.submit(reactor, *pipe_l0.file, sl_l0, nullptr, -1, kx::IoPriority::LOW);
    run_l1.submit(reactor, *local_file, sl_l1, nullptr, -1, kx::IoPriority::LOW);
    run_tail.submit(reactor, *local_file, sl_tail, nullptr, -1, kx::IoPriority::LOW);
    plug.release();
    ASSERT_TRUE(run_plug.wait(std::chrono::seconds{5}));

    auto const expected_bytes = block_sz + 4096U + 16U;
    ASSERT_TRUE(
      wait_until([&] { return reactor.take_gauges().bytes_submitted == expected_bytes; }));
    reactor.wake();
    ASSERT_TRUE(wait_for_timed_roundtrip(sqe_rec.recorder));
    EXPECT_FALSE(run_l1.wait(std::chrono::milliseconds{0}));
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, expected_bytes);

    run_tail.request_stop();
    reactor.wake();
    ASSERT_TRUE(run_tail.wait(std::chrono::seconds{5}));
    EXPECT_TRUE(run_tail.stopped);
    ASSERT_TRUE(wait_for_timed_roundtrip(sqe_rec.recorder));
    EXPECT_FALSE(run_l1.wait(std::chrono::milliseconds{0}));
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, expected_bytes);

    // Cancelling the true blocker `L0` immediately unblocks `L1` while gate & pipe remain held.
    run_l0.request_stop();
    reactor.wake();
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_l1.error, nullptr);
    EXPECT_TRUE(holds_pattern(l1_buf.data(), 0, 4096));
    EXPECT_FALSE(run_l0.wait(std::chrono::milliseconds{0}));
    EXPECT_FALSE(run_g0.wait(std::chrono::milliseconds{0}));

    ASSERT_TRUE(pipe_l0.write_bytes(16, 0x77));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    EXPECT_TRUE(run_l0.stopped);
    EXPECT_EQ(run_l0.error, nullptr);

    gate.release();
    ASSERT_TRUE(run_g0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_d.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_d.error, nullptr);
    reactor.shutdown();
  }

  // (b1) & (b2): Mixed HIGH (`spp = 1, interval = 0`, sole staging block held by gated `G0`):
  //      - (b1) `HIGH=[D(stalled), H(2-op pipe)]`, `LOW=[L(host)]`: cancelling `H` leaves only
  //             staging-stalled `D` in HIGH -> `L` completes immediately while gate & pipe held.
  //      - (b2) `HIGH=[D(stalled), H(2-op pipe), H2(2-op pipe)]`, `LOW=[L(host)]`: cancelling `H`
  //             still leaves runnable `H2` -> neither `H2` slice 1 nor `L` is submitted.
  for (bool const keep_second_high : {false, true}) {
    SCOPED_TRACE(keep_second_high ? "b2_keep_h2" : "b1_last_runnable_high");
    ScopedStream stream0;
    ScopedStream stream1;
    ScopedDeviceBuffer const dev_g0{block_sz};
    ScopedDeviceBuffer const dev_d{block_sz};
    AlignedBuffer plug_buf{4096};
    AlignedBuffer h_buf{32};
    AlignedBuffer h2_buf{32};
    AlignedBuffer l_buf{4096};
    SlowPipe pipe_h{64};
    SlowPipe pipe_h2{64};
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
    DirectReactorRun run_g0;
    DirectReactorRun run_plug;
    DirectReactorRun run_d;
    DirectReactorRun run_h;
    DirectReactorRun run_h2;
    DirectReactorRun run_l;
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
      return batch_obs.script.total_calls.load(std::memory_order_acquire) +
               async_obs.script.total_calls.load(std::memory_order_acquire) >=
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

  // (c) Reverse check (`spp = 2, interval = 1`, sole staging block initially FREE):
  //      `HIGH=[H0(1-op pipe), H1(3-op pipe)]`, `LOW=[L0(2-op device pipe), L1]`.
  //      Pass 1: `H0x1 -> L0x1(takes sole block, rem=1) -> H1x2` (`_high_turns_over_low == 1`).
  //      Cancel `L0` while all pipes stay blocked:
  //      - (c1) `L1` is a device read (unrunnable with 0 staging blocks): `_may_expand` stays
  //             false -> `H1` stays at 2 ops (`bytes_submitted` unchanged, `grants == 1`).
  //      - (c2) `L1` is a host read (runnable): `L1` immediately gets the due grant (`grants == 2`)
  //             and completes while all pipes stay blocked.
  // Pinned dual-target reads behave like host reads. Pageable ones still require staging.
  enum class Target { DEVICE, HOST, PINNED, PAGEABLE };
  for (auto const target : {Target::DEVICE, Target::HOST, Target::PINNED, Target::PAGEABLE}) {
    SCOPED_TRACE(static_cast<int>(target));
    bool const runnable = target == Target::HOST || target == Target::PINNED;
    ScopedStream stream0;
    ScopedStream stream1;
    ScopedDeviceBuffer const dev_l0{32};
    ScopedDeviceBuffer const dev_l1{block_sz};
    AlignedBuffer plug_buf{4096};
    AlignedBuffer h0_buf{16};
    AlignedBuffer h1_buf{48};
    AlignedBuffer l1_host_buf{4096};
    ScopedPinnedBuffer const pinned{4096, 0xEE};
    auto* const host = target == Target::PINNED ? pinned.data() : l1_host_buf.data();
    SlowPipe pipe_h0{64};
    SlowPipe pipe_h1{64};
    SlowPipe pipe_l0{64};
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
    DirectReactorRun run_plug;
    DirectReactorRun run_h0;
    DirectReactorRun run_h1;
    DirectReactorRun run_l0;
    DirectReactorRun run_l1;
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

    auto const expected_pass1_bytes = 4096U + 64U;  // plug + H0x1 + L0x1 + H1x2
    ASSERT_TRUE(
      wait_until([&] { return reactor.take_gauges().bytes_submitted == expected_pass1_bytes; }));
    ASSERT_TRUE(verify_pure_wake_roundtrip(reactor, sqe_rec.recorder));
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, expected_pass1_bytes);
    EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);

    auto const before_cancel_returns =
      sqe_rec.recorder.submit_and_wait_returns.load(std::memory_order_acquire);
    run_l0.request_stop();
    reactor.wake();

    if (!runnable) {
      ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_cancel_returns + 1U));
      EXPECT_EQ(reactor.take_gauges().queued_requests, 2U);  // H1 + L1
      EXPECT_EQ(reactor.take_gauges().bytes_submitted, expected_pass1_bytes);
      EXPECT_EQ(reactor.take_gauges().low_service_grants, 1U);
      EXPECT_FALSE(run_l1.wait(std::chrono::milliseconds{0}));
    } else {
      ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
      EXPECT_EQ(run_l1.error, nullptr);
      EXPECT_EQ(reactor.take_gauges().low_service_grants, 2U);
      EXPECT_FALSE(run_l0.wait(std::chrono::milliseconds{0}));
    }

    ASSERT_TRUE(pipe_h0.write_bytes(16, 0x11));
    ASSERT_TRUE(pipe_h1.write_bytes(48, 0x22));
    ASSERT_TRUE(pipe_l0.write_bytes(16, 0x33));
    ASSERT_TRUE(run_h0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_h1.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    EXPECT_TRUE(run_l0.stopped);
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_l1.error, nullptr);
    reactor.shutdown();
    if (target != Target::DEVICE) { EXPECT_TRUE(holds_pattern(host, 0, 4096)); }
    if (target != Target::HOST) {
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_l1.data(), 4096).data(), 0, 4096));
    }
  }

  // (d) Cancelling a staging-stalled `_low_grant_node` (`L0`) while a bypassed multi-op LOW
  //     request (`L1`) still holds `_low_pass_blocker` must NOT inflate `L1` past `spp = 2`.
  // Without a grant, cancelling L0 must leave L1 visible to a subsequent preemption.
  enum class Head { GRANTED, ORDINARY, BOTH_STALLED };
  for (auto const mode : {Head::GRANTED, Head::ORDINARY, Head::BOTH_STALLED}) {
    SCOPED_TRACE(static_cast<int>(mode));
    bool const grant   = mode == Head::GRANTED;
    bool const stalled = mode == Head::BOTH_STALLED;
    ScopedStream stream0;
    ScopedDeviceBuffer const dev_l0{32};
    ScopedDeviceBuffer const dev_l1{16};
    AlignedBuffer plug_buf{4096};
    AlignedBuffer h0_buf{16};
    AlignedBuffer l1_buf{64};
    SlowPipe pipe_h0{64};
    SlowPipe pipe_l0{64};
    SlowPipe pipe_l1{128};
    ScopedSqeRecorder sqe_rec;

    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_sz, block_sz}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io = false;
    // Try L1's third slice in the double-stall case so it stops on staging, not the cap.
    cfg.slices_per_pass      = stalled ? 3 : 2;
    cfg.low_service_interval = 1;
    cfg.device_id            = 0;
    cfg.staging_blocks       = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes  = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-sp04-d"};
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
    DirectReactorRun run_plug;
    DirectReactorRun run_h0;
    DirectReactorRun run_l0;
    DirectReactorRun run_l1;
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

    auto const expected_pass1_bytes = 4096U + (grant ? 64U : 48U);  // optional H0
    ASSERT_TRUE(
      wait_until([&] { return reactor.take_gauges().bytes_submitted == expected_pass1_bytes; }));
    ASSERT_TRUE(verify_pure_wake_roundtrip(reactor, sqe_rec.recorder));
    EXPECT_EQ(reactor.take_gauges().queued_requests, 2U);  // L0 + L1
    EXPECT_EQ(reactor.take_gauges().low_service_grants, grant ? 1U : 0U);

    auto const before_cancel_returns =
      sqe_rec.recorder.submit_and_wait_returns.load(std::memory_order_acquire);
    run_l0.request_stop();
    reactor.wake();
    ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, before_cancel_returns + 1U));
    EXPECT_EQ(reactor.take_gauges().queued_requests, 1U);  // only L1 remains
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, expected_pass1_bytes);

    if (!grant) {
      auto const calls = sqe_rec.recorder.submit_and_wait_calls.load(std::memory_order_acquire);
      run_h0.submit(reactor, *pipe_h0.file, sl_h0, nullptr, -1, kx::IoPriority::HIGH);
      ASSERT_TRUE(wait_in_submit_and_wait(reactor, sqe_rec.recorder, calls));
      EXPECT_EQ(reactor.take_gauges().bytes_submitted, 4096U + (stalled ? 64U : 96U));
      EXPECT_EQ(reactor.take_gauges().preemptions, 1U);
    }
    ASSERT_TRUE(pipe_h0.write_bytes(16, 0x11));
    ASSERT_TRUE(pipe_l0.write_bytes(16, 0x22));
    ASSERT_TRUE(pipe_l1.write_bytes(64, 0x33));
    ASSERT_TRUE(run_h0.wait(std::chrono::seconds{5}));
    ASSERT_TRUE(run_l0.wait(std::chrono::seconds{5}));
    EXPECT_TRUE(run_l0.stopped);
    ASSERT_TRUE(run_l1.wait(std::chrono::seconds{5}));
    EXPECT_EQ(run_l1.error, nullptr);
    if (stalled) {
      auto const data = copy_device_elsewhere(dev_l1.data(), 16);
      std::copy(data.begin(), data.end(), l1_buf.data() + 32);
    }
    EXPECT_TRUE(std::all_of(l1_buf.data(), l1_buf.data() + 64, [](auto b) { return b == 0x33; }));
    reactor.shutdown();
  }
}

TEST_F(IoUringGpuReactorTest,
       sp05_post_submit_copy_completion_launches_queued_gpu_read_without_waiting_for_slow_pipe)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_sz = 64UL << 10;
  PatternFile const file{block_sz};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  ScopedStream stream0;
  ScopedStream stream1;
  ScopedDeviceBuffer const dev_d0{block_sz};
  ScopedDeviceBuffer const dev_d1{block_sz};
  AlignedBuffer pipe_buf{16};
  fill_device_sync(dev_d0.data(), 0xAA, block_sz);
  fill_device_sync(dev_d1.data(), 0xBB, block_sz);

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

  // 1. Occupy the sole staging block with gated GPU read `D0`, then queue `D1` behind it.
  gate.enqueue_on(stream0.stream);
  ASSERT_TRUE(gate.wait_entered());
  run_d0.submit(reactor, *local_file, sl_d0, stream0.stream, 0, kx::IoPriority::HIGH);
  ASSERT_TRUE(wait_until([&] {
    return batch_obs.script.total_calls.load(std::memory_order_acquire) +
             async_obs.script.total_calls.load(std::memory_order_acquire) >=
           1U;
  }));

  run_d1.submit(reactor, *local_file, sl_d1, stream1.stream, 0, kx::IoPriority::HIGH);
  ASSERT_TRUE(wait_until([&] { return reactor.take_gauges().requests_started == 2U; }));
  EXPECT_FALSE(run_d1.wait(std::chrono::milliseconds{0}));

  // 2. Pause worker inside `io_uring_submit` of slow pipe `P`, finish `D0`'s H2D while paused,
  //    then release `hold` with ZERO new requests and ZERO extra `wake()` calls.
  //    `wait_for_events()` must reap `D0` AFTER clearing `_may_expand` and immediately launch &
  //    complete `D1` before a single byte is written to `P`.
  hold.hold_on_fd(sqe_rec.recorder, slow_pipe.read_fd());
  run_pipe.submit(reactor, *slow_pipe.file, sl_pipe, nullptr, -1, kx::IoPriority::HIGH);
  ASSERT_TRUE(hold.wait_entered());

  gate.release();
  ASSERT_EQ(cuda.StreamSynchronize(stream0.stream), CUDA_SUCCESS);
  hold.release();

  ASSERT_TRUE(run_d0.wait(std::chrono::seconds{5}));
  ASSERT_TRUE(run_d1.wait(std::chrono::seconds{5}));
  EXPECT_EQ(run_d0.error, nullptr);
  EXPECT_EQ(run_d1.error, nullptr);
  EXPECT_FALSE(run_pipe.wait(std::chrono::milliseconds{0}));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_d0.data(), block_sz).data(), 0, block_sz));
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(dev_d1.data(), block_sz).data(), 0, block_sz));

  ASSERT_TRUE(slow_pipe.write_bytes(16, 0xA5));
  ASSERT_TRUE(run_pipe.wait(std::chrono::seconds{5}));
  EXPECT_EQ(run_pipe.error, nullptr);
  EXPECT_TRUE(std::all_of(pipe_buf.data(), pipe_buf.data() + 16, [](auto b) { return b == 0xA5; }));
  reactor.shutdown();
}

TEST_F(IoUringGpuReactorTest, host_only_reactor_rejects_pinned_dual_target_with_enotsup)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 4096;
  PatternFile const file{bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);

  ScopedStream stream;
  ScopedPinnedBuffer const pinned{bytes, 0xEE};
  ScopedDeviceBuffer const dev{bytes};
  fill_device_sync(dev.data(), 0x5A, bytes);

  // Host-only reactor (no staging blocks, no device_id): must reject pinned dual-target slices
  // with ENOTSUP before calling CUDA pointer queries or touching zero-capacity H2D pools.
  kvikio::test::ScopedDeviceGetFault device_query;
  kvikio::test::ScopedMemHostGetFlagsFault host_query;
  kd::ReactorConfig cfg;
  cfg.use_direct_io = false;
  kd::IoUringReactor reactor{cfg, "kv-host-only"};
  reactor.start();

  std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, pinned.data(), {}, dev.data(), 1}}};
  DirectReactorRun run;
  kvikio::detail::ScopeExit cleanup([&]() noexcept { reactor.shutdown(); });

  run.submit(reactor, *local_file, slices, stream.stream, /*device_id=*/0, kx::IoPriority::HIGH);
  ASSERT_TRUE(run.wait(std::chrono::seconds{5}));
  EXPECT_EQ(device_query.script.total_calls.load(), 0U);
  EXPECT_EQ(host_query.script.total_calls.load(), 0U);
  EXPECT_FALSE(run.stopped);
  ASSERT_NE(run.error, nullptr);
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { std::rethrow_exception(run.error); },
                                                std::errc::operation_not_supported));
  EXPECT_TRUE(run.ready_log.empty());
  EXPECT_TRUE(std::all_of(pinned.data(), pinned.data() + bytes, [](auto b) { return b == 0xEE; }));
  auto const untouched = copy_device_elsewhere(dev.data(), bytes);
  EXPECT_TRUE(std::all_of(untouched.begin(), untouched.end(), [](auto b) { return b == 0x5A; }));
  reactor.shutdown();
}
