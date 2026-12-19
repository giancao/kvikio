/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Hot-path heap-allocation regression tests for GPU staged reads, wide-vector 64 x 256 KiB ops,
// CUDA >= 12.8 cuMemcpyBatchAsync named-stream copies, short-read continuation, and dual-target
// reads. Global operator new is replaced to count C++ heap allocations across every thread.

#include <liburing.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <span>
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
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"
#include "experimental/local_file.hpp"
#include "experimental/request.hpp"
#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

#if defined(__has_feature)
#define KVIKIO_HAS_ASAN __has_feature(address_sanitizer)
#define KVIKIO_HAS_TSAN __has_feature(thread_sanitizer)
#else
#define KVIKIO_HAS_ASAN 0
#define KVIKIO_HAS_TSAN 0
#endif

// Global operator new/delete replacement conflicts with ASan/TSan allocator interceptors, and
// unoptimized Debug builds can introduce incidental stdlib/stdexec helper allocations.
#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__) && \
  !KVIKIO_HAS_ASAN && !KVIKIO_HAS_TSAN
#define KVIKIO_ENABLE_ALLOC_HOOK 1
#else
#define KVIKIO_ENABLE_ALLOC_HOOK 0
#endif

namespace {
std::atomic<bool> counting{false};
std::atomic<std::size_t> allocations{0};

#if KVIKIO_ENABLE_ALLOC_HOOK
void* counted(std::size_t size, std::size_t alignment = 0)
{
  if (counting.load(std::memory_order_relaxed)) {
    allocations.fetch_add(1, std::memory_order_relaxed);
  }
  if (size == 0) size = 1;
  void* ptr = alignment > alignof(std::max_align_t)
                ? std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment)
                : std::malloc(size);
  if (ptr == nullptr) throw std::bad_alloc{};
  return ptr;
}
#endif
}  // namespace

#if KVIKIO_ENABLE_ALLOC_HOOK
void* operator new(std::size_t size) { return counted(size); }
void* operator new[](std::size_t size) { return counted(size); }
void* operator new(std::size_t size, std::align_val_t align)
{
  return counted(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align)
{
  return counted(size, static_cast<std::size_t>(align));
}
void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return counted(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return counted(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new(std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  try {
    return counted(size, static_cast<std::size_t>(align));
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  try {
    return counted(size, static_cast<std::size_t>(align));
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::nothrow_t const&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::nothrow_t const&) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t, std::nothrow_t const&) noexcept
{
  std::free(ptr);
}
void operator delete[](void* ptr, std::align_val_t, std::nothrow_t const&) noexcept
{
  std::free(ptr);
}
#endif

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

namespace {

// Zero-allocation read-SQE counter to confirm short-read continuation actually submits >= 2 SQEs,
// plus optional worker-thread observer invoked on each read SQE submission (zero allocations).
std::atomic<std::size_t> g_read_sqes_submitted{0};
std::atomic<std::size_t> g_max_readv_iovcnt{0};
using ReadSqeSubmitHook = void (*)(void*) noexcept;
std::atomic<ReadSqeSubmitHook> g_read_sqe_hook{nullptr};
std::atomic<void*> g_read_sqe_hook_ctx{nullptr};

extern "C" int __real_io_uring_submit(io_uring*);
extern "C" int __wrap_io_uring_submit(io_uring* ring)
{
  unsigned const mask = ring->sq.ring_mask;
  std::size_t reads   = 0;
  for (unsigned idx = ring->sq.sqe_head; idx != ring->sq.sqe_tail; ++idx) {
    auto const& sqe = ring->sq.sqes[idx & mask];
    auto const op   = sqe.opcode;
    if (op == IORING_OP_READ || op == IORING_OP_READV || op == IORING_OP_READ_FIXED) { ++reads; }
    if (op == IORING_OP_READV) {
      std::size_t const iovcnt = sqe.len;
      std::size_t prev         = g_max_readv_iovcnt.load(std::memory_order_relaxed);
      while (iovcnt > prev &&
             !g_max_readv_iovcnt.compare_exchange_weak(prev, iovcnt, std::memory_order_relaxed)) {}
    }
  }
  if (reads != 0) {
    g_read_sqes_submitted.fetch_add(reads, std::memory_order_relaxed);
    if (auto* const hook = g_read_sqe_hook.load(std::memory_order_acquire)) {
      hook(g_read_sqe_hook_ctx.load(std::memory_order_relaxed));
    }
  }
  return __real_io_uring_submit(ring);
}

using kvikio::test::fill_device_sync;
using kvikio::test::has_cuda_gpu;
using kvikio::test::ScopedDeviceBuffer;
using kvikio::test::ScopedPinnedBuffer;
using kvikio::test::ScopedPrimaryContext;
using kvikio::test::ScopedStream;
using kvikio::test::StreamGate;

struct FlagReceiver {
  using receiver_concept = stdexec::receiver_t;
  std::atomic<int>* done;
  std::size_t* bytes{nullptr};

  void set_value(std::size_t n) && noexcept
  {
    if (bytes != nullptr) { *bytes = n; }
    done->store(1, std::memory_order_release);
  }
  void set_error(std::exception_ptr) && noexcept { done->store(2, std::memory_order_release); }
  void set_stopped() && noexcept { done->store(3, std::memory_order_release); }
};

struct StampedFlagReceiver {
  using receiver_concept = stdexec::receiver_t;
  std::atomic<int>* done;
  std::size_t* bytes_out;
  std::atomic<int>* seq;
  std::atomic<int>* completion_seq;

  void set_value(std::size_t n) && noexcept
  {
    *bytes_out = n;
    completion_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                          std::memory_order_release);
    done->store(1, std::memory_order_release);
  }
  void set_error(std::exception_ptr) && noexcept
  {
    completion_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                          std::memory_order_release);
    done->store(2, std::memory_order_release);
  }
  void set_stopped() && noexcept
  {
    completion_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                          std::memory_order_release);
    done->store(3, std::memory_order_release);
  }
};

struct DirectAllocRequest final : kd::RequestCore {
  std::atomic<int> done{0};

  void reset(std::size_t bytes) noexcept
  {
    done.store(0, std::memory_order_relaxed);
    reset_core(bytes, 1);
  }

  void resolved(std::exception_ptr error, bool stopped) noexcept override
  {
    done.store(stopped ? 3 : (error != nullptr ? 2 : 1), std::memory_order_release);
  }
};

[[nodiscard]] bool wait_flag(std::atomic<int> const& flag,
                             std::chrono::milliseconds timeout = std::chrono::seconds{15}) noexcept
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (flag.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  return flag.load(std::memory_order_acquire) != 0;
}

/// On timeout of a zero-alloc `FlagReceiver` read, initiate `context.close()` on the stack and
/// wait unconditionally until BOTH `done != 0` and `close()` complete — even if `close_timeout`
/// expires — so `op`, `done`, `got`, borrowed descriptors, and buffers cannot be destroyed while
/// a worker is still accessing them.
inline void drain_context_and_wait_flag(
  kx::IoContext& context,
  std::atomic<int> const& done,
  std::chrono::milliseconds close_timeout = std::chrono::seconds{30},
  std::atomic<int>* seq                   = nullptr,
  std::atomic<int>* close_timeout_seq     = nullptr) noexcept
{
  kvikio::test::drain_context_close_then_wait(
    context,
    [&]() noexcept {
      while (done.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }
    },
    close_timeout,
    seq,
    close_timeout_seq);
}

/// Lifetime/destruction order trace for `run_warmup_staged_read` (P1-10).
struct WarmupLifetimeLog {
  std::atomic<std::size_t> seq{0};
  std::atomic<std::size_t> worker_exited_seq{0};
  std::atomic<std::size_t> node_destroyed_seq{0};
  std::atomic<std::size_t> req_destroyed_seq{0};
  std::atomic<std::size_t> slice_destroyed_seq{0};
  std::atomic<std::size_t> dev_destroyed_seq{0};
  std::atomic<std::size_t> host_destroyed_seq{0};
  std::atomic<bool> timeout_triggered{false};
};

/// Run a single staged dual-target warmup read on @p reactor, guaranteeing `reactor.shutdown()`
/// completes BEFORE any warmup object (`warm_node`, `warm_req`, `warm_slice`, `warm_dev`,
/// `warm_host`) is destroyed if the warmup times out or unwinds early (P1-10).
[[nodiscard]] bool run_warmup_staged_read(
  kd::IoUringReactor& reactor,
  kd::LocalFile const& local_file,
  CUstream stream,
  std::size_t slice_bytes,
  std::chrono::milliseconds timeout = std::chrono::seconds{15},
  WarmupLifetimeLog* log            = nullptr)
{
  std::vector<std::uint8_t> warm_host(slice_bytes, 0);
  kvikio::detail::ScopeExit on_host_dtor([&]() noexcept {
    if (log != nullptr) {
      log->host_destroyed_seq.store(log->seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                                    std::memory_order_release);
    }
  });
  ScopedDeviceBuffer const warm_dev{slice_bytes};
  kvikio::detail::ScopeExit on_dev_dtor([&]() noexcept {
    if (log != nullptr) {
      log->dev_destroyed_seq.store(log->seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                                   std::memory_order_release);
    }
  });
  kx::ReadSlice const warm_slice{{0, slice_bytes}, warm_host.data(), {}, warm_dev.data(), 999};
  kvikio::detail::ScopeExit on_slice_dtor([&]() noexcept {
    if (log != nullptr) {
      log->slice_destroyed_seq.store(log->seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                                     std::memory_order_release);
    }
  });
  DirectAllocRequest warm_req;
  kvikio::detail::ScopeExit on_req_dtor([&]() noexcept {
    if (log != nullptr) {
      log->req_destroyed_seq.store(log->seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                                   std::memory_order_release);
    }
  });
  kd::RequestNode warm_node{};
  kvikio::detail::ScopeExit on_node_dtor([&]() noexcept {
    if (log != nullptr) {
      log->node_destroyed_seq.store(log->seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                                    std::memory_order_release);
    }
  });

  // Declared LAST so it ALWAYS runs BEFORE `warm_node`..`warm_host` destructors on timeout/unwind!
  bool completed = false;
  kvikio::detail::ScopeExit shutdown_on_incomplete([&]() noexcept {
    if (!completed) { reactor.shutdown(); }
  });

  warm_req.reset(slice_bytes);
  warm_node.init(warm_req,
                 local_file,
                 nullptr,
                 &warm_slice,
                 0,
                 1,
                 slice_bytes,
                 1,
                 kx::IoPriority::HIGH,
                 0,
                 stream);
  reactor.enqueue(&warm_node);
  completed = wait_flag(warm_req.done, timeout);
  if (!completed) {
    if (log != nullptr) { log->timeout_triggered.store(true, std::memory_order_release); }
    reactor.shutdown();
    return false;
  }
  return warm_req.done.load(std::memory_order_acquire) == 1;
}

struct CountScope {
  CountScope()
  {
    allocations.store(0, std::memory_order_seq_cst);
    counting.store(true, std::memory_order_seq_cst);
  }
  ~CountScope() { stop(); }
  void stop() noexcept { counting.store(false, std::memory_order_seq_cst); }
  [[nodiscard]] std::size_t count() const noexcept
  {
    return allocations.load(std::memory_order_seq_cst);
  }
};

[[nodiscard]] std::vector<std::uint8_t> copy_device_elsewhere(void const* dev_ptr,
                                                              std::size_t bytes)
{
  ScopedStream readback;
  return kvikio::test::copy_device_to_host(dev_ptr, bytes, readback.stream);
}

class IoGpuAllocTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
#if !KVIKIO_ENABLE_ALLOC_HOOK
    GTEST_SKIP() << "Allocation-counting test requires an optimized (NDEBUG) non-sanitizer build";
#endif
    if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
    if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }
  }
};

}  // namespace

TEST_F(IoGpuAllocTest,
       first_and_resumed_device_staged_reads_of_1_16_and_64_blocks_zero_alloc_on_named_stream)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  constexpr std::size_t block_bytes = 256UL << 10;
  constexpr std::size_t max_blocks  = 64;
  constexpr std::size_t max_bytes   = max_blocks * block_bytes;  // 16 MiB
  kvikio::test::PatternFile const file{max_bytes};
  kvikio::test::ScopedDeviceBuffer const dev_buf{max_bytes};

  // Installed before CountScope and destroyed after all contexts/reactors shut down: invokes the
  // underlying driver callable with zero heap allocations while counting cuMemcpyBatchAsync calls.
  kvikio::test::ScopedMemcpyBatchAsyncFault batch_counter;

  // Test 1, 16, and 64 blocks (64 x 256 KiB exceeds SmallVec's 16-entry inline capacity) on both
  // the VERY FIRST read of a freshly constructed context/reactor AND a cross-block short-read
  // continuation on a named CUDA >= 12.8 stream (`cuMemcpyBatchAsync` path).
  for (std::size_t const num_blocks : {std::size_t{1}, std::size_t{16}, std::size_t{64}}) {
    SCOPED_TRACE(num_blocks);
    std::size_t const total_bytes = num_blocks * block_bytes;

    // 1. Public IoContext::read() — FIRST read on a fresh context: 0 heap allocations.
    {
      fill_device_sync(dev_buf.data(), 0xAA, total_bytes);

      kx::IoContextOptions opts;
      opts.io_uring.num_reactors     = 1;
      opts.host_staging.block_bytes  = block_bytes;
      opts.host_staging.budget_bytes = total_bytes;
      kx::IoContext context{opts};
      auto const object = context.open(file.path());

      kx::ReadOptions ropts;
      ropts.stream    = stream.stream;
      ropts.device_id = 0;

      batch_counter.script.reset_counters();
      g_read_sqes_submitted.store(0, std::memory_order_relaxed);
      std::atomic<int> done{0};
      std::size_t got{0};
      std::size_t first_allocs = 0;
      bool completed           = false;
      {
        CountScope scope;
        auto op = stdexec::connect(
          context.read(object, {{0, total_bytes}, nullptr, {}, dev_buf.data()}, ropts),
          FlagReceiver{&done, &got});
        kvikio::detail::ScopeExit drain_on_timeout([&]() noexcept {
          if (done.load(std::memory_order_acquire) == 0) {
            scope.stop();
            drain_context_and_wait_flag(context, done);
          }
        });
        stdexec::start(op);
        completed    = wait_flag(done);
        first_allocs = scope.count();
        scope.stop();
      }
      ASSERT_TRUE(completed) << "timed out waiting for first staged read (" << num_blocks
                             << " blocks)";
      ASSERT_EQ(done.load(), 1);
      EXPECT_EQ(got, total_bytes);
      EXPECT_EQ(first_allocs, 0U) << "first staged read for " << num_blocks << " blocks allocated";
      if (batch_counter.has_batch_api()) {
        EXPECT_GE(batch_counter.script.total_calls.load(), 1U)
          << "expected cuMemcpyBatchAsync for " << num_blocks << " blocks on named stream";
      }

      auto const landed = copy_device_elsewhere(dev_buf.data(), total_bytes);
      EXPECT_TRUE(kvikio::test::holds_pattern(landed.data(), 0, total_bytes));
    }

    // 2. White-box reactor with `submission_cap` forcing short-read continuation: 0 allocations.
    {
      fill_device_sync(dev_buf.data(), 0xBB, total_bytes);

      auto const local_file = kd::LocalFile::open_read(file.path(), true);
      auto staging =
        kd::HostStagingPool::allocate(kx::HostStagingOptions{total_bytes, block_bytes}, 1);
      kd::ReactorConfig cfg;
      cfg.use_direct_io       = true;
      cfg.submission_cap      = total_bytes > 131072 ? total_bytes / 2 + 4096 : 65536;
      cfg.device_id           = 0;
      cfg.staging_blocks      = staging.blocks_for_reactor(0);
      cfg.staging_block_bytes = staging.block_bytes();
      kd::IoUringReactor reactor{cfg, "kv-gpu-alloc"};
      reactor.start();

      std::array<kx::ReadSlice, 1> const slices{
        {{{0, total_bytes}, nullptr, {}, dev_buf.data(), num_blocks}}};
      DirectAllocRequest req;
      kd::RequestNode node{};
      kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });
      req.reset(total_bytes);
      node.init(req,
                *local_file,
                nullptr,
                slices.data(),
                0,
                1,
                total_bytes,
                1,
                kx::IoPriority::HIGH,
                0,
                stream.stream);

      batch_counter.script.reset_counters();
      g_read_sqes_submitted.store(0, std::memory_order_relaxed);
      std::size_t resume_allocs = 0;
      bool completed            = false;
      {
        CountScope scope;
        reactor.enqueue(&node);
        completed     = wait_flag(req.done);
        resume_allocs = scope.count();
        scope.stop();
        if (!completed) { reactor.shutdown(); }
      }
      ASSERT_TRUE(completed) << "timed out waiting for short-read continuation (" << num_blocks
                             << " blocks)";
      ASSERT_EQ(req.done.load(), 1);
      EXPECT_EQ(resume_allocs, 0U)
        << "short-read continuation for " << num_blocks << " blocks allocated";
      EXPECT_GE(g_read_sqes_submitted.load(), 2U)
        << "short-read continuation for " << num_blocks << " blocks must submit >= 2 SQEs";
      if (batch_counter.has_batch_api()) {
        EXPECT_GE(batch_counter.script.total_calls.load(), 1U)
          << "expected cuMemcpyBatchAsync after short-read continuation for " << num_blocks
          << " blocks";
      }
      reactor.shutdown();

      auto const landed = copy_device_elsewhere(dev_buf.data(), total_bytes);
      EXPECT_TRUE(kvikio::test::holds_pattern(landed.data(), 0, total_bytes));
    }
  }
}

TEST_F(IoGpuAllocTest, dual_target_and_legacy_stream_reads_zero_alloc)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  constexpr std::size_t chunk_bytes = 8192;
  constexpr std::size_t num_chunks  = 16;
  constexpr std::size_t total_bytes = chunk_bytes * num_chunks;
  kvikio::test::PatternFile const file{total_bytes};
  kvikio::test::AlignedBuffer host_buf{total_bytes};
  ScopedDeviceBuffer const dev_buf{total_bytes};

  std::vector<kx::HostChunk> chunks;
  chunks.reserve(num_chunks);
  for (std::size_t i = 0; i < num_chunks; ++i) {
    chunks.push_back({{i * chunk_bytes, chunk_bytes}, host_buf.data() + i * chunk_bytes, i});
  }

  // Declared before `context` so all reactor workers join before restoring `MemcpyBatchAsync`.
  kvikio::test::ScopedMemcpyBatchAsyncFault batch_counter;

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 128UL << 10;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  // 1. Dual-target 16-chunk scatter read with on_chunk_ready on named stream: 0 allocations.
  {
    constexpr kx::ByteRange dev_rng{123, 60'000};
    std::memset(host_buf.data(), 0xEE, total_bytes);
    fill_device_sync(dev_buf.data(), 0xAA, dev_rng.size);

    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_bytes}, nullptr, chunks, dev_buf.data(), 42, dev_rng}}};
    std::atomic<std::size_t> ready_events{0};
    kx::ReadyChunkCallback const cb{+[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
                                      static_cast<std::atomic<std::size_t>*>(ud)->fetch_add(
                                        batch.size(), std::memory_order_relaxed);
                                    },
                                    &ready_events};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    batch_counter.script.reset_counters();
    std::atomic<int> done{0};
    std::size_t got{0};
    std::size_t allocs = 0;
    bool completed     = false;
    {
      CountScope scope;
      auto op =
        stdexec::connect(context.batch_read(object, slices, ropts, cb), FlagReceiver{&done, &got});
      kvikio::detail::ScopeExit drain_on_timeout([&]() noexcept {
        if (done.load(std::memory_order_acquire) == 0) {
          scope.stop();
          drain_context_and_wait_flag(context, done);
        }
      });
      stdexec::start(op);
      completed = wait_flag(done);
      allocs    = scope.count();
      scope.stop();
    }
    ASSERT_TRUE(completed) << "timed out waiting for dual-target 16-chunk read";
    ASSERT_EQ(done.load(), 1);
    EXPECT_EQ(got, total_bytes);
    EXPECT_EQ(ready_events.load(), num_chunks + 1);
    EXPECT_EQ(allocs, 0U);
    if (batch_counter.has_batch_api()) { EXPECT_GE(batch_counter.script.total_calls.load(), 1U); }
    EXPECT_TRUE(kvikio::test::holds_pattern(host_buf.data(), 0, total_bytes));
    EXPECT_TRUE(kvikio::test::holds_pattern(
      copy_device_elsewhere(dev_buf.data(), dev_rng.size).data(), dev_rng.offset, dev_rng.size));
  }

  // 2. Legacy stream pure-device read (`cuMemcpyAsync` fallback path): 0 allocations.
  {
    fill_device_sync(dev_buf.data(), 0xBB, total_bytes);

    kx::ReadOptions ropts;
    ropts.stream    = CU_STREAM_LEGACY;
    ropts.device_id = 0;

    batch_counter.script.reset_counters();
    std::atomic<int> done{0};
    std::size_t got{0};
    std::size_t allocs = 0;
    bool completed     = false;
    {
      CountScope scope;
      auto op = stdexec::connect(
        context.read(object, {{0, total_bytes}, nullptr, {}, dev_buf.data()}, ropts),
        FlagReceiver{&done, &got});
      kvikio::detail::ScopeExit drain_on_timeout([&]() noexcept {
        if (done.load(std::memory_order_acquire) == 0) {
          scope.stop();
          drain_context_and_wait_flag(context, done);
        }
      });
      stdexec::start(op);
      completed = wait_flag(done);
      allocs    = scope.count();
      scope.stop();
    }
    ASSERT_TRUE(completed) << "timed out waiting for legacy stream pure-device read";
    ASSERT_EQ(done.load(), 1);
    EXPECT_EQ(got, total_bytes);
    EXPECT_EQ(allocs, 0U);
    EXPECT_EQ(batch_counter.script.total_calls.load(), 0U);
    EXPECT_TRUE(kvikio::test::holds_pattern(
      copy_device_elsewhere(dev_buf.data(), total_bytes).data(), 0, total_bytes));
  }
}

TEST_F(IoGpuAllocTest, dual_target_64_block_scatter_short_read_zero_alloc)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  constexpr std::size_t num_blocks  = 64;
  constexpr std::size_t block_bytes = 256UL << 10;
  constexpr std::size_t total_bytes = num_blocks * block_bytes;  // 16 MiB
  kvikio::test::PatternFile const file{total_bytes};
  ScopedPinnedBuffer host_buf{total_bytes, 0xEE};
  ScopedDeviceBuffer const dev_buf{total_bytes};
  fill_device_sync(dev_buf.data(), 0xAA, total_bytes);

  std::vector<kx::HostChunk> chunks;
  chunks.reserve(num_blocks);
  for (std::size_t i = 0; i < num_blocks; ++i) {
    chunks.push_back({{i * block_bytes, block_bytes}, host_buf.data() + i * block_bytes, i});
  }

  kvikio::test::ScopedMemcpyBatchAsyncFault batch_counter;

  auto const local_file = kd::LocalFile::open_read(file.path(), true);
  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.submission_cap      = (total_bytes / 2) + 4096;  // forces >= 2 read SQEs across 64 iovecs
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-gpu-alloc-64dt"};
  reactor.start();

  std::array<kx::ReadSlice, 1> const slices{
    {{{0, total_bytes}, nullptr, chunks, dev_buf.data(), 64}}};
  DirectAllocRequest req;
  kd::RequestNode node{};
  kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

  req.reset(total_bytes);
  node.init(req,
            *local_file,
            nullptr,
            slices.data(),
            0,
            1,
            total_bytes,
            1,
            kx::IoPriority::HIGH,
            0,
            stream.stream);

  batch_counter.script.reset_counters();
  g_read_sqes_submitted.store(0, std::memory_order_relaxed);
  std::size_t allocs = 0;
  bool completed     = false;
  {
    CountScope scope;
    reactor.enqueue(&node);
    completed = wait_flag(req.done);
    allocs    = scope.count();
    scope.stop();
    if (!completed) { reactor.shutdown(); }
  }
  ASSERT_TRUE(completed) << "timed out waiting for 64-block dual-target scatter short-read";
  ASSERT_EQ(req.done.load(), 1);
  EXPECT_EQ(allocs, 0U) << "64-block dual-target scatter short-read allocated";
  EXPECT_GE(g_read_sqes_submitted.load(), 2U);
  if (batch_counter.has_batch_api()) { EXPECT_GE(batch_counter.script.total_calls.load(), 1U); }
  reactor.shutdown();

  EXPECT_TRUE(kvikio::test::holds_pattern(host_buf.data(), 0, total_bytes));
  auto const landed = copy_device_elsewhere(dev_buf.data(), total_bytes);
  EXPECT_TRUE(kvikio::test::holds_pattern(landed.data(), 0, total_bytes));
}

TEST_F(IoGpuAllocTest,
       dual_target_65_block_scatter_spills_once_then_reuses_zero_alloc_and_iov_max_boundary)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  kvikio::test::ScopedMemcpyBatchAsyncFault batch_counter;

  // Part 1: 65-block pinned dual-target scatter exceeds slot's 64-entry pre-reservation.
  // Submit #1 spills once (allocs >= 1); Submit #2 reuses the grown LIFO slot with 0 allocations.
  {
    constexpr std::size_t num_blocks  = 65;
    constexpr std::size_t block_bytes = 16UL << 10;
    constexpr std::size_t total_bytes = num_blocks * block_bytes;
    kvikio::test::PatternFile const file{total_bytes};
    ScopedPinnedBuffer host_buf{total_bytes, 0xEE};
    ScopedDeviceBuffer const dev_buf{total_bytes};

    std::vector<kx::HostChunk> chunks;
    chunks.reserve(num_blocks);
    for (std::size_t i = 0; i < num_blocks; ++i) {
      chunks.push_back({{i * block_bytes, block_bytes}, host_buf.data() + i * block_bytes, i});
    }

    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-gpu-alloc-65dt"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_bytes}, nullptr, chunks, dev_buf.data(), 65}}};
    DirectAllocRequest req;
    kd::RequestNode node{};
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

    auto run_once = [&](std::uint8_t fill_byte, std::size_t& out_allocs) {
      std::memset(host_buf.data(), fill_byte, total_bytes);
      fill_device_sync(dev_buf.data(), fill_byte, total_bytes);
      req.reset(total_bytes);
      node.init(req,
                *local_file,
                nullptr,
                slices.data(),
                0,
                1,
                total_bytes,
                1,
                kx::IoPriority::HIGH,
                0,
                stream.stream);
      bool completed = false;
      {
        CountScope scope;
        reactor.enqueue(&node);
        completed  = wait_flag(req.done);
        out_allocs = scope.count();
        scope.stop();
        if (!completed) { reactor.shutdown(); }
      }
      ASSERT_TRUE(completed) << "timed out waiting for 65-block dual-target scatter";
      ASSERT_EQ(req.done.load(), 1);
    };

    std::size_t first_allocs  = 0;
    std::size_t second_allocs = 0;
    ASSERT_NO_FATAL_FAILURE(run_once(0xAA, first_allocs));
    EXPECT_GT(first_allocs, 0U)
      << "first 65-block dual-target submit should spill slot iovecs once";
    EXPECT_TRUE(kvikio::test::holds_pattern(host_buf.data(), 0, total_bytes));
    EXPECT_TRUE(kvikio::test::holds_pattern(
      copy_device_elsewhere(dev_buf.data(), total_bytes).data(), 0, total_bytes));

    ASSERT_NO_FATAL_FAILURE(run_once(0xBB, second_allocs));
    EXPECT_EQ(second_allocs, 0U)
      << "second 65-block dual-target submit must reuse grown slot with 0 allocations";
    EXPECT_TRUE(kvikio::test::holds_pattern(host_buf.data(), 0, total_bytes));
    EXPECT_TRUE(kvikio::test::holds_pattern(
      copy_device_elsewhere(dev_buf.data(), total_bytes).data(), 0, total_bytes));
    reactor.shutdown();
  }

  // Part 2: IOV_MAX boundary verification — (IOV_MAX + 5) x 4 KiB pinned dual-target chunks must
  // split cleanly across >= 2 READV SQEs with max iovcnt == IOV_MAX and exact host + GPU bytes.
  {
    constexpr std::size_t iov_max     = static_cast<std::size_t>(IOV_MAX);
    constexpr std::size_t num_chunks  = iov_max + 5;
    constexpr std::size_t chunk_bytes = 4096;
    constexpr std::size_t total_bytes = num_chunks * chunk_bytes;
    kvikio::test::PatternFile const file{total_bytes};
    ScopedPinnedBuffer host_buf{total_bytes, 0xEE};
    ScopedDeviceBuffer const dev_buf{total_bytes};
    fill_device_sync(dev_buf.data(), 0xCC, total_bytes);

    std::vector<kx::HostChunk> chunks;
    chunks.reserve(num_chunks);
    for (std::size_t i = 0; i < num_chunks; ++i) {
      chunks.push_back({{i * chunk_bytes, chunk_bytes}, host_buf.data() + i * chunk_bytes, i});
    }

    auto const local_file = kd::LocalFile::open_read(file.path(), true);
    auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1);
    kd::ReactorConfig cfg;
    cfg.use_direct_io       = true;
    cfg.device_id           = 0;
    cfg.staging_blocks      = staging.blocks_for_reactor(0);
    cfg.staging_block_bytes = staging.block_bytes();
    kd::IoUringReactor reactor{cfg, "kv-gpu-alloc-iovmax"};
    reactor.start();

    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_bytes}, nullptr, chunks, dev_buf.data(), 1029}}};
    DirectAllocRequest req;
    kd::RequestNode node{};
    kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

    req.reset(total_bytes);
    node.init(req,
              *local_file,
              nullptr,
              slices.data(),
              0,
              1,
              total_bytes,
              1,
              kx::IoPriority::HIGH,
              0,
              stream.stream);

    batch_counter.script.reset_counters();
    g_read_sqes_submitted.store(0, std::memory_order_relaxed);
    g_max_readv_iovcnt.store(0, std::memory_order_relaxed);
    reactor.enqueue(&node);
    bool const completed = wait_flag(req.done);
    if (!completed) { reactor.shutdown(); }
    ASSERT_TRUE(completed) << "timed out waiting for IOV_MAX + 5 dual-target scatter";
    ASSERT_EQ(req.done.load(), 1);
    EXPECT_GE(g_read_sqes_submitted.load(), 2U);
    EXPECT_EQ(g_max_readv_iovcnt.load(), iov_max);
    if (batch_counter.has_batch_api()) { EXPECT_GE(batch_counter.script.total_calls.load(), 2U); }
    reactor.shutdown();

    EXPECT_TRUE(kvikio::test::holds_pattern(host_buf.data(), 0, total_bytes));
    auto const landed = copy_device_elsewhere(dev_buf.data(), total_bytes);
    EXPECT_TRUE(kvikio::test::holds_pattern(landed.data(), 0, total_bytes));
  }
}

TEST_F(IoGpuAllocTest, parked_140_pageable_dual_target_requests_zero_alloc_in_device_tracker)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  // 140 concurrent pageable dual-target requests (> old 128-entry `_split_host_progress` limit),
  // each 9 * 4 KiB = 36 KiB on a 1-block (4 KiB) staged reactor. A gate pauses the worker before
  // any of the 140 requests starts so all 140 are queued simultaneously; since the reactor's
  // rotation quantum is 8 ops, every request expands 8 ops (32 KiB / 36 KiB) and rotates to the
  // back while holding both partial DEVICE and partial SPLIT_HOST state — proving peak concurrent
  // parked requests >= 129 (up to all 140) with 0 heap allocations and 0 leaked pool entries
  // across both contiguous `host_buffer` and scatter `staged_subchunk` slices.
  constexpr std::size_t num_requests = 140;
  constexpr std::size_t block_bytes  = 4096;
  constexpr std::size_t slice_bytes  = 9 * block_bytes;  // 36 KiB (> 8-op rotation quantum)
  constexpr std::size_t file_bytes   = 1UL << 20;        // 1 MiB
  kvikio::test::PatternFile const file{file_bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_bytes, block_bytes}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();
  kd::IoUringReactor reactor{cfg, "kv-gpu-alloc-parked"};
  reactor.start();

  struct CountingObserver final : kd::SliceObserver {
    std::atomic<std::size_t> host_ready{0};
    std::atomic<std::size_t> device_ready{0};
    std::atomic<std::size_t> combined_batches{0};

    void on_slice_progress(
      std::size_t, kx::ReadSlice const&, kx::ByteRange, kd::ChunkRange, bool) noexcept override
    {
    }
    void on_ready_batch(std::span<kx::ReadyChunk const> batch) noexcept override
    {
      bool saw_host   = false;
      bool saw_device = false;
      for (auto const& rc : batch) {
        if (rc.memory_kind == kx::MemoryKind::HOST) {
          host_ready.fetch_add(1, std::memory_order_relaxed);
          saw_host = true;
        } else if (rc.memory_kind == kx::MemoryKind::DEVICE) {
          device_ready.fetch_add(1, std::memory_order_relaxed);
          saw_device = true;
        }
      }
      if (saw_host && saw_device) { combined_batches.fetch_add(1, std::memory_order_relaxed); }
    }
  };

  // Worker-pause gate so all 140 requests land in the reactor inbox before request 0 expands op 1.
  struct WorkerGateObserver final : kd::SliceObserver {
    std::atomic<bool> entered{false};
    std::atomic<bool> release{false};

    void wait_gate() noexcept
    {
      entered.store(true, std::memory_order_release);
      while (!release.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }

    void on_slice_progress(
      std::size_t, kx::ReadSlice const&, kx::ByteRange, kd::ChunkRange, bool) noexcept override
    {
      wait_gate();
    }
    void on_ready_batch(std::span<kx::ReadyChunk const>) noexcept override { wait_gate(); }
  };

  // Pre-allocate all caller host/device buffers and request states BEFORE declaring `stop_reactor`
  // so `reactor.shutdown()` ALWAYS completes before any node/request/buffer is destroyed (P1-10).
  std::vector<std::uint8_t> pageable_host(num_requests * slice_bytes, 0xCC);
  ScopedDeviceBuffer const dev_buf{num_requests * slice_bytes};
  fill_device_sync(dev_buf.data(), 0xDD, num_requests * slice_bytes);

  std::vector<kx::HostChunk> chunks(num_requests);
  std::vector<kx::ReadSlice> slices(num_requests);
  std::vector<DirectAllocRequest> reqs(num_requests);
  std::vector<CountingObserver> observers(num_requests);
  std::vector<kd::RequestNode> nodes(num_requests);
  std::vector<std::size_t> offsets(num_requests);

  std::vector<std::uint8_t> gate_host(block_bytes, 0);
  kx::ReadSlice const gate_slice{{0, block_bytes}, gate_host.data(), {}, nullptr, 777};
  DirectAllocRequest gate_req;
  WorkerGateObserver gate_observer;
  kd::RequestNode gate_node{};

  struct ParkedPeakState {
    kd::RequestNode const* nodes{nullptr};
    DirectAllocRequest const* reqs{nullptr};
    std::size_t num_requests{0};
    std::size_t peak_both{0};
    std::size_t peak_contiguous{0};
    std::size_t peak_scatter{0};
  };
  ParkedPeakState parked_state{nodes.data(), reqs.data(), num_requests, 0, 0, 0};

  // Declared AFTER all request/buffer/hook state so teardown ALWAYS stops the worker first.
  kvikio::detail::ScopeExit stop_reactor([&]() noexcept {
    gate_observer.release.store(true, std::memory_order_release);
    reactor.shutdown();
    g_read_sqe_hook.store(nullptr, std::memory_order_release);
    g_read_sqe_hook_ctx.store(nullptr, std::memory_order_relaxed);
  });

  for (std::size_t i = 0; i < num_requests; ++i) {
    offsets[i]      = ((i * 7U) % ((file_bytes - slice_bytes) / block_bytes)) * block_bytes;
    auto* host_ptr  = pageable_host.data() + i * slice_bytes;
    auto* dev_ptr   = static_cast<std::uint8_t*>(dev_buf.data()) + i * slice_bytes;
    bool const scat = (i % 2 == 1);
    if (scat) {
      chunks[i] = kx::HostChunk{{offsets[i], slice_bytes}, host_ptr, i};
      slices[i] = kx::ReadSlice{{offsets[i], slice_bytes},
                                nullptr,
                                std::span<kx::HostChunk const>{&chunks[i], 1},
                                dev_ptr,
                                i};
    } else {
      slices[i] = kx::ReadSlice{{offsets[i], slice_bytes}, host_ptr, {}, dev_ptr, i};
    }
    reqs[i].reset(slice_bytes);
    nodes[i].init(reqs[i],
                  *local_file,
                  &observers[i],
                  &slices[i],
                  0,
                  1,
                  slice_bytes,
                  1,
                  kx::IoPriority::HIGH,
                  0,
                  stream.stream);
  }

  // Warm up reactor/driver path with safe timeout destruction ordering (P1-10).
  ASSERT_TRUE(run_warmup_staged_read(reactor, *local_file, stream.stream, slice_bytes))
    << "warmup staged read timed out or failed";

  // Pause worker inside `gate_observer.on_ready_batch` so all 140 requests enqueue before any runs.
  gate_req.reset(block_bytes);
  gate_node.init(gate_req,
                 *local_file,
                 &gate_observer,
                 &gate_slice,
                 0,
                 1,
                 block_bytes,
                 1,
                 kx::IoPriority::HIGH,
                 0,
                 nullptr);
  reactor.enqueue(&gate_node);
  {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{15};
    while (!gate_observer.entered.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    if (!gate_observer.entered.load(std::memory_order_acquire)) {
      gate_observer.release.store(true, std::memory_order_release);
      reactor.shutdown();
      FAIL() << "timed out waiting for worker gate entry";
    }
  }

  // Install worker-thread peak-parked probe while the worker is deterministically paused at gate.
  auto const on_read_sqe = [](void* raw) noexcept {
    auto* const st                = static_cast<ParkedPeakState*>(raw);
    std::size_t active_both       = 0;
    std::size_t active_contiguous = 0;
    std::size_t active_scatter    = 0;
    for (std::size_t i = 0; i < st->num_requests; ++i) {
      if (st->reqs[i].done.load(std::memory_order_relaxed) != 0) { continue; }
      if (st->nodes[i].device_tracker.active_count() >= 2U) {
        ++active_both;
        if (i % 2 == 0) {
          ++active_contiguous;
        } else {
          ++active_scatter;
        }
      }
    }
    if (active_both > st->peak_both) { st->peak_both = active_both; }
    if (active_contiguous > st->peak_contiguous) { st->peak_contiguous = active_contiguous; }
    if (active_scatter > st->peak_scatter) { st->peak_scatter = active_scatter; }
  };
  g_read_sqe_hook_ctx.store(&parked_state, std::memory_order_relaxed);
  g_read_sqe_hook.store(on_read_sqe, std::memory_order_release);

  std::size_t allocs = 0;
  bool all_done      = true;
  {
    CountScope scope;
    for (std::size_t i = 0; i < num_requests; ++i) {
      reactor.enqueue(&nodes[i]);
    }
    gate_observer.release.store(true, std::memory_order_release);
    if (!wait_flag(gate_req.done)) { all_done = false; }
    for (std::size_t i = 0; all_done && i < num_requests; ++i) {
      if (!wait_flag(reqs[i].done)) {
        all_done = false;
        break;
      }
    }
    allocs = scope.count();
    scope.stop();
    if (!all_done) { reactor.shutdown(); }
  }
  ASSERT_TRUE(all_done) << "timed out waiting for 140 parked pageable dual-target requests";
  EXPECT_EQ(allocs, 0U)
    << "140 parked pageable dual-target requests must perform zero hot-path allocations";

  auto const gauges = reactor.take_gauges();
  EXPECT_EQ(gauges.slice_device_pool_in_use, 0U);
  reactor.shutdown();
  g_read_sqe_hook.store(nullptr, std::memory_order_release);
  g_read_sqe_hook_ctx.store(nullptr, std::memory_order_relaxed);

  // P2-5: prove peak concurrently parked distinct requests holding partial split-HOST + DEVICE
  // state strictly exceeded the old 128-entry limit across both contiguous and scatter paths.
  EXPECT_GE(parked_state.peak_both, 129U)
    << "expected >= 129 simultaneously parked distinct requests with split-HOST + DEVICE state";
  EXPECT_GE(parked_state.peak_contiguous, 65U);
  EXPECT_GE(parked_state.peak_scatter, 65U);

  auto const dev_copy = copy_device_elsewhere(dev_buf.data(), num_requests * slice_bytes);
  for (std::size_t i = 0; i < num_requests; ++i) {
    ASSERT_EQ(reqs[i].done.load(), 1) << "request " << i << " failed";
    EXPECT_EQ(observers[i].host_ready.load(), 1U) << "request " << i;
    EXPECT_EQ(observers[i].device_ready.load(), 1U) << "request " << i;
    EXPECT_EQ(observers[i].combined_batches.load(), 1U) << "request " << i;
    EXPECT_TRUE(
      kvikio::test::holds_pattern(pageable_host.data() + i * slice_bytes, offsets[i], slice_bytes))
      << "host mismatch on request " << i;
    EXPECT_TRUE(
      kvikio::test::holds_pattern(dev_copy.data() + i * slice_bytes, offsets[i], slice_bytes))
      << "device mismatch on request " << i;
  }
}

// P1-10: runs across ALL build variants (Release, Debug, ASan, TSan) to prove warmup timeout
// shuts down and joins the reactor worker BEFORE any warmup request/node/descriptor/buffer
// object is destroyed, reporting only the original timeout with zero UAF.
TEST(IoGpuAllocLifetimeTest,
     p1_10_warmup_timeout_shuts_down_reactor_before_destroying_warmup_objects)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  constexpr std::size_t block_bytes = 4096;
  constexpr std::size_t slice_bytes = 4 * block_bytes;
  kvikio::test::PatternFile const file{slice_bytes * 4};
  auto const local_file = kd::LocalFile::open_read(file.path(), true);

  auto staging = kd::HostStagingPool::allocate(kx::HostStagingOptions{block_bytes, block_bytes}, 1);
  kd::ReactorConfig cfg;
  cfg.use_direct_io       = true;
  cfg.device_id           = 0;
  cfg.staging_blocks      = staging.blocks_for_reactor(0);
  cfg.staging_block_bytes = staging.block_bytes();

  WarmupLifetimeLog log;
  struct RecordingExitListener final : kd::WorkerExitListener {
    WarmupLifetimeLog* log{nullptr};
    void worker_exited() noexcept override
    {
      log->worker_exited_seq.store(log->seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                                   std::memory_order_release);
    }
  };
  RecordingExitListener exit_listener;
  exit_listener.log = &log;

  kd::IoUringReactor reactor{cfg, "kv-p1-10-warm", &exit_listener};
  reactor.start();
  kvikio::detail::ScopeExit stop_reactor([&]() noexcept { reactor.shutdown(); });

  // Inject delay via a GPU StreamGate so the warmup H2D copy cannot finish before the short
  // timeout; release the gate ~60 ms AFTER `timeout_triggered` so `reactor.shutdown()` actively
  // waits for the worker thread to drain and exit while all warmup objects remain alive.
  StreamGate gate;
  gate.enqueue_on(stream.stream);
  ASSERT_TRUE(gate.wait_entered());
  std::atomic<bool> stop_releaser{false};
  std::thread releaser([&] {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (!log.timeout_triggered.load(std::memory_order_acquire) &&
           !stop_releaser.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds{5});
    }
    if (log.timeout_triggered.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds{60});
    }
    gate.release();
  });
  kvikio::detail::ScopeExit join_releaser([&]() noexcept {
    stop_releaser.store(true, std::memory_order_release);
    gate.release();
    if (releaser.joinable()) { releaser.join(); }
  });

  bool const ok = run_warmup_staged_read(
    reactor, *local_file, stream.stream, slice_bytes, std::chrono::milliseconds{50}, &log);
  EXPECT_FALSE(ok) << "expected injected delay to trigger warmup timeout";
  EXPECT_TRUE(log.timeout_triggered.load(std::memory_order_acquire));

  // Worker MUST have exited BEFORE ANY warmup object (`warm_node`..`warm_host`) was destroyed!
  auto const worker_seq = log.worker_exited_seq.load(std::memory_order_acquire);
  ASSERT_GT(worker_seq, 0U);
  EXPECT_GT(log.node_destroyed_seq.load(std::memory_order_acquire), worker_seq);
  EXPECT_GT(log.req_destroyed_seq.load(std::memory_order_acquire), worker_seq);
  EXPECT_GT(log.slice_destroyed_seq.load(std::memory_order_acquire), worker_seq);
  EXPECT_GT(log.dev_destroyed_seq.load(std::memory_order_acquire), worker_seq);
  EXPECT_GT(log.host_destroyed_seq.load(std::memory_order_acquire), worker_seq);
}

// P1-17: runs across ALL build variants (Release, Debug, ASan, TSan) and CI to prove that when
// both the read wait AND the `context.close()` wait time out while an H2D copy is still behind a
// StreamGate, `drain_context_and_wait_flag` keeps `op`, `done`, `slices`, and callback state alive
// until terminal completion lands, strictly enforcing `close_timeout < gate_release < completion <
// op < slices < cb_state`.
TEST(IoGpuAllocLifetimeTest,
     p1_17_context_close_timeout_keeps_op_and_descriptors_alive_until_completion)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  constexpr std::size_t bytes = 64UL << 10;
  kvikio::test::PatternFile const file{bytes};
  ScopedDeviceBuffer const dev_buf{bytes};

  std::atomic<int> seq{0};
  auto next_seq = [&]() noexcept { return seq.fetch_add(1, std::memory_order_acq_rel) + 1; };
  std::atomic<int> close_timeout_seq{0};
  std::atomic<int> gate_released_seq{0};
  std::atomic<int> completion_seq{0};
  std::atomic<int> op_seq{0};
  std::atomic<int> slices_seq{0};
  std::atomic<int> cb_state_seq{0};
  std::atomic<bool> stop_releaser{false};
  bool completed_in_time{true};
  int final_done{0};

  StreamGate gate;
  std::thread releaser;
  {
    kvikio::test::ScopedEventRecordFault ev_record_obs;
    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = bytes;
    opts.host_staging.budget_bytes = bytes;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    releaser = std::thread([&] {
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
      while (close_timeout_seq.load(std::memory_order_acquire) == 0 &&
             !stop_releaser.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{2});
      }
      std::this_thread::sleep_for(std::chrono::milliseconds{20});
      gate_released_seq.store(next_seq(), std::memory_order_release);
      gate.release();
    });
    kvikio::detail::ScopeExit release_and_join([&]() noexcept {
      stop_releaser.store(true, std::memory_order_release);
      gate.release();
      if (releaser.joinable()) { releaser.join(); }
    });

    struct CbState {
      std::atomic<int> done{0};
      std::size_t got{0};
      std::atomic<std::size_t> ready_events{0};
      std::atomic<int>* seq;
      std::atomic<int>* out_seq;
      int* final_done;
      ~CbState() noexcept
      {
        *final_done = done.load(std::memory_order_acquire);
        out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1, std::memory_order_release);
      }
    } cb_state{{0}, 0, {0}, &seq, &cb_state_seq, &final_done};

    struct TrackedSlices {
      std::array<kx::ReadSlice, 1> data;
      std::atomic<int>* seq;
      std::atomic<int>* out_seq;
      ~TrackedSlices() noexcept
      {
        out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1, std::memory_order_release);
      }
    } slices{{{{{0, bytes}, nullptr, {}, dev_buf.data(), 77}}}, &seq, &slices_seq};

    kx::ReadyChunkCallback const cb{+[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
                                      static_cast<CbState*>(ud)->ready_events.fetch_add(
                                        batch.size(), std::memory_order_relaxed);
                                    },
                                    &cb_state};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    {
      kvikio::detail::ScopeExit on_op_dtor([&]() noexcept {
        op_seq.store(seq.fetch_add(1, std::memory_order_acq_rel) + 1, std::memory_order_release);
      });
      auto op =
        stdexec::connect(context.batch_read(object, slices.data, ropts, cb),
                         StampedFlagReceiver{&cb_state.done, &cb_state.got, &seq, &completion_seq});
      kvikio::detail::ScopeExit drain_on_timeout([&]() noexcept {
        if (cb_state.done.load(std::memory_order_acquire) == 0) {
          drain_context_and_wait_flag(
            context, cb_state.done, std::chrono::milliseconds{40}, &seq, &close_timeout_seq);
        }
      });
      stdexec::start(op);

      auto const ev_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (ev_record_obs.script.completed_calls.load(std::memory_order_acquire) == 0 &&
             std::chrono::steady_clock::now() < ev_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
      ASSERT_GE(ev_record_obs.script.completed_calls.load(std::memory_order_acquire), 1U);
      completed_in_time = wait_flag(cb_state.done, std::chrono::milliseconds{30});
    }
    releaser.join();
  }

  EXPECT_FALSE(completed_in_time);
  EXPECT_EQ(final_done, 1);
  EXPECT_GT(close_timeout_seq.load(std::memory_order_acquire), 0);
  EXPECT_LT(close_timeout_seq.load(std::memory_order_acquire),
            gate_released_seq.load(std::memory_order_acquire));
  EXPECT_LT(gate_released_seq.load(std::memory_order_acquire),
            completion_seq.load(std::memory_order_acquire));
  EXPECT_LT(completion_seq.load(std::memory_order_acquire), op_seq.load(std::memory_order_acquire));
  EXPECT_LT(op_seq.load(std::memory_order_acquire), slices_seq.load(std::memory_order_acquire));
  EXPECT_LT(slices_seq.load(std::memory_order_acquire),
            cb_state_seq.load(std::memory_order_acquire));
}
