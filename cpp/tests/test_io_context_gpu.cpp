/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Black-box public-API GPU tests for kvikio::experimental::IoContext (host staging pools,
// per-GPU reactor groups, device routing, and GPU read contracts across the libkvikio.so boundary).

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
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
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

#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

namespace kx = kvikio::experimental;
using kvikio::test::AlignedBuffer;
using kvikio::test::fill_device_async;
using kvikio::test::has_cuda_gpu;
using kvikio::test::holds_pattern;
using kvikio::test::PatternFile;
using kvikio::test::ScopedDeviceBuffer;
using kvikio::test::ScopedPrimaryContext;
using kvikio::test::ScopedStream;
using kvikio::test::StreamGate;

namespace {

/// Copy device bytes back on a separate non-blocking stream so reading does not implicitly wait on
/// the stream that performed the H2D copy.
[[nodiscard]] std::vector<std::uint8_t> copy_device_elsewhere(void const* dev_ptr,
                                                              std::size_t bytes)
{
  ScopedStream other;
  return kvikio::test::copy_device_to_host(dev_ptr, bytes, other.stream);
}

using kvikio::test::GuardedReadResult;
using kvikio::test::ManualBytesReceiver;
using kvikio::test::run_borrowed_batch_read;
using kvikio::test::run_guarded_read;
using kvikio::test::run_guarded_sender;
using kvikio::test::ScopedContextOpDrain;

/// Spawn a thread that keeps @p gate closed until @p signal becomes non-zero (or @p stop is set /
/// @p fallback_timeout expires), optionally waits @p post_signal_delay, stamps
/// @p gate_released_seq, and releases @p gate.
[[nodiscard]] std::thread launch_signal_gated_releaser(
  StreamGate& gate,
  std::atomic<int> const& signal,
  std::atomic<bool> const& stop,
  std::atomic<int>& seq,
  std::atomic<int>& gate_released_seq,
  std::chrono::milliseconds post_signal_delay = std::chrono::milliseconds{0},
  std::chrono::milliseconds fallback_timeout  = std::chrono::seconds{10})
{
  return std::thread(
    [&gate, &signal, &stop, &seq, &gate_released_seq, post_signal_delay, fallback_timeout] {
      auto const deadline = std::chrono::steady_clock::now() + fallback_timeout;
      while (signal.load(std::memory_order_acquire) == 0 && !stop.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{2});
      }
      if (post_signal_delay.count() > 0 && !stop.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(post_signal_delay);
      }
      gate_released_seq.store(seq.fetch_add(1, std::memory_order_acq_rel) + 1,
                              std::memory_order_release);
      gate.release();
    });
}

class IoContextGpuTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  }
};

}  // namespace

TEST_F(IoContextGpuTest,
       staging_enabled_context_reports_exact_bytes_and_routes_mixed_reactor_groups)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  kvikio::test::ScopedDeviceBuffer const d_buf{8192};

  PatternFile const file{16384};
  AlignedBuffer host_buf{8192};

  // 1. Flat self-allocated staging context: planned == actual, host reads succeed, unstarted
  //    device sender has no side effects, started device read completes with exact pattern.
  {
    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 2;
    opts.host_staging.block_bytes  = 64UL << 10;
    opts.host_staging.budget_bytes = 128UL << 10;
    auto const planned             = kx::IoContext::planned_host_staging_bytes(opts);
    EXPECT_EQ(planned, 256UL << 10);

    kx::IoContext context{opts};
    EXPECT_EQ(context.host_staging_bytes(), planned);
    auto const object = context.open(file.path());

    // Host read succeeds normally on a staging-enabled context.
    auto const host_res = run_guarded_read(context, object, {{0, 8192}, host_buf.data()});
    ASSERT_TRUE(host_res.completed_in_time);
    ASSERT_TRUE(host_res.outcome.succeeded()) << host_res.outcome.what();
    EXPECT_EQ(*host_res.outcome.value, 8192U);
    EXPECT_TRUE(holds_pattern(host_buf.data(), 0, 8192));

    // Unstarted device read with device_id = -1 and CU_STREAM_PER_THREAD has zero side effects.
    {
      kx::ReadOptions dev_opts;
      dev_opts.stream    = CU_STREAM_PER_THREAD;
      dev_opts.device_id = -1;
      auto sender        = context.read(object, {{0, 4096}, nullptr, {}, d_buf.data()}, dev_opts);
      (void)sender;
    }

    // Started device read resolves device/stream and lands exact file bytes on GPU.
    {
      fill_device_async(d_buf.data(), 0xAA, 4096, CU_STREAM_PER_THREAD);
      kx::ReadOptions dev_opts;
      dev_opts.stream    = CU_STREAM_PER_THREAD;
      dev_opts.device_id = -1;
      auto const dev_res =
        run_guarded_read(context, object, {{0, 4096}, nullptr, {}, d_buf.data()}, dev_opts);
      ASSERT_TRUE(dev_res.completed_in_time);
      ASSERT_TRUE(dev_res.outcome.succeeded()) << dev_res.outcome.what();
      EXPECT_EQ(*dev_res.outcome.value, 4096U);
      auto const landed = copy_device_elsewhere(d_buf.data(), 4096);
      EXPECT_TRUE(holds_pattern(landed.data(), 0, 4096));
    }
  }

  // 2. Grouped context with mixed staging (GPU 0 staged with caller blocks, GPU 1 host-only):
  //    verifies per-group staging accounting and synchronous ENOTSUP for host-only groups.
  {
    constexpr std::size_t blk_bytes = 64UL << 10;
    std::array<void*, 2> ext_blocks{};
    for (auto& blk : ext_blocks) {
      ASSERT_EQ(cuda.MemHostAlloc(&blk, blk_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
    }
    auto owner = std::shared_ptr<void const>(new int{1}, [ext_blocks](void const* p) noexcept {
      delete static_cast<int const*>(p);
      try {
        auto& api = kvikio::cudaAPI::instance();
        for (void* blk : ext_blocks) {
          if (blk != nullptr) { (void)api.MemFreeHost(blk); }
        }
      } catch (...) {
      }
    });

    kx::IoContextOptions opts;
    kx::ReactorGroup g0;
    g0.device_id                  = 0;
    g0.num_read_reactors          = 2;
    g0.num_write_reactors         = 0;
    g0.host_staging               = kx::HostStagingOptions{};
    g0.host_staging->block_bytes  = blk_bytes;
    g0.host_staging->blocks       = {ext_blocks[0], ext_blocks[1]};
    g0.host_staging->blocks_owner = owner;

    kx::ReactorGroup g1;
    g1.device_id         = 1;
    g1.num_read_reactors = 1;
    // Inherits top-level host_staging (budget_bytes = 0) -> host-only group.

    opts.reactor_groups.push_back(std::move(g0));
    opts.reactor_groups.push_back(std::move(g1));

    auto const planned = kx::IoContext::planned_host_staging_bytes(opts);
    EXPECT_EQ(planned, 2 * blk_bytes);

    kx::IoContext context{opts};
    EXPECT_EQ(context.host_staging_bytes(), planned);
    auto const object = context.open(file.path());

    // GPU 1 has no staging -> synchronous ENOTSUP.
    kx::ReadOptions gpu1_opts;
    gpu1_opts.device_id = 1;
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)context.read(object, {{0, 4096}, nullptr, {}, d_buf.data()}, gpu1_opts); },
      std::errc::not_supported));

    // GPU 0 has staged read reactors -> completes with exact pattern on GPU.
    fill_device_async(d_buf.data(), 0x55, 4096, nullptr);
    kx::ReadOptions gpu0_opts;
    gpu0_opts.device_id = 0;
    auto const res0 =
      run_guarded_read(context, object, {{4096, 4096}, nullptr, {}, d_buf.data()}, gpu0_opts);
    ASSERT_TRUE(res0.completed_in_time);
    ASSERT_TRUE(res0.outcome.succeeded()) << res0.outcome.what();
    EXPECT_EQ(*res0.outcome.value, 4096U);
    auto const landed0 = copy_device_elsewhere(d_buf.data(), 4096);
    EXPECT_TRUE(holds_pattern(landed0.data(), 4096, 4096));

    // Host read spreads across the grouped read reactors cleanly.
    auto const host_res = run_guarded_read(context, object, {{0, 8192}, host_buf.data()});
    ASSERT_TRUE(host_res.completed_in_time);
    ASSERT_TRUE(host_res.outcome.succeeded()) << host_res.outcome.what();
    EXPECT_EQ(*host_res.outcome.value, 8192U);
    EXPECT_TRUE(holds_pattern(host_buf.data(), 0, 8192));
  }

  // 3. Write-only staged group on GPU 0 (num_read_reactors == 0): reports exact staging bytes and
  //    synchronously rejects device reads with ENOTSUP.
  {
    constexpr std::size_t blk_bytes = 64UL << 10;
    kx::IoContextOptions opts;
    kx::ReactorGroup g0;
    g0.device_id          = 0;
    g0.num_read_reactors  = 0;
    g0.num_write_reactors = 1;
    g0.host_staging       = kx::HostStagingOptions{blk_bytes, blk_bytes};
    opts.reactor_groups.push_back(std::move(g0));

    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), blk_bytes);
    kx::IoContext context{opts};
    EXPECT_EQ(context.host_staging_bytes(), blk_bytes);
    auto const object = context.open(file.path());

    kx::ReadOptions gpu0_opts;
    gpu0_opts.device_id = 0;
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)context.read(object, {{0, 4096}, nullptr, {}, d_buf.data()}, gpu0_opts); },
      std::errc::not_supported));
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)context.read(object, {{0, 4096}, host_buf.data()}); }, std::errc::not_supported));
  }
}

TEST_F(IoContextGpuTest, grouped_context_rejects_unmatched_device_id_synchronously_and_on_start)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  kvikio::test::ScopedDeviceBuffer const d_buf{4096};
  PatternFile const file{8192};
  std::array<kx::ReadSlice, 1> const dev_slices{
    kx::ReadSlice{{0, 4096}, nullptr, {}, d_buf.data()}};

  // 1. Grouped context with only GPU 0 configured: explicit unmatched device_id (e.g. 2) throws
  //    ENOTSUP synchronously on both read() and batch_read() instead of falling back to GPU 0.
  {
    constexpr std::size_t blk_bytes = 64UL << 10;
    kx::IoContextOptions opts;
    kx::ReactorGroup g0;
    g0.device_id         = 0;
    g0.num_read_reactors = 1;
    g0.host_staging      = kx::HostStagingOptions{blk_bytes, blk_bytes};
    opts.reactor_groups.push_back(std::move(g0));

    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    kx::ReadOptions unmatched_opts;
    unmatched_opts.device_id = 2;
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)context.read(object, dev_slices[0], unmatched_opts); },
      std::errc::not_supported));
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)context.batch_read(object, dev_slices, unmatched_opts); },
      std::errc::not_supported));
  }

  int device_count = 0;
  ASSERT_EQ(cuda.DeviceGetCount(&device_count), CUDA_SUCCESS);

  // 2. Staged ReactorGroup targeting a non-existent device ordinal fails fast at IoContext
  //    construction across all 4 combinations: {active GPU 0 ctx, null ctx} x {external,
  //    self-alloc}, restoring the calling thread's CUDA context on failure.
  {
    constexpr std::size_t blk_bytes = 64UL << 10;
    int const invalid_device_id     = std::max(device_count, 999);
    void* ext_blk                   = nullptr;
    ASSERT_EQ(cuda.MemHostAlloc(&ext_blk, blk_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
    kvikio::detail::ScopeExit free_blk([&]() noexcept { (void)cuda.MemFreeHost(ext_blk); });

    auto const verify_invalid_device = [&](bool use_external, bool null_ctx) {
      SCOPED_TRACE(std::string(use_external ? "external" : "self_alloc") + "+" +
                   (null_ctx ? "null_ctx" : "active_ctx"));
      auto const run_check = [&] {
        CUcontext before_ctx{nullptr};
        ASSERT_EQ(cuda.CtxGetCurrent(&before_ctx), CUDA_SUCCESS);
        if (null_ctx) {
          ASSERT_EQ(before_ctx, nullptr);
        } else {
          ASSERT_NE(before_ctx, nullptr);
        }

        kx::IoContextOptions bad_opts;
        kx::ReactorGroup bad_group;
        bad_group.device_id         = invalid_device_id;
        bad_group.num_read_reactors = 1;
        if (use_external) {
          bad_group.host_staging              = kx::HostStagingOptions{};
          bad_group.host_staging->block_bytes = blk_bytes;
          bad_group.host_staging->blocks      = {ext_blk};
        } else {
          bad_group.host_staging = kx::HostStagingOptions{blk_bytes, blk_bytes};
        }
        bad_opts.reactor_groups.push_back(std::move(bad_group));

        try {
          kx::IoContext bad_ctx{bad_opts};
          ADD_FAILURE() << "expected CudaError for invalid staged ReactorGroup device_id";
        } catch (kx::CudaError const& e) {
          EXPECT_EQ(e.code(), CUDA_ERROR_INVALID_DEVICE);
        }

        CUcontext after_ctx{nullptr};
        ASSERT_EQ(cuda.CtxGetCurrent(&after_ctx), CUDA_SUCCESS);
        EXPECT_EQ(after_ctx, before_ctx);
      };

      if (null_ctx) {
        std::thread worker(run_check);
        worker.join();
      } else {
        run_check();
      }
    };

    for (bool const use_external : {true, false}) {
      for (bool const null_ctx : {false, true}) {
        verify_invalid_device(use_external, null_ctx);
      }
    }
  }

  // 3. Multi-GPU grouped context with only GPU 1 staged (via external portable blocks): explicit
  //    device_id = 0 fails synchronously with ENOTSUP, while device_id = -1 passes synchronous
  //    pre-check and fails via set_error(ENOTSUP) on start() once d_buf resolves to device 0.
  if (device_count >= 2) {
    constexpr std::size_t blk_bytes = 64UL << 10;
    void* ext_blk                   = nullptr;
    ASSERT_EQ(cuda.MemHostAlloc(&ext_blk, blk_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
    kvikio::detail::ScopeExit free_blk([&]() noexcept { (void)cuda.MemFreeHost(ext_blk); });

    kx::IoContextOptions opts;
    kx::ReactorGroup g1;
    g1.device_id                 = 1;
    g1.num_read_reactors         = 1;
    g1.host_staging              = kx::HostStagingOptions{};
    g1.host_staging->block_bytes = blk_bytes;
    g1.host_staging->blocks      = {ext_blk};
    opts.reactor_groups.push_back(std::move(g1));

    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    kx::ReadOptions explicit_dev0;
    explicit_dev0.device_id = 0;
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)context.read(object, dev_slices[0], explicit_dev0); }, std::errc::not_supported));
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)context.batch_read(object, dev_slices, explicit_dev0); },
      std::errc::not_supported));

    for (CUstream const stream : {static_cast<CUstream>(nullptr), CU_STREAM_PER_THREAD}) {
      kx::ReadOptions auto_dev;
      auto_dev.device_id = -1;
      auto_dev.stream    = stream;

      auto sender         = context.read(object, dev_slices[0], auto_dev);
      auto const read_res = run_guarded_sender(context, std::move(sender));
      ASSERT_TRUE(read_res.completed_in_time);
      ASSERT_EQ(read_res.outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
      EXPECT_EQ(read_res.outcome.error_code(), std::errc::not_supported) << read_res.outcome.what();

      auto batch_sender    = context.batch_read(object, dev_slices, auto_dev);
      auto const batch_res = run_guarded_sender(context, std::move(batch_sender));
      ASSERT_TRUE(batch_res.completed_in_time);
      ASSERT_EQ(batch_res.outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
      EXPECT_EQ(batch_res.outcome.error_code(), std::errc::not_supported)
        << batch_res.outcome.what();
    }
  }
}

TEST_F(IoContextGpuTest, grouped_context_rejects_duplicate_and_overlapping_external_staging_blocks)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t blk_64k  = 64UL << 10;
  constexpr std::size_t blk_128k = 128UL << 10;
  constexpr std::size_t slab_sz  = blk_128k + blk_64k;

  void* raw_slab = nullptr;
  ASSERT_EQ(cuda.MemHostAlloc(&raw_slab, slab_sz, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_slab([&]() noexcept { (void)cuda.MemFreeHost(raw_slab); });
  auto* const base = static_cast<std::uint8_t*>(raw_slab);

  auto make_two_groups = [](std::size_t b0, void* p0, std::size_t b1, void* p1) {
    kx::IoContextOptions opts;
    kx::ReactorGroup g0{0};
    g0.num_read_reactors         = 1;
    g0.host_staging              = kx::HostStagingOptions{};
    g0.host_staging->block_bytes = b0;
    g0.host_staging->blocks      = {p0};
    kx::ReactorGroup g1{1};
    g1.num_read_reactors         = 1;
    g1.host_staging              = kx::HostStagingOptions{};
    g1.host_staging->block_bytes = b1;
    g1.host_staging->blocks      = {p1};
    opts.reactor_groups          = {std::move(g0), std::move(g1)};
    return opts;
  };

  // Duplicate block across two groups.
  {
    auto const dup_opts = make_two_groups(blk_64k, base, blk_64k, base);
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(dup_opts), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{dup_opts}, std::invalid_argument);
  }

  // Partially overlapping blocks across two groups with different block_bytes (both orderings).
  {
    auto const overlap_a = make_two_groups(blk_128k, base, blk_64k, base + blk_64k);
    auto const overlap_b = make_two_groups(blk_64k, base + blk_64k, blk_128k, base);
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(overlap_a), std::invalid_argument);
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(overlap_b), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{overlap_a}, std::invalid_argument);
    EXPECT_THROW(kx::IoContext{overlap_b}, std::invalid_argument);
  }

  // Adjacent disjoint blocks across two groups with different block_bytes pass planning; full
  // IoContext construction succeeds on multi-GPU hosts and rejects invalid device 1 on 1-GPU hosts.
  {
    int device_count = 0;
    ASSERT_EQ(cuda.DeviceGetCount(&device_count), CUDA_SUCCESS);
    auto const disjoint = make_two_groups(blk_128k, base, blk_64k, base + blk_128k);
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(disjoint), slab_sz);
    if (device_count >= 2) {
      kx::IoContext context{disjoint};
      EXPECT_EQ(context.host_staging_bytes(), slab_sz);
    } else {
      EXPECT_THROW(kx::IoContext{disjoint}, kx::CudaError);
      // Adjacent disjoint blocks on GPU 0 succeed on single-GPU hosts.
      kx::IoContextOptions gpu0_disjoint;
      kx::ReactorGroup g0{0};
      g0.num_read_reactors         = 2;
      g0.host_staging              = kx::HostStagingOptions{};
      g0.host_staging->block_bytes = blk_64k;
      g0.host_staging->blocks      = {base, base + blk_64k};
      gpu0_disjoint.reactor_groups = {std::move(g0)};
      kx::IoContext context{gpu0_disjoint};
      EXPECT_EQ(context.host_staging_bytes(), 2 * blk_64k);
    }
  }
}

TEST_F(IoContextGpuTest,
       pure_device_read_covers_aligned_unaligned_eof_multiblock_multislice_and_chunk_ready)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t file_bytes = 300'123;
  PatternFile const file{file_bytes};
  ScopedStream stream;

  for (bool const use_direct_io : {true, false}) {
    SCOPED_TRACE(use_direct_io ? "direct_io=true" : "direct_io=false");

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 2;
    opts.io_uring.use_direct_io    = use_direct_io;
    opts.host_staging.block_bytes  = 64UL << 10;
    opts.host_staging.budget_bytes = 128UL << 10;  // 2 blocks per reactor -> exercises reuse

    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    kx::ReadOptions dev_opts;
    dev_opts.stream    = stream.stream;
    dev_opts.device_id = 0;

    // 1. Single reads: aligned, unaligned multi-block (> staging budget), and unaligned EOF tail.
    struct Case {
      std::size_t offset;
      std::size_t size;
    };
    std::array<Case, 3> const cases{{
      {0, 65536},
      {137, 150'000},
      {295'000, file_bytes - 295'000},
    }};
    for (auto const& c : cases) {
      kvikio::test::ScopedDeviceBuffer const d_buf{c.size};
      fill_device_async(d_buf.data(), 0xAA, c.size, stream.stream);
      auto const res = run_guarded_read(
        context, object, {{c.offset, c.size}, nullptr, {}, d_buf.data()}, dev_opts);
      ASSERT_TRUE(res.completed_in_time);
      ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
      EXPECT_EQ(*res.outcome.value, c.size);
      auto const landed = copy_device_elsewhere(d_buf.data(), c.size);
      EXPECT_TRUE(holds_pattern(landed.data(), c.offset, c.size));
    }

    // 2. Multi-slice batch_read (3 pure-device slices + 1 pure-host slice) with on_chunk_ready.
    kvikio::test::ScopedDeviceBuffer const d0{4096};
    kvikio::test::ScopedDeviceBuffer const d1{135'000};  // > 2 staging blocks, unaligned
    kvikio::test::ScopedDeviceBuffer const d2{5'123};    // EOF tail
    AlignedBuffer h_only{12'288};

    std::array<kx::ReadSlice, 4> const slices{{
      {{0, 4096}, nullptr, {}, d0.data(), 10},
      {{777, 135'000}, nullptr, {}, d1.data(), 20},
      {{file_bytes - 5'123, 5'123}, nullptr, {}, d2.data(), 30},
      {{4096, 12'288}, h_only.data(), {}, nullptr, 40},
    }};
    std::size_t const expected_total = 4096 + 135'000 + 5'123 + 12'288;

    struct LogState {
      std::mutex mutex;
      std::vector<kx::ReadyChunk> log;
    } state;
    kx::ReadyChunkCallback const cb{+[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
                                      auto* st = static_cast<LogState*>(ud);
                                      std::lock_guard lock(st->mutex);
                                      st->log.insert(st->log.end(), batch.begin(), batch.end());
                                    },
                                    &state};

    auto const batch_res = run_borrowed_batch_read(context, object, slices, dev_opts, cb);
    ASSERT_TRUE(batch_res.completed_in_time);
    ASSERT_TRUE(batch_res.outcome.succeeded()) << batch_res.outcome.what();
    EXPECT_EQ(*batch_res.outcome.value, expected_total);

    std::array<int, 4> host_counts{};
    std::array<int, 4> dev_counts{};
    for (auto const& r : state.log) {
      ASSERT_LT(r.slice_index, slices.size());
      EXPECT_EQ(r.id, slices[r.slice_index].id);
      EXPECT_EQ(r.range.offset, slices[r.slice_index].range.offset);
      EXPECT_EQ(r.range.size, slices[r.slice_index].range.size);
      if (r.memory_kind == kx::MemoryKind::HOST) {
        ++host_counts[r.slice_index];
        EXPECT_EQ(r.data, slices[r.slice_index].host_buffer);
      } else {
        ++dev_counts[r.slice_index];
        EXPECT_EQ(r.data, slices[r.slice_index].device_buffer);
      }
    }
    EXPECT_EQ(dev_counts[0], 1);
    EXPECT_EQ(dev_counts[1], 1);
    EXPECT_EQ(dev_counts[2], 1);
    EXPECT_EQ(dev_counts[3], 0);
    EXPECT_EQ(host_counts[0], 0);
    EXPECT_EQ(host_counts[1], 0);
    EXPECT_EQ(host_counts[2], 0);
    EXPECT_EQ(host_counts[3], 1);

    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d0.data(), 4096).data(), 0, 4096));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d1.data(), 135'000).data(), 777, 135'000));
    EXPECT_TRUE(
      holds_pattern(copy_device_elsewhere(d2.data(), 5'123).data(), file_bytes - 5'123, 5'123));
    EXPECT_TRUE(holds_pattern(h_only.data(), 4096, 12'288));

    // 3. Read past known EOF throws synchronously.
    EXPECT_THROW(
      (void)context.read(object, {{file_bytes - 10, 20}, nullptr, {}, d0.data()}, dev_opts),
      std::invalid_argument);
  }

  // Truncated-after-open pure-device batch_read fails with EIO and never delivers a DEVICE chunk.
  {
    PatternFile const trunc_file{16384};
    kvikio::test::ScopedDeviceBuffer const d_buf{16384};
    std::array<kx::ReadSlice, 1> const trunc_slices{{{{0, 16384}, nullptr, {}, d_buf.data(), 99}}};
    std::atomic<int> device_events{0};
    kx::ReadOptions trunc_opts;
    trunc_opts.stream    = stream.stream;
    trunc_opts.device_id = 0;
    kx::ReadyChunkCallback const trunc_cb{
      +[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
        auto* count = static_cast<std::atomic<int>*>(ud);
        for (auto const& r : batch) {
          if (r.memory_kind == kx::MemoryKind::DEVICE) { count->fetch_add(1); }
        }
      },
      &device_events};

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = 64UL << 10;
    opts.host_staging.budget_bytes = 64UL << 10;
    kx::IoContext context{opts};
    auto const object = context.open(trunc_file.path());
    ASSERT_EQ(::truncate(trunc_file.path().c_str(), 4096), 0);

    auto const res = run_borrowed_batch_read(context, object, trunc_slices, trunc_opts, trunc_cb);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_EQ(res.outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(res.outcome.error_code(), std::errc::io_error) << res.outcome.what();
    EXPECT_EQ(device_events.load(), 0);
  }
}

TEST_F(IoContextGpuTest,
       device_read_respects_stream_ordering_across_custom_null_legacy_and_ptds_streams)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 128UL << 10;
  PatternFile const file{bytes};

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 128UL << 10;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  ScopedStream custom;
  struct StreamCase {
    char const* label;
    CUstream stream;
    bool run_on_fresh_thread;
  };
  std::array<StreamCase, 4> const cases{{
    {"custom_non_blocking", custom.stream, false},
    {"null_stream", nullptr, false},
    {"legacy_default_stream", CU_STREAM_LEGACY, false},
    {"per_thread_default_stream", CU_STREAM_PER_THREAD, true},
  }};

  for (auto const& sc : cases) {
    SCOPED_TRACE(sc.label);
    kvikio::test::ScopedDeviceBuffer const d_buf{bytes};

    auto run_case = [&] {
      // Ensure a CUDA context is bound on the submitting thread so LaunchHostFunc/Memset work.
      std::unique_ptr<ScopedPrimaryContext> thread_ctx;
      if (sc.run_on_fresh_thread) {
        thread_ctx = std::make_unique<ScopedPrimaryContext>();
        ASSERT_TRUE(thread_ctx->active);
      }
      fill_device_async(d_buf.data(), 0xAA, bytes, sc.stream);
      ASSERT_EQ(cuda.StreamSynchronize(sc.stream), CUDA_SUCCESS);

      // Gate the stream on the host, then queue a 0xCC memset behind the gate. The GPU read's H2D
      // must execute AFTER the 0xCC memset and complete independently without any other requests
      // or `close()` (verifying timed CUDA completion polling when disk `_inflight == 0`).
      StreamGate gate;
      gate.enqueue_on(sc.stream);
      fill_device_async(d_buf.data(), 0xCC, bytes, sc.stream);

      kx::ReadOptions ropts;
      ropts.stream    = sc.stream;
      ropts.device_id = -1;

      std::mutex done_m;
      std::condition_variable done_cv;
      bool done{false};
      kvikio::test::Outcome<std::size_t> outcome;

      auto op =
        stdexec::connect(context.read(object, {{0, bytes}, nullptr, {}, d_buf.data()}, ropts),
                         ManualBytesReceiver{&done_m, &done_cv, &done, &outcome});
      ScopedContextOpDrain drain_op{context, done_m, done_cv, done, &gate};
      stdexec::start(op);

      ASSERT_TRUE(gate.wait_entered());
      // Keep the gate closed long enough for disk I/O to finish and reactor to park in timed poll.
      {
        std::unique_lock lock(done_m);
        EXPECT_FALSE(done_cv.wait_for(lock, std::chrono::milliseconds{60}, [&] { return done; }));
      }

      gate.release();
      {
        std::unique_lock lock(done_m);
        ASSERT_TRUE(done_cv.wait_for(lock, std::chrono::seconds{10}, [&] { return done; }));
      }
      ASSERT_TRUE(outcome.succeeded()) << outcome.what();
      EXPECT_EQ(*outcome.value, bytes);

      // Copy back on a separate non-blocking stream: H2D must ALREADY have landed before
      // completion.
      auto const landed = copy_device_elsewhere(d_buf.data(), bytes);
      EXPECT_TRUE(holds_pattern(landed.data(), 0, bytes));
    };

    if (sc.run_on_fresh_thread) {
      std::thread worker(run_case);
      worker.join();
    } else {
      run_case();
    }
    ASSERT_FALSE(HasFatalFailure());
  }

  // Context-less submitting thread with `device_id = -1` and `nullptr` stream preserves null ctx.
  {
    kvikio::test::ScopedDeviceBuffer const d_buf{4096};
    CUcontext after_ctx{reinterpret_cast<CUcontext>(std::uintptr_t{1})};
    GuardedReadResult res;
    std::thread fresh([&] {
      kx::ReadOptions ropts;
      ropts.stream    = nullptr;
      ropts.device_id = -1;
      res = run_guarded_read(context, object, {{0, 4096}, nullptr, {}, d_buf.data()}, ropts);
      ASSERT_EQ(cuda.CtxGetCurrent(&after_ctx), CUDA_SUCCESS);
    });
    fresh.join();
    EXPECT_EQ(after_ctx, nullptr);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
    EXPECT_EQ(*res.outcome.value, 4096U);
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_buf.data(), 4096).data(), 0, 4096));
  }
}

TEST_F(IoContextGpuTest,
       dual_target_read_defers_host_until_h2d_and_supports_strict_device_range_and_scatter)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t file_bytes = 96UL << 10;
  PatternFile const file{file_bytes};
  ScopedStream stream;

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 128UL << 10;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  // 1. Contiguous host_buffer + device_buffer with strict unaligned device_range:
  //    HOST must NOT fire while H2D is held, and overwriting host_buffer inside on_chunk_ready
  //    must NOT corrupt GPU bytes.
  {
    constexpr std::size_t slice_bytes = 32UL << 10;
    constexpr kx::ByteRange sub_range{137, 10'000};
    void* raw_pinned = nullptr;
    ASSERT_EQ(cuda.MemHostAlloc(&raw_pinned, slice_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
    kvikio::detail::ScopeExit free_pinned([&] { (void)cuda.MemFreeHost(raw_pinned); });
    std::memset(raw_pinned, 0xEE, slice_bytes);
    kvikio::test::ScopedDeviceBuffer const d_buf{sub_range.size};
    fill_device_async(d_buf.data(), 0xAA, sub_range.size, stream.stream);
    ASSERT_EQ(cuda.StreamSynchronize(stream.stream), CUDA_SUCCESS);

    StreamGate gate;
    gate.enqueue_on(stream.stream);

    struct PoisonState {
      std::atomic<int> cb_calls{0};
      std::mutex mutex;
      std::vector<kx::ReadyChunk> log;
    } state;

    std::array<kx::ReadSlice, 1> const slices{
      {{{0, slice_bytes}, raw_pinned, {}, d_buf.data(), 77, sub_range}}};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;
    kx::ReadyChunkCallback const cb{+[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
                                      auto* st = static_cast<PoisonState*>(ud);
                                      st->cb_calls.fetch_add(1, std::memory_order_release);
                                      std::lock_guard lock(st->mutex);
                                      for (auto const& r : batch) {
                                        st->log.push_back(r);
                                        // Immediately poison HOST memory on receiving HOST ready to
                                        // prove H2D already finished!
                                        if (r.memory_kind == kx::MemoryKind::HOST) {
                                          std::memset(r.data, 0x5A, r.range.size);
                                        }
                                      }
                                    },
                                    &state};

    std::mutex done_m;
    std::condition_variable done_cv;
    bool done{false};
    kvikio::test::Outcome<std::size_t> outcome;

    auto op = stdexec::connect(context.batch_read(object, slices, ropts, cb),
                               ManualBytesReceiver{&done_m, &done_cv, &done, &outcome});
    ScopedContextOpDrain drain_op{context, done_m, done_cv, done, &gate};
    stdexec::start(op);

    ASSERT_TRUE(gate.wait_entered());
    std::this_thread::sleep_for(std::chrono::milliseconds{60});
    EXPECT_EQ(state.cb_calls.load(std::memory_order_acquire), 0);

    gate.release();
    {
      std::unique_lock lock(done_m);
      ASSERT_TRUE(done_cv.wait_for(lock, std::chrono::seconds{10}, [&] { return done; }));
    }
    ASSERT_TRUE(outcome.succeeded()) << outcome.what();
    // Logical bytes counted once (not host + device).
    EXPECT_EQ(*outcome.value, slice_bytes);
    EXPECT_EQ(state.cb_calls.load(), 1);
    ASSERT_EQ(state.log.size(), 2U);
    EXPECT_EQ(state.log[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(state.log[0].range.offset, 0U);
    EXPECT_EQ(state.log[0].range.size, slice_bytes);
    EXPECT_EQ(state.log[0].id, 77U);
    EXPECT_EQ(state.log[1].memory_kind, kx::MemoryKind::DEVICE);
    EXPECT_EQ(state.log[1].range.offset, sub_range.offset);
    EXPECT_EQ(state.log[1].range.size, sub_range.size);
    EXPECT_EQ(state.log[1].id, 77U);
    EXPECT_EQ(state.log[1].data, d_buf.data());

    // GPU received clean file bytes, zero 0x5A poison!
    auto const landed = copy_device_elsewhere(d_buf.data(), sub_range.size);
    EXPECT_TRUE(holds_pattern(landed.data(), sub_range.offset, sub_range.size));
  }

  // 2. Scatter host_chunks + strict unaligned device_range across 2 interleaved slices.
  {
    constexpr std::size_t chunk_sz   = 8192;
    constexpr std::size_t num_chunks = 6;
    constexpr std::size_t slice_sz   = chunk_sz * num_chunks;
    constexpr kx::ByteRange sub0{chunk_sz + 123, 20'000};
    constexpr kx::ByteRange sub1{slice_sz + 2 * chunk_sz + 55, 12'000};

    std::deque<AlignedBuffer> h0_bufs;
    std::deque<AlignedBuffer> h1_bufs;
    std::vector<kx::HostChunk> h0_chunks;
    std::vector<kx::HostChunk> h1_chunks;
    for (std::size_t i = 0; i < num_chunks; ++i) {
      h0_bufs.emplace_back(chunk_sz);
      h1_bufs.emplace_back(chunk_sz);
      h0_chunks.push_back({{i * chunk_sz, chunk_sz}, h0_bufs.back().data(), 100 + i});
      h1_chunks.push_back({{slice_sz + i * chunk_sz, chunk_sz}, h1_bufs.back().data(), 200 + i});
    }

    kvikio::test::ScopedDeviceBuffer const d0{sub0.size};
    kvikio::test::ScopedDeviceBuffer const d1{sub1.size};

    std::array<kx::ReadSlice, 2> const slices{{
      {{0, slice_sz}, nullptr, h0_chunks, d0.data(), 1000, sub0},
      {{slice_sz, slice_sz}, nullptr, h1_chunks, d1.data(), 2000, sub1},
    }};

    struct LogState {
      std::mutex mutex;
      std::vector<kx::ReadyChunk> log;
    } state;
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;
    kx::ReadyChunkCallback const cb{+[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
                                      auto* st = static_cast<LogState*>(ud);
                                      std::lock_guard lock(st->mutex);
                                      st->log.insert(st->log.end(), batch.begin(), batch.end());
                                    },
                                    &state};

    auto const res = run_borrowed_batch_read(context, object, slices, ropts, cb);
    ASSERT_TRUE(res.completed_in_time);
    ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
    EXPECT_EQ(*res.outcome.value, 2 * slice_sz);

    std::array<int, 2> host_counts{};
    std::array<int, 2> dev_counts{};
    for (auto const& r : state.log) {
      ASSERT_LT(r.slice_index, 2U);
      if (r.memory_kind == kx::MemoryKind::HOST) {
        ++host_counts[r.slice_index];
      } else {
        ++dev_counts[r.slice_index];
      }
    }
    EXPECT_EQ(host_counts[0], static_cast<int>(num_chunks));
    EXPECT_EQ(host_counts[1], static_cast<int>(num_chunks));
    EXPECT_EQ(dev_counts[0], 1);
    EXPECT_EQ(dev_counts[1], 1);

    for (std::size_t i = 0; i < num_chunks; ++i) {
      EXPECT_TRUE(holds_pattern(h0_bufs[i].data(), i * chunk_sz, chunk_sz));
      EXPECT_TRUE(holds_pattern(h1_bufs[i].data(), slice_sz + i * chunk_sz, chunk_sz));
    }
    EXPECT_TRUE(
      holds_pattern(copy_device_elsewhere(d0.data(), sub0.size).data(), sub0.offset, sub0.size));
    EXPECT_TRUE(
      holds_pattern(copy_device_elsewhere(d1.data(), sub1.size).data(), sub1.offset, sub1.size));
  }
}

TEST_F(IoContextGpuTest, cuda_error_dso_boundary_preserves_code_and_message)
{
  try {
    throw kx::CudaError(CUDA_ERROR_ILLEGAL_ADDRESS, "dso boundary");
  } catch (kx::CudaError const& e) {
    EXPECT_EQ(e.code(), CUDA_ERROR_ILLEGAL_ADDRESS);
    EXPECT_NE(std::string{e.what()}.find("dso boundary"), std::string::npos);
  }
}

TEST_F(IoContextGpuTest, inflight_close_waits_for_submitted_h2d_and_drains_cleanly)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;
  PatternFile const file{32768};
  ScopedDeviceBuffer const d_buf{16384};

  // Install counters BEFORE constructing IoContext so workers never race guard teardown.
  kvikio::test::ScopedMemcpyBatchAsyncFault batch_counter;
  kvikio::test::ScopedMemcpyAsyncFault async_counter;
  kvikio::test::ScopedEventRecordFault event_record_counter;
  kvikio::test::ScopedEventQueryFault event_query_counter;

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 64UL << 10;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  StreamGate gate;
  gate.enqueue_on(stream.stream);
  ASSERT_TRUE(gate.wait_entered());

  kx::ReadOptions ropts;
  ropts.stream    = stream.stream;
  ropts.device_id = 0;

  std::atomic<bool> read_done{false};
  GuardedReadResult read_res;
  std::thread reader([&] {
    read_res = run_guarded_read(context,
                                object,
                                {{0, 16384}, nullptr, {}, d_buf.data()},
                                ropts,
                                std::chrono::seconds{10},
                                &gate);
    read_done.store(true, std::memory_order_release);
  });

  std::atomic<bool> closer_entered{false};
  std::atomic<bool> close_done{false};
  bool close_succeeded{false};
  std::thread closer;
  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    gate.release();
    if (closer.joinable()) { closer.join(); }
    if (reader.joinable()) { reader.join(); }
  });

  // Prove H2D copy AND completion EventRecord have actually returned (post-call completed_calls)
  // onto the gated stream BEFORE initiating `context.close()`.
  auto const h2d_submitted = [&] {
    return (batch_counter.script.completed_calls.load(std::memory_order_acquire) +
            async_counter.script.completed_calls.load(std::memory_order_acquire)) >= 1U &&
           event_record_counter.script.completed_calls.load(std::memory_order_acquire) >= 1U;
  };
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
  while (!h2d_submitted() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_TRUE(h2d_submitted()) << "H2D copy + EventRecord did not complete on gated stream in time";
  EXPECT_FALSE(read_done.load(std::memory_order_acquire));

  closer = std::thread([&] {
    std::mutex m;
    std::condition_variable cv;
    bool done{false};
    auto close_op = stdexec::connect(
      context.close(), kvikio::test::ManualCloseReceiver{&m, &cv, &done, &close_succeeded});
    closer_entered.store(true, std::memory_order_release);
    stdexec::start(close_op);
    std::unique_lock lock(m);
    cv.wait(lock, [&] { return done; });
    close_done.store(true, std::memory_order_release);
  });

  // Handshake: prove `closer` actually entered `context.close()` and closed the submit gate, AND
  // that the worker actively polled `cuEventQuery` on the pending H2D while gated, before asserting
  // that BOTH `close()` and the in-flight read remain pending.
  auto const close_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
  while (!closer_entered.load(std::memory_order_acquire) &&
         std::chrono::steady_clock::now() < close_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_TRUE(closer_entered.load(std::memory_order_acquire));

  bool close_gate_active = false;
  while (!close_gate_active && std::chrono::steady_clock::now() < close_deadline) {
    try {
      (void)context.open(file.path());
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    } catch (std::logic_error const&) {
      close_gate_active = true;
    }
  }
  ASSERT_TRUE(close_gate_active) << "context.close() did not close SubmitGate in time";

  auto const queries_at_close =
    event_query_counter.script.completed_calls.load(std::memory_order_acquire);
  auto const poll_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
  while (event_query_counter.script.completed_calls.load(std::memory_order_acquire) <
           queries_at_close + 2U &&
         std::chrono::steady_clock::now() < poll_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  EXPECT_GE(event_query_counter.script.completed_calls.load(std::memory_order_acquire),
            queries_at_close + 2U);
  EXPECT_FALSE(read_done.load(std::memory_order_acquire));
  EXPECT_FALSE(close_done.load(std::memory_order_acquire));

  gate.release();
  closer.join();
  reader.join();

  ASSERT_TRUE(close_succeeded);
  ASSERT_TRUE(read_res.completed_in_time);
  ASSERT_TRUE(read_res.outcome.succeeded()) << read_res.outcome.what();
  EXPECT_EQ(*read_res.outcome.value, 16384U);
  EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_buf.data(), 16384).data(), 0, 16384));
}

TEST_F(IoContextGpuTest, device_read_routing_and_support_across_four_context_configurations)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  PatternFile const file{16384};
  ScopedDeviceBuffer const d_buf{4096};
  AlignedBuffer h_buf{4096};

  // Combo 1: Ungrouped host-only context (budget_bytes == 0) — host reads succeed, device reads
  // fail synchronously with ENOTSUP for both device_id = -1 and device_id = 0, and device_id < -1
  // throws invalid_argument.
  {
    kx::IoContextOptions opts;
    opts.io_uring.num_reactors = 1;
    kx::IoContext ctx{opts};
    auto const obj = ctx.open(file.path());

    auto const h_res = run_guarded_read(ctx, obj, {{0, 4096}, h_buf.data()});
    ASSERT_TRUE(h_res.completed_in_time);
    ASSERT_TRUE(h_res.outcome.succeeded()) << h_res.outcome.what();
    EXPECT_TRUE(holds_pattern(h_buf.data(), 0, 4096));

    for (int const dev_id : {-1, 0}) {
      kx::ReadOptions ropts;
      ropts.device_id = dev_id;
      EXPECT_TRUE(kvikio::test::throws_system_error(
        [&] { (void)ctx.read(obj, {{0, 4096}, nullptr, {}, d_buf.data()}, ropts); },
        std::errc::not_supported));
    }

    kx::ReadOptions bad_dev;
    bad_dev.device_id = -2;
    EXPECT_THROW((void)ctx.read(obj, {{0, 4096}, nullptr, {}, d_buf.data()}, bad_dev),
                 std::invalid_argument);
  }

  // Combo 2: Grouped GPU 0 staged context — device_id = 0 and auto-resolved device_id = -1 (both
  // with an active context and on a context-less thread preserving nullptr) succeed; unconfigured
  // device_id = 1 fails with ENOTSUP.
  {
    kx::IoContextOptions opts;
    kx::ReactorGroup g0;
    g0.device_id                  = 0;
    g0.num_read_reactors          = 1;
    g0.host_staging               = kx::HostStagingOptions{};
    g0.host_staging->block_bytes  = 64UL << 10;
    g0.host_staging->budget_bytes = 64UL << 10;
    opts.reactor_groups.push_back(std::move(g0));
    kx::IoContext ctx{opts};
    auto const obj = ctx.open(file.path());

    for (int const dev_id : {0, -1}) {
      kx::ReadOptions ropts;
      ropts.device_id = dev_id;
      auto const res  = run_guarded_read(ctx, obj, {{0, 4096}, nullptr, {}, d_buf.data()}, ropts);
      ASSERT_TRUE(res.completed_in_time);
      ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
      EXPECT_EQ(*res.outcome.value, 4096U);
      EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_buf.data(), 4096).data(), 0, 4096));
    }

    CUcontext after_ctx{reinterpret_cast<CUcontext>(std::uintptr_t{1})};
    GuardedReadResult thread_res;
    std::thread contextless([&] {
      kx::ReadOptions ropts;
      ropts.device_id = -1;
      thread_res = run_guarded_read(ctx, obj, {{4096, 4096}, nullptr, {}, d_buf.data()}, ropts);
      ASSERT_EQ(cuda.CtxGetCurrent(&after_ctx), CUDA_SUCCESS);
    });
    contextless.join();
    EXPECT_EQ(after_ctx, nullptr);
    ASSERT_TRUE(thread_res.completed_in_time);
    ASSERT_TRUE(thread_res.outcome.succeeded()) << thread_res.outcome.what();
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(d_buf.data(), 4096).data(), 4096, 4096));

    kx::ReadOptions unconfigured_gpu;
    unconfigured_gpu.device_id = 1;
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)ctx.read(obj, {{0, 4096}, nullptr, {}, d_buf.data()}, unconfigured_gpu); },
      std::errc::not_supported));
  }

  // Combo 3: Grouped GPU 0 unstaged context — host read succeeds, device reads with device_id = 0
  // and device_id = -1 both fail with ENOTSUP.
  {
    kx::IoContextOptions opts;
    kx::ReactorGroup g0;
    g0.device_id         = 0;
    g0.num_read_reactors = 1;
    opts.reactor_groups.push_back(std::move(g0));
    kx::IoContext ctx{opts};
    auto const obj = ctx.open(file.path());

    auto const h_res = run_guarded_read(ctx, obj, {{0, 4096}, h_buf.data()});
    ASSERT_TRUE(h_res.completed_in_time);
    ASSERT_TRUE(h_res.outcome.succeeded()) << h_res.outcome.what();

    for (int const dev_id : {-1, 0}) {
      kx::ReadOptions ropts;
      ropts.device_id = dev_id;
      EXPECT_TRUE(kvikio::test::throws_system_error(
        [&] { (void)ctx.read(obj, {{0, 4096}, nullptr, {}, d_buf.data()}, ropts); },
        std::errc::not_supported));
    }
  }

  // Combo 4: Grouped GPU 0 write-only staged context (0 read reactors, 1 write reactor) — both host
  // and device reads fail synchronously with ENOTSUP.
  {
    kx::IoContextOptions opts;
    kx::ReactorGroup g0;
    g0.device_id                  = 0;
    g0.num_read_reactors          = 0;
    g0.num_write_reactors         = 1;
    g0.host_staging               = kx::HostStagingOptions{};
    g0.host_staging->block_bytes  = 64UL << 10;
    g0.host_staging->budget_bytes = 64UL << 10;
    opts.reactor_groups.push_back(std::move(g0));
    kx::IoContext ctx{opts};
    auto const obj = ctx.open(file.path());

    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)ctx.read(obj, {{0, 4096}, h_buf.data()}); }, std::errc::not_supported));
    kx::ReadOptions ropts;
    ropts.device_id = 0;
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)ctx.read(obj, {{0, 4096}, nullptr, {}, d_buf.data()}, ropts); },
      std::errc::not_supported));
  }
}

TEST_F(IoContextGpuTest,
       pageable_dual_target_is_non_blocking_and_supports_disjoint_prefix_and_suffix)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  // 1. Contiguous pageable dual-target read with disjoint prefix/suffix: H2D reads strictly from
  //    pinned staging without blocking the single reactor worker on a gated stream.
  {
    ScopedStream stream;

    constexpr std::size_t seg_bytes   = 16UL << 10;
    constexpr std::size_t total_bytes = 3 * seg_bytes;
    constexpr kx::ByteRange dev_sub{seg_bytes + 123, seg_bytes - 250};
    PatternFile const file{total_bytes + 8192};

    // Pageable host buffer (explicitly NOT CUDA page-locked).
    std::vector<std::uint8_t> pageable_host(total_bytes, 0xEE);
    ScopedDeviceBuffer const d_buf{dev_sub.size};
    AlignedBuffer concurrent_host{4096};

    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    batch_obs.src_observer.set_forbidden_range(pageable_host.data(), pageable_host.size());
    async_obs.src_observer.set_forbidden_range(pageable_host.data(), pageable_host.size());

    struct ReadyLog {
      std::mutex mutex;
      int host_count{0};
      int device_count{0};
    } log;
    kx::ReadyChunkCallback const cb{
      +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
        auto* state = static_cast<ReadyLog*>(user_data);
        std::lock_guard lock(state->mutex);
        for (auto const& chunk : batch) {
          if (chunk.memory_kind == kx::MemoryKind::HOST) {
            ++state->host_count;
          } else {
            ++state->device_count;
          }
        }
      },
      &log};
    std::array<kx::ReadSlice, 1> const slices{
      {{{0, total_bytes}, pageable_host.data(), {}, d_buf.data(), 42, dev_sub}}};

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = 64UL << 10;
    opts.host_staging.budget_bytes = 128UL << 10;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    std::atomic<bool> dual_done{false};
    GuardedReadResult dual_res;
    std::thread dual_reader([&] {
      dual_res = run_borrowed_batch_read(
        context, object, slices, ropts, cb, std::chrono::seconds{10}, nullptr, &gate);
      dual_done.store(true, std::memory_order_release);
    });
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      gate.release();
      if (dual_reader.joinable()) { dual_reader.join(); }
    });

    // Wait until H2D for the intersecting middle range has been queued onto the gated stream.
    auto const h2d_started = [&] {
      return batch_obs.script.completed_calls.load(std::memory_order_acquire) +
               async_obs.script.completed_calls.load(std::memory_order_acquire) >=
             1U;
    };
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (!h2d_started() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_TRUE(h2d_started());
    EXPECT_FALSE(dual_done.load(std::memory_order_acquire));

    // While the pageable dual-target H2D is held behind the stream gate, the single reactor worker
    // must NOT be blocked in a synchronous pageable cuMemcpyAsync: a concurrent HOST-only read on
    // the same single-worker IoContext must complete immediately.
    auto const host_res =
      run_guarded_read(context, object, {{total_bytes, 4096}, concurrent_host.data()});
    ASSERT_TRUE(host_res.completed_in_time);
    ASSERT_TRUE(host_res.outcome.succeeded()) << host_res.outcome.what();
    EXPECT_TRUE(holds_pattern(concurrent_host.data(), total_bytes, 4096));

    gate.release();
    dual_reader.join();

    ASSERT_TRUE(dual_res.completed_in_time);
    ASSERT_TRUE(dual_res.outcome.succeeded()) << dual_res.outcome.what();
    EXPECT_EQ(*dual_res.outcome.value, total_bytes);
    // Every H2D source must come from pinned staging, NEVER from caller's pageable host_buffer!
    EXPECT_FALSE(batch_obs.src_observer.saw_forbidden.load(std::memory_order_acquire));
    EXPECT_FALSE(async_obs.src_observer.saw_forbidden.load(std::memory_order_acquire));
    EXPECT_EQ(log.host_count, 1);
    EXPECT_EQ(log.device_count, 1);
    EXPECT_TRUE(holds_pattern(pageable_host.data(), 0, total_bytes));
    EXPECT_TRUE(holds_pattern(
      copy_device_elsewhere(d_buf.data(), dev_sub.size).data(), dev_sub.offset, dev_sub.size));
  }

  // 2. Disjoint pageable prefix bypasses staging while the sole staging block (smaller than the
  //    full slice!) is held by another gated GPU read; once released, intersecting middle +
  //    disjoint suffix complete with exact host & device bytes and zero pageable H2D.
  {
    ScopedStream blocker_stream;
    ScopedStream dual_stream;

    constexpr std::size_t block_bytes = 64UL << 10;
    constexpr std::size_t seg_bytes   = 32UL << 10;
    constexpr std::size_t total_bytes = 3 * seg_bytes;  // 96 KiB > single 64 KiB staging block
    constexpr kx::ByteRange dev_sub{seg_bytes, seg_bytes};
    PatternFile const file{total_bytes + block_bytes};

    std::vector<std::uint8_t> pageable_scatter(total_bytes, 0xEE);
    std::vector<std::uint8_t> pageable_contig(total_bytes, 0xDD);
    ScopedDeviceBuffer const blocker_dev{block_bytes};
    ScopedDeviceBuffer const scatter_dev{dev_sub.size};
    ScopedDeviceBuffer const contig_dev{dev_sub.size};

    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    batch_obs.src_observer.set_forbidden_range(pageable_scatter.data(), pageable_scatter.size());
    async_obs.src_observer.set_forbidden_range(pageable_scatter.data(), pageable_scatter.size());

    struct ScatterLog {
      std::mutex mutex;
      std::condition_variable cv;
      bool prefix_host_ready{false};
      int host_count{0};
      int device_count{0};
    } log;
    kx::ReadyChunkCallback const cb{
      +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
        auto* state = static_cast<ScatterLog*>(user_data);
        std::lock_guard lock(state->mutex);
        for (auto const& chunk : batch) {
          if (chunk.memory_kind == kx::MemoryKind::HOST) {
            ++state->host_count;
            if (chunk.id == 100U) { state->prefix_host_ready = true; }
          } else {
            ++state->device_count;
          }
        }
        state->cv.notify_all();
      },
      &log};

    std::array<kx::HostChunk, 3> const chunks{{
      {{0, seg_bytes}, pageable_scatter.data(), 100U},
      {{seg_bytes, seg_bytes}, pageable_scatter.data() + seg_bytes, 101U},
      {{2 * seg_bytes, seg_bytes}, pageable_scatter.data() + 2 * seg_bytes, 102U},
    }};
    std::array<kx::ReadSlice, 1> const scatter_slices{
      {{{0, total_bytes}, nullptr, chunks, scatter_dev.data(), 42U, dev_sub}}};
    std::array<kx::ReadSlice, 1> const contig_slices{
      {{{0, total_bytes}, pageable_contig.data(), {}, contig_dev.data(), 43U, dev_sub}}};

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 1;
    opts.host_staging.block_bytes  = block_bytes;
    opts.host_staging.budget_bytes = block_bytes;  // Exactly 1 staging block (< total_bytes)
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    StreamGate blocker_gate;
    blocker_gate.enqueue_on(blocker_stream.stream);
    ASSERT_TRUE(blocker_gate.wait_entered());

    kx::ReadOptions blocker_ropts;
    blocker_ropts.stream    = blocker_stream.stream;
    blocker_ropts.device_id = 0;

    GuardedReadResult blocker_res;
    std::thread blocker_reader([&] {
      try {
        blocker_res =
          run_guarded_read(context,
                           object,
                           {{total_bytes, block_bytes}, nullptr, {}, blocker_dev.data()},
                           blocker_ropts,
                           std::chrono::seconds{10},
                           &blocker_gate);
      } catch (...) {
        blocker_res.outcome.how   = kvikio::test::Outcome<std::size_t>::Kind::ERROR;
        blocker_res.outcome.error = std::current_exception();
      }
    });
    kvikio::detail::ScopeExit cleanup_blocker([&]() noexcept {
      blocker_gate.release();
      if (blocker_reader.joinable()) { blocker_reader.join(); }
    });

    auto const blocker_h2d_queued = [&] {
      return batch_obs.script.completed_calls.load(std::memory_order_acquire) +
               async_obs.script.completed_calls.load(std::memory_order_acquire) >=
             1U;
    };
    auto const h2d_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (!blocker_h2d_queued() && std::chrono::steady_clock::now() < h2d_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    ASSERT_TRUE(blocker_h2d_queued());

    kx::ReadOptions dual_ropts;
    dual_ropts.stream    = dual_stream.stream;
    dual_ropts.device_id = 0;

    std::atomic<bool> dual_done{false};
    GuardedReadResult dual_res;
    std::thread dual_reader([&] {
      try {
        dual_res = run_borrowed_batch_read(context,
                                           object,
                                           scatter_slices,
                                           dual_ropts,
                                           cb,
                                           std::chrono::seconds{10},
                                           nullptr,
                                           &blocker_gate);
      } catch (...) {
        dual_res.outcome.how   = kvikio::test::Outcome<std::size_t>::Kind::ERROR;
        dual_res.outcome.error = std::current_exception();
      }
      dual_done.store(true, std::memory_order_release);
    });
    kvikio::detail::ScopeExit cleanup_dual([&]() noexcept {
      blocker_gate.release();
      if (dual_reader.joinable()) { dual_reader.join(); }
    });

    // Even while `blocker_reader` holds the sole 64 KiB staging block, the disjoint pageable
    // prefix chunk (`[0, 32 KiB)`) reads directly into `pageable_scatter` and notifies HOST!
    {
      std::unique_lock lock(log.mutex);
      ASSERT_TRUE(
        log.cv.wait_for(lock, std::chrono::seconds{10}, [&] { return log.prefix_host_ready; }));
      EXPECT_EQ(log.device_count, 0);
      EXPECT_TRUE(holds_pattern(pageable_scatter.data(), 0, seg_bytes));
    }
    EXPECT_FALSE(dual_done.load(std::memory_order_acquire));

    blocker_gate.release();
    blocker_reader.join();
    dual_reader.join();

    ASSERT_TRUE(blocker_res.completed_in_time);
    ASSERT_TRUE(blocker_res.outcome.succeeded()) << blocker_res.outcome.what();
    EXPECT_EQ(*blocker_res.outcome.value, block_bytes);
    EXPECT_TRUE(holds_pattern(
      copy_device_elsewhere(blocker_dev.data(), block_bytes).data(), total_bytes, block_bytes));

    ASSERT_TRUE(dual_res.completed_in_time);
    ASSERT_TRUE(dual_res.outcome.succeeded()) << dual_res.outcome.what();
    EXPECT_EQ(*dual_res.outcome.value, total_bytes);
    EXPECT_FALSE(batch_obs.src_observer.saw_forbidden.load(std::memory_order_acquire));
    EXPECT_FALSE(async_obs.src_observer.saw_forbidden.load(std::memory_order_acquire));
    EXPECT_EQ(log.host_count, 3);
    EXPECT_EQ(log.device_count, 1);
    EXPECT_TRUE(holds_pattern(pageable_scatter.data(), 0, total_bytes));
    EXPECT_TRUE(holds_pattern(copy_device_elsewhere(scatter_dev.data(), dev_sub.size).data(),
                              dev_sub.offset,
                              dev_sub.size));

    // Also verify a contiguous 96 KiB pageable dual-target slice with disjoint prefix & suffix
    // succeeds on the same single 64 KiB staging block (< whole slice).
    batch_obs.src_observer.set_forbidden_range(pageable_contig.data(), pageable_contig.size());
    async_obs.src_observer.set_forbidden_range(pageable_contig.data(), pageable_contig.size());
    auto const contig_res = run_borrowed_batch_read(context, object, contig_slices, dual_ropts);
    ASSERT_TRUE(contig_res.completed_in_time);
    ASSERT_TRUE(contig_res.outcome.succeeded()) << contig_res.outcome.what();
    EXPECT_EQ(*contig_res.outcome.value, total_bytes);
    EXPECT_FALSE(batch_obs.src_observer.saw_forbidden.load(std::memory_order_acquire));
    EXPECT_FALSE(async_obs.src_observer.saw_forbidden.load(std::memory_order_acquire));
    EXPECT_TRUE(holds_pattern(pageable_contig.data(), 0, total_bytes));
    EXPECT_TRUE(holds_pattern(
      copy_device_elsewhere(contig_dev.data(), dev_sub.size).data(), dev_sub.offset, dev_sub.size));
  }
}

TEST_F(IoContextGpuTest, p0_7_non_primary_caller_legacy_and_null_stream_order_in_caller_context)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 128UL << 10;
  PatternFile const file{bytes};

  // Allocate cross-context-accessible device buffer in primary context A on GPU 0 so that WITHOUT
  // P0-7 fix, worker copies launched in primary A would bypass non-primary C's gate and later be
  // clobbered by C's `0xAA` memset.
  kvikio::test::ScopedDeviceBuffer const cross_ctx_dev{bytes};

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 128UL << 10;

  struct SentinelCase {
    char const* label;
    CUstream stream;
  };
  std::array<SentinelCase, 2> const cases{{
    {"null_stream", nullptr},
    {"legacy_default_stream", CU_STREAM_LEGACY},
  }};

  for (auto const& sc : cases) {
    SCOPED_TRACE(sc.label);
    // Give each sentinel case its own `IoContext` (declared after fault observers so worker
    // threads always join before hooks unwind) so closing on failure in case 0 never affects
    // case 1.
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    std::thread caller([&] {
      kvikio::test::ScopedNonPrimaryContext const np_ctx{0};
      ASSERT_TRUE(np_ctx.active);
      ASSERT_NE(np_ctx.ctx, primary_ctx.ctx);
      auto const np_addr = reinterpret_cast<std::uintptr_t>(np_ctx.ctx);

      // Verify `cross_ctx_dev` is accessible from non-primary context C on GPU 0.
      fill_device_async(cross_ctx_dev.data(), 0x55, bytes, sc.stream);
      ASSERT_EQ(cuda.StreamSynchronize(sc.stream), CUDA_SUCCESS);

      async_obs.watch_ctx.store(np_addr, std::memory_order_release);

      StreamGate gate;
      std::mutex done_m;
      std::condition_variable done_cv;
      bool done{false};
      kvikio::test::Outcome<std::size_t> outcome;
      std::atomic<std::size_t> ready_count{0};

      kx::ReadyChunkCallback const ready_cb{
        +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
          static_cast<std::atomic<std::size_t>*>(user_data)->fetch_add(batch.size(),
                                                                       std::memory_order_acq_rel);
        },
        &ready_count};

      std::array<kx::ReadSlice, 1> const slices{
        {{{0, bytes}, nullptr, {}, cross_ctx_dev.data(), 7}}};
      kx::ReadOptions ropts;
      ropts.stream    = sc.stream;
      ropts.device_id = -1;

      gate.enqueue_on(sc.stream);
      ASSERT_TRUE(gate.wait_entered());
      fill_device_async(cross_ctx_dev.data(), 0xAA, bytes, sc.stream);

      auto op = stdexec::connect(context.batch_read(object, slices, ropts, ready_cb),
                                 ManualBytesReceiver{&done_m, &done_cv, &done, &outcome});
      ScopedContextOpDrain drain_on_unwind{context, done_m, done_cv, done, &gate};
      stdexec::start(op);

      // Wait for worker to enqueue H2D copy IN non-primary context C while C's gate is closed.
      auto const h2d_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (async_obs.watch_ctx_hits.load(std::memory_order_acquire) == 0 &&
             std::chrono::steady_clock::now() < h2d_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
      EXPECT_GE(async_obs.watch_ctx_hits.load(std::memory_order_acquire), 1U);
      EXPECT_EQ(async_obs.last_ctx.load(std::memory_order_acquire), np_addr);
      EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);

      // While gate is closed: 0 ready notifications and 0 terminal completion.
      {
        std::unique_lock lock(done_m);
        EXPECT_FALSE(done_cv.wait_for(lock, std::chrono::milliseconds{60}, [&] { return done; }));
      }
      EXPECT_EQ(ready_count.load(std::memory_order_acquire), 0U);

      // Release gate and wait for completion + C legacy stream drain.
      gate.release();
      {
        std::unique_lock lock(done_m);
        ASSERT_TRUE(done_cv.wait_for(lock, std::chrono::seconds{10}, [&] { return done; }));
      }
      ASSERT_TRUE(outcome.succeeded()) << outcome.what();
      EXPECT_EQ(*outcome.value, bytes);
      EXPECT_EQ(ready_count.load(std::memory_order_acquire), 1U);
      EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      ASSERT_EQ(cuda.StreamSynchronize(sc.stream), CUDA_SUCCESS);

      // Result MUST be exact file bytes (NOT 0xAA from C's pre-queued memset!).
      auto const host_copy = copy_device_elsewhere(cross_ctx_dev.data(), bytes);
      EXPECT_TRUE(holds_pattern(host_copy.data(), 0, bytes));
    });
    caller.join();
  }
}

TEST_F(IoContextGpuTest, p0_8_capturing_invalidated_and_ptds_streams_rejected_without_h2d)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx{0};
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 64UL << 10;
  PatternFile const file{bytes};
  ScopedDeviceBuffer const d_buf{bytes};

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = bytes;
  opts.host_staging.budget_bytes = bytes;

  // (a) Reviewer regression scenario: warm up, disable batch copy (`cuMemcpyAsync` fallback),
  //     pre-fill sentinel 0x5A, begin RELAXED capture on a non-blocking named stream, start a
  //     single-block device read, and assert `set_error(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED)`
  //     BEFORE ending capture with 0 H2D calls, 0 DEVICE ready, and unchanged 0x5A sentinel.
  //     Ending capture cleanly and issuing a normal read + `close()` must then succeed.
  {
    SCOPED_TRACE("capturing_named_stream_fallback_cuMemcpyAsync");
    ScopedStream stream;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_fault;
    batch_fault.disable_batch_api();
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    // Warm up reactor context and event pool before starting capture.
    {
      kx::ReadOptions warm_opts;
      warm_opts.stream    = stream.stream;
      warm_opts.device_id = 0;
      auto const warm_res =
        run_guarded_read(context, object, {{0, bytes}, nullptr, {}, d_buf.data()}, warm_opts);
      ASSERT_TRUE(warm_res.completed_in_time);
      ASSERT_TRUE(warm_res.outcome.succeeded()) << warm_res.outcome.what();
      EXPECT_EQ(*warm_res.outcome.value, bytes);
    }
    async_obs.script.reset_counters();

    kvikio::test::fill_device_sync(d_buf.data(), 0x5A, bytes);
    kvikio::test::ScopedStreamCapture capture;
    ASSERT_EQ(capture.begin(stream.stream, CU_STREAM_CAPTURE_MODE_RELAXED), CUDA_SUCCESS);

    std::atomic<std::size_t> device_ready{0};
    kx::ReadyChunkCallback const ready_cb{
      +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
        auto* counter = static_cast<std::atomic<std::size_t>*>(user_data);
        for (auto const& c : batch) {
          if (c.memory_kind == kx::MemoryKind::DEVICE) {
            counter->fetch_add(1, std::memory_order_acq_rel);
          }
        }
      },
      &device_ready};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, d_buf.data(), 101}}};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    // Must be rejected BEFORE ending capture (if a timeout ever occurs, `ScopedContextOpDrain`
    // ends `capture` before `context.close()` so worker cannot hang on an active capture).
    auto const cap_res = run_borrowed_batch_read(
      context, object, slices, ropts, ready_cb, std::chrono::seconds{5}, &capture);
    ASSERT_TRUE(cap_res.completed_in_time);
    auto const& outcome = cap_res.outcome;

    ASSERT_EQ(outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    auto const err_code = kvikio::test::extract_cuda_error(outcome.error);
    ASSERT_TRUE(err_code.has_value()) << outcome.what();
    EXPECT_EQ(*err_code, CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    EXPECT_EQ(async_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(device_ready.load(std::memory_order_acquire), 0U);

    // Sentinel must remain completely untouched while capture is still active.
    auto const untouched = copy_device_elsewhere(d_buf.data(), bytes);
    EXPECT_TRUE(
      std::all_of(untouched.begin(), untouched.end(), [](std::uint8_t b) { return b == 0x5A; }));

    // Capture must still end cleanly (our check did not invalidate caller's capture).
    ASSERT_EQ(capture.end(), CUDA_SUCCESS);

    // Post-capture normal read and `close()` must succeed cleanly.
    auto const after_res = run_borrowed_batch_read(context, object, slices, ropts, ready_cb);
    ASSERT_TRUE(after_res.completed_in_time);
    ASSERT_TRUE(after_res.outcome.succeeded()) << after_res.outcome.what();
    EXPECT_EQ(*after_res.outcome.value, bytes);
    EXPECT_EQ(device_ready.load(std::memory_order_acquire), 1U);
    auto const landed = copy_device_elsewhere(d_buf.data(), bytes);
    EXPECT_TRUE(holds_pattern(landed.data(), 0, bytes));
    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
  }

  // (b) Invalidated capture stream (`CU_STREAM_CAPTURE_STATUS_INVALIDATED`): rejected with
  //     `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`, 0 H2D, 0 DEVICE ready, untouched sentinel.
  {
    SCOPED_TRACE("invalidated_capture_named_stream");
    ScopedStream stream;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    kvikio::test::fill_device_sync(d_buf.data(), 0x5A, bytes);
    kvikio::test::ScopedStreamCapture capture;
    ASSERT_EQ(capture.begin(stream.stream, CU_STREAM_CAPTURE_MODE_RELAXED), CUDA_SUCCESS);
    // Querying a capturing stream transitions it to `CU_STREAM_CAPTURE_STATUS_INVALIDATED`.
    EXPECT_NE(cuda.StreamQuery(stream.stream), CUDA_SUCCESS);
    CUstreamCaptureStatus cap_status = CU_STREAM_CAPTURE_STATUS_NONE;
    ASSERT_EQ(cuda.StreamIsCapturing(stream.stream, &cap_status), CUDA_SUCCESS);
    ASSERT_EQ(cap_status, CU_STREAM_CAPTURE_STATUS_INVALIDATED);

    std::atomic<std::size_t> device_ready{0};
    kx::ReadyChunkCallback const ready_cb{
      +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
        auto* counter = static_cast<std::atomic<std::size_t>*>(user_data);
        for (auto const& c : batch) {
          if (c.memory_kind == kx::MemoryKind::DEVICE) {
            counter->fetch_add(1, std::memory_order_acq_rel);
          }
        }
      },
      &device_ready};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, d_buf.data(), 102}}};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    auto const cap_res = run_borrowed_batch_read(
      context, object, slices, ropts, ready_cb, std::chrono::seconds{5}, &capture);
    ASSERT_TRUE(cap_res.completed_in_time);
    auto const& res = cap_res.outcome;
    ASSERT_EQ(res.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    auto const err_code = kvikio::test::extract_cuda_error(res.error);
    ASSERT_TRUE(err_code.has_value()) << res.what();
    // CUDA 13+ `cuStreamGetCtx` may already return `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` before
    // `check_stream_not_capturing` runs; otherwise `check_stream_not_capturing` returns
    // `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`. Both fail straight with 0 H2D and 0 DEVICE ready.
    EXPECT_TRUE(*err_code == CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED ||
                *err_code == CUDA_ERROR_STREAM_CAPTURE_INVALIDATED)
      << "unexpected CUresult=" << static_cast<int>(*err_code);
    EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(async_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(device_ready.load(std::memory_order_acquire), 0U);
    auto const untouched = copy_device_elsewhere(d_buf.data(), bytes);
    EXPECT_TRUE(
      std::all_of(untouched.begin(), untouched.end(), [](std::uint8_t b) { return b == 0x5A; }));

    EXPECT_EQ(capture.end(), CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    auto const after_res = run_borrowed_batch_read(context, object, slices, ropts, ready_cb);
    ASSERT_TRUE(after_res.completed_in_time);
    ASSERT_TRUE(after_res.outcome.succeeded()) << after_res.outcome.what();
    EXPECT_EQ(device_ready.load(std::memory_order_acquire), 1U);
    auto const landed = copy_device_elsewhere(d_buf.data(), bytes);
    EXPECT_TRUE(holds_pattern(landed.data(), 0, bytes));
    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
  }

  // (c) `cuStreamIsCapturing` query failure (`CUDA_ERROR_INVALID_HANDLE`) via fault injection:
  //     fails straight with that exact `CUresult`, 0 H2D, 0 DEVICE ready, staging released.
  {
    SCOPED_TRACE("stream_is_capturing_query_error");
    ScopedStream stream;
    kvikio::test::ScopedStreamIsCapturingFault cap_fault;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    cap_fault.script.set_target_handle(stream.stream);
    cap_fault.script.set_error(CUDA_ERROR_INVALID_HANDLE, /*max_failures=*/1);
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    kvikio::test::fill_device_sync(d_buf.data(), 0x5A, bytes);
    std::atomic<std::size_t> device_ready{0};
    kx::ReadyChunkCallback const ready_cb{
      +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
        auto* counter = static_cast<std::atomic<std::size_t>*>(user_data);
        for (auto const& c : batch) {
          if (c.memory_kind == kx::MemoryKind::DEVICE) {
            counter->fetch_add(1, std::memory_order_acq_rel);
          }
        }
      },
      &device_ready};
    std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, d_buf.data(), 103}}};
    kx::ReadOptions ropts;
    ropts.stream    = stream.stream;
    ropts.device_id = 0;

    auto const err_res = run_borrowed_batch_read(context, object, slices, ropts, ready_cb);
    ASSERT_TRUE(err_res.completed_in_time);
    auto const& res = err_res.outcome;
    ASSERT_EQ(res.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    auto const err_code = kvikio::test::extract_cuda_error(res.error);
    ASSERT_TRUE(err_code.has_value()) << res.what();
    EXPECT_EQ(*err_code, CUDA_ERROR_INVALID_HANDLE);
    EXPECT_EQ(cap_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
    EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(async_obs.script.total_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(device_ready.load(std::memory_order_acquire), 0U);
    auto const untouched = copy_device_elsewhere(d_buf.data(), bytes);
    EXPECT_TRUE(
      std::all_of(untouched.begin(), untouched.end(), [](std::uint8_t b) { return b == 0x5A; }));

    // Subsequent read reuses the released staging block and succeeds.
    auto const after_res = run_borrowed_batch_read(context, object, slices, ropts, ready_cb);
    ASSERT_TRUE(after_res.completed_in_time);
    ASSERT_TRUE(after_res.outcome.succeeded()) << after_res.outcome.what();
    EXPECT_EQ(device_ready.load(std::memory_order_acquire), 1U);
    auto const landed = copy_device_elsewhere(d_buf.data(), bytes);
    EXPECT_TRUE(holds_pattern(landed.data(), 0, bytes));
    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
  }

  // (d) `CU_STREAM_PER_THREAD` capturing stream (primary context cold & warm, non-primary context,
  //     and context-less thread query fault): rejected before bridging/borrowing any surrogate
  //     stream, caller CUDA context preserved, capture remains valid, and subsequent PTDS read
  //     succeeds.
  {
    SCOPED_TRACE("capturing_per_thread_default_stream");
    kvikio::test::ScopedStreamIsCapturingFault cap_fault;
    kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
    kvikio::test::ScopedMemcpyAsyncFault async_obs;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    auto run_ptds_capture_check = [&](CUcontext expected_ctx, bool test_normal_after) {
      kvikio::test::fill_device_sync(d_buf.data(), 0x5A, bytes);
      batch_obs.script.reset_counters();
      async_obs.script.reset_counters();

      kvikio::test::ScopedStreamCapture capture;
      ASSERT_EQ(capture.begin(CU_STREAM_PER_THREAD, CU_STREAM_CAPTURE_MODE_RELAXED), CUDA_SUCCESS);

      std::atomic<std::size_t> device_ready{0};
      kx::ReadyChunkCallback const ready_cb{
        +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
          auto* counter = static_cast<std::atomic<std::size_t>*>(user_data);
          for (auto const& c : batch) {
            if (c.memory_kind == kx::MemoryKind::DEVICE) {
              counter->fetch_add(1, std::memory_order_acq_rel);
            }
          }
        },
        &device_ready};
      std::array<kx::ReadSlice, 1> const slices{{{{0, bytes}, nullptr, {}, d_buf.data(), 104}}};
      kx::ReadOptions ropts;
      ropts.stream    = CU_STREAM_PER_THREAD;
      ropts.device_id = 0;

      auto const cap_res = run_borrowed_batch_read(
        context, object, slices, ropts, ready_cb, std::chrono::seconds{5}, &capture);
      ASSERT_TRUE(cap_res.completed_in_time);
      auto const& res = cap_res.outcome;
      ASSERT_EQ(res.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
      auto const err_code = kvikio::test::extract_cuda_error(res.error);
      ASSERT_TRUE(err_code.has_value()) << res.what();
      EXPECT_EQ(*err_code, CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
      EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(async_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(device_ready.load(std::memory_order_acquire), 0U);

      CUcontext cur{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, expected_ctx);
      ASSERT_EQ(capture.end(), CUDA_SUCCESS);

      auto const untouched = copy_device_elsewhere(d_buf.data(), bytes);
      EXPECT_TRUE(
        std::all_of(untouched.begin(), untouched.end(), [](std::uint8_t b) { return b == 0x5A; }));

      if (test_normal_after) {
        auto const after_res = run_borrowed_batch_read(context, object, slices, ropts, ready_cb);
        ASSERT_TRUE(after_res.completed_in_time);
        ASSERT_TRUE(after_res.outcome.succeeded()) << after_res.outcome.what();
        EXPECT_EQ(*after_res.outcome.value, bytes);
        EXPECT_EQ(device_ready.load(std::memory_order_acquire), 1U);
        auto const landed = copy_device_elsewhere(d_buf.data(), bytes);
        EXPECT_TRUE(holds_pattern(landed.data(), 0, bytes));
      }
    };

    auto run_contextless_fault_check = [&] {
      std::thread contextless([&] {
        CUcontext cur{nullptr};
        ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
        ASSERT_EQ(cur, nullptr);

        cap_fault.script.reset_counters();
        cap_fault.script.set_target_handle(CU_STREAM_PER_THREAD);
        cap_fault.script.set_error(CUDA_ERROR_INVALID_HANDLE, /*max_failures=*/1);
        kx::ReadOptions ropts;
        ropts.stream    = CU_STREAM_PER_THREAD;
        ropts.device_id = 0;
        auto const res =
          run_guarded_read(context, object, {{0, bytes}, nullptr, {}, d_buf.data()}, ropts);
        cap_fault.script.clear();
        ASSERT_TRUE(res.completed_in_time);
        ASSERT_EQ(res.outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
        auto const err_code = kvikio::test::extract_cuda_error(res.outcome.error);
        ASSERT_TRUE(err_code.has_value()) << res.outcome.what();
        EXPECT_EQ(*err_code, CUDA_ERROR_INVALID_HANDLE);
        EXPECT_EQ(cap_fault.script.injected_calls.load(std::memory_order_acquire), 1U);

        ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
        EXPECT_EQ(cur, nullptr);
      });
      contextless.join();
    };

    // Cold bridge on context-less thread (`current_ctx == nullptr`, `existing_bridge == nullptr`):
    // `ScopedCudaContextPush` must restore `nullptr` and release primary retain on throw.
    run_contextless_fault_check();
    ASSERT_FALSE(HasFatalFailure());

    // Cold bridge (first-ever PTDS call) in primary context, then warm bridge in primary context.
    run_ptds_capture_check(primary_ctx.ctx, /*test_normal_after=*/true);
    ASSERT_FALSE(HasFatalFailure());
    run_ptds_capture_check(primary_ctx.ctx, /*test_normal_after=*/true);
    ASSERT_FALSE(HasFatalFailure());

    // Real invalidated `CU_STREAM_PER_THREAD` capture directly exercises
    // `check_stream_not_capturing` in `acquire_per_thread_stream()` -> exact
    // `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`.
    {
      kvikio::test::fill_device_sync(d_buf.data(), 0x5A, bytes);
      batch_obs.script.reset_counters();
      async_obs.script.reset_counters();
      kvikio::test::ScopedStreamCapture inv_capture;
      ASSERT_EQ(inv_capture.begin(CU_STREAM_PER_THREAD, CU_STREAM_CAPTURE_MODE_RELAXED),
                CUDA_SUCCESS);
      EXPECT_NE(cuda.StreamQuery(CU_STREAM_PER_THREAD), CUDA_SUCCESS);
      CUstreamCaptureStatus inv_status = CU_STREAM_CAPTURE_STATUS_NONE;
      ASSERT_EQ(cuda.StreamIsCapturing(CU_STREAM_PER_THREAD, &inv_status), CUDA_SUCCESS);
      ASSERT_EQ(inv_status, CU_STREAM_CAPTURE_STATUS_INVALIDATED);

      kx::ReadOptions ropts;
      ropts.stream    = CU_STREAM_PER_THREAD;
      ropts.device_id = 0;
      auto const res  = run_guarded_read(context,
                                        object,
                                         {{0, bytes}, nullptr, {}, d_buf.data()},
                                        ropts,
                                        std::chrono::seconds{10},
                                        nullptr,
                                        &inv_capture);
      ASSERT_TRUE(res.completed_in_time);
      ASSERT_EQ(res.outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
      auto const err_code = kvikio::test::extract_cuda_error(res.outcome.error);
      ASSERT_TRUE(err_code.has_value()) << res.outcome.what();
      EXPECT_EQ(*err_code, CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
      EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(async_obs.script.total_calls.load(std::memory_order_acquire), 0U);
      EXPECT_EQ(inv_capture.end(), CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
      auto const untouched = copy_device_elsewhere(d_buf.data(), bytes);
      EXPECT_TRUE(
        std::all_of(untouched.begin(), untouched.end(), [](std::uint8_t b) { return b == 0x5A; }));
    }

    // Non-primary caller context with capturing `CU_STREAM_PER_THREAD`.
    std::thread np_caller([&] {
      kvikio::test::ScopedNonPrimaryContext const np_ctx{0};
      ASSERT_TRUE(np_ctx.active);
      run_ptds_capture_check(np_ctx.ctx, /*test_normal_after=*/true);
    });
    np_caller.join();
    ASSERT_FALSE(HasFatalFailure());

    // Warm bridge on context-less thread (`current_ctx == nullptr`, `existing_bridge != nullptr`):
    // `ScopedCudaContextPush` must restore `nullptr` on throw.
    run_contextless_fault_check();
    ASSERT_FALSE(HasFatalFailure());

    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
  }
}

TEST_F(IoContextGpuTest,
       p1_15_wait_timeout_closes_context_and_drains_before_destroying_request_objects)
{
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx{0};
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 64UL << 10;
  PatternFile const file{bytes};
  ScopedDeviceBuffer const cross_ctx_dev{bytes};

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = bytes;
  opts.host_staging.budget_bytes = bytes;

  std::atomic<int> seq{0};
  std::atomic<int> preempt1_done_seq{0};
  std::atomic<int> preempt2_done_seq{0};
  std::atomic<int> close_timeout_seq{0};
  std::atomic<int> gate_released_seq{0};
  std::atomic<int> completion_seq{0};
  std::atomic<int> op_seq{0};
  std::atomic<int> cb_state_seq{0};
  std::atomic<int> hook_seq{0};
  std::atomic<int> ctx_seq{0};
  bool timed_out{false};
  bool final_succeeded{false};
  std::size_t final_ready_count{0};

  auto const next_seq = [&seq]() noexcept {
    return seq.fetch_add(1, std::memory_order_acq_rel) + 1;
  };

  std::thread caller([&] {
    struct TrackedNonPrimaryCtx {
      kvikio::test::ScopedNonPrimaryContext np_ctx{0};
      std::atomic<int>* seq_counter;
      std::atomic<int>* out_seq;
      TrackedNonPrimaryCtx(std::atomic<int>* s, std::atomic<int>* o) : seq_counter{s}, out_seq{o} {}
      ~TrackedNonPrimaryCtx() noexcept
      {
        out_seq->store(seq_counter->fetch_add(1, std::memory_order_acq_rel) + 1,
                       std::memory_order_release);
      }
    } ctx_holder{&seq, &ctx_seq};

    ASSERT_TRUE(ctx_holder.np_ctx.active);
    ASSERT_NE(ctx_holder.np_ctx.ctx, primary_ctx.ctx);
    auto const np_addr = reinterpret_cast<std::uintptr_t>(ctx_holder.np_ctx.ctx);

    fill_device_async(cross_ctx_dev.data(), 0x55, bytes, CU_STREAM_LEGACY);
    ASSERT_EQ(cuda.StreamSynchronize(CU_STREAM_LEGACY), CUDA_SUCCESS);

    StreamGate gate;
    std::atomic<bool> stop_releaser{false};
    std::thread releaser;
    kvikio::detail::ScopeExit join_releaser([&]() noexcept {
      stop_releaser.store(true, std::memory_order_release);
      gate.release();
      if (releaser.joinable()) { releaser.join(); }
    });

    {
      struct TrackedHooks {
        kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
        kvikio::test::ScopedMemcpyAsyncFault async_obs;
        kvikio::test::ScopedEventRecordFault ev_record_obs;
        std::atomic<int>* seq_counter;
        std::atomic<int>* out_seq;
        ~TrackedHooks() noexcept
        {
          out_seq->store(seq_counter->fetch_add(1, std::memory_order_acq_rel) + 1,
                         std::memory_order_release);
        }
      } hooks{{}, {}, {}, &seq, &hook_seq};
      hooks.async_obs.watch_ctx.store(np_addr, std::memory_order_release);

      // Declared AFTER `hooks` so `~IoContext()` joins worker threads before hooks unwind.
      kx::IoContext context{opts};
      auto const object = context.open(file.path());

      struct TrackedCbState {
        std::mutex done_m;
        std::condition_variable done_cv;
        bool done{false};
        kvikio::test::Outcome<std::size_t> outcome;
        std::atomic<std::size_t> ready_count{0};
        std::array<kx::ReadSlice, 1> slices;
        kx::ReadyChunkCallback ready_cb;
        std::atomic<int>* seq_counter;
        std::atomic<int>* out_seq;
        bool* out_succeeded;
        std::size_t* out_ready;

        ~TrackedCbState() noexcept
        {
          *out_succeeded = outcome.succeeded();
          *out_ready     = ready_count.load(std::memory_order_acquire);
          out_seq->store(seq_counter->fetch_add(1, std::memory_order_acq_rel) + 1,
                         std::memory_order_release);
        }
      } cb_state;
      cb_state.slices   = {{{{0, bytes}, nullptr, {}, cross_ctx_dev.data(), 15}}};
      cb_state.ready_cb = kx::ReadyChunkCallback{
        +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
          static_cast<std::atomic<std::size_t>*>(user_data)->fetch_add(batch.size(),
                                                                       std::memory_order_acq_rel);
        },
        &cb_state.ready_count};
      cb_state.seq_counter   = &seq;
      cb_state.out_seq       = &cb_state_seq;
      cb_state.out_succeeded = &final_succeeded;
      cb_state.out_ready     = &final_ready_count;

      kx::ReadOptions ropts;
      ropts.stream    = CU_STREAM_LEGACY;
      ropts.device_id = 0;

      gate.enqueue_on(CU_STREAM_LEGACY);
      ASSERT_TRUE(gate.wait_entered());

      auto sender = context.batch_read(object, cb_state.slices, ropts, cb_state.ready_cb);
      struct TrackedOp {
        decltype(stdexec::connect(std::move(sender),
                                  ManualBytesReceiver{nullptr, nullptr, nullptr, nullptr})) op;
        std::atomic<int>* seq_counter;
        std::atomic<int>* out_seq;
        ~TrackedOp() noexcept
        {
          out_seq->store(seq_counter->fetch_add(1, std::memory_order_acq_rel) + 1,
                         std::memory_order_release);
        }
      } op_holder{stdexec::connect(std::move(sender),
                                   ManualBytesReceiver{&cb_state.done_m,
                                                       &cb_state.done_cv,
                                                       &cb_state.done,
                                                       &cb_state.outcome,
                                                       &seq,
                                                       &completion_seq}),
                  &seq,
                  &op_seq};

      // Intentionally pass `gate = nullptr` and a short close timeout so `~ScopedContextOpDrain()`
      // must enter `context.close()` and stamp `close_timeout_seq` before `releaser` opens `gate`.
      ScopedContextOpDrain drain_guard{context,
                                       cb_state.done_m,
                                       cb_state.done_cv,
                                       cb_state.done,
                                       nullptr,
                                       nullptr,
                                       &seq,
                                       nullptr,
                                       std::chrono::milliseconds{30},
                                       &close_timeout_seq};
      bool releaser_started{false};
      kvikio::detail::ScopeExit release_if_no_releaser([&]() noexcept {
        if (!releaser_started) { gate.release(); }
      });
      stdexec::start(op_holder.op);

      auto const h2d_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while ((hooks.async_obs.watch_ctx_hits.load(std::memory_order_acquire) == 0 ||
              hooks.ev_record_obs.script.completed_calls.load(std::memory_order_acquire) == 0) &&
             std::chrono::steady_clock::now() < h2d_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
      ASSERT_GE(hooks.async_obs.watch_ctx_hits.load(std::memory_order_acquire), 1U);
      ASSERT_GE(hooks.ev_record_obs.script.completed_calls.load(std::memory_order_acquire), 1U);

      releaser = launch_signal_gated_releaser(
        gate, close_timeout_seq, stop_releaser, seq, gate_released_seq);
      releaser_started = true;

      // Simulate 300 ms preemption before locking `done_m`: `releaser` must remain blocked on
      // `close_timeout_seq` so the 40 ms read wait still times out deterministically.
      std::this_thread::sleep_for(std::chrono::milliseconds{300});
      preempt1_done_seq.store(next_seq(), std::memory_order_release);

      {
        std::unique_lock lock(cb_state.done_m);
        timed_out = !cb_state.done_cv.wait_for(
          lock, std::chrono::milliseconds{40}, [&] { return cb_state.done; });
      }

      // Simulate 300 ms preemption after unlocking `done_m` and before `~ScopedContextOpDrain()`
      // checks `!*_done`: `gate` must remain closed until `context.close()` actually times out.
      std::this_thread::sleep_for(std::chrono::milliseconds{300});
      preempt2_done_seq.store(next_seq(), std::memory_order_release);
      // Unwind immediately while `!cb_state.done` (simulating a failed wait assertion):
      // `drain_guard` must close `context` and wait for terminal completion before `op_holder`,
      // `cb_state`, `hooks`, or `ctx_holder` destroy.
    }
  });
  caller.join();

  EXPECT_TRUE(timed_out);
  EXPECT_TRUE(final_succeeded);
  EXPECT_EQ(final_ready_count, 1U);
  EXPECT_GT(preempt1_done_seq.load(std::memory_order_acquire), 0);
  EXPECT_LT(preempt1_done_seq.load(std::memory_order_acquire),
            preempt2_done_seq.load(std::memory_order_acquire));
  EXPECT_LT(preempt2_done_seq.load(std::memory_order_acquire),
            close_timeout_seq.load(std::memory_order_acquire));
  EXPECT_LT(close_timeout_seq.load(std::memory_order_acquire),
            gate_released_seq.load(std::memory_order_acquire));
  EXPECT_LT(gate_released_seq.load(std::memory_order_acquire),
            completion_seq.load(std::memory_order_acquire));
  EXPECT_LT(completion_seq.load(std::memory_order_acquire), op_seq.load(std::memory_order_acquire));
  EXPECT_LT(op_seq.load(std::memory_order_acquire), cb_state_seq.load(std::memory_order_acquire));
  EXPECT_LT(cb_state_seq.load(std::memory_order_acquire), hook_seq.load(std::memory_order_acquire));
  EXPECT_LT(hook_seq.load(std::memory_order_acquire), ctx_seq.load(std::memory_order_acquire));
}

TEST_F(IoContextGpuTest,
       p2_8_primary_context_null_stream_explicit_device_0_uses_legacy_without_batch_or_ptds)
{
  ScopedPrimaryContext const primary_ctx{0};
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 64UL << 10;
  PatternFile const file{bytes};
  ScopedDeviceBuffer const d_buf{bytes};
  kvikio::test::fill_device_sync(d_buf.data(), 0x5A, bytes);

  kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
  kvikio::test::ScopedMemcpyAsyncFault async_obs;

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = bytes;
  opts.host_staging.budget_bytes = bytes;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  kx::ReadOptions ropts;
  ropts.stream    = nullptr;
  ropts.device_id = 0;

  auto const res =
    run_guarded_read(context, object, {{0, bytes}, nullptr, {}, d_buf.data()}, ropts);
  ASSERT_TRUE(res.completed_in_time);
  ASSERT_TRUE(res.outcome.succeeded()) << res.outcome.what();
  EXPECT_EQ(*res.outcome.value, bytes);
  EXPECT_EQ(async_obs.script.total_calls.load(std::memory_order_acquire), 1U);
  EXPECT_EQ(async_obs.last_stream.load(std::memory_order_acquire),
            reinterpret_cast<std::uintptr_t>(CU_STREAM_LEGACY));
  EXPECT_EQ(async_obs.last_ctx.load(std::memory_order_acquire),
            reinterpret_cast<std::uintptr_t>(primary_ctx.ctx));
  EXPECT_EQ(batch_obs.script.total_calls.load(std::memory_order_acquire), 0U);

  auto const landed = copy_device_elsewhere(d_buf.data(), bytes);
  EXPECT_TRUE(holds_pattern(landed.data(), 0, bytes));
  ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
}

TEST_F(IoContextGpuTest, p1_16_borrowed_batch_read_and_missed_capture_teardown_ordering)
{
  ScopedPrimaryContext const primary_ctx{0};
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t bytes = 64UL << 10;
  PatternFile const file{bytes};
  ScopedDeviceBuffer const d_buf{bytes};

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = bytes;
  opts.host_staging.budget_bytes = bytes;

  // (a) Normal borrowed `batch_read` wait timeout: independent thread waits for `close_timeout_seq`
  //     before opening `StreamGate`, even under 300 ms preemption stalls before locking `done_m`
  //     and before `~ScopedContextOpDrain()` runs; terminal completion strictly precedes borrowed
  //     `slices` and callback state destruction.
  {
    SCOPED_TRACE("borrowed_batch_read_timeout_drains_before_slices_and_callback_destroy");
    ScopedStream stream;
    StreamGate gate;
    std::atomic<int> seq{0};
    auto next_seq = [&]() noexcept { return seq.fetch_add(1, std::memory_order_acq_rel) + 1; };
    std::atomic<int> preempt1_done_seq{0};
    std::atomic<int> preempt2_done_seq{0};
    std::atomic<int> close_timeout_seq{0};
    std::atomic<int> gate_released_seq{0};
    std::atomic<int> completion_seq{0};
    std::atomic<int> slices_seq{0};
    std::atomic<int> cb_state_seq{0};
    std::atomic<bool> stop_releaser{false};
    bool timed_out{false};
    bool final_succeeded{false};
    std::size_t final_ready{0};

    std::thread releaser;
    kvikio::detail::ScopeExit join_releaser([&]() noexcept {
      stop_releaser.store(true, std::memory_order_release);
      gate.release();
      if (releaser.joinable()) { releaser.join(); }
    });

    {
      kvikio::test::ScopedEventRecordFault ev_record_obs;
      kx::IoContext context{opts};
      auto const object = context.open(file.path());

      struct CallbackState {
        std::mutex done_m;
        std::condition_variable done_cv;
        bool done{false};
        kvikio::test::Outcome<std::size_t> outcome{};
        std::atomic<std::size_t> ready_count{0};
        std::atomic<int>* seq;
        std::atomic<int>* out_seq;
        bool* final_succeeded;
        std::size_t* final_ready;
        ~CallbackState() noexcept
        {
          *final_succeeded = outcome.succeeded();
          *final_ready     = ready_count.load(std::memory_order_acquire);
          out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                         std::memory_order_release);
        }
      } cb_state{{}, {}, false, {}, 0, &seq, &cb_state_seq, &final_succeeded, &final_ready};

      struct TrackedSlices {
        std::array<kx::ReadSlice, 1> data;
        std::atomic<int>* seq;
        std::atomic<int>* out_seq;
        ~TrackedSlices() noexcept
        {
          out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                         std::memory_order_release);
        }
      } slices{{{{{0, bytes}, nullptr, {}, d_buf.data(), 301}}}, &seq, &slices_seq};

      kx::ReadyChunkCallback const ready_cb{
        +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
          auto* st = static_cast<CallbackState*>(user_data);
          st->ready_count.fetch_add(batch.size(), std::memory_order_acq_rel);
        },
        &cb_state};
      kx::ReadOptions ropts;
      ropts.stream    = stream.stream;
      ropts.device_id = 0;

      gate.enqueue_on(stream.stream);
      ASSERT_TRUE(gate.wait_entered());

      auto op = stdexec::connect(context.batch_read(object, slices.data, ropts, ready_cb),
                                 ManualBytesReceiver{&cb_state.done_m,
                                                     &cb_state.done_cv,
                                                     &cb_state.done,
                                                     &cb_state.outcome,
                                                     &seq,
                                                     &completion_seq});
      ScopedContextOpDrain drain_op{context,
                                    cb_state.done_m,
                                    cb_state.done_cv,
                                    cb_state.done,
                                    nullptr,
                                    nullptr,
                                    &seq,
                                    nullptr,
                                    std::chrono::milliseconds{30},
                                    &close_timeout_seq};
      bool releaser_started{false};
      kvikio::detail::ScopeExit release_if_no_releaser([&]() noexcept {
        if (!releaser_started) { gate.release(); }
      });
      stdexec::start(op);

      auto const ev_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (ev_record_obs.script.completed_calls.load(std::memory_order_acquire) == 0 &&
             std::chrono::steady_clock::now() < ev_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
      ASSERT_GE(ev_record_obs.script.completed_calls.load(std::memory_order_acquire), 1U);

      releaser = launch_signal_gated_releaser(
        gate, close_timeout_seq, stop_releaser, seq, gate_released_seq);
      releaser_started = true;

      std::this_thread::sleep_for(std::chrono::milliseconds{300});
      preempt1_done_seq.store(next_seq(), std::memory_order_release);

      {
        std::unique_lock lock(cb_state.done_m);
        timed_out = !cb_state.done_cv.wait_for(
          lock, std::chrono::milliseconds{40}, [&] { return cb_state.done; });
      }

      std::this_thread::sleep_for(std::chrono::milliseconds{300});
      preempt2_done_seq.store(next_seq(), std::memory_order_release);
    }

    stop_releaser.store(true, std::memory_order_release);
    if (releaser.joinable()) { releaser.join(); }

    EXPECT_TRUE(timed_out);
    EXPECT_TRUE(final_succeeded);
    EXPECT_EQ(final_ready, 1U);
    EXPECT_GT(preempt1_done_seq.load(std::memory_order_acquire), 0);
    EXPECT_LT(preempt1_done_seq.load(std::memory_order_acquire),
              preempt2_done_seq.load(std::memory_order_acquire));
    EXPECT_LT(preempt2_done_seq.load(std::memory_order_acquire),
              close_timeout_seq.load(std::memory_order_acquire));
    EXPECT_LT(close_timeout_seq.load(std::memory_order_acquire),
              gate_released_seq.load(std::memory_order_acquire));
    EXPECT_LT(gate_released_seq.load(std::memory_order_acquire),
              completion_seq.load(std::memory_order_acquire));
    EXPECT_LT(completion_seq.load(std::memory_order_acquire),
              slices_seq.load(std::memory_order_acquire));
    EXPECT_LT(slices_seq.load(std::memory_order_acquire),
              cb_state_seq.load(std::memory_order_acquire));
  }

  // (b) Simulated missed capture (`override_status = CU_STREAM_CAPTURE_STATUS_NONE`): when a
  //     capturing read times out, `ScopedContextOpDrain` must end the active capture FIRST before
  //     `context.close()` drains, avoiding a deadlock on invalidated-capture polling and finishing
  //     within a bounded duration before borrowed `slices` and callback state destroy.
  {
    SCOPED_TRACE("missed_capture_timeout_ends_capture_before_draining_context");
    ScopedStream stream;
    std::atomic<int> seq{0};
    int capture_end_seq{0};
    std::atomic<int> completion_seq{0};
    std::atomic<int> slices_seq{0};
    std::atomic<int> cb_state_seq{0};
    bool timed_out{false};
    bool capture_active_after_unwind{true};

    auto const t0 = std::chrono::steady_clock::now();
    {
      kvikio::test::ScopedMemcpyBatchAsyncFault batch_fault;
      batch_fault.disable_batch_api();
      kvikio::test::ScopedStreamIsCapturingFault cap_fault;
      kvikio::test::ScopedEventQueryFault ev_query_obs;
      kx::IoContext context{opts};
      auto const object = context.open(file.path());

      // Warm up worker context and event pool before starting capture.
      {
        kx::ReadOptions warm_opts;
        warm_opts.stream    = stream.stream;
        warm_opts.device_id = 0;
        auto const warm_res =
          run_guarded_read(context, object, {{0, bytes}, nullptr, {}, d_buf.data()}, warm_opts);
        ASSERT_TRUE(warm_res.completed_in_time);
        ASSERT_TRUE(warm_res.outcome.succeeded()) << warm_res.outcome.what();
      }
      ev_query_obs.script.reset_counters();

      kvikio::test::ScopedStreamCapture capture;
      ASSERT_EQ(capture.begin(stream.stream, CU_STREAM_CAPTURE_MODE_RELAXED), CUDA_SUCCESS);
      cap_fault.script.set_target_handle(stream.stream);
      cap_fault.override_status.store(static_cast<int>(CU_STREAM_CAPTURE_STATUS_NONE),
                                      std::memory_order_release);

      {
        struct CallbackState {
          std::mutex done_m;
          std::condition_variable done_cv;
          bool done{false};
          kvikio::test::Outcome<std::size_t> outcome{};
          std::atomic<int>* seq;
          std::atomic<int>* out_seq;
          ~CallbackState() noexcept
          {
            out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                           std::memory_order_release);
          }
        } cb_state{{}, {}, false, {}, &seq, &cb_state_seq};

        struct TrackedSlices {
          std::array<kx::ReadSlice, 1> data;
          std::atomic<int>* seq;
          std::atomic<int>* out_seq;
          ~TrackedSlices() noexcept
          {
            out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                           std::memory_order_release);
          }
        } slices{{{{{0, bytes}, nullptr, {}, d_buf.data(), 302}}}, &seq, &slices_seq};

        kx::ReadyChunkCallback const ready_cb{};
        kx::ReadOptions ropts;
        ropts.stream    = stream.stream;
        ropts.device_id = 0;

        auto op = stdexec::connect(context.batch_read(object, slices.data, ropts, ready_cb),
                                   ManualBytesReceiver{&cb_state.done_m,
                                                       &cb_state.done_cv,
                                                       &cb_state.done,
                                                       &cb_state.outcome,
                                                       &seq,
                                                       &completion_seq});
        ScopedContextOpDrain drain_op{context,
                                      cb_state.done_m,
                                      cb_state.done_cv,
                                      cb_state.done,
                                      nullptr,
                                      &capture,
                                      &seq,
                                      &capture_end_seq};
        stdexec::start(op);

        // Wait until worker actually polled the captured event (confirming missed-capture polling).
        auto const poll_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
        while (ev_query_obs.script.total_calls.load(std::memory_order_acquire) == 0 &&
               std::chrono::steady_clock::now() < poll_deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        EXPECT_GE(ev_query_obs.script.total_calls.load(std::memory_order_acquire), 1U);

        std::unique_lock lock(cb_state.done_m);
        timed_out = !cb_state.done_cv.wait_for(
          lock, std::chrono::milliseconds{60}, [&] { return cb_state.done; });
      }
      capture_active_after_unwind = capture.active();
      cap_fault.override_status.store(-1, std::memory_order_release);
    }
    auto const elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_TRUE(timed_out);
    EXPECT_FALSE(capture_active_after_unwind);
    EXPECT_LT(elapsed, std::chrono::seconds{10});
    EXPECT_GT(capture_end_seq, 0);
    EXPECT_LT(capture_end_seq, completion_seq.load(std::memory_order_acquire));
    EXPECT_LT(completion_seq.load(std::memory_order_acquire),
              slices_seq.load(std::memory_order_acquire));
    EXPECT_LT(slices_seq.load(std::memory_order_acquire),
              cb_state_seq.load(std::memory_order_acquire));
  }
}

TEST_F(IoContextGpuTest,
       p2_9_second_segment_capture_query_failure_preserves_first_slice_and_blocks_second_h2d)
{
  ScopedPrimaryContext const primary_ctx{0};
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t block_bytes = 64UL << 10;
  PatternFile const file{2U * block_bytes};
  ScopedDeviceBuffer const d_buf0{block_bytes};
  ScopedDeviceBuffer const d_buf1{block_bytes};
  ScopedStream stream;

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = block_bytes;
  opts.host_staging.budget_bytes = block_bytes;

  kvikio::test::ScopedStreamIsCapturingFault cap_fault;
  kvikio::test::ScopedMemcpyBatchAsyncFault batch_obs;
  kvikio::test::ScopedMemcpyAsyncFault async_obs;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  kx::ReadOptions ropts;
  ropts.stream    = stream.stream;
  ropts.device_id = 0;

  // Warm up reactor context & event pool, then reset counters.
  {
    auto const warm_res =
      run_guarded_read(context, object, {{0, block_bytes}, nullptr, {}, d_buf0.data()}, ropts);
    ASSERT_TRUE(warm_res.completed_in_time);
    ASSERT_TRUE(warm_res.outcome.succeeded()) << warm_res.outcome.what();
  }
  kvikio::test::fill_device_sync(d_buf0.data(), 0x5A, block_bytes);
  kvikio::test::fill_device_sync(d_buf1.data(), 0x5A, block_bytes);
  cap_fault.script.reset_counters();
  batch_obs.script.reset_counters();
  async_obs.script.reset_counters();

  // Fail ONLY the 2nd `cuStreamIsCapturing` query on `stream.stream` (1-based `on_call = 2`, i.e.,
  // slice 1 after slice 0 completes its H2D and delivers DEVICE ready using the sole 64 KiB block).
  cap_fault.script.set_target_handle(stream.stream);
  cap_fault.script.set_error(CUDA_ERROR_INVALID_HANDLE, /*max_failures=*/1, /*on_call=*/2);

  struct ReadyTracker {
    std::mutex m;
    std::vector<std::uint64_t> device_ids;
  } tracker;
  kx::ReadyChunkCallback const ready_cb{
    +[](std::span<kx::ReadyChunk const> batch, void* user_data) noexcept {
      auto* t = static_cast<ReadyTracker*>(user_data);
      std::lock_guard lock(t->m);
      for (auto const& c : batch) {
        if (c.memory_kind == kx::MemoryKind::DEVICE) { t->device_ids.push_back(c.id); }
      }
    },
    &tracker};

  std::array<kx::ReadSlice, 2> const slices{{
    {{0, block_bytes}, nullptr, {}, d_buf0.data(), 201},
    {{block_bytes, block_bytes}, nullptr, {}, d_buf1.data(), 202},
  }};
  auto const batch_res = run_borrowed_batch_read(context, object, slices, ropts, ready_cb);
  ASSERT_TRUE(batch_res.completed_in_time);
  EXPECT_EQ(batch_res.terminal_calls, 1U);
  ASSERT_EQ(batch_res.outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
  auto const err_code = kvikio::test::extract_cuda_error(batch_res.outcome.error);
  ASSERT_TRUE(err_code.has_value()) << batch_res.outcome.what();
  EXPECT_EQ(*err_code, CUDA_ERROR_INVALID_HANDLE);
  EXPECT_EQ(cap_fault.script.injected_calls.load(std::memory_order_acquire), 1U);

  auto const total_h2d = batch_obs.script.total_calls.load(std::memory_order_acquire) +
                         async_obs.script.total_calls.load(std::memory_order_acquire);
  EXPECT_EQ(total_h2d, 1U);
  {
    std::lock_guard lock(tracker.m);
    ASSERT_EQ(tracker.device_ids.size(), 1U);
    EXPECT_EQ(tracker.device_ids[0], 201U);
  }
  auto const host0 = copy_device_elsewhere(d_buf0.data(), block_bytes);
  EXPECT_TRUE(holds_pattern(host0.data(), 0, block_bytes));
  auto const host1 = copy_device_elsewhere(d_buf1.data(), block_bytes);
  EXPECT_TRUE(std::all_of(host1.begin(), host1.end(), [](std::uint8_t b) { return b == 0x5A; }));

  // Subsequent normal read must reuse the released sole staging block and populate `d_buf1`.
  cap_fault.script.clear();
  std::array<kx::ReadSlice, 1> const retry_slice{
    {{{block_bytes, block_bytes}, nullptr, {}, d_buf1.data(), 203}}};
  auto const retry_res = run_borrowed_batch_read(context, object, retry_slice, ropts, ready_cb);
  ASSERT_TRUE(retry_res.completed_in_time);
  ASSERT_TRUE(retry_res.outcome.succeeded()) << retry_res.outcome.what();
  auto const host1_after = copy_device_elsewhere(d_buf1.data(), block_bytes);
  EXPECT_TRUE(holds_pattern(host1_after.data(), block_bytes, block_bytes));
  ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
}

TEST_F(IoContextGpuTest, p1_17_dual_target_reader_and_close_timeout_drain_before_teardown)
{
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t total_bytes = 96UL << 10;
  constexpr kx::ByteRange dev_sub{32UL << 10, 32UL << 10};
  PatternFile const file{total_bytes};
  std::vector<std::uint8_t> pageable_host(total_bytes, 0xEE);
  ScopedDeviceBuffer const d_buf{dev_sub.size};

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 128UL << 10;

  // (a) Single-worker dual-target reader thread with shortened wait timeout; hold the sole worker
  //     for 80 ms (> the 40 ms wait window) before it picks up the dual-target read so the test
  //     proves the reader waits for `EventRecord` before timing out, then an independent thread
  //     opens StreamGate after timeout and terminal completion strictly precedes op, slices, and
  //     callback state destruction under ASan/TSan.
  {
    SCOPED_TRACE("dual_target_reader_timeout_drains_before_op_slices_and_callback_destroy");
    ScopedStream stream;
    StreamGate gate;
    std::vector<char> delay_host(4096, 0);
    std::atomic<int> seq{0};
    auto next_seq = [&]() noexcept { return seq.fetch_add(1, std::memory_order_acq_rel) + 1; };
    std::atomic<int> ev_observed_seq{0};
    std::atomic<int> timeout_seq{0};
    std::atomic<int> close_timeout_seq{0};
    std::atomic<int> gate_released_seq{0};
    std::atomic<int> completion_seq{0};
    std::atomic<int> op_seq{0};
    std::atomic<int> slices_seq{0};
    std::atomic<int> cb_state_seq{0};
    std::atomic<bool> worker_in_delay{false};
    std::atomic<bool> dual_op_started{false};
    std::atomic<bool> read_timed_out{false};
    std::atomic<bool> stop_helpers{false};
    std::atomic<bool> final_succeeded{false};
    std::atomic<int> final_host_count{0};
    std::atomic<int> final_device_count{0};

    std::thread releaser;
    std::thread dual_reader;

    {
      kvikio::test::ScopedEventRecordFault ev_record_obs;
      kx::IoContext context{opts};
      auto const object = context.open(file.path());

      gate.enqueue_on(stream.stream);
      ASSERT_TRUE(gate.wait_entered());

      struct DelayState {
        std::mutex done_m;
        std::condition_variable done_cv;
        bool done{false};
        kvikio::test::Outcome<std::size_t> outcome{};
        std::atomic<bool>* worker_in_delay;
        std::atomic<bool>* dual_op_started;
        std::atomic<bool>* stop_helpers;
      } delay_state{{}, {}, false, {}, &worker_in_delay, &dual_op_started, &stop_helpers};
      std::array<kx::ReadSlice, 1> const delay_slices{
        {{{0, delay_host.size()}, delay_host.data()}}};
      kx::ReadyChunkCallback const delay_cb{
        +[](std::span<kx::ReadyChunk const>, void* ud) noexcept {
          auto* st = static_cast<DelayState*>(ud);
          st->worker_in_delay->store(true, std::memory_order_release);
          auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
          while (!st->dual_op_started->load(std::memory_order_acquire) &&
                 !st->stop_helpers->load(std::memory_order_acquire) &&
                 std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
          }
          if (!st->stop_helpers->load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds{80});
          }
        },
        &delay_state};
      auto delay_op = stdexec::connect(
        context.batch_read(object, delay_slices, {}, delay_cb),
        ManualBytesReceiver{
          &delay_state.done_m, &delay_state.done_cv, &delay_state.done, &delay_state.outcome});
      ScopedContextOpDrain drain_delay_op{
        context, delay_state.done_m, delay_state.done_cv, delay_state.done};
      kvikio::detail::ScopeExit release_and_join([&]() noexcept {
        stop_helpers.store(true, std::memory_order_release);
        gate.release();
        if (releaser.joinable()) { releaser.join(); }
        if (dual_reader.joinable()) { dual_reader.join(); }
      });
      stdexec::start(delay_op);

      auto const delay_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (!worker_in_delay.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < delay_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
      ASSERT_TRUE(worker_in_delay.load(std::memory_order_acquire));

      releaser = launch_signal_gated_releaser(gate,
                                              close_timeout_seq,
                                              stop_helpers,
                                              seq,
                                              gate_released_seq,
                                              std::chrono::milliseconds{20});

      dual_reader = std::thread([&] {
        struct CallbackState {
          std::mutex done_m;
          std::condition_variable done_cv;
          bool done{false};
          kvikio::test::Outcome<std::size_t> outcome{};
          std::mutex ready_m;
          int host_count{0};
          int device_count{0};
          std::atomic<int>* seq;
          std::atomic<int>* out_seq;
          std::atomic<bool>* final_succeeded;
          std::atomic<int>* final_host_count;
          std::atomic<int>* final_device_count;
          ~CallbackState() noexcept
          {
            final_succeeded->store(outcome.succeeded(), std::memory_order_release);
            {
              std::lock_guard lock(ready_m);
              final_host_count->store(host_count, std::memory_order_release);
              final_device_count->store(device_count, std::memory_order_release);
            }
            out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                           std::memory_order_release);
          }
        } cb_state{{},
                   {},
                   false,
                   {},
                   {},
                   0,
                   0,
                   &seq,
                   &cb_state_seq,
                   &final_succeeded,
                   &final_host_count,
                   &final_device_count};

        struct TrackedSlices {
          std::array<kx::ReadSlice, 1> data;
          std::atomic<int>* seq;
          std::atomic<int>* out_seq;
          ~TrackedSlices() noexcept
          {
            out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                           std::memory_order_release);
          }
        } slices{{{{{0, total_bytes}, pageable_host.data(), {}, d_buf.data(), 42, dev_sub}}},
                 &seq,
                 &slices_seq};

        kx::ReadyChunkCallback const ready_cb{
          +[](std::span<kx::ReadyChunk const> batch, void* ud) noexcept {
            auto* st = static_cast<CallbackState*>(ud);
            std::lock_guard lock(st->ready_m);
            for (auto const& chunk : batch) {
              if (chunk.memory_kind == kx::MemoryKind::HOST) {
                ++st->host_count;
              } else {
                ++st->device_count;
              }
            }
          },
          &cb_state};
        kx::ReadOptions ropts;
        ropts.stream    = stream.stream;
        ropts.device_id = 0;

        kvikio::detail::ScopeExit on_op_dtor([&]() noexcept {
          op_seq.store(seq.fetch_add(1, std::memory_order_acq_rel) + 1, std::memory_order_release);
        });
        auto op = stdexec::connect(context.batch_read(object, slices.data, ropts, ready_cb),
                                   ManualBytesReceiver{&cb_state.done_m,
                                                       &cb_state.done_cv,
                                                       &cb_state.done,
                                                       &cb_state.outcome,
                                                       &seq,
                                                       &completion_seq});
        ScopedContextOpDrain drain_op{context,
                                      cb_state.done_m,
                                      cb_state.done_cv,
                                      cb_state.done,
                                      nullptr,
                                      nullptr,
                                      &seq,
                                      nullptr,
                                      std::chrono::milliseconds{30},
                                      &close_timeout_seq};
        stdexec::start(op);
        dual_op_started.store(true, std::memory_order_release);

        auto const ev_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
        while (ev_record_obs.script.completed_calls.load(std::memory_order_acquire) == 0 &&
               !stop_helpers.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < ev_deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        if (ev_record_obs.script.completed_calls.load(std::memory_order_acquire) >= 1U) {
          ev_observed_seq.store(next_seq(), std::memory_order_release);
        }

        std::unique_lock lock(cb_state.done_m);
        bool const completed = cb_state.done_cv.wait_for(
          lock, std::chrono::milliseconds{40}, [&] { return cb_state.done; });
        if (!completed) {
          timeout_seq.store(next_seq(), std::memory_order_release);
          read_timed_out.store(true, std::memory_order_release);
        }
      });

      dual_reader.join();
      stop_helpers.store(true, std::memory_order_release);
      releaser.join();
      {
        std::unique_lock lock(delay_state.done_m);
        ASSERT_TRUE(delay_state.done_cv.wait_for(
          lock, std::chrono::seconds{5}, [&] { return delay_state.done; }));
      }
      ASSERT_TRUE(delay_state.outcome.succeeded()) << delay_state.outcome.what();
      EXPECT_GE(ev_record_obs.script.completed_calls.load(std::memory_order_acquire), 1U);
    }

    EXPECT_GT(ev_observed_seq.load(std::memory_order_acquire), 0);
    EXPECT_TRUE(read_timed_out.load(std::memory_order_acquire));
    EXPECT_TRUE(final_succeeded.load(std::memory_order_acquire));
    EXPECT_EQ(final_host_count.load(std::memory_order_acquire), 1);
    EXPECT_EQ(final_device_count.load(std::memory_order_acquire), 1);
    EXPECT_LT(ev_observed_seq.load(std::memory_order_acquire),
              timeout_seq.load(std::memory_order_acquire));
    EXPECT_LT(timeout_seq.load(std::memory_order_acquire),
              close_timeout_seq.load(std::memory_order_acquire));
    EXPECT_LT(close_timeout_seq.load(std::memory_order_acquire),
              gate_released_seq.load(std::memory_order_acquire));
    EXPECT_LT(gate_released_seq.load(std::memory_order_acquire),
              completion_seq.load(std::memory_order_acquire));
    EXPECT_LT(completion_seq.load(std::memory_order_acquire),
              op_seq.load(std::memory_order_acquire));
    EXPECT_LT(op_seq.load(std::memory_order_acquire), slices_seq.load(std::memory_order_acquire));
    EXPECT_LT(slices_seq.load(std::memory_order_acquire),
              cb_state_seq.load(std::memory_order_acquire));
  }

  // (b) Both read wait AND `context.close()` wait time out while StreamGate is still closed:
  //     `ScopedContextOpDrain` must keep `op`, `slices`, and callback state alive across the
  //     close timeout until an independent thread releases the gate and terminal completion lands.
  {
    SCOPED_TRACE("close_wait_timeout_still_keeps_op_slices_and_callback_alive_until_completion");
    ScopedStream stream;
    StreamGate gate;
    std::atomic<int> seq{0};
    std::atomic<int> close_timeout_seq{0};
    std::atomic<int> gate_released_seq{0};
    std::atomic<int> completion_seq{0};
    std::atomic<int> op_seq{0};
    std::atomic<int> slices_seq{0};
    std::atomic<int> cb_state_seq{0};
    std::atomic<bool> stop_releaser{false};
    bool read_timed_out{false};
    bool final_succeeded{false};

    std::thread releaser;

    {
      kvikio::test::ScopedEventRecordFault ev_record_obs;
      kx::IoContext context{opts};
      auto const object = context.open(file.path());

      gate.enqueue_on(stream.stream);
      ASSERT_TRUE(gate.wait_entered());

      releaser = launch_signal_gated_releaser(gate,
                                              close_timeout_seq,
                                              stop_releaser,
                                              seq,
                                              gate_released_seq,
                                              std::chrono::milliseconds{20});
      kvikio::detail::ScopeExit release_and_join_b([&]() noexcept {
        stop_releaser.store(true, std::memory_order_release);
        gate.release();
        if (releaser.joinable()) { releaser.join(); }
      });

      struct CallbackState {
        std::mutex done_m;
        std::condition_variable done_cv;
        bool done{false};
        kvikio::test::Outcome<std::size_t> outcome{};
        std::atomic<int>* seq;
        std::atomic<int>* out_seq;
        bool* final_succeeded;
        ~CallbackState() noexcept
        {
          *final_succeeded = outcome.succeeded();
          out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                         std::memory_order_release);
        }
      } cb_state{{}, {}, false, {}, &seq, &cb_state_seq, &final_succeeded};

      struct TrackedSlices {
        std::array<kx::ReadSlice, 1> data;
        std::atomic<int>* seq;
        std::atomic<int>* out_seq;
        ~TrackedSlices() noexcept
        {
          out_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                         std::memory_order_release);
        }
      } slices{{{{{0, total_bytes}, pageable_host.data(), {}, d_buf.data(), 43, dev_sub}}},
               &seq,
               &slices_seq};

      kx::ReadOptions ropts;
      ropts.stream    = stream.stream;
      ropts.device_id = 0;

      {
        kvikio::detail::ScopeExit on_op_dtor([&]() noexcept {
          op_seq.store(seq.fetch_add(1, std::memory_order_acq_rel) + 1, std::memory_order_release);
        });
        auto op = stdexec::connect(context.batch_read(object, slices.data, ropts),
                                   ManualBytesReceiver{&cb_state.done_m,
                                                       &cb_state.done_cv,
                                                       &cb_state.done,
                                                       &cb_state.outcome,
                                                       &seq,
                                                       &completion_seq});
        ScopedContextOpDrain drain_op{context,
                                      cb_state.done_m,
                                      cb_state.done_cv,
                                      cb_state.done,
                                      nullptr,
                                      nullptr,
                                      &seq,
                                      nullptr,
                                      std::chrono::milliseconds{40},
                                      &close_timeout_seq};
        stdexec::start(op);

        auto const ev_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
        while (ev_record_obs.script.completed_calls.load(std::memory_order_acquire) == 0 &&
               std::chrono::steady_clock::now() < ev_deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        ASSERT_GE(ev_record_obs.script.completed_calls.load(std::memory_order_acquire), 1U);

        std::unique_lock lock(cb_state.done_m);
        read_timed_out = !cb_state.done_cv.wait_for(
          lock, std::chrono::milliseconds{30}, [&] { return cb_state.done; });
      }
      releaser.join();
    }

    EXPECT_TRUE(read_timed_out);
    EXPECT_TRUE(final_succeeded);
    EXPECT_GT(close_timeout_seq.load(std::memory_order_acquire), 0);
    EXPECT_LT(close_timeout_seq.load(std::memory_order_acquire),
              gate_released_seq.load(std::memory_order_acquire));
    EXPECT_LT(gate_released_seq.load(std::memory_order_acquire),
              completion_seq.load(std::memory_order_acquire));
    EXPECT_LT(completion_seq.load(std::memory_order_acquire),
              op_seq.load(std::memory_order_acquire));
    EXPECT_LT(op_seq.load(std::memory_order_acquire), slices_seq.load(std::memory_order_acquire));
    EXPECT_LT(slices_seq.load(std::memory_order_acquire),
              cb_state_seq.load(std::memory_order_acquire));
  }
}
