/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box GPU unit tests for HostStagingPool (external pinned block validation, self-allocated
// mmap + cuMemHostRegister pools, CUDA context preservation, and move semantics).

#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/host_staging.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"
#include "experimental/object.hpp"
#include "experimental/read_request.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"
#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

namespace {

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

using kvikio::test::has_cuda_gpu;
using kvikio::test::ScopedDeviceBuffer;
using kvikio::test::ScopedNonPrimaryContext;
using kvikio::test::ScopedPrimaryContext;
using kvikio::test::ScopedStream;
using kvikio::test::StreamGate;

}  // namespace

TEST(HostStagingPoolTest, empty_pool_reports_zero)
{
  kd::HostStagingPool const default_pool;
  EXPECT_TRUE(default_pool.empty());
  EXPECT_EQ(default_pool.total_bytes(), 0U);
  EXPECT_EQ(default_pool.block_bytes(), 0U);
  EXPECT_EQ(default_pool.num_reactors(), 0U);

  auto const created = kd::HostStagingPool::create(kx::HostStagingOptions{}, 4);
  EXPECT_TRUE(created.empty());
  EXPECT_EQ(created.total_bytes(), 0U);
  EXPECT_EQ(created.block_bytes(), 0U);
}

TEST(HostStagingPoolTest, external_portable_blocks_partition_evenly_and_retain_owner)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t chunk_bytes = 64UL << 10;
  constexpr std::size_t total_count = 6;

  // 1. Portable blocks allocated via cuMemHostAlloc.
  std::vector<void*> alloc_blocks;
  alloc_blocks.reserve(total_count);
  kvikio::detail::ScopeExit free_alloc_blocks([&] {
    for (void* ptr : alloc_blocks) {
      (void)cuda.MemFreeHost(ptr);
    }
  });
  for (std::size_t i = 0; i < total_count; ++i) {
    void* ptr = nullptr;
    ASSERT_EQ(cuda.MemHostAlloc(&ptr, chunk_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
    alloc_blocks.push_back(ptr);
  }

  // Exact match: blocks.size() == N.
  {
    kx::HostStagingOptions opts;
    opts.block_bytes = chunk_bytes;
    opts.blocks.assign(alloc_blocks.begin(), alloc_blocks.begin() + 4);
    auto pool = kd::HostStagingPool::from_external(opts, 4);
    EXPECT_FALSE(pool.empty());
    EXPECT_EQ(pool.total_bytes(), 4 * chunk_bytes);
    EXPECT_EQ(pool.block_bytes(), chunk_bytes);
    EXPECT_EQ(pool.num_reactors(), 4U);
    for (std::size_t i = 0; i < 4; ++i) {
      auto const slice = pool.blocks_for_reactor(i);
      ASSERT_EQ(slice.size(), 1U);
      EXPECT_EQ(slice[0], alloc_blocks[i]);
    }
  }

  // Uneven partition: 6 blocks across 4 reactors -> [2, 2, 1, 1], with blocks_owner retained.
  std::weak_ptr<int> weak_owner;
  {
    auto owner = std::make_shared<int>(42);
    weak_owner = owner;
    kx::HostStagingOptions opts;
    opts.block_bytes  = chunk_bytes;
    opts.blocks       = alloc_blocks;
    opts.blocks_owner = std::move(owner);

    auto pool  = kd::HostStagingPool::create(opts, 4);
    auto moved = std::move(pool);
    EXPECT_TRUE(pool.empty());
    EXPECT_FALSE(weak_owner.expired());
    EXPECT_EQ(moved.total_bytes(), 6 * chunk_bytes);
    EXPECT_EQ(moved.blocks_for_reactor(0).size(), 2U);
    EXPECT_EQ(moved.blocks_for_reactor(1).size(), 2U);
    EXPECT_EQ(moved.blocks_for_reactor(2).size(), 1U);
    EXPECT_EQ(moved.blocks_for_reactor(3).size(), 1U);
    EXPECT_EQ(moved.blocks_for_reactor(0)[0], alloc_blocks[0]);
    EXPECT_EQ(moved.blocks_for_reactor(0)[1], alloc_blocks[1]);
    EXPECT_EQ(moved.blocks_for_reactor(1)[0], alloc_blocks[2]);
    EXPECT_EQ(moved.blocks_for_reactor(1)[1], alloc_blocks[3]);
    EXPECT_EQ(moved.blocks_for_reactor(2)[0], alloc_blocks[4]);
    EXPECT_EQ(moved.blocks_for_reactor(3)[0], alloc_blocks[5]);
  }
  EXPECT_TRUE(weak_owner.expired());

  // 2. Portable blocks registered via mmap + cuMemHostRegister, validated from a thread with no
  // current CUDA context (confirming null context is preserved).
  void* const mapped =
    ::mmap(nullptr, 2 * chunk_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapped, MAP_FAILED);
  ASSERT_EQ(cuda.MemHostRegister(
              mapped, 2 * chunk_bytes, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP),
            CUDA_SUCCESS);
  kvikio::detail::ScopeExit cleanup_mapped([&] {
    (void)cuda.MemHostUnregister(mapped);
    (void)::munmap(mapped, 2 * chunk_bytes);
  });

  std::thread([&] {
    CUcontext before{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&before), CUDA_SUCCESS);
    ASSERT_EQ(before, nullptr);

    kx::HostStagingOptions opts;
    opts.block_bytes = chunk_bytes;
    opts.blocks      = {mapped, static_cast<std::uint8_t*>(mapped) + chunk_bytes};
    auto pool        = kd::HostStagingPool::from_external(opts, 2);
    EXPECT_EQ(pool.total_bytes(), 2 * chunk_bytes);

    CUcontext after{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&after), CUDA_SUCCESS);
    EXPECT_EQ(after, nullptr);
  }).join();
}

TEST(HostStagingPoolTest, external_blocks_validation_rejects_invalid_inputs)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t chunk_bytes = 8192;
  void* portable_ptr                = nullptr;
  ASSERT_EQ(cuda.MemHostAlloc(&portable_ptr, 2 * chunk_bytes, CU_MEMHOSTALLOC_PORTABLE),
            CUDA_SUCCESS);
  void* unpinned_ptr = std::aligned_alloc(4096, chunk_bytes);
  ASSERT_NE(unpinned_ptr, nullptr);
  void* reg_non_portable =
    ::mmap(nullptr, chunk_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reg_non_portable, MAP_FAILED);
  ASSERT_EQ(cuda.MemHostRegister(reg_non_portable, chunk_bytes, 0), CUDA_SUCCESS);
  // Registered slab with two 4 KiB blocks (to test portable slab acceptance + tail overflow check).
  void* reg_portable_slab =
    ::mmap(nullptr, 2 * chunk_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reg_portable_slab, MAP_FAILED);
  ASSERT_EQ(cuda.MemHostRegister(reg_portable_slab, chunk_bytes, CU_MEMHOSTREGISTER_PORTABLE),
            CUDA_SUCCESS);

  kvikio::detail::ScopeExit cleanup([&] {
    (void)cuda.MemHostUnregister(reg_portable_slab);
    (void)::munmap(reg_portable_slab, 2 * chunk_bytes);
    (void)cuda.MemHostUnregister(reg_non_portable);
    (void)::munmap(reg_non_portable, chunk_bytes);
    std::free(unpinned_ptr);
    (void)cuda.MemFreeHost(portable_ptr);
  });

  unsigned int non_portable_flags = 0;
  ASSERT_EQ(cuda.MemHostGetFlags(&non_portable_flags, reg_non_portable), CUDA_SUCCESS);
  ASSERT_EQ(non_portable_flags & CU_MEMHOSTREGISTER_PORTABLE, 0U);

  auto const make_opts = [&](std::vector<void*> ptrs, std::size_t blk = 4096) {
    kx::HostStagingOptions opts;
    opts.block_bytes = blk;
    opts.blocks      = std::move(ptrs);
    return opts;
  };

  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({portable_ptr}), 0),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({portable_ptr}), 2),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({portable_ptr}, 0), 1),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({portable_ptr}, 1000), 1),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({nullptr}), 1),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(
                 make_opts({static_cast<std::uint8_t*>(portable_ptr) + 64}), 1),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({unpinned_ptr}), 1),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({reg_non_portable}), 1),
               std::invalid_argument);

  // Duplicate and partially overlapping blocks are rejected regardless of caller ordering, while
  // adjacent non-overlapping blocks preserve caller ordering.
  auto* const p = static_cast<std::uint8_t*>(portable_ptr);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({p, p}, chunk_bytes), 2),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({p, p + 4096}, chunk_bytes), 2),
               std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(make_opts({p + 4096, p}, chunk_bytes), 2),
               std::invalid_argument);
  {
    auto const non_overlapping =
      kd::HostStagingPool::from_external(make_opts({p + chunk_bytes, p}, chunk_bytes), 2);
    EXPECT_EQ(non_overlapping.blocks_for_reactor(0)[0], static_cast<void*>(p + chunk_bytes));
    EXPECT_EQ(non_overlapping.blocks_for_reactor(1)[0], static_cast<void*>(p));
  }

  // First 8 KiB is registered portable, second 8 KiB is unpinned: 16 KiB block must be rejected.
  EXPECT_THROW(
    (void)kd::HostStagingPool::from_external(make_opts({reg_portable_slab}, 2 * chunk_bytes), 1),
    std::invalid_argument);
  // Valid 8 KiB registered portable block is accepted.
  EXPECT_NO_THROW({
    auto const valid_pool =
      kd::HostStagingPool::from_external(make_opts({reg_portable_slab}, chunk_bytes), 1);
    EXPECT_EQ(valid_pool.total_bytes(), chunk_bytes);
  });

  kx::HostStagingOptions conflict = make_opts({portable_ptr});
  conflict.budget_bytes           = 4096;
  EXPECT_THROW((void)kd::HostStagingPool::from_external(conflict, 1), std::invalid_argument);
  EXPECT_THROW((void)kd::HostStagingPool::create(conflict, 1), std::invalid_argument);

  kx::HostStagingOptions owner_only;
  owner_only.blocks_owner = std::make_shared<int>(1);
  EXPECT_THROW((void)kd::HostStagingPool::from_external(owner_only, 1), std::invalid_argument);

  // Device ordinal is forwarded when establishing a temporary CUDA context on a contextless thread.
  std::thread([&] {
    CUcontext before{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&before), CUDA_SUCCESS);
    ASSERT_EQ(before, nullptr);
    try {
      (void)kd::HostStagingPool::create(make_opts({portable_ptr}, chunk_bytes), 1, 999);
      ADD_FAILURE() << "expected CudaError for invalid device_id";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_INVALID_DEVICE);
    }
    CUcontext after{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&after), CUDA_SUCCESS);
    EXPECT_EQ(after, nullptr);
  }).join();

  // Sticky / non-INVALID_VALUE driver errors from cuMemHostGetFlags propagate as CudaError.
  {
    auto* const saved_flags_fn = cuda.MemHostGetFlags;
    kvikio::detail::ScopeExit restore_flags_fn(
      [&cuda, saved_flags_fn] { cuda.MemHostGetFlags = saved_flags_fn; });
    cuda.MemHostGetFlags =
      +[](unsigned int*, void*) -> CUresult { return CUDA_ERROR_ILLEGAL_ADDRESS; };
    try {
      (void)kd::HostStagingPool::from_external(make_opts({portable_ptr}, chunk_bytes), 1);
      ADD_FAILURE() << "expected CudaError on CUDA_ERROR_ILLEGAL_ADDRESS from cuMemHostGetFlags";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_ILLEGAL_ADDRESS);
    }
  }

  // Non-success cuCtxGetCurrent propagates as CudaError instead of falling through.
  {
    auto* const saved_get_fn = cuda.CtxGetCurrent;
    kvikio::detail::ScopeExit restore_get_fn(
      [&cuda, saved_get_fn] { cuda.CtxGetCurrent = saved_get_fn; });
    cuda.CtxGetCurrent = +[](CUcontext*) -> CUresult { return CUDA_ERROR_ILLEGAL_ADDRESS; };
    try {
      (void)kd::HostStagingPool::from_external(make_opts({portable_ptr}, chunk_bytes), 1);
      ADD_FAILURE() << "expected CudaError on CUDA_ERROR_ILLEGAL_ADDRESS from cuCtxGetCurrent";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_ILLEGAL_ADDRESS);
    }
  }
}

TEST(HostStagingPoolTest, self_allocated_pool_registers_portable_and_preserves_null_context)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  auto& cuda = kvikio::cudaAPI::instance();

  constexpr std::size_t chunk_bytes = 64UL << 10;
  constexpr std::size_t reactors    = 2;

  std::thread([&] {
    CUcontext ctx_before{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&ctx_before), CUDA_SUCCESS);
    ASSERT_EQ(ctx_before, nullptr);

    kx::HostStagingOptions opts;
    // Budget rounds down to 3 blocks per reactor.
    opts.budget_bytes = 3 * chunk_bytes + 4096;
    opts.block_bytes  = chunk_bytes;
    std::array<int, 1> const cpus{0};

    {
      auto pool = kd::HostStagingPool::allocate(opts, reactors, 0, cpus);

      CUcontext ctx_after_alloc{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&ctx_after_alloc), CUDA_SUCCESS);
      EXPECT_EQ(ctx_after_alloc, nullptr);

      EXPECT_FALSE(pool.empty());
      EXPECT_EQ(pool.block_bytes(), chunk_bytes);
      EXPECT_EQ(pool.num_reactors(), reactors);
      EXPECT_EQ(pool.total_bytes(), reactors * 3 * chunk_bytes);
      EXPECT_EQ(pool.blocks_for_reactor(0).size(), 3U);
      EXPECT_EQ(pool.blocks_for_reactor(1).size(), 3U);

      // Verify PORTABLE | DEVICEMAP flags on every block under a valid context.
      {
        ScopedPrimaryContext const check_ctx;
        ASSERT_TRUE(check_ctx.active);
        for (std::size_t reactor_idx = 0; reactor_idx < reactors; ++reactor_idx) {
          for (void* const ptr : pool.blocks_for_reactor(reactor_idx)) {
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(ptr) % 4096U, 0U);
            unsigned int flags = 0;
            ASSERT_EQ(cuda.MemHostGetFlags(&flags, ptr), CUDA_SUCCESS);
            EXPECT_NE(flags & CU_MEMHOSTREGISTER_PORTABLE, 0U);
            EXPECT_NE(flags & CU_MEMHOSTREGISTER_DEVICEMAP, 0U);
          }
        }
      }

      CUcontext ctx_before_destroy{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&ctx_before_destroy), CUDA_SUCCESS);
      EXPECT_EQ(ctx_before_destroy, nullptr);
    }

    CUcontext ctx_after_destroy{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&ctx_after_destroy), CUDA_SUCCESS);
    EXPECT_EQ(ctx_after_destroy, nullptr);
  }).join();
}

TEST(HostStagingPoolTest, live_move_assignment_releases_overwritten_pool_cleanly)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  auto& cuda = kvikio::cudaAPI::instance();

  constexpr std::size_t chunk_bytes = 64UL << 10;

  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  void* ext_a = nullptr;
  void* ext_b = nullptr;
  ASSERT_EQ(cuda.MemHostAlloc(&ext_a, chunk_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  ASSERT_EQ(cuda.MemHostAlloc(&ext_b, 2 * chunk_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_ext([&] {
    (void)cuda.MemFreeHost(ext_b);
    (void)cuda.MemFreeHost(ext_a);
  });

  // Run on a thread with nullptr CUDA context to verify every release preserves null context.
  std::thread([&] {
    auto const expect_null_ctx = [&cuda] {
      CUcontext current{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&current), CUDA_SUCCESS);
      EXPECT_EQ(current, nullptr);
    };
    expect_null_ctx();

    // 1. Live external pool move-assigned over live external pool releases overwritten owner.
    std::weak_ptr<int> weak_a;
    std::weak_ptr<int> weak_b;
    {
      auto owner_a = std::make_shared<int>(1);
      auto owner_b = std::make_shared<int>(2);
      weak_a       = owner_a;
      weak_b       = owner_b;

      kx::HostStagingOptions opts_a;
      opts_a.block_bytes  = chunk_bytes;
      opts_a.blocks       = {ext_a};
      opts_a.blocks_owner = std::move(owner_a);

      kx::HostStagingOptions opts_b;
      opts_b.block_bytes  = chunk_bytes;
      opts_b.blocks       = {ext_b, static_cast<std::uint8_t*>(ext_b) + chunk_bytes};
      opts_b.blocks_owner = std::move(owner_b);

      auto pool_a = kd::HostStagingPool::from_external(opts_a, 1);
      auto pool_b = kd::HostStagingPool::from_external(opts_b, 2);
      opts_a.blocks_owner.reset();
      opts_b.blocks_owner.reset();
      EXPECT_FALSE(weak_a.expired());
      EXPECT_FALSE(weak_b.expired());

      pool_a = std::move(pool_b);
      EXPECT_TRUE(weak_a.expired());
      EXPECT_FALSE(weak_b.expired());
      EXPECT_TRUE(pool_b.empty());
      EXPECT_EQ(pool_a.total_bytes(), 2 * chunk_bytes);
      EXPECT_EQ(pool_a.num_reactors(), 2U);
      EXPECT_EQ(pool_a.blocks_for_reactor(0)[0], ext_b);
      expect_null_ctx();

      // 2. Live self-allocated pool move-assigned over live external pool releases external owner.
      kx::HostStagingOptions alloc_opts_1;
      alloc_opts_1.block_bytes  = chunk_bytes;
      alloc_opts_1.budget_bytes = chunk_bytes;
      auto alloc_1              = kd::HostStagingPool::allocate(alloc_opts_1, 1, 0);

      pool_a = std::move(alloc_1);
      EXPECT_TRUE(weak_b.expired());
      EXPECT_TRUE(alloc_1.empty());
      EXPECT_EQ(pool_a.total_bytes(), chunk_bytes);
      expect_null_ctx();

      // 3. Live self-allocated pool move-assigned over live self-allocated pool unregisters and
      // unmaps the overwritten pool cleanly while keeping the incoming pool registered.
      kx::HostStagingOptions alloc_opts_2;
      alloc_opts_2.block_bytes  = chunk_bytes;
      alloc_opts_2.budget_bytes = 2 * chunk_bytes;
      auto alloc_2              = kd::HostStagingPool::allocate(alloc_opts_2, 2, 0);

      pool_a = std::move(alloc_2);
      EXPECT_TRUE(alloc_2.empty());
      EXPECT_EQ(pool_a.total_bytes(), 4 * chunk_bytes);
      EXPECT_EQ(pool_a.num_reactors(), 2U);
      expect_null_ctx();

      {
        ScopedPrimaryContext const check_ctx;
        ASSERT_TRUE(check_ctx.active);
        unsigned int flags = 0;
        ASSERT_EQ(cuda.MemHostGetFlags(&flags, pool_a.blocks_for_reactor(0)[0]), CUDA_SUCCESS);
        EXPECT_NE(flags & CU_MEMHOSTREGISTER_PORTABLE, 0U);
        EXPECT_NE(flags & CU_MEMHOSTREGISTER_DEVICEMAP, 0U);
      }
      expect_null_ctx();

      // 4. Live external pool move-assigned over live self-allocated pool unregisters/unmaps
      // the overwritten self-allocated pool cleanly while retaining the new external owner.
      auto owner_c                    = std::make_shared<int>(3);
      std::weak_ptr<int> const weak_c = owner_c;
      kx::HostStagingOptions opts_c;
      opts_c.block_bytes  = chunk_bytes;
      opts_c.blocks       = {ext_a};
      opts_c.blocks_owner = std::move(owner_c);
      auto pool_c         = kd::HostStagingPool::from_external(opts_c, 1);
      opts_c.blocks_owner.reset();

      pool_a = std::move(pool_c);
      EXPECT_TRUE(pool_c.empty());
      EXPECT_FALSE(weak_c.expired());
      EXPECT_EQ(pool_a.total_bytes(), chunk_bytes);
      EXPECT_EQ(pool_a.blocks_for_reactor(0)[0], ext_a);
      expect_null_ctx();
    }
    expect_null_ctx();
  }).join();
}

TEST(HostStagingPoolTest, self_allocated_validation_rejects_invalid_inputs)
{
  kx::HostStagingOptions opts;
  opts.budget_bytes = 4096;
  opts.block_bytes  = 4096;
  EXPECT_THROW((void)kd::HostStagingPool::allocate(opts, 0), std::invalid_argument);

  opts.block_bytes = 1000;
  EXPECT_THROW((void)kd::HostStagingPool::allocate(opts, 1), std::invalid_argument);

  opts.block_bytes  = 8192;
  opts.budget_bytes = 4096;
  EXPECT_THROW((void)kd::HostStagingPool::allocate(opts, 1), std::invalid_argument);

  opts.budget_bytes = std::numeric_limits<std::size_t>::max();
  opts.block_bytes  = 4096;
  EXPECT_THROW((void)kd::HostStagingPool::allocate(opts, 2), std::invalid_argument);
}

TEST(HostStagingPoolTest,
     self_allocated_staging_failure_throws_cuda_error_and_preserves_null_context)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  auto& cuda = kvikio::cudaAPI::instance();

  std::thread([&] {
    CUcontext before{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&before), CUDA_SUCCESS);
    ASSERT_EQ(before, nullptr);

    auto* const saved_register_fn = cuda.MemHostRegister;
    kvikio::detail::ScopeExit restore_register_fn(
      [&cuda, saved_register_fn]() noexcept { cuda.MemHostRegister = saved_register_fn; });
    cuda.MemHostRegister =
      +[](void*, std::size_t, unsigned int) -> CUresult { return CUDA_ERROR_OUT_OF_MEMORY; };

    // 1. Direct HostStagingPool::allocate() fails with CudaError(OUT_OF_MEMORY) and preserves
    //    caller's nullptr CUDA context.
    kx::HostStagingOptions staging_opts;
    staging_opts.block_bytes  = 64UL << 10;
    staging_opts.budget_bytes = 128UL << 10;
    try {
      (void)kd::HostStagingPool::allocate(staging_opts, 2, 0);
      ADD_FAILURE() << "expected CudaError on cuMemHostRegister failure";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_OUT_OF_MEMORY);
    }
    CUcontext after_alloc{reinterpret_cast<CUcontext>(std::uintptr_t{1})};
    ASSERT_EQ(cuda.CtxGetCurrent(&after_alloc), CUDA_SUCCESS);
    EXPECT_EQ(after_alloc, nullptr);

    // 2. IoContext(opts) with budget_bytes > 0 propagates CudaError(OUT_OF_MEMORY) and preserves
    //    caller's nullptr CUDA context.
    if (kd::probe_io_uring() == 0) {
      kx::IoContextOptions ctx_opts;
      ctx_opts.io_uring.num_reactors     = 2;
      ctx_opts.host_staging.block_bytes  = 64UL << 10;
      ctx_opts.host_staging.budget_bytes = 128UL << 10;
      try {
        (void)kx::IoContext(ctx_opts);
        ADD_FAILURE() << "expected CudaError from IoContext construction";
      } catch (kx::CudaError const& e) {
        EXPECT_EQ(e.code(), CUDA_ERROR_OUT_OF_MEMORY);
      }
      CUcontext after_ctx{reinterpret_cast<CUcontext>(std::uintptr_t{1})};
      ASSERT_EQ(cuda.CtxGetCurrent(&after_ctx), CUDA_SUCCESS);
      EXPECT_EQ(after_ctx, nullptr);
    }
  }).join();
}

TEST(HostStagingPoolTest, io_uring_transport_grouped_staging_layout_and_ptds_bridge_ordering)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  auto& cuda                        = kvikio::cudaAPI::instance();
  constexpr std::size_t block_bytes = 64UL << 10;

  kx::IoUringOptions io_uring;
  kx::HostStagingOptions top_staging;
  kx::ReactorGroup g0;
  g0.device_id          = 0;
  g0.num_read_reactors  = 2;
  g0.num_write_reactors = 1;
  g0.host_staging       = kx::HostStagingOptions{2 * block_bytes, block_bytes};
  std::array<kx::ReactorGroup, 1> const groups{g0};

  kd::IoUringTransport transport{io_uring, top_staging, groups, nullptr};
  EXPECT_EQ(transport.host_staging_bytes(), 6 * block_bytes);
  EXPECT_TRUE(transport.supports_device_reads(-1));
  EXPECT_TRUE(transport.supports_device_reads(0));
  EXPECT_FALSE(transport.supports_device_reads(1));

  // Unmatched device_id in grouped mode must throw ENOTSUP instead of falling back.
  {
    struct DummyObject final : kd::ObjectImpl {
      DummyObject() : ObjectImpl{Kind::LOCAL_FILE, "dummy"} {}
      [[nodiscard]] std::size_t size() const noexcept override { return 4096; }
      [[nodiscard]] bool writable() const noexcept override { return false; }
      [[nodiscard]] std::string_view identity() const noexcept override { return {}; }
    } dummy_obj;
    struct DummyCore final : kd::RequestCore {
      void resolved(std::exception_ptr, bool) noexcept override {}
    } dummy_core;
    std::array<std::byte, 4096> dummy_buf{};
    std::array<kx::ReadSlice, 1> const slices{
      kx::ReadSlice{{0, 4096}, nullptr, {}, dummy_buf.data()}};
    std::array<kd::RequestNode, kd::max_dispatch_fanout> nodes{};
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] {
        transport.submit(dummy_core,
                         dummy_obj,
                         nullptr,
                         slices,
                         4096,
                         1,
                         kx::IoPriority::HIGH,
                         nodes,
                         1,
                         CU_STREAM_LEGACY,
                         true);
      },
      std::errc::not_supported));
  }

  // Direct IoUringTransport defense-in-depth rejects overlapping external blocks across groups.
  {
    kvikio::test::AlignedBuffer slab{2 * block_bytes};
    kx::ReactorGroup ga{0};
    ga.host_staging              = kx::HostStagingOptions{};
    ga.host_staging->block_bytes = 2 * block_bytes;
    ga.host_staging->blocks      = {slab.data()};
    kx::ReactorGroup gb{1};
    gb.host_staging              = kx::HostStagingOptions{};
    gb.host_staging->block_bytes = block_bytes;
    gb.host_staging->blocks      = {slab.data() + block_bytes};
    std::array<kx::ReactorGroup, 2> const overlapping{ga, gb};
    EXPECT_THROW((void)kd::IoUringTransport(io_uring, top_staging, overlapping, nullptr),
                 std::invalid_argument);
  }

  // Verify reactor layout: names, device_id, and disjoint 2-block staging subsets.
  auto const reactors = transport.reactors();
  ASSERT_EQ(reactors.size(), 3U);
  EXPECT_EQ(reactors[0]->name(), "kv-g0-r0");
  EXPECT_EQ(reactors[1]->name(), "kv-g0-r1");
  EXPECT_EQ(reactors[2]->name(), "kv-g0-w0");
  std::set<void*> seen_blocks;
  for (auto const& reactor : reactors) {
    EXPECT_EQ(reactor->config().device_id, 0);
    EXPECT_EQ(reactor->config().staging_block_bytes, block_bytes);
    ASSERT_EQ(reactor->config().staging_blocks.size(), 2U);
    for (void* ptr : reactor->config().staging_blocks) {
      EXPECT_NE(ptr, nullptr);
      EXPECT_TRUE(seen_blocks.insert(ptr).second);
    }
  }
  EXPECT_EQ(seen_blocks.size(), 6U);

  // PTDS bridge: fresh context-less thread preserves nullptr context and returns a valid
  // non-default stand-in stream.
  CUstream first_stand_in{nullptr};
  std::thread([&] {
    CUcontext before{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&before), CUDA_SUCCESS);
    ASSERT_EQ(before, nullptr);

    first_stand_in = transport.acquire_per_thread_stream(0);
    EXPECT_NE(first_stand_in, nullptr);
    EXPECT_NE(first_stand_in, CU_STREAM_LEGACY);
    EXPECT_NE(first_stand_in, CU_STREAM_PER_THREAD);

    CUcontext after{nullptr};
    ASSERT_EQ(cuda.CtxGetCurrent(&after), CUDA_SUCCESS);
    EXPECT_EQ(after, nullptr);

    transport.release_per_thread_stream(0, first_stand_in);
  }).join();

  // PTDS bridge recycling + ordering: an idle stand-in stream is recycled, and work submitted to
  // the stand-in stream from a worker thread executes AFTER work queued on the caller's PTDS.
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ASSERT_EQ(cuda.StreamSynchronize(first_stand_in), CUDA_SUCCESS);
  {
    CUstream const recycled = transport.acquire_per_thread_stream(0);
    EXPECT_EQ(recycled, first_stand_in);
    ASSERT_EQ(cuda.StreamSynchronize(recycled), CUDA_SUCCESS);
    transport.release_per_thread_stream(0, recycled);
  }
  constexpr std::size_t copy_bytes = 8UL << 20;
  kvikio::test::ScopedDeviceBuffer const d_buf{copy_bytes};

  void* h_first{nullptr};
  void* h_second{nullptr};
  void* h_out{nullptr};
  ASSERT_EQ(cuda.MemHostAlloc(&h_first, copy_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_h1([&]() noexcept { (void)cuda.MemFreeHost(h_first); });
  ASSERT_EQ(cuda.MemHostAlloc(&h_second, copy_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_h2([&]() noexcept { (void)cuda.MemFreeHost(h_second); });
  ASSERT_EQ(cuda.MemHostAlloc(&h_out, copy_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_h3([&]() noexcept { (void)cuda.MemFreeHost(h_out); });

  std::memset(h_first, 0x11, copy_bytes);
  std::memset(h_second, 0x22, copy_bytes);
  std::memset(h_out, 0x00, copy_bytes);

  ASSERT_EQ(cuda.MemcpyHtoDAsync(d_buf.ptr, h_first, copy_bytes, CU_STREAM_PER_THREAD),
            CUDA_SUCCESS);
  CUstream const stand_in = transport.acquire_per_thread_stream(0);
  ASSERT_NE(stand_in, nullptr);

  // Use stand_in from a separate OS thread (mirroring an io_uring reactor worker thread).
  std::thread worker([&] {
    ScopedPrimaryContext const worker_ctx;
    ASSERT_TRUE(worker_ctx.active);
    ASSERT_EQ(cuda.MemcpyHtoDAsync(d_buf.ptr, h_second, copy_bytes, stand_in), CUDA_SUCCESS);
    ASSERT_EQ(cuda.MemcpyDtoHAsync(h_out, d_buf.ptr, copy_bytes, stand_in), CUDA_SUCCESS);
    ASSERT_EQ(cuda.StreamSynchronize(stand_in), CUDA_SUCCESS);
  });
  worker.join();
  transport.release_per_thread_stream(0, stand_in);

  auto const* out_bytes = static_cast<std::uint8_t const*>(h_out);
  for (std::size_t i = 0; i < copy_bytes; i += 4096) {
    ASSERT_EQ(out_bytes[i], 0x22) << "mismatch at offset " << i;
  }
  EXPECT_EQ(out_bytes[copy_bytes - 1], 0x22);
}

TEST(HostStagingPoolTest, unstarted_device_sender_triggers_zero_cuda_driver_calls)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  auto& cuda = kvikio::cudaAPI::instance();

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = 64UL << 10;
  opts.host_staging.budget_bytes = 64UL << 10;
  kx::IoContext context{opts};

  std::string const path =
    "/tmp/kvikio_wave2_unstarted_zero_cuda_" + std::to_string(::getpid()) + ".bin";
  {
    FILE* f = std::fopen(path.c_str(), "wb");
    ASSERT_NE(f, nullptr);
    std::array<char, 4096> zeros{};
    ASSERT_EQ(std::fwrite(zeros.data(), 1, zeros.size(), f), zeros.size());
    std::fclose(f);
  }
  kvikio::detail::ScopeExit unlink_tmp([&]() noexcept { (void)std::remove(path.c_str()); });
  auto const object = context.open(path);

  // Intercept key CUDA driver entry points on the singleton around creating, connecting, and
  // destroying an unstarted device sender with device_id = -1 and CU_STREAM_PER_THREAD.
  static std::atomic<int> cuda_calls{0};
  cuda_calls.store(0, std::memory_order_relaxed);
  static decltype(cuInit)* orig_init{nullptr};
  static decltype(cuCtxGetCurrent)* orig_ctx_get{nullptr};
  static decltype(cuPointerGetAttribute)* orig_ptr_attr{nullptr};
  static decltype(cuEventRecord)* orig_ev_rec{nullptr};
  static decltype(cuStreamCreate)* orig_stream_create{nullptr};

  orig_init          = cuda.Init;
  orig_ctx_get       = cuda.CtxGetCurrent;
  orig_ptr_attr      = cuda.PointerGetAttribute;
  orig_ev_rec        = cuda.EventRecord;
  orig_stream_create = cuda.StreamCreate;
  kvikio::detail::ScopeExit restore_cuda([&]() noexcept {
    cuda.Init                = orig_init;
    cuda.CtxGetCurrent       = orig_ctx_get;
    cuda.PointerGetAttribute = orig_ptr_attr;
    cuda.EventRecord         = orig_ev_rec;
    cuda.StreamCreate        = orig_stream_create;
  });

  cuda.Init = +[](unsigned int flags) -> CUresult {
    cuda_calls.fetch_add(1, std::memory_order_relaxed);
    return orig_init(flags);
  };
  cuda.CtxGetCurrent = +[](CUcontext* pctx) -> CUresult {
    cuda_calls.fetch_add(1, std::memory_order_relaxed);
    return orig_ctx_get(pctx);
  };
  cuda.PointerGetAttribute =
    +[](void* data, CUpointer_attribute attr, CUdeviceptr ptr) -> CUresult {
    cuda_calls.fetch_add(1, std::memory_order_relaxed);
    return orig_ptr_attr(data, attr, ptr);
  };
  cuda.EventRecord = +[](CUevent ev, CUstream s) -> CUresult {
    cuda_calls.fetch_add(1, std::memory_order_relaxed);
    return orig_ev_rec(ev, s);
  };
  cuda.StreamCreate = +[](CUstream* s, unsigned int flags) -> CUresult {
    cuda_calls.fetch_add(1, std::memory_order_relaxed);
    return orig_stream_create(s, flags);
  };

  struct NullReceiver {
    using receiver_concept = stdexec::receiver_t;
    void set_value(std::size_t) && noexcept {}
    void set_error(std::exception_ptr) && noexcept {}
    void set_stopped() && noexcept {}
  };

  std::array<std::byte, 4096> fake_dev{};
  kx::ReadOptions dev_opts;
  dev_opts.device_id = -1;
  dev_opts.stream    = CU_STREAM_PER_THREAD;
  {
    auto sender = context.read(object, {{0, 4096}, nullptr, {}, fake_dev.data()}, dev_opts);
    auto op     = stdexec::connect(std::move(sender), NullReceiver{});
    (void)op;
  }
  EXPECT_EQ(cuda_calls.load(std::memory_order_relaxed), 0);
}

TEST(HostStagingPoolTest, ptds_bridge_skips_busy_stand_in_stream_gated_by_earlier_thread)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  kx::IoUringOptions io_uring;
  io_uring.num_reactors = 1;
  kx::HostStagingOptions staging;
  staging.block_bytes  = 64UL << 10;
  staging.budget_bytes = 64UL << 10;
  kd::IoUringTransport transport{io_uring, staging, {}, nullptr};

  StreamGate gate;
  std::mutex state_m;
  std::condition_variable state_cv;
  bool acquired_and_released{false};
  CUstream gated_stream{nullptr};

  // Thread A blocks its CU_STREAM_PER_THREAD with a host callback gate, acquires a stand-in stream
  // (which inherits a wait event on Thread A's PTDS), and immediately releases it (simulating a
  // cancelled or failed start before GPU completion).
  std::thread thread_a([&] {
    ScopedPrimaryContext const thread_ctx;
    ASSERT_TRUE(thread_ctx.active);
    gate.enqueue_on(CU_STREAM_PER_THREAD);
    ASSERT_TRUE(gate.wait_entered());
    CUstream const s1 = transport.acquire_per_thread_stream(0);
    ASSERT_NE(s1, nullptr);
    transport.release_per_thread_stream(0, s1);
    {
      std::lock_guard lock(state_m);
      gated_stream          = s1;
      acquired_and_released = true;
    }
    state_cv.notify_all();
    // Wait until the gate is released so Thread A's PTDS finishes cleanly before exit.
    ASSERT_EQ(cuda.StreamSynchronize(CU_STREAM_PER_THREAD), CUDA_SUCCESS);
  });
  kvikio::detail::ScopeExit join_thread_a([&]() noexcept {
    gate.release();
    if (thread_a.joinable()) { thread_a.join(); }
  });

  CUstream observed_gated{nullptr};
  {
    std::unique_lock lock(state_m);
    ASSERT_TRUE(
      state_cv.wait_for(lock, std::chrono::seconds{5}, [&] { return acquired_and_released; }));
    observed_gated = gated_stream;
  }
  ASSERT_NE(observed_gated, nullptr);
  EXPECT_EQ(cuda.StreamQuery(observed_gated), CUDA_ERROR_NOT_READY);

  // While Thread A's PTDS is still gated, acquiring a stand-in stream on another thread must skip
  // `observed_gated` and return a distinct stream that executes without blocking on Thread A.
  CUstream const second_stream = transport.acquire_per_thread_stream(0);
  ASSERT_NE(second_stream, nullptr);
  EXPECT_NE(second_stream, observed_gated);

  constexpr std::size_t copy_bytes = 4096;
  ScopedDeviceBuffer const d_buf{copy_bytes};
  void* h_buf{nullptr};
  ASSERT_EQ(cuda.MemHostAlloc(&h_buf, copy_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_h([&]() noexcept { (void)cuda.MemFreeHost(h_buf); });
  std::memset(h_buf, 0xAB, copy_bytes);

  ASSERT_EQ(cuda.MemcpyHtoDAsync(d_buf.ptr, h_buf, copy_bytes, second_stream), CUDA_SUCCESS);
  ASSERT_EQ(cuda.StreamSynchronize(second_stream), CUDA_SUCCESS);
  transport.release_per_thread_stream(0, second_stream);

  // Unblock Thread A and confirm both streams drain and recycle cleanly.
  gate.release();
  thread_a.join();
  ASSERT_EQ(cuda.StreamSynchronize(observed_gated), CUDA_SUCCESS);
  CUstream const recycled = transport.acquire_per_thread_stream(0);
  EXPECT_TRUE(recycled == observed_gated || recycled == second_stream);
  transport.release_per_thread_stream(0, recycled);
}

TEST(HostStagingPoolTest,
     start_resolves_device_id_from_gpu_pointer_with_and_without_active_cuda_context)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  struct DummyObject final : kd::ObjectImpl {
    explicit DummyObject(std::size_t bytes) : ObjectImpl{Kind::LOCAL_FILE, "dummy"}, _size{bytes} {}
    [[nodiscard]] std::size_t size() const noexcept override { return _size; }
    [[nodiscard]] bool writable() const noexcept override { return false; }
    [[nodiscard]] std::string_view identity() const noexcept override { return {}; }
    std::size_t _size;
  };

  struct DeviceCaptureTransport final : kd::Transport {
    [[nodiscard]] bool accepts(kd::ObjectImpl const&) const noexcept override { return true; }
    [[nodiscard]] bool supports_device_reads(int device_id) const noexcept override
    {
      return rejected_device_id < 0 || device_id != rejected_device_id;
    }
    [[nodiscard]] CUstream acquire_per_thread_stream(int) override
    {
      ++ptds_acquire_count;
      return reinterpret_cast<CUstream>(std::uintptr_t{0xCAFE0001});
    }
    void release_per_thread_stream(int, CUstream) noexcept override {}
    [[nodiscard]] std::shared_ptr<kd::ObjectImpl const> open(std::string_view,
                                                             kx::OpenOptions const&) override
    {
      throw std::logic_error("unused");
    }
    void submit(kd::RequestCore& owner,
                kd::ObjectImpl const&,
                kd::SliceObserver*,
                std::span<kx::ReadSlice const>,
                std::size_t,
                std::size_t non_empty_slices,
                kx::IoPriority,
                std::span<kd::RequestNode>,
                int device_id,
                CUstream stream,
                bool) override
    {
      last_owner     = &owner;
      last_device_id = device_id;
      last_stream    = stream;
      owner.set_initial_tasks(non_empty_slices);
    }
    void wake() noexcept override {}
    void request_stop() noexcept override {}
    void join() noexcept override {}
    [[nodiscard]] bool on_worker_thread() const noexcept override { return false; }

    int rejected_device_id{-1};
    std::size_t ptds_acquire_count{0};
    kd::RequestCore* last_owner{nullptr};
    int last_device_id{-1};
    CUstream last_stream{nullptr};
  };

  struct SpinWaiter final : kd::Waiter<std::size_t> {
    std::atomic<int> notifications{0};
    SpinWaiter() noexcept { this->notify = &SpinWaiter::on_notify; }
    static void on_notify(kd::WaiterBase* base) noexcept
    {
      auto& self = static_cast<SpinWaiter&>(static_cast<kd::Waiter<std::size_t>&>(*base));
      self.notifications.fetch_add(1, std::memory_order_release);
    }
    [[nodiscard]] bool wait_once() const noexcept
    {
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
      while (notifications.load(std::memory_order_acquire) == 0) {
        if (std::chrono::steady_clock::now() >= deadline) { return false; }
        std::this_thread::yield();
      }
      return true;
    }
  };

  struct InlineReadHolder {
    alignas(std::max_align_t) std::byte storage[kd::bytes_inline_op_size];
    kd::InlineOp* op{nullptr};
    explicit InlineReadHolder(kd::BytesRequestDesc&& desc) noexcept
      : op{desc.emplace.value(std::move(desc), storage, sizeof(storage))}
    {
    }
    ~InlineReadHolder() noexcept
    {
      if (op != nullptr) { op->destroy(); }
    }
    InlineReadHolder(InlineReadHolder const&)            = delete;
    InlineReadHolder& operator=(InlineReadHolder const&) = delete;
  };

  kvikio::test::ScopedDeviceBuffer const d_buf{4096};
  auto object = std::make_shared<DummyObject const>(65536);
  std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, 4096}, nullptr, {}, d_buf.data(), 1}};

  DeviceCaptureTransport transport;

  // 1. Thread with active CUDA context resolves device_id == 0 from device pointer.
  {
    auto desc = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      slices,
                                      false,
                                      kx::IoPriority::HIGH,
                                      {},
                                      kx::DirectIoPolicy::AUTO,
                                      kx::GdsPolicy::AUTO,
                                      nullptr,
                                      -1);
    InlineReadHolder holder{std::move(desc)};
    SpinWaiter waiter;
    holder.op->start_bytes(waiter);
    EXPECT_EQ(transport.last_device_id, 0);
    EXPECT_EQ(transport.last_stream, CU_STREAM_LEGACY);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
  }

  // 2. Fresh std::thread with NO active CUDA context resolves device_id == 0 AND preserves
  //    cuCtxGetCurrent() == nullptr on exit.
  {
    auto desc = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      slices,
                                      false,
                                      kx::IoPriority::HIGH,
                                      {},
                                      kx::DirectIoPolicy::AUTO,
                                      kx::GdsPolicy::AUTO,
                                      nullptr,
                                      -1);
    InlineReadHolder holder{std::move(desc)};
    SpinWaiter waiter;
    CUcontext before_ctx{reinterpret_cast<CUcontext>(std::uintptr_t{1})};
    CUcontext after_ctx{reinterpret_cast<CUcontext>(std::uintptr_t{1})};
    std::thread fresh([&] {
      ASSERT_EQ(cuda.CtxGetCurrent(&before_ctx), CUDA_SUCCESS);
      holder.op->start_bytes(waiter);
      ASSERT_EQ(cuda.CtxGetCurrent(&after_ctx), CUDA_SUCCESS);
    });
    fresh.join();
    EXPECT_EQ(before_ctx, nullptr);
    EXPECT_EQ(after_ctx, nullptr);
    EXPECT_EQ(transport.last_device_id, 0);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
  }

  // 3. Unresolvable pointer (plain host memory) falls back to active context's device or 0 on a
  //    context-less thread.
  {
    std::array<std::byte, 4096> host_mem{};
    std::array<kx::ReadSlice, 1> const unresolvable{
      kx::ReadSlice{{0, 4096}, nullptr, {}, host_mem.data(), 1}};
    auto desc = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      unresolvable,
                                      false,
                                      kx::IoPriority::HIGH,
                                      {},
                                      kx::DirectIoPolicy::AUTO,
                                      kx::GdsPolicy::AUTO,
                                      nullptr,
                                      -1);
    InlineReadHolder holder{std::move(desc)};
    SpinWaiter waiter;
    CUcontext after_ctx{reinterpret_cast<CUcontext>(std::uintptr_t{1})};
    std::thread fresh([&] {
      holder.op->start_bytes(waiter);
      ASSERT_EQ(cuda.CtxGetCurrent(&after_ctx), CUDA_SUCCESS);
    });
    fresh.join();
    EXPECT_EQ(after_ctx, nullptr);
    EXPECT_EQ(transport.last_device_id, 0);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
  }

  // 4. Resolved device_id rejected by supports_device_reads(resolved_device_id) fails with ENOTSUP
  //    BEFORE acquiring a PTDS stand-in stream.
  {
    transport.rejected_device_id = 0;
    auto const acquires_before   = transport.ptds_acquire_count;
    auto desc                    = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      slices,
                                      false,
                                      kx::IoPriority::HIGH,
                                                         {},
                                      kx::DirectIoPolicy::AUTO,
                                      kx::GdsPolicy::AUTO,
                                      CU_STREAM_PER_THREAD,
                                      -1);
    InlineReadHolder holder{std::move(desc)};
    SpinWaiter waiter;
    holder.op->start_bytes(waiter);
    ASSERT_TRUE(waiter.wait_once());
    EXPECT_EQ(waiter.result, kd::Outcome::ERROR);
    EXPECT_EQ(transport.ptds_acquire_count, acquires_before);
    try {
      std::rethrow_exception(waiter.error);
      ADD_FAILURE() << "expected std::system_error(ENOTSUP)";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::not_supported);
    }
    transport.rejected_device_id = -1;
  }
}

TEST(HostStagingPoolTest, cuda_error_preserves_code_and_driver_metadata)
{
  kx::CudaError const err{CUDA_ERROR_ILLEGAL_ADDRESS, "H2D copy failed"};
  EXPECT_EQ(err.code(), CUDA_ERROR_ILLEGAL_ADDRESS);
  std::string const what_str{err.what()};
  EXPECT_NE(what_str.find("H2D copy failed"), std::string::npos);
  EXPECT_FALSE(what_str.empty());

  kx::CudaError const bare{CUDA_ERROR_INVALID_VALUE};
  EXPECT_EQ(bare.code(), CUDA_ERROR_INVALID_VALUE);
  EXPECT_FALSE(std::string{bare.what()}.empty());
}

TEST(HostStagingPoolTest,
     stream_gate_destructor_waits_for_queued_callback_behind_delayed_stream_work)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);
  ScopedStream stream;

  StreamGate outer_gate;
  outer_gate.enqueue_on(stream.stream);
  ASSERT_TRUE(outer_gate.wait_entered());

  std::atomic<bool> inner_armed{false};
  std::atomic<bool> inner_destroyed{false};
  std::thread worker([&] {
    ScopedPrimaryContext const thread_ctx;
    ASSERT_TRUE(thread_ctx.active);
    {
      StreamGate inner_gate;
      // Queued behind `outer_gate`, so `inner_gate` has `_armed == true` and `_entered == false`.
      inner_gate.enqueue_on(stream.stream);
      inner_armed.store(true, std::memory_order_release);
    }  // `~StreamGate()` must block here until `outer_gate` releases and `inner_gate` exits.
    inner_destroyed.store(true, std::memory_order_release);
  });
  kvikio::detail::ScopeExit cleanup([&]() noexcept {
    outer_gate.release();
    if (worker.joinable()) { worker.join(); }
  });

  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (!inner_armed.load(std::memory_order_acquire) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  ASSERT_TRUE(inner_armed.load(std::memory_order_acquire));

  // Destructor must not return early while `inner_gate`'s host callback is still queued behind
  // `outer_gate` (returning early would cause UAF when CUDA later invokes the callback).
  std::this_thread::sleep_for(std::chrono::milliseconds{40});
  EXPECT_FALSE(inner_destroyed.load(std::memory_order_acquire));

  outer_gate.release();
  worker.join();
  EXPECT_TRUE(inner_destroyed.load(std::memory_order_acquire));
}

TEST(
  HostStagingPoolTest,
  external_staging_page_by_page_validation_rejects_interior_hole_non_portable_and_discontinuous_alias)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t page_bytes  = 4096;
  constexpr std::size_t block_bytes = 3 * page_bytes;

  // 1. Interior unpinned hole: register pages 0 and 2 portable+devicemap, leave page 1 unpinned.
  {
    void* const raw =
      ::mmap(nullptr, block_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(raw, MAP_FAILED);
    auto* const base = static_cast<std::uint8_t*>(raw);
    std::memset(base, 0, block_bytes);

    constexpr unsigned int flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
    ASSERT_EQ(cuda.MemHostRegister(base, page_bytes, flags), CUDA_SUCCESS);
    ASSERT_EQ(cuda.MemHostRegister(base + 2 * page_bytes, page_bytes, flags), CUDA_SUCCESS);
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      (void)cuda.MemHostUnregister(base + 2 * page_bytes);
      (void)cuda.MemHostUnregister(base);
      (void)::munmap(raw, block_bytes);
    });

    kx::HostStagingOptions opts;
    opts.block_bytes = block_bytes;
    opts.blocks      = {base};
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1), std::invalid_argument);
  }

  // 2. Non-portable registration: page 0 portable, page 1 non-portable (flags == 0).
  {
    void* const raw =
      ::mmap(nullptr, 2 * page_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(raw, MAP_FAILED);
    auto* const base = static_cast<std::uint8_t*>(raw);
    std::memset(base, 0, 2 * page_bytes);

    ASSERT_EQ(cuda.MemHostRegister(base, page_bytes, CU_MEMHOSTREGISTER_PORTABLE), CUDA_SUCCESS);
    ASSERT_EQ(cuda.MemHostRegister(base + page_bytes, page_bytes, 0U), CUDA_SUCCESS);
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      (void)cuda.MemHostUnregister(base + page_bytes);
      (void)cuda.MemHostUnregister(base);
      (void)::munmap(raw, 2 * page_bytes);
    });

    kx::HostStagingOptions opts;
    opts.block_bytes = 2 * page_bytes;
    opts.blocks      = {base};
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1), std::invalid_argument);
  }

  // 3. Mixed DEVICEMAP / non-DEVICEMAP across pages inside one block.
  //    On UVA systems CUDA implicitly sets DEVICEMAP even when registering with PORTABLE only,
  //    so also clear the DEVICEMAP bit on page 1 to exercise the mixed-flag rejection path.
  {
    void* const raw =
      ::mmap(nullptr, 2 * page_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(raw, MAP_FAILED);
    auto* const base = static_cast<std::uint8_t*>(raw);
    std::memset(base, 0, 2 * page_bytes);

    ASSERT_EQ(cuda.MemHostRegister(
                base, page_bytes, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP),
              CUDA_SUCCESS);
    ASSERT_EQ(cuda.MemHostRegister(base + page_bytes, page_bytes, CU_MEMHOSTREGISTER_PORTABLE),
              CUDA_SUCCESS);
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      (void)cuda.MemHostUnregister(base + page_bytes);
      (void)cuda.MemHostUnregister(base);
      (void)::munmap(raw, 2 * page_bytes);
    });

    kvikio::test::ScopedMemHostGetFlagsFault flags_fault;
    flags_fault.clear_mask.store(CU_MEMHOSTREGISTER_DEVICEMAP, std::memory_order_relaxed);
    flags_fault.clear_from.store(reinterpret_cast<std::uintptr_t>(base + page_bytes),
                                 std::memory_order_release);

    kx::HostStagingOptions opts;
    opts.block_bytes = 2 * page_bytes;
    opts.blocks      = {base};
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1), std::invalid_argument);
  }

  // 4. Full portable block succeeds; discontinuous device-pointer alias on page 1 is rejected.
  {
    void* const raw =
      ::mmap(nullptr, block_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(raw, MAP_FAILED);
    auto* const base = static_cast<std::uint8_t*>(raw);
    std::memset(base, 0, block_bytes);

    ASSERT_EQ(cuda.MemHostRegister(
                base, block_bytes, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP),
              CUDA_SUCCESS);
    kvikio::detail::ScopeExit cleanup([&]() noexcept {
      (void)cuda.MemHostUnregister(base);
      (void)::munmap(raw, block_bytes);
    });

    kx::HostStagingOptions opts;
    opts.block_bytes   = block_bytes;
    opts.blocks        = {base};
    auto const ok_pool = kd::HostStagingPool::create(opts, 1);
    EXPECT_EQ(ok_pool.total_bytes(), block_bytes);
    EXPECT_EQ(ok_pool.block_bytes(), block_bytes);

    // Perturb device pointer for pages >= base + page_bytes to simulate discontinuous device alias.
    kvikio::test::ScopedMemHostGetDevicePointerFault dev_ptr_fault;
    dev_ptr_fault.perturb_delta.store(page_bytes, std::memory_order_relaxed);
    dev_ptr_fault.perturb_from.store(reinterpret_cast<std::uintptr_t>(base + page_bytes),
                                     std::memory_order_release);
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1), std::invalid_argument);
  }
}

TEST(HostStagingPoolTest,
     external_staging_rejects_overlapping_and_duplicate_blocks_across_pools_with_different_sizes)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  auto& cuda = kvikio::cudaAPI::instance();
  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  constexpr std::size_t page_bytes = 4096;
  constexpr std::size_t slab_bytes = 4 * page_bytes;
  void* slab_ptr{nullptr};
  ASSERT_EQ(cuda.MemHostAlloc(&slab_ptr, slab_bytes, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_slab([&]() noexcept { (void)cuda.MemFreeHost(slab_ptr); });
  auto* const base = static_cast<std::uint8_t*>(slab_ptr);

  // Duplicate pointer within the same pool.
  {
    kx::HostStagingOptions opts;
    opts.block_bytes = page_bytes;
    opts.blocks      = {base, base};
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1), std::invalid_argument);
  }

  // Partially overlapping intervals within the same pool.
  {
    kx::HostStagingOptions opts;
    opts.block_bytes = 2 * page_bytes;
    opts.blocks      = {base, base + page_bytes};
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1), std::invalid_argument);
  }

  // Cross-group overlap with different block sizes rejected by both accounting and transport ctor.
  if (kd::probe_io_uring() == 0) {
    kx::ReactorGroup g0;
    g0.device_id                 = 0;
    g0.num_read_reactors         = 1;
    g0.host_staging              = kx::HostStagingOptions{};
    g0.host_staging->block_bytes = 2 * page_bytes;
    g0.host_staging->blocks      = {base};

    kx::ReactorGroup g1;
    g1.device_id                 = 1;
    g1.num_read_reactors         = 1;
    g1.host_staging              = kx::HostStagingOptions{};
    g1.host_staging->block_bytes = page_bytes;
    g1.host_staging->blocks      = {base + page_bytes};

    std::array<kx::ReactorGroup, 2> const groups{g0, g1};
    kx::IoContextOptions ctx_opts;
    ctx_opts.reactor_groups = {g0, g1};
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(ctx_opts), std::invalid_argument);
    EXPECT_THROW((void)kd::IoUringTransport(kx::IoUringOptions{}, {}, groups, nullptr),
                 std::invalid_argument);
  }
}

TEST(HostStagingPoolTest,
     ptds_bridge_orders_work_behind_non_primary_caller_context_and_preserves_context)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  auto& cuda = kvikio::cudaAPI::instance();
  ScopedNonPrimaryContext const non_primary{0};
  ASSERT_TRUE(non_primary.active);

  CUcontext cur_before{nullptr};
  ASSERT_EQ(cuda.CtxGetCurrent(&cur_before), CUDA_SUCCESS);
  ASSERT_EQ(cur_before, non_primary.ctx);

  kx::IoUringOptions io_uring;
  io_uring.num_reactors = 1;
  kx::HostStagingOptions staging;
  staging.block_bytes  = 64UL << 10;
  staging.budget_bytes = 64UL << 10;
  kd::IoUringTransport transport{io_uring, staging, {}, nullptr};

  // Block the non-primary context's CU_STREAM_PER_THREAD with a StreamGate.
  StreamGate gate;
  gate.enqueue_on(CU_STREAM_PER_THREAD);
  ASSERT_TRUE(gate.wait_entered());
  kvikio::detail::ScopeExit release_gate([&]() noexcept { gate.release(); });

  // Acquire a stand-in stream while the non-primary context is current: the bridge must record the
  // ordering event in the caller's non-primary context BEFORE switching to the primary context,
  // and must restore the non-primary context on return.
  CUstream const stand_in = transport.acquire_per_thread_stream(0);
  ASSERT_NE(stand_in, nullptr);
  kvikio::detail::ScopeExit release_stand_in(
    [&]() noexcept { transport.release_per_thread_stream(0, stand_in); });

  CUcontext cur_after{nullptr};
  ASSERT_EQ(cuda.CtxGetCurrent(&cur_after), CUDA_SUCCESS);
  EXPECT_EQ(cur_after, non_primary.ctx);

  // Stand-in stream (created in primary ctx) must still be waiting on the non-primary ctx's PTDS!
  {
    ScopedPrimaryContext const primary_check{0};
    ASSERT_TRUE(primary_check.active);
    EXPECT_EQ(cuda.StreamQuery(stand_in), CUDA_ERROR_NOT_READY);
  }

  // Release the non-primary context's PTDS gate and verify stand-in stream now drains cleanly.
  gate.release();
  ASSERT_EQ(cuda.StreamSynchronize(CU_STREAM_PER_THREAD), CUDA_SUCCESS);
  {
    ScopedPrimaryContext const primary_check{0};
    ASSERT_TRUE(primary_check.active);
    ASSERT_EQ(cuda.StreamSynchronize(stand_in), CUDA_SUCCESS);
    EXPECT_EQ(cuda.StreamQuery(stand_in), CUDA_SUCCESS);
  }
}

TEST(HostStagingPoolTest,
     ptds_bridge_evicts_poisoned_stand_in_stream_and_recovers_with_fresh_stream)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  ScopedPrimaryContext const primary_ctx;
  ASSERT_TRUE(primary_ctx.active);

  kx::IoUringOptions io_uring;
  io_uring.num_reactors = 1;
  kx::HostStagingOptions staging;
  staging.block_bytes  = 64UL << 10;
  staging.budget_bytes = 64UL << 10;
  kd::IoUringTransport transport{io_uring, staging, {}, nullptr};

  // First acquire creates stand-in stream S1; release puts S1 on the free list.
  CUstream const s1 = transport.acquire_per_thread_stream(0);
  ASSERT_NE(s1, nullptr);
  ASSERT_EQ(kvikio::cudaAPI::instance().StreamSynchronize(s1), CUDA_SUCCESS);
  transport.release_per_thread_stream(0, s1);

  // Inject CUDA_ERROR_ILLEGAL_ADDRESS whenever acquire_per_thread_stream queries S1 -> call #2
  // throws CudaError(CUDA_ERROR_ILLEGAL_ADDRESS) and evicts S1 from `free_streams`; call #3 (with
  // the fault still armed!) succeeds with zero additional StreamQuery calls because S1 was evicted.
  CUstream s2{nullptr};
  {
    kvikio::test::ScopedStreamQueryFault query_fault;
    query_fault.script.set_target_handle(s1);
    query_fault.script.set_error(CUDA_ERROR_ILLEGAL_ADDRESS, /*max_failures=*/-1);
    try {
      (void)transport.acquire_per_thread_stream(0);
      ADD_FAILURE() << "expected CudaError(CUDA_ERROR_ILLEGAL_ADDRESS) on poisoned stand-in stream";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_ILLEGAL_ADDRESS);
    }
    EXPECT_EQ(query_fault.script.injected_calls.load(), 1U);

    s2 = transport.acquire_per_thread_stream(0);
    ASSERT_NE(s2, nullptr);
    EXPECT_EQ(query_fault.script.injected_calls.load(), 1U);
  }
  ASSERT_EQ(kvikio::cudaAPI::instance().StreamSynchronize(s2), CUDA_SUCCESS);
  transport.release_per_thread_stream(0, s2);
}

TEST(HostStagingPoolTest,
     p0_5_non_primary_ptds_uses_short_lived_event_and_never_touches_destroyed_context)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  auto& cuda = kvikio::cudaAPI::instance();
  kx::IoUringOptions io_uring;
  io_uring.num_reactors = 1;
  kx::HostStagingOptions staging;
  staging.block_bytes  = 64UL << 10;
  staging.budget_bytes = 64UL << 10;

  kvikio::test::ScopedEventCreateFault ev_create_obs;
  kvikio::test::ScopedEventDestroyObserver ev_destroy_obs;
  kvikio::test::ScopedCtxPushCurrentFault ctx_push_obs;
  kvikio::test::ScopedCtxSetCurrentFault ctx_set_obs;

  std::uintptr_t destroyed_np1 = 0;
  std::uintptr_t destroyed_np2 = 0;

  {
    // Transport outlives the non-primary contexts created below so `~PerDeviceStreamBridge()`
    // exercises post-destruction teardown safety.
    kd::IoUringTransport transport{io_uring, staging, {}, nullptr};

    // Primary context path: warm bridge, then verify subsequent acquires create/destroy 0 events.
    {
      ScopedPrimaryContext const primary{0};
      ASSERT_TRUE(primary.active);
      CUstream const s0 = transport.acquire_per_thread_stream(0);
      ASSERT_NE(s0, nullptr);
      ASSERT_EQ(cuda.StreamSynchronize(s0), CUDA_SUCCESS);
      transport.release_per_thread_stream(0, s0);

      auto const creates_before  = ev_create_obs.script.completed_calls.load();
      auto const destroys_before = ev_destroy_obs.total_calls.load();
      CUstream const s1          = transport.acquire_per_thread_stream(0);
      ASSERT_NE(s1, nullptr);
      EXPECT_EQ(ev_create_obs.script.completed_calls.load(), creates_before);
      EXPECT_EQ(ev_destroy_obs.total_calls.load(), destroys_before);
      ASSERT_EQ(cuda.StreamSynchronize(s1), CUDA_SUCCESS);
      transport.release_per_thread_stream(0, s1);
    }

    // Non-primary context #1: every acquire creates 1 short-lived event in `np1.ctx`, destroys it
    // BEFORE `acquire_per_thread_stream()` returns, and still orders stand-in behind gated PTDS.
    {
      ScopedNonPrimaryContext const np1{0};
      ASSERT_TRUE(np1.active);
      destroyed_np1 = reinterpret_cast<std::uintptr_t>(np1.ctx);

      for (int iter = 0; iter < 3; ++iter) {
        StreamGate gate;
        if (iter == 2) {
          gate.enqueue_on(CU_STREAM_PER_THREAD);
          ASSERT_TRUE(gate.wait_entered());
        }
        kvikio::detail::ScopeExit release_gate([&]() noexcept { gate.release(); });

        auto const creates_before  = ev_create_obs.script.completed_calls.load();
        auto const destroys_before = ev_destroy_obs.total_calls.load();

        CUstream const s = transport.acquire_per_thread_stream(0);
        ASSERT_NE(s, nullptr);
        kvikio::detail::ScopeExit rel(
          [&]() noexcept { transport.release_per_thread_stream(0, s); });

        CUcontext cur{nullptr};
        ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
        EXPECT_EQ(cur, np1.ctx);

        // Short-lived event was created AND destroyed before `acquire_per_thread_stream` returned!
        EXPECT_EQ(ev_create_obs.script.completed_calls.load(), creates_before + 1U);
        EXPECT_EQ(ev_destroy_obs.total_calls.load(), destroys_before + 1U);

        if (iter == 2) {
          // Even though the short-lived event is already destroyed, stand-in stream MUST remain
          // ordered behind `np1`'s gated `CU_STREAM_PER_THREAD`.
          {
            ScopedPrimaryContext const check_primary{0};
            ASSERT_TRUE(check_primary.active);
            EXPECT_EQ(cuda.StreamQuery(s), CUDA_ERROR_NOT_READY);
          }
          gate.release();
          ASSERT_EQ(cuda.StreamSynchronize(CU_STREAM_PER_THREAD), CUDA_SUCCESS);
        }
        {
          ScopedPrimaryContext const check_primary{0};
          ASSERT_TRUE(check_primary.active);
          ASSERT_EQ(cuda.StreamSynchronize(s), CUDA_SUCCESS);
        }
      }
    }  // np1 destroyed while `transport` is still alive!

    // Watch for ANY driver call touching destroyed `np1.ctx` during a subsequent primary-context
    // acquire while `np1` is dead (before `np2` can potentially reuse the same pointer address).
    ctx_push_obs.watch_ctx.store(destroyed_np1, std::memory_order_release);
    ctx_set_obs.watch_ctx.store(destroyed_np1, std::memory_order_release);
    ev_create_obs.watch_ctx.store(destroyed_np1, std::memory_order_release);
    ev_destroy_obs.watch_ctx.store(destroyed_np1, std::memory_order_release);

    {
      ScopedPrimaryContext const primary{0};
      ASSERT_TRUE(primary.active);
      CUstream const s = transport.acquire_per_thread_stream(0);
      ASSERT_NE(s, nullptr);
      ASSERT_EQ(cuda.StreamSynchronize(s), CUDA_SUCCESS);
      transport.release_per_thread_stream(0, s);
    }
    EXPECT_EQ(ctx_push_obs.watch_hits.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ctx_set_obs.watch_hits.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ev_create_obs.watch_ctx_hits.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ev_destroy_obs.watch_ctx_hits.load(std::memory_order_acquire), 0U);

    // Non-primary context #2: exercises fresh short-lived event (even if CUDA recycles `np1`'s
    // pointer address) + destroys np2 before transport teardown.
    {
      ScopedNonPrimaryContext const np2{0};
      ASSERT_TRUE(np2.active);
      destroyed_np2 = reinterpret_cast<std::uintptr_t>(np2.ctx);
      if (destroyed_np2 == destroyed_np1) {
        // Address recycled by CUDA for the live `np2`: suspend `destroyed_np1` watch while live.
        ctx_push_obs.watch_ctx.store(0, std::memory_order_release);
        ctx_set_obs.watch_ctx.store(0, std::memory_order_release);
        ev_create_obs.watch_ctx.store(0, std::memory_order_release);
        ev_destroy_obs.watch_ctx.store(0, std::memory_order_release);
      }
      for (int iter = 0; iter < 2; ++iter) {
        auto const creates_before  = ev_create_obs.script.completed_calls.load();
        auto const destroys_before = ev_destroy_obs.total_calls.load();
        CUstream const s           = transport.acquire_per_thread_stream(0);
        ASSERT_NE(s, nullptr);
        EXPECT_EQ(ev_create_obs.script.completed_calls.load(), creates_before + 1U);
        EXPECT_EQ(ev_destroy_obs.total_calls.load(), destroys_before + 1U);
        {
          ScopedPrimaryContext const check_primary{0};
          ASSERT_TRUE(check_primary.active);
          ASSERT_EQ(cuda.StreamSynchronize(s), CUDA_SUCCESS);
        }
        transport.release_per_thread_stream(0, s);
      }
    }  // np2 destroyed while `transport` is still alive!

    // Watch `destroyed_np2` across subsequent primary acquire AND `~IoUringTransport()` teardown.
    EXPECT_EQ(ctx_push_obs.watch_hits.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ctx_set_obs.watch_hits.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ev_create_obs.watch_ctx_hits.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ev_destroy_obs.watch_ctx_hits.load(std::memory_order_acquire), 0U);
    ctx_push_obs.watch_ctx.store(destroyed_np2, std::memory_order_release);
    ctx_set_obs.watch_ctx.store(destroyed_np2, std::memory_order_release);
    ev_create_obs.watch_ctx.store(destroyed_np2, std::memory_order_release);
    ev_destroy_obs.watch_ctx.store(destroyed_np2, std::memory_order_release);

    {
      ScopedPrimaryContext const primary{0};
      ASSERT_TRUE(primary.active);
      CUstream const s = transport.acquire_per_thread_stream(0);
      ASSERT_NE(s, nullptr);
      ASSERT_EQ(cuda.StreamSynchronize(s), CUDA_SUCCESS);
      transport.release_per_thread_stream(0, s);
    }
  }  // ~IoUringTransport() / ~PerDeviceStreamBridge() runs here!

  EXPECT_EQ(ctx_push_obs.watch_hits.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ctx_set_obs.watch_hits.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ev_create_obs.watch_ctx_hits.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ev_destroy_obs.watch_ctx_hits.load(std::memory_order_acquire), 0U);
  // Exact event create/destroy balance across the entire transport lifecycle (primary +
  // non-primary).
  EXPECT_EQ(ev_create_obs.script.completed_calls.load(std::memory_order_acquire),
            ev_destroy_obs.total_calls.load(std::memory_order_acquire));
}

TEST(HostStagingPoolTest, wave_d_p1_2_scoped_cuda_context_push_fail_straight_and_unwind)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  if (kd::probe_io_uring() != 0) { GTEST_SKIP() << "io_uring unavailable"; }

  auto& cuda = kvikio::cudaAPI::instance();
  kx::IoUringOptions io_uring;
  io_uring.num_reactors = 1;
  kx::HostStagingOptions staging;
  staging.block_bytes  = 64UL << 10;
  staging.budget_bytes = 64UL << 10;
  kd::IoUringTransport transport{io_uring, staging, {}, nullptr};

  // Keep a primary context on the main test thread for warming & resource allocation; sub-cases
  // execute on fresh `std::thread`s with their own independent context stacks.
  ScopedPrimaryContext const primary{0};
  ASSERT_TRUE(primary.active);

  // Warm the device-0 bridge so `acquire_per_thread_stream` only does the hot-path push/pop.
  {
    CUstream const s = transport.acquire_per_thread_stream(0);
    ASSERT_NE(s, nullptr);
    ASSERT_EQ(cuda.StreamSynchronize(s), CUDA_SUCCESS);
    transport.release_per_thread_stream(0, s);
  }

  // Allocate a device buffer and external pinned block up front (outside fault injection).
  kvikio::test::ScopedDeviceBuffer const dev_buf{4096};
  void* ext_pinned{nullptr};
  ASSERT_EQ(cuda.MemHostAlloc(&ext_pinned, 4096, CU_MEMHOSTALLOC_PORTABLE), CUDA_SUCCESS);
  kvikio::detail::ScopeExit free_ext([&]() noexcept { (void)cuda.MemFreeHost(ext_pinned); });

  struct DummyObj final : kd::ObjectImpl {
    DummyObj() : ObjectImpl{Kind::LOCAL_FILE, "d"} {}
    [[nodiscard]] std::size_t size() const noexcept override { return 4096; }
    [[nodiscard]] bool writable() const noexcept override { return false; }
    [[nodiscard]] std::string_view identity() const noexcept override { return {}; }
  };
  struct NoopTransport final : kd::Transport {
    [[nodiscard]] bool accepts(kd::ObjectImpl const&) const noexcept override { return true; }
    [[nodiscard]] bool supports_reads() const noexcept override { return true; }
    [[nodiscard]] bool supports_device_reads(int) const noexcept override { return true; }
    [[nodiscard]] std::shared_ptr<kd::ObjectImpl const> open(std::string_view,
                                                             kx::OpenOptions const&) override
    {
      return {};
    }
    void submit(kd::RequestCore&,
                kd::ObjectImpl const&,
                kd::SliceObserver*,
                std::span<kx::ReadSlice const>,
                std::size_t,
                std::size_t,
                kx::IoPriority,
                std::span<kd::RequestNode>,
                int,
                CUstream,
                bool) override
    {
    }
    void wake() noexcept override {}
    void request_stop() noexcept override {}
    void join() noexcept override {}
    [[nodiscard]] bool on_worker_thread() const noexcept override { return false; }
  };

  // (a) Normal push/pop restoration preserves exact stack depth for empty `[]` and non-primary
  //     `[np]` stacks across PTDS bridge, HostStagingPool, and ReadOp device_id resolution.
  {
    std::thread normal_empty([&] {
      CUcontext cur{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      ASSERT_EQ(cur, nullptr);

      CUstream const s = transport.acquire_per_thread_stream(0);
      ASSERT_NE(s, nullptr);
      transport.release_per_thread_stream(0, s);
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);

      {
        auto pool =
          kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1, 0);
        ASSERT_FALSE(pool.blocks_for_reactor(0).empty());
        ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
        EXPECT_EQ(cur, nullptr);
      }
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);

      {
        kx::HostStagingOptions ext_opts;
        ext_opts.block_bytes = 4096;
        ext_opts.blocks      = {ext_pinned};
        auto pool            = kd::HostStagingPool::create(ext_opts, 1, 0);
        ASSERT_FALSE(pool.blocks_for_reactor(0).empty());
        ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
        EXPECT_EQ(cur, nullptr);
      }
    });
    normal_empty.join();

    std::thread normal_non_primary([&] {
      CUdevice dev{0};
      ASSERT_EQ(cuda.DeviceGet(&dev, 0), CUDA_SUCCESS);
      CUcontext np{nullptr};
#if CUDA_VERSION >= 13000
      ASSERT_EQ(cuda.CtxCreate(&np, nullptr, 0, dev), CUDA_SUCCESS);
#else
      ASSERT_EQ(cuda.CtxCreate(&np, 0, dev), CUDA_SUCCESS);
#endif
      kvikio::detail::ScopeExit destroy_np([&]() noexcept {
        if (np != nullptr) { (void)cuda.CtxDestroy(np); }
      });

      CUstream const s = transport.acquire_per_thread_stream(0);
      ASSERT_NE(s, nullptr);
      transport.release_per_thread_stream(0, s);

      CUcontext cur{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, np);
      CUcontext popped{nullptr};
      ASSERT_EQ(cuda.CtxPopCurrent(&popped), CUDA_SUCCESS);
      EXPECT_EQ(popped, np);
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);
    });
    normal_non_primary.join();
  }

  // (b) Fail-straight `restore()`: when `cuCtxPopCurrent` fails (both `run_real_first=true`
  //     post-pop errors and `run_real_first=false` non-popping errors), `ScopedCudaContextPush`
  //     propagates `CudaError(pop_rc)`, calls `cuCtxPopCurrent` ONCE (zero double-pop), and makes
  //     ZERO speculative `cuCtxSetCurrent` recovery calls.
  for (bool const run_real_first : {true, false}) {
    SCOPED_TRACE(run_real_first ? "run_real_first=true" : "run_real_first=false");

    auto cleanup_unpopped_frame = [&]() {
      if (!run_real_first) {
        CUcontext popped{nullptr};
        ASSERT_EQ(cuda.CtxPopCurrent(&popped), CUDA_SUCCESS);
      }
    };

    std::thread contextless([&] {
      CUcontext cur{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      ASSERT_EQ(cur, nullptr);

      // b1. IoUringTransport::acquire_per_thread_stream
      {
        kvikio::test::ScopedCtxPopCurrentFault pop_fault;
        kvikio::test::ScopedCtxSetCurrentFault set_obs;
        pop_fault.script.set_error(
          CUDA_ERROR_UNKNOWN, /*max_failures=*/1, /*on_call=*/0, run_real_first);
        try {
          (void)transport.acquire_per_thread_stream(0);
          ADD_FAILURE() << "expected CudaError on CtxPopCurrent failure";
        } catch (kx::CudaError const& e) {
          EXPECT_EQ(e.code(), CUDA_ERROR_UNKNOWN);
        }
        EXPECT_EQ(pop_fault.script.total_calls.load(std::memory_order_acquire), 1U);
        EXPECT_EQ(set_obs.script.total_calls.load(std::memory_order_acquire), 0U);
        EXPECT_EQ(set_obs.null_script.total_calls.load(std::memory_order_acquire), 0U);
      }
      cleanup_unpopped_frame();
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);

      // b2. HostStagingPool::allocate
      {
        kvikio::test::ScopedCtxPopCurrentFault pop_fault;
        kvikio::test::ScopedCtxSetCurrentFault set_obs;
        pop_fault.script.set_error(
          CUDA_ERROR_UNKNOWN, /*max_failures=*/1, /*on_call=*/0, run_real_first);
        try {
          (void)kd::HostStagingPool::allocate(kx::HostStagingOptions{64UL << 10, 64UL << 10}, 1, 0);
          ADD_FAILURE() << "expected CudaError on HostStagingPool::allocate CtxPopCurrent failure";
        } catch (kx::CudaError const& e) {
          EXPECT_EQ(e.code(), CUDA_ERROR_UNKNOWN);
        }
        EXPECT_EQ(pop_fault.script.injected_calls.load(std::memory_order_acquire), 1U);
        // When `run_real_first=true`, allocate()'s failed pop already popped primary so
        // `~HostStagingPool()` pushes+pops primary once (total 2); when `run_real_first=false`,
        // primary stays current during unwind so `~HostStagingPool()` skips push/pop (total 1).
        EXPECT_EQ(pop_fault.script.total_calls.load(std::memory_order_acquire),
                  run_real_first ? 2U : 1U);
        EXPECT_EQ(set_obs.script.total_calls.load(std::memory_order_acquire), 0U);
        EXPECT_EQ(set_obs.null_script.total_calls.load(std::memory_order_acquire), 0U);
      }
      cleanup_unpopped_frame();
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);

      // b3. HostStagingPool::create (external block validation)
      {
        kx::HostStagingOptions ext_opts;
        ext_opts.block_bytes = 4096;
        ext_opts.blocks      = {ext_pinned};
        kvikio::test::ScopedCtxPopCurrentFault pop_fault;
        kvikio::test::ScopedCtxSetCurrentFault set_obs;
        pop_fault.script.set_error(
          CUDA_ERROR_UNKNOWN, /*max_failures=*/1, /*on_call=*/0, run_real_first);
        try {
          (void)kd::HostStagingPool::create(ext_opts, 1, 0);
          ADD_FAILURE() << "expected CudaError on HostStagingPool::create CtxPopCurrent failure";
        } catch (kx::CudaError const& e) {
          EXPECT_EQ(e.code(), CUDA_ERROR_UNKNOWN);
        }
        EXPECT_EQ(pop_fault.script.total_calls.load(std::memory_order_acquire), 1U);
        EXPECT_EQ(set_obs.script.total_calls.load(std::memory_order_acquire), 0U);
        EXPECT_EQ(set_obs.null_script.total_calls.load(std::memory_order_acquire), 0U);
      }
      cleanup_unpopped_frame();
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);

      // b4. ReadOp device_id resolution on context-less thread
      {
        auto obj = std::make_shared<DummyObj const>();
        NoopTransport noop;
        std::array<kx::ReadSlice, 1> const slices{
          kx::ReadSlice{{0, 4096}, nullptr, {}, dev_buf.data(), 1}};
        auto desc = kd::prepare_read_desc(noop,
                                          nullptr,
                                          obj,
                                          slices,
                                          false,
                                          kx::IoPriority::HIGH,
                                          {},
                                          kx::DirectIoPolicy::AUTO,
                                          kx::GdsPolicy::AUTO,
                                          CU_STREAM_LEGACY,
                                          -1);
        kvikio::test::ScopedCtxPopCurrentFault pop_fault;
        kvikio::test::ScopedCtxSetCurrentFault set_obs;
        pop_fault.script.set_error(
          CUDA_ERROR_UNKNOWN, /*max_failures=*/1, /*on_call=*/0, run_real_first);
        auto const outcome = kvikio::test::wait_for(kx::BytesSender{std::move(desc)});
        ASSERT_EQ(outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
        try {
          std::rethrow_exception(outcome.error);
        } catch (kx::CudaError const& e) {
          EXPECT_EQ(e.code(), CUDA_ERROR_UNKNOWN);
        }
        EXPECT_EQ(pop_fault.script.total_calls.load(std::memory_order_acquire), 1U);
        EXPECT_EQ(set_obs.script.total_calls.load(std::memory_order_acquire), 0U);
        EXPECT_EQ(set_obs.null_script.total_calls.load(std::memory_order_acquire), 0U);
      }
      cleanup_unpopped_frame();
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);
    });
    contextless.join();

    // Non-primary caller context thread: single `CtxPopCurrent` failure propagates exact
    // `CudaError` with zero double-pop and zero speculative `CtxSetCurrent` calls.
    std::thread non_primary_thread([&] {
      CUdevice dev{0};
      ASSERT_EQ(cuda.DeviceGet(&dev, 0), CUDA_SUCCESS);
      CUcontext np{nullptr};
#if CUDA_VERSION >= 13000
      ASSERT_EQ(cuda.CtxCreate(&np, nullptr, 0, dev), CUDA_SUCCESS);
#else
      ASSERT_EQ(cuda.CtxCreate(&np, 0, dev), CUDA_SUCCESS);
#endif
      kvikio::detail::ScopeExit destroy_np([&]() noexcept {
        if (np != nullptr) { (void)cuda.CtxDestroy(np); }
      });

      {
        kvikio::test::ScopedCtxPopCurrentFault pop_fault;
        kvikio::test::ScopedCtxSetCurrentFault set_obs;
        pop_fault.script.set_error(
          CUDA_ERROR_UNKNOWN, /*max_failures=*/1, /*on_call=*/0, run_real_first);
        try {
          (void)transport.acquire_per_thread_stream(0);
          ADD_FAILURE() << "expected CudaError on non-primary CtxPopCurrent failure";
        } catch (kx::CudaError const& e) {
          EXPECT_EQ(e.code(), CUDA_ERROR_UNKNOWN);
        }
        EXPECT_EQ(pop_fault.script.total_calls.load(std::memory_order_acquire), 1U);
        EXPECT_EQ(set_obs.script.total_calls.load(std::memory_order_acquire), 0U);
        EXPECT_EQ(set_obs.null_script.total_calls.load(std::memory_order_acquire), 0U);
      }
      cleanup_unpopped_frame();

      CUcontext cur{nullptr};
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, np);
      CUcontext popped{nullptr};
      ASSERT_EQ(cuda.CtxPopCurrent(&popped), CUDA_SUCCESS);
      EXPECT_EQ(popped, np);
      ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
      EXPECT_EQ(cur, nullptr);
    });
    non_primary_thread.join();
  }

  // (c) Best-effort unwind on exception: `~ScopedCudaContextPush()` pops once, never throws on
  //     pop failure, makes zero speculative `CtxSetCurrent` calls, and releases retained primary.
  {
    std::thread unwind_thread([&] {
      CUdevice dev{0};
      ASSERT_EQ(cuda.DeviceGet(&dev, 0), CUDA_SUCCESS);

      // c1. Exception unwind with healthy `cuCtxPopCurrent` restores `[]` and releases primary.
      {
        CUcontext retained{nullptr};
        ASSERT_EQ(cuda.DevicePrimaryCtxRetain(&retained, dev), CUDA_SUCCESS);
        kvikio::test::ScopedCtxPopCurrentFault pop_obs;
        kvikio::test::ScopedDevicePrimaryCtxReleaseFault rel_obs;
        try {
          kd::ScopedCudaContextPush guard{
            cuda, retained, "test unwind ok", /*release_primary=*/true, dev};
          CUcontext cur{nullptr};
          ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
          EXPECT_EQ(cur, retained);
          throw std::runtime_error{"simulated body error"};
        } catch (std::runtime_error const&) {
        }
        EXPECT_EQ(pop_obs.script.total_calls.load(std::memory_order_acquire), 1U);
        EXPECT_EQ(rel_obs.script.total_calls.load(std::memory_order_acquire), 1U);
        CUcontext cur{nullptr};
        ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
        EXPECT_EQ(cur, nullptr);
      }

      // c2. Exception unwind with failing `cuCtxPopCurrent` logs without throwing/terminating,
      //     calls `cuCtxPopCurrent` once (zero retries/CtxSetCurrent), and still releases primary.
      {
        CUcontext retained{nullptr};
        ASSERT_EQ(cuda.DevicePrimaryCtxRetain(&retained, dev), CUDA_SUCCESS);
        kvikio::test::ScopedCtxPopCurrentFault pop_fault;
        kvikio::test::ScopedCtxSetCurrentFault set_obs;
        kvikio::test::ScopedDevicePrimaryCtxReleaseFault rel_obs;
        pop_fault.script.set_error(
          CUDA_ERROR_UNKNOWN, /*max_failures=*/1, /*on_call=*/0, /*run_real_first=*/true);
        try {
          kd::ScopedCudaContextPush guard{
            cuda, retained, "test unwind fail", /*release_primary=*/true, dev};
          throw std::runtime_error{"simulated body error"};
        } catch (std::runtime_error const&) {
        }
        EXPECT_EQ(pop_fault.script.total_calls.load(std::memory_order_acquire), 1U);
        EXPECT_EQ(set_obs.script.total_calls.load(std::memory_order_acquire), 0U);
        EXPECT_EQ(set_obs.null_script.total_calls.load(std::memory_order_acquire), 0U);
        EXPECT_EQ(rel_obs.script.total_calls.load(std::memory_order_acquire), 1U);
        CUcontext cur{nullptr};
        ASSERT_EQ(cuda.CtxGetCurrent(&cur), CUDA_SUCCESS);
        EXPECT_EQ(cur, nullptr);
      }
    });
    unwind_thread.join();
  }
}
