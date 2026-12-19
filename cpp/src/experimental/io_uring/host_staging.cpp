/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dirent.h>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/host_staging.hpp"

namespace kvikio::experimental::detail {

namespace {

// Linux CONFIG_NODES_SHIFT caps kernel NUMA node masks at 1024 nodes.
constexpr int max_numa_nodes = 1 << 10;

static_assert(CU_MEMHOSTALLOC_PORTABLE == CU_MEMHOSTREGISTER_PORTABLE,
              "PORTABLE flag bits must match between cuMemHostAlloc and cuMemHostRegister");
static_assert(CU_MEMHOSTALLOC_DEVICEMAP == CU_MEMHOSTREGISTER_DEVICEMAP,
              "DEVICEMAP flag bits must match between cuMemHostAlloc and cuMemHostRegister");

/// Infer the NUMA node for `cpus[0]` from sysfs without linking libnuma. Returns -1 if unknown.
[[nodiscard]] int infer_numa_node(std::span<int const> cpus) noexcept
{
  if (cpus.empty() || cpus.front() < 0) { return -1; }
  try {
    std::string const dir_path = "/sys/devices/system/cpu/cpu" + std::to_string(cpus.front());
    DIR* const dir             = ::opendir(dir_path.c_str());
    if (dir == nullptr) { return -1; }
    kvikio::detail::ScopeExit close_dir([dir] { ::closedir(dir); });

    while (auto const* entry = ::readdir(dir)) {
      char const* const name = entry->d_name;
      if (std::strncmp(name, "node", 4) != 0 || name[4] == '\0') { continue; }
      int node_id   = 0;
      bool all_nums = true;
      for (char const* cursor = name + 4; *cursor != '\0'; ++cursor) {
        if (*cursor < '0' || *cursor > '9') {
          all_nums = false;
          break;
        }
        int const digit = *cursor - '0';
        if (node_id > (max_numa_nodes - digit) / 10) {
          all_nums = false;
          break;
        }
        node_id = node_id * 10 + digit;
      }
      if (all_nums && node_id >= 0 && node_id < max_numa_nodes) { return node_id; }
    }
  } catch (...) {
  }
  return -1;
}

/// Apply best-effort NUMA preference to an anonymous mapping before pages are faulted in.
void apply_preferred_numa_binding(void* base, std::size_t bytes, std::span<int const> cpus) noexcept
{
  int const node = infer_numa_node(cpus);
  if (node < 0 || node >= max_numa_nodes) { return; }

  constexpr std::size_t bits_per_word = sizeof(unsigned long) * CHAR_BIT;
  std::array<unsigned long, static_cast<std::size_t>(max_numa_nodes) / bits_per_word> nodemask{};
  auto const id = static_cast<std::size_t>(node);
  nodemask[id / bits_per_word] |= 1UL << (id % bits_per_word);

  // The kernel reads maxnode - 1 bits from nodemask.
  if (::syscall(SYS_mbind,
                base,
                static_cast<unsigned long>(bytes),
                static_cast<unsigned long>(MPOL_PREFERRED),
                nodemask.data(),
                static_cast<unsigned long>(max_numa_nodes + 1),
                0UL) != 0) {
    [[maybe_unused]] int const err = errno;
    try {
      KVIKIO_LOG_DEBUG("kvikio: best-effort mbind to NUMA node %d failed (errno=%d)", node, err);
    } catch (...) {
    }
  }
}

/// Unconditionally validates @p device_id and temporarily ensures a CUDA context on that device is
/// current on the calling thread, restoring the thread's prior context state (including nullptr)
/// on scope exit via `ScopedCudaContextPush`.
class ScopedTemporaryCudaContext {
 public:
  explicit ScopedTemporaryCudaContext(kvikio::cudaAPI& cuda, int device_id = -1)
  {
    if (auto const rc = cuda.Init(0); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuInit failed while validating host staging");
    }
    int const target_device = device_id >= 0 ? device_id : 0;
    CUdevice dev{0};
    if (auto const rc = cuda.DeviceGet(&dev, target_device); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDeviceGet failed while validating host staging");
    }
    CUcontext current{nullptr};
    if (CUresult const get_rc = cuda.CtxGetCurrent(&current); get_rc != CUDA_SUCCESS) {
      throw CudaError(get_rc, "cuCtxGetCurrent failed while validating host staging");
    }
    if (current != nullptr) {
      CUdevice current_dev{0};
      if (cuda.CtxGetDevice(&current_dev) == CUDA_SUCCESS && current_dev == dev) { return; }
    }

    CUcontext primary{nullptr};
    if (auto const rc = cuda.DevicePrimaryCtxRetain(&primary, dev); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDevicePrimaryCtxRetain failed while validating host staging");
    }
    _ctx_push.emplace(
      cuda, primary, "while validating host staging", /*release_primary=*/true, dev);
  }

  /// Restore the calling thread's prior CUDA context on normal exit, propagating pop failures.
  void restore()
  {
    if (_ctx_push.has_value()) { _ctx_push->restore(); }
  }

  ScopedTemporaryCudaContext(ScopedTemporaryCudaContext const&)            = delete;
  ScopedTemporaryCudaContext& operator=(ScopedTemporaryCudaContext const&) = delete;

 private:
  std::optional<ScopedCudaContextPush> _ctx_push{};
};

}  // namespace

HostStagingPool::~HostStagingPool() noexcept { release(); }

HostStagingPool::HostStagingPool(HostStagingPool&& other) noexcept
  : _mmap_base{std::exchange(other._mmap_base, nullptr)},
    _mmap_bytes{std::exchange(other._mmap_bytes, 0)},
    _cuda_registered{std::exchange(other._cuda_registered, false)},
    _retained_device{std::exchange(other._retained_device, 0)},
    _retained_ctx{std::exchange(other._retained_ctx, nullptr)},
    _blocks_owner{std::move(other._blocks_owner)},
    _block_bytes{std::exchange(other._block_bytes, 0)},
    _total_bytes{std::exchange(other._total_bytes, 0)},
    _blocks{std::move(other._blocks)},
    _reactor_ranges{std::move(other._reactor_ranges)}
{
}

HostStagingPool& HostStagingPool::operator=(HostStagingPool&& other) noexcept
{
  if (this == &other) { return *this; }
  release();
  _mmap_base       = std::exchange(other._mmap_base, nullptr);
  _mmap_bytes      = std::exchange(other._mmap_bytes, 0);
  _cuda_registered = std::exchange(other._cuda_registered, false);
  _retained_device = std::exchange(other._retained_device, 0);
  _retained_ctx    = std::exchange(other._retained_ctx, nullptr);
  _blocks_owner    = std::move(other._blocks_owner);
  _block_bytes     = std::exchange(other._block_bytes, 0);
  _total_bytes     = std::exchange(other._total_bytes, 0);
  _blocks          = std::move(other._blocks);
  _reactor_ranges  = std::move(other._reactor_ranges);
  return *this;
}

void HostStagingPool::release() noexcept
{
  void* const mmap_base        = std::exchange(_mmap_base, nullptr);
  std::size_t const mmap_bytes = std::exchange(_mmap_bytes, 0);
  bool const cuda_registered   = std::exchange(_cuda_registered, false);
  CUdevice const retained_dev  = std::exchange(_retained_device, 0);
  CUcontext const retained_ctx = std::exchange(_retained_ctx, nullptr);

  kvikio::detail::ScopeExit release_primary_ctx([retained_ctx, retained_dev]() noexcept {
    if (retained_ctx != nullptr) {
      try {
        auto& cuda = kvikio::cudaAPI::instance();
        (void)cuda.DevicePrimaryCtxRelease(retained_dev);
      } catch (...) {
      }
    }
  });
  kvikio::detail::ScopeExit unmap_region([mmap_base, mmap_bytes]() noexcept {
    if (mmap_base != nullptr) { (void)::munmap(mmap_base, mmap_bytes); }
  });

  if (cuda_registered && mmap_base != nullptr) {
    CUresult unregister_rc = CUDA_SUCCESS;
    try {
      auto& cuda = kvikio::cudaAPI::instance();
      ScopedCudaContextPush const ctx_push{
        ScopedCudaContextPush::BestEffortTag{}, cuda, retained_ctx};
      unregister_rc = cuda.MemHostUnregister(mmap_base);
    } catch (...) {
    }
    if (unregister_rc != CUDA_SUCCESS && unregister_rc != CUDA_ERROR_DEINITIALIZED) {
      try {
        KVIKIO_LOG_WARN(
          "kvikio: cuMemHostUnregister failed during HostStagingPool teardown (CUresult=%d)",
          static_cast<int>(unregister_rc));
      } catch (...) {
      }
    }
  }

  _blocks_owner.reset();
  _blocks.clear();
  _reactor_ranges.clear();
  _block_bytes = 0;
  _total_bytes = 0;
}

HostStagingPool HostStagingPool::create(HostStagingOptions const& options,
                                        std::size_t num_reactors,
                                        int device_id,
                                        std::span<int const> cpus,
                                        bool validate_intervals)
{
  bool const has_blocks = !options.blocks.empty() || options.blocks_owner != nullptr;
  if (options.budget_bytes != 0 && has_blocks) {
    throw_invalid("host staging cannot set both budget_bytes and caller-provided blocks");
  }
  if (has_blocks) { return from_external(options, num_reactors, device_id, validate_intervals); }
  if (options.budget_bytes != 0) { return allocate(options, num_reactors, device_id, cpus); }
  return HostStagingPool{};
}

HostStagingPool HostStagingPool::from_external(HostStagingOptions const& options,
                                               std::size_t num_reactors,
                                               int device_id,
                                               bool validate_intervals)
{
  if (num_reactors == 0) { throw_invalid("host staging requires at least one reactor"); }
  if (options.budget_bytes != 0) {
    throw_invalid("host staging cannot set both budget_bytes and caller-provided blocks");
  }
  if (options.blocks.empty()) {
    throw_invalid("caller-provided host staging requires non-empty blocks");
  }
  if (options.block_bytes == 0 || options.block_bytes % staging_block_alignment != 0) {
    throw_invalid("the host staging block size must be a non-zero multiple of 4 KiB");
  }
  if (options.blocks.size() < num_reactors) {
    throw_invalid("caller-provided host staging requires at least one block per reactor");
  }
  if (options.blocks.size() > std::numeric_limits<std::size_t>::max() / options.block_bytes) {
    throw_invalid("host staging size overflows");
  }

  if (validate_intervals) {
    HostStagingOptions const* const single_pool = &options;
    validate_external_staging_blocks(std::span<HostStagingOptions const* const>{&single_pool, 1});
  }

  int const target_device = device_id >= 0 ? device_id : 0;
  auto& cuda              = kvikio::cudaAPI::instance();
  ScopedTemporaryCudaContext ctx_guard{cuda, target_device};
  auto const query_portable_page = [&cuda](void* ptr) -> unsigned int {
    unsigned int flags = 0;
    auto const rc      = cuda.MemHostGetFlags(&flags, ptr);
    if (rc == CUDA_ERROR_INVALID_VALUE) {
      throw_invalid("caller-provided host staging block is not CUDA page-locked host memory");
    }
    if (rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuMemHostGetFlags failed while validating host staging");
    }
    if ((flags & CU_MEMHOSTREGISTER_PORTABLE) == 0U) {
      throw_invalid(
        "caller-provided host staging block must be portable CUDA page-locked host memory");
    }
    return flags;
  };
  auto const query_device_ptr = [&cuda](void* ptr) -> CUdeviceptr {
    CUdeviceptr dev_ptr{0};
    auto const dptr_rc = cuda.MemHostGetDevicePointer(&dev_ptr, ptr, 0);
    if (dptr_rc == CUDA_ERROR_INVALID_VALUE) {
      throw_invalid(
        "caller-provided host staging block is not device-mapped CUDA page-locked host memory");
    }
    if (dptr_rc != CUDA_SUCCESS) {
      throw CudaError(dptr_rc, "cuMemHostGetDevicePointer failed while validating host staging");
    }
    return dev_ptr;
  };
  // Validate every 4 KiB page (plus the final byte) so interior unpinned holes, non-portable
  // pages, or stitched separate registrations with discontinuous device aliases are caught up
  // front before io_uring registration or `cuMemcpyBatchAsync` device-alias translation.
  for (void* const ptr : options.blocks) {
    auto* const base               = static_cast<std::uint8_t*>(ptr);
    unsigned int const base_flags  = query_portable_page(base);
    bool const expect_devicemap    = (base_flags & CU_MEMHOSTREGISTER_DEVICEMAP) != 0U;
    CUdeviceptr const base_dev_ptr = expect_devicemap ? query_device_ptr(base) : CUdeviceptr{0};

    auto const validate_subpage = [&](std::size_t off) {
      unsigned int const flags  = query_portable_page(base + off);
      bool const page_devicemap = (flags & CU_MEMHOSTREGISTER_DEVICEMAP) != 0U;
      if (page_devicemap != expect_devicemap) {
        throw_invalid(
          "caller-provided host staging block mixes device-mapped and non-device-mapped CUDA "
          "registrations");
      }
      if (expect_devicemap) {
        CUdeviceptr const page_dev_ptr = query_device_ptr(base + off);
        if (page_dev_ptr != base_dev_ptr + off) {
          throw_invalid(
            "caller-provided host staging block does not have a single contiguous CUDA device "
            "mapping");
        }
      }
    };

    for (std::size_t off = staging_block_alignment; off < options.block_bytes;
         off += staging_block_alignment) {
      validate_subpage(off);
    }
    validate_subpage(options.block_bytes - 1U);
  }
  ctx_guard.restore();

  HostStagingPool pool;
  pool._blocks_owner = options.blocks_owner;
  pool._block_bytes  = options.block_bytes;
  pool._total_bytes  = options.blocks.size() * options.block_bytes;
  pool._blocks       = options.blocks;
  pool._reactor_ranges.reserve(num_reactors);

  std::size_t const base_count = options.blocks.size() / num_reactors;
  std::size_t const remainder  = options.blocks.size() % num_reactors;
  std::size_t offset           = 0;
  for (std::size_t i = 0; i < num_reactors; ++i) {
    std::size_t const count = base_count + (i < remainder ? 1U : 0U);
    pool._reactor_ranges.emplace_back(offset, count);
    offset += count;
  }
  return pool;
}

HostStagingPool HostStagingPool::allocate(HostStagingOptions const& options,
                                          std::size_t num_reactors,
                                          int device_id,
                                          std::span<int const> cpus)
{
  if (num_reactors == 0) { throw_invalid("host staging requires at least one reactor"); }
  if (!options.blocks.empty() || options.blocks_owner != nullptr) {
    throw_invalid("host staging cannot set both budget_bytes and caller-provided blocks");
  }
  if (options.block_bytes == 0 || options.block_bytes % staging_block_alignment != 0) {
    throw_invalid("the host staging block size must be a non-zero multiple of 4 KiB");
  }
  if (options.budget_bytes < options.block_bytes) {
    throw_invalid("the host staging budget must be at least one block");
  }

  std::size_t const blocks_per_reactor = options.budget_bytes / options.block_bytes;
  if (blocks_per_reactor > std::numeric_limits<std::size_t>::max() / num_reactors) {
    throw_invalid("host staging block count overflows");
  }
  std::size_t const total_blocks = blocks_per_reactor * num_reactors;
  if (total_blocks > std::numeric_limits<std::size_t>::max() / options.block_bytes) {
    throw_invalid("host staging size overflows");
  }
  std::size_t const total_bytes = total_blocks * options.block_bytes;

  // Reserve metadata vectors before touching OS mappings or CUDA registration so ownership
  // transfer after `cuMemHostRegister` cannot throw.
  HostStagingPool pool;
  pool._blocks.reserve(total_blocks);
  pool._reactor_ranges.reserve(num_reactors);

  void* const base =
    ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (base == MAP_FAILED) {
    throw std::system_error(
      errno, std::generic_category(), "kvikio: mmap failed for host staging pool");
  }
  void* unmap_ptr = base;
  kvikio::detail::ScopeExit unmap_guard([&unmap_ptr, total_bytes] {
    if (unmap_ptr != nullptr) { (void)::munmap(unmap_ptr, total_bytes); }
  });

  apply_preferred_numa_binding(base, total_bytes, cpus);
  (void)::madvise(base, total_bytes, MADV_HUGEPAGE);

  auto& cuda = kvikio::cudaAPI::instance();
  if (auto const rc = cuda.Init(0); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuInit failed for host staging pool");
  }
  int const target_device = device_id >= 0 ? device_id : 0;
  CUdevice dev{};
  if (auto const rc = cuda.DeviceGet(&dev, target_device); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuDeviceGet failed for host staging pool");
  }

  // Retain the primary context for the lifetime of this pool so the `cuMemHostRegister`
  // registration stays valid even if no caller context remains active on this device.
  CUcontext primary_ctx{nullptr};
  if (auto const rc = cuda.DevicePrimaryCtxRetain(&primary_ctx, dev); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuDevicePrimaryCtxRetain failed for host staging pool");
  }
  bool release_ctx = true;
  kvikio::detail::ScopeExit release_ctx_guard([&cuda, dev, &release_ctx] {
    if (release_ctx) { (void)cuda.DevicePrimaryCtxRelease(dev); }
  });

  // Push temporarily and always restore so the calling thread's current CUDA context is unchanged.
  ScopedCudaContextPush ctx_push{cuda, primary_ctx, "for host staging pool"};

  constexpr unsigned int register_flags =
    CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
  if (auto const rc = cuda.MemHostRegister(base, total_bytes, register_flags); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuMemHostRegister failed for host staging pool");
  }

  pool._mmap_base       = std::exchange(unmap_ptr, nullptr);
  pool._mmap_bytes      = total_bytes;
  pool._cuda_registered = true;
  pool._retained_device = dev;
  pool._retained_ctx    = primary_ctx;
  release_ctx           = false;
  pool._block_bytes     = options.block_bytes;
  pool._total_bytes     = total_bytes;

  ctx_push.restore();

  auto* const byte_base = static_cast<std::uint8_t*>(base);
  for (std::size_t i = 0; i < total_blocks; ++i) {
    pool._blocks.push_back(byte_base + i * options.block_bytes);
  }
  for (std::size_t i = 0; i < num_reactors; ++i) {
    pool._reactor_ranges.emplace_back(i * blocks_per_reactor, blocks_per_reactor);
  }
  return pool;
}

std::span<void* const> HostStagingPool::blocks_for_reactor(std::size_t idx) const noexcept
{
  assert(idx < _reactor_ranges.size());
  if (idx >= _reactor_ranges.size()) { return {}; }
  auto const [offset, count] = _reactor_ranges[idx];
  return {_blocks.data() + offset, count};
}

}  // namespace kvikio::experimental::detail
