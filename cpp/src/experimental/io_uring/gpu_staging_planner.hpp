/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include <cuda.h>

#include "experimental/io_uring/io_uring_planner.hpp"
#include "experimental/request.hpp"

namespace kvikio::experimental::detail {

class WorkerCudaContextCache;

enum class CopyPollMode : std::uint8_t { NONE, EVENT_QUERY, STREAM_QUERY };

/// Per-slot staging and async H2D state composed inside the reactor's `IoSlot`.
struct GpuSlotState {
  std::vector<int> staging_block_indices;
  ByteRange logical_range{};
  ByteRange device_copy_range{};
  std::size_t staged_chunk_byte_offset{0};
  CUcontext copy_ctx{nullptr};
  CUdevice copy_device{0};
  CUstream copy_stream{nullptr};
  CUevent copy_event{nullptr};
  int copy_device_id{-1};
  CopyPollMode copy_poll_mode{CopyPollMode::NONE};
  CUresult copy_error{CUDA_SUCCESS};
  char const* copy_error_op{nullptr};
  CUresult deferred_detach_error{CUDA_SUCCESS};
  bool copy_ctx_is_primary{true};
  bool owns_primary_ctx{false};
  bool copy_event_owned{false};
  bool has_host_target{false};
  bool needs_h2d{false};
  bool staged_dual_target{false};
  bool staged_subchunk{false};
  bool allow_fixed{true};
  bool used_fixed{false};
  bool device_settled{false};

  [[nodiscard]] bool is_staged() const noexcept { return !staging_block_indices.empty(); }

  void reset() noexcept
  {
    assert(staging_block_indices.empty() && copy_event == nullptr && !owns_primary_ctx);
    staging_block_indices.clear();
    logical_range            = {};
    device_copy_range        = {};
    staged_chunk_byte_offset = 0;
    copy_ctx                 = nullptr;
    copy_device              = 0;
    copy_stream              = nullptr;
    copy_event               = nullptr;
    copy_device_id           = -1;
    copy_poll_mode           = CopyPollMode::NONE;
    copy_error               = CUDA_SUCCESS;
    copy_error_op            = nullptr;
    deferred_detach_error    = CUDA_SUCCESS;
    copy_ctx_is_primary      = true;
    owns_primary_ctx         = false;
    copy_event_owned         = false;
    has_host_target          = false;
    needs_h2d                = false;
    staged_dual_target       = false;
    staged_subchunk          = false;
    allow_fixed              = true;
    used_fixed               = false;
    device_settled           = false;
  }
};

/// Non-owning view of a worker's pinned host staging pool used by the GPU staging planner.
struct StagingPoolView {
  std::span<void* const> blocks{};
  std::size_t block_bytes{0};
  std::size_t slot_iov_capacity{inline_iovec_capacity};
  bool use_direct_io{true};
  std::vector<int>* free_blocks{nullptr};
};

struct DualTargetPlanHint {
  bool use_staging{false};
  std::size_t max_bytes{std::numeric_limits<std::size_t>::max()};
  std::size_t max_chunk_end{std::numeric_limits<std::size_t>::max()};
};

/// Unified intersection rule (`X = logical_range ∩ effective_device_range`) configuring H2D copy
/// metadata on @p gpu for pure-device, staged dual-target, and direct pinned dual-target ops.
void configure_slot_device_intersection(GpuSlotState& gpu,
                                        RequestNode const& node,
                                        ReadSlice const& slice) noexcept;

/// Returns true iff `[ptr, ptr + size)` is proven CUDA page-locked host memory compatible with
/// `stream` / `legacy_ctx` on `device_id`. Conservatively returns false on any failure or unpinned
/// page so dual-target copies route through pinned staging rather than blocking `cuMemcpyAsync`.
[[nodiscard]] bool is_host_range_cuda_pinned(WorkerCudaContextCache& ctx_cache,
                                             int device_id,
                                             CUstream stream,
                                             CUcontext legacy_ctx,
                                             void const* ptr,
                                             std::size_t size) noexcept;

/// Classify the upcoming op of dual-target slice @p cur_slice: disjoint or pinned intersecting
/// regions bypass staging, while intersecting pageable regions route through pinned staging.
[[nodiscard]] DualTargetPlanHint classify_dual_target_op(WorkerCudaContextCache& ctx_cache,
                                                         RequestNode const& node,
                                                         ReadSlice const& cur_slice) noexcept;

/// Plan one staged physical read op for a pure-device slice (zero hot-path heap allocations).
[[nodiscard]] PlanStep plan_staged_device_op(RequestNode& node,
                                             IoUringOp& op,
                                             GpuSlotState& gpu,
                                             StagingPoolView& staging,
                                             std::size_t backlog);

/// Plan one staged physical read op for a dual-target slice whose host destination is pageable.
[[nodiscard]] PlanStep plan_staged_dual_target_op(
  RequestNode& node,
  IoUringOp& op,
  GpuSlotState& gpu,
  StagingPoolView& staging,
  std::size_t backlog,
  std::size_t max_bytes = std::numeric_limits<std::size_t>::max());

/// Copy up to @p avail_logical bytes from a staged dual-target slot's pinned staging blocks into
/// caller's pageable `host_buffer` or `host_chunks` (pure CPU memcpy; zero CUDA calls).
void copy_staged_to_host(IoUringOp const& op,
                         GpuSlotState const& gpu,
                         std::size_t avail_logical) noexcept;

/// Populate H2D segment spans for `gpu.device_copy_range` from `op.iovecs` (zero allocations).
void build_h2d_segments(IoUringOp const& op,
                        GpuSlotState const& gpu,
                        std::vector<void*>& dsts,
                        std::vector<void const*>& srcs,
                        std::vector<std::size_t>& sizes) noexcept;

}  // namespace kvikio::experimental::detail
