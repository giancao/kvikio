/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/io_uring/gpu_staging_planner.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/worker_cuda_context.hpp"
#include "experimental/local_file.hpp"

namespace kvikio::experimental::detail {

namespace {

void copy_from_iovecs(std::span<iovec const> iovs,
                      std::size_t src_offset,
                      void* dst,
                      std::size_t length) noexcept
{
  auto* out             = static_cast<std::uint8_t*>(dst);
  std::size_t skip      = src_offset;
  std::size_t remaining = length;
  for (auto const& iov : iovs) {
    if (remaining == 0) { break; }
    if (skip >= iov.iov_len) {
      skip -= iov.iov_len;
      continue;
    }
    auto const avail = iov.iov_len - skip;
    auto const take  = std::min(avail, remaining);
    std::memcpy(out, static_cast<std::uint8_t const*>(iov.iov_base) + skip, take);
    out += take;
    remaining -= take;
    skip = 0;
  }
  assert(remaining == 0);
}

[[nodiscard]] bool candidate_blocks_mem_aligned(StagingPoolView const& staging,
                                                std::size_t count,
                                                std::uint32_t mem_align) noexcept
{
  if (mem_align == 0) { return false; }
  auto const& free_blocks = *staging.free_blocks;
  auto const align        = std::size_t{mem_align};
  for (std::size_t i = 0; i < count; ++i) {
    auto const blk_idx = static_cast<std::size_t>(free_blocks[free_blocks.size() - 1 - i]);
    if (reinterpret_cast<std::uintptr_t>(staging.blocks[blk_idx]) % align != 0) { return false; }
  }
  return true;
}

[[nodiscard]] std::size_t plan_staged_range_into_slot(RequestNode& node,
                                                      LocalFile const& file,
                                                      ReadSlice const& slice,
                                                      std::size_t slice_index,
                                                      std::size_t logical_off,
                                                      std::size_t max_logical_bytes,
                                                      IoUringOp& op,
                                                      GpuSlotState& gpu,
                                                      StagingPoolView& staging,
                                                      std::size_t backlog,
                                                      bool shrink_for_direct_alignment = true)
{
  auto& free_blocks        = *staging.free_blocks;
  auto const& alignment    = file.alignment();
  auto const file_size     = file.size();
  auto const usable_blocks = std::min(free_blocks.size(), staging.slot_iov_capacity);
  auto const block_bytes   = staging.block_bytes;
  auto const target =
    std::min(dynamic_io_target(backlog, usable_blocks, block_bytes), usable_blocks * block_bytes);

  bool can_direct = direct_io_available(staging.use_direct_io, file.direct_io_fd()) &&
                    alignment.supported && alignment.offset_align != 0 &&
                    alignment.mem_align != 0 && alignment.offset_align <= max_dynamic_io_size &&
                    (block_bytes % alignment.offset_align == 0);

  std::size_t logical_bytes = std::min(max_logical_bytes, target);
  ByteRange phys_range{logical_off, logical_bytes};
  std::size_t needed_blocks = 0;

  if (can_direct) {
    auto const align          = std::size_t{alignment.offset_align};
    auto const head_pad       = logical_off % align;
    auto const max_phys_cap   = std::min(usable_blocks * block_bytes, max_dynamic_io_size);
    auto const max_phys_bytes = (max_phys_cap / align) * align;
    if (max_phys_bytes > head_pad) {
      auto const direct_logical = shrink_for_direct_alignment
                                    ? std::min(logical_bytes, max_phys_bytes - head_pad)
                                    : logical_bytes;
      if (direct_logical <= max_phys_bytes - head_pad) {
        auto const candidate_phys =
          align_to_physical(ByteRange{logical_off, direct_logical}, file_size, align);
        auto const candidate_blocks = (candidate_phys.size + block_bytes - 1) / block_bytes;
        if (candidate_blocks >= 1 && candidate_blocks <= usable_blocks &&
            candidate_blocks_mem_aligned(staging, candidate_blocks, alignment.mem_align)) {
          logical_bytes = direct_logical;
          phys_range    = candidate_phys;
          needed_blocks = candidate_blocks;
        } else {
          can_direct = false;
        }
      } else {
        can_direct = false;
      }
    } else {
      can_direct = false;
    }
  }

  if (!can_direct) {
    logical_bytes = std::min(max_logical_bytes, target);
    phys_range    = ByteRange{logical_off, logical_bytes};
    needed_blocks = (phys_range.size + block_bytes - 1) / block_bytes;
  }

  assert(logical_bytes > 0 && needed_blocks >= 1 && needed_blocks <= usable_blocks);

  op.clear();
  gpu.staging_block_indices.clear();

  op.coordinator = node.owner;
  op.file        = &file;
  op.observer    = node.observer();
  op.slice       = &slice;
  op.slice_index = slice_index;
  op.io_range    = phys_range;
  // Only bytes up to the end of the logical range are required; O_DIRECT EOF reads return fewer
  // bytes than the block-aligned physical length.
  op.expected_bytes = (logical_off - phys_range.offset) + logical_bytes;

  std::size_t fill_remaining = phys_range.size;
  for (std::size_t i = 0; i < needed_blocks; ++i) {
    int const blk_idx = free_blocks.back();
    free_blocks.pop_back();
    gpu.staging_block_indices.push_back(blk_idx);
    auto const chunk_len = std::min(block_bytes, fill_remaining);
    op.iovecs.push_back(iovec{staging.blocks[static_cast<std::size_t>(blk_idx)], chunk_len});
    fill_remaining -= chunk_len;
  }
  assert(fill_remaining == 0);

  if (can_direct && !is_direct_io_compatible(phys_range, op.iovecs.span(), alignment)) {
    can_direct            = false;
    op.io_range           = ByteRange{logical_off, logical_bytes};
    op.expected_bytes     = logical_bytes;
    auto const buf_blocks = (logical_bytes + block_bytes - 1) / block_bytes;
    while (gpu.staging_block_indices.size() > buf_blocks) {
      free_blocks.push_back(gpu.staging_block_indices.back());
      gpu.staging_block_indices.pop_back();
    }
    op.iovecs.clear();
    std::size_t rem = logical_bytes;
    for (int const blk_idx : gpu.staging_block_indices) {
      auto const len = std::min(block_bytes, rem);
      op.iovecs.push_back(iovec{staging.blocks[static_cast<std::size_t>(blk_idx)], len});
      rem -= len;
    }
    assert(rem == 0);
  }

  op.fd              = can_direct ? file.direct_io_fd() : file.buffered_fd();
  op.use_direct_io   = can_direct;
  gpu.logical_range  = ByteRange{logical_off, logical_bytes};
  gpu.allow_fixed    = true;
  gpu.used_fixed     = false;
  gpu.device_settled = false;
  return logical_bytes;
}

}  // namespace

void configure_slot_device_intersection(GpuSlotState& gpu,
                                        RequestNode const& node,
                                        ReadSlice const& slice) noexcept
{
  if (slice.device_buffer == nullptr) {
    gpu.device_copy_range = {};
    gpu.needs_h2d         = false;
    return;
  }
  auto const dev_range  = slice.device_range.value_or(slice.range);
  auto const copy_begin = std::max(gpu.logical_range.offset, dev_range.offset);
  auto const copy_end   = std::min(gpu.logical_range.end(), dev_range.end());
  if (copy_end > copy_begin) {
    gpu.device_copy_range = ByteRange{copy_begin, copy_end - copy_begin};
    gpu.needs_h2d         = true;
    gpu.copy_device_id    = node.device_id();
    gpu.copy_stream       = node.stream();
  } else {
    gpu.device_copy_range = {};
    gpu.needs_h2d         = false;
  }
}

bool is_host_range_cuda_pinned(WorkerCudaContextCache& ctx_cache,
                               int device_id,
                               CUstream stream,
                               CUcontext legacy_ctx,
                               void const* ptr,
                               std::size_t size) noexcept
{
  if (ptr == nullptr || size == 0) { return false; }
  int const target_device = device_id >= 0 ? device_id : 0;
  auto const bind_res     = ctx_cache.bind_primary(target_device);
  if (bind_res.rc != CUDA_SUCCESS) { return false; }

  struct SlotPrimaryReleaseGuard {
    WorkerCudaContextCache& cache;
    CUcontext ctx;
    CUdevice dev;
    bool owned;
    ~SlotPrimaryReleaseGuard() noexcept
    {
      if (owned) { cache.release_slot_primary(ctx, dev); }
    }
  } const release_guard{ctx_cache, bind_res.ctx, bind_res.device, bind_res.slot_owned};

  kvikio::cudaAPI* cuda = nullptr;
  try {
    cuda = &kvikio::cudaAPI::instance();
  } catch (...) {
    return false;
  }

  bool require_portable = false;
  if (!is_default_cuda_stream(stream)) {
    if (cuda->StreamGetCtx == nullptr) { return false; }
    CUcontext stream_ctx = nullptr;
    if (cuda->StreamGetCtx(stream, &stream_ctx) != CUDA_SUCCESS) { return false; }
    require_portable = (stream_ctx != nullptr && stream_ctx != bind_res.ctx);
  } else if (legacy_ctx != nullptr && legacy_ctx != bind_res.ctx) {
    require_portable = true;
  }

  auto* const base        = static_cast<std::uint8_t*>(const_cast<void*>(ptr));
  unsigned int base_flags = 0;
  if (cuda->MemHostGetFlags(&base_flags, base) != CUDA_SUCCESS) { return false; }
  if (require_portable && (base_flags & CU_MEMHOSTREGISTER_PORTABLE) == 0U) { return false; }
  if (size == 1) { return true; }

  bool const expect_devicemap = (base_flags & CU_MEMHOSTREGISTER_DEVICEMAP) != 0U;
  CUdeviceptr base_dev_ptr{0};
  bool has_base_dev_ptr = false;
  if (cuda->MemHostGetDevicePointer(&base_dev_ptr, base, 0) == CUDA_SUCCESS) {
    has_base_dev_ptr = true;
    // O(1) fast path for single contiguous DEVICEMAP/UVA pinned allocations.
    CUdeviceptr alloc_base{0};
    std::size_t alloc_size{0};
    if (cuda->MemGetAddressRange(&alloc_base, &alloc_size, base_dev_ptr) == CUDA_SUCCESS &&
        base_dev_ptr >= alloc_base && base_dev_ptr - alloc_base <= alloc_size &&
        alloc_size - static_cast<std::size_t>(base_dev_ptr - alloc_base) >= size) {
      return true;
    }
  } else if (expect_devicemap) {
    return false;
  }

  // Fallback: verify every 4 KiB page (plus final byte) so interior pageable holes, mixed
  // DEVICEMAP flags, or stitched registrations with discontinuous device-pointer aliases are
  // caught and routed through pinned staging.
  auto const check_subpage = [&](std::size_t off) noexcept -> bool {
    unsigned int page_flags = 0;
    if (cuda->MemHostGetFlags(&page_flags, base + off) != CUDA_SUCCESS) { return false; }
    if (require_portable && (page_flags & CU_MEMHOSTREGISTER_PORTABLE) == 0U) { return false; }
    bool const page_devicemap = (page_flags & CU_MEMHOSTREGISTER_DEVICEMAP) != 0U;
    if (page_devicemap != expect_devicemap) { return false; }
    if (expect_devicemap || has_base_dev_ptr) {
      CUdeviceptr page_dev_ptr{0};
      if (cuda->MemHostGetDevicePointer(&page_dev_ptr, base + off, 0) != CUDA_SUCCESS) {
        return false;
      }
      if (page_dev_ptr < base_dev_ptr ||
          static_cast<std::size_t>(page_dev_ptr - base_dev_ptr) != off) {
        return false;
      }
    }
    return true;
  };

  constexpr std::size_t page_bytes = 4096;
  auto const first_next_page = page_bytes - (reinterpret_cast<std::uintptr_t>(base) % page_bytes);
  for (std::size_t off = first_next_page; off < size; off += page_bytes) {
    if (!check_subpage(off)) { return false; }
  }
  return check_subpage(size - 1U);
}

DualTargetPlanHint classify_dual_target_op(WorkerCudaContextCache& ctx_cache,
                                           RequestNode const& node,
                                           ReadSlice const& cur_slice) noexcept
{
  auto const dev_range = cur_slice.device_range.value_or(cur_slice.range);
  int const device_id  = node.device_id() >= 0 ? node.device_id() : 0;

  if (cur_slice.host_chunks.empty()) {
    assert(cur_slice.host_buffer != nullptr);
    auto const cur_off = cur_slice.range.offset + node.byte_cursor;
    if (cur_off >= dev_range.end()) { return {}; }
    // A contiguous slice has no chunk index. Once its device intersection has required
    // staging, keep that conservative decision until finish_current_slice() resets the cursor.
    // Otherwise one pageable tail page causes a full page walk per staging block.
    if (node.chunk_cursor != 0) {
      return {true, dev_range.end() - cur_off, std::numeric_limits<std::size_t>::max()};
    }
    auto const check_off           = std::max(cur_off, dev_range.offset);
    auto const check_len           = dev_range.end() - check_off;
    auto const* const dev_host_ptr = static_cast<std::uint8_t const*>(cur_slice.host_buffer) +
                                     (check_off - cur_slice.range.offset);
    if (is_host_range_cuda_pinned(
          ctx_cache, device_id, node.stream(), node.legacy_ctx(), dev_host_ptr, check_len)) {
      return {};
    }
    if (cur_off < dev_range.offset) {
      return {false, dev_range.offset - cur_off, std::numeric_limits<std::size_t>::max()};
    }
    return {true, dev_range.end() - cur_off, std::numeric_limits<std::size_t>::max()};
  }

  if (node.byte_cursor != 0) {
    return {true, std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()};
  }

  auto const first_idx           = node.chunk_cursor;
  auto const& first              = cur_slice.host_chunks[first_idx];
  auto const chunk_needs_staging = [&](HostChunk const& chunk) noexcept -> bool {
    auto const isect_begin = std::max(chunk.range.offset, dev_range.offset);
    auto const isect_end   = std::min(chunk.range.end(), dev_range.end());
    if (isect_end <= isect_begin) { return false; }
    auto const* const ptr =
      static_cast<std::uint8_t const*>(chunk.data) + (isect_begin - chunk.range.offset);
    return !is_host_range_cuda_pinned(
      ctx_cache, device_id, node.stream(), node.legacy_ctx(), ptr, isect_end - isect_begin);
  };

  if (chunk_needs_staging(first)) {
    return {true, std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()};
  }

  // First chunk is disjoint or pinned: stop `plan_next_op_into` right before any contiguous
  // pageable chunk that intersects `device_range` so it is never pulled into unstaged H2D.
  std::size_t run_end  = first.range.end();
  std::size_t run_size = first.range.size;
  for (std::size_t i = first_idx + 1;
       i < cur_slice.host_chunks.size() && (i - first_idx) < wide_iovec_capacity;
       ++i) {
    auto const& chunk = cur_slice.host_chunks[i];
    if (chunk.range.offset != run_end) { break; }
    if (chunk.range.size > max_dynamic_io_size - std::min(max_dynamic_io_size, run_size)) { break; }
    if (chunk_needs_staging(chunk)) { return {false, std::numeric_limits<std::size_t>::max(), i}; }
    run_end = chunk.range.end();
    run_size += chunk.range.size;
  }
  return {};
}

PlanStep plan_staged_device_op(RequestNode& node,
                               IoUringOp& op,
                               GpuSlotState& gpu,
                               StagingPoolView& staging,
                               std::size_t backlog)
{
  assert(!node.empty());
  assert(staging.free_blocks != nullptr && !staging.free_blocks->empty() &&
         staging.block_bytes != 0);

  auto const* const file_ptr = dynamic_cast<LocalFile const*>(node.object());
  if (file_ptr == nullptr) {
    throw std::invalid_argument("io_uring reactor: request holds a foreign object");
  }
  auto const slice_index = node.slice_index;
  auto const& slice      = node.slices()[slice_index];
  auto const remaining   = slice.range.size - node.byte_cursor;
  auto const logical_off = slice.range.offset + node.byte_cursor;
  assert(remaining > 0 && logical_off + remaining <= file_ptr->size());

  auto const logical_bytes = plan_staged_range_into_slot(
    node, *file_ptr, slice, slice_index, logical_off, remaining, op, gpu, staging, backlog);

  gpu.staged_chunk_byte_offset = 0;
  gpu.has_host_target          = false;
  gpu.staged_dual_target       = false;
  gpu.staged_subchunk          = false;
  configure_slot_device_intersection(gpu, node, slice);

  node.byte_cursor += logical_bytes;
  node.consume_bytes(logical_bytes);
  bool const finished_slice = node.byte_cursor >= slice.range.size;
  if (finished_slice) { node.finish_current_slice(); }
  return {logical_bytes, finished_slice};
}

PlanStep plan_staged_dual_target_op(RequestNode& node,
                                    IoUringOp& op,
                                    GpuSlotState& gpu,
                                    StagingPoolView& staging,
                                    std::size_t backlog,
                                    std::size_t max_bytes)
{
  assert(!node.empty());
  assert(staging.free_blocks != nullptr && !staging.free_blocks->empty() &&
         staging.block_bytes != 0);

  auto const* const file_ptr = dynamic_cast<LocalFile const*>(node.object());
  if (file_ptr == nullptr) {
    throw std::invalid_argument("io_uring reactor: request holds a foreign object");
  }
  auto const slice_index = node.slice_index;
  auto const& slice      = node.slices()[slice_index];

  auto const finish_dual_meta = [&]() noexcept {
    configure_slot_device_intersection(gpu, node, slice);
    gpu.has_host_target    = true;
    gpu.staged_dual_target = true;
  };

  if (slice.host_chunks.empty()) {
    auto const remaining     = std::min(slice.range.size - node.byte_cursor, max_bytes);
    auto const logical_off   = slice.range.offset + node.byte_cursor;
    auto const logical_bytes = plan_staged_range_into_slot(
      node, *file_ptr, slice, slice_index, logical_off, remaining, op, gpu, staging, backlog);
    gpu.staged_chunk_byte_offset = 0;
    gpu.staged_subchunk          = false;
    finish_dual_meta();

    node.chunk_cursor = 1;  // Contiguous staged continuation, never a scatter index.
    node.byte_cursor += logical_bytes;
    node.consume_bytes(logical_bytes);
    bool const finished_slice = node.byte_cursor >= slice.range.size;
    if (finished_slice) { node.finish_current_slice(); }
    return {logical_bytes, finished_slice};
  }

  auto const usable_blocks = std::min(staging.free_blocks->size(), staging.slot_iov_capacity);
  auto const block_bytes   = staging.block_bytes;
  auto const target =
    std::min(dynamic_io_target(backlog, usable_blocks, block_bytes), usable_blocks * block_bytes);

  auto const first_chunk_idx = node.chunk_cursor;
  auto const& first_chunk    = slice.host_chunks[first_chunk_idx];
  auto const chunk_rem       = first_chunk.range.size - node.byte_cursor;

  if (node.byte_cursor != 0 || chunk_rem > target) {
    auto const chunk_off     = node.byte_cursor;
    auto const logical_off   = first_chunk.range.offset + chunk_off;
    auto const logical_bytes = plan_staged_range_into_slot(
      node, *file_ptr, slice, slice_index, logical_off, chunk_rem, op, gpu, staging, backlog);
    op.chunks                    = ChunkRange{first_chunk_idx, 1};
    gpu.staged_chunk_byte_offset = chunk_off;
    gpu.staged_subchunk          = true;
    finish_dual_meta();

    node.byte_cursor += logical_bytes;
    node.consume_bytes(logical_bytes);
    bool finished_slice = false;
    if (node.byte_cursor >= first_chunk.range.size) {
      node.byte_cursor = 0;
      ++node.chunk_cursor;
      if (node.chunk_cursor >= slice.host_chunks.size()) {
        node.finish_current_slice();
        finished_slice = true;
      }
    }
    return {logical_bytes, finished_slice};
  }

  std::size_t group_bytes = first_chunk.range.size;
  std::size_t group_count = 1;
  std::size_t next_off    = first_chunk.range.end();
  while (first_chunk_idx + group_count < slice.host_chunks.size() &&
         group_count < wide_iovec_capacity) {
    auto const& next_chunk = slice.host_chunks[first_chunk_idx + group_count];
    if (next_chunk.range.offset != next_off) { break; }
    if (next_chunk.range.size > target - std::min(target, group_bytes)) { break; }
    group_bytes += next_chunk.range.size;
    next_off = next_chunk.range.end();
    ++group_count;
  }

  auto const logical_bytes = plan_staged_range_into_slot(node,
                                                         *file_ptr,
                                                         slice,
                                                         slice_index,
                                                         first_chunk.range.offset,
                                                         group_bytes,
                                                         op,
                                                         gpu,
                                                         staging,
                                                         backlog,
                                                         /*shrink_for_direct_alignment=*/false);
  assert(logical_bytes == group_bytes);
  op.chunks                    = ChunkRange{first_chunk_idx, group_count};
  gpu.staged_chunk_byte_offset = 0;
  gpu.staged_subchunk          = false;
  finish_dual_meta();

  node.chunk_cursor += group_count;
  node.consume_bytes(logical_bytes);
  bool const finished_slice = node.chunk_cursor >= slice.host_chunks.size();
  if (finished_slice) { node.finish_current_slice(); }
  return {logical_bytes, finished_slice};
}

void copy_staged_to_host(IoUringOp const& op,
                         GpuSlotState const& gpu,
                         std::size_t avail_logical) noexcept
{
  assert(gpu.staged_dual_target && gpu.has_host_target && op.slice != nullptr);
  if (avail_logical == 0) { return; }
  auto const& slice        = *op.slice;
  auto const head_pad      = gpu.logical_range.offset - op.io_range.offset;
  auto const iovs          = op.iovecs.span();
  auto const clamped_avail = std::min(avail_logical, gpu.logical_range.size);

  if (slice.host_chunks.empty()) {
    assert(slice.host_buffer != nullptr);
    auto* const dst = static_cast<std::uint8_t*>(slice.host_buffer) +
                      (gpu.logical_range.offset - slice.range.offset);
    copy_from_iovecs(iovs, head_pad, dst, clamped_avail);
    return;
  }

  if (gpu.staged_subchunk) {
    auto const& chunk = slice.host_chunks[op.chunks.begin];
    auto* const dst   = static_cast<std::uint8_t*>(chunk.data) + gpu.staged_chunk_byte_offset;
    copy_from_iovecs(iovs, head_pad, dst, clamped_avail);
    return;
  }

  std::size_t copied = 0;
  for (std::size_t offset = 0; offset < op.chunks.count; ++offset) {
    auto const& chunk = slice.host_chunks[op.chunks.begin + offset];
    if (copied + chunk.range.size > clamped_avail) { break; }
    copy_from_iovecs(iovs, head_pad + copied, chunk.data, chunk.range.size);
    copied += chunk.range.size;
  }
}

void build_h2d_segments(IoUringOp const& op,
                        GpuSlotState const& gpu,
                        std::vector<void*>& dsts,
                        std::vector<void const*>& srcs,
                        std::vector<std::size_t>& sizes) noexcept
{
  assert(op.slice != nullptr && op.slice->device_buffer != nullptr);
  auto const& slice            = *op.slice;
  auto const effective_dev_rng = slice.device_range.value_or(slice.range);
  auto* const dev_base         = static_cast<std::uint8_t*>(slice.device_buffer);

  dsts.clear();
  srcs.clear();
  sizes.clear();

  assert(gpu.device_copy_range.offset >= op.io_range.offset);
  assert(gpu.device_copy_range.offset >= effective_dev_rng.offset);
  std::size_t skip      = gpu.device_copy_range.offset - op.io_range.offset;
  std::size_t remaining = gpu.device_copy_range.size;
  std::size_t dst_off   = gpu.device_copy_range.offset - effective_dev_rng.offset;

  for (auto const& iov : op.iovecs.span()) {
    if (remaining == 0) { break; }
    if (skip >= iov.iov_len) {
      skip -= iov.iov_len;
      continue;
    }
    auto const avail = iov.iov_len - skip;
    auto const take  = std::min(avail, remaining);
    dsts.push_back(dev_base + dst_off);
    srcs.push_back(static_cast<std::uint8_t const*>(iov.iov_base) + skip);
    sizes.push_back(take);
    dst_off += take;
    remaining -= take;
    skip = 0;
  }
  assert(remaining == 0 && !dsts.empty());
}

}  // namespace kvikio::experimental::detail
