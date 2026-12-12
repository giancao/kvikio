/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/io_uring/io_uring_planner.hpp"

#include <sys/uio.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "experimental/local_file.hpp"

namespace kvikio::experimental::detail {

PlanStep plan_next_op_into(RequestNode& node,
                           IoUringOp& out,
                           bool use_direct_io,
                           std::size_t backlog_bytes)
{
  assert(!node.empty());
  auto const* const file = dynamic_cast<LocalFile const*>(node.object);
  if (file == nullptr) {
    throw std::invalid_argument("io_uring reactor: request holds a foreign object");
  }

  auto const idx    = node.slice_index;
  auto const& slice = node.slices[idx];
  if (slice.range.empty()) { throw std::invalid_argument("io_uring reactor: zero-sized slice"); }

  out.clear();
  bool const direct_fd = direct_io_available(use_direct_io, file->direct_io_fd());

  if (slice.host_chunks.empty()) {
    auto* const base = static_cast<std::uint8_t*>(slice.host_buffer);
    if (base == nullptr) { throw std::invalid_argument("io_uring reactor: host buffer is null"); }

    auto const end_byte  = slice.range.size;
    auto const remaining = end_byte - node.byte_cursor;
    auto const bytes     = std::min(max_read_sqe_bytes, remaining);
    ByteRange const physical{slice.range.offset + node.byte_cursor, bytes};
    iovec const buffer{base + node.byte_cursor, bytes};
    bool const direct =
      direct_fd &&
      is_direct_io_compatible(physical, std::span<iovec const>{&buffer, 1}, file->alignment());

    out.coordinator   = node.owner;
    out.file          = file;
    out.observer      = node.observer;
    out.slice         = &slice;
    out.slice_index   = idx;
    out.io_range      = physical;
    out.fd            = direct ? file->direct_io_fd() : file->buffered_fd();
    out.file_size     = file->size();
    out.use_direct_io = direct;
    out.iovecs.push_back(buffer);

    node.byte_cursor += bytes;
    node.consume_bytes(bytes);
    bool const finished_slice = node.byte_cursor >= end_byte;
    if (finished_slice) { node.finish_current_slice(); }
    return PlanStep{bytes, finished_slice};
  }

  auto const target     = std::clamp(backlog_bytes, min_dynamic_io_size, max_dynamic_io_size);
  auto const max_iovecs = static_cast<std::size_t>(IOV_MAX);

  std::size_t cursor      = node.chunk_cursor;
  std::size_t current_end = 0;
  bool current_direct     = false;

  while (cursor < slice.host_chunks.size()) {
    auto const& chunk = slice.host_chunks[cursor];
    if (chunk.data == nullptr) {
      throw std::invalid_argument("io_uring reactor: host chunk is null");
    }
    auto const bytes = chunk.range.size;
    if (bytes == 0) { throw std::invalid_argument("io_uring reactor: empty host chunk"); }
    iovec const iov{chunk.data, bytes};
    // Break runs when direct-I/O eligibility flips so an unaligned EOF tail chunk does not force
    // preceding aligned chunks onto the page cache.
    bool const chunk_direct =
      direct_fd &&
      is_direct_io_compatible(chunk.range, std::span<iovec const>{&iov, 1}, file->alignment());

    if (!out.iovecs.empty()) {
      bool const contiguous  = current_end == chunk.range.offset;
      bool const fits_bytes  = bytes <= target - std::min(target, out.io_range.size);
      bool const fits_iovecs = out.iovecs.size() < max_iovecs;
      bool const same_direct = current_direct == chunk_direct;
      if (!contiguous || !fits_bytes || !fits_iovecs || !same_direct) { break; }
    } else {
      out.io_range   = ByteRange{chunk.range.offset, 0};
      current_end    = chunk.range.offset;
      current_direct = chunk_direct;
    }

    out.iovecs.push_back(iov);
    out.chunks.push_back(static_cast<std::uint32_t>(cursor));
    out.io_range.size += bytes;
    current_end += bytes;
    ++cursor;
  }

  if (out.iovecs.empty()) {
    throw std::logic_error("io_uring reactor: slice produced no physical operations");
  }

  bool const direct =
    direct_fd && is_direct_io_compatible(out.io_range, out.iovecs.span(), file->alignment());
  out.coordinator   = node.owner;
  out.file          = file;
  out.observer      = node.observer;
  out.slice         = &slice;
  out.slice_index   = idx;
  out.fd            = direct ? file->direct_io_fd() : file->buffered_fd();
  out.file_size     = file->size();
  out.use_direct_io = direct;

  node.chunk_cursor = cursor;
  node.consume_bytes(out.io_range.size);
  bool const finished_slice = cursor >= slice.host_chunks.size();
  if (finished_slice) { node.finish_current_slice(); }
  return PlanStep{out.io_range.size, finished_slice};
}

}  // namespace kvikio::experimental::detail
