/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_types.hpp>

namespace kvikio::experimental::detail {

class ObjectImpl;
class RequestCore;

/// Maximum number of reactors a single request fans out to on local io_uring.
inline constexpr std::size_t max_dispatch_fanout = 2;

/// Maximum contiguous bytes covered by one physical read op before splitting (io_uring SQE len is
/// 32-bit; shared by request preparation and planner so multi-op chunk tracking stays in sync).
inline constexpr std::size_t max_contiguous_read_op_bytes = std::size_t{1} << 30;

using ErrorType = std::variant<std::exception_ptr, std::error_code>;

[[nodiscard]] inline std::error_code canceled_error() noexcept
{
  return std::make_error_code(std::errc::operation_canceled);
}

/// Contiguous index range `[begin, begin + count)` into `ReadSlice::host_chunks`.
struct ChunkRange {
  std::size_t begin{0};
  std::size_t count{0};

  [[nodiscard]] constexpr bool empty() const noexcept { return count == 0; }
};

/// Build the `MemoryKind::DEVICE` `ReadyChunk` record for @p slice at @p slice_index.
[[nodiscard]] inline ReadyChunk make_device_ready_chunk(std::size_t slice_index,
                                                        ReadSlice const& slice) noexcept
{
  return ReadyChunk{slice_index,
                    slice.id,
                    slice.device_range.value_or(slice.range),
                    MemoryKind::DEVICE,
                    slice.device_buffer};
}

/// Callback invoked on the worker thread before settling a physical operation's credit.
class SliceObserver {
 public:
  virtual void on_slice_progress(std::size_t slice_index,
                                 ReadSlice const& slice,
                                 ByteRange done,
                                 ChunkRange chunks,
                                 bool success) noexcept = 0;

  /// Emit a pre-assembled non-empty batch of `HOST` and/or `DEVICE` ready chunks in one callback.
  virtual void on_ready_batch(std::span<ReadyChunk const> batch) noexcept { (void)batch; }

 protected:
  SliceObserver()  = default;
  ~SliceObserver() = default;
};

/// Sentinel `chunk_key` for contiguous dual-target `host_buffer` split-host progress (distinct
/// from any valid index into `ReadSlice::host_chunks`).
inline constexpr std::size_t contiguous_host_chunk_key = std::numeric_limits<std::size_t>::max();

/// Discriminator for overflow entries stored in a worker's `SliceDeviceStatePool`.
enum class SliceProgressKind : std::uint8_t {
  DEVICE     = 0,
  SPLIT_HOST = 1,
};

/// Non-atomic per-`(request, slice_index[, chunk_key])` overflow entry on a single reactor worker.
/// Tracks either `DEVICE` H2D completion (`kind == DEVICE`) or split-`HOST` completion
/// (`kind == SPLIT_HOST`, for contiguous dual-target slices and staged pageable sub-chunks).
struct SliceDeviceState {
  std::size_t slice_index{0};
  std::size_t chunk_key{0};
  /// Bytes copied/delivered when `!suppressed`, or total settled (completed + failed) bytes once
  /// suppressed so the entry releases cleanly as soon as all expected bytes resolve.
  std::size_t settled_bytes{0};
  SliceProgressKind kind{SliceProgressKind::DEVICE};
  bool suppressed{false};
  bool in_use{false};
};

/// Intrusive node for worker-owned overflow `SliceDeviceState` pools.
struct SliceDevicePoolNode {
  SliceDeviceState state{};
  SliceDevicePoolNode* next{nullptr};
};

/// Single-threaded, pre-allocated free-list pool of `SliceDevicePoolNode`s owned by one worker.
class SliceDeviceStatePool {
 public:
  explicit SliceDeviceStatePool(std::size_t capacity) : _storage(capacity)
  {
    for (std::size_t i = capacity; i > 0; --i) {
      auto& node = _storage[i - 1];
      node.next  = _free_head;
      _free_head = &node;
    }
    _free_count = capacity;
  }

  SliceDeviceStatePool(SliceDeviceStatePool const&)            = delete;
  SliceDeviceStatePool& operator=(SliceDeviceStatePool const&) = delete;

  [[nodiscard]] SliceDevicePoolNode* acquire() noexcept
  {
    if (_free_head == nullptr) { return nullptr; }
    auto* const node = _free_head;
    _free_head       = node->next;
    node->next       = nullptr;
    node->state      = SliceDeviceState{};
    --_free_count;
    return node;
  }

  void release(SliceDevicePoolNode* node) noexcept
  {
    assert(node != nullptr);
    node->state = SliceDeviceState{};
    node->next  = _free_head;
    _free_head  = node;
    ++_free_count;
  }

  [[nodiscard]] std::size_t capacity() const noexcept { return _storage.size(); }
  [[nodiscard]] std::size_t free_count() const noexcept { return _free_count; }

 private:
  std::vector<SliceDevicePoolNode> _storage;
  SliceDevicePoolNode* _free_head{nullptr};
  std::size_t _free_count{0};
};

/// Non-atomic per-`RequestNode` tracker isolating `DEVICE` and split-`HOST` completion across
/// concurrently in-flight slices and sub-chunks of the same node.
///
/// Holds one inline slice slot storing both `DEVICE` progress and up to one split-`HOST` entry for
/// the same `slice_index`, plus an optional worker-owned `SliceDeviceStatePool` overflow chain.
/// A parked node (zero live `IoSlot`s) can have at most one partially expanded slice and sub-chunk,
/// so both its `DEVICE` and split-`HOST` progress stay inline with zero pool consumption and zero
/// hot-path heap allocations regardless of how many requests are parked.
class SliceDeviceTracker {
 public:
  SliceDeviceTracker() noexcept = default;
  ~SliceDeviceTracker() noexcept
  {
    assert(_overflow_head == nullptr &&
           "overflow SliceDeviceState nodes must be returned to their worker pool before teardown");
  }

  SliceDeviceTracker(SliceDeviceTracker const&)            = delete;
  SliceDeviceTracker& operator=(SliceDeviceTracker const&) = delete;

  void reset() noexcept
  {
    assert(_overflow_head == nullptr);
    clear_inline();
  }

  /// Record @p copied_bytes of completed H2D copy for @p slice_index out of @p expected_bytes.
  /// Returns `true` once when all @p expected_bytes have been copied and the slice was neither
  /// already notified nor suppressed, releasing the entry once all bytes of `device_range` settle.
  [[nodiscard]] bool record_device_bytes_copied(std::size_t slice_index,
                                                std::size_t expected_bytes,
                                                std::size_t copied_bytes,
                                                SliceDeviceStatePool* pool = nullptr) noexcept
  {
    if (expected_bytes == 0 || copied_bytes == 0) { return false; }

    if (_inline_device_in_use && _inline_slice_index == slice_index) {
      auto const rem = expected_bytes - std::min(expected_bytes, _inline_settled_device_bytes);
      _inline_settled_device_bytes += std::min(copied_bytes, rem);
      bool const done   = _inline_settled_device_bytes >= expected_bytes;
      bool const notify = done && !_inline_device_suppressed;
      if (done) { release_inline_device(pool); }
      return notify;
    }

    if (auto* const entry = find_overflow(SliceProgressKind::DEVICE, slice_index, 0)) {
      auto const rem = expected_bytes - std::min(expected_bytes, entry->settled_bytes);
      entry->settled_bytes += std::min(copied_bytes, rem);
      bool const done   = entry->settled_bytes >= expected_bytes;
      bool const notify = done && !entry->suppressed;
      if (done) { release_overflow(SliceProgressKind::DEVICE, slice_index, 0, pool); }
      return notify;
    }

    if (copied_bytes >= expected_bytes) {
      assert(copied_bytes == expected_bytes);
      return true;
    }

    if (!inline_occupied() || (_inline_slice_index == slice_index && !_inline_device_in_use)) {
      if (!inline_occupied()) { _inline_slice_index = slice_index; }
      _inline_settled_device_bytes = copied_bytes;
      _inline_device_in_use        = true;
      _inline_device_suppressed    = false;
      return false;
    }

    auto* const entry = allocate_overflow(SliceProgressKind::DEVICE, slice_index, 0, pool);
    if (entry == nullptr) {
      assert(false && "SliceDeviceStatePool exhausted");
      return false;
    }
    entry->settled_bytes = copied_bytes;
    return false;
  }

  /// Suppress future `DEVICE` notification for @p slice_index without affecting any prior
  /// delivery. When @p expected_bytes and @p failed_bytes are provided, releases the entry as soon
  /// as all bytes of `device_range` have resolved across completed and failed physical ops.
  void suppress_device_slice(std::size_t slice_index,
                             std::size_t expected_bytes = 0,
                             std::size_t failed_bytes   = 0,
                             SliceDeviceStatePool* pool = nullptr) noexcept
  {
    if (_inline_device_in_use && _inline_slice_index == slice_index) {
      _inline_device_suppressed = true;
      if (expected_bytes != 0 && failed_bytes != 0) {
        auto const rem = expected_bytes - std::min(expected_bytes, _inline_settled_device_bytes);
        _inline_settled_device_bytes += std::min(failed_bytes, rem);
        if (_inline_settled_device_bytes >= expected_bytes) { release_inline_device(pool); }
      }
      return;
    }

    if (auto* const entry = find_overflow(SliceProgressKind::DEVICE, slice_index, 0)) {
      entry->suppressed = true;
      if (expected_bytes != 0 && failed_bytes != 0) {
        auto const rem = expected_bytes - std::min(expected_bytes, entry->settled_bytes);
        entry->settled_bytes += std::min(failed_bytes, rem);
        if (entry->settled_bytes >= expected_bytes) {
          release_overflow(SliceProgressKind::DEVICE, slice_index, 0, pool);
        }
      }
      return;
    }

    if (expected_bytes != 0 && failed_bytes >= expected_bytes) { return; }

    if (!inline_occupied() || (_inline_slice_index == slice_index && !_inline_device_in_use)) {
      if (!inline_occupied()) { _inline_slice_index = slice_index; }
      _inline_settled_device_bytes =
        (expected_bytes != 0) ? std::min(failed_bytes, expected_bytes) : 0;
      _inline_device_in_use     = true;
      _inline_device_suppressed = true;
      return;
    }

    auto* const entry = allocate_overflow(SliceProgressKind::DEVICE, slice_index, 0, pool);
    if (entry == nullptr) {
      assert(false && "SliceDeviceStatePool exhausted");
      return;
    }
    entry->suppressed    = true;
    entry->settled_bytes = (expected_bytes != 0) ? std::min(failed_bytes, expected_bytes) : 0;
  }

  /// Record @p delivered_bytes of completed split-`HOST` delivery for `(slice_index, chunk_key)`
  /// out of @p expected_bytes. Returns `true` once when all @p expected_bytes have resolved without
  /// suppression, releasing the entry immediately.
  [[nodiscard]] bool record_split_host_bytes(std::size_t slice_index,
                                             std::size_t chunk_key,
                                             std::size_t expected_bytes,
                                             std::size_t delivered_bytes,
                                             SliceDeviceStatePool* pool = nullptr) noexcept
  {
    if (expected_bytes == 0 || delivered_bytes == 0) { return false; }

    if (_inline_host_in_use && _inline_slice_index == slice_index &&
        _inline_host_chunk_key == chunk_key) {
      auto const rem = expected_bytes - std::min(expected_bytes, _inline_settled_host_bytes);
      _inline_settled_host_bytes += std::min(delivered_bytes, rem);
      bool const done   = _inline_settled_host_bytes >= expected_bytes;
      bool const notify = done && !_inline_host_suppressed;
      if (done) { release_inline_host(pool); }
      return notify;
    }

    if (auto* const entry = find_overflow(SliceProgressKind::SPLIT_HOST, slice_index, chunk_key)) {
      auto const rem = expected_bytes - std::min(expected_bytes, entry->settled_bytes);
      entry->settled_bytes += std::min(delivered_bytes, rem);
      bool const done   = entry->settled_bytes >= expected_bytes;
      bool const notify = done && !entry->suppressed;
      if (done) { release_overflow(SliceProgressKind::SPLIT_HOST, slice_index, chunk_key, pool); }
      return notify;
    }

    if (delivered_bytes >= expected_bytes) {
      assert(delivered_bytes == expected_bytes);
      return true;
    }

    if (!inline_occupied() || (_inline_slice_index == slice_index && !_inline_host_in_use)) {
      if (!inline_occupied()) { _inline_slice_index = slice_index; }
      _inline_host_chunk_key     = chunk_key;
      _inline_settled_host_bytes = delivered_bytes;
      _inline_host_in_use        = true;
      _inline_host_suppressed    = false;
      return false;
    }

    auto* const entry =
      allocate_overflow(SliceProgressKind::SPLIT_HOST, slice_index, chunk_key, pool);
    if (entry == nullptr) {
      assert(false && "SliceDeviceStatePool exhausted");
      return false;
    }
    entry->settled_bytes = delivered_bytes;
    return false;
  }

  /// Suppress future split-`HOST` notification for `(slice_index, chunk_key)`. When
  /// @p expected_bytes and @p failed_bytes are provided, releases the entry as soon as all bytes
  /// have resolved across completed and failed physical ops.
  void suppress_split_host(std::size_t slice_index,
                           std::size_t chunk_key,
                           std::size_t expected_bytes = 0,
                           std::size_t failed_bytes   = 0,
                           SliceDeviceStatePool* pool = nullptr) noexcept
  {
    if (_inline_host_in_use && _inline_slice_index == slice_index &&
        _inline_host_chunk_key == chunk_key) {
      _inline_host_suppressed = true;
      if (expected_bytes != 0 && failed_bytes != 0) {
        auto const rem = expected_bytes - std::min(expected_bytes, _inline_settled_host_bytes);
        _inline_settled_host_bytes += std::min(failed_bytes, rem);
        if (_inline_settled_host_bytes >= expected_bytes) { release_inline_host(pool); }
      }
      return;
    }

    if (auto* const entry = find_overflow(SliceProgressKind::SPLIT_HOST, slice_index, chunk_key)) {
      entry->suppressed = true;
      if (expected_bytes != 0 && failed_bytes != 0) {
        auto const rem = expected_bytes - std::min(expected_bytes, entry->settled_bytes);
        entry->settled_bytes += std::min(failed_bytes, rem);
        if (entry->settled_bytes >= expected_bytes) {
          release_overflow(SliceProgressKind::SPLIT_HOST, slice_index, chunk_key, pool);
        }
      }
      return;
    }

    if (expected_bytes != 0 && failed_bytes >= expected_bytes) { return; }

    if (!inline_occupied() || (_inline_slice_index == slice_index && !_inline_host_in_use)) {
      if (!inline_occupied()) { _inline_slice_index = slice_index; }
      _inline_host_chunk_key = chunk_key;
      _inline_settled_host_bytes =
        (expected_bytes != 0) ? std::min(failed_bytes, expected_bytes) : 0;
      _inline_host_in_use     = true;
      _inline_host_suppressed = true;
      return;
    }

    auto* const entry =
      allocate_overflow(SliceProgressKind::SPLIT_HOST, slice_index, chunk_key, pool);
    if (entry == nullptr) {
      assert(false && "SliceDeviceStatePool exhausted");
      return;
    }
    entry->suppressed    = true;
    entry->settled_bytes = (expected_bytes != 0) ? std::min(failed_bytes, expected_bytes) : 0;
  }

  /// Return all active inline and overflow entries to idle / @p pool.
  void release_all(SliceDeviceStatePool* pool = nullptr) noexcept
  {
    clear_inline();
    while (_overflow_head != nullptr) {
      auto* const node = _overflow_head;
      _overflow_head   = node->next;
      node->next       = nullptr;
      assert(pool != nullptr);
      if (pool != nullptr) { pool->release(node); }
    }
  }

  [[nodiscard]] std::size_t active_count() const noexcept
  {
    std::size_t count = (_inline_device_in_use ? 1U : 0U) + (_inline_host_in_use ? 1U : 0U);
    for (auto const* curr = _overflow_head; curr != nullptr; curr = curr->next) {
      ++count;
    }
    return count;
  }

 private:
  void clear_inline() noexcept
  {
    _inline_slice_index          = 0;
    _inline_settled_device_bytes = 0;
    _inline_host_chunk_key       = 0;
    _inline_settled_host_bytes   = 0;
    _inline_device_in_use        = false;
    _inline_device_suppressed    = false;
    _inline_host_in_use          = false;
    _inline_host_suppressed      = false;
  }

  [[nodiscard]] bool inline_occupied() const noexcept
  {
    return _inline_device_in_use || _inline_host_in_use;
  }

  void unlink_overflow(SliceDevicePoolNode* prev, SliceDevicePoolNode* curr) noexcept
  {
    if (prev != nullptr) {
      prev->next = curr->next;
    } else {
      _overflow_head = curr->next;
    }
    curr->next = nullptr;
  }

  [[nodiscard]] SliceDeviceState* find_overflow(SliceProgressKind kind,
                                                std::size_t slice_index,
                                                std::size_t chunk_key) noexcept
  {
    for (auto* curr = _overflow_head; curr != nullptr; curr = curr->next) {
      if (curr->state.kind == kind && curr->state.slice_index == slice_index &&
          (kind == SliceProgressKind::DEVICE || curr->state.chunk_key == chunk_key)) {
        return &curr->state;
      }
    }
    return nullptr;
  }

  [[nodiscard]] SliceDeviceState* allocate_overflow(SliceProgressKind kind,
                                                    std::size_t slice_index,
                                                    std::size_t chunk_key,
                                                    SliceDeviceStatePool* pool) noexcept
  {
    if (pool == nullptr) { return nullptr; }
    auto* const node = pool->acquire();
    if (node == nullptr) { return nullptr; }
    node->state.slice_index = slice_index;
    node->state.chunk_key   = chunk_key;
    node->state.kind        = kind;
    node->state.in_use      = true;
    node->next              = _overflow_head;
    _overflow_head          = node;
    return &node->state;
  }

  void release_overflow(SliceProgressKind kind,
                        std::size_t slice_index,
                        std::size_t chunk_key,
                        SliceDeviceStatePool* pool) noexcept
  {
    SliceDevicePoolNode* prev = nullptr;
    for (auto* curr = _overflow_head; curr != nullptr; prev = curr, curr = curr->next) {
      if (curr->state.kind == kind && curr->state.slice_index == slice_index &&
          (kind == SliceProgressKind::DEVICE || curr->state.chunk_key == chunk_key)) {
        unlink_overflow(prev, curr);
        assert(pool != nullptr);
        if (pool != nullptr) { pool->release(curr); }
        return;
      }
    }
  }

  void release_inline_device(SliceDeviceStatePool* pool) noexcept
  {
    _inline_settled_device_bytes = 0;
    _inline_device_in_use        = false;
    _inline_device_suppressed    = false;
    if (!_inline_host_in_use) { promote_overflow_to_inline(pool); }
  }

  void release_inline_host(SliceDeviceStatePool* pool) noexcept
  {
    _inline_host_chunk_key     = 0;
    _inline_settled_host_bytes = 0;
    _inline_host_in_use        = false;
    _inline_host_suppressed    = false;
    if (!_inline_device_in_use) {
      promote_overflow_to_inline(pool);
      return;
    }
    // `_inline` stays bound to `_inline_slice_index` for its active `DEVICE` entry; promote any
    // overflow `SPLIT_HOST` entry for the same slice into the freed inline host slot so a parked
    // node holds zero pool nodes.
    SliceDevicePoolNode* prev = nullptr;
    for (auto* curr = _overflow_head; curr != nullptr; prev = curr, curr = curr->next) {
      if (curr->state.kind == SliceProgressKind::SPLIT_HOST &&
          curr->state.slice_index == _inline_slice_index) {
        unlink_overflow(prev, curr);
        _inline_host_chunk_key     = curr->state.chunk_key;
        _inline_settled_host_bytes = curr->state.settled_bytes;
        _inline_host_in_use        = true;
        _inline_host_suppressed    = curr->state.suppressed;
        assert(pool != nullptr);
        if (pool != nullptr) { pool->release(curr); }
        return;
      }
    }
  }

  void promote_overflow_to_inline(SliceDeviceStatePool* pool) noexcept
  {
    if (_overflow_head == nullptr) {
      clear_inline();
      return;
    }
    std::size_t const target_slice = _overflow_head->state.slice_index;
    clear_inline();
    _inline_slice_index = target_slice;

    // Promote up to one DEVICE entry and up to one SPLIT_HOST entry for `target_slice` so
    // `_overflow_head != nullptr` only while additional live slices or sub-chunks exist.
    SliceDevicePoolNode* prev = nullptr;
    SliceDevicePoolNode* curr = _overflow_head;
    while (curr != nullptr && (!_inline_device_in_use || !_inline_host_in_use)) {
      auto* const next = curr->next;
      if (curr->state.slice_index == target_slice &&
          curr->state.kind == SliceProgressKind::DEVICE && !_inline_device_in_use) {
        unlink_overflow(prev, curr);
        _inline_settled_device_bytes = curr->state.settled_bytes;
        _inline_device_in_use        = true;
        _inline_device_suppressed    = curr->state.suppressed;
        assert(pool != nullptr);
        if (pool != nullptr) { pool->release(curr); }
        curr = next;
        continue;
      }
      if (curr->state.slice_index == target_slice &&
          curr->state.kind == SliceProgressKind::SPLIT_HOST && !_inline_host_in_use) {
        unlink_overflow(prev, curr);
        _inline_host_chunk_key     = curr->state.chunk_key;
        _inline_settled_host_bytes = curr->state.settled_bytes;
        _inline_host_in_use        = true;
        _inline_host_suppressed    = curr->state.suppressed;
        assert(pool != nullptr);
        if (pool != nullptr) { pool->release(curr); }
        curr = next;
        continue;
      }
      prev = curr;
      curr = next;
    }
    assert(inline_occupied());
  }

  std::size_t _inline_slice_index{0};
  std::size_t _inline_settled_device_bytes{0};
  std::size_t _inline_host_chunk_key{0};
  std::size_t _inline_settled_host_bytes{0};
  SliceDevicePoolNode* _overflow_head{nullptr};
  bool _inline_device_in_use{false};
  bool _inline_device_suppressed{false};
  bool _inline_host_in_use{false};
  bool _inline_host_suppressed{false};
};

/**
 * @brief Credit-based fan-in shared by all active nodes and in-flight physical operations of one
 * logical request.
 *
 * Each enqueued `RequestNode` owns 1 credit while queued or held by a reactor. Launching a
 * non-final physical op adds 1 credit (`add_tasks(1)`) before publishing it; launching the node's
 * final op transfers the node's credit directly to the physical op and drops the node pointer.
 * Each physical op or cancelled node settles exactly 1 credit; settling the last credit calls
 * `resolved()`, after which the owning `Operation` may be destroyed immediately.
 */
class RequestCore {
 public:
  RequestCore(RequestCore const&)            = delete;
  RequestCore& operator=(RequestCore const&) = delete;

  [[nodiscard]] bool should_continue() const noexcept
  {
    return !_stopped.load(std::memory_order_seq_cst);
  }

  [[nodiscard]] std::size_t bytes_requested() const noexcept { return _bytes_requested; }
  [[nodiscard]] ObjectImpl const* request_object() const noexcept { return _request_object; }
  [[nodiscard]] SliceObserver* request_observer() const noexcept { return _request_observer; }
  [[nodiscard]] ReadSlice const* request_slices() const noexcept { return _request_slices; }
  [[nodiscard]] CUstream request_stream() const noexcept
  {
    return (_request_flags & legacy_ctx_bit) != 0U ? CU_STREAM_LEGACY
                                                   : _request_stream_or_ctx.stream;
  }
  [[nodiscard]] CUcontext request_legacy_ctx() const noexcept
  {
    return (_request_flags & legacy_ctx_bit) != 0U ? _request_stream_or_ctx.legacy_ctx : nullptr;
  }
  [[nodiscard]] int request_device_id() const noexcept { return _request_device_id; }
  [[nodiscard]] IoPriority request_priority() const noexcept
  {
    return static_cast<IoPriority>(_request_flags & priority_mask);
  }

  /// Publish request-wide immutable metadata shared by all fan-out `RequestNode`s before enqueue.
  void set_request_context(ObjectImpl const* req_object,
                           SliceObserver* req_observer,
                           ReadSlice const* req_slices,
                           IoPriority req_priority,
                           int req_device_id        = -1,
                           CUstream req_stream      = nullptr,
                           CUcontext req_legacy_ctx = nullptr) noexcept
  {
    _request_object    = req_object;
    _request_observer  = req_observer;
    _request_slices    = req_slices;
    _request_device_id = req_device_id;
    auto const prio    = static_cast<std::uint8_t>(req_priority) & priority_mask;
    if (req_legacy_ctx != nullptr) {
      assert(req_stream == nullptr || req_stream == CU_STREAM_LEGACY);
      _request_stream_or_ctx.legacy_ctx = req_legacy_ctx;
      _request_flags                    = static_cast<std::uint8_t>(prio | legacy_ctx_bit);
    } else {
      _request_stream_or_ctx.stream = req_stream;
      _request_flags                = prio;
    }
  }

  void set_request_device_id(int req_device_id) noexcept { _request_device_id = req_device_id; }
  void set_request_stream(CUstream req_stream) noexcept
  {
    _request_stream_or_ctx.stream = req_stream;
    _request_flags                = static_cast<std::uint8_t>(_request_flags & priority_mask);
  }
  void set_request_legacy_stream(CUcontext req_legacy_ctx) noexcept
  {
    if (req_legacy_ctx != nullptr) {
      _request_stream_or_ctx.legacy_ctx = req_legacy_ctx;
      _request_flags = static_cast<std::uint8_t>(_request_flags | legacy_ctx_bit);
    } else {
      set_request_stream(CU_STREAM_LEGACY);
    }
  }

  [[nodiscard]] std::size_t tasks_remaining() const noexcept
  {
    return _tasks_remaining.load(std::memory_order_acquire);
  }

  /// Publish the initial credit count before enqueueing any node onto a transport. Does not touch
  /// `_stopped` so a concurrent stop callback armed in `Operation::start()` cannot be lost.
  void set_initial_tasks(std::size_t count) noexcept
  {
    _tasks_remaining.store(count, std::memory_order_release);
  }

  /// Add credits when expanding a node or slice, before publishing the derived operations.
  /// Caller must already hold at least one credit so the counter cannot be zero.
  void add_tasks(std::size_t count) noexcept
  {
    if (count == 0) return;
    auto const prev = _tasks_remaining.fetch_add(count, std::memory_order_relaxed);
    assert(prev != 0 && "cannot expand a completed request");
    assert(prev <= std::numeric_limits<std::size_t>::max() - count);
    (void)prev;
  }

  void on_complete() noexcept { settle_one(); }

  /**
   * @brief Settle one credit with @p error.
   *
   * Real errors take precedence over cancellation (`operation_canceled`) so a concurrent stop on
   * another reactor cannot hide an in-flight I/O error. Passing `fatal = true` escalates over an
   * earlier non-fatal error.
   */
  void report_error(ErrorType const& error, bool fatal = false) noexcept
  {
    // A sibling may be queued on a saturated worker that won't otherwise wake until unrelated
    // I/O finishes. Notify it outside the error lock while this credit still owns the request,
    // skipping the pool-wide wakeup when this is already the sole remaining credit.
    if (!_stopped.exchange(true, std::memory_order_seq_cst)) {
      if (_tasks_remaining.load(std::memory_order_acquire) > 1) { on_stop(); }
    }
    if (!is_cancellation(error)) {
      auto const level = fatal ? error_level_fatal : error_level_normal;
      // Fast path avoids spinning when an error at or above this severity is already recorded.
      if (_error_level.load(std::memory_order_acquire) < level) {
        while (_error_lock.test_and_set(std::memory_order_acquire)) {}
        if (_error_level.load(std::memory_order_relaxed) < level) {
          try {
            _first_exception = to_exception_ptr(error);
          } catch (...) {
            _first_exception = std::current_exception();
          }
          _error_level.store(level, std::memory_order_release);
        }
        _error_lock.clear(std::memory_order_release);
      }
    }
    settle_one();
  }

  /// Halt further dispatch and mark stopped unless a real error is recorded. Settles no credit.
  void request_stop() noexcept
  {
    if (!_stopped.exchange(true, std::memory_order_seq_cst)) { on_stop(); }
  }

 protected:
  RequestCore()  = default;
  ~RequestCore() = default;

  void reset_core(std::size_t bytes_requested, std::size_t initial_tasks) noexcept
  {
    _bytes_requested = bytes_requested;
    _tasks_remaining.store(initial_tasks, std::memory_order_relaxed);
    _stopped.store(false, std::memory_order_relaxed);
    _error_level.store(error_level_none, std::memory_order_relaxed);
    _error_lock.clear(std::memory_order_relaxed);
    _first_exception = nullptr;
  }

  /// Called once on the first stop, whether from a stop token or a failed credit.
  virtual void on_stop() noexcept {}

  /// Called once on the thread that settles the last credit, with no lock held.
  virtual void resolved(std::exception_ptr error, bool stopped) noexcept = 0;

  void resolve() noexcept
  {
    // Every `report_error()` finishes publishing `_first_exception` before calling `settle_one()`,
    // which synchronizes-with the last `settle_one()` that enters `resolve()`.
    if (_error_level.load(std::memory_order_acquire) != error_level_none) {
      resolved(std::move(_first_exception), false);
      return;
    }
    if (_stopped.load(std::memory_order_acquire)) {
      resolved(nullptr, true);
      return;
    }
    resolved(nullptr, false);
  }

 private:
  static constexpr std::uint8_t error_level_none   = 0;
  static constexpr std::uint8_t error_level_normal = 1;
  static constexpr std::uint8_t error_level_fatal  = 2;
  static constexpr std::uint8_t priority_mask      = 0x7FU;
  static constexpr std::uint8_t legacy_ctx_bit     = 0x80U;

  union StreamOrLegacyCtx {
    CUstream stream{nullptr};
    CUcontext legacy_ctx;
  };

  [[nodiscard]] static bool is_cancellation(ErrorType const& error) noexcept
  {
    auto const* code = std::get_if<std::error_code>(&error);
    return code != nullptr && *code == std::errc::operation_canceled;
  }

  [[nodiscard]] static std::exception_ptr to_exception_ptr(ErrorType const& error)
  {
    if (auto const* thrown = std::get_if<std::exception_ptr>(&error)) {
      return *thrown != nullptr
               ? *thrown
               : std::make_exception_ptr(std::runtime_error("kvikio: unknown I/O error"));
    }
    auto const ec = std::get<std::error_code>(error);
    return std::make_exception_ptr(std::system_error(ec, "kvikio: I/O error"));
  }

  void settle_one() noexcept
  {
    auto const prev = _tasks_remaining.fetch_sub(1, std::memory_order_acq_rel);
    assert(prev != 0 && "an I/O task was completed more than once");
    if (prev == 1) { resolve(); }
  }

  std::size_t _bytes_requested{0};
  std::atomic<std::size_t> _tasks_remaining{0};
  std::exception_ptr _first_exception;
  ObjectImpl const* _request_object{nullptr};
  SliceObserver* _request_observer{nullptr};
  ReadSlice const* _request_slices{nullptr};
  StreamOrLegacyCtx _request_stream_or_ctx{};
  int _request_device_id{-1};
  std::atomic<bool> _stopped{false};
  std::atomic<std::uint8_t> _error_level{error_level_none};
  std::atomic_flag _error_lock = ATOMIC_FLAG_INIT;
  std::uint8_t _request_flags{static_cast<std::uint8_t>(IoPriority::HIGH)};
};

/**
 * @brief Inline queue node holding a contiguous slice range and streaming cursor for one reactor.
 *
 * Borrowed `object` and `slices` live once on `owner` (`RequestCore`) and are kept alive by the
 * owning operation state while this node holds its 1 credit on `owner`. `next` forms the intrusive
 * worker-local scheduling list.
 */
struct RequestNode {
  RequestCore* owner{nullptr};
  RequestNode* next{nullptr};
  std::size_t slice_index{0};
  std::size_t end_index{0};
  std::size_t chunk_cursor{0};
  std::size_t byte_cursor{0};
  std::size_t remaining_bytes_count{0};
  std::uint32_t quantum_ops_used{0};
  /// Worker-private count of active references to this node (1 while queued + 1 per live slot).
  /// When it drops to 0, `device_tracker` overflow nodes are returned to the worker's pool before
  /// settling the final `RequestCore` credit.
  std::uint32_t worker_credits{1};
  SliceDeviceTracker device_tracker{};

  void init(RequestCore& req_owner,
            ObjectImpl const& req_object,
            SliceObserver* req_observer,
            ReadSlice const* req_slices,
            std::size_t begin,
            std::size_t end,
            std::size_t total_bytes,
            std::size_t non_empty_count,
            IoPriority req_priority,
            int req_device_id        = -1,
            CUstream req_stream      = nullptr,
            CUcontext req_legacy_ctx = nullptr) noexcept
  {
    assert(begin < end);
    assert(req_slices[begin].range.size != 0 && req_slices[end - 1].range.size != 0);
    assert(total_bytes != 0 && non_empty_count != 0);
    (void)non_empty_count;
    req_owner.set_request_context(&req_object,
                                  req_observer,
                                  req_slices,
                                  req_priority,
                                  req_device_id,
                                  req_stream,
                                  req_legacy_ctx);
    owner                 = &req_owner;
    next                  = nullptr;
    slice_index           = begin;
    end_index             = end;
    chunk_cursor          = 0;
    byte_cursor           = 0;
    remaining_bytes_count = total_bytes;
    quantum_ops_used      = 0;
    worker_credits        = 1;
    device_tracker.reset();
  }

  [[nodiscard]] ObjectImpl const* object() const noexcept { return owner->request_object(); }
  [[nodiscard]] SliceObserver* observer() const noexcept { return owner->request_observer(); }
  [[nodiscard]] ReadSlice const* slices() const noexcept { return owner->request_slices(); }
  [[nodiscard]] CUstream stream() const noexcept { return owner->request_stream(); }
  [[nodiscard]] CUcontext legacy_ctx() const noexcept { return owner->request_legacy_ctx(); }
  [[nodiscard]] int device_id() const noexcept { return owner->request_device_id(); }
  [[nodiscard]] IoPriority priority() const noexcept { return owner->request_priority(); }

  [[nodiscard]] bool empty() const noexcept { return slice_index >= end_index; }
  [[nodiscard]] std::size_t remaining_bytes() const noexcept { return remaining_bytes_count; }

  void consume_bytes(std::size_t bytes) noexcept
  {
    assert(bytes <= remaining_bytes_count);
    remaining_bytes_count -= bytes;
  }

  void finish_current_slice() noexcept
  {
    assert(!empty());
    auto const* const req_slices = slices();
    ++slice_index;
    chunk_cursor = 0;
    byte_cursor  = 0;
    while (slice_index < end_index && req_slices[slice_index].range.size == 0) {
      ++slice_index;
    }
  }
};

}  // namespace kvikio::experimental::detail
