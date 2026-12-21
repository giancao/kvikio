/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace kvikio::experimental::detail {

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
/// Holds one compact 48-byte inline slice slot storing both `DEVICE` progress and up to one
/// split-`HOST` entry for the same `slice_index`, plus an optional worker-owned
/// `SliceDeviceStatePool` overflow chain. A parked node (zero live `IoSlot`s) can have at most one
/// partially expanded slice and sub-chunk, so both its `DEVICE` and split-`HOST` progress stay
/// inline with zero pool consumption and zero hot-path heap allocations regardless of how many
/// requests are parked.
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
    return record_progress(
      SliceProgressKind::DEVICE, slice_index, 0, expected_bytes, copied_bytes, pool);
  }

  /// Suppress future `DEVICE` notification for @p slice_index without affecting any prior
  /// delivery. When @p expected_bytes and @p failed_bytes are provided, releases the entry as soon
  /// as all bytes of `device_range` have resolved across completed and failed physical ops.
  void suppress_device_slice(std::size_t slice_index,
                             std::size_t expected_bytes = 0,
                             std::size_t failed_bytes   = 0,
                             SliceDeviceStatePool* pool = nullptr) noexcept
  {
    suppress_progress(
      SliceProgressKind::DEVICE, slice_index, 0, expected_bytes, failed_bytes, pool);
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
    return record_progress(
      SliceProgressKind::SPLIT_HOST, slice_index, chunk_key, expected_bytes, delivered_bytes, pool);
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
    suppress_progress(
      SliceProgressKind::SPLIT_HOST, slice_index, chunk_key, expected_bytes, failed_bytes, pool);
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
  struct InlineSlotView {
    std::size_t& settled;
    bool& in_use;
    bool& suppressed;
  };

  [[nodiscard]] InlineSlotView inline_slot(SliceProgressKind kind) noexcept
  {
    if (kind == SliceProgressKind::DEVICE) {
      return {_inline_settled_device_bytes, _inline_device_in_use, _inline_device_suppressed};
    }
    return {_inline_settled_host_bytes, _inline_host_in_use, _inline_host_suppressed};
  }

  [[nodiscard]] bool inline_matches(SliceProgressKind kind,
                                    std::size_t slice_index,
                                    std::size_t chunk_key) const noexcept
  {
    if (kind == SliceProgressKind::DEVICE) {
      return _inline_device_in_use && _inline_slice_index == slice_index;
    }
    return _inline_host_in_use && _inline_slice_index == slice_index &&
           _inline_host_chunk_key == chunk_key;
  }

  [[nodiscard]] bool inline_can_bind(SliceProgressKind kind, std::size_t slice_index) const noexcept
  {
    bool const slot_free =
      (kind == SliceProgressKind::DEVICE) ? !_inline_device_in_use : !_inline_host_in_use;
    return !inline_occupied() || (_inline_slice_index == slice_index && slot_free);
  }

  void bind_inline(SliceProgressKind kind,
                   std::size_t slice_index,
                   std::size_t chunk_key,
                   std::size_t settled_bytes,
                   bool suppressed) noexcept
  {
    if (!inline_occupied()) { _inline_slice_index = slice_index; }
    if (kind == SliceProgressKind::SPLIT_HOST) { _inline_host_chunk_key = chunk_key; }
    auto slot       = inline_slot(kind);
    slot.settled    = settled_bytes;
    slot.in_use     = true;
    slot.suppressed = suppressed;
  }

  void release_inline(SliceProgressKind kind, SliceDeviceStatePool* pool) noexcept
  {
    if (kind == SliceProgressKind::DEVICE) {
      release_inline_device(pool);
    } else {
      release_inline_host(pool);
    }
  }

  static void advance_settled(std::size_t& settled,
                              std::size_t expected_bytes,
                              std::size_t delta) noexcept
  {
    auto const rem = expected_bytes - std::min(expected_bytes, settled);
    settled += std::min(delta, rem);
  }

  [[nodiscard]] bool record_progress(SliceProgressKind kind,
                                     std::size_t slice_index,
                                     std::size_t chunk_key,
                                     std::size_t expected_bytes,
                                     std::size_t bytes,
                                     SliceDeviceStatePool* pool) noexcept
  {
    if (expected_bytes == 0 || bytes == 0) { return false; }

    if (inline_matches(kind, slice_index, chunk_key)) {
      auto slot = inline_slot(kind);
      advance_settled(slot.settled, expected_bytes, bytes);
      bool const done   = slot.settled >= expected_bytes;
      bool const notify = done && !slot.suppressed;
      if (done) { release_inline(kind, pool); }
      return notify;
    }

    if (auto* const entry = find_overflow(kind, slice_index, chunk_key)) {
      advance_settled(entry->settled_bytes, expected_bytes, bytes);
      bool const done   = entry->settled_bytes >= expected_bytes;
      bool const notify = done && !entry->suppressed;
      if (done) { release_overflow(kind, slice_index, chunk_key, pool); }
      return notify;
    }

    if (bytes >= expected_bytes) {
      assert(bytes == expected_bytes);
      return true;
    }

    if (inline_can_bind(kind, slice_index)) {
      bind_inline(kind, slice_index, chunk_key, bytes, /*suppressed=*/false);
      return false;
    }

    auto* const entry = allocate_overflow(kind, slice_index, chunk_key, pool);
    if (entry == nullptr) {
      assert(false && "SliceDeviceStatePool exhausted");
      return false;
    }
    entry->settled_bytes = bytes;
    return false;
  }

  void suppress_progress(SliceProgressKind kind,
                         std::size_t slice_index,
                         std::size_t chunk_key,
                         std::size_t expected_bytes,
                         std::size_t failed_bytes,
                         SliceDeviceStatePool* pool) noexcept
  {
    if (inline_matches(kind, slice_index, chunk_key)) {
      auto slot       = inline_slot(kind);
      slot.suppressed = true;
      if (expected_bytes != 0 && failed_bytes != 0) {
        advance_settled(slot.settled, expected_bytes, failed_bytes);
        if (slot.settled >= expected_bytes) { release_inline(kind, pool); }
      }
      return;
    }

    if (auto* const entry = find_overflow(kind, slice_index, chunk_key)) {
      entry->suppressed = true;
      if (expected_bytes != 0 && failed_bytes != 0) {
        advance_settled(entry->settled_bytes, expected_bytes, failed_bytes);
        if (entry->settled_bytes >= expected_bytes) {
          release_overflow(kind, slice_index, chunk_key, pool);
        }
      }
      return;
    }

    if (expected_bytes != 0 && failed_bytes >= expected_bytes) { return; }

    auto const initial_settled =
      (expected_bytes != 0) ? std::min(failed_bytes, expected_bytes) : 0U;
    if (inline_can_bind(kind, slice_index)) {
      bind_inline(kind, slice_index, chunk_key, initial_settled, /*suppressed=*/true);
      return;
    }

    auto* const entry = allocate_overflow(kind, slice_index, chunk_key, pool);
    if (entry == nullptr) {
      assert(false && "SliceDeviceStatePool exhausted");
      return;
    }
    entry->suppressed    = true;
    entry->settled_bytes = initial_settled;
  }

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
      auto* const next              = curr->next;
      bool const can_promote_device = curr->state.slice_index == target_slice &&
                                      curr->state.kind == SliceProgressKind::DEVICE &&
                                      !_inline_device_in_use;
      bool const can_promote_host = curr->state.slice_index == target_slice &&
                                    curr->state.kind == SliceProgressKind::SPLIT_HOST &&
                                    !_inline_host_in_use;
      if (can_promote_device || can_promote_host) {
        unlink_overflow(prev, curr);
        bind_inline(curr->state.kind,
                    target_slice,
                    curr->state.chunk_key,
                    curr->state.settled_bytes,
                    curr->state.suppressed);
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

static_assert(sizeof(SliceDeviceTracker) <= 48,
              "SliceDeviceTracker must stay <= 48 bytes to preserve ReadOp 480 B SBO budget");

}  // namespace kvikio::experimental::detail
