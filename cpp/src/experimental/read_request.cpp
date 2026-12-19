/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <variant>

#include <cuda.h>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>
#include "experimental/async_utils.hpp"
#include "experimental/read_request.hpp"

namespace kvikio::experimental::detail {

namespace {

#ifndef NDEBUG
void mix_u64(std::uint64_t& hash, std::uint64_t value) noexcept
{
  hash ^= value + 0x9E3779B97F4A7C15ULL + (hash << 6U) + (hash >> 2U);
}
#endif

[[nodiscard]] int resolve_device_id_from_pointer(void* device_buffer)
{
  auto& cuda = kvikio::cudaAPI::instance();
  if (auto const rc = cuda.Init(0); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuInit failed while resolving device_id");
  }
  CUcontext current_ctx{nullptr};
  if (auto const rc = cuda.CtxGetCurrent(&current_ctx); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuCtxGetCurrent failed while resolving device_id");
  }

  // `cuPointerGetAttribute` requires an active CUDA context on the calling thread. When `start()`
  // is invoked on a thread without one, temporarily push device 0's primary context and restore
  // `nullptr` on exit so the caller's thread context state is preserved.
  std::optional<ScopedCudaContextPush> temp_ctx{};
  if (current_ctx == nullptr) {
    CUdevice temp_device{0};
    if (auto const rc = cuda.DeviceGet(&temp_device, 0); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDeviceGet failed while resolving device_id");
    }
    CUcontext primary_ctx{nullptr};
    if (auto const rc = cuda.DevicePrimaryCtxRetain(&primary_ctx, temp_device);
        rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDevicePrimaryCtxRetain failed while resolving device_id");
    }
    temp_ctx.emplace(
      cuda, primary_ctx, "while resolving device_id", /*release_primary=*/true, temp_device);
  }

  int ordinal        = -1;
  auto const attr_rc = cuda.PointerGetAttribute(
    &ordinal, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, reinterpret_cast<CUdeviceptr>(device_buffer));
  if (attr_rc == CUDA_SUCCESS && ordinal >= 0) {
    if (temp_ctx.has_value()) { temp_ctx->restore(); }
    return ordinal;
  }
  if (attr_rc != CUDA_SUCCESS && attr_rc != CUDA_ERROR_INVALID_VALUE) {
    throw CudaError(attr_rc, "cuPointerGetAttribute(DEVICE_ORDINAL) failed");
  }

  // Fallback when pointer has no fixed device ordinal (e.g. managed memory): use the `start()`
  // thread's original active CUDA context's device, or device 0 when no context was active.
  if (current_ctx == nullptr) {
    if (temp_ctx.has_value()) { temp_ctx->restore(); }
    return 0;
  }
  CUdevice active_device{0};
  if (auto const rc = cuda.CtxGetDevice(&active_device); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuCtxGetDevice failed while resolving device_id");
  }
  if (temp_ctx.has_value()) { temp_ctx->restore(); }
  return static_cast<int>(active_device);
}

[[nodiscard]] int resolve_device_id_from_slices(std::span<ReadSlice const> slices)
{
  for (auto const& slice : slices) {
    if (slice.range.size != 0 && slice.device_buffer != nullptr) {
      return resolve_device_id_from_pointer(slice.device_buffer);
    }
  }
  return 0;
}

/// Capture the calling (`Operation::start()`) thread's active CUDA context when targeting
/// `nullptr` / `CU_STREAM_LEGACY` on @p device_id (P0-7). Returns `nullptr` when the calling
/// thread has no active context, CUDA is not yet initialized, or the active context belongs to a
/// different device (so the worker falls back to @p device_id's primary context).
[[nodiscard]] CUcontext resolve_caller_legacy_context(int device_id)
{
  if (device_id < 0 || !kvikio::is_cuda_available()) { return nullptr; }
  auto& cuda = kvikio::cudaAPI::instance();
  CUcontext cur{nullptr};
  auto const cur_rc = cuda.CtxGetCurrent(&cur);
  if (cur_rc != CUDA_SUCCESS) {
    if (cur_rc == CUDA_ERROR_NOT_INITIALIZED) { return nullptr; }
    throw CudaError(cur_rc, "cuCtxGetCurrent failed while resolving legacy stream context");
  }
  if (cur == nullptr) { return nullptr; }

  CUdevice cur_dev{0};
  if (auto const rc = cuda.CtxGetDevice(&cur_dev); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuCtxGetDevice failed while resolving legacy stream context");
  }
  CUdevice target_dev{0};
  if (auto const rc = cuda.DeviceGet(&target_dev, device_id); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuDeviceGet failed while resolving legacy stream context");
  }
  return cur_dev == target_dev ? cur : nullptr;
}

}  // namespace

#ifndef NDEBUG
std::uint64_t hash_read_slices(std::span<ReadSlice const> slices) noexcept
{
  std::uint64_t hash = 0xCBF29CE484222325ULL;
  mix_u64(hash, slices.size());
  for (auto const& slice : slices) {
    mix_u64(hash, slice.range.offset);
    mix_u64(hash, slice.range.size);
    mix_u64(hash, reinterpret_cast<std::uintptr_t>(slice.host_buffer));
    mix_u64(hash, slice.host_chunks.size());
    mix_u64(hash, reinterpret_cast<std::uintptr_t>(slice.host_chunks.data()));
    mix_u64(hash, reinterpret_cast<std::uintptr_t>(slice.device_buffer));
    mix_u64(hash, slice.id);
    mix_u64(hash, slice.device_range.has_value() ? 1U : 0U);
    if (slice.device_range.has_value()) {
      mix_u64(hash, slice.device_range->offset);
      mix_u64(hash, slice.device_range->size);
    }
    for (auto const& chunk : slice.host_chunks) {
      mix_u64(hash, chunk.range.offset);
      mix_u64(hash, chunk.range.size);
      mix_u64(hash, reinterpret_cast<std::uintptr_t>(chunk.data));
      mix_u64(hash, chunk.id);
      mix_u64(hash, chunk.capacity);
    }
  }
  return hash;
}
#endif

BytesRequestDesc prepare_read_desc(Transport& transport,
                                   SubmitGate* gate,
                                   std::shared_ptr<ObjectImpl const> object,
                                   std::span<ReadSlice const> slices,
                                   bool copy_single_slice,
                                   IoPriority priority,
                                   ReadyChunkCallback on_chunk_ready,
                                   DirectIoPolicy direct_io,
                                   GdsPolicy gds,
                                   CUstream stream,
                                   int device_id)
{
  switch (priority) {
    case IoPriority::AUTO:
    case IoPriority::HIGH:
    case IoPriority::LOW: break;
    default: throw_invalid("unknown IoPriority value");
  }
  switch (direct_io) {
    case DirectIoPolicy::AUTO: break;
    case DirectIoPolicy::BUFFERED:
    case DirectIoPolicy::PREFER:
    case DirectIoPolicy::REQUIRE:
      throw NotImplementedError(
        "kvikio: per-request DirectIoPolicy overrides on read() are not implemented yet");
    default: throw_invalid("unknown DirectIoPolicy value");
  }
  switch (gds) {
    case GdsPolicy::AUTO:
    case GdsPolicy::PREFER: break;
    case GdsPolicy::REQUIRE:
      throw std::system_error(
        ENOTSUP,
        std::generic_category(),
        "kvikio: GPUDirect Storage (GdsPolicy::REQUIRE) is not supported by this transport");
    default: throw_invalid("unknown GdsPolicy value");
  }
  auto const size         = object->size();
  auto const max_op_bytes = transport.max_contiguous_read_op_bytes();
  assert(max_op_bytes != 0);
  std::size_t bytes                = 0;
  std::size_t non_empty            = 0;
  bool needs_multi_op_tracker      = false;
  bool any_device_target           = false;
  bool has_non_empty_device_target = false;

  for (std::size_t i = 0; i < slices.size(); ++i) {
    auto const& slice = slices[i];
    check_range(slice.range, size, "read");
    if (copy_single_slice && !slice.host_chunks.empty()) {
      throw_invalid("single-slice read() does not accept scatter host_chunks; use batch_read()");
    }
    if (slice.device_range.has_value()) {
      if (slice.device_buffer == nullptr ||
          (slice.host_buffer == nullptr && slice.host_chunks.empty())) {
        throw_invalid("slice " + std::to_string(i) +
                      " sets device_range without both a host target and a device_buffer");
      }
      auto const& dev_range = *slice.device_range;
      if (dev_range.size > std::numeric_limits<std::size_t>::max() - dev_range.offset ||
          dev_range.offset < slice.range.offset || dev_range.end() > slice.range.end()) {
        throw_invalid("slice " + std::to_string(i) + " device_range must lie within slice.range");
      }
      if (dev_range.empty()) {
        throw_invalid("slice " + std::to_string(i) + " device_range must be non-empty");
      }
    }
    if (slice.host_buffer != nullptr && !slice.host_chunks.empty()) {
      throw_invalid("a slice has both a contiguous and a scatter host target");
    }
    if (slice.device_buffer != nullptr) { any_device_target = true; }
    if (slice.range.size == 0) {
      if (!slice.host_chunks.empty()) {
        throw_invalid("slice " + std::to_string(i) + " is empty but has scatter chunks");
      }
      continue;
    }
    if (slice.host_buffer == nullptr && slice.host_chunks.empty() &&
        slice.device_buffer == nullptr) {
      throw_invalid("slice " + std::to_string(i) + " has no target");
    }
    if (slice.device_buffer != nullptr) { has_non_empty_device_target = true; }
    auto expected = slice.range.offset;
    for (auto const& chunk : slice.host_chunks) {
      if (chunk.data == nullptr || chunk.range.size == 0 || chunk.range.offset != expected ||
          chunk.range.size > slice.range.end() - expected) {
        throw_invalid("the chunks of slice " + std::to_string(i) +
                      " must be non-empty, non-null and cover its range in order without gaps");
      }
      if (chunk.capacity != 0 && chunk.capacity < chunk.range.size) {
        throw_invalid("chunk capacity of slice " + std::to_string(i) +
                      " must be 0 or at least chunk.range.size");
      }
      expected += chunk.range.size;
    }
    if (!slice.host_chunks.empty() && expected != slice.range.end()) {
      throw_invalid("the chunks of slice " + std::to_string(i) + " do not cover its range");
    }
    if (slice.range.size > std::numeric_limits<std::size_t>::max() - bytes) {
      throw_invalid("byte count overflows");
    }
    if (on_chunk_ready && slice.host_buffer != nullptr && slice.range.size > max_op_bytes) {
      needs_multi_op_tracker = true;
    }
    bytes += slice.range.size;
    ++non_empty;
  }

  if (!transport.supports_reads()) {
    throw std::system_error(
      ENOTSUP, std::generic_category(), "kvikio: no read reactors configured in this IoContext");
  }
  if (any_device_target) {
    if (device_id < -1) {
      throw_invalid("ReadOptions::device_id must be -1 or a non-negative GPU ordinal");
    }
    if (!transport.supports_device_reads(device_id)) {
      throw std::system_error(
        ENOTSUP,
        std::generic_category(),
        "kvikio: device reads require a host staging pool (configure HostStagingOptions)");
    }
  }

  BytesRequestDesc desc;
  desc.emplace          = &ReadOp::emplace_into;
  desc.transport        = &transport;
  desc.gate             = gate;
  desc.object           = std::move(object);
  desc.on_chunk_ready   = on_chunk_ready;
  desc.total_bytes      = bytes;
  desc.non_empty_slices = non_empty;
  desc.priority         = priority;
  desc.direct_io        = direct_io;
  desc.gds              = gds;
  desc.device_id        = has_non_empty_device_target ? device_id : -1;
  desc.stream           = has_non_empty_device_target ? stream : nullptr;

  if (needs_multi_op_tracker) {
    desc.slice_delivered = std::make_unique<std::atomic<std::size_t>[]>(slices.size());
    for (std::size_t i = 0; i < slices.size(); ++i) {
      desc.slice_delivered[i].store(0, std::memory_order_relaxed);
    }
  }

  if (copy_single_slice) {
    assert(slices.size() == 1);
    assert(slices.front().host_chunks.empty());
    desc.payload.emplace<ReadSlice>(slices.front());
  } else {
    desc.payload.emplace<std::span<ReadSlice const>>(slices);
#ifndef NDEBUG
    desc.debug_hash      = hash_read_slices(slices);
    desc.verify_borrowed = true;
#endif
  }
  return desc;
}

static_assert(sizeof(ReadOp) <= bytes_inline_op_size,
              "ReadOp exceeds BytesSender inline SBO buffer");
static_assert(alignof(ReadOp) <= alignof(std::max_align_t),
              "ReadOp alignment exceeds std::max_align_t");
#ifdef NDEBUG
static_assert(sizeof(ReadOp) <= 480, "Release ReadOp SBO budget regression");
#endif

ReadOp::ReadOp(BytesRequestDesc&& desc, bool heap_allocated) noexcept
  : _transport{desc.transport},
    _gate{desc.gate},
    _object{std::move(desc.object)},
    _on_chunk_ready{desc.on_chunk_ready},
    _slice_delivered{std::move(desc.slice_delivered)},
    _heap_allocated{heap_allocated}
#ifndef NDEBUG
    ,
    _verify_borrowed{desc.verify_borrowed},
    _debug_hash{desc.debug_hash}
#endif
{
  ReadSlice const* slice_ptr = nullptr;
  if (auto const* single = std::get_if<ReadSlice>(&desc.payload)) {
    _inline_slice = *single;
    slice_ptr     = &_inline_slice;
    _slice_count  = 1;
  } else if (auto const* borrowed = std::get_if<std::span<ReadSlice const>>(&desc.payload)) {
    slice_ptr    = borrowed->data();
    _slice_count = borrowed->size();
  }
  // Never dereference borrowed `slice_ptr` in `ReadOp` construction (`connect()`): callers may
  // connect a lazy `batch_read` sender and destroy it without calling `start()` after the borrowed
  // `ReadSlice` storage has ended its lifetime.
  set_request_context(_object.get(),
                      _on_chunk_ready ? this : nullptr,
                      slice_ptr,
                      desc.priority,
                      desc.device_id,
                      desc.stream);
  // Initialize request state before `Operation::start()` arms the receiver's stop callback.
  reset_core(desc.total_bytes, 0);
}

ReadOp::~ReadOp() { release_borrowed_stream(); }

void ReadOp::release_borrowed_stream() noexcept
{
  if (std::exchange(_borrowed_stream, false) && _transport != nullptr) {
    CUstream const borrowed = request_stream();
    set_request_stream(nullptr);
    _transport->release_per_thread_stream(request_device_id(), borrowed);
  }
}

InlineOp* ReadOp::emplace_into(BytesRequestDesc&& desc,
                               void* storage,
                               std::size_t storage_size) noexcept
{
  bool const fits_inline = storage != nullptr && storage_size >= sizeof(ReadOp) &&
                           (reinterpret_cast<std::uintptr_t>(storage) % alignof(ReadOp) == 0U);
  if (!fits_inline) {
    return ::new (std::nothrow) ReadOp{std::move(desc), /*heap_allocated=*/true};
  }
  return ::new (storage) ReadOp{std::move(desc), /*heap_allocated=*/false};
}

void ReadOp::on_stop() noexcept
{
  // Seq-cst Dekker pair with `start_bytes()` (`_active_in_transport.store(true, seq_cst)` ->
  // `should_continue()`): either `start_bytes()` sees the stop and aborts before submit,
  // or the first stop sees an active request and wakes the transport.
  if (_active_in_transport.load(std::memory_order_seq_cst) && _transport != nullptr) {
    _transport->wake();
  }
}

void ReadOp::start_bytes(Waiter<std::size_t>& waiter) noexcept
{
  assert(_waiter == nullptr && "a ReadOp can only be started once");
#ifndef NDEBUG
  assert((!_verify_borrowed || hash_read_slices(slices()) == _debug_hash) &&
         "borrowed ReadSlice or HostChunk descriptors were modified before start()");
#endif
  _waiter = &waiter;

  // Copy `_gate` onto the stack so `leave_submit()` never touches `this` if a worker completes and
  // destroys `Operation` before `Transport::submit()` returns.
  struct SubmitGuard {
    SubmitGate* gate{nullptr};
#ifndef NDEBUG
    SubmitGate const* prev_gate{nullptr};
    explicit SubmitGuard(SubmitGate* active_gate) noexcept
      : gate{active_gate},
        prev_gate{active_gate != nullptr
                    ? std::exchange(SubmitGate::current_thread_gate(), active_gate)
                    : nullptr}
    {
    }
#endif
    ~SubmitGuard() noexcept { release_early(); }
    void release_early() noexcept
    {
      if (auto* active = std::exchange(gate, nullptr); active != nullptr) {
#ifndef NDEBUG
        SubmitGate::current_thread_gate() = prev_gate;
#endif
        active->leave_submit();
      }
    }
  };

  auto* const gate = _gate;
  if (!should_continue() || (gate != nullptr && !gate->try_enter_submit())) {
    waiter.result = Outcome::STOPPED;
    waiter.notify(&waiter);
    return;
  }
  SubmitGuard guard{gate};

  if (bytes_requested() == 0) {
    guard.release_early();
    resolve();
    return;
  }

  _active_in_transport.store(true, std::memory_order_seq_cst);
  if (!should_continue()) {
    // Keep `SubmitGuard` held across `notify()` so a concurrent `request_stop()` that already
    // observed `_active_in_transport == true` finishes touching `_transport` before the gate
    // drains.
    waiter.result = Outcome::STOPPED;
    waiter.notify(&waiter);
    return;
  }
  try {
    int resolved_device_id       = request_device_id();
    CUstream resolved_stream     = request_stream();
    bool borrowed_stream         = false;
    auto const req_slices        = slices();
    bool has_device_target       = false;
    std::size_t non_empty_slices = 0;
    for (auto const& slice : req_slices) {
      if (slice.range.size > 0) {
        ++non_empty_slices;
        if (slice.device_buffer != nullptr) { has_device_target = true; }
      }
    }
    if (has_device_target) {
      if (resolved_device_id < 0) {
        resolved_device_id = resolve_device_id_from_slices(req_slices);
      }
      if (!_transport->supports_device_reads(resolved_device_id)) {
        throw std::system_error(
          ENOTSUP,
          std::generic_category(),
          "kvikio: target GPU has no staged read reactors configured for device reads");
      }
      CUcontext resolved_legacy_ctx{nullptr};
      if (resolved_stream == nullptr || resolved_stream == CU_STREAM_LEGACY) {
        resolved_stream     = CU_STREAM_LEGACY;
        resolved_legacy_ctx = resolve_caller_legacy_context(resolved_device_id);
      } else if (resolved_stream == CU_STREAM_PER_THREAD) {
        resolved_stream = _transport->acquire_per_thread_stream(resolved_device_id);
        borrowed_stream = (resolved_stream != nullptr && resolved_stream != CU_STREAM_PER_THREAD);
      }
      // Publish resolved fields before `submit()` so `resolved()` can return any borrowed stream
      // safely even if a worker finishes before `submit()` returns.
      set_request_device_id(resolved_device_id);
      if (resolved_legacy_ctx != nullptr) {
        set_request_legacy_stream(resolved_legacy_ctx);
      } else {
        set_request_stream(resolved_stream);
      }
      _borrowed_stream = borrowed_stream;
      if (!should_continue()) {
        release_borrowed_stream();
        waiter.result = Outcome::STOPPED;
        waiter.notify(&waiter);
        return;
      }
    }
    _transport->submit(*this,
                       *_object,
                       _on_chunk_ready ? this : nullptr,
                       req_slices,
                       bytes_requested(),
                       non_empty_slices,
                       request_priority(),
                       std::span<RequestNode>{_nodes},
                       resolved_device_id,
                       resolved_stream,
                       has_device_target);
  } catch (...) {
    // Nothing was enqueued (Transport::submit throws only before queueing any node). Keep
    // `SubmitGuard` held across `notify()` so a concurrent `request_stop()` sees a live transport.
    release_borrowed_stream();
    waiter.result = Outcome::ERROR;
    waiter.error  = std::current_exception();
    waiter.notify(&waiter);
  }
}

void ReadOp::on_slice_progress(std::size_t slice_index,
                               ReadSlice const& slice,
                               ByteRange done,
                               ChunkRange chunks,
                               bool success) noexcept
{
  if (!success || !_on_chunk_ready) return;

  if (slice.host_chunks.empty()) {
    if (done.size < slice.range.size) {
      assert(_slice_delivered != nullptr);
      auto const delivered =
        _slice_delivered[slice_index].fetch_add(done.size, std::memory_order_acq_rel) + done.size;
      if (delivered < slice.range.size) return;
    }
    ReadyChunk const ready{slice_index, slice.id, slice.range, MemoryKind::HOST, slice.host_buffer};
    _on_chunk_ready(std::span<ReadyChunk const>{&ready, 1});
    return;
  }

  constexpr std::size_t max_batch = 32;
  std::array<ReadyChunk, max_batch> batch{};
  std::size_t count = 0;
  for (std::size_t offset = 0; offset < chunks.count; ++offset) {
    auto const& chunk = slice.host_chunks[chunks.begin + offset];
    batch[count++] = ReadyChunk{slice_index, chunk.id, chunk.range, MemoryKind::HOST, chunk.data};
    if (count == max_batch) {
      _on_chunk_ready(std::span<ReadyChunk const>{batch.data(), count});
      count = 0;
    }
  }
  if (count != 0) { _on_chunk_ready(std::span<ReadyChunk const>{batch.data(), count}); }
}

void ReadOp::on_ready_batch(std::span<ReadyChunk const> batch) noexcept
{
  if (_on_chunk_ready && !batch.empty()) { _on_chunk_ready(batch); }
}

void ReadOp::resolved(std::exception_ptr error, bool stopped) noexcept
{
#ifndef NDEBUG
  assert((!_verify_borrowed || hash_read_slices(slices()) == _debug_hash) &&
         "borrowed ReadSlice or HostChunk descriptors were modified before completion");
#endif
  release_borrowed_stream();
  auto* const waiter = _waiter;
  assert(waiter != nullptr);
  if (stopped) {
    waiter->result = Outcome::STOPPED;
  } else if (error != nullptr) {
    waiter->result = Outcome::ERROR;
    waiter->error  = std::move(error);
  } else {
    waiter->result = Outcome::VALUE;
    waiter->value  = bytes_requested();
  }
  // Do not destroy `this` here: `Operation::on_notify` disarms `_stop_callback` before delivering
  // completion, and `~Operation()` invokes `destroy()`. Touch nothing on `this` after `notify()`.
  waiter->notify(waiter);
}

}  // namespace kvikio::experimental::detail
