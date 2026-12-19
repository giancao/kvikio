/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include <cuda.h>

#include <kvikio/shim/cuda.hpp>

namespace kvikio::test {

/// Atomic fault-injection script shared between a test thread and reactor worker threads.
///
/// Usage order (TSan-safe):
///   1. Construct `IoContext` / reactor.
///   2. Construct RAII guard(s) on the test thread before submitting GPU requests.
///   3. Submit requests. While workers run, mutate ONLY the atomic methods below — never destroy
///      or construct a guard concurrently with worker CUDA calls.
///   4. Drain/close the `IoContext` / reactor before guards are destroyed.
struct CudaFaultScript {
  /// Injected status code (`CUDA_SUCCESS` disables injection and passes through to the real call).
  std::atomic<int> injected_error{static_cast<int>(CUDA_SUCCESS)};
  /// Optional filter: when non-zero, only inject when the handle matches this address.
  std::atomic<std::uintptr_t> target_handle{0};
  /// 1-based call index to start failing on (0 = fail every matching call while error is active).
  std::atomic<std::size_t> fail_on_call{0};
  /// Number of matching failures remaining (`-1` = unlimited while `injected_error !=
  /// CUDA_SUCCESS`).
  std::atomic<std::int64_t> remaining_failures{-1};
  /// If true, invoke the real CUDA driver function first and then return `injected_error`.
  std::atomic<bool> call_real_first{false};
  /// Total invocations observed by the hook (including non-matching pass-through calls).
  std::atomic<std::size_t> total_calls{0};
  /// Total invocations that have finished executing the underlying CUDA call (incremented with
  /// release ordering right before returning).
  std::atomic<std::size_t> completed_calls{0};
  /// Matching invocations observed by the hook.
  std::atomic<std::size_t> matched_calls{0};
  /// Number of times this hook actually injected a non-`CUDA_SUCCESS` return code.
  std::atomic<std::size_t> injected_calls{0};

  void set_error(CUresult code,
                 std::int64_t max_failures = -1,
                 std::size_t on_call       = 0,
                 bool run_real_first       = false) noexcept
  {
    call_real_first.store(run_real_first, std::memory_order_relaxed);
    fail_on_call.store(on_call, std::memory_order_relaxed);
    remaining_failures.store(max_failures, std::memory_order_relaxed);
    injected_error.store(static_cast<int>(code), std::memory_order_release);
  }

  void set_target_handle(void const* handle) noexcept
  {
    target_handle.store(reinterpret_cast<std::uintptr_t>(handle), std::memory_order_release);
  }

  void clear() noexcept
  {
    injected_error.store(static_cast<int>(CUDA_SUCCESS), std::memory_order_release);
  }

  void reset_counters() noexcept
  {
    total_calls.store(0, std::memory_order_relaxed);
    completed_calls.store(0, std::memory_order_relaxed);
    matched_calls.store(0, std::memory_order_relaxed);
    injected_calls.store(0, std::memory_order_relaxed);
  }

  template <class RealCall>
  [[nodiscard]] CUresult invoke(void const* handle, RealCall&& real_call) noexcept
  {
    total_calls.fetch_add(1, std::memory_order_relaxed);
    auto const finish = [&](CUresult rc) noexcept {
      completed_calls.fetch_add(1, std::memory_order_release);
      return rc;
    };
    auto const filter = target_handle.load(std::memory_order_acquire);
    if (filter != 0 && reinterpret_cast<std::uintptr_t>(handle) != filter) {
      return finish(real_call());
    }
    auto const call_num = matched_calls.fetch_add(1, std::memory_order_acq_rel) + 1;

    auto const err = static_cast<CUresult>(injected_error.load(std::memory_order_acquire));
    if (err == CUDA_SUCCESS) { return finish(real_call()); }

    auto const target_call = fail_on_call.load(std::memory_order_acquire);
    if (target_call != 0 && call_num != target_call) { return finish(real_call()); }

    auto rem = remaining_failures.load(std::memory_order_acquire);
    while (rem > 0) {
      if (remaining_failures.compare_exchange_weak(
            rem, rem - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        break;
      }
    }
    if (rem == 0) { return finish(real_call()); }

    if (call_real_first.load(std::memory_order_acquire)) { (void)real_call(); }
    injected_calls.fetch_add(1, std::memory_order_acq_rel);
    return finish(err);
  }
};

class ScopedCtxPushCurrentFault {
 public:
  ScopedCtxPushCurrentFault()
  {
    assert(_active == nullptr && "nested ScopedCtxPushCurrentFault is not supported");
    auto& cuda          = kvikio::cudaAPI::instance();
    _original           = cuda.CtxPushCurrent;
    _active             = this;
    cuda.CtxPushCurrent = &trampoline;
  }

  ~ScopedCtxPushCurrentFault()
  {
    kvikio::cudaAPI::instance().CtxPushCurrent = _original;
    _active                                    = nullptr;
  }

  ScopedCtxPushCurrentFault(ScopedCtxPushCurrentFault const&)            = delete;
  ScopedCtxPushCurrentFault& operator=(ScopedCtxPushCurrentFault const&) = delete;

  CudaFaultScript script{};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_hits{0};

 private:
  static CUresult CUDAAPI trampoline(CUcontext ctx)
  {
    auto* const self = _active;
    auto const w     = self->watch_ctx.load(std::memory_order_acquire);
    if (w != 0 && reinterpret_cast<std::uintptr_t>(ctx) == w) {
      self->watch_hits.fetch_add(1, std::memory_order_acq_rel);
    }
    return self->script.invoke(ctx, [&] { return self->_original(ctx); });
  }

  decltype(cuCtxPushCurrent)* _original{nullptr};
  inline static ScopedCtxPushCurrentFault* _active{nullptr};
};

class ScopedEventRecordFault {
 public:
  ScopedEventRecordFault()
  {
    assert(_active == nullptr && "nested ScopedEventRecordFault is not supported");
    auto& cuda       = kvikio::cudaAPI::instance();
    _original        = cuda.EventRecord;
    _active          = this;
    cuda.EventRecord = &trampoline;
  }

  ~ScopedEventRecordFault()
  {
    kvikio::cudaAPI::instance().EventRecord = _original;
    _active                                 = nullptr;
  }

  ScopedEventRecordFault(ScopedEventRecordFault const&)            = delete;
  ScopedEventRecordFault& operator=(ScopedEventRecordFault const&) = delete;

  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUevent ev, CUstream stream)
  {
    auto* const self = _active;
    return self->script.invoke(stream, [&] { return self->_original(ev, stream); });
  }

  decltype(cuEventRecord)* _original{nullptr};
  inline static ScopedEventRecordFault* _active{nullptr};
};

class ScopedEventQueryFault {
 public:
  ScopedEventQueryFault()
  {
    assert(_active == nullptr && "nested ScopedEventQueryFault is not supported");
    auto& cuda      = kvikio::cudaAPI::instance();
    _original       = cuda.EventQuery;
    _active         = this;
    cuda.EventQuery = &trampoline;
  }

  ~ScopedEventQueryFault()
  {
    kvikio::cudaAPI::instance().EventQuery = _original;
    _active                                = nullptr;
  }

  ScopedEventQueryFault(ScopedEventQueryFault const&)            = delete;
  ScopedEventQueryFault& operator=(ScopedEventQueryFault const&) = delete;

  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUevent ev)
  {
    auto* const self = _active;
    return self->script.invoke(ev, [&] { return self->_original(ev); });
  }

  decltype(cuEventQuery)* _original{nullptr};
  inline static ScopedEventQueryFault* _active{nullptr};
};

class ScopedStreamQueryFault {
 public:
  ScopedStreamQueryFault()
  {
    assert(_active == nullptr && "nested ScopedStreamQueryFault is not supported");
    auto& cuda       = kvikio::cudaAPI::instance();
    _original        = cuda.StreamQuery;
    _active          = this;
    cuda.StreamQuery = &trampoline;
  }

  ~ScopedStreamQueryFault()
  {
    kvikio::cudaAPI::instance().StreamQuery = _original;
    _active                                 = nullptr;
  }

  ScopedStreamQueryFault(ScopedStreamQueryFault const&)            = delete;
  ScopedStreamQueryFault& operator=(ScopedStreamQueryFault const&) = delete;

  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUstream stream)
  {
    auto* const self = _active;
    return self->script.invoke(stream, [&] { return self->_original(stream); });
  }

  decltype(cuStreamQuery)* _original{nullptr};
  inline static ScopedStreamQueryFault* _active{nullptr};
};

/// Lock-free observer checking whether any observed H2D source pointer falls inside `[begin, end)`.
struct SrcRangeObserver {
  std::atomic<std::uintptr_t> forbidden_begin{0};
  std::atomic<std::uintptr_t> forbidden_end{0};
  std::atomic<bool> saw_forbidden{false};

  void set_forbidden_range(void const* ptr, std::size_t bytes) noexcept
  {
    auto const base = reinterpret_cast<std::uintptr_t>(ptr);
    forbidden_begin.store(base, std::memory_order_relaxed);
    forbidden_end.store(base + bytes, std::memory_order_release);
    saw_forbidden.store(false, std::memory_order_relaxed);
  }

  void observe(CUdeviceptr src, std::size_t bytes) noexcept
  {
    auto const end = forbidden_end.load(std::memory_order_acquire);
    if (end == 0 || bytes == 0) { return; }
    auto const begin = forbidden_begin.load(std::memory_order_relaxed);
    auto const s     = static_cast<std::uintptr_t>(src);
    if (s < end && s + bytes > begin) { saw_forbidden.store(true, std::memory_order_release); }
  }
};

class ScopedCtxPopCurrentFault {
 public:
  ScopedCtxPopCurrentFault()
  {
    assert(_active == nullptr && "nested ScopedCtxPopCurrentFault is not supported");
    auto& cuda         = kvikio::cudaAPI::instance();
    _original          = cuda.CtxPopCurrent;
    _active            = this;
    cuda.CtxPopCurrent = &trampoline;
  }

  ~ScopedCtxPopCurrentFault()
  {
    kvikio::cudaAPI::instance().CtxPopCurrent = _original;
    _active                                   = nullptr;
  }

  ScopedCtxPopCurrentFault(ScopedCtxPopCurrentFault const&)            = delete;
  ScopedCtxPopCurrentFault& operator=(ScopedCtxPopCurrentFault const&) = delete;

  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUcontext* pctx)
  {
    auto* const self = _active;
    CUcontext cur{nullptr};
    (void)kvikio::cudaAPI::instance().CtxGetCurrent(&cur);
    return self->script.invoke(cur, [&] { return self->_original(pctx); });
  }

  decltype(cuCtxPopCurrent)* _original{nullptr};
  inline static ScopedCtxPopCurrentFault* _active{nullptr};
};

class ScopedCtxSetCurrentFault {
 public:
  ScopedCtxSetCurrentFault()
  {
    assert(_active == nullptr && "nested ScopedCtxSetCurrentFault is not supported");
    auto& cuda         = kvikio::cudaAPI::instance();
    _original          = cuda.CtxSetCurrent;
    _active            = this;
    cuda.CtxSetCurrent = &trampoline;
  }

  ~ScopedCtxSetCurrentFault()
  {
    kvikio::cudaAPI::instance().CtxSetCurrent = _original;
    _active                                   = nullptr;
  }

  ScopedCtxSetCurrentFault(ScopedCtxSetCurrentFault const&)            = delete;
  ScopedCtxSetCurrentFault& operator=(ScopedCtxSetCurrentFault const&) = delete;

  CudaFaultScript script{};
  /// Optional fault script applied specifically to `cuCtxSetCurrent(nullptr)` calls when armed.
  CudaFaultScript null_script{};
  std::atomic<std::size_t> null_total_calls{0};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_hits{0};

 private:
  static CUresult CUDAAPI trampoline(CUcontext ctx)
  {
    auto* const self = _active;
    if (ctx == nullptr) { self->null_total_calls.fetch_add(1, std::memory_order_acq_rel); }
    auto const w = self->watch_ctx.load(std::memory_order_acquire);
    if (w != 0 && reinterpret_cast<std::uintptr_t>(ctx) == w) {
      self->watch_hits.fetch_add(1, std::memory_order_acq_rel);
    }
    if (ctx == nullptr && static_cast<CUresult>(self->null_script.injected_error.load(
                            std::memory_order_acquire)) != CUDA_SUCCESS) {
      return self->null_script.invoke(ctx, [&] { return self->_original(ctx); });
    }
    return self->script.invoke(ctx, [&] { return self->_original(ctx); });
  }

  decltype(cuCtxSetCurrent)* _original{nullptr};
  inline static ScopedCtxSetCurrentFault* _active{nullptr};
};

class ScopedDeviceGetFault {
 public:
  ScopedDeviceGetFault()
  {
    assert(_active == nullptr && "nested ScopedDeviceGetFault is not supported");
    auto& cuda     = kvikio::cudaAPI::instance();
    _original      = cuda.DeviceGet;
    _active        = this;
    cuda.DeviceGet = &trampoline;
  }

  ~ScopedDeviceGetFault()
  {
    kvikio::cudaAPI::instance().DeviceGet = _original;
    _active                               = nullptr;
  }

  ScopedDeviceGetFault(ScopedDeviceGetFault const&)            = delete;
  ScopedDeviceGetFault& operator=(ScopedDeviceGetFault const&) = delete;

  [[nodiscard]] static int last_ordinal_on_thread() noexcept { return _last_ordinal; }

  /// Optional ordinal alias: when `ordinal == remap_from` (>= 0), forward `remap_to` to the real
  /// `cuDeviceGet` so single-GPU tests can exercise genuine multi-device context cache switching.
  std::atomic<int> remap_from{-1};
  std::atomic<int> remap_to{0};
  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUdevice* device, int ordinal)
  {
    auto* const self = _active;
    _last_ordinal    = ordinal;
    return self->script.invoke(
      reinterpret_cast<void const*>(static_cast<std::uintptr_t>(ordinal)), [&] {
        int const from = self->remap_from.load(std::memory_order_acquire);
        int const target =
          (from >= 0 && ordinal == from) ? self->remap_to.load(std::memory_order_relaxed) : ordinal;
        return self->_original(device, target);
      });
  }

  decltype(cuDeviceGet)* _original{nullptr};
  inline static ScopedDeviceGetFault* _active{nullptr};
  inline static thread_local int _last_ordinal{-1};
};

class ScopedDevicePrimaryCtxRetainFault {
 public:
  ScopedDevicePrimaryCtxRetainFault()
  {
    assert(_active == nullptr && "nested ScopedDevicePrimaryCtxRetainFault is not supported");
    auto& cuda                  = kvikio::cudaAPI::instance();
    _original                   = cuda.DevicePrimaryCtxRetain;
    _active                     = this;
    cuda.DevicePrimaryCtxRetain = &trampoline;
  }

  ~ScopedDevicePrimaryCtxRetainFault()
  {
    kvikio::cudaAPI::instance().DevicePrimaryCtxRetain = _original;
    _active                                            = nullptr;
  }

  ScopedDevicePrimaryCtxRetainFault(ScopedDevicePrimaryCtxRetainFault const&)            = delete;
  ScopedDevicePrimaryCtxRetainFault& operator=(ScopedDevicePrimaryCtxRetainFault const&) = delete;

  /// Optional per-ordinal context substitution (paired with `ScopedDeviceGetFault`) so single-GPU
  /// tests can assign two distinct real `CUcontext` handles to synthetic ordinals while keeping
  /// underlying primary-context retain/release refcounts 1:1 balanced.
  std::atomic<int> override_ordinal{-1};
  std::atomic<std::uintptr_t> override_ctx{0};
  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUcontext* pctx, CUdevice dev)
  {
    auto* const self = _active;
    return self->script.invoke(
      reinterpret_cast<void const*>(static_cast<std::uintptr_t>(dev)), [&] {
        auto const rc = self->_original(pctx, dev);
        int const ord = self->override_ordinal.load(std::memory_order_acquire);
        if (rc == CUDA_SUCCESS && pctx != nullptr && ord >= 0 &&
            ScopedDeviceGetFault::last_ordinal_on_thread() == ord) {
          auto const ov = self->override_ctx.load(std::memory_order_relaxed);
          if (ov != 0) { *pctx = reinterpret_cast<CUcontext>(ov); }
        }
        return rc;
      });
  }

  decltype(cuDevicePrimaryCtxRetain)* _original{nullptr};
  inline static ScopedDevicePrimaryCtxRetainFault* _active{nullptr};
};

class ScopedDevicePrimaryCtxReleaseFault {
 public:
  ScopedDevicePrimaryCtxReleaseFault()
  {
    assert(_active == nullptr && "nested ScopedDevicePrimaryCtxReleaseFault is not supported");
    auto& cuda                   = kvikio::cudaAPI::instance();
    _original                    = cuda.DevicePrimaryCtxRelease;
    _active                      = this;
    cuda.DevicePrimaryCtxRelease = &trampoline;
  }

  ~ScopedDevicePrimaryCtxReleaseFault()
  {
    kvikio::cudaAPI::instance().DevicePrimaryCtxRelease = _original;
    _active                                             = nullptr;
  }

  ScopedDevicePrimaryCtxReleaseFault(ScopedDevicePrimaryCtxReleaseFault const&)            = delete;
  ScopedDevicePrimaryCtxReleaseFault& operator=(ScopedDevicePrimaryCtxReleaseFault const&) = delete;

  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUdevice dev)
  {
    auto* const self = _active;
    return self->script.invoke(reinterpret_cast<void const*>(static_cast<std::uintptr_t>(dev)),
                               [&] { return self->_original(dev); });
  }

  decltype(cuDevicePrimaryCtxRelease)* _original{nullptr};
  inline static ScopedDevicePrimaryCtxReleaseFault* _active{nullptr};
};

class ScopedEventCreateFault {
 public:
  ScopedEventCreateFault()
  {
    assert(_active == nullptr && "nested ScopedEventCreateFault is not supported");
    auto& cuda       = kvikio::cudaAPI::instance();
    _original        = cuda.EventCreate;
    _active          = this;
    cuda.EventCreate = &trampoline;
  }

  ~ScopedEventCreateFault()
  {
    kvikio::cudaAPI::instance().EventCreate = _original;
    _active                                 = nullptr;
  }

  ScopedEventCreateFault(ScopedEventCreateFault const&)            = delete;
  ScopedEventCreateFault& operator=(ScopedEventCreateFault const&) = delete;

  CudaFaultScript script{};
  std::atomic<std::uintptr_t> last_ctx{0};
  std::atomic<int> last_device{-1};
  std::atomic<int> last_rc{static_cast<int>(CUDA_SUCCESS)};
  std::atomic<std::size_t> success_calls{0};
  std::atomic<std::uintptr_t> last_success_ctx{0};
  std::atomic<int> last_success_device{-1};
  std::atomic<std::size_t> null_ctx_calls{0};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_ctx_hits{0};
  std::atomic<std::uintptr_t> last_created_event{0};

 private:
  static CUresult CUDAAPI trampoline(CUevent* ph_event, unsigned int flags)
  {
    auto* const self = _active;
    auto& cuda       = kvikio::cudaAPI::instance();
    CUcontext cur{nullptr};
    (void)cuda.CtxGetCurrent(&cur);
    auto const w = self->watch_ctx.load(std::memory_order_acquire);
    if (w != 0 && reinterpret_cast<std::uintptr_t>(cur) == w) {
      self->watch_ctx_hits.fetch_add(1, std::memory_order_acq_rel);
    }
    int cur_dev_val = -1;
    if (cur != nullptr) {
      CUdevice dev{0};
      if (cuda.CtxGetDevice(&dev) == CUDA_SUCCESS) { cur_dev_val = static_cast<int>(dev); }
    } else {
      self->null_ctx_calls.fetch_add(1, std::memory_order_relaxed);
    }
    self->last_ctx.store(reinterpret_cast<std::uintptr_t>(cur), std::memory_order_relaxed);
    self->last_device.store(cur_dev_val, std::memory_order_relaxed);
    auto const rc = self->script.invoke(cur, [&] { return self->_original(ph_event, flags); });
    self->last_rc.store(static_cast<int>(rc), std::memory_order_release);
    if (rc == CUDA_SUCCESS) {
      if (ph_event != nullptr) {
        self->last_created_event.store(reinterpret_cast<std::uintptr_t>(*ph_event),
                                       std::memory_order_release);
      }
      self->last_success_ctx.store(reinterpret_cast<std::uintptr_t>(cur),
                                   std::memory_order_relaxed);
      self->last_success_device.store(cur_dev_val, std::memory_order_relaxed);
      self->success_calls.fetch_add(1, std::memory_order_release);
    }
    return rc;
  }

  decltype(cuEventCreate)* _original{nullptr};
  inline static ScopedEventCreateFault* _active{nullptr};
};

class ScopedMemHostGetDevicePointerFault {
 public:
  ScopedMemHostGetDevicePointerFault()
  {
    assert(_active == nullptr && "nested ScopedMemHostGetDevicePointerFault is not supported");
    auto& cuda                   = kvikio::cudaAPI::instance();
    _original                    = cuda.MemHostGetDevicePointer;
    _active                      = this;
    cuda.MemHostGetDevicePointer = &trampoline;
  }

  ~ScopedMemHostGetDevicePointerFault()
  {
    kvikio::cudaAPI::instance().MemHostGetDevicePointer = _original;
    _active                                             = nullptr;
  }

  ScopedMemHostGetDevicePointerFault(ScopedMemHostGetDevicePointerFault const&)            = delete;
  ScopedMemHostGetDevicePointerFault& operator=(ScopedMemHostGetDevicePointerFault const&) = delete;

  /// When non-zero and `host_ptr >= perturb_from` (and `< perturb_end` when `perturb_end != 0`),
  /// add `perturb_delta` to the returned device pointer to simulate discontinuous device mappings
  /// across stitched registrations without perturbing unrelated staging buffers.
  std::atomic<std::uintptr_t> perturb_from{0};
  std::atomic<std::uintptr_t> perturb_end{0};
  std::atomic<std::uintptr_t> perturb_delta{0};
  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUdeviceptr* pdptr, void* p, unsigned int flags)
  {
    auto* const self = _active;
    return self->script.invoke(p, [&] {
      auto const rc   = self->_original(pdptr, p, flags);
      auto const from = self->perturb_from.load(std::memory_order_acquire);
      auto const end  = self->perturb_end.load(std::memory_order_acquire);
      auto const addr = reinterpret_cast<std::uintptr_t>(p);
      if (rc == CUDA_SUCCESS && pdptr != nullptr && from != 0 && addr >= from &&
          (end == 0 || addr < end)) {
        *pdptr += static_cast<CUdeviceptr>(self->perturb_delta.load(std::memory_order_relaxed));
      }
      return rc;
    });
  }

  decltype(cuMemHostGetDevicePointer)* _original{nullptr};
  inline static ScopedMemHostGetDevicePointerFault* _active{nullptr};
};

class ScopedMemHostGetFlagsFault {
 public:
  ScopedMemHostGetFlagsFault()
  {
    assert(_active == nullptr && "nested ScopedMemHostGetFlagsFault is not supported");
    auto& cuda           = kvikio::cudaAPI::instance();
    _original            = cuda.MemHostGetFlags;
    _active              = this;
    cuda.MemHostGetFlags = &trampoline;
  }

  ~ScopedMemHostGetFlagsFault()
  {
    kvikio::cudaAPI::instance().MemHostGetFlags = _original;
    _active                                     = nullptr;
  }

  ScopedMemHostGetFlagsFault(ScopedMemHostGetFlagsFault const&)            = delete;
  ScopedMemHostGetFlagsFault& operator=(ScopedMemHostGetFlagsFault const&) = delete;

  /// When non-zero and `host_ptr >= clear_from`, clear `clear_mask` bits from the returned flags
  /// (e.g., to simulate non-DEVICEMAP pages on UVA systems where CUDA implicitly sets DEVICEMAP).
  std::atomic<std::uintptr_t> clear_from{0};
  std::atomic<unsigned int> clear_mask{0};
  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(unsigned int* pflags, void* p)
  {
    auto* const self = _active;
    return self->script.invoke(p, [&] {
      auto const rc   = self->_original(pflags, p);
      auto const from = self->clear_from.load(std::memory_order_acquire);
      if (rc == CUDA_SUCCESS && pflags != nullptr && from != 0 &&
          reinterpret_cast<std::uintptr_t>(p) >= from) {
        *pflags &= ~self->clear_mask.load(std::memory_order_relaxed);
      }
      return rc;
    });
  }

  decltype(cuMemHostGetFlags)* _original{nullptr};
  inline static ScopedMemHostGetFlagsFault* _active{nullptr};
};

class ScopedStreamIsCapturingFault {
 public:
  ScopedStreamIsCapturingFault()
  {
    assert(_active == nullptr && "nested ScopedStreamIsCapturingFault is not supported");
    auto& cuda             = kvikio::cudaAPI::instance();
    _original              = cuda.StreamIsCapturing;
    _active                = this;
    cuda.StreamIsCapturing = &trampoline;
  }

  ~ScopedStreamIsCapturingFault()
  {
    kvikio::cudaAPI::instance().StreamIsCapturing = _original;
    _active                                       = nullptr;
  }

  ScopedStreamIsCapturingFault(ScopedStreamIsCapturingFault const&)            = delete;
  ScopedStreamIsCapturingFault& operator=(ScopedStreamIsCapturingFault const&) = delete;

  /// When `>= 0` and the real call returns `CUDA_SUCCESS`, overwrite `*capture_status` for
  /// streams matching `script.target_handle` (or any stream when `target_handle == 0`).
  std::atomic<int> override_status{-1};
  CudaFaultScript script{};

 private:
  static CUresult CUDAAPI trampoline(CUstream stream, CUstreamCaptureStatus* capture_status)
  {
    auto* const self   = _active;
    auto const filter  = self->script.target_handle.load(std::memory_order_acquire);
    bool const matches = (filter == 0 || reinterpret_cast<std::uintptr_t>(stream) == filter);
    return self->script.invoke(stream, [&] {
      auto const rc = self->_original(stream, capture_status);
      int const ov  = self->override_status.load(std::memory_order_acquire);
      if (rc == CUDA_SUCCESS && matches && ov >= 0 && capture_status != nullptr) {
        *capture_status = static_cast<CUstreamCaptureStatus>(ov);
      }
      return rc;
    });
  }

  decltype(cuStreamIsCapturing)* _original{nullptr};
  inline static ScopedStreamIsCapturingFault* _active{nullptr};
};

class ScopedMemcpyAsyncFault {
 public:
  ScopedMemcpyAsyncFault()
  {
    assert(_active == nullptr && "nested ScopedMemcpyAsyncFault is not supported");
    auto& cuda       = kvikio::cudaAPI::instance();
    _original        = cuda.MemcpyAsync;
    _active          = this;
    cuda.MemcpyAsync = &trampoline;
  }

  ~ScopedMemcpyAsyncFault()
  {
    kvikio::cudaAPI::instance().MemcpyAsync = _original;
    _active                                 = nullptr;
  }

  ScopedMemcpyAsyncFault(ScopedMemcpyAsyncFault const&)            = delete;
  ScopedMemcpyAsyncFault& operator=(ScopedMemcpyAsyncFault const&) = delete;

  CudaFaultScript script{};
  SrcRangeObserver src_observer{};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_ctx_hits{0};
  std::atomic<std::uintptr_t> last_ctx{0};
  std::atomic<std::uintptr_t> last_stream{0};

 private:
  static CUresult CUDAAPI trampoline(CUdeviceptr dst,
                                     CUdeviceptr src,
                                     std::size_t bytes,
                                     CUstream stream)
  {
    auto* const self = _active;
    CUcontext cur{nullptr};
    (void)kvikio::cudaAPI::instance().CtxGetCurrent(&cur);
    auto const cur_addr = reinterpret_cast<std::uintptr_t>(cur);
    self->last_ctx.store(cur_addr, std::memory_order_release);
    self->last_stream.store(reinterpret_cast<std::uintptr_t>(stream), std::memory_order_release);
    auto const w = self->watch_ctx.load(std::memory_order_acquire);
    if (w != 0 && cur_addr == w) { self->watch_ctx_hits.fetch_add(1, std::memory_order_acq_rel); }
    self->src_observer.observe(src, bytes);
    return self->script.invoke(stream, [&] { return self->_original(dst, src, bytes, stream); });
  }

  decltype(cuMemcpyAsync)* _original{nullptr};
  inline static ScopedMemcpyAsyncFault* _active{nullptr};
};

class ScopedMemcpyBatchAsyncFault {
 public:
  ScopedMemcpyBatchAsyncFault() : _original{kvikio::cudaAPI::instance().MemcpyBatchAsync}
  {
#if CUDA_VERSION >= 12080
    if (!_original) { return; }
    auto* const script_ptr = &script;
    auto* const obs_ptr    = &src_observer;
    auto* const orig_ptr   = &_original;
#if CUDA_VERSION >= 13000
    kvikio::cudaAPI::instance().MemcpyBatchAsync.set(
      [script_ptr, obs_ptr, orig_ptr](CUdeviceptr* dsts,
                                      CUdeviceptr* srcs,
                                      std::size_t* sizes,
                                      std::size_t num_copies,
                                      CUmemcpyAttributes* attrs,
                                      std::size_t* attrs_idxs,
                                      std::size_t num_attrs,
                                      CUstream stream) -> CUresult {
        for (std::size_t i = 0; i < num_copies; ++i) {
          obs_ptr->observe(srcs[i], sizes[i]);
        }
        return script_ptr->invoke(stream, [&] {
          return (*orig_ptr)(dsts, srcs, sizes, num_copies, attrs, attrs_idxs, num_attrs, stream);
        });
      });
#else
    kvikio::cudaAPI::instance().MemcpyBatchAsync.set(
      [script_ptr, obs_ptr, orig_ptr](CUdeviceptr* dsts,
                                      CUdeviceptr* srcs,
                                      std::size_t* sizes,
                                      std::size_t num_copies,
                                      CUmemcpyAttributes* attrs,
                                      std::size_t* attrs_idxs,
                                      std::size_t num_attrs,
                                      std::size_t* fail_idx,
                                      CUstream stream) -> CUresult {
        for (std::size_t i = 0; i < num_copies; ++i) {
          obs_ptr->observe(srcs[i], sizes[i]);
        }
        return script_ptr->invoke(stream, [&] {
          return (*orig_ptr)(
            dsts, srcs, sizes, num_copies, attrs, attrs_idxs, num_attrs, fail_idx, stream);
        });
      });
#endif
#endif
  }

  ~ScopedMemcpyBatchAsyncFault() { kvikio::cudaAPI::instance().MemcpyBatchAsync = _original; }

  ScopedMemcpyBatchAsyncFault(ScopedMemcpyBatchAsyncFault const&)            = delete;
  ScopedMemcpyBatchAsyncFault& operator=(ScopedMemcpyBatchAsyncFault const&) = delete;

  [[nodiscard]] bool has_batch_api() const noexcept { return static_cast<bool>(_original); }

  /// Temporarily clear `MemcpyBatchAsync` so the reactor falls back to `cuMemcpyAsync` loops.
  void disable_batch_api() { kvikio::cudaAPI::instance().MemcpyBatchAsync.reset(); }

  CudaFaultScript script{};
  SrcRangeObserver src_observer{};

 private:
  kvikio::detail::AnyCallable _original{};
};

/// Deterministic per-destination event-completion hold for single-worker interleaving tests.
/// Matches H2D copies by destination GPU address, binds their recorded `CUevent`, and returns
/// `CUDA_ERROR_NOT_READY` from `cuEventQuery` until the test atomically calls `release(idx)`.
class ScopedEventHoldFault {
 public:
  static constexpr std::size_t max_entries = 8;

  struct Entry {
    std::atomic<std::uintptr_t> dst_addr{0};
    std::atomic<std::uintptr_t> event_handle{0};
    std::atomic<bool> released{true};
    std::atomic<std::size_t> held_queries{0};
  };

  ScopedEventHoldFault() : _orig_batch{kvikio::cudaAPI::instance().MemcpyBatchAsync}
  {
    assert(_active == nullptr && "nested ScopedEventHoldFault is not supported");
    auto& cuda       = kvikio::cudaAPI::instance();
    _orig_memcpy     = cuda.MemcpyAsync;
    _orig_record     = cuda.EventRecord;
    _orig_query      = cuda.EventQuery;
    _active          = this;
    cuda.MemcpyAsync = &memcpy_trampoline;
    cuda.EventRecord = &record_trampoline;
    cuda.EventQuery  = &query_trampoline;
#if CUDA_VERSION >= 12080
    if (_orig_batch) {
      auto* const self     = this;
      auto* const orig_ptr = &_orig_batch;
#if CUDA_VERSION >= 13000
      cuda.MemcpyBatchAsync.set([self, orig_ptr](CUdeviceptr* dsts,
                                                 CUdeviceptr* srcs,
                                                 std::size_t* sizes,
                                                 std::size_t num_copies,
                                                 CUmemcpyAttributes* attrs,
                                                 std::size_t* attrs_idxs,
                                                 std::size_t num_attrs,
                                                 CUstream stream) -> CUresult {
        self->tag_batch_dsts(dsts, num_copies);
        return (*orig_ptr)(dsts, srcs, sizes, num_copies, attrs, attrs_idxs, num_attrs, stream);
      });
#else
      cuda.MemcpyBatchAsync.set([self, orig_ptr](CUdeviceptr* dsts,
                                                 CUdeviceptr* srcs,
                                                 std::size_t* sizes,
                                                 std::size_t num_copies,
                                                 CUmemcpyAttributes* attrs,
                                                 std::size_t* attrs_idxs,
                                                 std::size_t num_attrs,
                                                 std::size_t* fail_idx,
                                                 CUstream stream) -> CUresult {
        self->tag_batch_dsts(dsts, num_copies);
        return (*orig_ptr)(
          dsts, srcs, sizes, num_copies, attrs, attrs_idxs, num_attrs, fail_idx, stream);
      });
#endif
    }
#endif
  }

  ~ScopedEventHoldFault()
  {
    release_all();
    auto& cuda            = kvikio::cudaAPI::instance();
    cuda.MemcpyBatchAsync = _orig_batch;
    cuda.MemcpyAsync      = _orig_memcpy;
    cuda.EventRecord      = _orig_record;
    cuda.EventQuery       = _orig_query;
    _active               = nullptr;
  }

  ScopedEventHoldFault(ScopedEventHoldFault const&)            = delete;
  ScopedEventHoldFault& operator=(ScopedEventHoldFault const&) = delete;

  void hold_destination(std::size_t idx, void const* dst) noexcept
  {
    assert(idx < max_entries);
    entries[idx].event_handle.store(0, std::memory_order_relaxed);
    entries[idx].held_queries.store(0, std::memory_order_relaxed);
    entries[idx].released.store(false, std::memory_order_relaxed);
    entries[idx].dst_addr.store(reinterpret_cast<std::uintptr_t>(dst), std::memory_order_release);
  }

  void release(std::size_t idx) noexcept
  {
    assert(idx < max_entries);
    entries[idx].released.store(true, std::memory_order_release);
  }

  void release_all() noexcept
  {
    for (auto& e : entries) {
      e.released.store(true, std::memory_order_release);
    }
  }

  std::array<Entry, max_entries> entries{};

 private:
  void tag_single_dst(CUdeviceptr dst) noexcept
  {
    auto const addr = static_cast<std::uintptr_t>(dst);
    for (std::size_t i = 0; i < max_entries; ++i) {
      if (entries[i].dst_addr.load(std::memory_order_acquire) == addr) {
        _pending_idx.store(static_cast<int>(i), std::memory_order_release);
        return;
      }
    }
  }

  void tag_batch_dsts(CUdeviceptr const* dsts, std::size_t num_copies) noexcept
  {
    _pending_idx.store(-1, std::memory_order_release);
    for (std::size_t k = 0; k < num_copies; ++k) {
      tag_single_dst(dsts[k]);
      if (_pending_idx.load(std::memory_order_acquire) >= 0) { return; }
    }
  }

  static CUresult CUDAAPI memcpy_trampoline(CUdeviceptr dst,
                                            CUdeviceptr src,
                                            std::size_t bytes,
                                            CUstream stream)
  {
    auto* const self = _active;
    self->tag_single_dst(dst);
    return self->_orig_memcpy(dst, src, bytes, stream);
  }

  static CUresult CUDAAPI record_trampoline(CUevent ev, CUstream stream)
  {
    auto* const self = _active;
    int const idx    = self->_pending_idx.exchange(-1, std::memory_order_acq_rel);
    auto const rc    = self->_orig_record(ev, stream);
    if (rc == CUDA_SUCCESS && idx >= 0 && static_cast<std::size_t>(idx) < max_entries) {
      self->entries[static_cast<std::size_t>(idx)].event_handle.store(
        reinterpret_cast<std::uintptr_t>(ev), std::memory_order_release);
    }
    return rc;
  }

  static CUresult CUDAAPI query_trampoline(CUevent ev)
  {
    auto* const self = _active;
    auto const key   = reinterpret_cast<std::uintptr_t>(ev);
    for (auto& e : self->entries) {
      if (e.event_handle.load(std::memory_order_acquire) == key &&
          !e.released.load(std::memory_order_acquire)) {
        e.held_queries.fetch_add(1, std::memory_order_acq_rel);
        return CUDA_ERROR_NOT_READY;
      }
    }
    return self->_orig_query(ev);
  }

  std::atomic<int> _pending_idx{-1};
  kvikio::detail::AnyCallable _orig_batch{};
  decltype(cuMemcpyAsync)* _orig_memcpy{nullptr};
  decltype(cuEventRecord)* _orig_record{nullptr};
  decltype(cuEventQuery)* _orig_query{nullptr};
  inline static ScopedEventHoldFault* _active{nullptr};
};

class ScopedEventDestroyObserver {
 public:
  ScopedEventDestroyObserver()
  {
    assert(_active == nullptr && "nested ScopedEventDestroyObserver is not supported");
    auto& cuda        = kvikio::cudaAPI::instance();
    _original         = cuda.EventDestroy;
    _active           = this;
    cuda.EventDestroy = &trampoline;
  }

  ~ScopedEventDestroyObserver()
  {
    kvikio::cudaAPI::instance().EventDestroy = _original;
    _active                                  = nullptr;
  }

  ScopedEventDestroyObserver(ScopedEventDestroyObserver const&)            = delete;
  ScopedEventDestroyObserver& operator=(ScopedEventDestroyObserver const&) = delete;

  std::atomic<std::size_t> total_calls{0};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_ctx_hits{0};
  std::atomic<std::uintptr_t> watch_event{0};
  std::atomic<std::size_t> watch_event_hits{0};

 private:
  static CUresult CUDAAPI trampoline(CUevent ev)
  {
    auto* const self = _active;
    self->total_calls.fetch_add(1, std::memory_order_acq_rel);
    CUcontext cur{nullptr};
    (void)kvikio::cudaAPI::instance().CtxGetCurrent(&cur);
    auto const wc = self->watch_ctx.load(std::memory_order_acquire);
    if (wc != 0 && reinterpret_cast<std::uintptr_t>(cur) == wc) {
      self->watch_ctx_hits.fetch_add(1, std::memory_order_acq_rel);
    }
    auto const we = self->watch_event.load(std::memory_order_acquire);
    if (we != 0 && reinterpret_cast<std::uintptr_t>(ev) == we) {
      self->watch_event_hits.fetch_add(1, std::memory_order_acq_rel);
    }
    return self->_original(ev);
  }

  decltype(cuEventDestroy)* _original{nullptr};
  inline static ScopedEventDestroyObserver* _active{nullptr};
};

}  // namespace kvikio::test
