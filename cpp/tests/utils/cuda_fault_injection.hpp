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
#include <type_traits>
#include <utility>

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
  std::atomic<int> injected_error{static_cast<int>(CUDA_SUCCESS)};
  std::atomic<std::uintptr_t> target_handle{0};
  std::atomic<std::size_t> fail_on_call{0};
  std::atomic<std::int64_t> remaining_failures{-1};
  std::atomic<bool> call_real_first{false};
  std::atomic<std::size_t> total_calls{0};
  std::atomic<std::size_t> completed_calls{0};
  std::atomic<std::size_t> matched_calls{0};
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

/// RAII guard hooking a plain function-pointer member of `kvikio::cudaAPI`.
/// Declare as the LAST member of the owner struct so every member's lifetime begins before
/// the trampoline is installed and ends only after the original pointer is restored.
template <auto MemberPtr, class Owner>
class CudaApiHookGuard {
 public:
  explicit CudaApiHookGuard(Owner* owner)
  {
    assert(_active == nullptr && "nested CUDA shim hook is not supported");
    auto& slot = kvikio::cudaAPI::instance().*MemberPtr;
    _original  = slot;
    _active    = owner;
    slot       = &Owner::trampoline;
  }

  ~CudaApiHookGuard()
  {
    kvikio::cudaAPI::instance().*MemberPtr = _original;
    _active                                = nullptr;
  }

  CudaApiHookGuard(CudaApiHookGuard const&)            = delete;
  CudaApiHookGuard& operator=(CudaApiHookGuard const&) = delete;

  using FnPtr = std::remove_reference_t<decltype(std::declval<kvikio::cudaAPI&>().*MemberPtr)>;

  [[nodiscard]] FnPtr original() const noexcept { return _original; }
  [[nodiscard]] static Owner* active() noexcept { return _active; }

 private:
  FnPtr _original{nullptr};
  inline static Owner* _active{nullptr};
};

struct ScopedCtxPushCurrentFault {
  CudaFaultScript script{};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_hits{0};

  static CUresult CUDAAPI trampoline(CUcontext ctx)
  {
    auto* const self = Hook::active();
    auto const w     = self->watch_ctx.load(std::memory_order_acquire);
    if (w != 0 && reinterpret_cast<std::uintptr_t>(ctx) == w) {
      self->watch_hits.fetch_add(1, std::memory_order_acq_rel);
    }
    return self->script.invoke(ctx, [&] { return self->_hook.original()(ctx); });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::CtxPushCurrent, ScopedCtxPushCurrentFault>;
  Hook _hook{this};
};

struct ScopedCtxPopCurrentFault {
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(CUcontext* pctx)
  {
    auto* const self = Hook::active();
    CUcontext cur{nullptr};
    (void)kvikio::cudaAPI::instance().CtxGetCurrent(&cur);
    return self->script.invoke(cur, [&] { return self->_hook.original()(pctx); });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::CtxPopCurrent, ScopedCtxPopCurrentFault>;
  Hook _hook{this};
};

struct ScopedCtxSetCurrentFault {
  CudaFaultScript script{};
  /// Optional fault script applied specifically to `cuCtxSetCurrent(nullptr)` calls when armed.
  CudaFaultScript null_script{};
  std::atomic<std::size_t> null_total_calls{0};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_hits{0};

  static CUresult CUDAAPI trampoline(CUcontext ctx)
  {
    auto* const self = Hook::active();
    if (ctx == nullptr) { self->null_total_calls.fetch_add(1, std::memory_order_acq_rel); }
    auto const w = self->watch_ctx.load(std::memory_order_acquire);
    if (w != 0 && reinterpret_cast<std::uintptr_t>(ctx) == w) {
      self->watch_hits.fetch_add(1, std::memory_order_acq_rel);
    }
    if (ctx == nullptr && static_cast<CUresult>(self->null_script.injected_error.load(
                            std::memory_order_acquire)) != CUDA_SUCCESS) {
      return self->null_script.invoke(ctx, [&] { return self->_hook.original()(ctx); });
    }
    return self->script.invoke(ctx, [&] { return self->_hook.original()(ctx); });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::CtxSetCurrent, ScopedCtxSetCurrentFault>;
  Hook _hook{this};
};

struct ScopedEventRecordFault {
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(CUevent ev, CUstream stream)
  {
    auto* const self = Hook::active();
    return self->script.invoke(stream, [&] { return self->_hook.original()(ev, stream); });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::EventRecord, ScopedEventRecordFault>;
  Hook _hook{this};
};

struct ScopedEventQueryFault {
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(CUevent ev)
  {
    auto* const self = Hook::active();
    return self->script.invoke(ev, [&] { return self->_hook.original()(ev); });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::EventQuery, ScopedEventQueryFault>;
  Hook _hook{this};
};

struct ScopedStreamQueryFault {
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(CUstream stream)
  {
    auto* const self = Hook::active();
    return self->script.invoke(stream, [&] { return self->_hook.original()(stream); });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::StreamQuery, ScopedStreamQueryFault>;
  Hook _hook{this};
};

struct ScopedDeviceGetFault {
  [[nodiscard]] static int last_ordinal_on_thread() noexcept { return _last_ordinal; }

  /// Optional ordinal alias: when `ordinal == remap_from` (>= 0), forward `remap_to` to the real
  /// `cuDeviceGet` so single-GPU tests can exercise multi-ordinal context cache paths.
  std::atomic<int> remap_from{-1};
  std::atomic<int> remap_to{0};
  /// Optional range alias: when `remap_min_ordinal >= 0 && ordinal >= remap_min_ordinal`, forward
  /// `remap_to` to the real `cuDeviceGet` (for sparse/out-of-range ordinal tests).
  std::atomic<int> remap_min_ordinal{-1};
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(CUdevice* device, int ordinal)
  {
    auto* const self = Hook::active();
    _last_ordinal    = ordinal;
    return self->script.invoke(
      reinterpret_cast<void const*>(static_cast<std::uintptr_t>(ordinal)), [&] {
        int const from   = self->remap_from.load(std::memory_order_acquire);
        int const min_rd = self->remap_min_ordinal.load(std::memory_order_acquire);
        bool const alias = (from >= 0 && ordinal == from) || (min_rd >= 0 && ordinal >= min_rd);
        int const target = alias ? self->remap_to.load(std::memory_order_relaxed) : ordinal;
        return self->_hook.original()(device, target);
      });
  }

 private:
  inline static thread_local int _last_ordinal{-1};
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::DeviceGet, ScopedDeviceGetFault>;
  Hook _hook{this};
};

struct ScopedDevicePrimaryCtxRetainFault {
  std::atomic<int> override_ordinal{-1};
  std::atomic<std::uintptr_t> override_ctx{0};
  std::atomic<std::size_t> success_calls{0};
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(CUcontext* pctx, CUdevice dev)
  {
    auto* const self = Hook::active();
    auto const rc =
      self->script.invoke(reinterpret_cast<void const*>(static_cast<std::uintptr_t>(dev)), [&] {
        auto const r  = self->_hook.original()(pctx, dev);
        int const ord = self->override_ordinal.load(std::memory_order_acquire);
        if (r == CUDA_SUCCESS && pctx != nullptr && ord >= 0 &&
            ScopedDeviceGetFault::last_ordinal_on_thread() == ord) {
          auto const ov = self->override_ctx.load(std::memory_order_relaxed);
          if (ov != 0) { *pctx = reinterpret_cast<CUcontext>(ov); }
        }
        return r;
      });
    if (rc == CUDA_SUCCESS) { self->success_calls.fetch_add(1, std::memory_order_release); }
    return rc;
  }

 private:
  using Hook =
    CudaApiHookGuard<&kvikio::cudaAPI::DevicePrimaryCtxRetain, ScopedDevicePrimaryCtxRetainFault>;
  Hook _hook{this};
};

struct ScopedDevicePrimaryCtxReleaseFault {
  CudaFaultScript script{};
  std::atomic<int>* order_seq{nullptr};
  std::atomic<int> first_seq{0};
  std::atomic<int> last_seq{0};

  static CUresult CUDAAPI trampoline(CUdevice dev)
  {
    auto* const self = Hook::active();
    if (auto* const seq = self->order_seq; seq != nullptr) {
      int const s  = seq->fetch_add(1, std::memory_order_acq_rel) + 1;
      int expected = 0;
      (void)self->first_seq.compare_exchange_strong(expected, s, std::memory_order_acq_rel);
      self->last_seq.store(s, std::memory_order_release);
    }
    return self->script.invoke(reinterpret_cast<void const*>(static_cast<std::uintptr_t>(dev)),
                               [&] { return self->_hook.original()(dev); });
  }

 private:
  using Hook =
    CudaApiHookGuard<&kvikio::cudaAPI::DevicePrimaryCtxRelease, ScopedDevicePrimaryCtxReleaseFault>;
  Hook _hook{this};
};

struct ScopedEventCreateFault {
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

  static CUresult CUDAAPI trampoline(CUevent* ph_event, unsigned int flags)
  {
    auto* const self = Hook::active();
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
    auto const rc =
      self->script.invoke(cur, [&] { return self->_hook.original()(ph_event, flags); });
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

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::EventCreate, ScopedEventCreateFault>;
  Hook _hook{this};
};

struct ScopedMemHostGetDevicePointerFault {
  std::atomic<std::uintptr_t> perturb_from{0};
  std::atomic<std::uintptr_t> perturb_end{0};
  std::atomic<std::uintptr_t> perturb_delta{0};
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(CUdeviceptr* pdptr, void* p, unsigned int flags)
  {
    auto* const self = Hook::active();
    return self->script.invoke(p, [&] {
      auto const rc   = self->_hook.original()(pdptr, p, flags);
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

 private:
  using Hook =
    CudaApiHookGuard<&kvikio::cudaAPI::MemHostGetDevicePointer, ScopedMemHostGetDevicePointerFault>;
  Hook _hook{this};
};

struct ScopedMemHostGetFlagsFault {
  std::atomic<std::uintptr_t> clear_from{0};
  std::atomic<unsigned int> clear_mask{0};
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(unsigned int* pflags, void* p)
  {
    auto* const self = Hook::active();
    return self->script.invoke(p, [&] {
      auto const rc   = self->_hook.original()(pflags, p);
      auto const from = self->clear_from.load(std::memory_order_acquire);
      if (rc == CUDA_SUCCESS && pflags != nullptr && from != 0 &&
          reinterpret_cast<std::uintptr_t>(p) >= from) {
        *pflags &= ~self->clear_mask.load(std::memory_order_relaxed);
      }
      return rc;
    });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::MemHostGetFlags, ScopedMemHostGetFlagsFault>;
  Hook _hook{this};
};

struct ScopedStreamIsCapturingFault {
  std::atomic<int> override_status{-1};
  CudaFaultScript script{};

  static CUresult CUDAAPI trampoline(CUstream stream, CUstreamCaptureStatus* capture_status)
  {
    auto* const self   = Hook::active();
    auto const filter  = self->script.target_handle.load(std::memory_order_acquire);
    bool const matches = (filter == 0 || reinterpret_cast<std::uintptr_t>(stream) == filter);
    return self->script.invoke(stream, [&] {
      auto const rc = self->_hook.original()(stream, capture_status);
      int const ov  = self->override_status.load(std::memory_order_acquire);
      if (rc == CUDA_SUCCESS && matches && ov >= 0 && capture_status != nullptr) {
        *capture_status = static_cast<CUstreamCaptureStatus>(ov);
      }
      return rc;
    });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::StreamIsCapturing, ScopedStreamIsCapturingFault>;
  Hook _hook{this};
};

struct ScopedMemcpyAsyncFault {
  CudaFaultScript script{};
  SrcRangeObserver src_observer{};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_ctx_hits{0};
  std::atomic<std::uintptr_t> last_ctx{0};
  std::atomic<std::uintptr_t> last_stream{0};

  static CUresult CUDAAPI trampoline(CUdeviceptr dst,
                                     CUdeviceptr src,
                                     std::size_t bytes,
                                     CUstream stream)
  {
    auto* const self = Hook::active();
    CUcontext cur{nullptr};
    (void)kvikio::cudaAPI::instance().CtxGetCurrent(&cur);
    auto const cur_addr = reinterpret_cast<std::uintptr_t>(cur);
    self->last_ctx.store(cur_addr, std::memory_order_release);
    self->last_stream.store(reinterpret_cast<std::uintptr_t>(stream), std::memory_order_release);
    auto const w = self->watch_ctx.load(std::memory_order_acquire);
    if (w != 0 && cur_addr == w) { self->watch_ctx_hits.fetch_add(1, std::memory_order_acq_rel); }
    self->src_observer.observe(src, bytes);
    return self->script.invoke(stream,
                               [&] { return self->_hook.original()(dst, src, bytes, stream); });
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::MemcpyAsync, ScopedMemcpyAsyncFault>;
  Hook _hook{this};
};

/// RAII hook for `cudaAPI::MemcpyBatchAsync` (`AnyCallable`, dual CUDA 12.8 / 13.0 signatures).
class ScopedMemcpyBatchAsyncFault {
 public:
  ScopedMemcpyBatchAsyncFault() : _original{kvikio::cudaAPI::instance().MemcpyBatchAsync}
  {
#if CUDA_VERSION >= 12080
    if (!_original) { return; }
    auto* const script_ptr = &script;
    auto* const obs_ptr    = &src_observer;
    auto* const orig_ptr   = &_original;
    kvikio::cudaAPI::instance().MemcpyBatchAsync.set(
      [script_ptr, obs_ptr, orig_ptr](CUdeviceptr* dsts,
                                      CUdeviceptr* srcs,
                                      std::size_t* sizes,
                                      std::size_t num_copies,
                                      CUmemcpyAttributes* attrs,
                                      std::size_t* attrs_idxs,
                                      std::size_t num_attrs,
#if CUDA_VERSION < 13000
                                      std::size_t* fail_idx,
#endif
                                      CUstream stream) -> CUresult {
        for (std::size_t i = 0; i < num_copies; ++i) {
          obs_ptr->observe(srcs[i], sizes[i]);
        }
        return script_ptr->invoke(stream, [&] {
          return (*orig_ptr)(dsts,
                             srcs,
                             sizes,
                             num_copies,
                             attrs,
                             attrs_idxs,
                             num_attrs,
#if CUDA_VERSION < 13000
                             fail_idx,
#endif
                             stream);
        });
      });
#endif
  }

  ~ScopedMemcpyBatchAsyncFault() { kvikio::cudaAPI::instance().MemcpyBatchAsync = _original; }

  ScopedMemcpyBatchAsyncFault(ScopedMemcpyBatchAsyncFault const&)            = delete;
  ScopedMemcpyBatchAsyncFault& operator=(ScopedMemcpyBatchAsyncFault const&) = delete;

  [[nodiscard]] bool has_batch_api() const noexcept { return static_cast<bool>(_original); }
  void disable_batch_api() { kvikio::cudaAPI::instance().MemcpyBatchAsync.reset(); }

  CudaFaultScript script{};
  SrcRangeObserver src_observer{};

 private:
  kvikio::detail::AnyCallable _original{};
};

/// Deterministic per-destination event-completion hold for single-worker interleaving tests.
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
      cuda.MemcpyBatchAsync.set([self, orig_ptr](CUdeviceptr* dsts,
                                                 CUdeviceptr* srcs,
                                                 std::size_t* sizes,
                                                 std::size_t num_copies,
                                                 CUmemcpyAttributes* attrs,
                                                 std::size_t* attrs_idxs,
                                                 std::size_t num_attrs,
#if CUDA_VERSION < 13000
                                                 std::size_t* fail_idx,
#endif
                                                 CUstream stream) -> CUresult {
        self->tag_batch_dsts(dsts, num_copies);
        return (*orig_ptr)(dsts,
                           srcs,
                           sizes,
                           num_copies,
                           attrs,
                           attrs_idxs,
                           num_attrs,
#if CUDA_VERSION < 13000
                           fail_idx,
#endif
                           stream);
      });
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
    _active->tag_single_dst(dst);
    return _active->_orig_memcpy(dst, src, bytes, stream);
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

struct ScopedEventDestroyObserver {
  std::atomic<std::size_t> total_calls{0};
  std::atomic<std::uintptr_t> watch_ctx{0};
  std::atomic<std::size_t> watch_ctx_hits{0};
  std::atomic<std::uintptr_t> watch_event{0};
  std::atomic<std::size_t> watch_event_hits{0};
  std::atomic<int>* order_seq{nullptr};
  std::atomic<int> last_seq{0};

  static CUresult CUDAAPI trampoline(CUevent ev)
  {
    auto* const self = Hook::active();
    self->total_calls.fetch_add(1, std::memory_order_acq_rel);
    if (auto* const seq = self->order_seq; seq != nullptr) {
      self->last_seq.store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                           std::memory_order_release);
    }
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
    return self->_hook.original()(ev);
  }

 private:
  using Hook = CudaApiHookGuard<&kvikio::cudaAPI::EventDestroy, ScopedEventDestroyObserver>;
  Hook _hook{this};
};

}  // namespace kvikio::test
