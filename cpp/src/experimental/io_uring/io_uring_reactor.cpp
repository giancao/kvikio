/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pthread.h>
#include <sched.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"

namespace kvikio::experimental::detail {

namespace {

constexpr std::size_t default_num_slots      = 64;
constexpr std::size_t min_rotation_quantum   = 8;
constexpr std::size_t max_thread_name_length = 15;  // Linux pthread_setname_np limit
constexpr std::chrono::microseconds copy_poll_interval{50};
constexpr std::chrono::milliseconds drain_backoff_initial{1};
constexpr std::chrono::milliseconds drain_backoff_max{100};
constexpr std::uint64_t wake_user_data          = LIBURING_UDATA_TIMEOUT - 1;
constexpr std::uint32_t wake_awake              = 0;
constexpr std::uint32_t wake_sleeping_has_slots = 1;
constexpr std::uint32_t wake_sleeping_full      = 2;

static_assert(max_slices_per_pass == default_num_slots,
              "max_slices_per_pass must match the reactor's default slot cap");

[[nodiscard]] constexpr bool is_fixed_buffer_error(int errc) noexcept
{
  return errc == EINVAL || errc == EFAULT || errc == ENOBUFS || errc == ENOMEM ||
         errc == EOPNOTSUPP;
}

[[nodiscard]] std::exception_ptr make_cuda_error(CUresult code, std::string_view context) noexcept
{
  try {
    return std::make_exception_ptr(CudaError(code, context));
  } catch (...) {
    return std::current_exception();
  }
}

}  // namespace

void WorkerCudaContextCache::pin_primary(int device_id, CUcontext ctx) noexcept
{
  if (auto* entry = find_entry_mut(device_id); entry != nullptr && entry->ctx == ctx) {
    ++entry->pin_count;
  }
}

void WorkerCudaContextCache::unpin_primary(int device_id, CUcontext ctx) noexcept
{
  if (auto* entry = find_entry_mut(device_id);
      entry != nullptr && entry->ctx == ctx && entry->pin_count > 0) {
    --entry->pin_count;
  }
}

CUresult WorkerCudaContextCache::verify_or_restore_bound(kvikio::cudaAPI* cuda,
                                                         CUcontext expected_ctx) noexcept
{
  CUcontext cur{nullptr};
  auto const get_rc = cuda->CtxGetCurrent(&cur);
  if (get_rc == CUDA_SUCCESS && cur == expected_ctx) {
    _dirty_after_callback = false;
    return CUDA_SUCCESS;
  }
  if (is_driver_dead_cuda_error(get_rc)) {
    clear_cache_without_release();
    return get_rc;
  }
  auto const set_rc = cuda->CtxSetCurrent(expected_ctx);
  if (set_rc == CUDA_SUCCESS) {
    _dirty_after_callback = false;
    return CUDA_SUCCESS;
  }
  if (is_driver_dead_cuda_error(set_rc)) {
    clear_cache_without_release();
    return set_rc;
  }
  reset_bound_tracking();
  return set_rc;
}

void WorkerCudaContextCache::detach_current_binding() noexcept
{
  if (_bound_ctx == nullptr) {
    _dirty_after_callback = false;
    return;
  }
  kvikio::cudaAPI* cuda = nullptr;
  try {
    if (kvikio::is_cuda_available()) { cuda = &kvikio::cudaAPI::instance(); }
  } catch (...) {
    cuda = nullptr;
  }
  CUresult set_rc = CUDA_SUCCESS;
  if (cuda != nullptr) { set_rc = cuda->CtxSetCurrent(nullptr); }
  reset_bound_tracking();
  if (is_driver_dead_cuda_error(set_rc)) { clear_cache_without_release(); }
}

CUresult WorkerCudaContextCache::detach_non_primary(CUcontext ctx) noexcept
{
  if (ctx == nullptr || _bound_ctx != ctx || _bound_is_cached_primary) { return CUDA_SUCCESS; }
  kvikio::cudaAPI* cuda = nullptr;
  try {
    if (kvikio::is_cuda_available()) { cuda = &kvikio::cudaAPI::instance(); }
  } catch (...) {
    cuda = nullptr;
  }
  if (cuda == nullptr) {
    reset_bound_tracking();
    return CUDA_SUCCESS;
  }
  auto const set_rc = cuda->CtxSetCurrent(nullptr);
  if (set_rc == CUDA_SUCCESS) {
    reset_bound_tracking();
    return CUDA_SUCCESS;
  }
  if (is_driver_dead_cuda_error(set_rc)) {
    clear_cache_without_release();
    return set_rc;
  }
  // Fail straight (P1-13): do NOT clear `_bound_ctx` (caller's context may still be current on
  // this thread) and do NOT speculatively call `cuCtxPopCurrent` or retry. Mark binding dirty so
  // even a same-context re-bind re-verifies `cuCtxGetCurrent()`, while any subsequent primary
  // bind sees `_bound_ctx != primary` and switches atomically via `cuCtxSetCurrent(primary)`.
  _dirty_after_callback = true;
  return set_rc;
}

WorkerCudaContextCache::BindResult WorkerCudaContextCache::retain_primary(
  int target_device) noexcept
{
  if (target_device < 0) {
    return {CUDA_ERROR_INVALID_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_INVALID_DEVICE)};
  }
  if (auto const* entry = find_entry(target_device); entry != nullptr) {
    return {CUDA_SUCCESS, false, entry->ctx, entry->device};
  }
  if (!kvikio::is_cuda_available()) {
    return {CUDA_ERROR_NO_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_NO_DEVICE)};
  }
  kvikio::cudaAPI* cuda = nullptr;
  try {
    cuda = &kvikio::cudaAPI::instance();
  } catch (...) {
    return {CUDA_ERROR_NO_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_NO_DEVICE)};
  }
  auto const retained = retain_cached(cuda, target_device);
  if (retained.rc != CUDA_SUCCESS) {
    return {retained.rc, is_context_dead_cuda_error(retained.rc)};
  }
  return {CUDA_SUCCESS, false, retained.ctx, retained.device};
}

WorkerCudaContextCache::BindResult WorkerCudaContextCache::bind(int target_device,
                                                                bool verify_current) noexcept
{
  if (target_device < 0) {
    return {CUDA_ERROR_INVALID_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_INVALID_DEVICE)};
  }
  if (_bound_is_cached_primary && target_device == _bound_device_id && _bound_ctx != nullptr) {
    if (!_dirty_after_callback && !verify_current) {
      return {CUDA_SUCCESS, false, _bound_ctx, _bound_device};
    }
    kvikio::cudaAPI* cuda = nullptr;
    try {
      cuda = &kvikio::cudaAPI::instance();
    } catch (...) {
      return {CUDA_ERROR_NO_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_NO_DEVICE)};
    }
    auto const vrc = verify_or_restore_bound(cuda, _bound_ctx);
    if (vrc == CUDA_SUCCESS) { return {CUDA_SUCCESS, false, _bound_ctx, _bound_device}; }
    return {vrc, is_context_dead_cuda_error(vrc)};
  }
  if (!kvikio::is_cuda_available()) {
    return {CUDA_ERROR_NO_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_NO_DEVICE)};
  }

  kvikio::cudaAPI* cuda = nullptr;
  try {
    cuda = &kvikio::cudaAPI::instance();
  } catch (...) {
    return {CUDA_ERROR_NO_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_NO_DEVICE)};
  }

  CUcontext target_ctx{nullptr};
  CUdevice target_dev{0};
  if (auto const* entry = find_entry(target_device); entry != nullptr) {
    target_ctx = entry->ctx;
    target_dev = entry->device;
  } else {
    auto const retained = retain_cached(cuda, target_device);
    if (retained.rc != CUDA_SUCCESS) {
      return {retained.rc, is_context_dead_cuda_error(retained.rc)};
    }
    target_ctx = retained.ctx;
    target_dev = retained.device;
  }

  // Single-call context switch via `cuCtxSetCurrent`: atomically replaces any top frame on this
  // worker thread without calling `cuCtxPopCurrent` on the previous context.
  auto set_rc = cuda->CtxSetCurrent(target_ctx);
  if (set_rc == CUDA_ERROR_INVALID_CONTEXT) {
    // Stale handle after an external primary-context reset or transient failure: re-retain once
    // without releasing any cached primary context (live `COPYING` slots may still reference it;
    // all retains are released in `release_all()` on worker exit).
    auto const retry = retain_cached(cuda, target_device);
    if (retry.rc != CUDA_SUCCESS) {
      reset_bound_tracking();
      return {retry.rc, is_context_dead_cuda_error(retry.rc)};
    }
    target_ctx = retry.ctx;
    target_dev = retry.device;
    set_rc     = cuda->CtxSetCurrent(target_ctx);
  }
  if (set_rc != CUDA_SUCCESS) {
    if (is_driver_dead_cuda_error(set_rc)) {
      clear_cache_without_release();
      return {set_rc, true};
    }
    reset_bound_tracking();
    return {set_rc, is_context_dead_cuda_error(set_rc)};
  }
  _bound_ctx               = target_ctx;
  _bound_device            = target_dev;
  _bound_device_id         = target_device;
  _bound_is_cached_primary = matches_cached_primary(target_device, target_ctx);
  _dirty_after_callback    = false;
  return {CUDA_SUCCESS, false, target_ctx, target_dev};
}

WorkerCudaContextCache::BindResult WorkerCudaContextCache::bind_non_primary(
  CUcontext target_ctx, bool verify_current) noexcept
{
  if (target_ctx == nullptr) { return {CUDA_ERROR_INVALID_CONTEXT, false}; }
  if (!kvikio::is_cuda_available()) {
    return {CUDA_ERROR_NO_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_NO_DEVICE)};
  }
  kvikio::cudaAPI* cuda = nullptr;
  try {
    cuda = &kvikio::cudaAPI::instance();
  } catch (...) {
    return {CUDA_ERROR_NO_DEVICE, is_context_dead_cuda_error(CUDA_ERROR_NO_DEVICE)};
  }

  if (!_bound_is_cached_primary && _bound_ctx == target_ctx) {
    if (!_dirty_after_callback && !verify_current) {
      return {CUDA_SUCCESS, false, target_ctx, _bound_device};
    }
    auto const vrc = verify_or_restore_bound(cuda, target_ctx);
    if (vrc == CUDA_SUCCESS) { return {CUDA_SUCCESS, false, target_ctx, _bound_device}; }
    return {vrc, is_context_dead_cuda_error(vrc)};
  }

  auto const set_rc = cuda->CtxSetCurrent(target_ctx);
  if (set_rc != CUDA_SUCCESS) {
    if (is_driver_dead_cuda_error(set_rc)) {
      clear_cache_without_release();
      return {set_rc, true};
    }
    reset_bound_tracking();
    return {set_rc, is_context_dead_cuda_error(set_rc)};
  }

  CUdevice dev{0};
  if (auto const dev_rc = cuda->CtxGetDevice(&dev); is_driver_dead_cuda_error(dev_rc)) {
    clear_cache_without_release();
    return {dev_rc, true};
  }
  _bound_ctx               = target_ctx;
  _bound_device            = dev;
  _bound_device_id         = -1;
  _bound_is_cached_primary = false;
  _dirty_after_callback    = false;
  return {CUDA_SUCCESS, false, target_ctx, dev};
}

WorkerCudaContextCache::BindResult WorkerCudaContextCache::bind_slot_context(
  CUcontext target_ctx,
  CUdevice target_dev,
  int device_id,
  bool is_primary,
  bool verify_current) noexcept
{
  if (target_ctx == nullptr) { return {CUDA_ERROR_INVALID_CONTEXT, false}; }
  if (!kvikio::is_cuda_available()) { return {CUDA_ERROR_NO_DEVICE, true}; }
  kvikio::cudaAPI* cuda = nullptr;
  try {
    cuda = &kvikio::cudaAPI::instance();
  } catch (...) {
    return {CUDA_ERROR_NO_DEVICE, true};
  }

  if (_bound_ctx == target_ctx) {
    if (!_dirty_after_callback && !verify_current) {
      return {CUDA_SUCCESS, false, target_ctx, target_dev};
    }
    CUcontext cur{nullptr};
    auto const get_rc = cuda->CtxGetCurrent(&cur);
    if (get_rc == CUDA_SUCCESS && cur == target_ctx) {
      _dirty_after_callback = false;
      return {CUDA_SUCCESS, false, target_ctx, target_dev};
    }
    if (is_driver_dead_cuda_error(get_rc)) {
      clear_cache_without_release();
      return {get_rc, true};
    }
    // Fall through to single-call `cuCtxSetCurrent(target_ctx)`.
  }

  auto const set_rc = cuda->CtxSetCurrent(target_ctx);
  if (set_rc == CUDA_SUCCESS) {
    _bound_ctx               = target_ctx;
    _bound_device            = target_dev;
    _bound_device_id         = is_primary ? device_id : -1;
    _bound_is_cached_primary = is_primary && matches_cached_primary(device_id, target_ctx);
    _dirty_after_callback    = false;
    return {CUDA_SUCCESS, false, target_ctx, target_dev};
  }
  if (is_driver_dead_cuda_error(set_rc)) {
    clear_cache_without_release();
    return {set_rc, true};
  }

  // Strict fail-closed binding (P0-1 + P1-1):
  // - Never declare `target_context_dead = true` from `set_rc` alone (even for `709`
  //   `CUDA_ERROR_CONTEXT_IS_DESTROYED`, which per NVIDIA Driver API docs applies to the calling
  //   thread's current context and may originate from a previously bound GPU rather than
  //   `target_ctx`).
  // - When `set_rc` is `CUDA_ERROR_EXTERNAL_DEVICE` (911), CUDA may report an async sticky 911
  //   *after* switching current to `target_ctx`. Perform ONE read-only `cuCtxGetCurrent` check:
  //   only if `cur == target_ctx` do we probe `cuEventCreate` ON `target_ctx` so a healthy
  //   `target_ctx` resumes polling immediately even while `CtxSetCurrent` persistently reports 911,
  //   whereas a genuinely poisoned `target_ctx` is proven dead and terminated cleanly.
  if (is_external_device_error(set_rc)) {
    CUcontext cur{nullptr};
    auto const get_rc = cuda->CtxGetCurrent(&cur);
    if (is_driver_dead_cuda_error(get_rc)) {
      clear_cache_without_release();
      return {get_rc, true};
    }
    if (get_rc == CUDA_SUCCESS && cur == target_ctx) {
      CUevent probe{nullptr};
      auto const probe_rc = cuda->EventCreate(&probe, CU_EVENT_DISABLE_TIMING);
      if (probe_rc == CUDA_SUCCESS) {
        if (probe != nullptr) { (void)cuda->EventDestroy(probe); }
        _bound_ctx               = target_ctx;
        _bound_device            = target_dev;
        _bound_device_id         = is_primary ? device_id : -1;
        _bound_is_cached_primary = is_primary && matches_cached_primary(device_id, target_ctx);
        _dirty_after_callback    = false;
        return {CUDA_SUCCESS, false, target_ctx, target_dev};
      }
      if (is_driver_dead_cuda_error(probe_rc)) {
        clear_cache_without_release();
        return {probe_rc, true};
      }
      if (is_context_dead_cuda_error(probe_rc) || is_external_device_error(probe_rc)) {
        reset_bound_tracking();
        (void)cuda->CtxSetCurrent(nullptr);
        return {probe_rc, true};
      }
      // Non-fatal probe failure (e.g., transient OOM): `target_ctx` IS verified current on this
      // thread, so allow polling to proceed without declaring context death.
      _bound_ctx               = target_ctx;
      _bound_device            = target_dev;
      _bound_device_id         = is_primary ? device_id : -1;
      _bound_is_cached_primary = is_primary && matches_cached_primary(device_id, target_ctx);
      _dirty_after_callback    = false;
      return {CUDA_SUCCESS, false, target_ctx, target_dev};
    }
  }

  reset_bound_tracking();
  return {set_rc, false};
}

WorkerCudaContextCache::ProbeResult WorkerCudaContextCache::probe_bound_context_poisoned(
  kvikio::cudaAPI& cuda, CUcontext expected_ctx) noexcept
{
  if (expected_ctx == nullptr) { return {false, CUDA_SUCCESS}; }
  CUcontext cur{nullptr};
  auto const get_rc = cuda.CtxGetCurrent(&cur);
  if (get_rc != CUDA_SUCCESS) {
    if (is_driver_dead_cuda_error(get_rc)) {
      clear_cache_without_release();
      return {true, get_rc};
    }
    return {false, CUDA_SUCCESS};
  }
  if (cur != expected_ctx) { return {false, CUDA_SUCCESS}; }

  CUevent probe{nullptr};
  auto const probe_rc = cuda.EventCreate(&probe, CU_EVENT_DISABLE_TIMING);
  if (probe_rc == CUDA_SUCCESS) {
    if (probe != nullptr) { (void)cuda.EventDestroy(probe); }
    return {false, CUDA_SUCCESS};
  }
  if (is_driver_dead_cuda_error(probe_rc)) {
    clear_cache_without_release();
    return {true, probe_rc};
  }
  if (is_context_dead_cuda_error(probe_rc) || is_external_device_error(probe_rc)) {
    return {true, probe_rc};
  }
  return {false, CUDA_SUCCESS};
}

void WorkerCudaContextCache::release_all() noexcept
{
  if (_count == 0 && _bound_ctx == nullptr) { return; }
  try {
    auto& cuda         = kvikio::cudaAPI::instance();
    bool deinitialized = false;
    if (_bound_ctx != nullptr) {
      auto const set_rc = cuda.CtxSetCurrent(nullptr);
      reset_bound_tracking();
      if (is_driver_dead_cuda_error(set_rc)) { deinitialized = true; }
    }
    if (!deinitialized) {
      for (std::size_t i = 0; i < _count; ++i) {
        if (_entries[i].ctx == nullptr) { continue; }
        for (std::size_t r = 0; r < _entries[i].retain_count; ++r) {
          auto const rel_rc = cuda.DevicePrimaryCtxRelease(_entries[i].device);
          if (is_driver_dead_cuda_error(rel_rc)) {
            deinitialized = true;
            break;
          }
        }
        _entries[i].ctx          = nullptr;
        _entries[i].retain_count = 0;
        _entries[i].pin_count    = 0;
        if (deinitialized) { break; }
      }
    }
  } catch (...) {
  }
  clear_cache_without_release();
}

void WorkerCudaContextCache::clear_cache_without_release() noexcept
{
  for (std::size_t i = 0; i < _count; ++i) {
    _entries[i] = Entry{};
  }
  reset_bound_tracking();
  _count            = 0;
  _cuda_initialized = false;
}

bool WorkerCudaContextCache::cache_retained(kvikio::cudaAPI* cuda,
                                            int target_device,
                                            CUdevice device,
                                            CUcontext ctx) noexcept
{
  if (auto* existing = find_entry_mut(target_device); existing != nullptr) {
    if (existing->ctx != ctx) {
      if (existing->pin_count == 0 && _evict_cb != nullptr && existing->ctx != nullptr) {
        _evict_cb(_evict_user_data, existing->device_id, existing->ctx);
      }
      existing->device = device;
      existing->ctx    = ctx;
    }
    ++existing->retain_count;
    return true;
  }
  if (_count == max_cached_devices) {
    // P1-12: NEVER evict an entry pinned by a live DMA slot (`pin_count > 0`). Prefer an unpinned
    // entry that is not currently bound; fall back to an unpinned bound entry only if all other
    // 31 entries are pinned.
    std::size_t evict = max_cached_devices;
    for (std::size_t i = 0; i < max_cached_devices; ++i) {
      if (_entries[i].pin_count != 0) { continue; }
      if (_bound_is_cached_primary && _entries[i].device_id == _bound_device_id) { continue; }
      evict = i;
      break;
    }
    if (evict == max_cached_devices) {
      for (std::size_t i = 0; i < max_cached_devices; ++i) {
        if (_entries[i].pin_count == 0) {
          evict = i;
          break;
        }
      }
    }
    if (evict == max_cached_devices) { return false; }

    Entry const victim = _entries[evict];
    if (_bound_ctx != nullptr && _bound_ctx == victim.ctx) {
      (void)cuda->CtxSetCurrent(nullptr);
      reset_bound_tracking();
    }
    // Destroy same-generation cached events for `victim.device_id` BEFORE releasing its primary
    // context so handles are never destroyed after context reset or reused across generations.
    if (_evict_cb != nullptr && victim.ctx != nullptr) {
      _evict_cb(_evict_user_data, victim.device_id, victim.ctx);
    }
    if (victim.ctx != nullptr) {
      for (std::size_t r = 0; r < victim.retain_count; ++r) {
        auto const rel_rc = cuda->DevicePrimaryCtxRelease(victim.device);
        if (is_driver_dead_cuda_error(rel_rc)) { break; }
      }
    }
    _entries[evict] = Entry{target_device, device, ctx, 1, 0};
  } else {
    _entries[_count++] = Entry{target_device, device, ctx, 1, 0};
  }
  return true;
}

WorkerCudaContextCache::Entry* WorkerCudaContextCache::find_entry_mut(int target_device) noexcept
{
  for (std::size_t i = 0; i < _count; ++i) {
    if (_entries[i].device_id == target_device) { return &_entries[i]; }
  }
  return nullptr;
}

WorkerCudaContextCache::Entry const* WorkerCudaContextCache::find_entry(
  int target_device) const noexcept
{
  for (std::size_t i = 0; i < _count; ++i) {
    if (_entries[i].device_id == target_device) { return &_entries[i]; }
  }
  return nullptr;
}

bool WorkerCudaContextCache::matches_cached_primary(int device_id, CUcontext ctx) const noexcept
{
  auto const* entry = find_entry(device_id);
  return entry != nullptr && entry->ctx == ctx;
}

WorkerCudaContextCache::RetainResult WorkerCudaContextCache::retain_cached(
  kvikio::cudaAPI* cuda, int target_device) noexcept
{
  if (!_cuda_initialized) {
    if (auto const rc = cuda->Init(0); rc != CUDA_SUCCESS) {
      if (is_driver_dead_cuda_error(rc)) { clear_cache_without_release(); }
      return {rc, nullptr, 0};
    }
    _cuda_initialized = true;
  }
  CUdevice dev{0};
  if (auto const rc = cuda->DeviceGet(&dev, target_device); rc != CUDA_SUCCESS) {
    if (is_driver_dead_cuda_error(rc)) { clear_cache_without_release(); }
    return {rc, nullptr, 0};
  }
  CUcontext ctx{nullptr};
  if (auto const rc = cuda->DevicePrimaryCtxRetain(&ctx, dev); rc != CUDA_SUCCESS) {
    if (is_driver_dead_cuda_error(rc)) { clear_cache_without_release(); }
    return {rc, nullptr, 0};
  }
  if (!cache_retained(cuda, target_device, dev, ctx)) {
    (void)cuda->DevicePrimaryCtxRelease(dev);
    return {CUDA_ERROR_OUT_OF_MEMORY, nullptr, 0};
  }
  return {CUDA_SUCCESS, ctx, dev};
}

CUcontext WorkerCudaContextCache::find_cached(int target_device) const noexcept
{
  auto const* entry = find_entry(target_device);
  return entry != nullptr ? entry->ctx : nullptr;
}

namespace {

/// Worker-private, per-device `CUevent` free-list pool (zero hot-path heap allocations).
class WorkerEventPool {
 public:
  explicit WorkerEventPool(std::size_t max_devices) : _buckets(max_devices) {}

  WorkerEventPool(WorkerEventPool const&)            = delete;
  WorkerEventPool& operator=(WorkerEventPool const&) = delete;

  /// Acquire a reusable event for @p device_id (caller must already have @p device_id bound).
  [[nodiscard]] CUresult acquire(int device_id, CUevent& out) noexcept
  {
    out = nullptr;
    if (auto* bucket = find_or_claim_bucket(device_id);
        bucket != nullptr && bucket->free_count > 0) {
      out = bucket->free_events[--bucket->free_count];
      return CUDA_SUCCESS;
    }
    try {
      return kvikio::cudaAPI::instance().EventCreate(&out, CU_EVENT_DISABLE_TIMING);
    } catch (...) {
      return CUDA_ERROR_UNKNOWN;
    }
  }

  /// Return @p ev to the @p device_id bucket (or destroy it if buckets are full).
  void release(int device_id, CUevent ev) noexcept
  {
    if (ev == nullptr) { return; }
    if (auto* bucket = find_or_claim_bucket(device_id);
        bucket != nullptr && bucket->free_count < default_num_slots) {
      bucket->free_events[bucket->free_count++] = ev;
      return;
    }
    try {
      (void)kvikio::cudaAPI::instance().EventDestroy(ev);
    } catch (...) {
    }
  }

  /// Destroy and clear all cached events belonging to @p device_id under @p ctx immediately before
  /// @p device_id's primary context is evicted and released (P1-12).
  void destroy_device_events(int device_id,
                             CUcontext ctx,
                             WorkerCudaContextCache& ctx_cache) noexcept
  {
    for (auto& bucket : _buckets) {
      if (bucket.device_id != device_id) { continue; }
      if (bucket.free_count > 0) {
        try {
          if (kvikio::is_cuda_available()) {
            auto& cuda = kvikio::cudaAPI::instance();
            if (ctx != nullptr && cuda.CtxSetCurrent(ctx) == CUDA_SUCCESS) {
              for (std::size_t i = 0; i < bucket.free_count; ++i) {
                auto const rc         = cuda.EventDestroy(bucket.free_events[i]);
                bucket.free_events[i] = nullptr;
                if (is_driver_dead_cuda_error(rc) || rc == CUDA_ERROR_INVALID_CONTEXT ||
                    rc == CUDA_ERROR_CONTEXT_IS_DESTROYED) {
                  break;
                }
              }
            }
            (void)cuda.CtxSetCurrent(nullptr);
            ctx_cache.reset_bound_tracking();
          }
        } catch (...) {
          ctx_cache.reset_bound_tracking();
        }
        for (std::size_t i = 0; i < bucket.free_count; ++i) {
          bucket.free_events[i] = nullptr;
        }
        bucket.free_count = 0;
      }
      bucket.device_id = -1;
      return;
    }
  }

  /// Destroy all cached events under their matching device contexts before releasing contexts.
  void destroy_all(WorkerCudaContextCache& ctx_cache) noexcept
  {
    bool deinitialized = false;
    for (auto& bucket : _buckets) {
      if (bucket.free_count == 0) {
        bucket.device_id = -1;
        continue;
      }
      if (!deinitialized) {
        CUresult bind_rc = CUDA_SUCCESS;
        if (bucket.device_id >= 0) { bind_rc = ctx_cache.bind(bucket.device_id).rc; }
        if (bind_rc == CUDA_SUCCESS) {
          try {
            auto& cuda = kvikio::cudaAPI::instance();
            for (std::size_t i = 0; i < bucket.free_count; ++i) {
              auto const rc         = cuda.EventDestroy(bucket.free_events[i]);
              bucket.free_events[i] = nullptr;
              if (is_driver_dead_cuda_error(rc)) {
                deinitialized = true;
                break;
              }
              if (rc == CUDA_ERROR_INVALID_CONTEXT || rc == CUDA_ERROR_CONTEXT_IS_DESTROYED) {
                break;
              }
            }
          } catch (...) {
          }
        } else if (is_driver_dead_cuda_error(bind_rc)) {
          deinitialized = true;
        }
      }
      for (std::size_t i = 0; i < bucket.free_count; ++i) {
        bucket.free_events[i] = nullptr;
      }
      bucket.free_count = 0;
      bucket.device_id  = -1;
    }
  }

 private:
  struct Bucket {
    int device_id{-1};
    std::array<CUevent, default_num_slots> free_events{};
    std::size_t free_count{0};
  };

  [[nodiscard]] Bucket* find_or_claim_bucket(int device_id) noexcept
  {
    Bucket* empty_slot = nullptr;
    for (auto& bucket : _buckets) {
      if (bucket.device_id == device_id) { return &bucket; }
      if (bucket.device_id < 0 && empty_slot == nullptr) { empty_slot = &bucket; }
    }
    if (empty_slot != nullptr) { empty_slot->device_id = device_id; }
    return empty_slot;
  }

  std::vector<Bucket> _buckets;
};

[[nodiscard]] constexpr std::size_t effective_slices_per_pass(std::size_t configured) noexcept
{
  return configured == 0 ? std::numeric_limits<std::size_t>::max() : configured;
}

[[nodiscard, maybe_unused]] std::string describe(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& e) {
    return e.what();
  } catch (...) {
  }
  return "unknown error";
}

// Formatting and initializing the logger can throw. Neither may interrupt a drain.
template <typename Log>
void log_best_effort(Log&& log) noexcept
{
  try {
    log();
  } catch (...) {
  }
}

/// Non-atomic worker-private free-list of slot indices (zero allocations after construction;
/// sized to the configured slot capacity at construction).
class LocalSlotPool {
 public:
  explicit LocalSlotPool(std::size_t capacity)
  {
    assert(capacity >= 1);
    _free.reserve(capacity);
    for (std::size_t i = capacity; i > 0; --i) {
      _free.push_back(static_cast<int>(i - 1));
    }
  }

  [[nodiscard]] int try_acquire() noexcept
  {
    if (_free.empty()) return -1;
    int const idx = _free.back();
    _free.pop_back();
    return idx;
  }

  void release(int idx) noexcept
  {
    assert(idx >= 0 && _free.size() < _free.capacity());
    _free.push_back(idx);
  }

  [[nodiscard]] bool empty() const noexcept { return _free.empty(); }

 private:
  std::vector<int> _free;
};

/// Single-threaded intrusive FIFO list of `RequestNode*` (zero heap allocations, O(1) rotation
/// and in-place cancellation sweep).
class IntrusiveNodeList {
 public:
  [[nodiscard]] bool empty() const noexcept { return _head == nullptr; }
  [[nodiscard]] std::size_t size() const noexcept { return _size; }
  [[nodiscard]] RequestNode* front() const noexcept { return _head; }

  void push_front(RequestNode* node) noexcept
  {
    assert(node != nullptr && node->next == nullptr);
    node->next = _head;
    _head      = node;
    if (_tail == nullptr) { _tail = node; }
    ++_size;
  }

  void push_back(RequestNode* node) noexcept
  {
    assert(node != nullptr && node->next == nullptr);
    if (_tail != nullptr) {
      _tail->next = node;
    } else {
      _head = node;
    }
    _tail = node;
    ++_size;
  }

  [[nodiscard]] RequestNode* pop_front() noexcept
  {
    if (_head == nullptr) return nullptr;
    auto* const node = _head;
    _head            = node->next;
    if (_head == nullptr) { _tail = nullptr; }
    node->next = nullptr;
    --_size;
    return node;
  }

  void prepend(IntrusiveNodeList& other) noexcept
  {
    if (other.empty()) return;
    if (empty()) {
      _head = other._head;
      _tail = other._tail;
    } else {
      other._tail->next = _head;
      _head             = other._head;
    }
    _size += other._size;
    other._head = nullptr;
    other._tail = nullptr;
    other._size = 0;
  }

  void append(IntrusiveNodeList& other) noexcept
  {
    if (other.empty()) return;
    if (empty()) {
      _head = other._head;
      _tail = other._tail;
    } else {
      _tail->next = other._head;
      _tail       = other._tail;
    }
    _size += other._size;
    other._head = nullptr;
    other._tail = nullptr;
    other._size = 0;
  }

  template <class Predicate, class OnRemoved>
  void remove_if(Predicate&& predicate, OnRemoved&& on_removed) noexcept
  {
    RequestNode* prev = nullptr;
    RequestNode* curr = _head;
    while (curr != nullptr) {
      RequestNode* const next = curr->next;
      if (predicate(*curr)) {
        if (prev != nullptr) {
          prev->next = next;
        } else {
          _head = next;
        }
        if (curr == _tail) { _tail = prev; }
        curr->next = nullptr;
        --_size;
        on_removed(curr);
      } else {
        prev = curr;
      }
      curr = next;
    }
  }

 private:
  RequestNode* _head{nullptr};
  RequestNode* _tail{nullptr};
  std::size_t _size{0};
};

enum class SlotState : std::uint8_t { IDLE, READING, COPYING };
enum class CopyPollMode : std::uint8_t { NONE, EVENT_QUERY, STREAM_QUERY };

struct IoSlot {
  explicit IoSlot(int index) : index{index} {}

  int index;
  std::size_t bytes_read{0};
  SlotState state{SlotState::IDLE};
  bool use_resume_iovecs{false};
  IoUringOp op;
  IovecVec resume_iovecs;

  // Staging & H2D state (inline / pre-reserved at worker startup; zero hot-path allocations).
  RequestNode* node{nullptr};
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
  bool copy_ctx_is_primary{true};
  bool copy_ctx_pinned{false};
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
    assert(staging_block_indices.empty() && copy_event == nullptr && !copy_ctx_pinned);
    op.clear();
    resume_iovecs.clear();
    staging_block_indices.clear();
    bytes_read               = 0;
    state                    = SlotState::IDLE;
    use_resume_iovecs        = false;
    node                     = nullptr;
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
    copy_ctx_is_primary      = true;
    copy_ctx_pinned          = false;
    copy_event_owned         = false;
    has_host_target          = false;
    needs_h2d                = false;
    staged_dual_target       = false;
    staged_subchunk          = false;
    allow_fixed              = true;
    used_fixed               = false;
    device_settled           = false;
  }

  static void strip_trailing_padding(IovecVec& vec, std::size_t pad) noexcept
  {
    while (pad > 0 && !vec.empty()) {
      auto& back = vec.back();
      if (back.iov_len > pad) {
        back.iov_len -= pad;
        pad = 0;
      } else {
        pad -= back.iov_len;
        vec.truncate(vec.size() - 1);
      }
    }
  }

  void fallback_to_buffered() noexcept
  {
    assert(op.file != nullptr);
    // Strip alignment tail padding before retrying on the buffered descriptor.
    if (op.io_range.size > op.expected_bytes) {
      auto const pad = op.io_range.size - op.expected_bytes;
      strip_trailing_padding(op.iovecs, pad);
      op.io_range.size = op.expected_bytes;
    }
    op.fd            = op.file->buffered_fd();
    op.use_direct_io = false;
  }

  bool prepare_remaining_iovecs(std::size_t submission_cap)
  {
    assert(state == SlotState::READING);
    if (bytes_read == 0 && submission_cap == 0) {
      if (op.iovecs.empty()) {
        throw std::logic_error("io_uring reactor: no buffers remain for an unfinished operation");
      }
      use_resume_iovecs = false;
      return false;
    }
    fill_remaining_iovecs(op.iovecs.span(), bytes_read, resume_iovecs);
    if (resume_iovecs.empty()) {
      throw std::logic_error("io_uring reactor: no buffers remain for an unfinished operation");
    }
    bool fell_back = false;
    if (bytes_read != 0 && op.use_direct_io) {
      ByteRange const remaining{op.io_range.offset + bytes_read, op.io_range.size - bytes_read};
      if (!is_direct_io_compatible(remaining, resume_iovecs.span(), op.file->alignment())) {
        auto const pad = op.io_range.size - op.expected_bytes;
        fallback_to_buffered();
        strip_trailing_padding(resume_iovecs, pad);
        fell_back = true;
      }
    }
    if (auto cap = submission_cap; cap != 0) {
      // Test hook: ask for at most `cap` bytes, as if the kernel had stopped there.
      std::size_t keep = 0;
      for (; keep < resume_iovecs.size() && cap > 0; ++keep) {
        resume_iovecs[keep].iov_len = std::min(resume_iovecs[keep].iov_len, cap);
        cap -= resume_iovecs[keep].iov_len;
      }
      resume_iovecs.truncate(keep);
    }
    use_resume_iovecs = true;
    return fell_back;
  }

  void prepare_sqe(io_uring_sqe* sqe, bool fixed_buffers_registered) noexcept
  {
    assert(sqe != nullptr && state == SlotState::READING);
    auto const iovs = use_resume_iovecs ? resume_iovecs.span() : op.iovecs.span();
    assert(!iovs.empty());
    auto const offset        = op.io_range.offset + bytes_read;
    bool const can_use_fixed = fixed_buffers_registered && allow_fixed &&
                               staging_block_indices.size() == 1 && bytes_read == 0 &&
                               iovs.size() == 1;
    if (can_use_fixed) {
      auto const& iov = iovs.front();
      io_uring_prep_read_fixed(sqe,
                               op.fd,
                               iov.iov_base,
                               read_sqe_length(iov.iov_len),
                               static_cast<__u64>(offset),
                               staging_block_indices.front());
      used_fixed = true;
    } else if (iovs.size() == 1) {
      auto const& iov = iovs.front();
      io_uring_prep_read(
        sqe, op.fd, iov.iov_base, read_sqe_length(iov.iov_len), static_cast<__u64>(offset));
      used_fixed = false;
    } else {
      io_uring_prep_readv(
        sqe, op.fd, iovs.data(), static_cast<unsigned>(iovs.size()), static_cast<__u64>(offset));
      used_fixed = false;
    }
    io_uring_sqe_set_data64(sqe, static_cast<__u64>(index));
  }
};

}  // namespace

/// Stack-allocated per-worker event-loop state; owns the ring, slots, staging free-list,
/// per-device CUDA event pool, and priority scheduler.
class IoUringReactor::Worker {
 public:
  Worker(IoUringReactor& reactor, std::stop_token const& stop_token)
    : _reactor{reactor},
      _stop_token{stop_token},
      _ring{static_cast<unsigned>(2 * default_num_slots)},
      _event_pool{reactor._config.staging_blocks.empty()
                    ? std::size_t{0}
                    : (reactor._config.device_id >= 0
                         ? std::size_t{1}
                         : WorkerCudaContextCache::max_cached_devices)},
      _slice_device_pool{reactor._config.staging_blocks.empty() ? std::size_t{0}
                                                                : default_num_slots * 4},
      _staging_blocks{reactor._config.staging_blocks},
      _staging_block_bytes{reactor._config.staging_block_bytes},
      _available_slots{default_num_slots},
      _low_service_interval{reactor._config.low_service_interval}
  {
    if (auto const error = _ring.probe_enter(); error != 0) {
      throw std::system_error(
        error,
        std::generic_category(),
        IoUringRing::init_error_hint(error, "io_uring reactor: io_uring_enter failed"));
    }

    if (!_staging_blocks.empty()) {
      _cuda_ctx_cache.set_evict_callback(&Worker::on_primary_ctx_evict, this);
      if (reactor._config.device_id >= 0) {
        // Grouped staged worker: retain & bind the assigned device's primary context once at
        // startup so hot-path GPU reads make 0 CUDA context calls, and fail fast if the target GPU
        // cannot be bound.
        if (auto const bind_res = _cuda_ctx_cache.bind(reactor._config.device_id);
            bind_res.rc != CUDA_SUCCESS) {
          throw CudaError(bind_res.rc,
                          "failed to bind grouped reactor worker to target CUDA device");
        }
      }

      _slot_iov_capacity =
        std::min(wide_iovec_capacity, std::max<std::size_t>(64, _staging_blocks.size()));
      _staging_free.reserve(_staging_blocks.size());
      for (std::size_t i = _staging_blocks.size(); i > 0; --i) {
        _staging_free.push_back(static_cast<int>(i - 1));
      }

      std::vector<::iovec> reg_iovs;
      reg_iovs.reserve(_staging_blocks.size());
      for (void* block : _staging_blocks) {
        reg_iovs.push_back(::iovec{block, _staging_block_bytes});
      }
      _fixed_buffers_registered = _ring.register_buffers(reg_iovs);

      // Pre-allocate H2D copy, ready-notification, and split-host progress scratch buffers so
      // hot-path GPU reads (including 64 x 256 KiB wide-vector ops and pageable dual-target
      // staged reads) perform 0 allocations.
      auto const scratch_cap = wide_iovec_capacity + 1;
      _copy_dsts.reserve(scratch_cap);
      _copy_srcs.reserve(scratch_cap);
      _copy_sizes.reserve(scratch_cap);
      _copy_dst_scratch.resize(scratch_cap);
      _copy_src_scratch.resize(scratch_cap);
      _ready_scratch.reserve(scratch_cap + 1);
    }
    _slots.reserve(default_num_slots);
    for (std::size_t index = 0; index < default_num_slots; ++index) {
      auto& slot = _slots.emplace_back(static_cast<int>(index));
      if (!_staging_blocks.empty()) {
        slot.op.iovecs.reserve(_slot_iov_capacity);
        slot.resume_iovecs.reserve(_slot_iov_capacity);
        slot.staging_block_indices.reserve(_slot_iov_capacity);
      }
    }
    _incomplete.reserve(default_num_slots);
    _prepared.reserve(default_num_slots);
    _pending_copies.reserve(default_num_slots);
  }

  ~Worker() noexcept { _cuda_ctx_cache.set_evict_callback(nullptr, nullptr); }

  void run()
  {
    std::exception_ptr fatal_error;
    try {
      while (!_stop_token.stop_requested()) {
        reap_completions();
        poll_copy_completions();
        if (_stop_token.stop_requested()) break;
        resubmit_incomplete();
        if (_stop_token.stop_requested()) break;
        drain_incoming();
        cancel_stopped_work();
        if (_stop_token.stop_requested()) break;
        expand_work();
        if (_stop_token.stop_requested()) break;
        if (!_prepared.empty()) submit_prepared(_prepared.size());

        // A stopped submit may have left SQEs behind. Never let a regular wait flush them.
        if (_stop_token.stop_requested()) break;
        publish_gauges();
        if (!wait_for_events()) break;
      }
    } catch (...) {
      fatal_error = std::current_exception();
    }
    drain_on_exit(fatal_error);
  }

 private:
  void publish_gauges() noexcept
  {
    constexpr auto relaxed = std::memory_order_relaxed;
    auto const depth       = static_cast<std::uint32_t>(_inflight);
    _reactor._gauge_inflight.store(depth, relaxed);
    if (depth > _reactor._gauge_max_inflight.load(relaxed)) {
      _reactor._gauge_max_inflight.store(depth, relaxed);
    }
    _reactor._gauge_local_queued.store(_local_high.size() + _local_low.size(), relaxed);
    _reactor._gauge_requests_started.store(_requests_started, relaxed);
    _reactor._gauge_bytes_submitted.store(_bytes_submitted, relaxed);
    _reactor._gauge_direct_ops_submitted.store(_direct_ops, relaxed);
    _reactor._gauge_direct_fallbacks.store(_direct_fallbacks, relaxed);
    _reactor._gauge_preemptions.store(_preemptions, relaxed);
    _reactor._gauge_low_service_grants.store(_low_service_grants, relaxed);
    _reactor._gauge_slice_device_pool_in_use.store(
      _slice_device_pool.capacity() - _slice_device_pool.free_count(), relaxed);
  }

  void enqueue_local(RequestNode* node) noexcept
  {
    if (node->priority() == IoPriority::LOW) {
      _local_low.push_back(node);
    } else {
      _local_high.push_back(node);
    }
    ++_requests_started;
    _may_expand         = true;
    _stalled_on_staging = false;
  }

  void drain_incoming() noexcept
  {
    auto* fifo = _reactor._incoming.drain_fifo();
    while (fifo != nullptr) {
      auto* const next = fifo->next;
      fifo->next       = nullptr;
      if (!fifo->owner->should_continue()) {
        cancel_node(fifo, canceled_error());
      } else {
        enqueue_local(fifo);
      }
      fifo = next;
    }
  }

  void release_node_worker_credit(RequestNode* node) noexcept
  {
    if (node == nullptr) { return; }
    assert(node->worker_credits > 0);
    if (--node->worker_credits == 0) { node->device_tracker.release_all(&_slice_device_pool); }
  }

  void release_staging_blocks(IoSlot& slot) noexcept
  {
    if (slot.staging_block_indices.empty()) { return; }
    for (int const blk_idx : slot.staging_block_indices) {
      assert(blk_idx >= 0 && static_cast<std::size_t>(blk_idx) < _staging_blocks.size());
      assert(_staging_free.size() < _staging_blocks.size());
      _staging_free.push_back(blk_idx);
    }
    slot.staging_block_indices.clear();
    _stalled_on_staging = false;
    _may_expand         = true;
  }

  void release_copy_event(IoSlot& slot, bool destroy_event = false) noexcept
  {
    if (slot.copy_event == nullptr) { return; }
    CUevent const ev = std::exchange(slot.copy_event, nullptr);
    if (destroy_event || slot.copy_event_owned) {
      if (slot.copy_event_owned && slot.copy_ctx != nullptr &&
          _cuda_ctx_cache.bound_ctx() != slot.copy_ctx) {
        (void)_cuda_ctx_cache.bind_slot_context(
          slot.copy_ctx, slot.copy_device, slot.copy_device_id, /*is_primary=*/false);
      }
      try {
        (void)kvikio::cudaAPI::instance().EventDestroy(ev);
      } catch (...) {
      }
      return;
    }
    int const device_id = slot.copy_device_id >= 0 ? slot.copy_device_id : 0;
    _event_pool.release(device_id, ev);
  }

  static void on_primary_ctx_evict(void* user_data, int device_id, CUcontext ctx) noexcept
  {
    auto* const self = static_cast<Worker*>(user_data);
    self->_event_pool.destroy_device_events(device_id, ctx, self->_cuda_ctx_cache);
  }

  void unpin_slot_primary_context(IoSlot& slot) noexcept
  {
    if (slot.copy_ctx_pinned) {
      slot.copy_ctx_pinned = false;
      int const dev_id     = slot.copy_device_id >= 0 ? slot.copy_device_id : 0;
      _cuda_ctx_cache.unpin_primary(dev_id, slot.copy_ctx);
    }
  }

  [[nodiscard]] CUresult detach_slot_non_primary_context(IoSlot& slot) noexcept
  {
    if (!slot.copy_ctx_is_primary && slot.copy_ctx != nullptr) {
      CUcontext const ctx = std::exchange(slot.copy_ctx, nullptr);
      return _cuda_ctx_cache.detach_non_primary(ctx);
    }
    return CUDA_SUCCESS;
  }

  void suppress_slot_device(IoSlot& slot) noexcept
  {
    if (!slot.needs_h2d || slot.device_settled || slot.node == nullptr ||
        slot.op.slice == nullptr) {
      return;
    }
    slot.device_settled = true;
    auto const expected = slot.op.slice->device_range.value_or(slot.op.slice->range).size;
    auto const failed   = slot.device_copy_range.size;
    slot.node->device_tracker.suppress_device_slice(
      slot.op.slice_index, expected, failed, &_slice_device_pool);
  }

  static void copy_from_iovecs(std::span<iovec const> iovs,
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

  /// Copy up to @p avail_logical bytes from a staged dual-target slot's pinned staging blocks into
  /// caller's pageable `host_buffer` or `host_chunks` (pure CPU memcpy; zero CUDA calls).
  static void copy_staged_to_host(IoSlot const& slot, std::size_t avail_logical) noexcept
  {
    assert(slot.staged_dual_target && slot.has_host_target && slot.op.slice != nullptr);
    if (avail_logical == 0) { return; }
    auto const& slice        = *slot.op.slice;
    auto const head_pad      = slot.logical_range.offset - slot.op.io_range.offset;
    auto const iovs          = slot.op.iovecs.span();
    auto const clamped_avail = std::min(avail_logical, slot.logical_range.size);

    if (slice.host_chunks.empty()) {
      assert(slice.host_buffer != nullptr);
      auto* const dst = static_cast<std::uint8_t*>(slice.host_buffer) +
                        (slot.logical_range.offset - slice.range.offset);
      copy_from_iovecs(iovs, head_pad, dst, clamped_avail);
      return;
    }

    if (slot.staged_subchunk) {
      auto const& chunk = slice.host_chunks[slot.op.chunks.begin];
      auto* const dst   = static_cast<std::uint8_t*>(chunk.data) + slot.staged_chunk_byte_offset;
      copy_from_iovecs(iovs, head_pad, dst, clamped_avail);
      return;
    }

    std::size_t copied = 0;
    for (std::size_t offset = 0; offset < slot.op.chunks.count; ++offset) {
      auto const& chunk = slice.host_chunks[slot.op.chunks.begin + offset];
      if (copied + chunk.range.size > clamped_avail) { break; }
      copy_from_iovecs(iovs, head_pad + copied, chunk.data, chunk.range.size);
      copied += chunk.range.size;
    }
  }

  void release_slot(IoSlot& slot) noexcept
  {
    assert(slot.state != SlotState::IDLE);
    release_copy_event(slot);
    unpin_slot_primary_context(slot);
    release_staging_blocks(slot);
    int const idx = slot.index;
    slot.reset();
    _available_slots.release(idx);
  }

  /// Emit completed valid `HOST` targets for a dual-target slot (and optionally `DEVICE` if
  /// @p notify_device is true) in a single `on_ready_batch` callback wherever possible.
  void emit_device_or_dual_ready(IoSlot& slot, bool emit_host, bool notify_device) noexcept
  {
    if (slot.op.observer == nullptr || slot.op.slice == nullptr) { return; }
    auto const& slice      = *slot.op.slice;
    auto const slice_index = slot.op.slice_index;

    if (!emit_host) {
      if (notify_device) {
        _ready_scratch.clear();
        _ready_scratch.push_back(make_device_ready_chunk(slice_index, slice));
        slot.op.observer->on_ready_batch(_ready_scratch);
        _cuda_ctx_cache.mark_user_callback_ran();
      }
      return;
    }

    if (slice.host_chunks.empty()) {
      // Contiguous `host_buffer`: single-op slices batch HOST + DEVICE in one callback; multi-op
      // dual-target slices (e.g. staged pageable or > 1 GiB) accumulate through
      // `RequestNode::device_tracker` (inline + pre-allocated pool, zero hot-path heap
      // allocations) so HOST fires once the entire slice has valid host data and drained H2D.
      bool host_ready = (slot.logical_range.size == slice.range.size);
      if (!host_ready) {
        if (slice.device_buffer != nullptr) {
          host_ready = slot.node != nullptr ? slot.node->device_tracker.record_split_host_bytes(
                                                slice_index,
                                                contiguous_host_chunk_key,
                                                slice.range.size,
                                                slot.logical_range.size,
                                                &_slice_device_pool)
                                            : (slot.logical_range.size >= slice.range.size);
        } else {
          slot.op.observer->on_slice_progress(slice_index, slice, slot.logical_range, {}, true);
          _cuda_ctx_cache.mark_user_callback_ran();
        }
      }
      _ready_scratch.clear();
      if (host_ready) {
        _ready_scratch.push_back(
          ReadyChunk{slice_index, slice.id, slice.range, MemoryKind::HOST, slice.host_buffer});
      }
      if (notify_device) { _ready_scratch.push_back(make_device_ready_chunk(slice_index, slice)); }
      if (!_ready_scratch.empty()) {
        slot.op.observer->on_ready_batch(_ready_scratch);
        _cuda_ctx_cache.mark_user_callback_ran();
      }
      return;
    }

    if (slot.staged_subchunk) {
      auto const chunk_idx = slot.op.chunks.begin;
      auto const& chunk    = slice.host_chunks[chunk_idx];
      bool const chunk_ready =
        slot.node != nullptr
          ? slot.node->device_tracker.record_split_host_bytes(slice_index,
                                                              chunk_idx,
                                                              chunk.range.size,
                                                              slot.logical_range.size,
                                                              &_slice_device_pool)
          : (slot.logical_range.size >= chunk.range.size);
      _ready_scratch.clear();
      if (chunk_ready) {
        _ready_scratch.push_back(
          ReadyChunk{slice_index, chunk.id, chunk.range, MemoryKind::HOST, chunk.data});
      }
      if (notify_device) { _ready_scratch.push_back(make_device_ready_chunk(slice_index, slice)); }
      if (!_ready_scratch.empty()) {
        slot.op.observer->on_ready_batch(_ready_scratch);
        _cuda_ctx_cache.mark_user_callback_ran();
      }
      return;
    }

    // Scatter `host_chunks`: batch all unpublished chunks of this op plus optional `DEVICE`.
    _ready_scratch.clear();
    auto const first = slot.op.published_chunks;
    auto const count = slot.op.chunks.count;
    for (std::size_t offset = first; offset < count; ++offset) {
      auto const& chunk = slice.host_chunks[slot.op.chunks.begin + offset];
      _ready_scratch.push_back(
        ReadyChunk{slice_index, chunk.id, chunk.range, MemoryKind::HOST, chunk.data});
    }
    slot.op.published_chunks = count;
    if (notify_device) { _ready_scratch.push_back(make_device_ready_chunk(slice_index, slice)); }
    if (!_ready_scratch.empty()) {
      slot.op.observer->on_ready_batch(_ready_scratch);
      _cuda_ctx_cache.mark_user_callback_ran();
    }
  }

  /// Fail a slot whose disk read never launched H2D (no GPU work accesses its buffers).
  void settle_slot_reading_error(IoSlot& slot,
                                 ErrorType const& error,
                                 bool publish_filled_host = true) noexcept
  {
    if (slot.state == SlotState::IDLE) { return; }
    if (slot.needs_h2d) { suppress_slot_device(slot); }
    if (slot.has_host_target && slot.op.slice != nullptr) {
      auto const& slice = *slot.op.slice;
      if (slice.host_chunks.empty() && slice.device_buffer != nullptr) {
        if (slot.node != nullptr) {
          slot.node->device_tracker.suppress_split_host(slot.op.slice_index,
                                                        contiguous_host_chunk_key,
                                                        slice.range.size,
                                                        slot.logical_range.size,
                                                        &_slice_device_pool);
        }
      } else if (slot.staged_subchunk) {
        if (slot.node != nullptr) {
          auto const chunk_idx = slot.op.chunks.begin;
          auto const& chunk    = slice.host_chunks[chunk_idx];
          slot.node->device_tracker.suppress_split_host(slot.op.slice_index,
                                                        chunk_idx,
                                                        chunk.range.size,
                                                        slot.logical_range.size,
                                                        &_slice_device_pool);
        }
      } else if (slot.staged_dual_target) {
        auto const head_pad      = slot.logical_range.offset - slot.op.io_range.offset;
        auto const avail_logical = slot.bytes_read > head_pad
                                     ? std::min(slot.logical_range.size, slot.bytes_read - head_pad)
                                     : std::size_t{0};
        if (publish_filled_host && avail_logical > 0) {
          // Copy only completely filled leading `host_chunks` from staging into caller's pageable
          // host buffers before publishing valid `HOST` chunks (never partial chunks or `DEVICE`).
          copy_staged_to_host(slot, avail_logical);
          slot.op.publish_filled_chunks(avail_logical);
        }
      } else if (slot.needs_h2d && publish_filled_host && slot.bytes_read > 0) {
        // For an intersecting dual-target scatter op, short-read host publication was deferred so
        // GPU never races caller reuse. Now that H2D will never launch, publish only fully-filled
        // valid `HOST` prefix chunks (never partial chunks, never `DEVICE`).
        slot.op.publish_filled_chunks(slot.bytes_read);
      }
    }
    release_copy_event(slot);
    unpin_slot_primary_context(slot);
    (void)detach_slot_non_primary_context(slot);
    release_staging_blocks(slot);
    auto* const req_node = std::exchange(slot.node, nullptr);
    release_node_worker_credit(req_node);
    slot.op.finish_error(error);
    _cuda_ctx_cache.mark_user_callback_ran();
    release_slot(slot);
  }

  /// Complete a pure-device or dual-target slot once its H2D copy has landed on the GPU.
  void finish_device_copy_success(IoSlot& slot) noexcept
  {
    release_copy_event(slot);
    unpin_slot_primary_context(slot);
    if (auto const detach_rc = detach_slot_non_primary_context(slot); detach_rc != CUDA_SUCCESS) {
      // Fail straight (P1-13): `cuCtxSetCurrent(nullptr)` failed to detach caller's non-primary
      // context before emitting callbacks. Suppress `DEVICE` ready, keep `_bound_ctx` intact, and
      // propagate `CudaError(detach_rc)` instead of silently succeeding with caller context left
      // bound on the worker thread.
      suppress_slot_device(slot);
      release_staging_blocks(slot);
      if (slot.has_host_target) {
        emit_device_or_dual_ready(slot, /*emit_host=*/true, /*notify_device=*/false);
      }
      auto* const req_node = std::exchange(slot.node, nullptr);
      release_node_worker_credit(req_node);
      slot.op.finish_error(make_cuda_error(detach_rc, "cuCtxSetCurrent"),
                           is_context_dead_cuda_error(detach_rc));
      _cuda_ctx_cache.mark_user_callback_ran();
      release_slot(slot);
      _may_expand = true;
      return;
    }
    release_staging_blocks(slot);

    bool notify_device = false;
    if (slot.needs_h2d && !slot.device_settled && slot.op.slice != nullptr) {
      slot.device_settled = true;
      auto const expected = slot.op.slice->device_range.value_or(slot.op.slice->range).size;
      if (slot.node != nullptr) {
        notify_device = slot.node->device_tracker.record_device_bytes_copied(
          slot.op.slice_index, expected, slot.device_copy_range.size, &_slice_device_pool);
      } else {
        notify_device = (slot.device_copy_range.size >= expected);
      }
    }

    emit_device_or_dual_ready(slot, /*emit_host=*/slot.has_host_target, notify_device);

    auto* const req_node = std::exchange(slot.node, nullptr);
    release_node_worker_credit(req_node);
    slot.op.settle_success_no_notify();
    _cuda_ctx_cache.mark_user_callback_ran();
    release_slot(slot);
    _may_expand = true;
  }

  /// Complete a pure-device or dual-target slot with a CUDA error once GPU is confirmed done
  /// accessing staging / caller host buffers (or the target CUDA context is confirmed dead).
  void finish_device_copy_error(IoSlot& slot,
                                CUresult rc,
                                std::string_view context,
                                bool target_context_dead = false) noexcept
  {
    suppress_slot_device(slot);
    bool const destroy_event =
      target_context_dead || is_context_dead_cuda_error(rc) || rc == CUDA_ERROR_INVALID_CONTEXT;
    release_copy_event(slot, destroy_event);
    unpin_slot_primary_context(slot);
    (void)detach_slot_non_primary_context(slot);
    release_staging_blocks(slot);

    // Full host disk read (and staged CPU memcpy, if applicable) already succeeded before H2D
    // failed, and GPU is no longer reading host memory: publish completed valid `HOST` targets
    // (never `DEVICE`).
    if (slot.has_host_target) {
      emit_device_or_dual_ready(slot, /*emit_host=*/true, /*notify_device=*/false);
    }

    auto* const req_node = std::exchange(slot.node, nullptr);
    release_node_worker_credit(req_node);
    bool const fatal =
      target_context_dead || is_context_dead_cuda_error(rc) || is_external_device_error(rc);
    slot.op.finish_error(make_cuda_error(rc, context), fatal);
    _cuda_ctx_cache.mark_user_callback_ran();
    release_slot(slot);
    _may_expand = true;
  }

  /// Populate `_copy_dsts`, `_copy_srcs`, `_copy_sizes` for `slot.device_copy_range` from
  /// `slot.op.iovecs` (zero hot-path heap allocations).
  void build_h2d_segments(IoSlot const& slot) noexcept
  {
    assert(slot.op.slice != nullptr && slot.op.slice->device_buffer != nullptr);
    auto const& slice            = *slot.op.slice;
    auto const effective_dev_rng = slice.device_range.value_or(slice.range);
    auto* const dev_base         = static_cast<std::uint8_t*>(slice.device_buffer);

    _copy_dsts.clear();
    _copy_srcs.clear();
    _copy_sizes.clear();

    assert(slot.device_copy_range.offset >= slot.op.io_range.offset);
    assert(slot.device_copy_range.offset >= effective_dev_rng.offset);
    std::size_t skip      = slot.device_copy_range.offset - slot.op.io_range.offset;
    std::size_t remaining = slot.device_copy_range.size;
    std::size_t dst_off   = slot.device_copy_range.offset - effective_dev_rng.offset;

    for (auto const& iov : slot.op.iovecs.span()) {
      if (remaining == 0) { break; }
      if (skip >= iov.iov_len) {
        skip -= iov.iov_len;
        continue;
      }
      auto const avail = iov.iov_len - skip;
      auto const take  = std::min(avail, remaining);
      _copy_dsts.push_back(dev_base + dst_off);
      _copy_srcs.push_back(static_cast<std::uint8_t const*>(iov.iov_base) + skip);
      _copy_sizes.push_back(take);
      dst_off += take;
      remaining -= take;
      skip = 0;
    }
    assert(remaining == 0 && !_copy_dsts.empty());
  }

  /// Returns true iff `[ptr, ptr + size)` is proven CUDA page-locked host memory in `device_id`'s
  /// context (using an O(1) UVA address-range fast path with a 4 KiB page-by-page fallback). Any
  /// failure or non-pinned page conservatively returns false so the reactor routes dual-target
  /// copies through pinned staging instead of calling `cuMemcpyAsync` on pageable memory.
  [[nodiscard]] bool is_host_range_cuda_pinned(int device_id,
                                               CUstream stream,
                                               CUcontext legacy_ctx,
                                               void const* ptr,
                                               std::size_t size) noexcept
  {
    if (ptr == nullptr || size == 0) { return false; }
    auto const bind_res = _cuda_ctx_cache.bind(device_id >= 0 ? device_id : 0);
    if (bind_res.rc != CUDA_SUCCESS) { return false; }
    kvikio::cudaAPI* cuda = nullptr;
    try {
      cuda = &kvikio::cudaAPI::instance();
    } catch (...) {
      return false;
    }

    bool require_portable = false;
    if (!is_default_cuda_stream(stream)) {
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
          base_dev_ptr >= alloc_base &&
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

  /// After DMA may have been launched on `slot.copy_stream`, `CUDA_ERROR_INVALID_CONTEXT` is
  /// ambiguous (it may reflect a stale/missing thread binding rather than target-context death).
  /// Detach our thread binding, re-bind `slot.copy_ctx` directly (never calling `cuDeviceGet` or
  /// `cuDevicePrimaryCtxRetain`), and only settle without `cuStreamQuery == CUDA_SUCCESS` if
  /// re-bind or a freshly bound `cuStreamQuery` + `cuEventCreate` probe ON `slot.copy_ctx` proves
  /// `slot.copy_ctx` or the CUDA driver is dead. Returns true iff `slot` was settled.
  [[nodiscard]] bool handle_invalid_context_after_launch(IoSlot& slot,
                                                         kvikio::cudaAPI& cuda,
                                                         CUresult orig_rc,
                                                         char const* orig_op,
                                                         bool success_on_stream_idle) noexcept
  {
    _cuda_ctx_cache.detach_current_binding();
    auto const rebind = _cuda_ctx_cache.bind_slot_context(slot.copy_ctx,
                                                          slot.copy_device,
                                                          slot.copy_device_id,
                                                          slot.copy_ctx_is_primary,
                                                          /*verify_current=*/true);
    if (rebind.rc != CUDA_SUCCESS) {
      if (rebind.target_context_dead) {
        finish_device_copy_error(slot, rebind.rc, "cuCtxSetCurrent", /*target_context_dead=*/true);
        return true;
      }
      return false;
    }
    auto const stream_rc = cuda.StreamQuery(slot.copy_stream);
    if (stream_rc == CUDA_SUCCESS) {
      if (success_on_stream_idle) {
        release_copy_event(slot, /*destroy_event=*/true);
        finish_device_copy_success(slot);
      } else {
        finish_device_copy_error(slot, orig_rc, orig_op);
      }
      return true;
    }
    if (is_context_dead_cuda_error(stream_rc)) {
      finish_device_copy_error(slot, stream_rc, "cuStreamQuery", /*target_context_dead=*/true);
      return true;
    }
    if (is_external_device_error(stream_rc)) {
      auto const probe = _cuda_ctx_cache.probe_bound_context_poisoned(cuda, slot.copy_ctx);
      if (probe.dead) {
        finish_device_copy_error(
          slot, probe.terminal_rc, "cuStreamQuery", /*target_context_dead=*/true);
        return true;
      }
    }
    return false;
  }

  /// Transition a completed `READING` slot with `slot.needs_h2d == true` into async H2D copy.
  void start_device_copy(IoSlot& slot) noexcept
  {
    // If the request was already cancelled/errored before H2D launch, skip CUDA work entirely:
    // GPU never touches these buffers, so staging releases immediately and valid HOST publishes.
    if (!slot.op.coordinator->should_continue()) {
      suppress_slot_device(slot);
      release_staging_blocks(slot);
      if (slot.has_host_target) {
        emit_device_or_dual_ready(slot, /*emit_host=*/true, /*notify_device=*/false);
      }
      auto* const req_node = std::exchange(slot.node, nullptr);
      release_node_worker_credit(req_node);
      slot.op.finish_error(canceled_error());
      _cuda_ctx_cache.mark_user_callback_ran();
      release_slot(slot);
      _may_expand = true;
      return;
    }

    int const device_id   = slot.copy_device_id >= 0 ? slot.copy_device_id : 0;
    kvikio::cudaAPI* cuda = nullptr;
    try {
      cuda = &kvikio::cudaAPI::instance();
    } catch (...) {
      finish_device_copy_error(slot, CUDA_ERROR_NO_DEVICE, "cudaAPI", /*target_context_dead=*/true);
      return;
    }

    // Fault Path #1: resolve and bind the exact CUDA context for `slot.copy_stream`. No DMA has
    // been launched yet, so settling immediately on failure is always DMA-safe.
    bool const named_stream = !kvikio::is_default_cuda_stream(slot.copy_stream);
    CUcontext stream_ctx{nullptr};
    if (named_stream && cuda->StreamGetCtx != nullptr) {
      auto ctx_rc = cuda->StreamGetCtx(slot.copy_stream, &stream_ctx);
      if (ctx_rc == CUDA_ERROR_NOT_INITIALIZED) {
        if (auto const init_rc = cuda->Init(0); init_rc == CUDA_SUCCESS) {
          ctx_rc = cuda->StreamGetCtx(slot.copy_stream, &stream_ctx);
        } else {
          finish_device_copy_error(slot, init_rc, "cuInit", is_context_dead_cuda_error(init_rc));
          return;
        }
      }
      if (ctx_rc != CUDA_SUCCESS) {
        finish_device_copy_error(
          slot, ctx_rc, "cuStreamGetCtx", is_context_dead_cuda_error(ctx_rc));
        return;
      }
    } else if (!named_stream && slot.node != nullptr) {
      // P0-7: legacy/null streams execute in the caller thread's active CUDA context on `device_id`
      // captured at `Operation::start()` (falls back to primary context when nullptr).
      stream_ctx = slot.node->legacy_ctx();
    }

    CUcontext primary_ctx{nullptr};
    if (stream_ctx != nullptr) {
      primary_ctx = _cuda_ctx_cache.find_cached(device_id);
      if (primary_ctx == nullptr) {
        auto const retained = _cuda_ctx_cache.retain_primary(device_id);
        if (retained.rc != CUDA_SUCCESS) {
          finish_device_copy_error(
            slot, retained.rc, "cuDevicePrimaryCtxRetain", retained.target_context_dead);
          return;
        }
        primary_ctx = retained.ctx;
      }
    }

    bool const use_non_primary = (stream_ctx != nullptr && stream_ctx != primary_ctx);
    if (!use_non_primary) {
      auto const bind_res = _cuda_ctx_cache.bind(device_id, /*verify_current=*/!named_stream);
      if (bind_res.rc != CUDA_SUCCESS) {
        finish_device_copy_error(
          slot, bind_res.rc, "cuCtxSetCurrent", bind_res.target_context_dead);
        return;
      }
      slot.copy_ctx            = bind_res.ctx;
      slot.copy_device         = bind_res.device;
      slot.copy_ctx_is_primary = true;
      slot.copy_event_owned    = false;
    } else {
      auto const bind_res =
        _cuda_ctx_cache.bind_non_primary(stream_ctx, /*verify_current=*/!named_stream);
      if (bind_res.rc != CUDA_SUCCESS) {
        finish_device_copy_error(
          slot, bind_res.rc, "cuCtxSetCurrent", bind_res.target_context_dead);
        return;
      }
      slot.copy_ctx            = stream_ctx;
      slot.copy_device         = bind_res.device;
      slot.copy_ctx_is_primary = false;
      slot.copy_event_owned    = true;
    }

    // Reject capturing or invalidated streams before pinning primary context, acquiring a CUevent,
    // or launching any H2D copy. Because zero DMA has been submitted on this slot, failing
    // straight without retrying or inferring context death is DMA-safe.
    if (auto const cap_rc = check_stream_not_capturing(*cuda, slot.copy_stream);
        cap_rc != CUDA_SUCCESS) {
      finish_device_copy_error(
        slot, cap_rc, "cuStreamIsCapturing", is_context_dead_cuda_error(cap_rc));
      return;
    }

    if (slot.copy_ctx_is_primary) {
      _cuda_ctx_cache.pin_primary(device_id, slot.copy_ctx);
      slot.copy_ctx_pinned = true;
    }

    // Fault Path #2: acquire a `CUevent` in `slot.copy_ctx` (pooled for primary contexts; owned
    // one-shot event for caller-owned non-primary named streams, destroyed before settlement).
    CUevent ev{nullptr};
    CUresult const ev_rc = slot.copy_event_owned ? cuda->EventCreate(&ev, CU_EVENT_DISABLE_TIMING)
                                                 : _event_pool.acquire(device_id, ev);
    if (ev_rc != CUDA_SUCCESS) {
      finish_device_copy_error(slot, ev_rc, "cuEventCreate", is_context_dead_cuda_error(ev_rc));
      return;
    }

    // Fault Path #3: launch batched/looped H2D copy with pre-allocated scratch spans.
    build_h2d_segments(slot);
    CUresult copy_rc = CUDA_ERROR_UNKNOWN;
    try {
      copy_rc = cuda->cuda_memcpy_batch_async_noexcept(_copy_dsts,
                                                       _copy_srcs,
                                                       _copy_sizes,
                                                       slot.copy_stream,
                                                       _copy_dst_scratch,
                                                       _copy_src_scratch);
    } catch (...) {
      copy_rc = CUDA_ERROR_UNKNOWN;
    }
    if (copy_rc != CUDA_SUCCESS) {
      if (slot.copy_event_owned || is_context_dead_cuda_error(copy_rc) ||
          copy_rc == CUDA_ERROR_INVALID_CONTEXT) {
        (void)cuda->EventDestroy(ev);
      } else {
        _event_pool.release(device_id, ev);
      }
      suppress_slot_device(slot);
      if (is_context_dead_cuda_error(copy_rc)) {
        finish_device_copy_error(slot, copy_rc, "cuMemcpyBatchAsync", /*target_context_dead=*/true);
        return;
      }
      if (copy_rc == CUDA_ERROR_INVALID_CONTEXT &&
          handle_invalid_context_after_launch(slot,
                                              *cuda,
                                              copy_rc,
                                              "cuMemcpyBatchAsync",
                                              /*success_on_stream_idle=*/false)) {
        return;
      }
      // Non-dead failure (including `CUDA_ERROR_EXTERNAL_DEVICE` before context-poisoning proof):
      // in a multi-segment `cuMemcpyAsync` fallback loop, earlier segments may already be queued
      // on `slot.copy_stream` and still reading staging / caller host buffers. Drain
      // asynchronously via `cuStreamQuery` before releasing staging or notifying HOST.
      slot.state          = SlotState::COPYING;
      slot.copy_poll_mode = CopyPollMode::STREAM_QUERY;
      slot.copy_error     = copy_rc;
      slot.copy_error_op  = "cuMemcpyBatchAsync";
      _pending_copies.push_back(slot.index);
      return;
    }

    // Fault Path #4: record completion event on `slot.copy_stream`.
    CUresult record_rc = CUDA_ERROR_UNKNOWN;
    try {
      record_rc = cuda->EventRecord(ev, slot.copy_stream);
    } catch (...) {
      record_rc = CUDA_ERROR_UNKNOWN;
    }
    if (record_rc != CUDA_SUCCESS) {
      if (slot.copy_event_owned || is_context_dead_cuda_error(record_rc) ||
          record_rc == CUDA_ERROR_INVALID_CONTEXT) {
        (void)cuda->EventDestroy(ev);
      } else {
        _event_pool.release(device_id, ev);
      }
      suppress_slot_device(slot);
      if (is_context_dead_cuda_error(record_rc)) {
        finish_device_copy_error(slot, record_rc, "cuEventRecord", /*target_context_dead=*/true);
        return;
      }
      if (record_rc == CUDA_ERROR_INVALID_CONTEXT &&
          handle_invalid_context_after_launch(slot,
                                              *cuda,
                                              record_rc,
                                              "cuEventRecord",
                                              /*success_on_stream_idle=*/false)) {
        return;
      }
      // H2D is ALREADY queued on `slot.copy_stream`; hold slot & staging until `cuStreamQuery`
      // confirms the stream drained (or proves the target context is dead).
      slot.state          = SlotState::COPYING;
      slot.copy_poll_mode = CopyPollMode::STREAM_QUERY;
      slot.copy_error     = record_rc;
      slot.copy_error_op  = "cuEventRecord";
      _pending_copies.push_back(slot.index);
      return;
    }

    slot.state          = SlotState::COPYING;
    slot.copy_event     = ev;
    slot.copy_poll_mode = CopyPollMode::EVENT_QUERY;
    slot.copy_error     = CUDA_SUCCESS;
    slot.copy_error_op  = nullptr;
    _pending_copies.push_back(slot.index);
  }

  /// Poll one `COPYING` slot; returns true if the slot settled & was released.
  [[nodiscard]] bool try_complete_copy_slot(IoSlot& slot) noexcept
  {
    bool const verify_current = kvikio::is_default_cuda_stream(slot.copy_stream);
    auto const bind_res       = _cuda_ctx_cache.bind_slot_context(slot.copy_ctx,
                                                            slot.copy_device,
                                                            slot.copy_device_id,
                                                            slot.copy_ctx_is_primary,
                                                            verify_current);
    if (bind_res.rc != CUDA_SUCCESS) {
      if (bind_res.target_context_dead) {
        finish_device_copy_error(
          slot, bind_res.rc, "cuCtxSetCurrent", /*target_context_dead=*/true);
        return true;
      }
      return false;
    }

    kvikio::cudaAPI* cuda = nullptr;
    try {
      cuda = &kvikio::cudaAPI::instance();
    } catch (...) {
      return false;
    }

    if (slot.copy_poll_mode == CopyPollMode::EVENT_QUERY) {
      auto const ev_rc = cuda->EventQuery(slot.copy_event);
      if (ev_rc == CUDA_SUCCESS) {
        finish_device_copy_success(slot);
        return true;
      }
      if (ev_rc == CUDA_ERROR_NOT_READY) { return false; }
      if (is_context_dead_cuda_error(ev_rc)) {
        finish_device_copy_error(slot, ev_rc, "cuEventQuery", /*target_context_dead=*/true);
        return true;
      }
      if (ev_rc == CUDA_ERROR_INVALID_CONTEXT) {
        return handle_invalid_context_after_launch(
          slot, *cuda, ev_rc, "cuEventQuery", /*success_on_stream_idle=*/true);
      }

      // Fault Paths #5 & #6: `cuEventQuery` also reports errors of earlier asynchronous GPU work
      // (or recoverable `CUDA_ERROR_EXTERNAL_DEVICE`), so an error on the event proves neither
      // that our copy finished nor that it failed. Ask the stream it runs on before releasing
      // staging or resolving the request.
      auto const stream_rc = cuda->StreamQuery(slot.copy_stream);
      if (stream_rc == CUDA_SUCCESS) {
        finish_device_copy_success(slot);
        return true;
      }
      if (is_context_dead_cuda_error(stream_rc)) {
        finish_device_copy_error(slot, stream_rc, "cuStreamQuery", /*target_context_dead=*/true);
        return true;
      }
      if (is_external_device_error(stream_rc)) {
        auto const probe = _cuda_ctx_cache.probe_bound_context_poisoned(*cuda, slot.copy_ctx);
        if (probe.dead) {
          finish_device_copy_error(
            slot, probe.terminal_rc, "cuStreamQuery", /*target_context_dead=*/true);
          return true;
        }
      }
      if (stream_rc == CUDA_ERROR_INVALID_CONTEXT) {
        return handle_invalid_context_after_launch(
          slot, *cuda, stream_rc, "cuStreamQuery", /*success_on_stream_idle=*/true);
      }
      // `CUDA_ERROR_NOT_READY` or non-dead stream error: copy may still read staging / write
      // destination; keep holding slot & staging blocks and poll again on the next tick.
      return false;
    }

    // `CopyPollMode::STREAM_QUERY`: draining after non-dead H2D launch or `cuEventRecord` fail.
    auto const stream_rc = cuda->StreamQuery(slot.copy_stream);
    if (is_context_dead_cuda_error(stream_rc)) {
      finish_device_copy_error(slot, stream_rc, "cuStreamQuery", /*target_context_dead=*/true);
      return true;
    }
    if (is_external_device_error(stream_rc)) {
      auto const probe = _cuda_ctx_cache.probe_bound_context_poisoned(*cuda, slot.copy_ctx);
      if (probe.dead) {
        finish_device_copy_error(
          slot, probe.terminal_rc, "cuStreamQuery", /*target_context_dead=*/true);
        return true;
      }
    }
    if (stream_rc == CUDA_ERROR_INVALID_CONTEXT) {
      auto const orig_err = slot.copy_error != CUDA_SUCCESS ? slot.copy_error : stream_rc;
      auto const* orig_op = slot.copy_error_op != nullptr ? slot.copy_error_op : "cuStreamQuery";
      return handle_invalid_context_after_launch(
        slot, *cuda, orig_err, orig_op, /*success_on_stream_idle=*/false);
    }
    if (stream_rc == CUDA_SUCCESS) {
      auto const err = slot.copy_error != CUDA_SUCCESS ? slot.copy_error : stream_rc;
      auto const* op = slot.copy_error_op != nullptr ? slot.copy_error_op : "CUDA H2D copy";
      finish_device_copy_error(slot, err, op);
      return true;
    }
    return false;
  }

  void poll_copy_completions() noexcept
  {
    if (_pending_copies.empty()) { return; }
    std::size_t write_idx = 0;
    for (std::size_t read_idx = 0; read_idx < _pending_copies.size(); ++read_idx) {
      int const slot_idx = _pending_copies[read_idx];
      auto& slot         = _slots[static_cast<std::size_t>(slot_idx)];
      if (slot.state != SlotState::COPYING) { continue; }
      if (!try_complete_copy_slot(slot)) { _pending_copies[write_idx++] = slot_idx; }
    }
    _pending_copies.resize(write_idx);
  }

  void cancel_node(RequestNode* node, ErrorType const& error) noexcept
  {
    auto const bytes  = node->remaining_bytes();
    auto* const owner = node->owner;
    _reactor._queued_bytes.fetch_sub(bytes, std::memory_order_relaxed);

    // If the node's current slice was partially expanded and its unexpanded suffix intersects
    // `effective_device_range`, suppress `DEVICE` for that slice so already-inflight segments
    // cannot falsely emit an incomplete `DEVICE` notification (while preserving `DEVICE` if the
    // unexpanded suffix is disjoint from `device_range`).
    if (!node->empty() && (node->chunk_cursor != 0 || node->byte_cursor != 0)) {
      auto const& slice = node->slices()[node->slice_index];
      if (slice.device_buffer != nullptr) {
        std::size_t const rem_begin =
          !slice.host_chunks.empty()
            ? (slice.host_chunks[node->chunk_cursor].range.offset + node->byte_cursor)
            : (slice.range.offset + node->byte_cursor);
        std::size_t const rem_end = slice.range.end();
        auto const dev_range      = slice.device_range.value_or(slice.range);
        auto const isect_begin    = std::max(rem_begin, dev_range.offset);
        auto const isect_end      = std::min(rem_end, dev_range.end());
        if (isect_end > isect_begin) {
          node->device_tracker.suppress_device_slice(
            node->slice_index, dev_range.size, isect_end - isect_begin, &_slice_device_pool);
        }
        if (slice.host_chunks.empty() && slice.host_buffer != nullptr) {
          node->device_tracker.suppress_split_host(node->slice_index,
                                                   contiguous_host_chunk_key,
                                                   slice.range.size,
                                                   rem_end - rem_begin,
                                                   &_slice_device_pool);
        } else if (!slice.host_chunks.empty() && node->byte_cursor != 0) {
          auto const& chunk = slice.host_chunks[node->chunk_cursor];
          node->device_tracker.suppress_split_host(node->slice_index,
                                                   node->chunk_cursor,
                                                   chunk.range.size,
                                                   chunk.range.size - node->byte_cursor,
                                                   &_slice_device_pool);
        }
      }
    }

    release_node_worker_credit(node);
    // Settling the node's single credit may destroy `Operation` immediately; touch nothing on
    // `node` afterwards.
    owner->report_error(error);
    _cuda_ctx_cache.mark_user_callback_ran();
  }

  void clear_low_grant() noexcept
  {
    _low_grant_node     = nullptr;
    _low_grant_ops_left = 0;
  }

  void clear_low_queue_state() noexcept
  {
    clear_low_grant();
    _low_in_progress_node = nullptr;
    _low_pass_bypass      = nullptr;
    _low_pass_blocker     = nullptr;
    _high_turns_over_low  = 0;
  }

  [[nodiscard]] bool node_is_runnable_now(RequestNode const& node) noexcept
  {
    if (!_staging_free.empty() || _staging_blocks.empty() || node.empty()) { return true; }
    auto const& cur_slice = node.slices()[node.slice_index];
    bool const has_host_target =
      (cur_slice.host_buffer != nullptr || !cur_slice.host_chunks.empty());
    bool const has_device_target = (cur_slice.device_buffer != nullptr);
    if (!has_device_target) { return true; }
    if (!has_host_target) { return false; }
    return !classify_dual_target_op(node, cur_slice).use_staging;
  }

  void cancel_stopped_work() noexcept
  {
    auto const epoch = _reactor._stop_epoch.load(std::memory_order_seq_cst);
    if (epoch == _scanned_stop_epoch) return;
    // Record the observed epoch before sweeping so a stop arriving concurrently bumps `_stop_epoch`
    // past `_scanned_stop_epoch` and triggers another pass.
    _scanned_stop_epoch = epoch;

    bool removed_runnable_high  = false;
    bool any_runnable_high_left = false;
    bool any_runnable_low_left  = false;
    bool removed_grant_owner    = false;
    bool removed_low_blocker    = false;

    auto const stopped = [](RequestNode const& node) noexcept {
      return !node.owner->should_continue();
    };
    _local_high.remove_if(
      [&](RequestNode const& node) noexcept {
        if (stopped(node)) { return true; }
        if (!any_runnable_high_left && node_is_runnable_now(node)) {
          any_runnable_high_left = true;
        }
        return false;
      },
      [&](RequestNode* node) noexcept {
        if (!removed_runnable_high && node_is_runnable_now(*node)) { removed_runnable_high = true; }
        cancel_node(node, canceled_error());
      });
    _local_low.remove_if(
      [&](RequestNode const& node) noexcept {
        if (stopped(node)) { return true; }
        if (!any_runnable_low_left && node_is_runnable_now(node)) { any_runnable_low_left = true; }
        return false;
      },
      [&](RequestNode* node) noexcept {
        // Compare tracked pointers before `cancel_node` settles the credit and may destroy `node`.
        if (node == _low_grant_node) {
          removed_grant_owner = true;
          clear_low_grant();
        }
        if (node == _low_pass_blocker) {
          removed_low_blocker = true;
          _low_pass_blocker   = nullptr;
        }
        // The one bypass this pass may itself be stalled, so it need not be the blocker.
        if (node == _low_pass_bypass) { _low_pass_bypass = nullptr; }
        if (node == _low_in_progress_node) {
          _low_in_progress_node = std::exchange(_low_pass_bypass, nullptr);
        }
        cancel_node(node, canceled_error());
      });
    if (_local_low.empty()) { clear_low_queue_state(); }

    bool const no_runnable_high_left = !any_runnable_high_left;
    bool const low_runnable_now =
      any_runnable_low_left &&
      (no_runnable_high_left ||
       (_low_service_interval != 0 && _high_turns_over_low >= _low_service_interval));
    if (_low_pass_blocker == nullptr &&
        ((removed_runnable_high && no_runnable_high_left && any_runnable_low_left) ||
         ((removed_low_blocker || removed_grant_owner) && low_runnable_now))) {
      _may_expand         = true;
      _stalled_on_staging = false;
    }
  }

  void drain_wake_fd() noexcept
  {
    std::uint64_t value = 0;
    for (;;) {
      auto const rc = ::read(_reactor._wake_fd.get(), &value, sizeof(value));
      if (rc >= 0 || errno != EINTR) break;
    }
  }

  void reap_completions(bool failed = false) noexcept
  {
    auto const count = _ring.peek(_cqes);
    for (auto* cqe : std::span{_cqes.data(), count}) {
      auto const user_data = io_uring_cqe_get_data64(cqe);
      auto const result    = cqe->res;
      _ring.seen(cqe);

      // Defensive guard for internal timeout CQEs; holds no inflight credit.
      if (user_data == LIBURING_UDATA_TIMEOUT) continue;
      // Internal eventfd poll wakeup; holds no inflight credit and must not trigger extra
      // expansion on its own (`drain_incoming()` sets `_may_expand` if a request actually arrived).
      if (user_data == wake_user_data) {
        _wake_armed = false;
        drain_wake_fd();
        continue;
      }

      if (user_data >= _slots.size()) continue;
      auto& slot = _slots[user_data];
      if (slot.state != SlotState::READING || _inflight == 0) continue;
      --_inflight;
      // A partial submit can leave both accepted and unsubmitted slots. After a fatal error
      // keep them all until the last read CQE, even if a late read completed successfully.
      if (failed) continue;
      _may_expand      = true;
      auto const index = slot.index;

      if (result < 0) {
        auto const errc = -result;
        if (errc == EINTR) {
          _incomplete.push_back(index);
        } else if (slot.op.use_direct_io && is_direct_io_runtime_error(errc)) {
          // The file system refused this O_DIRECT read: read it again through the page cache.
          slot.fallback_to_buffered();
          ++_direct_fallbacks;
          if (slot.used_fixed) { slot.allow_fixed = false; }
          _incomplete.push_back(index);
        } else if (slot.used_fixed && is_fixed_buffer_error(errc)) {
          // Kernel rejected READ_FIXED on buffered fd; disable fixed buffers for this ring.
          _fixed_buffers_registered = false;
          slot.allow_fixed          = false;
          _incomplete.push_back(index);
        } else {
          settle_slot_reading_error(slot, std::error_code{errc, std::generic_category()});
        }
        continue;
      }

      auto const completed = static_cast<std::size_t>(result);
      auto const remaining = slot.op.io_range.size - slot.bytes_read;
      if (completed > remaining) {
        settle_slot_reading_error(
          slot, std::make_error_code(std::errc::io_error), /*publish_filled_host=*/false);
        continue;
      }
      slot.bytes_read += completed;

      if (slot.bytes_read >= slot.op.expected_bytes) {
        if (slot.staged_dual_target) { copy_staged_to_host(slot, slot.logical_range.size); }
        bool const is_contiguous_dual = slot.has_host_target && slot.op.slice != nullptr &&
                                        slot.op.slice->device_buffer != nullptr &&
                                        slot.op.slice->host_chunks.empty();
        if (slot.needs_h2d) {
          start_device_copy(slot);
        } else if (slot.staged_dual_target || is_contiguous_dual) {
          // Disjoint segment of a staged or contiguous dual-target slice (no H2D needed): release
          // any staging immediately and accumulate/emit HOST readiness via worker progress
          // tracking so all ops of a split contiguous dual-target slice share one counter.
          release_staging_blocks(slot);
          emit_device_or_dual_ready(slot, /*emit_host=*/true, /*notify_device=*/false);
          auto* const req_node = std::exchange(slot.node, nullptr);
          release_node_worker_credit(req_node);
          slot.op.settle_success_no_notify();
          _cuda_ctx_cache.mark_user_callback_ran();
          release_slot(slot);
        } else {
          auto* const req_node = std::exchange(slot.node, nullptr);
          release_node_worker_credit(req_node);
          slot.op.finish_success();
          _cuda_ctx_cache.mark_user_callback_ran();
          release_slot(slot);
        }
        continue;
      }
      // Never publish HOST chunks early for an op intersecting `device_range` (GPU will still read
      // them during H2D) or a staged dual-target op (data is still in staging until CPU memcpy).
      if (completed > 0 && !slot.needs_h2d && !slot.staged_dual_target) {
        slot.op.publish_filled_chunks(slot.bytes_read);
        _cuda_ctx_cache.mark_user_callback_ran();
      }
      if (completed == 0) {
        // EOF before the range is filled: the file was truncated after it was opened.
        settle_slot_reading_error(slot, std::make_error_code(std::errc::io_error));
        continue;
      }

      _incomplete.push_back(index);
    }
  }

  void resubmit_incomplete()
  {
    std::size_t submitted_count = 0;
    auto input                  = _incomplete.begin();
    while (input != _incomplete.end() && !_stop_token.stop_requested()) {
      auto& slot = _slots[static_cast<std::size_t>(*input)];
      if (slot.state != SlotState::READING) {
        ++input;
        continue;
      }
      if (!slot.op.coordinator->should_continue()) {
        settle_slot_reading_error(slot, canceled_error());
        ++input;
        continue;
      }
      try {
        // Rebuilding a direct read's suffix can allocate. Keep it inside the slot's error
        // boundary, never in CQE processing (which also runs during shutdown).
        if (slot.prepare_remaining_iovecs(_reactor._config.submission_cap)) { ++_direct_fallbacks; }
        auto* sqe = _ring.get_sqe();
        if (sqe == nullptr) break;
        slot.prepare_sqe(sqe, _fixed_buffers_registered);
        ++submitted_count;
      } catch (...) {
        settle_slot_reading_error(slot, std::current_exception());
      }
      ++input;
    }
    _incomplete.erase(_incomplete.begin(), input);
    if (submitted_count != 0) submit_prepared(submitted_count);
  }

  void submit_prepared(std::size_t count)
  {
    auto const before   = _inflight;
    auto const error    = _ring.submit(count, _inflight, _stop_token);
    auto const accepted = std::min(_inflight - before, _prepared.size());
    // Only initial reads contribute to the gauges (retries leave `_prepared` empty).
    for (std::size_t i = 0; i < accepted; ++i) {
      auto const& op = _slots[static_cast<std::size_t>(_prepared[i])].op;
      _bytes_submitted += op.io_range.size;
      if (op.use_direct_io) { ++_direct_ops; }
    }
    _prepared.clear();
    if (error != 0) {
      throw std::system_error(error, std::generic_category(), "io_uring reactor: io_uring_submit");
    }
  }

  [[nodiscard]] bool candidate_blocks_mem_aligned(std::size_t count,
                                                  std::uint32_t mem_align) const noexcept
  {
    if (mem_align == 0) { return false; }
    auto const align = std::size_t{mem_align};
    for (std::size_t i = 0; i < count; ++i) {
      auto const blk_idx = static_cast<std::size_t>(_staging_free[_staging_free.size() - 1 - i]);
      if (reinterpret_cast<std::uintptr_t>(_staging_blocks[blk_idx]) % align != 0) { return false; }
    }
    return true;
  }

  /// Fill @p slot's staging blocks, O_DIRECT alignment, and iovecs for logical range
  /// `[logical_off, logical_off + max_logical_bytes)` capped to `usable_blocks * block_bytes`.
  /// Returns the actual logical byte count planned (always > 0 and <= @p max_logical_bytes).
  [[nodiscard]] std::size_t plan_staged_range_into_slot(RequestNode& node,
                                                        LocalFile const& file,
                                                        ReadSlice const& slice,
                                                        std::size_t slice_index,
                                                        std::size_t logical_off,
                                                        std::size_t max_logical_bytes,
                                                        IoSlot& slot,
                                                        std::size_t backlog,
                                                        bool shrink_for_direct_alignment = true)
  {
    auto const& alignment    = file.alignment();
    auto const file_size     = file.size();
    auto const usable_blocks = std::min(_staging_free.size(), _slot_iov_capacity);
    auto const block_bytes   = _staging_block_bytes;
    auto const target =
      std::min(dynamic_io_target(backlog, usable_blocks, block_bytes), usable_blocks * block_bytes);

    bool can_direct = direct_io_available(_reactor._config.use_direct_io, file.direct_io_fd()) &&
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
              candidate_blocks_mem_aligned(candidate_blocks, alignment.mem_align)) {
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

    slot.op.clear();
    slot.staging_block_indices.clear();

    slot.op.coordinator = node.owner;
    slot.op.file        = &file;
    slot.op.observer    = node.observer();
    slot.op.slice       = &slice;
    slot.op.slice_index = slice_index;
    slot.op.io_range    = phys_range;
    // Only bytes up to the end of the logical range are required; O_DIRECT EOF reads return fewer
    // bytes than the block-aligned physical length.
    slot.op.expected_bytes = (logical_off - phys_range.offset) + logical_bytes;

    std::size_t fill_remaining = phys_range.size;
    for (std::size_t i = 0; i < needed_blocks; ++i) {
      int const blk_idx = _staging_free.back();
      _staging_free.pop_back();
      slot.staging_block_indices.push_back(blk_idx);
      auto const chunk_len = std::min(block_bytes, fill_remaining);
      slot.op.iovecs.push_back(
        iovec{_staging_blocks[static_cast<std::size_t>(blk_idx)], chunk_len});
      fill_remaining -= chunk_len;
    }
    assert(fill_remaining == 0);

    if (can_direct && !is_direct_io_compatible(phys_range, slot.op.iovecs.span(), alignment)) {
      can_direct             = false;
      slot.op.io_range       = ByteRange{logical_off, logical_bytes};
      slot.op.expected_bytes = logical_bytes;
      auto const buf_blocks  = (logical_bytes + block_bytes - 1) / block_bytes;
      while (slot.staging_block_indices.size() > buf_blocks) {
        _staging_free.push_back(slot.staging_block_indices.back());
        slot.staging_block_indices.pop_back();
      }
      slot.op.iovecs.clear();
      std::size_t rem = logical_bytes;
      for (int const blk_idx : slot.staging_block_indices) {
        auto const len = std::min(block_bytes, rem);
        slot.op.iovecs.push_back(iovec{_staging_blocks[static_cast<std::size_t>(blk_idx)], len});
        rem -= len;
      }
      assert(rem == 0);
    }

    slot.op.fd            = can_direct ? file.direct_io_fd() : file.buffered_fd();
    slot.op.use_direct_io = can_direct;
    slot.logical_range    = ByteRange{logical_off, logical_bytes};
    slot.allow_fixed      = true;
    slot.used_fixed       = false;
    slot.device_settled   = false;
    return logical_bytes;
  }

  /// Plan one staged physical read op for a pure-device slice (zero hot-path heap allocations).
  PlanStep plan_staged_device_op(RequestNode& node, IoSlot& slot, std::size_t backlog)
  {
    assert(!node.empty());
    assert(!_staging_free.empty() && _staging_block_bytes != 0);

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
      node, *file_ptr, slice, slice_index, logical_off, remaining, slot, backlog);

    slot.device_copy_range        = slot.logical_range;
    slot.staged_chunk_byte_offset = 0;
    slot.has_host_target          = false;
    slot.needs_h2d                = true;
    slot.staged_dual_target       = false;
    slot.staged_subchunk          = false;
    slot.copy_device_id           = node.device_id();
    slot.copy_stream              = node.stream();

    node.byte_cursor += logical_bytes;
    node.consume_bytes(logical_bytes);
    bool const finished_slice = node.byte_cursor >= slice.range.size;
    if (finished_slice) { node.finish_current_slice(); }
    return {logical_bytes, finished_slice};
  }

  /// Plan one staged physical read op for a dual-target slice whose host destination is pageable
  /// (so `cuMemcpyAsync` always reads from pinned staging blocks and never blocks the worker).
  PlanStep plan_staged_dual_target_op(
    RequestNode& node,
    IoSlot& slot,
    std::size_t backlog,
    std::size_t max_bytes = std::numeric_limits<std::size_t>::max())
  {
    assert(!node.empty());
    assert(!_staging_free.empty() && _staging_block_bytes != 0);

    auto const* const file_ptr = dynamic_cast<LocalFile const*>(node.object());
    if (file_ptr == nullptr) {
      throw std::invalid_argument("io_uring reactor: request holds a foreign object");
    }
    auto const slice_index = node.slice_index;
    auto const& slice      = node.slices()[slice_index];
    auto const dev_range   = slice.device_range.value_or(slice.range);

    auto const configure_dual_h2d = [&]() noexcept {
      auto const copy_begin = std::max(slot.logical_range.offset, dev_range.offset);
      auto const copy_end   = std::min(slot.logical_range.end(), dev_range.end());
      if (copy_end > copy_begin) {
        slot.device_copy_range = ByteRange{copy_begin, copy_end - copy_begin};
        slot.needs_h2d         = true;
        slot.copy_device_id    = node.device_id();
        slot.copy_stream       = node.stream();
      } else {
        slot.device_copy_range = {};
        slot.needs_h2d         = false;
      }
      slot.has_host_target    = true;
      slot.staged_dual_target = true;
    };

    if (slice.host_chunks.empty()) {
      auto const remaining     = std::min(slice.range.size - node.byte_cursor, max_bytes);
      auto const logical_off   = slice.range.offset + node.byte_cursor;
      auto const logical_bytes = plan_staged_range_into_slot(
        node, *file_ptr, slice, slice_index, logical_off, remaining, slot, backlog);
      slot.staged_chunk_byte_offset = 0;
      slot.staged_subchunk          = false;
      configure_dual_h2d();

      node.byte_cursor += logical_bytes;
      node.consume_bytes(logical_bytes);
      bool const finished_slice = node.byte_cursor >= slice.range.size;
      if (finished_slice) { node.finish_current_slice(); }
      return {logical_bytes, finished_slice};
    }

    // Scatter `host_chunks`: compute the usable staging budget first.
    auto const usable_blocks = std::min(_staging_free.size(), _slot_iov_capacity);
    auto const block_bytes   = _staging_block_bytes;
    auto const target =
      std::min(dynamic_io_target(backlog, usable_blocks, block_bytes), usable_blocks * block_bytes);

    auto const first_chunk_idx = node.chunk_cursor;
    auto const& first_chunk    = slice.host_chunks[first_chunk_idx];
    auto const chunk_rem       = first_chunk.range.size - node.byte_cursor;

    if (node.byte_cursor != 0 || chunk_rem > target) {
      // Single pageable chunk larger than current staging target (or continuation of one): split
      // across staged sub-chunk ops tracked in `RequestNode::device_tracker`.
      auto const chunk_off     = node.byte_cursor;
      auto const logical_off   = first_chunk.range.offset + chunk_off;
      auto const logical_bytes = plan_staged_range_into_slot(
        node, *file_ptr, slice, slice_index, logical_off, chunk_rem, slot, backlog);
      slot.op.chunks                = ChunkRange{first_chunk_idx, 1};
      slot.staged_chunk_byte_offset = chunk_off;
      slot.staged_subchunk          = true;
      configure_dual_h2d();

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

    // Whole-chunk coalescing: group consecutive on-disk contiguous `host_chunks` whose combined
    // bytes fit within `target` and `wide_iovec_capacity` (never splitting a chunk unnecessarily
    // and avoiding an extra disk SQE when a contiguous trailing chunk already fits in the staged
    // op; any non-contiguous or subsequent disjoint chunks bypass staging on the next pass).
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
                                                           slot,
                                                           backlog,
                                                           /*shrink_for_direct_alignment=*/false);
    assert(logical_bytes == group_bytes);
    slot.op.chunks                = ChunkRange{first_chunk_idx, group_count};
    slot.staged_chunk_byte_offset = 0;
    slot.staged_subchunk          = false;
    configure_dual_h2d();

    node.chunk_cursor += group_count;
    node.consume_bytes(logical_bytes);
    bool const finished_slice = node.chunk_cursor >= slice.host_chunks.size();
    if (finished_slice) { node.finish_current_slice(); }
    return {logical_bytes, finished_slice};
  }

  struct DualTargetPlanHint {
    bool use_staging{false};
    std::size_t max_bytes{std::numeric_limits<std::size_t>::max()};
    std::size_t max_chunk_end{std::numeric_limits<std::size_t>::max()};
  };

  /// Classify the upcoming op of dual-target slice @p cur_slice:
  /// - Disjoint prefixes/suffixes (or pinned intersecting regions) read straight into caller host
  ///   buffers with zero staging and zero extra CPU memcpy, stopping right before any intersecting
  ///   pageable region.
  /// - Intersecting pageable regions route through pinned staging (capped to `device_range.end()`
  ///   for contiguous slices so any disjoint trailing suffix still bypasses staging).
  [[nodiscard]] DualTargetPlanHint classify_dual_target_op(RequestNode const& node,
                                                           ReadSlice const& cur_slice) noexcept
  {
    auto const dev_range = cur_slice.device_range.value_or(cur_slice.range);
    int const device_id  = node.device_id() >= 0 ? node.device_id() : 0;

    if (cur_slice.host_chunks.empty()) {
      assert(cur_slice.host_buffer != nullptr);
      auto const cur_off = cur_slice.range.offset + node.byte_cursor;
      if (cur_off >= dev_range.end()) { return {}; }
      auto const check_off           = std::max(cur_off, dev_range.offset);
      auto const check_len           = dev_range.end() - check_off;
      auto const* const dev_host_ptr = static_cast<std::uint8_t const*>(cur_slice.host_buffer) +
                                       (check_off - cur_slice.range.offset);
      if (is_host_range_cuda_pinned(
            device_id, node.stream(), node.legacy_ctx(), dev_host_ptr, check_len)) {
        return {};
      }
      if (cur_off < dev_range.offset) {
        return {false, dev_range.offset - cur_off, std::numeric_limits<std::size_t>::max()};
      }
      return {true, dev_range.end() - cur_off, std::numeric_limits<std::size_t>::max()};
    }

    if (node.byte_cursor != 0) {
      return {
        true, std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()};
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
        device_id, node.stream(), node.legacy_ctx(), ptr, isect_end - isect_begin);
    };

    if (chunk_needs_staging(first)) {
      return {
        true, std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()};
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
      if (chunk.range.size > max_dynamic_io_size - std::min(max_dynamic_io_size, run_size)) {
        break;
      }
      if (chunk_needs_staging(chunk)) {
        return {false, std::numeric_limits<std::size_t>::max(), i};
      }
      run_end = chunk.range.end();
      run_size += chunk.range.size;
    }
    return {};
  }

  struct ExpandPassResult {
    bool kept{false};
    std::size_t ops_done{0};
    bool stalled_on_staging{false};
  };

  // Expand up to `op_limit` physical operations of `node` directly into free slots. Counting
  // physical ops (rather than only finished slices) ensures large scatter or multi-GiB slices
  // still obey `slices_per_pass` and `low_service_quantum`. `kept` is true while `node` retains
  // remaining work (and its 1 credit); false once `node` is fully consumed or cancelled (caller
  // must not touch `node` afterwards).
  ExpandPassResult expand_node_pass(RequestNode* node, std::size_t op_limit) noexcept
  {
    std::size_t ops_done = 0;
    while (ops_done < op_limit && !_available_slots.empty() && !_stop_token.stop_requested()) {
      if (!node->owner->should_continue()) {
        cancel_node(node, canceled_error());
        return {false, ops_done, false};
      }
      if (node->empty()) {
        auto* const owner = node->owner;
        release_node_worker_credit(node);
        owner->on_complete();
        _cuda_ctx_cache.mark_user_callback_ran();
        return {false, ops_done, false};
      }

      auto const& cur_slice = node->slices()[node->slice_index];
      bool const has_host_target =
        (cur_slice.host_buffer != nullptr || !cur_slice.host_chunks.empty());
      bool const has_device_target = (cur_slice.device_buffer != nullptr);
      if (has_device_target && (_staging_blocks.empty() || _staging_block_bytes == 0)) {
        cancel_node(node, std::make_error_code(std::errc::operation_not_supported));
        return {false, ops_done, false};
      }
      bool const is_pure_device          = (!has_host_target && has_device_target);
      DualTargetPlanHint const dual_hint = (has_host_target && has_device_target)
                                             ? classify_dual_target_op(*node, cur_slice)
                                             : DualTargetPlanHint{};
      bool const is_staged_dual          = dual_hint.use_staging;

      if ((is_pure_device || is_staged_dual) && _staging_free.empty()) {
        // Backpressure: all staging blocks are held by in-flight reads/H2D copies; yield so
        // host-only requests (including LOW-priority ones) can still make progress while copies
        // drain.
        return {true, ops_done, true};
      }

      int const slot_idx = _available_slots.try_acquire();
      assert(slot_idx >= 0);
      auto& slot = _slots[static_cast<std::size_t>(slot_idx)];
      assert(slot.state == SlotState::IDLE);

      auto const backlog =
        std::max(_reactor._queued_bytes.load(std::memory_order_relaxed), node->remaining_bytes());
      PlanStep step{};
      if (is_pure_device || is_staged_dual) {
        try {
          step = is_pure_device
                   ? plan_staged_device_op(*node, slot, backlog)
                   : plan_staged_dual_target_op(*node, slot, backlog, dual_hint.max_bytes);
        } catch (...) {
          release_staging_blocks(slot);
          slot.op.clear();
          _available_slots.release(slot_idx);
          cancel_node(node, std::current_exception());
          return {false, ops_done, false};
        }
      } else {
        try {
          step = plan_next_op_into(*node,
                                   slot.op,
                                   _reactor._config.use_direct_io,
                                   backlog,
                                   dual_hint.max_bytes,
                                   dual_hint.max_chunk_end);
        } catch (...) {
          slot.op.clear();
          _available_slots.release(slot_idx);
          // `node` still owns its 1 credit, so `cancel_node` safely settles it with the error.
          cancel_node(node, std::current_exception());
          return {false, ops_done, false};
        }
        slot.logical_range            = ByteRange{slot.op.io_range.offset, slot.op.expected_bytes};
        slot.staged_chunk_byte_offset = 0;
        slot.has_host_target          = true;
        slot.staged_dual_target       = false;
        slot.staged_subchunk          = false;
        slot.allow_fixed              = false;
        slot.used_fixed               = false;
        slot.device_settled           = false;
        if (has_device_target) {
          auto const dev_range  = cur_slice.device_range.value_or(cur_slice.range);
          auto const copy_begin = std::max(slot.logical_range.offset, dev_range.offset);
          auto const copy_end   = std::min(slot.logical_range.end(), dev_range.end());
          if (copy_end > copy_begin) {
            slot.device_copy_range = ByteRange{copy_begin, copy_end - copy_begin};
            slot.needs_h2d         = true;
            slot.copy_device_id    = node->device_id();
            slot.copy_stream       = node->stream();
          } else {
            slot.device_copy_range = {};
            slot.needs_h2d         = false;
          }
        } else {
          slot.device_copy_range = {};
          slot.needs_h2d         = false;
        }
      }

      _reactor._queued_bytes.fetch_sub(step.bytes, std::memory_order_relaxed);
      ++ops_done;
      ++node->quantum_ops_used;

      bool const node_done = node->empty();
      if (!node_done) {
        // Node retains its 1 credit; mint 1 new credit for this slot before publishing the SQE.
        ++node->worker_credits;
        node->owner->add_tasks(1);
      }
      // If `node_done`, this slot inherits `node`'s 1 credit directly; never touch `node` below.

      slot.node       = node;
      slot.state      = SlotState::READING;
      slot.bytes_read = 0;
      try {
        if (slot.prepare_remaining_iovecs(_reactor._config.submission_cap)) { ++_direct_fallbacks; }
        auto* sqe = _ring.get_sqe();
        if (sqe == nullptr) {
          _incomplete.push_back(slot_idx);
          return {!node_done, ops_done, false};
        }
        slot.prepare_sqe(sqe, _fixed_buffers_registered);
        _prepared.push_back(slot_idx);
      } catch (...) {
        settle_slot_reading_error(slot, std::current_exception(), /*publish_filled_host=*/false);
        if (!node_done) { cancel_node(node, canceled_error()); }
        return {false, ops_done, false};
      }

      if (node_done) { return {false, ops_done, false}; }
    }
    return {true, ops_done, false};
  }

  void expand_work() noexcept
  {
    if (!_may_expand) return;
    // Clear `_low_pass_blocker` only after passing `!_may_expand` so a pure `wake()` early return
    // never erases the blocker recorded by the previous pass.
    _low_pass_blocker = nullptr;
    _low_pass_bypass  = nullptr;

    // Visit each distinct queued HIGH request at most once per pass so concurrent HIGH requests
    // fill free slots and rotate after `_rotation_quantum`. LOW requests drain strictly FIFO at
    // `_local_low.front()` without interleaving or rotating behind younger LOW requests, with a
    // bounded single-node non-grant bypass when staging exhaustion stalls the head/HIGH queue.
    IntrusiveNodeList deferred_high;
    IntrusiveNodeList rotated_high;
    IntrusiveNodeList deferred_low;
    bool grant_owner_tried_this_pass = false;
    bool bypass_low_ran              = false;
    bool any_low_stalled_this_pass   = false;
    bool any_expanded                = false;
    bool any_stalled_on_staging      = false;
    bool any_high_runnable_left      = false;

    while (!_available_slots.empty() && !_stop_token.stop_requested()) {
      bool const any_high = !_local_high.empty() || !deferred_high.empty() || !rotated_high.empty();
      bool const any_low  = !_local_low.empty() || !deferred_low.empty();
      if (!any_high && !any_low) {
        clear_low_queue_state();
        break;
      }
      if (!any_low) { clear_low_queue_state(); }

      bool const low_head_ran     = _low_pass_blocker != nullptr;
      bool const continuing_grant = _low_grant_node != nullptr && any_low;
      bool const trigger_grant    = !continuing_grant && any_low && _low_service_interval != 0 &&
                                 _high_turns_over_low >= _low_service_interval;
      bool const want_low = continuing_grant || trigger_grant || !any_high;

      bool serve_low           = want_low;
      bool serving_grant_owner = false;
      bool staging_bypass      = false;
      if (serve_low) {
        if (continuing_grant) {
          if (!grant_owner_tried_this_pass && !low_head_ran && !_local_low.empty() &&
              _local_low.front() == _low_grant_node) {
            serving_grant_owner = true;
          } else if (!_local_high.empty()) {
            // Grant owner already tried/stalled this pass; let runnable HIGH go first.
            serve_low = false;
          } else if (!any_high_runnable_left && any_low_stalled_this_pass && !low_head_ran &&
                     !bypass_low_ran && !_local_low.empty()) {
            // No runnable HIGH remains and grant owner stalled on staging: allow at most one
            // subsequent host-only LOW to bypass without touching the owner's grant.
            staging_bypass = true;
          } else {
            break;
          }
        } else if (trigger_grant) {
          if (!low_head_ran && !bypass_low_ran && !_local_low.empty()) {
            serving_grant_owner = true;
          } else if (!_local_high.empty()) {
            serve_low = false;
          } else {
            break;
          }
        } else {
          if (!low_head_ran && !bypass_low_ran && !_local_low.empty()) {
            staging_bypass = any_low_stalled_this_pass;
          } else {
            break;
          }
        }
      } else if (_local_high.empty()) {
        // Every remaining HIGH request is stalled on staging blocks (none remain runnable): do not
        // let staging-stalled HIGH device requests starve LOW host-only requests while ring slots
        // are free.
        if (!any_high_runnable_left && !low_head_ran && !bypass_low_ran && !_local_low.empty()) {
          serve_low      = true;
          staging_bypass = true;
        } else {
          break;
        }
      }

      auto& queue             = serve_low ? _local_low : _local_high;
      bool const grant_active = serve_low && serving_grant_owner;
      std::size_t limit       = _reactor._slices_per_pass;
      if (grant_active) {
        std::size_t const grant_budget =
          continuing_grant ? _low_grant_ops_left : _reactor._low_service_quantum;
        limit = std::min(limit, grant_budget);
      }

      auto* const node = queue.pop_front();
      // Cache tracked pointer identity before `expand_node_pass` because `!result.kept` may
      // destroy `node` before returning; never read or compare `node` when `!result.kept`.
      bool const was_grant_owner      = (node == _low_grant_node);
      bool const was_in_progress_node = (node == _low_in_progress_node);
      bool const had_staging          = !_staging_free.empty();
      auto const result               = expand_node_pass(node, limit);
      if (result.ops_done > 0) { any_expanded = true; }
      if (result.stalled_on_staging) { any_stalled_on_staging = true; }

      // A later op can take the last block after an earlier node reached its pass limit.
      // Recheck only on that transition. Every node deferred before it used at least one slot.
      if (had_staging && _staging_free.empty() && !_local_low.empty()) {
        if (_low_pass_blocker != nullptr && !node_is_runnable_now(*_low_pass_blocker)) {
          _low_pass_blocker         = nullptr;
          any_low_stalled_this_pass = true;
        }
        if (any_high_runnable_left) {
          auto const has_runnable = [&](RequestNode const* it) {
            for (; it != nullptr; it = it->next) {
              if (node_is_runnable_now(*it)) { return true; }
            }
            return false;
          };
          any_high_runnable_left =
            has_runnable(deferred_high.front()) || has_runnable(rotated_high.front());
        }
      }

      if (serve_low) {
        if (!result.kept) {
          if (was_grant_owner) { clear_low_grant(); }
          if (was_in_progress_node) { _low_in_progress_node = nullptr; }
        }
        if (result.ops_done > 0) {
          if (!staging_bypass) { _high_turns_over_low = 0; }
          if (grant_active) {
            if (trigger_grant) {
              ++_low_service_grants;
              auto const rem = _reactor._low_service_quantum -
                               std::min(_reactor._low_service_quantum, result.ops_done);
              if (result.kept && rem > 0) {
                _low_grant_node     = node;
                _low_grant_ops_left = rem;
              } else {
                clear_low_grant();
              }
            } else {
              _low_grant_ops_left -= std::min(_low_grant_ops_left, result.ops_done);
              if (!result.kept || _low_grant_ops_left == 0) { clear_low_grant(); }
            }
          }
          if (staging_bypass || any_low_stalled_this_pass) { bypass_low_ran = true; }
          if (result.kept) {
            if (!grant_active && _low_in_progress_node == nullptr) {
              _low_in_progress_node = node;
            } else if (grant_active) {
              _low_in_progress_node = nullptr;
            } else if (bypass_low_ran && !was_in_progress_node) {
              _low_pass_bypass = node;
            }
          }
        }
        if (!result.kept) continue;

        if (node == _low_grant_node) {
          deferred_low.push_front(node);
          grant_owner_tried_this_pass = true;
        } else {
          deferred_low.push_back(node);
        }
        // Reaching the op limit can hide a staging stall at the very next slice.
        if (result.stalled_on_staging || (!_local_low.empty() && !node_is_runnable_now(*node))) {
          any_low_stalled_this_pass = true;
        } else {
          _low_pass_blocker = node;
        }
      } else {
        if (result.ops_done > 0) {
          if (_low_in_progress_node != nullptr) {
            ++_preemptions;
            _low_in_progress_node = nullptr;
            _low_pass_bypass      = nullptr;
          }
          if (any_low) { ++_high_turns_over_low; }
        }
        if (!result.kept) continue;
        if (!result.stalled_on_staging && !any_high_runnable_left && !_local_low.empty()) {
          any_high_runnable_left = node_is_runnable_now(*node);
        }
        if (node->quantum_ops_used >= _reactor._rotation_quantum) {
          node->quantum_ops_used = 0;
          rotated_high.push_back(node);
        } else {
          deferred_high.push_back(node);
        }
      }
    }

    _local_high.prepend(deferred_high);
    _local_high.append(rotated_high);
    _local_low.prepend(deferred_low);
    if (_local_low.empty()) { clear_low_queue_state(); }
    _stalled_on_staging = any_stalled_on_staging && !any_expanded;
  }

  [[nodiscard]] bool can_expand_local_work() const noexcept
  {
    if (_local_high.empty() && _local_low.empty()) { return false; }
    if (_available_slots.empty()) { return false; }
    return !_stalled_on_staging || !_staging_free.empty();
  }

  bool wait_for_events()
  {
    if (!_incomplete.empty()) {
      if (_inflight != 0 && _ring.has_pending_taskwork()) {
        if (auto const error = _ring.run_deferred_taskwork(); error != 0) {
          throw std::system_error(
            error, std::generic_category(), "io_uring reactor: io_uring_get_events");
        }
      }
      _may_expand = true;
      return true;
    }
    if (_inflight == 0 && can_expand_local_work()) {
      // Nothing in flight on disk and local work can expand immediately (e.g. a pass only
      // cancelled stopped work or copies just freed staging): keep making progress without sleep.
      _may_expand = true;
      return true;
    }

    // Clear `_may_expand` while waiting on in-flight disk/GPU ops so spurious wakeups cannot
    // expand additional passes; a real CQE (`reap_completions()`), finished copy
    // (`poll_copy_completions()`), or new arrival (`drain_incoming()`) re-enables expansion.
    if (_inflight != 0 || !_pending_copies.empty()) { _may_expand = false; }

    for (;;) {
      poll_copy_completions();
      drain_incoming();
      cancel_stopped_work();
      if (_stop_token.stop_requested() || !_reactor._incoming.is_open()) { return false; }

      // Flush pending DEFER_TASKRUN taskwork / CQ overflow with zero submission before any early
      // return, `cq_ready()` check, or `_stop_epoch` loop so continuous inline page-cache
      // completions or cross-reactor stop bursts cannot starve async O_DIRECT completions.
      if (_inflight != 0 && _ring.has_pending_taskwork()) {
        if (auto const error = _ring.run_deferred_taskwork(); error != 0) {
          throw std::system_error(
            error, std::generic_category(), "io_uring reactor: io_uring_get_events");
        }
      }

      if (!_incomplete.empty() || (_may_expand && can_expand_local_work())) { return true; }
      if (_inflight == 0 && _pending_copies.empty() &&
          (!_local_high.empty() || !_local_low.empty())) {
        _may_expand         = true;
        _stalled_on_staging = false;
        return true;
      }

      if (_ring.cq_ready() != 0) {
        reap_completions();
        poll_copy_completions();
        if (_may_expand || !_incomplete.empty() || (_inflight == 0 && _pending_copies.empty())) {
          return true;
        }
        continue;
      }

      auto const stop_epoch = _reactor._stop_epoch.load(std::memory_order_seq_cst);
      auto const sat_epoch  = _reactor._saturated_wake_epoch.load(std::memory_order_seq_cst);
      if (stop_epoch != _seen_stop_epoch || sat_epoch != _seen_saturated_wake_epoch) {
        _seen_stop_epoch           = stop_epoch;
        _seen_saturated_wake_epoch = sat_epoch;
        continue;
      }

      // When all slots are in use (`!has_free_slots`), new requests cannot be submitted until a
      // CQE or H2D copy frees a slot; publish `wake_sleeping_full` so `enqueue()` avoids useless
      // `eventfd` wakeups under saturation while `request_stop()` / `close()` still wakes right
      // away.
      bool const has_free_slots = !_available_slots.empty();
      assert(has_free_slots || _inflight != 0 || !_pending_copies.empty());
      std::uint32_t const sleep_state =
        has_free_slots ? wake_sleeping_has_slots : wake_sleeping_full;

      // Flush gauges updated by `poll_copy_completions()` / `reap_completions()` /
      // `cancel_stopped_work()` inside this wait loop before blocking in `io_uring_enter`.
      publish_gauges();

      // Publish sleeping state before seq_cst re-checking `_incoming`, `_stop_epoch`,
      // `_saturated_wake_epoch`, and `stop_token` (Dekker pairs with `try_push` / `wake()` /
      // `close` + `_wake.load(seq_cst)`).
      _reactor._wake.store(sleep_state, std::memory_order_seq_cst);
      auto const state = _reactor._incoming.peek_state_seq_cst();
      if (state == IntrusiveMpscQueue<RequestNode>::State::CLOSED) {
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        return false;
      }
      if (has_free_slots && state == IntrusiveMpscQueue<RequestNode>::State::NON_EMPTY) {
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        continue;
      }
      if (_reactor._stop_epoch.load(std::memory_order_seq_cst) != _seen_stop_epoch ||
          _reactor._saturated_wake_epoch.load(std::memory_order_seq_cst) !=
            _seen_saturated_wake_epoch) {
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        continue;
      }
      if (_stop_token.stop_requested()) {
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        return false;
      }

      int error = 0;
      if (_pending_copies.empty()) {
        error = _ring.wait_cqe(_reactor._wake_fd.get(), wake_user_data, _wake_armed);
      } else {
        // Pending CUDA copies must make independent progress even when disk `_inflight == 0` and
        // no new requests arrive; bound the ring wait with `copy_poll_interval` while keeping
        // `wake_fd` armed for immediate wakeup on new requests or shutdown.
        error = _ring.wait_cqe_timeout(
          _reactor._wake_fd.get(), wake_user_data, _wake_armed, copy_poll_interval);
      }
      _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
      if (error != 0) {
        throw std::system_error(
          error, std::generic_category(), "io_uring reactor: io_uring_submit_and_wait");
      }
      reap_completions();
      poll_copy_completions();
      if (_pending_copies.empty() || _may_expand || !_incomplete.empty()) { return true; }
    }
  }

  void cancel_inflight_best_effort() noexcept
  {
    if (_inflight == 0) return;
    // Best-effort hint to abort poll/io-wq work early. IORING_REGISTER_SYNC_CANCEL neither cancels
    // already-dispatched block/NVMe DMA nor reaps CQEs, so never zero `_inflight` here — every
    // kernel-visible SQE must still deliver its CQE before caller buffers or slot iovecs are freed.
    auto const rc = _ring.cancel_all_sync();
    // With a zero timeout, `-ETIME` / `-EALREADY` only mean in-flight work is still cancelling.
    if (rc < 0 && rc != -ENOENT && rc != -ETIME && rc != -EALREADY) {
      log_best_effort([&] {
        KVIKIO_LOG_WARN("io_uring reactor: synchronous cancel-all failed (errno %d)", -rc);
      });
    }
  }

  void drain_on_exit(std::exception_ptr fatal_error) noexcept
  {
    RequestNode* stranded = nullptr;
    {
      std::lock_guard lock(_reactor._lifecycle_mutex);
      _reactor.close_admission_locked(fatal_error);
      stranded = std::exchange(_reactor._closed_drain, nullptr);
    }
    if (fatal_error != nullptr) {
      log_best_effort([&] {
        KVIKIO_LOG_ERROR("io_uring reactor %s: worker failed: %s",
                         _reactor._name.c_str(),
                         describe(fatal_error).c_str());
      });
    }

    ErrorType terminal_error =
      fatal_error != nullptr ? ErrorType{fatal_error} : ErrorType{canceled_error()};
    while (auto* node = _local_high.pop_front()) {
      cancel_node(node, terminal_error);
    }
    while (auto* node = _local_low.pop_front()) {
      cancel_node(node, terminal_error);
    }
    clear_low_queue_state();
    _reactor.cancel_node_chain(stranded, terminal_error);
    _cuda_ctx_cache.mark_user_callback_ran();

    if (fatal_error == nullptr) {
      try {
        while (_inflight != 0) {
          if (_pending_copies.empty()) {
            if (auto const error = _ring.wait_without_submit(); error != 0) {
              throw std::system_error(
                error, std::generic_category(), "io_uring reactor: drain failed");
            }
            reap_completions();
          } else {
            if (auto const error = _ring.run_deferred_taskwork(); error != 0) {
              throw std::system_error(
                error, std::generic_category(), "io_uring reactor: drain failed");
            }
            reap_completions();
            poll_copy_completions();
            if (_inflight != 0 && !_pending_copies.empty() && _ring.cq_ready() == 0) {
              std::this_thread::sleep_for(copy_poll_interval);
            }
          }
        }
      } catch (...) {
        fatal_error    = std::current_exception();
        terminal_error = fatal_error;
        {
          std::lock_guard lock(_reactor._lifecycle_mutex);
          if (_reactor._rejection_error == nullptr) { _reactor._rejection_error = fatal_error; }
        }
      }
    }

    // Even a permanent enter error is not proof that the kernel released the buffers. Keep
    // this worker and its slots alive, and never flush the unaccepted suffix of a partial SQ.
    if (fatal_error != nullptr) cancel_inflight_best_effort();
    bool logged  = false;
    auto backoff = drain_backoff_initial;
    while (_inflight != 0) {
      auto const before = _inflight;
      if (auto const error = _ring.run_deferred_taskwork(); error != 0 && !logged) {
        log_best_effort([&] {
          KVIKIO_LOG_ERROR(
            "io_uring reactor %s: GETEVENTS failed (errno %d); waiting for %zu reads",
            _reactor._name.c_str(),
            error,
            _inflight);
        });
        logged = true;
      }
      reap_completions(/*failed=*/true);
      poll_copy_completions();
      if (_inflight == before) {
        std::this_thread::sleep_for(backoff);
        backoff = std::min(backoff * 2, drain_backoff_max);
      } else {
        backoff = drain_backoff_initial;
      }
    }

    // Settle any remaining `READING` slots (unsubmitted SQEs or partial reads from `_incomplete` /
    // fatal exit); none of these have an active GPU copy.
    _incomplete.clear();
    for (auto& slot : _slots) {
      if (slot.state == SlotState::READING) { settle_slot_reading_error(slot, terminal_error); }
    }

    // Drain every already-launched GPU H2D copy before releasing staging blocks, destroying
    // CUDA events, popping contexts, or unregistering fixed buffers.
    while (!_pending_copies.empty()) {
      poll_copy_completions();
      if (!_pending_copies.empty()) { std::this_thread::sleep_for(copy_poll_interval); }
    }

    assert(_inflight == 0 && _pending_copies.empty());
    assert(_staging_free.size() == _staging_blocks.size());
    assert(_slice_device_pool.free_count() == _slice_device_pool.capacity());

    _event_pool.destroy_all(_cuda_ctx_cache);
    _cuda_ctx_cache.set_evict_callback(nullptr, nullptr);
    _cuda_ctx_cache.release_all();
    _ring.unregister_buffers();
    _fixed_buffers_registered = false;
    publish_gauges();
  }

  IoUringReactor& _reactor;
  std::stop_token const& _stop_token;
  IoUringRing _ring;
  WorkerCudaContextCache _cuda_ctx_cache;
  WorkerEventPool _event_pool;
  SliceDeviceStatePool _slice_device_pool;
  std::span<void* const> _staging_blocks;
  std::size_t _staging_block_bytes{0};
  std::size_t _slot_iov_capacity{inline_iovec_capacity};
  std::vector<int> _staging_free;
  bool _fixed_buffers_registered{false};
  LocalSlotPool _available_slots;
  std::vector<IoSlot> _slots;
  std::array<io_uring_cqe*, default_num_slots> _cqes{};
  std::vector<int> _incomplete;
  // Initial reads in SQ order; gauges advance only for the prefix accepted by `io_uring_submit`.
  std::vector<int> _prepared;
  std::vector<int> _pending_copies;
  // Pre-allocated H2D copy & ready-batch scratch buffers (zero hot-path allocations).
  std::vector<void*> _copy_dsts;
  std::vector<void const*> _copy_srcs;
  std::vector<std::size_t> _copy_sizes;
  std::vector<CUdeviceptr> _copy_dst_scratch;
  std::vector<CUdeviceptr> _copy_src_scratch;
  std::vector<ReadyChunk> _ready_scratch;
  IntrusiveNodeList _local_high;
  IntrusiveNodeList _local_low;
  std::size_t _inflight{0};
  bool _may_expand{true};
  bool _stalled_on_staging{false};
  bool _wake_armed{false};
  std::uint64_t _seen_stop_epoch{0};
  std::uint64_t _seen_saturated_wake_epoch{0};
  std::uint64_t _scanned_stop_epoch{0};
  std::size_t const _low_service_interval;
  std::size_t _high_turns_over_low{0};
  std::size_t _low_grant_ops_left{0};
  RequestNode* _low_grant_node{nullptr};
  RequestNode* _low_in_progress_node{nullptr};
  RequestNode* _low_pass_bypass{nullptr};
  RequestNode* _low_pass_blocker{nullptr};
  std::uint64_t _requests_started{0};
  std::uint64_t _bytes_submitted{0};
  std::uint64_t _direct_ops{0};
  std::uint64_t _direct_fallbacks{0};
  std::uint64_t _preemptions{0};
  std::uint64_t _low_service_grants{0};
};

// -------------------------------------------------------------------------------------------------
// IoUringReactor

IoUringReactor::IoUringReactor(ReactorConfig config,
                               std::string_view name,
                               WorkerExitListener* on_exit)
  : _config{std::move(config)},
    _name{name},
    _on_exit{on_exit},
    _slices_per_pass{effective_slices_per_pass(_config.slices_per_pass)},
    _low_service_quantum{std::min(_slices_per_pass, max_slices_per_pass)},
    _rotation_quantum{std::max(_low_service_quantum, min_rotation_quantum)}
{
}

IoUringReactor::~IoUringReactor() { shutdown(); }

std::string IoUringReactor::init_error_hint(int errc) { return IoUringRing::init_error_hint(errc); }

IoUringReactor::Gauges IoUringReactor::take_gauges() noexcept
{
  Gauges out;
  auto const inflight = _gauge_inflight.load(std::memory_order_relaxed);
  // The worker raises the max with a plain load/store, so a reset racing it can lose one pass's
  // peak; max with `_gauge_inflight` keeps the window at least the live in-flight depth.
  out.max_inflight_ops =
    std::max(_gauge_max_inflight.exchange(0, std::memory_order_relaxed), inflight);
  out.queued_requests =
    _incoming.size_approx() + _gauge_local_queued.load(std::memory_order_relaxed);
  out.requests_started         = _gauge_requests_started.load(std::memory_order_relaxed);
  out.bytes_submitted          = _gauge_bytes_submitted.load(std::memory_order_relaxed);
  out.direct_ops_submitted     = _gauge_direct_ops_submitted.load(std::memory_order_relaxed);
  out.direct_fallbacks         = _gauge_direct_fallbacks.load(std::memory_order_relaxed);
  out.preemptions              = _gauge_preemptions.load(std::memory_order_relaxed);
  out.low_service_grants       = _gauge_low_service_grants.load(std::memory_order_relaxed);
  out.slice_device_pool_in_use = _gauge_slice_device_pool_in_use.load(std::memory_order_relaxed);
  out.sleeping                 = _wake.load(std::memory_order_acquire) != wake_awake;
  return out;
}

void IoUringReactor::start()
{
  // Keep the promise here until the thread actually starts. If launching fails, destroy all
  // futures first so abandoning the promise cannot allocate a broken_promise during OOM unwind.
  std::optional<std::promise<void>> startup;
  std::shared_future<void> ring_ready;
  {
    std::lock_guard lock(_lifecycle_mutex);
    if (_shutdown_called) {
      throw std::logic_error("io_uring reactor: cannot restart after shutdown");
    }
    if (_started) {
      ring_ready = _ready_future;
    } else {
      FileDescriptor wake_fd{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)};
      if (!wake_fd) {
        int const error = errno;
        throw std::system_error(error, std::generic_category(), "io_uring reactor: eventfd");
      }
      // Allocate all startup control state before publishing `_wake_fd` / `_started` so an OOM
      // leaves the reactor cleanly unstarted with no leaked descriptor.
      auto ready_future = startup.emplace().get_future().share();
      std::stop_source stop_source;

      _wake_fd         = std::move(wake_fd);
      ring_ready       = ready_future;
      _ready_future    = std::move(ready_future);
      _stop_source     = std::move(stop_source);
      _rejection_error = nullptr;
      _started         = true;
      try {
        _worker = std::jthread(
          [this, &startup](std::stop_token stop_token) {
            // start() waits on ring_ready, so the move precedes destruction of its stack frame.
            auto ready = std::move(*startup);
            worker_loop(stop_token, ready);
          },
          _stop_source.get_token());
      } catch (...) {
        _started      = false;
        _ready_future = {};
        _stop_source  = std::stop_source{std::nostopstate};
        _wake_fd      = FileDescriptor{};
        throw;
      }
      if (!_name.empty()) {
        std::array<char, max_thread_name_length + 1> thread_name{};
        auto const len = std::min(_name.size(), max_thread_name_length);
        std::copy_n(_name.data(), len, thread_name.data());
        std::ignore = ::pthread_setname_np(_worker.native_handle(), thread_name.data());
      }
    }
  }

  // Every concurrent caller waits on the shared readiness future and observes ring init failures;
  // on failure, every caller joins the exiting worker before rethrowing so no listener or reactor
  // state can be torn down while `worker_loop` is still running.
  try {
    ring_ready.get();
  } catch (...) {
    {
      std::lock_guard join_lock(_join_mutex);
      if (_worker.joinable()) { _worker.join(); }
    }
    {
      std::lock_guard lock(_lifecycle_mutex);
      _shutdown_called = true;
    }
    throw;
  }
}

bool IoUringReactor::signal_wake_fd() noexcept
{
  int const fd = _wake_fd.get();
  if (fd < 0) return true;
  std::uint64_t const one = 1;
  for (;;) {
    auto const rc = ::write(fd, &one, sizeof(one));
    if (rc >= 0) return true;
    int const error = errno;
    if (error == EINTR) continue;
    // EAGAIN on a non-blocking eventfd means the counter is already saturated and POLLIN is ready.
    return error == EAGAIN || error == EWOULDBLOCK;
  }
}

void IoUringReactor::notify_worker_for_work() noexcept
{
  // Use CAS from `wake_sleeping_has_slots` -> `wake_awake` so a racing transition to
  // `wake_sleeping_full` is never clobbered to `wake_awake` (which could hide a concurrent stop).
  std::uint32_t expected = wake_sleeping_has_slots;
  if (_wake.load(std::memory_order_seq_cst) == expected &&
      _wake.compare_exchange_strong(
        expected, wake_awake, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    if (!signal_wake_fd()) {
      // Restore the previous sleeping state if `write(eventfd)` failed (e.g. thread-scoped seccomp
      // EPERM) so a permitted caller can still wake the sleeping worker.
      std::uint32_t awake = wake_awake;
      _wake.compare_exchange_strong(
        awake, wake_sleeping_has_slots, std::memory_order_acq_rel, std::memory_order_relaxed);
    }
  }
}

void IoUringReactor::notify_worker_if_sleeping() noexcept
{
  // Observe without modifying `_wake` so `wake_sleeping_full` remains exclusively written by the
  // worker thread; otherwise a failed `write(eventfd)` restoring a stale `wake_sleeping_full` could
  // mask a later `wake_sleeping_has_slots` from a healthy `enqueue()` (ABA).
  if (_wake.load(std::memory_order_seq_cst) != wake_awake) { std::ignore = signal_wake_fd(); }
}

void IoUringReactor::close_admission_locked(std::exception_ptr fatal_error) noexcept
{
  if (fatal_error != nullptr && _rejection_error == nullptr) { _rejection_error = fatal_error; }
  if (auto* stranded = _incoming.close(); stranded != nullptr) {
    assert(_closed_drain == nullptr && "admission can only close from open once");
    _closed_drain = stranded;
  }
  // Unconditionally signal `eventfd` on shutdown/fatal close so a healthy caller never skips
  // waking the worker even if an earlier restricted thread cleared `_wake` before failing `write`.
  _wake.store(wake_awake, std::memory_order_seq_cst);
  std::ignore = signal_wake_fd();
}

void IoUringReactor::reject_closed(RequestNode* request) noexcept
{
  ErrorType error{canceled_error()};
  {
    std::lock_guard lock(_lifecycle_mutex);
    if (_rejection_error != nullptr) { error = _rejection_error; }
  }
  // Cancel outside the lock so inline completions can re-enter enqueue(). Touch nothing on
  // `request` after settling its credit.
  request->owner->report_error(error);
}

void IoUringReactor::cancel_node_chain(RequestNode* head, ErrorType const& error) noexcept
{
  while (head != nullptr) {
    // Capture fields before settling the credit, which may destroy `Operation` immediately.
    auto* const next  = head->next;
    auto const bytes  = head->remaining_bytes();
    auto* const owner = head->owner;
    head->next        = nullptr;
    _queued_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    owner->report_error(error);
    head = next;
  }
}

void IoUringReactor::request_stop() noexcept
{
  std::lock_guard lock(_lifecycle_mutex);
  _stop_source.request_stop();
  close_admission_locked(nullptr);
}

void IoUringReactor::shutdown() noexcept
{
  {
    std::lock_guard lock(_lifecycle_mutex);
    _shutdown_called = true;
    _stop_source.request_stop();
    close_admission_locked(nullptr);
  }
  {
    std::lock_guard join_lock(_join_mutex);
    if (_worker.joinable()) {
      assert(!on_worker_thread() && "a reactor cannot join its own worker");
      _worker.join();
      return;
    }
  }
  RequestNode* stranded = nullptr;
  {
    std::lock_guard lock(_lifecycle_mutex);
    stranded = std::exchange(_closed_drain, nullptr);
  }
  cancel_node_chain(stranded, canceled_error());
}

void IoUringReactor::wake() noexcept
{
  _stop_epoch.fetch_add(1, std::memory_order_seq_cst);
  notify_worker_if_sleeping();
}

void IoUringReactor::enqueue(RequestNode* request) noexcept
{
  if (request == nullptr) return;
  if (!_incoming.is_open()) {
    reject_closed(request);
    return;
  }

  // Sample `_stop_epoch` before checking `should_continue()` so if a concurrent `request_stop()`
  // -> `wake()` races between the check and `try_push()`, the post-push epoch check detects it and
  // re-signals `wake()` (even if the worker is sleeping saturated in `wake_sleeping_full`).
  auto const stop_epoch_before = _stop_epoch.load(std::memory_order_seq_cst);
  if (!request->owner->should_continue()) {
    request->owner->report_error(canceled_error());
    return;
  }

  auto const bytes = request->remaining_bytes();
  // Add before pushing so the worker cannot steal and subtract first (preventing underflow);
  // roll back if a concurrent close rejected the push.
  _queued_bytes.fetch_add(bytes, std::memory_order_relaxed);
  if (!_incoming.try_push(request)) {
    _queued_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    reject_closed(request);
    return;
  }
  if (_stop_epoch.load(std::memory_order_seq_cst) != stop_epoch_before) {
    // A real stop raced with `try_push()`; wake even a saturated worker so `drain_incoming()`
    // intercepts this node without bumping `_stop_epoch` (which would cascade into concurrent
    // producers and trigger repeated full `_local_*` cancel sweeps).
    _saturated_wake_epoch.fetch_add(1, std::memory_order_seq_cst);
    notify_worker_if_sleeping();
  } else {
    notify_worker_for_work();
  }
}

void IoUringReactor::worker_loop(std::stop_token const& stop_token, std::promise<void>& ready)
{
  // Clear `_worker_id` after `_on_exit->worker_exited()` returns so `on_worker_thread()` still
  // detects inline `close()` callbacks running on this thread.
  struct WorkerIdGuard {
    std::atomic<std::thread::id>& slot;
    ~WorkerIdGuard() noexcept { slot.store(std::thread::id{}, std::memory_order_relaxed); }
  } const worker_id_guard{_worker_id};
  _worker_id.store(std::this_thread::get_id(), std::memory_order_relaxed);

  bool ring_ready = false;
  try {
    if (!_config.cpus.empty()) {
      cpu_set_t mask{};
      CPU_ZERO(&mask);
      for (int const cpu : _config.cpus) {
        if (cpu < 0 || cpu >= CPU_SETSIZE) {
          throw_invalid("io_uring reactor: cpu id is out of valid range [0, CPU_SETSIZE)");
        }
        CPU_SET(static_cast<std::size_t>(cpu), &mask);
      }
      if (int const rc = ::pthread_setaffinity_np(::pthread_self(), sizeof(mask), &mask); rc != 0) {
        throw std::system_error(
          rc, std::generic_category(), "io_uring reactor: pthread_setaffinity_np");
      }
    }
    Worker worker{*this, stop_token};
    {
      std::lock_guard lock(_lifecycle_mutex);
      if (!stop_token.stop_requested()) { _incoming.open(); }
    }
    ring_ready = true;
    ready.set_value();
    worker.run();
  } catch (...) {
    auto const error = std::current_exception();
    log_best_effort([&] {
      KVIKIO_LOG_ERROR("io_uring reactor %s: %s: %s",
                       _name.c_str(),
                       ring_ready ? "worker failed" : "cannot set up its io_uring",
                       describe(error).c_str());
    });
    RequestNode* stranded = nullptr;
    {
      std::lock_guard lock(_lifecycle_mutex);
      close_admission_locked(error);
      stranded = std::exchange(_closed_drain, nullptr);
    }
    cancel_node_chain(stranded, error);
    if (!ring_ready) ready.set_exception(error);
  }
  if (_on_exit != nullptr) { _on_exit->worker_exited(); }
}

}  // namespace kvikio::experimental::detail
