/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <mutex>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <cuda.h>

#include "experimental/intrusive_mpsc_queue.hpp"
#include "experimental/io_uring/io_uring_planner.hpp"
#include "experimental/local_file.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio {
class cudaAPI;
}  // namespace kvikio

namespace kvikio::experimental::detail {

/// Matches the reactor's default in-flight slot cap (64).
inline constexpr std::size_t max_slices_per_pass = 64;

/// Worker-private, lock-free cache of retained primary CUDA contexts (zero mutexes, zero hot-path
/// heap allocations). Uses single-call `cuCtxSetCurrent` / `cuCtxSetCurrent(nullptr)` uniformly on
/// the reactor worker thread so context stack depth stays 0 or 1, tracks pin counts for live DMA
/// slots to protect active primary contexts from cache eviction, and tracks temporary bindings to
/// caller-owned non-primary contexts without retaining or caching them.
class WorkerCudaContextCache {
 public:
  static constexpr std::size_t max_cached_devices = 32;

  /// Callback invoked immediately before evicting an unpinned cached primary context entry so the
  /// worker can destroy same-generation cached events before `cuDevicePrimaryCtxRelease`.
  using EvictCallback = void (*)(void* user_data, int device_id, CUcontext ctx) noexcept;

  struct BindResult {
    CUresult rc{CUDA_SUCCESS};
    /// True only when binding proved the target context or the CUDA driver is irrecoverably dead
    /// (`is_driver_dead_cuda_error(rc)` or `cuEventCreate` probe ON verified-current `target_ctx`
    /// confirmed `911`/dead; for non-slot `bind()`/`retain_primary()`,
    /// `is_context_dead_cuda_error`). NEVER true for unverified `709`/`201`/unprobed `911` in
    /// `bind_slot_context()`.
    bool target_context_dead{false};
    CUcontext ctx{nullptr};
    CUdevice device{0};
  };

  struct ProbeResult {
    bool dead{false};
    CUresult terminal_rc{CUDA_SUCCESS};
  };

  WorkerCudaContextCache()                                         = default;
  WorkerCudaContextCache(WorkerCudaContextCache const&)            = delete;
  WorkerCudaContextCache& operator=(WorkerCudaContextCache const&) = delete;
  ~WorkerCudaContextCache() noexcept { release_all(); }

  /// Install a worker-owned eviction callback invoked before `cuDevicePrimaryCtxRelease`.
  void set_evict_callback(EvictCallback cb, void* user_data) noexcept
  {
    _evict_cb        = cb;
    _evict_user_data = user_data;
  }

  /// Record that an inline user callback (`on_chunk_ready`, `set_value`, `set_error`,
  /// `set_stopped`) ran on the worker thread and may have switched the thread's CUDA context.
  void mark_user_callback_ran() noexcept { _dirty_after_callback = true; }

  /// Pin a cached primary context while a live DMA slot references it so eviction never releases
  /// its primary context retain count prematurely.
  void pin_primary(int device_id, CUcontext ctx) noexcept;

  /// Unpin a cached primary context once a DMA slot finishes releasing its event/copy state.
  void unpin_primary(int device_id, CUcontext ctx) noexcept;

  /// Clear cached thread-binding metadata (used after an eviction cleanup unbinds the worker).
  void reset_bound_tracking() noexcept
  {
    _bound_ctx               = nullptr;
    _bound_device            = 0;
    _bound_device_id         = -1;
    _bound_is_cached_primary = false;
    _dirty_after_callback    = false;
  }

  /// Unbind the currently bound context from this worker thread via `cuCtxSetCurrent(nullptr)`
  /// without evicting cached primary contexts.
  void detach_current_binding() noexcept;

  /// Fail-straight detach of a caller-owned non-primary context via a single
  /// `cuCtxSetCurrent(nullptr)` before emitting ready/terminal callbacks. On non-driver-dead
  /// failure, leaves `_bound_ctx` intact (never double-pops or retries speculatively) and returns
  /// the raw `CUresult` for the caller to propagate.
  [[nodiscard]] CUresult detach_non_primary(CUcontext ctx) noexcept;

  /// Retain and cache the primary context for @p target_device without binding it on this thread.
  [[nodiscard]] BindResult retain_primary(int target_device) noexcept;

  /// Bind @p target_device's primary context on this worker thread via single-call
  /// `cuCtxSetCurrent`. When @p verify_current is true or `_dirty_after_callback` is set, verifies
  /// `cuCtxGetCurrent() == _bound_ctx` and restores it via `cuCtxSetCurrent` if needed.
  [[nodiscard]] BindResult bind(int target_device, bool verify_current = false) noexcept;

  /// Temporarily bind a caller-owned non-primary context @p target_ctx via `cuCtxSetCurrent`
  /// (never added to `_entries`, never retained/released).
  [[nodiscard]] BindResult bind_non_primary(CUcontext target_ctx,
                                            bool verify_current = false) noexcept;

  /// Strict fail-closed binding for an in-flight `COPYING` slot's exact submission context
  /// @p target_ctx via single-call `cuCtxSetCurrent(target_ctx)`. Never declares
  /// `target_context_dead = true` unless the driver itself is globally dead or a `cuEventCreate`
  /// probe ON verified-current `target_ctx` confirms death/poisoning.
  [[nodiscard]] BindResult bind_slot_context(CUcontext target_ctx,
                                             CUdevice target_dev,
                                             int device_id,
                                             bool is_primary,
                                             bool verify_current = false) noexcept;

  /// Probe whether `CUDA_ERROR_EXTERNAL_DEVICE` (911) reflects a poisoned @p expected_ctx versus
  /// a recoverable error while DMA may still be active. Only probes when `cuCtxGetCurrent()` equals
  /// @p expected_ctx (zero `cuDeviceGet` calls), and propagates driver-global terminal errors
  /// (`DEINITIALIZED`, `NOT_INITIALIZED`, `MPS_CLIENT_TERMINATED`) immediately.
  [[nodiscard]] ProbeResult probe_bound_context_poisoned(kvikio::cudaAPI& cuda,
                                                         CUcontext expected_ctx) noexcept;

  void release_all() noexcept;

  [[nodiscard]] int bound_device_id() const noexcept { return _bound_device_id; }
  [[nodiscard]] CUcontext bound_ctx() const noexcept { return _bound_ctx; }
  [[nodiscard]] std::size_t cached_count() const noexcept { return _count; }
  [[nodiscard]] CUcontext find_cached(int target_device) const noexcept;
  [[nodiscard]] bool is_cached(int target_device) const noexcept
  {
    return find_cached(target_device) != nullptr;
  }

 private:
  struct Entry {
    int device_id{-1};
    CUdevice device{0};
    CUcontext ctx{nullptr};
    std::size_t retain_count{0};
    std::size_t pin_count{0};
  };

  struct RetainResult {
    CUresult rc{CUDA_SUCCESS};
    CUcontext ctx{nullptr};
    CUdevice device{0};
  };

  void clear_cache_without_release() noexcept;
  [[nodiscard]] bool cache_retained(kvikio::cudaAPI* cuda,
                                    int target_device,
                                    CUdevice device,
                                    CUcontext ctx) noexcept;
  [[nodiscard]] Entry* find_entry_mut(int target_device) noexcept;
  [[nodiscard]] Entry const* find_entry(int target_device) const noexcept;
  [[nodiscard]] bool matches_cached_primary(int device_id, CUcontext ctx) const noexcept;
  [[nodiscard]] RetainResult retain_cached(kvikio::cudaAPI* cuda, int target_device) noexcept;
  [[nodiscard]] CUresult verify_or_restore_bound(kvikio::cudaAPI* cuda,
                                                 CUcontext expected_ctx) noexcept;

  std::array<Entry, max_cached_devices> _entries{};
  std::size_t _count{0};
  CUcontext _bound_ctx{nullptr};
  CUdevice _bound_device{0};
  int _bound_device_id{-1};
  bool _bound_is_cached_primary{false};
  bool _dirty_after_callback{false};
  bool _cuda_initialized{false};
  EvictCallback _evict_cb{nullptr};
  void* _evict_user_data{nullptr};
};

struct ReactorConfig {
  bool use_direct_io{true};
  std::size_t slices_per_pass{4};
  std::size_t low_service_interval{4};
  /// Test-only byte cap per read syscall (0 = uncapped).
  std::size_t submission_cap{0};
  /// Target GPU ordinal (-1 for ungrouped or host-only reactors).
  int device_id{-1};
  /// Validated CPU IDs to pin the worker thread to on startup (empty = inherit).
  std::vector<int> cpus{};
  /// Disjoint pinned host staging blocks assigned to this reactor (empty = host-only).
  std::span<void* const> staging_blocks{};
  /// Size of each staging block in bytes (0 when `staging_blocks` is empty).
  std::size_t staging_block_bytes{0};
};

/**
 * @brief Single-threaded local-file io_uring reactor.
 *
 * Owns one ring, one worker thread, and a lock-free intrusive MPSC intake queue drained into
 * worker-local priority lists. High-priority work preempts active low-priority requests at slice
 * boundaries, with bounded starvation via `low_service_interval` (0 = strict priority). Uses
 * `O_DIRECT` when alignment is satisfied.
 */
class IoUringReactor {
 public:
  explicit IoUringReactor(ReactorConfig config,
                          std::string_view name       = "io_uring_reactor",
                          WorkerExitListener* on_exit = nullptr);
  ~IoUringReactor();

  IoUringReactor(IoUringReactor const&)            = delete;
  IoUringReactor& operator=(IoUringReactor const&) = delete;

  [[nodiscard]] ReactorConfig const& config() const noexcept { return _config; }
  [[nodiscard]] std::string_view name() const noexcept { return _name; }

  /// Actionable message for an io_uring_queue_init failure with errno @p errc.
  [[nodiscard]] static std::string init_error_hint(int errc);

  /// Launch the worker and wait for ring setup; throws `std::system_error` on ring init failure.
  /// Idempotent while running; one-shot lifecycle (throws `std::logic_error` after `shutdown()`).
  void start();

  /// Stop accepting work and ask the worker to drain and exit (non-blocking).
  void request_stop() noexcept;

  /// `request_stop()` and join the worker (must not be called on the worker thread).
  /// Callers must ensure all concurrent `enqueue()` calls have returned before destroying this
  /// reactor.
  void shutdown() noexcept;

  /// Enqueue @p request (owning 1 credit on `request->owner`); lock-free on the hot path and never
  /// throws. Rejects with `_rejection_error` or cancellation if closed. Callers must ensure all
  /// concurrent `enqueue()` calls return before destroying this reactor (`IoContext` enforces this
  /// via `SubmitGate`).
  void enqueue(RequestNode* request) noexcept;

  /// Wake the worker if it is currently sleeping in the ring wait (e.g. after a request stop).
  void wake() noexcept;

  /// Approximate bytes not yet expanded into physical operations.
  [[nodiscard]] std::size_t queued_bytes() const noexcept
  {
    return _queued_bytes.load(std::memory_order_relaxed);
  }

  /// Whether this reactor is currently accepting new work.
  [[nodiscard]] bool is_accepting() const noexcept { return _incoming.is_open(); }

  [[nodiscard]] bool on_worker_thread() const noexcept
  {
    return _worker_id.load(std::memory_order_relaxed) == std::this_thread::get_id();
  }

  /// Diagnostic counters published once per worker loop pass.
  struct Gauges {
    std::uint32_t max_inflight_ops{0};  ///< peak since previous take_gauges()
    std::size_t queued_requests{0};
    std::uint64_t requests_started{0};
    std::uint64_t bytes_submitted{0};
    std::uint64_t direct_ops_submitted{0};  ///< ops initially submitted with O_DIRECT
    std::uint64_t direct_fallbacks{0};      ///< direct ops that fell back to buffered I/O
    std::uint64_t preemptions{0};           ///< low-priority requests parked for high work
    std::uint64_t low_service_grants{0};    ///< low-tier turns granted ahead of high work
    std::size_t slice_device_pool_in_use{0};
    bool sleeping{false};  ///< worker has published its intent to wait
  };

  /// Snapshot gauges and reset the `max_inflight_ops` peak.
  [[nodiscard]] Gauges take_gauges() noexcept;

 private:
  class Worker;

  void worker_loop(std::stop_token const& stop_token, std::promise<void>& ready);
  [[nodiscard]] bool signal_wake_fd() noexcept;
  void notify_worker_for_work() noexcept;
  void notify_worker_if_sleeping() noexcept;
  void close_admission_locked(std::exception_ptr fatal_error) noexcept;
  void reject_closed(RequestNode* request) noexcept;
  void cancel_node_chain(RequestNode* head, ErrorType const& error) noexcept;

  ReactorConfig _config;
  std::string _name;
  WorkerExitListener* _on_exit{nullptr};
  /// slices_per_pass with 0 (no cap) mapped to SIZE_MAX.
  std::size_t _slices_per_pass{1};
  /// Ops a low request granted service expands before it can be parked again.
  std::size_t _low_service_quantum{1};
  /// Ops a front high-priority request expands before rotating to the back when another waits.
  std::size_t _rotation_quantum{8};

  // Hot enqueue/routing cache line: updated together on enqueue, read together on routing.
  alignas(64) IntrusiveMpscQueue<RequestNode> _incoming;
  std::atomic<std::size_t> _queued_bytes{0};

  // Read-mostly sleeping state (0 = awake, 1 = sleeping with free slots, 2 = sleeping saturated),
  // paired with `_wake_fd` (`eventfd`) armed via `IORING_OP_POLL_ADD` on the ring. Producers take
  // a read-only fast path while busy (0) and skip `eventfd` when saturated (2), while stop/cancel
  // bumps `_stop_epoch` (Dekker-paired with worker sleep) and wakes from both states (1 and 2).
  // `_saturated_wake_epoch` shares this cache line for `enqueue()` race follow-up wakeups so
  // concurrent producers never cascade `_stop_epoch` bumps or trigger redundant full cancel scans.
  alignas(64) std::atomic<std::uint32_t> _wake{0};
  std::atomic<std::uint64_t> _stop_epoch{0};
  std::atomic<std::uint64_t> _saturated_wake_epoch{0};

  // Worker-written diagnostic gauges and cold-path lifecycle state.
  alignas(64) std::atomic<std::uint32_t> _gauge_inflight{0};
  std::atomic<std::uint32_t> _gauge_max_inflight{0};
  std::atomic<std::size_t> _gauge_local_queued{0};
  std::atomic<std::uint64_t> _gauge_requests_started{0};
  std::atomic<std::uint64_t> _gauge_bytes_submitted{0};
  std::atomic<std::uint64_t> _gauge_direct_ops_submitted{0};
  std::atomic<std::uint64_t> _gauge_direct_fallbacks{0};
  std::atomic<std::uint64_t> _gauge_preemptions{0};
  std::atomic<std::uint64_t> _gauge_low_service_grants{0};
  std::atomic<std::size_t> _gauge_slice_device_pool_in_use{0};

  FileDescriptor _wake_fd;
  std::stop_source _stop_source{std::nostopstate};
  std::jthread _worker;
  /// Published by `worker_loop` on entry and cleared after `_on_exit->worker_exited()` returns so
  /// `on_worker_thread()` never races `_worker` assignment or `join()`.
  std::atomic<std::thread::id> _worker_id{};
  std::shared_future<void> _ready_future;  ///< guarded by `_lifecycle_mutex`
  mutable std::mutex _lifecycle_mutex;
  std::mutex _join_mutex;        ///< serializes `_worker.join()` without holding `_lifecycle_mutex`
  bool _started{false};          ///< guarded by `_lifecycle_mutex`
  bool _shutdown_called{false};  ///< guarded by `_lifecycle_mutex`; prevents restart after shutdown
  /// FIFO chain of requests intercepted when closing `_incoming`, cancelled outside the lock.
  RequestNode* _closed_drain{nullptr};
  /// Why the reactor stopped accepting work after its worker failed; null after a clean stop,
  /// which rejects with a cancellation. Guarded by `_lifecycle_mutex`.
  std::exception_ptr _rejection_error;
};

}  // namespace kvikio::experimental::detail
