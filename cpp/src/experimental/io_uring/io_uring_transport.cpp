/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <liburing.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/host_staging.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"
#include "experimental/local_file.hpp"

namespace kvikio::experimental::detail {

namespace {

[[nodiscard]] std::vector<int> resolve_group_cpus(std::span<int const> requested_cpus)
{
  if (requested_cpus.empty()) { return {}; }
  for (int const cpu : requested_cpus) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) {
      throw_invalid("ReactorGroup cpu id is out of valid range [0, CPU_SETSIZE)");
    }
  }
  cpu_set_t inherited{};
  CPU_ZERO(&inherited);
  if (::sched_getaffinity(0, sizeof(inherited), &inherited) != 0) {
    throw std::system_error(errno, std::generic_category(), "kvikio: sched_getaffinity failed");
  }
  std::vector<int> effective;
  effective.reserve(requested_cpus.size());
  cpu_set_t seen{};
  CPU_ZERO(&seen);
  for (int const cpu : requested_cpus) {
    auto const idx = static_cast<std::size_t>(cpu);
    if (CPU_ISSET(idx, &inherited) && !CPU_ISSET(idx, &seen)) {
      CPU_SET(idx, &seen);
      effective.push_back(cpu);
    }
  }
  if (effective.empty()) {
    throw_invalid("ReactorGroup cpus have no overlap with the thread's inherited CPU affinity");
  }
  return effective;
}

}  // namespace

struct IoUringTransport::PerDeviceStreamBridge {
  explicit PerDeviceStreamBridge(int target_device_id) : device_id{target_device_id}
  {
    auto& cuda = kvikio::cudaAPI::instance();
    if (auto const rc = cuda.Init(0); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuInit failed for per-thread stream bridge");
    }
    if (auto const rc = cuda.DeviceGet(&device, target_device_id); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDeviceGet failed for per-thread stream bridge");
    }
    if (auto const rc = cuda.DevicePrimaryCtxRetain(&primary_ctx, device); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDevicePrimaryCtxRetain failed for per-thread stream bridge");
    }
    bool release_ctx = true;
    kvikio::detail::ScopeExit release_guard([&]() noexcept {
      if (release_ctx) { (void)cuda.DevicePrimaryCtxRelease(device); }
    });
    bool destroy_event = true;
    kvikio::detail::ScopeExit event_guard([&]() noexcept {
      if (destroy_event && ordering_event != nullptr) {
        (void)cuda.EventDestroy(std::exchange(ordering_event, nullptr));
      }
    });

    ScopedCudaContextPush ctx_push{cuda, primary_ctx, "for per-thread stream bridge"};
    if (auto const rc = cuda.EventCreate(&ordering_event, CU_EVENT_DISABLE_TIMING);
        rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuEventCreate failed for per-thread stream bridge");
    }
    ctx_push.restore();
    destroy_event = false;
    release_ctx   = false;
  }

  ~PerDeviceStreamBridge() noexcept
  {
    if (primary_ctx == nullptr) { return; }
    try {
      auto& cuda = kvikio::cudaAPI::instance();
      ScopedCudaContextPush const ctx_push{ScopedCudaContextPush::BestEffortTag{},
                                           cuda,
                                           primary_ctx,
                                           /*release_primary=*/true,
                                           device};
      for (CUstream const stream : all_streams) {
        if (stream != nullptr) { (void)cuda.StreamDestroy(stream); }
      }
      if (ordering_event != nullptr) { (void)cuda.EventDestroy(ordering_event); }
    } catch (...) {
    }
  }

  PerDeviceStreamBridge(PerDeviceStreamBridge const&)            = delete;
  PerDeviceStreamBridge& operator=(PerDeviceStreamBridge const&) = delete;

  int device_id{-1};
  CUdevice device{0};
  CUcontext primary_ctx{nullptr};
  CUevent ordering_event{nullptr};
  std::vector<CUstream> free_streams;
  std::vector<CUstream> all_streams;
};

std::string io_uring_probe_error_hint(int errc)
{
  return IoUringRing::init_error_hint(errc,
                                      "kvikio: io_uring is not usable (io_uring_setup failed)");
}

int probe_io_uring() noexcept
{
  static std::atomic<int> cached{-1};
  if (auto const value = cached.load(std::memory_order_acquire); value >= 0) { return value; }
  // Raw syscall preserves errno directly (liburing's -errno collides with -1 for EPERM).
  io_uring_params params{};
  auto const fd    = ::syscall(__NR_io_uring_setup, 1U, &params);
  int const result = fd < 0 ? errno : 0;
  if (fd >= 0) { ::close(static_cast<int>(fd)); }
  // Cache only success; never cache failures across callers because a thread-specific seccomp
  // policy or transient limit (e.g. EMFILE/ENOMEM) can deny one thread while others are permitted.
  if (result == 0) { cached.store(0, std::memory_order_release); }
  return result;
}

IoUringTransport::IoUringTransport(IoUringOptions const& io_uring,
                                   HostStagingOptions const& host_staging,
                                   std::span<ReactorGroup const> reactor_groups,
                                   WorkerExitListener* on_exit)
  : _options{io_uring}
{
  if (reactor_groups.empty()) {
    _staging_pools.reserve(1);
    _staging_pools.push_back(HostStagingPool::create(host_staging, io_uring.num_reactors));
    auto const& pool    = _staging_pools.back();
    _host_staging_bytes = pool.total_bytes();

    _reactors.reserve(io_uring.num_reactors);
    _all_read_reactors.reserve(io_uring.num_reactors);
    if (!pool.empty()) { _staged_read_reactors.reserve(io_uring.num_reactors); }
    for (std::size_t i = 0; i < io_uring.num_reactors; ++i) {
      ReactorConfig config{
        io_uring.use_direct_io, io_uring.slices_per_pass, io_uring.low_service_interval};
      if (!pool.empty()) {
        config.staging_blocks      = pool.blocks_for_reactor(i);
        config.staging_block_bytes = pool.block_bytes();
      }
      _reactors.push_back(std::make_unique<IoUringReactor>(
        std::move(config), "kvikio-iour-" + std::to_string(i), on_exit));
      auto* const raw = _reactors.back().get();
      _all_read_reactors.push_back(raw);
      if (!pool.empty()) { _staged_read_reactors.push_back(raw); }
    }
  } else {
    if (!host_staging.blocks.empty() || host_staging.blocks_owner != nullptr) {
      throw_invalid(
        "caller-provided host staging blocks must be configured per ReactorGroup, not at top "
        "level");
    }
    // Validate cross-group external staging blocks and CPU affinity for every group before
    // allocating staging pools or starting workers.
    std::vector<HostStagingOptions const*> group_stagings;
    group_stagings.reserve(reactor_groups.size());
    for (auto const& group : reactor_groups) {
      if (group.host_staging.has_value()) { group_stagings.push_back(&*group.host_staging); }
    }
    validate_external_staging_blocks(group_stagings);

    std::vector<std::vector<int>> resolved_cpus;
    resolved_cpus.reserve(reactor_groups.size());
    std::size_t total_reactors = 0;
    std::size_t total_readers  = 0;
    for (auto const& group : reactor_groups) {
      resolved_cpus.push_back(resolve_group_cpus(group.cpus));
      total_reactors += group.num_read_reactors + group.num_write_reactors;
      total_readers += group.num_read_reactors;
    }

    _num_groups = reactor_groups.size();
    _groups     = std::make_unique<GroupState[]>(_num_groups);
    _staging_pools.reserve(_num_groups);
    _reactors.reserve(total_reactors);
    _all_read_reactors.reserve(total_readers);
    _staged_read_reactors.reserve(total_readers);

    for (std::size_t g = 0; g < _num_groups; ++g) {
      auto const& group         = reactor_groups[g];
      auto const group_reactors = group.num_read_reactors + group.num_write_reactors;
      auto const& effective_staging =
        group.host_staging.has_value() ? *group.host_staging : host_staging;
      _staging_pools.push_back(HostStagingPool::create(effective_staging,
                                                       group_reactors,
                                                       group.device_id,
                                                       resolved_cpus[g],
                                                       /*validate_intervals=*/false));
      auto const& pool = _staging_pools.back();
      if (pool.total_bytes() > std::numeric_limits<std::size_t>::max() - _host_staging_bytes) {
        throw_invalid("host staging size overflows");
      }
      _host_staging_bytes += pool.total_bytes();

      auto& state       = _groups[g];
      state.device_id   = group.device_id;
      state.read_begin  = _all_read_reactors.size();
      state.read_count  = group.num_read_reactors;
      state.has_staging = !pool.empty();

      auto const prefix     = "kv-g" + std::to_string(group.device_id);
      std::size_t pool_slot = 0;
      for (std::size_t r = 0; r < group.num_read_reactors; ++r, ++pool_slot) {
        ReactorConfig config{
          io_uring.use_direct_io, io_uring.slices_per_pass, io_uring.low_service_interval};
        config.device_id = group.device_id;
        config.cpus      = resolved_cpus[g];
        if (!pool.empty()) {
          config.staging_blocks      = pool.blocks_for_reactor(pool_slot);
          config.staging_block_bytes = pool.block_bytes();
        }
        _reactors.push_back(std::make_unique<IoUringReactor>(
          std::move(config), prefix + "-r" + std::to_string(r), on_exit));
        auto* const raw = _reactors.back().get();
        _all_read_reactors.push_back(raw);
        if (!pool.empty()) { _staged_read_reactors.push_back(raw); }
      }
      state.write_begin = _reactors.size();
      state.write_count = group.num_write_reactors;
      for (std::size_t w = 0; w < group.num_write_reactors; ++w, ++pool_slot) {
        ReactorConfig config{
          io_uring.use_direct_io, io_uring.slices_per_pass, io_uring.low_service_interval};
        config.device_id = group.device_id;
        config.cpus      = resolved_cpus[g];
        if (!pool.empty()) {
          config.staging_blocks      = pool.blocks_for_reactor(pool_slot);
          config.staging_block_bytes = pool.block_bytes();
        }
        _reactors.push_back(std::make_unique<IoUringReactor>(
          std::move(config), prefix + "-w" + std::to_string(w), on_exit));
      }
    }
  }

  try {
    for (auto& reactor : _reactors) {
      reactor->start();
    }
  } catch (...) {
    for (auto& reactor : _reactors) {
      reactor->shutdown();
    }
    throw;
  }
}

IoUringTransport::~IoUringTransport()
{
  request_stop();
  join();
  _reactors.clear();
  _all_read_reactors.clear();
  _staged_read_reactors.clear();
  _ptds_bridges.clear();
}

bool IoUringTransport::accepts(ObjectImpl const& object) const noexcept
{
  return object.kind() == ObjectImpl::Kind::LOCAL_FILE &&
         dynamic_cast<LocalFile const*>(&object) != nullptr;
}

bool IoUringTransport::supports_device_reads(int device_id) const noexcept
{
  if (_staged_read_reactors.empty()) { return false; }
  if (_num_groups == 0 || device_id < 0) { return true; }
  for (std::size_t i = 0; i < _num_groups; ++i) {
    if (_groups[i].device_id == device_id) {
      return _groups[i].has_staging && _groups[i].read_count != 0;
    }
  }
  return false;
}

IoUringTransport::PerDeviceStreamBridge& IoUringTransport::bridge_for_device_locked(int device_id)
{
  for (auto const& bridge : _ptds_bridges) {
    if (bridge->device_id == device_id) { return *bridge; }
  }
  _ptds_bridges.push_back(std::make_unique<PerDeviceStreamBridge>(device_id));
  return *_ptds_bridges.back();
}

CUstream IoUringTransport::acquire_per_thread_stream(int device_id)
{
  if (device_id < 0) { throw_invalid("per-thread stream bridging requires a non-negative device"); }
  auto& cuda = kvikio::cudaAPI::instance();

  std::lock_guard lock(_bridge_mutex);
  CUcontext current_ctx{nullptr};
  auto cur_rc = cuda.CtxGetCurrent(&current_ctx);
  if (cur_rc == CUDA_ERROR_NOT_INITIALIZED) {
    if (auto const init_rc = cuda.Init(0); init_rc != CUDA_SUCCESS) {
      throw CudaError(init_rc, "cuInit failed while bridging per-thread stream");
    }
    cur_rc = cuda.CtxGetCurrent(&current_ctx);
  }
  if (cur_rc != CUDA_SUCCESS) {
    throw CudaError(cur_rc, "cuCtxGetCurrent failed while bridging per-thread stream");
  }

  PerDeviceStreamBridge* existing_bridge = nullptr;
  for (auto const& entry : _ptds_bridges) {
    if (entry->device_id == device_id) {
      existing_bridge = entry.get();
      break;
    }
  }

  CUdevice target_dev{0};
  if (existing_bridge != nullptr) {
    target_dev = existing_bridge->device;
  } else if (auto const rc = cuda.DeviceGet(&target_dev, device_id); rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuDeviceGet failed while checking per-thread stream capture");
  }

  bool current_on_target_device = false;
  if (current_ctx != nullptr) {
    CUdevice current_dev{0};
    if (auto const rc = cuda.CtxGetDevice(&current_dev); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuCtxGetDevice failed while bridging per-thread stream");
    }
    current_on_target_device = (current_dev == target_dev);
  }

  // Reject capturing or invalidated `CU_STREAM_PER_THREAD` on `device_id` before creating any
  // bridge event or borrowing any surrogate stream (in `current_ctx` when it belongs to
  // `device_id`, or in a temporary primary-context push before first-time bridge construction).
  if (current_on_target_device) {
    if (auto const cap_rc = check_stream_not_capturing(cuda, CU_STREAM_PER_THREAD);
        cap_rc != CUDA_SUCCESS) {
      throw CudaError(cap_rc, "cuStreamIsCapturing rejected per-thread default stream");
    }
  } else if (existing_bridge == nullptr) {
    CUcontext primary_ctx{nullptr};
    if (auto const rc = cuda.DevicePrimaryCtxRetain(&primary_ctx, target_dev); rc != CUDA_SUCCESS) {
      throw CudaError(rc,
                      "cuDevicePrimaryCtxRetain failed while checking per-thread stream capture");
    }
    ScopedCudaContextPush check_push{cuda,
                                     primary_ctx,
                                     "while checking per-thread stream capture",
                                     /*release_primary=*/true,
                                     target_dev};
    if (auto const cap_rc = check_stream_not_capturing(cuda, CU_STREAM_PER_THREAD);
        cap_rc != CUDA_SUCCESS) {
      throw CudaError(cap_rc, "cuStreamIsCapturing rejected per-thread default stream");
    }
    check_push.restore();
  }

  auto& bridge =
    existing_bridge != nullptr ? *existing_bridge : bridge_for_device_locked(device_id);

  // When the caller thread has a non-primary CUDA context active on `device_id`, its prior
  // `CU_STREAM_PER_THREAD` work lives in `current_ctx`, NOT `bridge.primary_ctx`. Create a
  // short-lived ordering event in `current_ctx`, record it on `CU_STREAM_PER_THREAD`, wait on it
  // from `stand_in` in `bridge.primary_ctx`, and destroy the event before `start()` returns so
  // `PerDeviceStreamBridge` never retains or probes any caller-owned non-primary `CUcontext`.
  // Per CUDA Driver API semantics, destroying an event after `cuStreamWaitEvent` has queued the
  // wait is safe; CUDA retains an internal reference until the wait completes.
  CUevent ephemeral_caller_event{nullptr};
  // Declared before `ctx_push` so stack unwind restores `current_ctx` before destroying the
  // ephemeral caller-context event.
  kvikio::detail::ScopeExit destroy_ephemeral_event([&]() noexcept {
    if (ephemeral_caller_event != nullptr) {
      (void)cuda.EventDestroy(std::exchange(ephemeral_caller_event, nullptr));
    }
  });
  if (current_on_target_device && current_ctx != bridge.primary_ctx) {
    if (auto const rc = cuda.EventCreate(&ephemeral_caller_event, CU_EVENT_DISABLE_TIMING);
        rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuEventCreate failed in caller context for per-thread stream bridge");
    }
    if (auto const rc = cuda.EventRecord(ephemeral_caller_event, CU_STREAM_PER_THREAD);
        rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuEventRecord(CU_STREAM_PER_THREAD) failed in caller context");
    }
  }

  ScopedCudaContextPush ctx_push{cuda, bridge.primary_ctx, "while bridging per-thread stream"};

  // When recording on `bridge.primary_ctx`'s `CU_STREAM_PER_THREAD` on an already-warmed bridge
  // (no active caller context, or caller context on a different GPU), verify capture state in
  // `bridge.primary_ctx` before borrowing/creating a surrogate stream or recording
  // `ordering_event`.
  if (!current_on_target_device && existing_bridge != nullptr) {
    if (auto const cap_rc = check_stream_not_capturing(cuda, CU_STREAM_PER_THREAD);
        cap_rc != CUDA_SUCCESS) {
      throw CudaError(cap_rc, "cuStreamIsCapturing rejected per-thread default stream");
    }
  }

  auto const evict_from_all = [&bridge, &cuda](CUstream s, bool destroy) noexcept {
    auto const it = std::find(bridge.all_streams.begin(), bridge.all_streams.end(), s);
    if (it != bridge.all_streams.end()) {
      *it = bridge.all_streams.back();
      bridge.all_streams.pop_back();
    }
    if (destroy && s != nullptr) { (void)cuda.StreamDestroy(s); }
  };

  // Only recycle a stand-in stream once all prior work (including any earlier thread's PTDS wait
  // event after a cancelled or failed start) has drained, avoiding false cross-thread
  // serialization. Evict any poisoned stand-in stream so later callers do not get stuck on it.
  CUstream stand_in{nullptr};
  for (std::size_t i = bridge.free_streams.size(); i > 0; --i) {
    CUstream const candidate = bridge.free_streams[i - 1];
    auto const rc            = cuda.StreamQuery(candidate);
    if (rc == CUDA_SUCCESS) {
      stand_in                   = candidate;
      bridge.free_streams[i - 1] = bridge.free_streams.back();
      bridge.free_streams.pop_back();
      break;
    }
    if (rc != CUDA_ERROR_NOT_READY) {
      bridge.free_streams[i - 1] = bridge.free_streams.back();
      bridge.free_streams.pop_back();
      evict_from_all(candidate, /*destroy=*/rc != CUDA_ERROR_DEINITIALIZED);
      throw CudaError(rc, "cuStreamQuery failed for per-thread stream bridge");
    }
  }
  if (stand_in == nullptr) {
    // Pre-reserve so `release_per_thread_stream()` is guaranteed zero-allocation and `noexcept`.
    bridge.free_streams.reserve(bridge.all_streams.size() + 1);
    bridge.all_streams.reserve(bridge.all_streams.size() + 1);
    if (auto const rc = cuda.StreamCreate(&stand_in, CU_STREAM_NON_BLOCKING); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuStreamCreate failed for per-thread stream bridge");
    }
    bridge.all_streams.push_back(stand_in);
  }

  bool return_on_error  = true;
  bool evict_on_error   = false;
  bool destroy_on_evict = false;
  kvikio::detail::ScopeExit return_stream([&]() noexcept {
    if (!return_on_error) { return; }
    if (evict_on_error) {
      evict_from_all(stand_in, /*destroy=*/destroy_on_evict);
    } else {
      bridge.free_streams.push_back(stand_in);
    }
  });
  CUevent const wait_event =
    ephemeral_caller_event != nullptr ? ephemeral_caller_event : bridge.ordering_event;
  if (ephemeral_caller_event == nullptr) {
    // A stream waits on the event state as recorded when `cuStreamWaitEvent` is queued, so
    // `ordering_event` is safe to re-record by the next caller as soon as both calls return.
    if (auto const rc = cuda.EventRecord(bridge.ordering_event, CU_STREAM_PER_THREAD);
        rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuEventRecord(CU_STREAM_PER_THREAD) failed");
    }
  }
  if (auto const wait_rc = cuda.StreamWaitEvent(stand_in, wait_event, 0); wait_rc != CUDA_SUCCESS) {
    evict_on_error   = true;
    destroy_on_evict = (wait_rc != CUDA_ERROR_DEINITIALIZED);
    throw CudaError(wait_rc, "cuStreamWaitEvent failed for per-thread stream bridge");
  }
  ctx_push.restore();
  if (ephemeral_caller_event != nullptr) {
    (void)cuda.EventDestroy(std::exchange(ephemeral_caller_event, nullptr));
  }
  return_on_error = false;
  return stand_in;
}

void IoUringTransport::release_per_thread_stream(int device_id, CUstream stream) noexcept
{
  if (stream == nullptr) { return; }
  std::lock_guard lock(_bridge_mutex);
  for (auto const& bridge : _ptds_bridges) {
    if (bridge->device_id == device_id) {
      assert(bridge->free_streams.size() < bridge->free_streams.capacity());
      bridge->free_streams.push_back(stream);
      return;
    }
  }
}

std::shared_ptr<ObjectImpl const> IoUringTransport::open(std::string_view path,
                                                         OpenOptions const& options)
{
  if (options.write_mode.has_value()) {
    throw NotImplementedError(
      "kvikio: writable opens of the io_uring transport are not implemented yet");
  }
  return LocalFile::open_read(path, _options.use_direct_io);
}

void IoUringTransport::wake() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->wake();
  }
}

void IoUringTransport::request_stop() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->request_stop();
  }
}

void IoUringTransport::join() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->shutdown();
  }
}

bool IoUringTransport::on_worker_thread() const noexcept
{
  return std::any_of(_reactors.begin(), _reactors.end(), [](auto const& reactor) {
    return reactor->on_worker_thread();
  });
}

void IoUringTransport::submit(RequestCore& owner,
                              ObjectImpl const& object,
                              SliceObserver* observer,
                              std::span<ReadSlice const> slices,
                              std::size_t total_bytes,
                              std::size_t non_empty_slices,
                              IoPriority requested_priority,
                              std::span<RequestNode> inline_nodes,
                              int device_id,
                              CUstream stream,
                              bool has_device_target)
{
  assert(non_empty_slices != 0 && total_bytes != 0);
  assert(inline_nodes.size() >= max_dispatch_fanout);

  auto const priority =
    requested_priority == IoPriority::AUTO ? IoPriority::HIGH : requested_priority;

  std::span<IoUringReactor* const> pool;
  std::atomic<std::size_t>* counter = &_next_host;
  if (!has_device_target) {
    pool = _all_read_reactors;
  } else if (_num_groups == 0) {
    pool = _staged_read_reactors;
  } else {
    GroupState* matched = nullptr;
    for (std::size_t i = 0; i < _num_groups; ++i) {
      if (_groups[i].device_id == device_id) {
        matched = &_groups[i];
        break;
      }
    }
    if (matched == nullptr) {
      throw std::system_error(
        ENOTSUP, std::generic_category(), "kvikio: no reactor group configured for target device");
    }
    if (!matched->has_staging) {
      throw std::system_error(
        ENOTSUP,
        std::generic_category(),
        "kvikio: target ReactorGroup has no host staging configured for device reads");
    }
    if (matched->read_count == 0) {
      throw std::system_error(ENOTSUP,
                              std::generic_category(),
                              "kvikio: target ReactorGroup has no read reactors configured");
    }
    pool    = {_all_read_reactors.data() + matched->read_begin, matched->read_count};
    counter = &matched->next_read;
  }

  if (pool.empty()) {
    throw std::system_error(ENOTSUP,
                            std::generic_category(),
                            has_device_target
                              ? "kvikio: no staged read reactors configured for device reads"
                              : "kvikio: no read reactors configured");
  }

  // Pick up to max_dispatch_fanout least-backlogged accepting reactors; rotating start breaks
  // ties. Skip stopped/faulted reactors unless none remain (one then rejects with its error).
  auto const count    = pool.size();
  auto const start    = counter->fetch_add(1, std::memory_order_relaxed) % count;
  auto const selected = std::min(count, max_dispatch_fanout);
  std::array<std::pair<std::size_t, std::size_t>, max_dispatch_fanout> ranked{};
  std::size_t ranked_size = 0;
  for (std::size_t distance = 0; distance < count; ++distance) {
    auto const& reactor = *pool[(start + distance) % count];
    if (!reactor.is_accepting()) continue;
    std::pair<std::size_t, std::size_t> const entry{reactor.queued_bytes(), distance};
    std::size_t position = ranked_size < selected ? ranked_size++ : ranked_size;
    while (position > 0 && entry < ranked[position - 1]) {
      if (position < ranked_size) { ranked[position] = ranked[position - 1]; }
      --position;
    }
    if (position < ranked_size) { ranked[position] = entry; }
  }
  if (ranked_size == 0) {
    ranked[0]   = {0, 0};
    ranked_size = 1;
  }

  // Trim leading and trailing zero-byte slices so every enqueued node starts and ends on a
  // non-empty slice and never carries an all-empty range.
  std::size_t first = 0;
  while (first < slices.size() && slices[first].range.size == 0) {
    ++first;
  }
  std::size_t last = slices.size();
  while (last > first && slices[last - 1].range.size == 0) {
    --last;
  }
  assert(first < last);

  CUcontext const legacy_ctx = owner.request_legacy_ctx();

  if (ranked_size == 1 || non_empty_slices == 1) {
    auto* const reactor = pool[(start + ranked[0].second) % count];
    inline_nodes[0].init(owner,
                         object,
                         observer,
                         slices.data(),
                         first,
                         last,
                         total_bytes,
                         non_empty_slices,
                         priority,
                         device_id,
                         stream,
                         legacy_ctx);
    owner.set_initial_tasks(1);
    reactor->enqueue(&inline_nodes[0]);
    return;
  }

  // Single-pass contiguous range split minimizing max(left_bytes, right_bytes) while keeping at
  // least one non-empty slice in each half.
  std::size_t prefix_bytes     = 0;
  std::size_t prefix_non_empty = 0;
  std::size_t best_mid         = first + 1;
  std::size_t best_left_bytes  = 0;
  std::size_t best_left_count  = 0;
  std::size_t best_peak        = total_bytes;
  for (std::size_t i = first; i < last; ++i) {
    auto const bytes = slices[i].range.size;
    if (bytes == 0) continue;
    prefix_bytes += bytes;
    ++prefix_non_empty;
    if (prefix_non_empty < non_empty_slices) {
      auto const peak = std::max(prefix_bytes, total_bytes - prefix_bytes);
      if (best_left_count == 0 || peak < best_peak) {
        best_peak       = peak;
        best_mid        = i + 1;
        best_left_bytes = prefix_bytes;
        best_left_count = prefix_non_empty;
      }
    }
  }

  // `slices[best_mid - 1]` is guaranteed non-empty; advance `right_begin` past any zero-byte gap.
  std::size_t right_begin = best_mid;
  while (right_begin < last && slices[right_begin].range.size == 0) {
    ++right_begin;
  }
  assert(best_left_count != 0 && best_left_count < non_empty_slices);
  assert(right_begin < last);

  auto* const reactor0 = pool[(start + ranked[0].second) % count];
  auto* const reactor1 = pool[(start + ranked[1].second) % count];
  inline_nodes[0].init(owner,
                       object,
                       observer,
                       slices.data(),
                       first,
                       best_mid,
                       best_left_bytes,
                       best_left_count,
                       priority,
                       device_id,
                       stream,
                       legacy_ctx);
  inline_nodes[1].init(owner,
                       object,
                       observer,
                       slices.data(),
                       right_begin,
                       last,
                       total_bytes - best_left_bytes,
                       non_empty_slices - best_left_count,
                       priority,
                       device_id,
                       stream,
                       legacy_ctx);
  // Publish both credits before enqueueing either node so reactor0 completing early cannot
  // destroy `Operation` while reactor1's node is still being enqueued.
  owner.set_initial_tasks(2);
  reactor0->enqueue(&inline_nodes[0]);
  reactor1->enqueue(&inline_nodes[1]);
}

std::unique_ptr<Transport> make_io_uring_transport(IoUringOptions const& io_uring,
                                                   HostStagingOptions const& host_staging,
                                                   std::span<ReactorGroup const> reactor_groups,
                                                   WorkerExitListener* on_exit)
{
  return std::make_unique<IoUringTransport>(io_uring, host_staging, reactor_groups, on_exit);
}

}  // namespace kvikio::experimental::detail
