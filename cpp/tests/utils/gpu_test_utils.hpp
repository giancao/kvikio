/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// GPU-only test utilities. NEVER include this header in NO_GPU CPU test suites.

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include <cuda.h>

#include <stdexec/execution.hpp>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>
#include <kvikio/shim/utils.hpp>

#include "io_test_utils.hpp"

namespace kvikio::test {

/// Returns true iff a CUDA driver and at least one CUDA device are available at runtime.
[[nodiscard]] inline bool has_cuda_gpu() noexcept
{
  if (!kvikio::is_cuda_available()) { return false; }
  try {
    auto& cuda = kvikio::cudaAPI::instance();
    if (cuda.Init == nullptr || cuda.Init(0) != CUDA_SUCCESS) { return false; }
    int count = 0;
    return cuda.DeviceGetCount(&count) == CUDA_SUCCESS && count > 0;
  } catch (...) {
    return false;
  }
}

/// Retains and pushes a device's primary CUDA context onto the calling thread; pops & releases on
/// scope exit.
struct ScopedPrimaryContext {
  CUdevice device{0};
  CUcontext ctx{nullptr};
  bool active{false};

  explicit ScopedPrimaryContext(int device_id = 0)
  {
    auto& cuda = kvikio::cudaAPI::instance();
    if (cuda.Init(0) != CUDA_SUCCESS) { return; }
    if (cuda.DeviceGet(&device, device_id) != CUDA_SUCCESS) { return; }
    if (cuda.DevicePrimaryCtxRetain(&ctx, device) != CUDA_SUCCESS) {
      ctx = nullptr;
      return;
    }
    if (cuda.CtxPushCurrent(ctx) != CUDA_SUCCESS) {
      (void)cuda.DevicePrimaryCtxRelease(device);
      ctx = nullptr;
      return;
    }
    active = true;
  }

  ~ScopedPrimaryContext() noexcept
  {
    if (!active) { return; }
    auto& cuda = kvikio::cudaAPI::instance();
    CUcontext popped{nullptr};
    (void)cuda.CtxPopCurrent(&popped);
    (void)cuda.DevicePrimaryCtxRelease(device);
  }

  ScopedPrimaryContext(ScopedPrimaryContext const&)            = delete;
  ScopedPrimaryContext& operator=(ScopedPrimaryContext const&) = delete;
};

/// Creates and pushes a dedicated non-primary CUDA context on @p device_id; pops and destroys on
/// scope exit.
struct ScopedNonPrimaryContext {
  CUdevice device{0};
  CUcontext ctx{nullptr};
  bool active{false};

  explicit ScopedNonPrimaryContext(int device_id = 0)
  {
    auto& cuda = kvikio::cudaAPI::instance();
    if (auto const rc = cuda.Init(0); rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuInit failed in ScopedNonPrimaryContext");
    }
    if (auto const rc = cuda.DeviceGet(&device, device_id); rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuDeviceGet failed in ScopedNonPrimaryContext");
    }
#if CUDA_VERSION >= 13000
    auto const rc = cuda.CtxCreate(&ctx, nullptr, 0, device);
#else
    auto const rc = cuda.CtxCreate(&ctx, 0, device);
#endif
    if (rc != CUDA_SUCCESS) {
      ctx = nullptr;
      throw kvikio::experimental::CudaError(rc, "cuCtxCreate failed in ScopedNonPrimaryContext");
    }
    active = true;
  }

  ~ScopedNonPrimaryContext() noexcept
  {
    if (!active) { return; }
    auto& cuda = kvikio::cudaAPI::instance();
    CUcontext popped{nullptr};
    (void)cuda.CtxPopCurrent(&popped);
    (void)cuda.CtxDestroy(ctx);
  }

  ScopedNonPrimaryContext(ScopedNonPrimaryContext const&)            = delete;
  ScopedNonPrimaryContext& operator=(ScopedNonPrimaryContext const&) = delete;
};

/// RAII non-blocking CUDA stream created via the KvikIO driver shim.
struct ScopedStream {
  CUstream stream{nullptr};

  ScopedStream()
  {
    if (auto const rc = kvikio::cudaAPI::instance().StreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuStreamCreate failed in test");
    }
  }

  ~ScopedStream() noexcept
  {
    if (stream != nullptr) { (void)kvikio::cudaAPI::instance().StreamDestroy(stream); }
  }

  ScopedStream(ScopedStream const&)            = delete;
  ScopedStream& operator=(ScopedStream const&) = delete;
};

/// RAII GPU device allocation loaded via `dlopen("libcuda.so.1")` so experimental I/O tests never
/// require a link-time `libcuda` or `libcudart` dependency.
struct ScopedDeviceBuffer {
  CUdeviceptr ptr{0};
  decltype(cuMemFree)* free_fn{nullptr};

  explicit ScopedDeviceBuffer(std::size_t bytes)
  {
    void* const lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    if (lib == nullptr) { throw std::runtime_error("failed to dlopen libcuda.so.1"); }
    auto* const alloc_fn =
      reinterpret_cast<decltype(cuMemAlloc)*>(::dlsym(lib, KVIKIO_STRINGIFY(cuMemAlloc)));
    free_fn = reinterpret_cast<decltype(cuMemFree)*>(::dlsym(lib, KVIKIO_STRINGIFY(cuMemFree)));
    if (alloc_fn == nullptr || free_fn == nullptr) {
      throw std::runtime_error("failed to resolve cuMemAlloc/cuMemFree from libcuda.so.1");
    }
    if (auto const rc = alloc_fn(&ptr, bytes == 0 ? 1 : bytes); rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuMemAlloc failed in test");
    }
  }

  ~ScopedDeviceBuffer() noexcept
  {
    if (ptr != 0 && free_fn != nullptr) { (void)free_fn(ptr); }
  }

  ScopedDeviceBuffer(ScopedDeviceBuffer const&)            = delete;
  ScopedDeviceBuffer& operator=(ScopedDeviceBuffer const&) = delete;

  [[nodiscard]] void* data() const noexcept { return reinterpret_cast<void*>(ptr); }
};

/// Portable CUDA page-locked host buffer (`CU_MEMHOSTALLOC_PORTABLE`).
class ScopedPinnedBuffer {
 public:
  explicit ScopedPinnedBuffer(std::size_t bytes, std::uint8_t fill = 0xEE) : _size{bytes}
  {
    void* ptr{nullptr};
    if (auto const rc = kvikio::cudaAPI::instance().MemHostAlloc(
          &ptr, bytes == 0 ? 1 : bytes, CU_MEMHOSTALLOC_PORTABLE);
        rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuMemHostAlloc failed in test");
    }
    _data = static_cast<std::uint8_t*>(ptr);
    std::fill_n(_data, bytes == 0 ? 1 : bytes, fill);
  }

  ~ScopedPinnedBuffer() noexcept
  {
    if (_data != nullptr) { (void)kvikio::cudaAPI::instance().MemFreeHost(_data); }
  }

  ScopedPinnedBuffer(ScopedPinnedBuffer const&)            = delete;
  ScopedPinnedBuffer& operator=(ScopedPinnedBuffer const&) = delete;

  [[nodiscard]] std::uint8_t* data() const noexcept { return _data; }
  [[nodiscard]] std::size_t size() const noexcept { return _size; }

 private:
  std::size_t _size{0};
  std::uint8_t* _data{nullptr};
};

/// Deterministic stream gate built on `cuLaunchHostFunc`.
///
/// Tracks `_armed` (set true BEFORE `cuLaunchHostFunc`, reset false ONLY if `cuLaunchHostFunc`
/// itself fails), `_entered`, `_released`, and `_exited`. `~StreamGate()` ALWAYS sets `_released`,
/// notifies the CV, and waits until `!_armed || _exited`, so a queued callback behind delayed
/// stream work can never use-after-free `this`.
class StreamGate {
 public:
  StreamGate()                             = default;
  StreamGate(StreamGate const&)            = delete;
  StreamGate& operator=(StreamGate const&) = delete;

  void enqueue_on(CUstream stream)
  {
    {
      std::lock_guard lock(_mutex);
      assert(!_armed && "StreamGate cannot be armed twice");
      _armed = true;
    }
    auto const rc = kvikio::cudaAPI::instance().LaunchHostFunc(stream, &host_callback, this);
    if (rc != CUDA_SUCCESS) {
      {
        std::lock_guard lock(_mutex);
        _armed = false;
      }
      _cv.notify_all();
      throw kvikio::experimental::CudaError(rc, "cuLaunchHostFunc failed in StreamGate");
    }
  }

  [[nodiscard]] bool wait_entered(std::chrono::milliseconds timeout = std::chrono::seconds{5})
  {
    std::unique_lock lock(_mutex);
    return _cv.wait_for(lock, timeout, [this] { return _entered; });
  }

  void release()
  {
    {
      std::lock_guard lock(_mutex);
      _released = true;
    }
    _cv.notify_all();
  }

  ~StreamGate()
  {
    std::unique_lock lock(_mutex);
    _released = true;
    _cv.notify_all();
    _cv.wait(lock, [this] { return !_armed || _exited; });
  }

 private:
  static void CUDAAPI host_callback(void* user_data)
  {
    auto* self = static_cast<StreamGate*>(user_data);
    std::unique_lock lock(self->_mutex);
    self->_entered = true;
    self->_cv.notify_all();
    self->_cv.wait(lock, [self] { return self->_released; });
    self->_exited = true;
    self->_cv.notify_all();
  }

  std::mutex _mutex;
  std::condition_variable _cv;
  bool _armed{false};
  bool _entered{false};
  bool _released{false};
  bool _exited{false};
};

/// RAII helper for CUDA stream capture (`cuStreamBeginCapture` / `cuStreamEndCapture` /
/// `cuGraphDestroy`) resolved dynamically via `dlopen("libcuda.so.1")` so tests stay free of a
/// direct `libcuda` link dependency. Ends any still-active capture best-effort on scope exit.
class ScopedStreamCapture {
 public:
  ScopedStreamCapture()                                      = default;
  ScopedStreamCapture(ScopedStreamCapture const&)            = delete;
  ScopedStreamCapture& operator=(ScopedStreamCapture const&) = delete;

  ~ScopedStreamCapture() noexcept
  {
    if (_active) { (void)end(); }
  }

  [[nodiscard]] CUresult begin(CUstream stream,
                               CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED)
  {
    auto const& fns = load_fns();
    auto const rc   = fns.begin_capture(stream, mode);
    if (rc == CUDA_SUCCESS) {
      _stream = stream;
      _active = true;
    }
    return rc;
  }

  [[nodiscard]] CUresult end() noexcept
  {
    if (!_active) { return CUDA_SUCCESS; }
    _active = false;
    try {
      auto const& fns = load_fns();
      CUgraph graph{nullptr};
      auto const rc = fns.end_capture(_stream, &graph);
      if (graph != nullptr) { (void)fns.graph_destroy(graph); }
      return rc;
    } catch (...) {
      return CUDA_ERROR_UNKNOWN;
    }
  }

  [[nodiscard]] bool active() const noexcept { return _active; }

 private:
  struct Fns {
    decltype(cuStreamBeginCapture)* begin_capture{nullptr};
    decltype(cuStreamEndCapture)* end_capture{nullptr};
    decltype(cuGraphDestroy)* graph_destroy{nullptr};
  };

  static Fns const& load_fns()
  {
    static Fns const fns = [] {
      void* const lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
      if (lib == nullptr) { throw std::runtime_error("failed to dlopen libcuda.so.1"); }
      Fns out;
      out.begin_capture = reinterpret_cast<decltype(cuStreamBeginCapture)*>(
        ::dlsym(lib, KVIKIO_STRINGIFY(cuStreamBeginCapture)));
      out.end_capture = reinterpret_cast<decltype(cuStreamEndCapture)*>(
        ::dlsym(lib, KVIKIO_STRINGIFY(cuStreamEndCapture)));
      out.graph_destroy =
        reinterpret_cast<decltype(cuGraphDestroy)*>(::dlsym(lib, KVIKIO_STRINGIFY(cuGraphDestroy)));
      if (out.begin_capture == nullptr || out.end_capture == nullptr ||
          out.graph_destroy == nullptr) {
        throw std::runtime_error("failed to resolve CUDA stream capture symbols from libcuda.so.1");
      }
      return out;
    }();
    return fns;
  }

  CUstream _stream{nullptr};
  bool _active{false};
};

/// Enqueue an asynchronous device memset onto @p stream via `cuMemsetD8Async` (zero host temp
/// allocations, never synchronizes @p stream, no `libcudart` link dependency).
inline void fill_device_async(void* dst, std::uint8_t value, std::size_t bytes, CUstream stream)
{
  if (bytes == 0) { return; }
  void* const lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
  if (lib == nullptr) { throw std::runtime_error("failed to dlopen libcuda.so.1"); }
  auto* const memset_fn =
    reinterpret_cast<decltype(cuMemsetD8Async)*>(::dlsym(lib, KVIKIO_STRINGIFY(cuMemsetD8Async)));
  if (memset_fn == nullptr) {
    throw std::runtime_error("failed to resolve cuMemsetD8Async from libcuda.so.1");
  }
  if (auto const rc = memset_fn(reinterpret_cast<CUdeviceptr>(dst), value, bytes, stream);
      rc != CUDA_SUCCESS) {
    throw kvikio::experimental::CudaError(rc, "cuMemsetD8Async failed in test");
  }
}

/// Synchronously fill device memory with @p value.
inline void fill_device_sync(void* dst, std::uint8_t value, std::size_t bytes)
{
  if (bytes == 0) { return; }
  fill_device_async(dst, value, bytes, nullptr);
  if (auto const rc = kvikio::cudaAPI::instance().StreamSynchronize(nullptr); rc != CUDA_SUCCESS) {
    throw kvikio::experimental::CudaError(rc, "cuStreamSynchronize failed in fill_device_sync");
  }
}

/// Copy device memory back to a host vector, synchronized on @p stream.
[[nodiscard]] inline std::vector<std::uint8_t> copy_device_to_host(void const* src,
                                                                   std::size_t bytes,
                                                                   CUstream stream = nullptr)
{
  std::vector<std::uint8_t> out(bytes, 0xCC);
  if (bytes == 0) { return out; }
  auto& cuda = kvikio::cudaAPI::instance();
  if (auto const rc =
        cuda.MemcpyDtoHAsync(out.data(), reinterpret_cast<CUdeviceptr>(src), bytes, stream);
      rc != CUDA_SUCCESS) {
    throw kvikio::experimental::CudaError(rc, "cuMemcpyDtoHAsync failed in test");
  }
  if (auto const rc = cuda.StreamSynchronize(stream); rc != CUDA_SUCCESS) {
    throw kvikio::experimental::CudaError(rc, "cuStreamSynchronize failed in test");
  }
  return out;
}

/// Extract the `CUresult` from an exception_ptr holding `kvikio::experimental::CudaError`.
[[nodiscard]] inline std::optional<CUresult> extract_cuda_error(
  std::exception_ptr const& ep) noexcept
{
  if (ep == nullptr) { return std::nullopt; }
  try {
    std::rethrow_exception(ep);
  } catch (kvikio::experimental::CudaError const& e) {
    return e.code();
  } catch (...) {
    return std::nullopt;
  }
}

/// Bounded spin/sleep wait on an atomic flag returning true iff the flag became non-zero before
/// @p timeout. Callers must drain/close workers before letting local state go out of scope on
/// false return.
[[nodiscard]] inline bool wait_atomic_flag(std::atomic<int> const& flag,
                                           std::chrono::milliseconds timeout = std::chrono::seconds{
                                             10}) noexcept
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (flag.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return flag.load(std::memory_order_acquire) != 0;
}

/// Terminal receiver for `BytesSender` with optional atomic sequence stamping and terminal-call
/// accounting for teardown-ordering and exactly-once completion assertions.
struct ManualBytesReceiver {
  using receiver_concept = stdexec::receiver_t;

  std::mutex* mutex;
  std::condition_variable* cv;
  bool* done;
  Outcome<std::size_t>* outcome;
  std::atomic<int>* seq{nullptr};
  std::atomic<int>* completion_seq{nullptr};
  std::size_t* terminal_calls{nullptr};

  void set_value(std::size_t n) noexcept
  {
    if (seq != nullptr && completion_seq != nullptr) {
      completion_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                            std::memory_order_release);
    }
    std::lock_guard lock(*mutex);
    if (terminal_calls != nullptr) { ++(*terminal_calls); }
    outcome->how   = Outcome<std::size_t>::Kind::VALUE;
    outcome->value = n;
    *done          = true;
    cv->notify_all();
  }
  void set_error(std::exception_ptr e) noexcept
  {
    if (seq != nullptr && completion_seq != nullptr) {
      completion_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                            std::memory_order_release);
    }
    std::lock_guard lock(*mutex);
    if (terminal_calls != nullptr) { ++(*terminal_calls); }
    outcome->how   = Outcome<std::size_t>::Kind::ERROR;
    outcome->error = std::move(e);
    *done          = true;
    cv->notify_all();
  }
  void set_stopped() noexcept
  {
    if (seq != nullptr && completion_seq != nullptr) {
      completion_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                            std::memory_order_release);
    }
    std::lock_guard lock(*mutex);
    if (terminal_calls != nullptr) { ++(*terminal_calls); }
    outcome->how = Outcome<std::size_t>::Kind::STOPPED;
    *done        = true;
    cv->notify_all();
  }
};

/// Terminal receiver for `IoContext::close()` used by `drain_context_close_then_wait`.
struct ManualCloseReceiver {
  using receiver_concept = stdexec::receiver_t;

  std::mutex* m;
  std::condition_variable* cv;
  bool* done;
  bool* succeeded{nullptr};

  void set_value() noexcept
  {
    std::lock_guard g(*m);
    if (succeeded != nullptr) { *succeeded = true; }
    *done = true;
    cv->notify_all();
  }
  void set_error(std::exception_ptr) noexcept
  {
    std::lock_guard g(*m);
    *done = true;
    cv->notify_all();
  }
  void set_stopped() noexcept
  {
    std::lock_guard g(*m);
    *done = true;
    cv->notify_all();
  }
};

/// Initiate `context.close()` on the stack (zero heap allocations, zero `Started` abandonment),
/// wait up to @p close_timeout (stamping @p close_timeout_seq on timeout if provided), then wait
/// unconditionally for @p wait_op_complete() and for `close()` completion before returning.
template <class WaitOpComplete>
inline void drain_context_close_then_wait(
  kvikio::experimental::IoContext& context,
  WaitOpComplete&& wait_op_complete,
  std::chrono::milliseconds close_timeout = std::chrono::seconds{30},
  std::atomic<int>* seq                   = nullptr,
  std::atomic<int>* close_timeout_seq     = nullptr) noexcept
{
  std::mutex close_m;
  std::condition_variable close_cv;
  bool close_done{false};
  auto close_op =
    stdexec::connect(context.close(), ManualCloseReceiver{&close_m, &close_cv, &close_done});
  stdexec::start(close_op);
  {
    std::unique_lock close_lock(close_m);
    bool const closed_in_time =
      close_cv.wait_for(close_lock, close_timeout, [&] { return close_done; });
    if (!closed_in_time && seq != nullptr && close_timeout_seq != nullptr) {
      close_timeout_seq->store(seq->fetch_add(1, std::memory_order_acq_rel) + 1,
                               std::memory_order_release);
    }
  }
  wait_op_complete();
  {
    std::unique_lock close_lock(close_m);
    close_cv.wait(close_lock, [&] { return close_done; });
  }
}

/// RAII drain guard for a stack-connected `BytesSender` operation on `IoContext`. On scope exit,
/// releases any optional @p gate, ends any still-active @p capture if the op has not finished yet,
/// initiates `context.close()`, and waits until BOTH the read op and `close()` reach terminal
/// completion — even if `close_timeout` expires — so `op`, descriptors, callbacks, and buffers
/// can never be destroyed while a worker is still accessing them.
class ScopedContextOpDrain {
 public:
  ScopedContextOpDrain(kvikio::experimental::IoContext& context,
                       std::mutex& mutex,
                       std::condition_variable& cv,
                       bool const& done,
                       StreamGate* gate                        = nullptr,
                       ScopedStreamCapture* capture            = nullptr,
                       std::atomic<int>* seq                   = nullptr,
                       int* capture_end_seq                    = nullptr,
                       std::chrono::milliseconds close_timeout = std::chrono::seconds{30},
                       std::atomic<int>* close_timeout_seq     = nullptr) noexcept
    : _context{&context},
      _mutex{&mutex},
      _cv{&cv},
      _done{&done},
      _gate{gate},
      _capture{capture},
      _seq{seq},
      _capture_end_seq{capture_end_seq},
      _close_timeout{close_timeout},
      _close_timeout_seq{close_timeout_seq}
  {
  }

  ScopedContextOpDrain(ScopedContextOpDrain const&)            = delete;
  ScopedContextOpDrain& operator=(ScopedContextOpDrain const&) = delete;

  ~ScopedContextOpDrain() noexcept
  {
    if (_gate != nullptr) { _gate->release(); }
    std::unique_lock lock(*_mutex);
    if (!*_done) {
      lock.unlock();
      if (_capture != nullptr && _capture->active()) {
        if (_seq != nullptr && _capture_end_seq != nullptr) {
          *_capture_end_seq = _seq->fetch_add(1, std::memory_order_acq_rel) + 1;
        }
        (void)_capture->end();
      }
      drain_context_close_then_wait(
        *_context,
        [this]() noexcept {
          std::unique_lock relock(*_mutex);
          _cv->wait(relock, [this] { return *_done; });
        },
        _close_timeout,
        _seq,
        _close_timeout_seq);
    }
  }

 private:
  kvikio::experimental::IoContext* _context;
  std::mutex* _mutex;
  std::condition_variable* _cv;
  bool const* _done;
  StreamGate* _gate;
  ScopedStreamCapture* _capture;
  std::atomic<int>* _seq;
  int* _capture_end_seq;
  std::chrono::milliseconds _close_timeout;
  std::atomic<int>* _close_timeout_seq;
};

struct GuardedReadResult {
  bool completed_in_time{false};
  std::size_t terminal_calls{0};
  Outcome<std::size_t> outcome{};
};

/// Connect, start, and wait on @p sender under `ScopedContextOpDrain`. Never abandons an in-flight
/// operation on timeout or early unwind.
[[nodiscard]] inline GuardedReadResult run_guarded_sender(
  kvikio::experimental::IoContext& context,
  kvikio::experimental::BytesSender&& sender,
  std::chrono::milliseconds timeout       = std::chrono::seconds{10},
  StreamGate* gate                        = nullptr,
  ScopedStreamCapture* capture            = nullptr,
  std::chrono::milliseconds close_timeout = std::chrono::seconds{30})
{
  std::mutex done_m;
  std::condition_variable done_cv;
  bool done{false};
  GuardedReadResult res{};
  {
    auto op = stdexec::connect(
      std::move(sender),
      ManualBytesReceiver{
        &done_m, &done_cv, &done, &res.outcome, nullptr, nullptr, &res.terminal_calls});
    ScopedContextOpDrain drain_op{
      context, done_m, done_cv, done, gate, capture, nullptr, nullptr, close_timeout};
    stdexec::start(op);
    std::unique_lock lock(done_m);
    res.completed_in_time = done_cv.wait_for(lock, timeout, [&] { return done; });
  }
  return res;
}

/// Lifetime-safe single-slice `IoContext::read` wrapper.
[[nodiscard]] inline GuardedReadResult run_guarded_read(
  kvikio::experimental::IoContext& context,
  kvikio::experimental::IoObject const& object,
  kvikio::experimental::ReadSlice const& slice,
  kvikio::experimental::ReadOptions const& ropts = {},
  std::chrono::milliseconds timeout              = std::chrono::seconds{10},
  StreamGate* gate                               = nullptr,
  ScopedStreamCapture* capture                   = nullptr,
  std::chrono::milliseconds close_timeout        = std::chrono::seconds{30})
{
  return run_guarded_sender(
    context, context.read(object, slice, ropts), timeout, gate, capture, close_timeout);
}

/// Lifetime-safe `IoContext::batch_read` wrapper for callers borrowing `slices` and `ready_cb`.
[[nodiscard]] inline GuardedReadResult run_borrowed_batch_read(
  kvikio::experimental::IoContext& context,
  kvikio::experimental::IoObject const& object,
  std::span<kvikio::experimental::ReadSlice const> slices,
  kvikio::experimental::ReadOptions const& ropts = {},
  kvikio::experimental::ReadyChunkCallback cb    = {},
  std::chrono::milliseconds timeout              = std::chrono::seconds{10},
  ScopedStreamCapture* capture                   = nullptr,
  StreamGate* gate                               = nullptr,
  std::chrono::milliseconds close_timeout        = std::chrono::seconds{30})
{
  return run_guarded_sender(
    context, context.batch_read(object, slices, ropts, cb), timeout, gate, capture, close_timeout);
}

/// Stack-resident started `BytesSender` replacement for `kvikio::test::start(...)` against an
/// `IoContext`. On destruction while incomplete, closes `context` and waits unconditionally until
/// both the read op and `close()` finish before destroying `_op`.
class GuardedBytesOp {
 public:
  GuardedBytesOp(kvikio::experimental::IoContext& context,
                 kvikio::experimental::BytesSender&& sender,
                 StreamGate* gate             = nullptr,
                 ScopedStreamCapture* capture = nullptr)
    : _context{&context},
      _gate{gate},
      _capture{capture},
      _op{stdexec::connect(
        std::move(sender),
        ManualBytesReceiver{&_mutex, &_cv, &_done, &_outcome, nullptr, nullptr, &_terminal_calls})}
  {
    stdexec::start(_op);
  }

  GuardedBytesOp(GuardedBytesOp const&)            = delete;
  GuardedBytesOp& operator=(GuardedBytesOp const&) = delete;

  ~GuardedBytesOp() noexcept
  {
    if (_gate != nullptr) { _gate->release(); }
    std::unique_lock lock(_mutex);
    if (!_done) {
      lock.unlock();
      if (_capture != nullptr && _capture->active()) { (void)_capture->end(); }
      drain_context_close_then_wait(*_context, [this]() noexcept {
        std::unique_lock relock(_mutex);
        _cv.wait(relock, [this] { return _done; });
      });
    }
  }

  [[nodiscard]] bool wait_until_done(std::chrono::milliseconds timeout = std::chrono::seconds{
                                       10}) noexcept
  {
    std::unique_lock lock(_mutex);
    return _cv.wait_for(lock, timeout, [this] { return _done; });
  }

  [[nodiscard]] Outcome<std::size_t> const& outcome() const noexcept { return _outcome; }
  [[nodiscard]] std::size_t terminal_calls() const noexcept { return _terminal_calls; }

 private:
  kvikio::experimental::IoContext* _context;
  StreamGate* _gate;
  ScopedStreamCapture* _capture;
  std::mutex _mutex;
  std::condition_variable _cv;
  bool _done{false};
  std::size_t _terminal_calls{0};
  Outcome<std::size_t> _outcome{};
  stdexec::connect_result_t<kvikio::experimental::BytesSender, ManualBytesReceiver> _op;
};

}  // namespace kvikio::test
