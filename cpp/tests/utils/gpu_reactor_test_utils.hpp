/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// White-box GPU reactor test utilities. NEVER include this header in black-box DSO tests
// (`IO_CONTEXT_GPU_TEST`) or NO_GPU CPU suites.

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_context.hpp>

#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/local_file.hpp"
#include "experimental/request.hpp"
#include "gpu_test_utils.hpp"

namespace kvikio::test {

template <class Pred>
[[nodiscard]] inline bool wait_until(Pred&& pred,
                                     std::chrono::milliseconds timeout = std::chrono::seconds{5})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) { return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return true;
}

/// Copy device memory to host on a dedicated non-blocking stream so verification never blocks on
/// (or synchronizes with) `CU_STREAM_LEGACY` or another test stream.
[[nodiscard]] inline std::vector<std::uint8_t> copy_device_elsewhere(void const* src,
                                                                     std::size_t bytes)
{
  ScopedStream verify_stream;
  return copy_device_to_host(src, bytes, verify_stream.stream);
}

/// Raw ready-chunk observation preserving exact delivery order, chunk identity, and raw fields
/// without deduplication.
struct ReadyRecord {
  std::size_t slice_index{0};
  kvikio::experimental::MemoryKind memory_kind{kvikio::experimental::MemoryKind::HOST};
  std::uint64_t id{0};
  kvikio::experimental::ByteRange range{};
  void* data{nullptr};
};

/// Minimal direct `IoUringReactor` request harness for deterministic white-box tests.
/// Tracks exact terminal call count (`terminal_count`), raw un-deduplicated `ready_log`, and
/// explicit nullable observer control (`pass_observer` for F06).
struct DirectReactorRun : kvikio::experimental::detail::RequestCore,
                          kvikio::experimental::detail::SliceObserver {
  std::mutex mutex;
  std::condition_variable cv;
  bool done{false};
  std::atomic<std::size_t> terminal_count{0};
  std::size_t completed_bytes{0};
  std::exception_ptr error;
  bool stopped{false};
  std::vector<ReadyRecord> ready_log;
  std::vector<std::size_t> slice_delivered;
  std::function<void(std::span<kvikio::experimental::ReadyChunk const>)> on_ready_hook;
  std::function<void()> on_done_hook;
  kvikio::experimental::detail::RequestNode node{};
  bool pass_observer{true};

  void resolved(std::exception_ptr e, bool was_stopped) noexcept override
  {
    if (on_done_hook) { on_done_hook(); }
    terminal_count.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard lock(mutex);
    if (was_stopped) {
      stopped = true;
    } else if (e != nullptr) {
      error = std::move(e);
    } else {
      completed_bytes = bytes_requested();
    }
    done = true;
    cv.notify_all();
  }

  void on_slice_progress(std::size_t slice_index,
                         kvikio::experimental::ReadSlice const& slice,
                         kvikio::experimental::ByteRange done_range,
                         kvikio::experimental::detail::ChunkRange chunks,
                         bool success) noexcept override
  {
    if (!success) { return; }
    if (slice.host_chunks.empty()) {
      if (done_range.size < slice.range.size) {
        std::lock_guard lock(mutex);
        if (slice_delivered.size() <= slice_index) { slice_delivered.resize(slice_index + 1, 0); }
        slice_delivered[slice_index] += done_range.size;
        if (slice_delivered[slice_index] < slice.range.size) { return; }
      }
      kvikio::experimental::ReadyChunk const ready{slice_index,
                                                   slice.id,
                                                   slice.range,
                                                   kvikio::experimental::MemoryKind::HOST,
                                                   slice.host_buffer};
      on_ready_batch(std::span<kvikio::experimental::ReadyChunk const>{&ready, 1});
      return;
    }
    std::vector<kvikio::experimental::ReadyChunk> batch;
    batch.reserve(chunks.count);
    for (std::size_t off = 0; off < chunks.count; ++off) {
      auto const& chunk = slice.host_chunks[chunks.begin + off];
      batch.push_back(kvikio::experimental::ReadyChunk{
        slice_index, chunk.id, chunk.range, kvikio::experimental::MemoryKind::HOST, chunk.data});
    }
    if (!batch.empty()) { on_ready_batch(batch); }
  }

  void on_ready_batch(std::span<kvikio::experimental::ReadyChunk const> chunks) noexcept override
  {
    if (on_ready_hook) { on_ready_hook(chunks); }
    std::lock_guard lock(mutex);
    for (auto const& c : chunks) {
      ready_log.push_back(ReadyRecord{c.slice_index, c.memory_kind, c.id, c.range, c.data});
    }
    cv.notify_all();
  }

  void reset_for_transport(std::size_t total_bytes) noexcept
  {
    terminal_count.store(0, std::memory_order_relaxed);
    std::lock_guard lock(mutex);
    done            = false;
    completed_bytes = 0;
    error           = nullptr;
    stopped         = false;
    ready_log.clear();
    slice_delivered.clear();
    reset_core(total_bytes, 1);
  }

  void submit(kvikio::experimental::detail::IoUringReactor& reactor,
              kvikio::experimental::detail::LocalFile const& file,
              std::span<kvikio::experimental::ReadSlice const> slices,
              CUstream stream,
              int device_id                      = 0,
              kvikio::experimental::IoPriority p = kvikio::experimental::IoPriority::HIGH,
              CUcontext legacy_ctx               = nullptr)
  {
    std::size_t total     = 0;
    std::size_t non_empty = 0;
    for (auto const& s : slices) {
      if (s.range.size != 0) {
        total += s.range.size;
        ++non_empty;
      }
    }
    reset_for_transport(total);
    node.init(
      *this,
      file,
      pass_observer ? static_cast<kvikio::experimental::detail::SliceObserver*>(this) : nullptr,
      slices.data(),
      0,
      slices.size(),
      total,
      non_empty,
      p,
      device_id,
      stream,
      legacy_ctx);
    reactor.enqueue(&node);
  }

  [[nodiscard]] bool wait(std::chrono::milliseconds timeout = std::chrono::seconds{10})
  {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, timeout, [&] { return done; });
  }

  [[nodiscard]] std::size_t ready_count(kvikio::experimental::MemoryKind kind)
  {
    std::lock_guard lock(mutex);
    return static_cast<std::size_t>(std::count_if(
      ready_log.begin(), ready_log.end(), [&](auto const& r) { return r.memory_kind == kind; }));
  }

  [[nodiscard]] std::size_t ready_count(std::size_t slice_idx,
                                        kvikio::experimental::MemoryKind kind)
  {
    std::lock_guard lock(mutex);
    return static_cast<std::size_t>(
      std::count_if(ready_log.begin(), ready_log.end(), [&](auto const& r) {
        return r.slice_index == slice_idx && r.memory_kind == kind;
      }));
  }
};

/// Bounded wait until a reactor's `SliceDeviceStatePool` has zero active overflow entries.
[[nodiscard]] inline bool wait_slice_device_pool_idle(
  kvikio::experimental::detail::IoUringReactor& reactor,
  std::chrono::milliseconds timeout = std::chrono::seconds{5})
{
  return wait_until([&] { return reactor.take_gauges().slice_device_pool_in_use == 0U; }, timeout);
}

/// Pipe-backed `LocalFile` for deterministic blocking disk SQEs without timer sleeps.
struct SlowPipe {
  kvikio::experimental::detail::FileDescriptor writer;
  std::shared_ptr<kvikio::experimental::detail::LocalFile const> file;

  explicit SlowPipe(std::size_t max_bytes = 64UL << 10)
  {
    std::array<int, 2> ends{};
    if (::pipe2(ends.data(), O_CLOEXEC) != 0) {
      int const error = errno;
      throw std::system_error(error, std::generic_category(), "pipe2");
    }
    kvikio::experimental::detail::FileDescriptor reader{ends[0]};
    writer = kvikio::experimental::detail::FileDescriptor{ends[1]};
    if (::fcntl(writer.get(), F_SETFL, O_NONBLOCK) != 0) {
      int const error = errno;
      throw std::system_error(error, std::generic_category(), "fcntl");
    }
    file = std::make_shared<kvikio::experimental::detail::LocalFile const>(
      "pipe",
      std::move(reader),
      kvikio::experimental::detail::FileDescriptor{},
      max_bytes,
      "",
      kvikio::experimental::detail::DirectIoAlignment{0, 0, false});
  }

  [[nodiscard]] int read_fd() const noexcept { return file->buffered_fd(); }

  [[nodiscard]] bool write_bytes(std::size_t count, std::uint8_t byte = 0x5A) const
  {
    std::vector<std::uint8_t> buf(count, byte);
    std::size_t written = 0;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (written < count) {
      auto const rc = ::write(writer.get(), buf.data() + written, count - written);
      if (rc > 0) {
        written += static_cast<std::size_t>(rc);
        continue;
      }
      if (rc < 0 && errno == EINTR) { continue; }
      if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) &&
          std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        continue;
      }
      return false;
    }
    return true;
  }

  void close_writer() noexcept { writer = kvikio::experimental::detail::FileDescriptor{}; }
};

/// Synchronously pause a worker thread inside a ready callback so multiple requests can be queued
/// atomically into the same scheduling pass.
class WorkerPlug {
 public:
  ~WorkerPlug()
  {
    std::unique_lock lock(_mutex);
    _released = true;
    _cv.notify_all();
    _cv.wait(lock, [&] { return !_entered || _exited; });
  }

  void hold() noexcept
  {
    std::unique_lock lock(_mutex);
    _entered = true;
    _cv.notify_all();
    _cv.wait_for(lock, std::chrono::seconds{15}, [&] { return _released; });
    _exited = true;
    _cv.notify_all();
  }

  [[nodiscard]] bool wait_entered(std::chrono::milliseconds timeout = std::chrono::seconds{5})
  {
    std::unique_lock lock(_mutex);
    return _cv.wait_for(lock, timeout, [&] { return _entered; });
  }

  void release() noexcept
  {
    std::lock_guard lock(_mutex);
    _released = true;
    _cv.notify_all();
  }

 private:
  std::mutex _mutex;
  std::condition_variable _cv;
  bool _entered{false};
  bool _released{false};
  bool _exited{false};
};

}  // namespace kvikio::test
