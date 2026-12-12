/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sys/types.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <cuda.h>

#include <stdexec/execution.hpp>

#include <kvikio/observation.hpp>
#include <kvikio/shim/utils.hpp>

/**
 * @file io_types.hpp
 * @brief Vocabulary of the low-level asynchronous I/O API (`kvikio::experimental`).
 *
 * The full read/write/device/transport vocabulary is declared here so the API shape can be
 * reviewed holistically while implementations land across follow-up PRs.
 *
 * Current implementation status:
 * - Implemented: local `io_uring` read-only `open()` (paths and `file:` URIs), contiguous and
 *   scatter host `read()` / `batch_read()` with `ReadyChunkCallback`, priorities (`HIGH` / `LOW`),
 *   `O_DIRECT` with page-cache fallback, `stop_token` cancellation, and `close()`.
 * - Declared for follow-up PRs (throw `NotImplementedError` synchronously): `device_buffer` reads,
 *   non-zero `HostStagingOptions` (`budget_bytes`, `blocks`, `blocks_owner`), `reactor_groups`,
 *   writable `open()`, `write()`, `flush()`, `TransportPolicy::POSIX_LIBCURL`, and remote URI
 *   schemes (`s3://`, `https://`, ...).
 */

namespace kvikio {
namespace KVIKIO_EXPORT experimental {

using kvikio::MemoryKind;

/**
 * @brief The operation is part of the API but not implemented yet.
 *
 * Thrown synchronously before any I/O starts. Derives from `std::logic_error`; callers that
 * distinguish unimplemented operations from contract misuse (such as calls on a closed
 * `IoContext`) should catch `NotImplementedError` before `std::logic_error`.
 */
class NotImplementedError : public std::logic_error {
 public:
  using std::logic_error::logic_error;
};

/**
 * @brief How an `IoContext` chooses its transport family when it is created.
 */
enum class TransportPolicy : std::uint8_t {
  PREFER_IO_URING,  ///< io_uring; POSIX and libcurl when io_uring is not usable (default)
  IO_URING,         ///< io_uring only; fails when io_uring is not usable
  POSIX_LIBCURL,    ///< POSIX and libcurl; never probes io_uring
};

/**
 * @brief Concrete transport family active in an `IoContext`.
 */
enum class TransportKind : std::uint8_t {
  IO_URING,       ///< io_uring transport
  POSIX_LIBCURL,  ///< POSIX and libcurl transport
};

/**
 * @brief Queue priority for a request (`AUTO` maps to `HIGH`).
 */
enum class IoPriority : std::uint8_t {
  AUTO,  ///< default priority (resolved to `HIGH`)
  HIGH,  ///< demand I/O; preempts low-priority work at slice boundaries
  LOW,   ///< background work (e.g. prefetch)
};

/**
 * @brief How a write accesses the file: through the page cache or with direct I/O.
 */
enum class DirectIoPolicy : std::uint8_t {
  AUTO,      ///< the transport's configuration
  BUFFERED,  ///< page cache only
  PREFER,    ///< direct I/O where possible, the page cache for the rest
  REQUIRE,   ///< every byte by direct I/O; refused before the file is modified otherwise
};

/**
 * @brief Whether a device transfer may be staged through host memory.
 */
enum class GdsPolicy : std::uint8_t {
  AUTO,     ///< the transport decides
  PREFER,   ///< GPUDirect Storage when possible
  REQUIRE,  ///< no host staging at all; refused before any byte moves otherwise
};

/**
 * @brief How `IoContext::open` opens a local file for writing.
 */
enum class WriteMode : std::uint8_t {
  CREATE_OR_TRUNCATE,  ///< create if missing, truncate to zero bytes otherwise
  CREATE_OR_OPEN,      ///< create if missing, keep the content otherwise
  OPEN_EXISTING,       ///< fail with `ENOENT` if missing, keep the content otherwise
  CREATE_NEW,          ///< fail with `EEXIST` if present
};

/**
 * @brief Configuration of the local io_uring transport of an `IoContext`.
 *
 * `slices_per_pass`, `low_service_interval`, and `write_split_bytes` are transitional experimental
 * scheduling knobs that may be internalized once reactor scheduling is simplified.
 */
struct IoUringOptions {
  /// Number of io_uring reactors (one ring and worker thread each) when `reactor_groups` is empty.
  /// A single request fans out to at most two reactors (bounding cross-reactor fan-in overhead)
  /// while concurrent requests spread across all reactors.
  std::size_t num_reactors{4};
  /// Max physical operations submitted per request per reactor pass (0 = unlimited).
  std::size_t slices_per_pass{4};
  /// High-priority passes before serving one waiting low-priority request (0 = strict priority).
  std::size_t low_service_interval{4};
  /// Use `O_DIRECT` when a transfer satisfies the file's alignment; fall back to page cache.
  bool use_direct_io{true};
  /// Max bytes per split write range (0 = no split).
  std::size_t write_split_bytes{std::size_t{32} << 20};
};

/**
 * @brief Pinned host memory a transport stages device transfers through.
 *
 * Defaults to a host-only context (`budget_bytes == 0` and no `blocks`), avoiding CUDA driver
 * calls or pinned memory allocation on host-only or GPU-less machines. To enable device transfers,
 * either supply `blocks` (page-locked, portable, 4 KiB aligned, `block_bytes` each, valid while
 * `blocks_owner` lives), or set a non-zero `budget_bytes` per reactor (allocated in `block_bytes`
 * blocks).
 */
struct HostStagingOptions {
  std::size_t budget_bytes{0};                    ///< bytes allocated per reactor (0 = host-only)
  std::size_t block_bytes{std::size_t{1} << 20};  ///< staging block size (non-zero 4 KiB multiple)
  std::vector<void*> blocks{};                    ///< caller-supplied pinned blocks (optional)
  std::shared_ptr<void const> blocks_owner{};     ///< keeps `blocks` alive while the context lives
};

/**
 * @brief Reactors dedicated to one GPU.
 */
struct ReactorGroup {
  int device_id{-1};                 ///< target GPU ordinal
  std::vector<int> cpus{};           ///< CPUs the workers are pinned to (within inherited affinity)
  std::size_t num_read_reactors{1};  ///< read reactors started for this GPU
  std::size_t num_write_reactors{0};  ///< write reactors started for this GPU
  /// Per-group host staging override; inherits `IoContextOptions::host_staging` when unset.
  std::optional<HostStagingOptions> host_staging{};
};

/**
 * @brief Options of an `IoContext`, fixed for its lifetime.
 */
struct IoContextOptions {
  TransportPolicy transport{TransportPolicy::PREFER_IO_URING};  ///< transport selection policy
  IoUringOptions io_uring{};                                    ///< local io_uring settings
  HostStagingOptions host_staging{};                            ///< default host staging settings
  /// Reactors per GPU; empty: `io_uring.num_reactors` reactors shared by all I/O.
  std::vector<ReactorGroup> reactor_groups{};
  /// Where blocking I/O runs; KvikIO's default I/O scheduler when unset.
  std::optional<stdexec::task_scheduler> scheduler{};
};

/**
 * @brief Options of `IoContext::open`.
 */
struct OpenOptions {
  /// Open for reading and writing with this mode; read-only when unset.
  std::optional<WriteMode> write_mode{};
  ::mode_t permissions{0644};  ///< mode of a newly created file
  /// Best-effort preallocation in bytes for a writable local file; never changes `size()`.
  std::size_t size_hint_bytes{0};
};

/**
 * @brief A range of bytes of an opened object, relative to its start.
 */
struct ByteRange {
  std::size_t offset{0};  ///< starting byte offset from the beginning of the object
  std::size_t size{0};    ///< length in bytes

  /// One past the last byte, or `SIZE_MAX` when that does not fit.
  [[nodiscard]] constexpr std::size_t end() const noexcept
  {
    return size > std::numeric_limits<std::size_t>::max() - offset
             ? std::numeric_limits<std::size_t>::max()
             : offset + size;
  }

  /// Whether the range spans zero bytes.
  [[nodiscard]] constexpr bool empty() const noexcept { return size == 0; }

  friend constexpr bool operator==(ByteRange const&, ByteRange const&) noexcept = default;
};

/**
 * @brief One piece of a scatter host target.
 *
 * `range` is an absolute range of the object; `id` is the caller's identifier, handed back in
 * `ReadyChunk` (for example a cache chunk).
 */
struct HostChunk {
  ByteRange range;      ///< absolute object range filled into `data`
  void* data{nullptr};  ///< destination host buffer of `range.size` bytes
  std::uint64_t id{0};  ///< caller-defined identifier echoed in `ReadyChunk`
};

/**
 * @brief A target chunk of a `batch_read` that holds its bytes.
 */
struct ReadyChunk {
  std::size_t slice_index{0};                ///< index of the slice in the submitted batch
  std::uint64_t id{0};                       ///< chunk id, or slice id for a whole-slice target
  ByteRange range;                           ///< object bytes held in `data`
  MemoryKind memory_kind{MemoryKind::HOST};  ///< memory space of `data`
  void* data{nullptr};                       ///< destination buffer holding `range.size` bytes
};

/**
 * @brief Push callback invoked on a transport worker thread when one or more target chunks of
 * `batch_read` hold their bytes.
 *
 * Uses a plain function pointer plus opaque `void*` so callbacks cross the pImpl library boundary
 * with zero heap allocation and no template instantiation in the transport.
 *
 * Contract:
 * - Must be lightweight, non-blocking, `noexcept`, and must not destroy the `IoContext` or
 *   synchronously wait on work submitted to the same `IoContext`.
 * - May be called concurrently from multiple worker threads for different chunks of the same batch.
 * - Zero-byte slices never invoke `on_chunk_ready`.
 * - On error or cancellation, already-filled prefix chunks may still have triggered callbacks
 *   (and their buffers hold valid bytes).
 * - Terminal sender completion (`set_value`, `set_error`, `set_stopped`) strictly happens-after
 *   every `on_chunk_ready` invocation, so `user_data` may be destroyed safely in the terminal
 *   completion handler.
 */
struct ReadyChunkCallback {
  /// Callback function invoked with a non-empty batch of ready chunks and `user_data`.
  void (*invoke)(std::span<ReadyChunk const>, void*) noexcept {nullptr};
  /// Opaque caller pointer forwarded verbatim as the second argument of `invoke`.
  void* user_data{nullptr};

  /// Whether a callback function is set.
  [[nodiscard]] explicit operator bool() const noexcept { return invoke != nullptr; }

  /// Invoke the callback (requires `*this` to be non-empty).
  void operator()(std::span<ReadyChunk const> chunks) const noexcept { invoke(chunks, user_data); }
};

/**
 * @brief One exact range of a `read` or `batch_read` and where its bytes go.
 *
 * A slice has a host target, a device target, or both. The host target is either one contiguous
 * buffer of `range.size` bytes (`host_buffer`), or scatter chunks (`host_chunks`) that, in
 * ascending order and without gaps, cover `range` exactly. A range filled into a host and a device
 * target counts its bytes once.
 *
 * @warning `host_chunks` is a non-owning view borrowed without copying by both `read()` and
 * `batch_read()`. When non-empty, its backing array must stay alive at its original address and
 * unmodified from the call through terminal completion if the returned sender is started.
 */
struct ReadSlice {
  ByteRange range;                           ///< absolute object range to read
  void* host_buffer{nullptr};                ///< contiguous host target
  std::span<HostChunk const> host_chunks{};  ///< scatter host target
  void* device_buffer{nullptr};              ///< device target
  std::uint64_t id{0};  ///< `ReadyChunk::id` for contiguous host and device targets in `batch_read`
};

/**
 * @brief Options of `IoContext::read` and `IoContext::batch_read`.
 */
struct ReadOptions {
  IoPriority priority{IoPriority::AUTO};  ///< request queue priority
  /// Scheduler for blocking I/O (defaults to the context's scheduler; unused by non-blocking
  /// transports).
  std::optional<stdexec::task_scheduler> scheduler{};
  /// CUDA stream for device transfers (null = legacy default stream; ignored for host-only I/O).
  CUstream stream{nullptr};
  /// Target GPU device ID (-1 resolves from the device pointer; ignored for host-only I/O).
  int device_id{-1};
};

/**
 * @brief One range of a `write` and the bytes to write there.
 *
 * `data` points to `range.size` bytes in `memory_kind` memory and must stay valid and unmodified
 * until the write completes.
 */
struct WriteSlice {
  ByteRange range;                           ///< absolute object range to write
  void const* data{nullptr};                 ///< source buffer of `range.size` bytes
  MemoryKind memory_kind{MemoryKind::HOST};  ///< memory space of `data`
};

/**
 * @brief Options of `IoContext::write`.
 */
struct WriteOptions {
  IoPriority priority{IoPriority::AUTO};  ///< request queue priority
  /// Scheduler override for blocking transports (inherits context scheduler when unset).
  std::optional<stdexec::task_scheduler> scheduler{};
  DirectIoPolicy direct_io{DirectIoPolicy::AUTO};  ///< direct I/O vs page-cache policy
  GdsPolicy gds{GdsPolicy::AUTO};                  ///< GPUDirect Storage policy
  /// Follow the write with one `fdatasync` before reporting success.
  bool flush{false};
  /// CUDA stream for device transfers (null = legacy default stream; ignored for host-only I/O).
  CUstream stream{nullptr};
  /// Source GPU device ID (-1 resolves from the device pointer; ignored for host-only I/O).
  int device_id{-1};
};

}  // namespace KVIKIO_EXPORT experimental
}  // namespace kvikio
