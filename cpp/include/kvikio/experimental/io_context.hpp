/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <variant>

#include <kvikio/experimental/detail/async.hpp>
#include <kvikio/experimental/io_types.hpp>
#include <kvikio/shim/utils.hpp>

/**
 * @file io_context.hpp
 * @brief Low-level asynchronous I/O API (`kvikio::experimental`).
 *
 * Asynchronous operations return lazy stdexec senders: calls validate parameters synchronously
 * and submit no work until the returned sender is connected and started. Destroying an unstarted
 * sender (or connected-but-unstarted operation state) has no side effects and never dereferences
 * borrowed descriptor arrays or data buffers.
 *
 * Descriptor borrowing (zero steady-state heap allocations): single-slice `read()` and `write()`
 * copy the slice struct by value; `batch_read()`, `write(span)`, and non-empty
 * `ReadSlice::host_chunks` borrow the caller's backing arrays without copying. If the returned
 * sender is started, callers must keep borrowed descriptor arrays alive at their original addresses
 * and unmodified from the call through terminal completion, and must keep the `IoContext`,
 * destination/source buffers, callback `user_data`, and CUDA streams alive until terminal
 * completion (value, error, or stopped). Each sender retains an internal reference to the opened
 * `IoObject` state, so callers do not need to keep their `IoObject` handle alive after the call.
 * Helper functions returning lazy senders over locally built slice arrays should own the backing
 * storage inside `stdexec::let_value` (or a caller-owned state struct).
 *
 * @warning Receiver completions (`set_value`, `set_error`, `set_stopped`) and any inline
 * downstream continuations (such as `| stdexec::then(...)`) execute directly on the transport's
 * reactor worker thread (except for immediate inline completions before enqueueing). Never block,
 * run heavy CPU work, destroy the `IoContext`, or synchronously wait on the same `IoContext` inside
 * a completion handler (which can deadlock); transition off the worker thread with
 * `stdexec::continues_on(...)` first.
 *
 * Validation and unsupported-operation errors throw synchronously before returning a sender
 * (`std::invalid_argument`, `std::system_error`, `NotImplementedError`); failures after `start()`
 * complete the sender via `set_error`. I/O senders observe the receiver's stop token and stop
 * scheduling remaining work when cancellation is requested, completing with `set_stopped` once
 * in-flight I/O has drained. Unstarted senders created before `close()` starts complete with
 * `set_stopped` if started afterwards. Callers needing eager submission can launch senders with
 * `stdexec::spawn_future` / `stdexec::spawn` and a `stdexec::counting_scope`.
 *
 * Current capability matrix (experimental):
 * - Implemented: local `io_uring` read-only `open()`, host `read()` / `batch_read()`,
 *   `ReadyChunkCallback`, priorities, `O_DIRECT` + page-cache fallback, `stop_token`, `close()`.
 * - Follow-up PRs (throw `NotImplementedError`): GPU `device_buffer` reads, `HostStagingOptions`
 *   staging pools, `reactor_groups`, writable `open()`, `write()`, `flush()`, `POSIX_LIBCURL`, and
 *   remote URI schemes (`s3://`, `https://`, ...).
 *
 * Experimental: names and signatures may change.
 */

namespace kvikio {
namespace KVIKIO_EXPORT experimental {

namespace detail {
class ObjectImpl;
class IoContextImpl;
struct IoContextAccess;
}  // namespace detail

/// Lazy sender of the byte count of a read or a write.
using BytesSender = detail::BasicSender<std::size_t,
                                        detail::BytesRequestDesc,
                                        detail::bytes_inline_op_size,
                                        &detail::AsyncOp::start_bytes>;
/// Lazy sender of the end of a `close()` drain or a `flush()`.
using DoneSender = detail::BasicSender<void, std::monostate, 0, &detail::AsyncOp::start_done>;

/**
 * @brief Handle to an object opened by an `IoContext`.
 *
 * Cheap to copy; all copies refer to the same open. Bound to the `IoContext` that opened it:
 * passing an `IoObject` to a different `IoContext` throws `std::invalid_argument` (metadata
 * queries such as `size()`, `identity()`, and `path()` remain valid even after the owning context
 * closes).
 */
class IoObject {
 public:
  /// Construct an empty handle.
  IoObject() noexcept = default;

  /**
   * @brief The known length in bytes: the length at open for a read-only object, and the largest
   * end of a completed write for a writable one.
   */
  [[nodiscard]] std::size_t size() const noexcept;

  /// Whether the object was opened for writing.
  [[nodiscard]] bool writable() const noexcept;

  /**
   * @brief Opaque binary identity token captured at open (may contain NUL bytes); empty if not
   * reusable across opens (writable, weak/missing ETag, or empty handle).
   *
   * Returned as `std::string_view` (rather than a byte span) so caching layers can hash and compare
   * tokens directly as `std::unordered_map` / `std::string` keys without copying; callers must use
   * `.size()` rather than C-string functions.
   *
   * For local read-only files, this is an open-time metadata snapshot (`device`, `inode`, `size`,
   * `ctime`): equal non-empty tokens authorize cache reuse across opens when the file is immutable
   * or atomically replaced, but reads do not re-validate against external in-place overwrites of
   * the same inode. Valid while this `IoObject` (or any copy) lives.
   */
  [[nodiscard]] std::string_view identity() const noexcept;

  /// The path as passed to `IoContext::open`; empty for a default-constructed `IoObject`. Valid
  /// while this `IoObject` (or any copy) lives.
  [[nodiscard]] std::string_view path() const noexcept;

  /// Whether this handle names an opened object.
  explicit operator bool() const noexcept { return _impl != nullptr; }

 private:
  friend class IoContext;
  friend class detail::IoContextImpl;
  IoObject(std::shared_ptr<detail::ObjectImpl const> impl, std::uint64_t owner_id) noexcept;

  std::shared_ptr<detail::ObjectImpl const> _impl;
  std::uint64_t _owner_id{0};
};

/**
 * @brief Context for the low-level asynchronous I/O API.
 *
 * Owns its transport resources (threads, rings, host staging). Thread-safe across concurrent calls;
 * serves any number of opened objects and multiple independent contexts may coexist.
 */
class IoContext {
 public:
  /**
   * @brief Select and start the transport.
   *
   * @param options Transport, reactor, staging, and scheduler configuration.
   * @throws std::invalid_argument for invalid options.
   * @throws std::system_error if the selected transport is unavailable (e.g. `EPERM`, `ENOSYS`, or
   * `ENOTSUP` when built without io_uring).
   * @throws NotImplementedError for options not yet implemented.
   */
  explicit IoContext(IoContextOptions options = {});

  /**
   * @brief Close the context and wait for all in-flight I/O and worker threads to drain.
   *
   * Must not be called from one of this context's own reactor worker threads (for example, inside
   * an inline completion or `ReadyChunkCallback`); to shut down from a callback, start `close()`
   * asynchronously and destroy the context on another thread (or after `stdexec::continues_on`).
   */
  ~IoContext();

  IoContext(IoContext const&)            = delete;
  IoContext& operator=(IoContext const&) = delete;
  IoContext(IoContext&&)                 = delete;
  IoContext& operator=(IoContext&&)      = delete;

  /// The transport the context selected.
  [[nodiscard]] TransportKind transport() const noexcept;

  /**
   * @brief Open a local path (optionally prefixed with `file:`).
   *
   * Synchronous because local opens are lightweight metadata calls; future remote transports will
   * also support zero-RTT opens when callers provide known metadata (size/ETag) via `OpenOptions`.
   * A read-only open requires an existing regular file and keeps reading it after a rename or
   * replacement of the path. The returned `IoObject` is bound to this `IoContext`.
   *
   * @param path Local file path or `file:` URI.
   * @param options Open mode and creation parameters.
   * @return Handle to the opened object, bound to this `IoContext`.
   * @throws std::system_error with the open's errno (`ENOENT`, `EACCES`, ...), or `EINVAL` for a
   * path that is not a regular file or has an invalid `file:` URI.
   * @throws NotImplementedError for writable opens or remote URI schemes (e.g. `s3://`,
   * `https://`).
   */
  [[nodiscard]] IoObject open(std::string_view path, OpenOptions const& options = {});

  /**
   * @brief Read one slice (host, device, or both) of `object`.
   *
   * Copies `slice` by value into the returned sender.
   *
   * @warning If `slice.host_chunks` is non-empty, its backing array is **borrowed without copying**
   * (cannot be guarded against temporaries at compile time because `ReadSlice` stores a
   * `std::span`). Keep that backing array alive at its original address and unmodified from this
   * call through terminal completion if the sender is started (unstarted senders never dereference
   * it). For per-chunk completion callbacks on scatter reads, use `batch_read()`.
   *
   * @warning Receiver completion runs inline on a reactor worker thread; use
   * `stdexec::continues_on()` before blocking, running heavy work, or touching this `IoContext`'s
   * lifecycle.
   *
   * Succeeds with `slice.range.size`: a read is complete or it fails. A range past the known length
   * throws `std::invalid_argument` (trim it to `size()` first); a file truncated after the open
   * fails the read with `EIO`. An empty range at or before the end succeeds with 0. If `close()`
   * starts before the returned sender starts, starting it completes with `set_stopped`.
   *
   * @param object Opened object handle bound to this `IoContext`.
   * @param slice Byte range and target buffer(s).
   * @param options Priority, scheduler, and CUDA options.
   * @return Lazy sender completing with `slice.range.size`.
   */
  [[nodiscard]] BytesSender read(IoObject const& object,
                                 ReadSlice const& slice,
                                 ReadOptions const& options = {});

  /**
   * @brief Read several exact ranges of `object` at once.
   *
   * Borrows `slices` and each slice's `host_chunks` backing array without copying: if started,
   * callers must keep them alive at their original addresses and unmodified from this call through
   * terminal completion, and must keep target buffers and `on_chunk_ready.user_data` valid until
   * completion (unstarted senders never dereference them). Passing a temporary owning container
   * (non-`borrowed_range` rvalue) is rejected at compile time; helper functions that build `slices`
   * locally should keep the container alive via `stdexec::let_value`, e.g.:
   * @code
   * auto sender = stdexec::just(std::move(slices)) | stdexec::let_value([&](auto const& s) {
   *   return ctx.batch_read(obj, s);
   * });
   * @endcode
   *
   * When `on_chunk_ready` is set, it is invoked inline on a worker thread with non-empty batches of
   * newly ready target chunks (possibly concurrently across up to two reactors for one batch).
   * Zero-byte slices never invoke `on_chunk_ready`. On error or cancellation, already-filled prefix
   * chunks may still have triggered callbacks. Terminal completion strictly happens-after all
   * `on_chunk_ready` calls, so `user_data` can be safely destroyed there.
   *
   * @warning Receiver completion runs inline on a reactor worker thread; use
   * `stdexec::continues_on()` before blocking, running heavy work, or destroying this `IoContext`.
   *
   * Any slice past the known length throws for the whole batch. An empty batch succeeds with 0 once
   * started. If `close()` starts before the returned sender starts, starting it completes with
   * `set_stopped`.
   *
   * @param object Opened object handle bound to this `IoContext`.
   * @param slices Ranges and targets to read (borrowed until completion).
   * @param options Priority, scheduler, and CUDA options.
   * @param on_chunk_ready Optional push callback notified as target chunks become ready.
   * @return Lazy sender completing with the total logical byte count.
   */
  [[nodiscard]] BytesSender batch_read(IoObject const& object,
                                       std::span<ReadSlice const> slices,
                                       ReadOptions const& options        = {},
                                       ReadyChunkCallback on_chunk_ready = {});

  /// Reject rvalue owning containers whose `ReadSlice` storage would dangle before completion.
  template <std::ranges::contiguous_range Range>
  requires(!std::ranges::borrowed_range<Range> &&
           std::same_as<std::remove_cv_t<std::ranges::range_value_t<Range>>, ReadSlice>) BytesSender
    batch_read(IoObject const&, Range&&, ReadOptions const& = {}, ReadyChunkCallback = {}) = delete;

  /**
   * @brief Write one slice to a writable `object`.
   *
   * Copies `slice` by value into the returned sender.
   *
   * @param object Writable object handle.
   * @param slice Byte range and source buffer.
   * @param options Priority, direct I/O, GDS, flush, and CUDA options.
   * @return Sender completing with the bytes written.
   */
  [[nodiscard]] BytesSender write(IoObject const& object,
                                  WriteSlice const& slice,
                                  WriteOptions const& options = {});

  /**
   * @brief Write `slices` (non-overlapping) to a writable `object`.
   *
   * Borrows `slices` without copying: if started, callers must keep its backing array alive at its
   * original address and unmodified from this call through terminal completion (unstarted senders
   * never dereference it). Passing a temporary owning container is rejected at compile time.
   *
   * @param object Writable object handle.
   * @param slices Non-overlapping ranges and source buffers (borrowed until completion).
   * @param options Priority, direct I/O, GDS, flush, and CUDA options.
   * @return Sender completing with the bytes written.
   */
  [[nodiscard]] BytesSender write(IoObject const& object,
                                  std::span<WriteSlice const> slices,
                                  WriteOptions const& options = {});

  /// Reject rvalue owning containers whose `WriteSlice` storage would dangle before completion.
  template <std::ranges::contiguous_range Range>
  requires(!std::ranges::borrowed_range<Range> &&
           std::same_as<std::remove_cv_t<std::ranges::range_value_t<Range>>, WriteSlice>)
    BytesSender write(IoObject const&, Range&&, WriteOptions const& = {}) = delete;

  /**
   * @brief Make every write completed before the call durable (`fdatasync`).
   *
   * @param object Writable object handle.
   * @return Sender completing once durability is established.
   */
  [[nodiscard]] DoneSender flush(IoObject const& object);

  /**
   * @brief Return a lazy sender that stops accepting requests, cancels work not yet started, and
   * completes once all in-flight I/O and worker threads have drained.
   *
   * Admission closes when the returned sender is started (not when `close()` is called); the close
   * drain is not cancellable via the receiver's `stop_token`. After close has started, `open`,
   * `read`, `batch_read`, `write`, and `flush` throw `std::logic_error` (note that
   * `NotImplementedError` also derives from `std::logic_error`), while calling `close()` again
   * remains idempotent and succeeds once drained. Unstarted I/O senders created before `close()`
   * started complete with `set_stopped` if started afterwards.
   *
   * @warning Receiver completion may run inline on the last exiting reactor worker thread; use
   * `stdexec::continues_on()` before destroying the `IoContext` or running blocking work.
   *
   * @return Lazy sender completing once all worker threads have drained and exited.
   */
  [[nodiscard]] DoneSender close();

 private:
  friend struct detail::IoContextAccess;
  std::unique_ptr<detail::IoContextImpl> _impl;
};

}  // namespace KVIKIO_EXPORT experimental
}  // namespace kvikio
