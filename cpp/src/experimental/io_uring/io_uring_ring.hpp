/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <liburing.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace kvikio::experimental::detail {

/// Test seam: fail ring setup with @p errc (0 restores real setup). Process-wide.
void set_ring_setup_failure_for_testing(int errc) noexcept;

/// RAII wrapper around one single-issuer `io_uring` instance owned by a reactor worker.
class IoUringRing {
 public:
  /// Actionable message for an io_uring_queue_init failure with errno @p errc.
  [[nodiscard]] static std::string init_error_hint(int errc);

  explicit IoUringRing(unsigned depth);
  ~IoUringRing() noexcept;

  IoUringRing(IoUringRing const&)            = delete;
  IoUringRing& operator=(IoUringRing const&) = delete;
  IoUringRing(IoUringRing&&)                 = delete;
  IoUringRing& operator=(IoUringRing&&)      = delete;

  [[nodiscard]] io_uring_sqe* get_sqe() noexcept { return io_uring_get_sqe(&_ring); }

  [[nodiscard]] unsigned peek(std::span<io_uring_cqe*> cqes) noexcept
  {
    return io_uring_peek_batch_cqe(&_ring, cqes.data(), static_cast<unsigned>(cqes.size()));
  }

  [[nodiscard]] unsigned cq_ready() const noexcept { return io_uring_cq_ready(&_ring); }

  void seen(io_uring_cqe* cqe) noexcept { io_uring_cqe_seen(&_ring, cqe); }

  /// Submit @p expected prepared SQEs and add the submitted count to @p inflight.
  void submit(std::size_t expected, std::size_t& inflight);

  [[nodiscard]] int cancel_all_sync() noexcept;

  /// Ensure a `POLLIN` poll SQE on @p wake_fd is armed (with @p wake_udata) and wait until at
  /// least one CQE is available. Returns 0 on completion/EINTR or errno.
  [[nodiscard]] int wait_cqe(int wake_fd, std::uint64_t wake_udata, bool& wake_armed) noexcept;

  /// Wait up to @p timeout for at least one CQE; returns 0 on completion/EINTR/ETIME or errno.
  [[nodiscard]] int wait_for(std::chrono::microseconds timeout) noexcept;

  /// Enter with to_submit=0 to run DEFER_TASKRUN taskwork and flush CQ overflow.
  [[nodiscard]] int run_deferred_taskwork() noexcept;

 private:
  io_uring _ring{};
};

}  // namespace kvikio::experimental::detail
