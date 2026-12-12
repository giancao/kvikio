/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <poll.h>

#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <system_error>

#include "experimental/io_uring/io_uring_ring.hpp"

namespace kvikio::experimental::detail {

namespace {

std::atomic<int> ring_setup_failure{0};

}  // namespace

void set_ring_setup_failure_for_testing(int errc) noexcept
{
  ring_setup_failure.store(errc, std::memory_order_relaxed);
}

std::string IoUringRing::init_error_hint(int errc)
{
  std::string hint = "io_uring reactor: io_uring_queue_init failed";
  switch (errc) {
    case EPERM:
    case EACCES:
      hint +=
        ". io_uring is likely blocked: a seccomp profile denies it (Docker >= 25's default "
        "profile and containerd's RuntimeDefault profile, which Kubernetes uses with "
        "seccompProfile RuntimeDefault, do) or the kernel.io_uring_disabled sysctl forbids it. "
        "Allow the io_uring_setup, io_uring_enter and io_uring_register syscalls in the "
        "container's seccomp profile (e.g. docker run --security-opt seccomp=<profile.json>), "
        "or set kernel.io_uring_disabled=0 on the host.";
      break;
    case ENOSYS:
      hint +=
        ". The kernel does not provide io_uring (pre-5.1 kernel, CONFIG_IO_URING disabled, or a "
        "sandbox such as gVisor), or a seccomp profile rejects it with ENOSYS. Run on a kernel "
        "with io_uring, or allow the io_uring_setup, io_uring_enter and io_uring_register "
        "syscalls in the seccomp profile.";
      break;
    case ENOMEM:
      hint +=
        ". The kernel could not allocate the ring. On kernels before 5.12 rings count against "
        "RLIMIT_MEMLOCK, so a low locked-memory limit is a common cause; raise it, e.g. ulimit "
        "-l unlimited or docker run --ulimit memlock=-1.";
      break;
    default: hint += "."; break;
  }
  return hint;
}

IoUringRing::IoUringRing(unsigned depth)
{
  if (auto const injected = ring_setup_failure.load(std::memory_order_relaxed); injected != 0) {
    throw std::system_error(std::error_code{injected, std::generic_category()},
                            init_error_hint(injected));
  }
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_COOP_TASKRUN) && \
  defined(IORING_SETUP_DEFER_TASKRUN)
  io_uring_params params{};
  params.flags =
    IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN | IORING_SETUP_DEFER_TASKRUN;
  if (auto const rc = io_uring_queue_init_params(depth, &_ring, &params); rc == 0) { return; }
  _ring = {};
#endif

  auto const rc = io_uring_queue_init(depth, &_ring, 0);
  if (rc < 0) {
    throw std::system_error(std::error_code{-rc, std::generic_category()}, init_error_hint(-rc));
  }
}

IoUringRing::~IoUringRing() noexcept { io_uring_queue_exit(&_ring); }

void IoUringRing::submit(std::size_t expected, std::size_t& inflight)
{
  std::size_t submitted = 0;
  while (submitted < expected) {
    auto const rc = io_uring_submit(&_ring);
    if (rc == -EINTR) continue;
    if (rc <= 0) {
      auto const error = rc < 0 ? -rc : EIO;
      throw std::system_error(std::error_code{error, std::generic_category()},
                              "io_uring reactor: io_uring_submit");
    }
    submitted += static_cast<std::size_t>(rc);
    inflight += static_cast<std::size_t>(rc);
  }
}

int IoUringRing::cancel_all_sync() noexcept
{
  io_uring_sync_cancel_reg cancel{};
  cancel.fd              = -1;
  cancel.flags           = IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL;
  cancel.timeout.tv_sec  = -1;
  cancel.timeout.tv_nsec = -1;
  return io_uring_register_sync_cancel(&_ring, &cancel);
}

int IoUringRing::wait_cqe(int wake_fd, std::uint64_t wake_udata, bool& wake_armed) noexcept
{
  if (!wake_armed) {
    auto* sqe = io_uring_get_sqe(&_ring);
    if (sqe == nullptr) {
      // Defensive: ring depth (2 * default_num_slots) always leaves SQEs free after submit, but
      // never enter an unbounded wait with `wake_armed == false`.
      assert(false && "io_uring SQ unexpectedly full when arming wake poll");
      return EBUSY;
    }
    io_uring_prep_poll_add(sqe, wake_fd, POLLIN);
    io_uring_sqe_set_data64(sqe, wake_udata);
    wake_armed = true;
  }
  for (;;) {
    auto const rc = io_uring_submit_and_wait(&_ring, 1);
    if (rc >= 0) return 0;
    if (rc == -EINTR) {
      // Ensure a newly armed wake SQE is submitted before returning so it cannot leak into a
      // subsequent `submit(expected, inflight)` call and skew `_inflight`.
      if (io_uring_sq_ready(&_ring) != 0) continue;
      return 0;
    }
    return -rc;
  }
}

int IoUringRing::wait_for(std::chrono::microseconds timeout) noexcept
{
  io_uring_cqe* cqe = nullptr;
  auto const secs   = std::chrono::duration_cast<std::chrono::seconds>(timeout);
  auto const nsec   = std::chrono::duration_cast<std::chrono::nanoseconds>(timeout - secs);
  __kernel_timespec ts{};
  ts.tv_sec     = secs.count();
  ts.tv_nsec    = nsec.count();
  auto const rc = io_uring_wait_cqe_timeout(&_ring, &cqe, &ts);
  return rc < 0 && rc != -EINTR && rc != -ETIME ? -rc : 0;
}

int IoUringRing::run_deferred_taskwork() noexcept
{
  auto const rc = io_uring_get_events(&_ring);
  return rc < 0 && rc != -EINTR ? -rc : 0;
}

}  // namespace kvikio::experimental::detail
