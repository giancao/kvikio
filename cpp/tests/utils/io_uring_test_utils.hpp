/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// White-box helpers that include KvikIO's internal io_uring headers (`cpp/src`).

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

#include <gtest/gtest.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <kvikio/experimental/io_context.hpp>

#include "experimental/io_context_impl.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"

namespace kvikio::test {

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif

/// Why io_uring cannot be used here, or nullopt when it can (cached per process).
[[nodiscard]] inline std::optional<std::string> io_uring_unusable_reason()
{
#ifndef KVIKIO_IO_URING_FOUND
  return std::string{"KvikIO was built without io_uring (KvikIO_IO_URING_SUPPORT=OFF)"};
#else
  auto const error = kvikio::experimental::detail::probe_io_uring();
  if (error == 0) return std::nullopt;
  return "io_uring_setup is not allowed here (" + std::generic_category().message(error) +
         "): a seccomp profile or kernel.io_uring_disabled forbids it";
#endif
}

#define KVIKIO_SKIP_WITHOUT_IO_URING()                                            \
  do {                                                                            \
    if (auto const reason = ::kvikio::test::io_uring_unusable_reason(); reason) { \
      GTEST_SKIP() << *reason;                                                    \
    }                                                                             \
  } while (0)

/// Install a seccomp filter rejecting io_uring_setup with @p errno_value (or SIGSYS if @p kill).
[[nodiscard]] inline bool deny_io_uring_setup(int errno_value = EPERM, bool kill = false)
{
  std::array<sock_filter, 4> filter{{
    BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_io_uring_setup, 0, 1),
    BPF_STMT(BPF_RET | BPF_K,
             kill ? SECCOMP_RET_KILL_PROCESS
                  : SECCOMP_RET_ERRNO | (static_cast<unsigned>(errno_value) & SECCOMP_RET_DATA)),
    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
  }};
  sock_fprog prog{static_cast<unsigned short>(filter.size()), filter.data()};
  return ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
         ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) == 0;
}

[[nodiscard]] inline kvikio::experimental::detail::IoUringTransport& io_uring_of(
  kvikio::experimental::IoContext& context)
{
  auto* transport = kvikio::experimental::detail::IoContextAccess::impl(context).get_transport();
  auto* io_uring  = dynamic_cast<kvikio::experimental::detail::IoUringTransport*>(transport);
  if (io_uring == nullptr) throw std::logic_error("not an io_uring context");
  return *io_uring;
}

template <class Gauge>
[[nodiscard]] std::uint64_t sum_gauges(kvikio::experimental::IoContext& context, Gauge gauge)
{
  std::uint64_t total = 0;
  for (auto const& reactor : io_uring_of(context).reactors()) {
    total += gauge(reactor->take_gauges());
  }
  return total;
}

}  // namespace kvikio::test
