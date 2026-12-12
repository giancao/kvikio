/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <stdexec/execution.hpp>

#include <kvikio/experimental/io_context.hpp>

namespace kx = kvikio::experimental;

int main()
{
  auto const path = std::filesystem::temp_directory_path() / "kvikio_experimental_example.bin";
  struct TempFileGuard {
    std::filesystem::path const& file;
    ~TempFileGuard() noexcept
    {
      std::error_code ec;
      std::filesystem::remove(file, ec);
    }
  } const cleanup{path};

  std::string const content = "KvikIO experimental lazy stdexec IoContext example payload.";
  {
    std::ofstream out(path, std::ios::binary);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
  }

  kx::IoContext ctx;
  auto const obj = ctx.open(path.string());

  // 1. Single contiguous read using a lazy sender.
  std::string single_buf(obj.size(), '\0');
  auto const single =
    stdexec::sync_wait(ctx.read(obj, kx::ReadSlice{{0, single_buf.size()}, single_buf.data()}));
  std::cout << "Single read (" << std::get<0>(*single) << " B): " << single_buf << '\n';

  // 2. Helper pattern for batch_read: own borrowed slices in `stdexec::let_value` and transition
  //    off the reactor worker thread with `stdexec::continues_on` before doing heavy work.
  stdexec::run_loop compute_loop;
  std::jthread compute_thread([&] { compute_loop.run(); });
  // Declared after `compute_thread` so `finish()` runs before `~jthread()` joins even on throw.
  struct LoopGuard {
    stdexec::run_loop& loop;
    ~LoopGuard() noexcept { loop.finish(); }
  } const finish_loop{compute_loop};

  std::string part_a(16, '\0');
  std::string part_b(obj.size() - 16, '\0');
  std::vector<kx::ReadSlice> slices{
    kx::ReadSlice{{0, part_a.size()}, part_a.data()},
    kx::ReadSlice{{part_a.size(), part_b.size()}, part_b.data()},
  };

  auto batch_sender = stdexec::just(std::move(slices)) |
                      stdexec::let_value([&ctx, obj](std::vector<kx::ReadSlice> const& s) {
                        return ctx.batch_read(obj, s);
                      }) |
                      stdexec::continues_on(compute_loop.get_scheduler()) |
                      stdexec::then([&](std::size_t n) { return n; });

  auto const batch = stdexec::sync_wait(std::move(batch_sender));
  std::cout << "Batch read  (" << std::get<0>(*batch) << " B): " << part_a << part_b << '\n';

  stdexec::sync_wait(ctx.close());
  return 0;
}
