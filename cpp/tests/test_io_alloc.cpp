/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Heap allocations of the low-level I/O API's lazy senders and io_uring reactor hot path.
// Global operator new is replaced to count allocations across every thread while counting is on.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <stdexec/execution.hpp>

#include <kvikio/experimental/io_context.hpp>

#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/local_file.hpp"
#include "utils/io_test_utils.hpp"
#include "utils/io_uring_test_utils.hpp"

namespace {
std::atomic<bool> counting{false};
std::atomic<std::size_t> allocations{0};

void* counted(std::size_t size, std::size_t alignment = 0)
{
  if (counting.load(std::memory_order_relaxed)) {
    allocations.fetch_add(1, std::memory_order_relaxed);
  }
  if (size == 0) size = 1;
  void* ptr = alignment > alignof(std::max_align_t)
                ? std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment)
                : std::malloc(size);
  if (ptr == nullptr) throw std::bad_alloc{};
  return ptr;
}
}  // namespace

void* operator new(std::size_t size) { return counted(size); }
void* operator new[](std::size_t size) { return counted(size); }
void* operator new(std::size_t size, std::align_val_t align)
{
  return counted(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align)
{
  return counted(size, static_cast<std::size_t>(align));
}
void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return counted(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return counted(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new(std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  try {
    return counted(size, static_cast<std::size_t>(align));
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  try {
    return counted(size, static_cast<std::size_t>(align));
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::nothrow_t const&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::nothrow_t const&) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t, std::nothrow_t const&) noexcept
{
  std::free(ptr);
}
void operator delete[](void* ptr, std::align_val_t, std::nothrow_t const&) noexcept
{
  std::free(ptr);
}

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

namespace {

/// A receiver that allocates nothing: it flags its completion.
struct FlagReceiver {
  using receiver_concept = stdexec::receiver_t;
  std::atomic<int>* done;
  std::size_t* bytes{nullptr};
  void set_value(std::size_t n) && noexcept
  {
    if (bytes != nullptr) *bytes = n;
    done->store(1, std::memory_order_release);
  }
  void set_error(std::exception_ptr) && noexcept { done->store(2, std::memory_order_release); }
  void set_stopped() && noexcept { done->store(3, std::memory_order_release); }
};

/// A stoppable receiver that allocates nothing and exposes an `inplace_stop_token`.
struct StoppableFlagReceiver : FlagReceiver {
  stdexec::inplace_stop_token token;

  StoppableFlagReceiver(std::atomic<int>* flag,
                        stdexec::inplace_stop_token stop_token,
                        std::size_t* out_bytes = nullptr) noexcept
    : FlagReceiver{flag, out_bytes}, token{stop_token}
  {
  }

  struct Env {
    stdexec::inplace_stop_token stop_token;
    [[nodiscard]] stdexec::inplace_stop_token query(stdexec::get_stop_token_t) const noexcept
    {
      return stop_token;
    }
  };
  [[nodiscard]] Env get_env() const noexcept { return Env{token}; }
};

void wait_flag(std::atomic<int> const& flag)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
  while (flag.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
}

class IoAllocTest : public ::testing::Test {
 protected:
  void SetUp() override { KVIKIO_SKIP_WITHOUT_IO_URING(); }
};

}  // namespace

TEST_F(IoAllocTest, single_read_and_64_slice_scatter_batch_read_perform_zero_heap_allocations)
{
  constexpr std::size_t num_slices       = 64;
  constexpr std::size_t chunks_per_slice = 4;
  constexpr std::size_t chunk_bytes      = 4096;
  constexpr std::size_t slice_bytes      = chunks_per_slice * chunk_bytes;
  constexpr std::size_t total_bytes      = num_slices * slice_bytes;

  kvikio::test::PatternFile const file{total_bytes};
  kvikio::test::AlignedBuffer single_buf{4096};
  kvikio::test::AlignedBuffer batch_buf{total_bytes};

  std::vector<kx::HostChunk> chunks;
  chunks.reserve(num_slices * chunks_per_slice);
  std::vector<kx::ReadSlice> slices;
  slices.reserve(num_slices);
  for (std::size_t s = 0; s < num_slices; ++s) {
    auto const first = chunks.size();
    for (std::size_t c = 0; c < chunks_per_slice; ++c) {
      auto const id     = s * chunks_per_slice + c;
      auto const offset = id * chunk_bytes;
      chunks.push_back(kx::HostChunk{{offset, chunk_bytes}, batch_buf.data() + offset, id});
    }
    slices.push_back(
      kx::ReadSlice{{s * slice_bytes, slice_bytes},
                    nullptr,
                    std::span<kx::HostChunk const>{chunks.data() + first, chunks_per_slice}});
  }

  kx::IoContext context;
  auto const object = context.open(file.path());

  // 0. Cold start on a brand-new thread (zero warmup): first HIGH and first LOW read allocate 0.
  {
    std::atomic<bool> thread_ready{false};
    std::atomic<bool> go{false};
    std::atomic<bool> thread_done{false};
    int high_status      = 0;
    int low_status       = 0;
    std::size_t high_got = 0;
    std::size_t low_got  = 0;

    std::thread cold_thread([&] {
      thread_ready.store(true, std::memory_order_release);
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (auto const priority : {kx::IoPriority::HIGH, kx::IoPriority::LOW}) {
        kx::ReadOptions opts;
        opts.priority = priority;
        std::atomic<int> done{0};
        std::size_t got = 0;
        auto op = stdexec::connect(context.read(object, {{0, 4096}, single_buf.data()}, opts),
                                   FlagReceiver{&done, &got});
        stdexec::start(op);
        wait_flag(done);
        if (priority == kx::IoPriority::HIGH) {
          high_status = done.load(std::memory_order_acquire);
          high_got    = got;
        } else {
          low_status = done.load(std::memory_order_acquire);
          low_got    = got;
        }
      }
      thread_done.store(true, std::memory_order_release);
    });

    while (!thread_ready.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    allocations = 0;
    counting    = true;
    go.store(true, std::memory_order_release);
    while (!thread_done.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    counting = false;
    cold_thread.join();

    EXPECT_EQ(high_status, 1);
    EXPECT_EQ(high_got, 4096);
    EXPECT_EQ(low_status, 1);
    EXPECT_EQ(low_got, 4096);
    EXPECT_EQ(allocations.load(), 0);
  }

  // 1. Empty read: call, connect, start, and completion allocate nothing.
  {
    std::atomic<int> done{0};
    allocations = 0;
    counting    = true;
    {
      auto op = stdexec::connect(context.read(object, {{0, 0}, nullptr}), FlagReceiver{&done});
      stdexec::start(op);
    }
    counting = false;
    EXPECT_EQ(done.load(), 1);
    EXPECT_EQ(allocations.load(), 0);
  }

  // 2. Pre-stopped stoppable receiver: call, connect, start, stop callback, and completion
  //    allocate nothing.
  {
    stdexec::inplace_stop_source stop_source;
    stop_source.request_stop();
    std::atomic<int> done{0};
    allocations = 0;
    counting    = true;
    {
      auto op = stdexec::connect(context.read(object, {{4096, 4096}, single_buf.data()}),
                                 StoppableFlagReceiver{&done, stop_source.get_token()});
      stdexec::start(op);
    }
    counting = false;
    EXPECT_EQ(done.load(), 3);
    EXPECT_EQ(allocations.load(), 0);
  }

  // 3. Single-slice contiguous read (unstoppable and stoppable): 0 heap allocations end-to-end.
  constexpr std::size_t num_reads = 16;
  auto measure_single             = [&](bool with_stop_token) {
    allocations = 0;
    counting    = true;
    for (std::size_t i = 0; i < num_reads; ++i) {
      std::atomic<int> done{0};
      std::size_t got = 0;
      if (with_stop_token) {
        stdexec::inplace_stop_source stop_source;
        auto op = stdexec::connect(context.read(object, {{8192, 4096}, single_buf.data()}),
                                   StoppableFlagReceiver{&done, stop_source.get_token(), &got});
        stdexec::start(op);
        wait_flag(done);
      } else {
        auto op = stdexec::connect(context.read(object, {{8192, 4096}, single_buf.data()}),
                                   FlagReceiver{&done, &got});
        stdexec::start(op);
        wait_flag(done);
      }
      EXPECT_EQ(done.load(), 1);
      EXPECT_EQ(got, 4096);
    }
    counting = false;
    return allocations.load();
  };
  auto const unstoppable_allocs = measure_single(false);
  auto const stoppable_allocs   = measure_single(true);
  ::testing::Test::RecordProperty("allocations_per_read",
                                  static_cast<int>(unstoppable_allocs / num_reads));
  EXPECT_EQ(unstoppable_allocs, 0);
  EXPECT_EQ(stoppable_allocs, 0);

  // 4. 64-slice scatter batch_read with ReadyChunkCallback: 0 heap allocations end-to-end.
  {
    std::atomic<std::size_t> ready_chunks{0};
    auto const on_ready =
      kx::ReadyChunkCallback{[](std::span<kx::ReadyChunk const> batch, void* user) noexcept {
                               static_cast<std::atomic<std::size_t>*>(user)->fetch_add(
                                 batch.size(), std::memory_order_relaxed);
                             },
                             &ready_chunks};

    std::atomic<int> done{0};
    std::size_t got = 0;
    stdexec::inplace_stop_source stop_source;
    allocations = 0;
    counting    = true;
    {
      auto op = stdexec::connect(context.batch_read(object, slices, {}, on_ready),
                                 StoppableFlagReceiver{&done, stop_source.get_token(), &got});
      stdexec::start(op);
      wait_flag(done);
    }
    counting = false;

    EXPECT_EQ(done.load(), 1);
    EXPECT_EQ(got, total_bytes);
    EXPECT_EQ(ready_chunks.load(), num_slices * chunks_per_slice);
    EXPECT_EQ(allocations.load(), 0);
    EXPECT_TRUE(kvikio::test::holds_pattern(batch_buf.data(), 0, total_bytes));
  }
}

TEST_F(IoAllocTest, short_read_resumption_performs_zero_heap_allocations)
{
  constexpr std::size_t total = 32 * 1024;
  kvikio::test::PatternFile const file{total};
  kvikio::test::AlignedBuffer buffer{total};
  auto const object = kd::LocalFile::open_read(file.path(), true);

  kd::IoUringReactor reactor{kd::ReactorConfig{true, 4, 4, /*submission_cap=*/3000},
                             "alloc-short-read"};
  reactor.start();

  struct DirectRequest final : kd::RequestCore {
    std::atomic<int> done{0};
    void reset(std::size_t bytes) noexcept
    {
      done.store(0, std::memory_order_relaxed);
      reset_core(bytes, 1);
    }
    void resolved(std::exception_ptr error, bool stopped) noexcept override
    {
      done.store(stopped ? 3 : (error != nullptr ? 2 : 1), std::memory_order_release);
    }
  };

  kx::ReadSlice const slice{{0, total}, buffer.data()};
  DirectRequest req;
  kd::RequestNode node;

  allocations = 0;
  counting    = true;
  for (int i = 0; i < 4; ++i) {
    req.reset(total);
    node.init(req, *object, nullptr, &slice, 0, 1, total, 1, kx::IoPriority::HIGH);
    reactor.enqueue(&node);
    wait_flag(req.done);
    ASSERT_EQ(req.done.load(), 1);
  }
  counting = false;

  EXPECT_EQ(allocations.load(), 0);
  EXPECT_TRUE(kvikio::test::holds_pattern(buffer.data(), 0, total));
  reactor.shutdown();
}
