/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Tests for kvikio::experimental::IoContext on the local io_uring transport (host reads).
// Tests requiring io_uring skip when unavailable; seccomp refusal tests run in a child process.

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

// GCC 15 at -O1 (e.g. TSan) emits a false-positive -Wmaybe-uninitialized inside stdexec v0.11.0's
// `__var::__variant::__destroy` when instantiating `stdexec::spawn_future`.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <stdexec/execution.hpp>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <kvikio/experimental/io_context.hpp>

#include "utils/child_process.hpp"
#include "utils/io_test_utils.hpp"
#include "utils/io_uring_test_utils.hpp"
#include "utils/utils.hpp"

namespace kx = kvikio::experimental;
using kvikio::test::AlignedBuffer;
using kvikio::test::holds_pattern;
using kvikio::test::pattern_byte;
using kvikio::test::PatternFile;

namespace {

class IoContextTest : public ::testing::Test {
 protected:
  void SetUp() override { KVIKIO_SKIP_WITHOUT_IO_URING(); }
};

/// Wait until @p predicate holds, up to @p timeout.
template <class Predicate>
bool eventually(Predicate predicate, std::chrono::milliseconds timeout = std::chrono::seconds{10})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return true;
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// Single reads

TEST_F(IoContextTest, read_is_lazy_and_submits_only_when_started)
{
  PatternFile const file{(1 << 20) + 7};
  kx::IoContext context;
  auto const object = context.open(file.path());
  AlignedBuffer buffer{100'000, 0xEE};

  auto sender = context.read(object, {{4099, 100'000}, buffer.data()});
  // Lazy sender: creating it does not submit I/O or touch the destination buffer.
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  EXPECT_TRUE(buffer.all(0xEE));
  EXPECT_EQ(kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }), 0);

  auto const result = kvikio::test::wait_for(std::move(sender));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, 100'000);
  EXPECT_TRUE(holds_pattern(buffer.data(), 4099, 100'000));
  EXPECT_TRUE(eventually([&] {
    return kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }) == 1;
  }));
}

TEST_F(IoContextTest, read_past_the_known_length_throws_and_touches_nothing)
{
  PatternFile const file{8};
  kx::IoContext context;
  auto const object = context.open(file.path());
  ASSERT_EQ(object.size(), 8);
  AlignedBuffer buffer{16, 0x5A};

  EXPECT_THROW((void)context.read(object, {{6, 4}, buffer.data()}), std::invalid_argument);
  EXPECT_THROW((void)context.read(object, {{9, 0}, buffer.data()}), std::invalid_argument);
  EXPECT_THROW((void)context.read(object, {{SIZE_MAX, 2}, buffer.data()}), std::invalid_argument);
  EXPECT_TRUE(buffer.all(0x5A));

  // Trimmed to the length, the read is complete.
  auto const tail = kvikio::test::wait_for(context.read(object, {{6, 2}, buffer.data()}));
  ASSERT_TRUE(tail.succeeded()) << tail.what();
  EXPECT_EQ(*tail.value, 2);
  EXPECT_TRUE(holds_pattern(buffer.data(), 6, 2));

  // An empty range at the end succeeds with 0.
  auto const empty = kvikio::test::wait_for(context.read(object, {{8, 0}, nullptr}));
  ASSERT_TRUE(empty.succeeded()) << empty.what();
  EXPECT_EQ(*empty.value, 0);
}

TEST_F(IoContextTest, read_of_a_file_truncated_after_open_fails_with_eio)
{
  PatternFile const file{1 << 20};
  kx::IoContext context;
  auto const object = context.open(file.path());
  std::filesystem::resize_file(file.path(), 4096);
  AlignedBuffer buffer{1 << 20};

  auto const cut = kvikio::test::wait_for(context.read(object, {{0, 1 << 20}, buffer.data()}));
  ASSERT_EQ(cut.how, decltype(cut)::Kind::ERROR);
  EXPECT_EQ(cut.error_code(), std::errc::io_error) << cut.what();

  // What is still in the file reads fine.
  auto const kept = kvikio::test::wait_for(context.read(object, {{0, 4096}, buffer.data()}));
  ASSERT_TRUE(kept.succeeded()) << kept.what();
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 4096));
}

TEST_F(IoContextTest, unaligned_and_aligned_reads_return_the_same_bytes)
{
  PatternFile const file{3 * 4096 + 100};
  kx::IoContext context;
  auto const object = context.open(file.path());
  // Aligned offset, length and buffer qualify for O_DIRECT; the odd one goes through the page
  // cache.
  for (auto const range : {kx::ByteRange{4096, 2 * 4096}, kx::ByteRange{1, 3 * 4096 + 99}}) {
    AlignedBuffer buffer{range.size};
    auto const result = kvikio::test::wait_for(context.read(object, {range, buffer.data()}));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_TRUE(holds_pattern(buffer.data(), range.offset, range.size));
  }
}

// -------------------------------------------------------------------------------------------------
// Opening objects

TEST_F(IoContextTest, open_reports_size_and_a_reusable_identity)
{
  EXPECT_TRUE(kx::IoObject{}.identity().empty());
  EXPECT_TRUE(kx::IoObject{}.path().empty());

  PatternFile const file{12345};
  PatternFile const other{12345};
  kx::IoContext context;
  auto const object = context.open(file.path());
  EXPECT_EQ(object.size(), 12345);
  EXPECT_FALSE(object.writable());
  EXPECT_EQ(object.path(), file.path());

  auto const identity = object.identity();
  EXPECT_FALSE(identity.empty());
  // Two opens of the same unchanged file have equal identities; a distinct file does not.
  EXPECT_EQ(context.open(file.path()).identity(), identity);
  EXPECT_NE(context.open(other.path()).identity(), identity);
}

TEST_F(IoContextTest, an_open_object_keeps_reading_its_file_after_a_rename_or_a_replacement)
{
  PatternFile const file{8192};
  kx::IoContext context;
  auto const object   = context.open(file.path());
  auto const identity = object.identity();

  auto const moved = file.path() + ".moved";
  std::filesystem::rename(file.path(), moved);
  {
    std::ofstream replacement(file.path(), std::ios::binary);
    replacement << std::string(100, 'x');
  }
  // The handle still reads the original bytes, and its identity did not change.
  AlignedBuffer buffer{8192};
  auto const result = kvikio::test::wait_for(context.read(object, {{0, 8192}, buffer.data()}));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 8192));
  EXPECT_EQ(object.identity(), identity);
  // The replacement is a different file and gets a different identity.
  auto const replacement = context.open(file.path());
  EXPECT_FALSE(replacement.identity().empty());
  EXPECT_NE(replacement.identity(), identity);
  // The moved path still holds the original bytes; a rename may update ctime, so its identity
  // need not match the original handle.
  auto const reopened = context.open(moved);
  EXPECT_FALSE(reopened.identity().empty());
  EXPECT_NE(reopened.identity(), replacement.identity());
  std::filesystem::remove(moved);
}

TEST_F(IoContextTest, open_accepts_file_scheme_paths)
{
  PatternFile const file{100};
  kx::IoContext context;
  for (auto const& path :
       {"file:" + file.path(), "file://" + file.path(), "FILE://localhost" + file.path()}) {
    auto const object = context.open(path);
    EXPECT_EQ(object.size(), 100) << path;
    EXPECT_EQ(object.path(), path);
  }

  // Percent-encoded NUL, raw embedded NUL, and non-localhost authorities must be rejected instead
  // of silently truncating the path or treating a remote host as a relative path.
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.open("file://" + file.path() + "%00ignored"); },
    std::errc::invalid_argument));
  std::string raw_nul = file.path();
  raw_nul.push_back('\0');
  raw_nul += "ignored";
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)context.open(raw_nul); },
                                                std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.open("file://fileserver" + file.path()); }, std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)context.open("file://fileserver"); },
                                                std::errc::invalid_argument));
  // Malformed percent-encoding must be rejected with EINVAL instead of falling back to literal.
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.open("file://" + file.path() + "%ZZ"); }, std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.open("file://" + file.path() + "%2"); }, std::errc::invalid_argument));

  // Remote URI schemes must fail with NotImplementedError instead of falling through to ENOENT.
  for (auto const* uri : {"s3://bucket/key.parquet",
                          "https://example.com/file.bin",
                          "http://example.com/file.bin",
                          "gs://bucket/object",
                          "az://container/blob",
                          "hdfs://namenode/path"}) {
    EXPECT_THROW((void)context.open(uri), kx::NotImplementedError) << uri;
  }
}

TEST_F(IoContextTest, open_keeps_the_errno_of_a_missing_file_and_rejects_non_regular_files)
{
  kx::IoContext context;
  kvikio::test::TempDir dir;
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.open((dir.path() / "missing").string()); },
    std::errc::no_such_file_or_directory));
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)context.open(dir.path().string()); },
                                                std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)context.open("/dev/null"); },
                                                std::errc::invalid_argument));
  auto const fifo = (dir.path() / "pipe.fifo").string();
  ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)context.open(fifo); },
                                                std::errc::invalid_argument));
}

TEST_F(IoContextTest, one_context_reads_many_files_concurrently)
{
  constexpr std::size_t n_files   = 8;
  constexpr std::size_t n_threads = 4;
  constexpr std::size_t bytes     = 256 * 1024 + 3;
  std::vector<std::unique_ptr<PatternFile>> files;
  for (std::size_t i = 0; i < n_files; ++i) {
    files.push_back(std::make_unique<PatternFile>(bytes));
  }
  kx::IoContext context;
  std::vector<kx::IoObject> objects;
  for (auto const& file : files) {
    objects.push_back(context.open(file->path()));
  }
  std::atomic<std::size_t> failures{0};
  std::vector<std::thread> threads;
  for (std::size_t thread_idx = 0; thread_idx < n_threads; ++thread_idx) {
    threads.emplace_back([&, thread_idx] {
      for (std::size_t round = 0; round < 8; ++round) {
        for (std::size_t file_idx = 0; file_idx < n_files; ++file_idx) {
          AlignedBuffer buffer{bytes};
          auto const offset = (thread_idx * 4096 + round * 17) % 4096;
          auto const size   = bytes - offset;
          auto const result = kvikio::test::wait_for(
            context.read(objects[file_idx], {{offset, size}, buffer.data()}));
          if (!result.succeeded() || *result.value != size ||
              !holds_pattern(buffer.data(), offset, size)) {
            failures.fetch_add(1);
          }
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(failures.load(), 0);
}

// -------------------------------------------------------------------------------------------------
// Batch reads

namespace {

struct BatchFixture {
  static constexpr std::size_t file_bytes = 6 * 65536 + 11;
  PatternFile file{file_bytes};
  AlignedBuffer contiguous{70000};
  AlignedBuffer chunked{3 * 65536};
  std::vector<kx::HostChunk> chunks;
  std::vector<kx::ReadSlice> slices;

  BatchFixture()
  {
    // Slice 0: one unaligned contiguous range. Slice 1: an aligned range in three chunks of
    // its own buffer. Slice 2: empty.
    for (std::size_t i = 0; i < 3; ++i) {
      chunks.push_back(kx::HostChunk{
        {65536 * (2 + i), 65536}, chunked.data() + i * 65536, 100 + static_cast<std::uint64_t>(i)});
    }
    slices.push_back(kx::ReadSlice{{13, 70000}, contiguous.data(), {}, {}, 7});
    slices.push_back(kx::ReadSlice{{2 * 65536, 3 * 65536}, nullptr, chunks, {}, 0});
    slices.push_back(kx::ReadSlice{{100, 0}, nullptr, {}, {}, 0});
  }

  [[nodiscard]] bool filled() const
  {
    return holds_pattern(contiguous.data(), 13, 70000) &&
           holds_pattern(chunked.data(), 2 * 65536, 3 * 65536);
  }
};

struct ChunkCollector {
  std::mutex mutex;
  std::map<std::uint64_t, kx::ReadyChunk> seen;
  std::atomic<std::size_t> invocations{0};
  std::atomic<std::size_t> duplicates{0};
  std::atomic<std::size_t> bad_payloads{0};

  static void on_ready(std::span<kx::ReadyChunk const> chunks, void* user) noexcept
  {
    auto* self = static_cast<ChunkCollector*>(user);
    self->invocations.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard lock(self->mutex);
    for (auto const& chunk : chunks) {
      if (!holds_pattern(chunk.data, chunk.range.offset, chunk.range.size)) {
        self->bad_payloads.fetch_add(1, std::memory_order_relaxed);
      }
      if (!self->seen.emplace(chunk.id, chunk).second) {
        self->duplicates.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  [[nodiscard]] kx::ReadyChunkCallback callback() noexcept
  {
    return kx::ReadyChunkCallback{&ChunkCollector::on_ready, this};
  }
};

}  // namespace

TEST_F(IoContextTest, batch_read_fills_contiguous_and_chunked_targets)
{
  BatchFixture batch;
  kx::IoContext context;
  auto const object = context.open(batch.file.path());
  auto const result = kvikio::test::wait_for(context.batch_read(object, batch.slices));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, 70000 + 3 * 65536);
  EXPECT_TRUE(batch.filled());
}

TEST_F(IoContextTest, batch_read_with_a_slice_past_the_end_throws_for_the_whole_batch)
{
  BatchFixture batch;
  batch.slices.push_back(kx::ReadSlice{{BatchFixture::file_bytes - 4, 5}, batch.contiguous.data()});
  kx::IoContext context;
  auto const object = context.open(batch.file.path());
  EXPECT_THROW((void)context.batch_read(object, batch.slices), std::invalid_argument);
  EXPECT_TRUE(batch.contiguous.all(0xEE));
  EXPECT_TRUE(batch.chunked.all(0xEE));
}

TEST_F(IoContextTest, batch_read_rejects_chunks_that_do_not_cover_their_slice)
{
  PatternFile const file{65536};
  AlignedBuffer buffer{65536};
  kx::IoContext context;
  auto const object = context.open(file.path());
  std::vector<kx::HostChunk> gap{{{0, 4096}, buffer.data(), 0}, {{8192, 4096}, buffer.data(), 1}};
  std::vector<kx::ReadSlice> slices{kx::ReadSlice{{0, 12288}, nullptr, gap}};
  EXPECT_THROW((void)context.batch_read(object, slices), std::invalid_argument);
  std::vector<kx::ReadSlice> both{kx::ReadSlice{{0, 4096}, buffer.data(), gap}};
  EXPECT_THROW((void)context.batch_read(object, both), std::invalid_argument);
  std::vector<kx::ReadSlice> none{kx::ReadSlice{{0, 4096}, nullptr, {}}};
  EXPECT_THROW((void)context.batch_read(object, none), std::invalid_argument);
  std::vector<kx::ReadSlice> empty_with_scatter{kx::ReadSlice{{0, 0}, nullptr, gap}};
  EXPECT_THROW((void)context.batch_read(object, empty_with_scatter), std::invalid_argument);
  EXPECT_TRUE(buffer.all(0xEE));
}

TEST_F(IoContextTest, empty_batch_succeeds_with_zero)
{
  PatternFile const file{10};
  kx::IoContext context;
  auto const object = context.open(file.path());
  auto const result = kvikio::test::wait_for(context.batch_read(object, {}));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, 0);
}

TEST_F(IoContextTest, batch_read_invokes_on_chunk_ready_once_per_chunk_before_completion)
{
  BatchFixture batch;
  kx::IoContext context;
  auto const object = context.open(batch.file.path());
  ChunkCollector collector;

  // Descriptors are borrowed until terminal completion; keep `batch` alive through wait_for().
  auto sender       = context.batch_read(object, batch.slices, {}, collector.callback());
  auto const result = kvikio::test::wait_for(std::move(sender));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, 70000 + 3 * 65536);
  EXPECT_EQ(collector.duplicates.load(), 0);
  EXPECT_EQ(collector.bad_payloads.load(), 0);
  ASSERT_EQ(collector.seen.size(), 4);
  EXPECT_EQ(collector.seen.at(7).slice_index, 0);
  EXPECT_EQ(collector.seen.at(7).range, (kx::ByteRange{13, 70000}));
  for (std::uint64_t id = 100; id < 103; ++id) {
    EXPECT_EQ(collector.seen.at(id).slice_index, 1);
    EXPECT_EQ(collector.seen.at(id).range, (kx::ByteRange{65536 * (2 + (id - 100)), 65536}));
    EXPECT_EQ(collector.seen.at(id).memory_kind, kvikio::MemoryKind::HOST);
  }
}

TEST_F(IoContextTest, failed_batch_delivers_ready_chunks_via_callback_before_error)
{
  constexpr std::size_t piece = 65536;
  PatternFile const file{4 * piece};
  AlignedBuffer kept{piece};
  AlignedBuffer cut{piece};
  kx::IoContextOptions context_options;
  context_options.io_uring.num_reactors = 1;  // both slices in flight before the second one fails
  kx::IoContext context{context_options};
  auto const object = context.open(file.path());
  std::filesystem::resize_file(file.path(), 2 * piece);
  std::vector<kx::ReadSlice> const slices{kx::ReadSlice{{0, piece}, kept.data(), {}, {}, 1},
                                          kx::ReadSlice{{3 * piece, piece}, cut.data(), {}, {}, 2}};
  ChunkCollector collector;
  auto const result =
    kvikio::test::wait_for(context.batch_read(object, slices, {}, collector.callback()));
  ASSERT_EQ(result.how, decltype(result)::Kind::ERROR);
  EXPECT_EQ(result.error_code(), std::errc::io_error) << result.what();
  EXPECT_EQ(collector.duplicates.load(), 0);
  EXPECT_EQ(collector.bad_payloads.load(), 0);
  ASSERT_EQ(collector.seen.size(), 1);
  EXPECT_EQ(collector.seen.at(1).id, 1);
  EXPECT_TRUE(holds_pattern(kept.data(), 0, piece));
}

TEST_F(IoContextTest, batch_read_reports_all_chunks_of_a_merged_scatter_slice)
{
  constexpr std::size_t num_chunks  = 16;
  constexpr std::size_t chunk_bytes = 4096;
  constexpr std::size_t total_bytes = num_chunks * chunk_bytes;
  PatternFile const file{total_bytes};
  AlignedBuffer buffer{total_bytes};
  std::vector<kx::HostChunk> chunks;
  chunks.reserve(num_chunks);
  for (std::size_t i = 0; i < num_chunks; ++i) {
    chunks.push_back(
      kx::HostChunk{{i * chunk_bytes, chunk_bytes}, buffer.data() + i * chunk_bytes, 1000 + i});
  }
  std::vector<kx::ReadSlice> const slices{kx::ReadSlice{{0, total_bytes}, nullptr, chunks}};

  kx::IoContext context;
  auto const object = context.open(file.path());
  ChunkCollector collector;
  auto const result =
    kvikio::test::wait_for(context.batch_read(object, slices, {}, collector.callback()));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, total_bytes);
  EXPECT_EQ(collector.duplicates.load(), 0);
  EXPECT_EQ(collector.bad_payloads.load(), 0);
  // All 16 merged chunks of one physical read arrive in a single batched callback invocation.
  EXPECT_EQ(collector.invocations.load(), 1);
  ASSERT_EQ(collector.seen.size(), num_chunks);
  for (std::size_t i = 0; i < num_chunks; ++i) {
    auto const& record = collector.seen.at(1000 + i);
    EXPECT_EQ(record.slice_index, 0);
    EXPECT_EQ(record.range, (kx::ByteRange{i * chunk_bytes, chunk_bytes}));
    EXPECT_EQ(record.memory_kind, kvikio::MemoryKind::HOST);
  }
}

TEST_F(IoContextTest, merged_scatter_slice_publishes_filled_prefix_chunks_before_eof)
{
  constexpr std::size_t chunk_bytes = 4096;
  PatternFile const file{2 * chunk_bytes};
  AlignedBuffer buffer{2 * chunk_bytes, 0xEE};
  std::vector<kx::HostChunk> chunks{
    kx::HostChunk{{0, chunk_bytes}, buffer.data(), 10},
    kx::HostChunk{{chunk_bytes, chunk_bytes}, buffer.data() + chunk_bytes, 11},
  };
  std::vector<kx::ReadSlice> const slices{kx::ReadSlice{{0, 2 * chunk_bytes}, nullptr, chunks}};

  kx::IoContext context;
  auto const object = context.open(file.path());
  // Truncate after open so chunk 0 fills completely while chunk 1 hits EOF inside the same merged
  // physical readv.
  std::filesystem::resize_file(file.path(), chunk_bytes);

  ChunkCollector collector;
  auto const result =
    kvikio::test::wait_for(context.batch_read(object, slices, {}, collector.callback()));
  ASSERT_EQ(result.how, decltype(result)::Kind::ERROR);
  EXPECT_EQ(result.error_code(), std::errc::io_error) << result.what();
  EXPECT_EQ(collector.duplicates.load(), 0);
  EXPECT_EQ(collector.bad_payloads.load(), 0);
  ASSERT_EQ(collector.seen.size(), 1);
  EXPECT_EQ(collector.seen.at(10).id, 10);
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, chunk_bytes));
}

TEST_F(IoContextTest, batch_read_concurrent_callback_and_stop_token_stress)
{
  constexpr std::size_t num_slices       = 16;
  constexpr std::size_t chunks_per_slice = 4;
  constexpr std::size_t total_chunks     = num_slices * chunks_per_slice;
  constexpr std::size_t chunk_bytes      = 4096;
  constexpr std::size_t total_bytes      = total_chunks * chunk_bytes;
  PatternFile const file{total_bytes};
  AlignedBuffer buffer{total_bytes};

  std::vector<kx::HostChunk> chunks;
  chunks.reserve(total_chunks);
  std::vector<kx::ReadSlice> slices;
  slices.reserve(num_slices);
  for (std::size_t s = 0; s < num_slices; ++s) {
    auto const first = chunks.size();
    for (std::size_t c = 0; c < chunks_per_slice; ++c) {
      auto const id = s * chunks_per_slice + c;
      chunks.push_back(
        kx::HostChunk{{id * chunk_bytes, chunk_bytes}, buffer.data() + id * chunk_bytes, id});
    }
    slices.push_back(
      kx::ReadSlice{{s * chunks_per_slice * chunk_bytes, chunks_per_slice * chunk_bytes},
                    nullptr,
                    std::span<kx::HostChunk const>{chunks.data() + first, chunks_per_slice}});
  }

  kx::IoContextOptions context_options;
  context_options.io_uring.num_reactors = 4;
  kx::IoContext context{context_options};
  auto const object = context.open(file.path());

  for (std::size_t round = 0; round < 40; ++round) {
    std::fill_n(buffer.data(), total_bytes, static_cast<std::uint8_t>(0xEE));
    ChunkCollector collector;
    stdexec::inplace_stop_source stop_source;
    auto op = kvikio::test::start_with_stop(
      context.batch_read(object, slices, {}, collector.callback()), stop_source.get_token());

    bool const with_cancel = (round % 2) == 1;
    if (with_cancel) { stop_source.request_stop(); }

    auto const& comp = op.wait();
    EXPECT_EQ(collector.duplicates.load(), 0);
    EXPECT_EQ(collector.bad_payloads.load(), 0);
    if (!with_cancel) {
      ASSERT_TRUE(comp.succeeded()) << comp.what();
      EXPECT_EQ(*comp.value, total_bytes);
      EXPECT_EQ(collector.seen.size(), total_chunks);
    } else {
      EXPECT_TRUE(comp.succeeded() || comp.stopped()) << comp.what();
      if (comp.succeeded()) {
        EXPECT_EQ(*comp.value, total_bytes);
        EXPECT_EQ(collector.seen.size(), total_chunks);
      }
    }
  }
}

TEST_F(IoContextTest, stop_token_cancels_pre_stopped_and_drains_in_flight_batch)
{
  constexpr std::size_t n_slices = 256;
  constexpr std::size_t stride   = 64 * 1024;
  PatternFile const file{n_slices * stride};
  auto buffer = std::make_unique<AlignedBuffer>(n_slices * stride, 0xEE);
  std::vector<kx::ReadSlice> slices;
  slices.reserve(n_slices);
  for (std::size_t i = 0; i < n_slices; ++i) {
    slices.push_back(kx::ReadSlice{{i * stride, stride}, buffer->data() + i * stride});
  }
  kx::IoContext context;
  auto const object = context.open(file.path());

  // Already-stopped token completes with set_stopped without submitting any I/O.
  {
    stdexec::inplace_stop_source pre_stopped;
    pre_stopped.request_stop();
    auto const result =
      kvikio::test::wait_for_with_stop(context.batch_read(object, slices), pre_stopped.get_token());
    EXPECT_TRUE(result.stopped()) << result.what();
    EXPECT_TRUE(buffer->all(0xEE));
    EXPECT_EQ(kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }),
              0);
  }

  // Requesting stop mid-flight drains all started I/O before completing so the buffer may go.
  stdexec::inplace_stop_source stop_source;
  auto op =
    kvikio::test::start_with_stop(context.batch_read(object, slices), stop_source.get_token());
  stop_source.request_stop();
  auto const& result = op.wait();
  EXPECT_TRUE(result.succeeded() || result.stopped()) << result.what();
  buffer.reset();
}

// -------------------------------------------------------------------------------------------------
// stdexec composition (sync_wait, when_all, continues_on, counting_scope / spawn_future)

TEST_F(IoContextTest, stdexec_sync_wait_when_all_and_continues_on_work_natively)
{
  constexpr std::size_t piece = 65536;
  PatternFile const file{4 * piece};
  AlignedBuffer buf_a{piece};
  AlignedBuffer buf_b{piece};
  kx::IoContext context;
  auto const object = context.open(file.path());

  // sync_wait + when_all
  auto both =
    stdexec::sync_wait(stdexec::when_all(context.read(object, {{0, piece}, buf_a.data()}),
                                         context.read(object, {{piece, piece}, buf_b.data()})));
  ASSERT_TRUE(both.has_value());
  EXPECT_EQ(std::get<0>(*both), piece);
  EXPECT_EQ(std::get<1>(*both), piece);
  EXPECT_TRUE(holds_pattern(buf_a.data(), 0, piece));
  EXPECT_TRUE(holds_pattern(buf_b.data(), piece, piece));

  // continues_on transitions completion off the reactor worker thread.
  stdexec::run_loop loop;
  std::thread loop_thread([&] { loop.run(); });
  auto const loop_tid = loop_thread.get_id();
  std::thread::id then_tid{};
  auto chained = stdexec::sync_wait(context.read(object, {{2 * piece, piece}, buf_a.data()}) |
                                    stdexec::continues_on(loop.get_scheduler()) |
                                    stdexec::then([&](std::size_t n) {
                                      then_tid = std::this_thread::get_id();
                                      return n;
                                    }));
  loop.finish();
  loop_thread.join();
  ASSERT_TRUE(chained.has_value());
  EXPECT_EQ(std::get<0>(*chained), piece);
  EXPECT_EQ(then_tid, loop_tid);

  // when_all sibling failure propagates stop_token to cancel and drain the sibling read before
  // returning.
  std::filesystem::resize_file(file.path(), 2 * piece);
  constexpr std::size_t n_large_slices = 32;
  std::vector<kx::ReadSlice> large_slices;
  AlignedBuffer large_buf{n_large_slices * piece};
  for (std::size_t i = 0; i < n_large_slices; ++i) {
    large_slices.push_back(kx::ReadSlice{{(i % 2) * piece, piece}, large_buf.data() + i * piece});
  }
  EXPECT_THROW((void)stdexec::sync_wait(
                 stdexec::when_all(context.batch_read(object, large_slices),
                                   context.read(object, {{3 * piece, piece}, buf_b.data()}))),
               std::system_error);
}

TEST_F(IoContextTest, stdexec_spawn_future_supports_eager_submission_and_abandon_cancel)
{
  constexpr std::size_t bytes = 100'000;
  PatternFile const file{(1 << 20) + 7};
  kx::IoContext context;
  auto const object = context.open(file.path());
  AlignedBuffer buffer{bytes, 0xEE};
  AlignedBuffer abandoned_buf{bytes, 0xEE};

  stdexec::counting_scope scope;

  // Eager submission via spawn_future: I/O runs before the returned sender is awaited, and can be
  // chained with `| stdexec::then(...)`.
  auto inflight =
    stdexec::spawn_future(context.read(object, {{4099, bytes}, buffer.data()}), scope.get_token());
  ASSERT_TRUE(eventually([&] { return holds_pattern(buffer.data(), 4099, bytes); }));

  auto result =
    stdexec::sync_wait(std::move(inflight) | stdexec::then([](std::size_t n) { return n + 1; }));
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(std::get<0>(*result), bytes + 1);

  // Abandoning an eager future requests stop and drains safely on scope.join().
  {
    auto dropped = stdexec::spawn_future(context.read(object, {{0, bytes}, abandoned_buf.data()}),
                                         scope.get_token());
    (void)dropped;
  }
  stdexec::sync_wait(scope.join());
}

// -------------------------------------------------------------------------------------------------
// Closing, unstarted senders and lifetime

TEST_F(IoContextTest, close_is_lazy_drains_and_rejects_later_calls)
{
  constexpr std::size_t n_reads = 64;
  constexpr std::size_t bytes   = 64 * 1024;
  PatternFile const file{n_reads * bytes};
  AlignedBuffer buffer{n_reads * bytes, 0xEE};
  kx::IoContext context;
  auto const object = context.open(file.path());

  // Creating close() without starting it does not close the context.
  auto close_sender = context.close();
  auto probe        = kvikio::test::wait_for(context.read(object, {{0, 4096}, buffer.data()}));
  ASSERT_TRUE(probe.succeeded()) << probe.what();

  // A sender created before close() that is started afterwards completes with set_stopped.
  AlignedBuffer late_buf{4096, 0xEE};
  auto late_sender = context.read(object, {{0, 4096}, late_buf.data()});

  std::vector<kvikio::test::Started<kx::BytesSender>> reads;
  for (std::size_t i = 0; i < n_reads; ++i) {
    reads.push_back(
      kvikio::test::start(context.read(object, {{i * bytes, bytes}, buffer.data() + i * bytes})));
  }

  // close() is unstoppable: starting it with an already-stopped token still closes and drains.
  stdexec::inplace_stop_source already_stopped;
  already_stopped.request_stop();
  auto const closed =
    kvikio::test::wait_for_with_stop(std::move(close_sender), already_stopped.get_token());
  ASSERT_TRUE(closed.succeeded()) << closed.what();

  for (auto& read : reads) {
    auto const& result = read.wait(std::chrono::milliseconds{0});
    // Every read reached its terminal state before the close completed.
    ASSERT_TRUE(result.ready());
    EXPECT_TRUE(result.succeeded() || result.stopped()) << result.what();
  }

  auto const late = kvikio::test::wait_for(std::move(late_sender));
  EXPECT_TRUE(late.stopped()) << late.what();
  EXPECT_TRUE(late_buf.all(0xEE));

  EXPECT_THROW((void)context.read(object, {{0, 1}, buffer.data()}), std::logic_error);
  EXPECT_THROW((void)context.open(file.path()), std::logic_error);
  // close() again completes at once once started.
  EXPECT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
}

TEST_F(IoContextTest, unstarted_senders_do_not_submit_io_or_touch_buffers)
{
  PatternFile const file{1 << 20};
  kx::IoContext context;
  auto const object = context.open(file.path());

  // Destroyed without being connected; buffer is freed right after the sender drops.
  {
    AlignedBuffer never_connected{1 << 19, 0xEE};
    auto sender = context.read(object, {{0, 1 << 19}, never_connected.data()});
    (void)sender;
    EXPECT_TRUE(never_connected.all(0xEE));
  }
  // Connected, then destroyed without being started.
  {
    AlignedBuffer never_started{1 << 19, 0xEE};
    auto sender = context.read(object, {{1 << 19, 1 << 19}, never_started.data()});
    auto op     = stdexec::connect(std::move(sender),
                               kvikio::test::TestReceiver<std::size_t>{
                                 std::make_shared<kvikio::test::SharedOutcome<std::size_t>>()});
    (void)op;
    EXPECT_TRUE(never_started.all(0xEE));
  }
  EXPECT_EQ(kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }), 0);
  // Context remains usable afterwards.
  AlignedBuffer live{4096};
  auto const ok = kvikio::test::wait_for(context.read(object, {{0, 4096}, live.data()}));
  ASSERT_TRUE(ok.succeeded()) << ok.what();
  EXPECT_TRUE(holds_pattern(live.data(), 0, 4096));
}

TEST_F(IoContextTest, closing_the_context_from_a_completion_does_not_deadlock)
{
  PatternFile const file{4096};
  AlignedBuffer buffer{4096};
  kx::IoContext context;
  auto const object = context.open(file.path());
  auto close_result = std::make_shared<std::optional<kvikio::test::Started<kx::DoneSender>>>();
  std::atomic<bool> closed_on_worker{false};
  auto then = stdexec::then(context.read(object, {{0, 4096}, buffer.data()}), [&](std::size_t) {
    // On a reactor worker: start the close and return; the last exiting worker completes it.
    closed_on_worker = true;
    close_result->emplace(context.close());
  });
  auto const result = kvikio::test::wait_for(std::move(then));
  ASSERT_TRUE(result.succeeded()) << result.what();
  ASSERT_TRUE(closed_on_worker.load());
  ASSERT_TRUE(close_result->has_value());
  EXPECT_TRUE((*close_result)->wait(std::chrono::seconds{10}).succeeded());
}

TEST_F(IoContextTest, concurrent_close_senders_serialize_without_race)
{
  for (int round = 0; round < 30; ++round) {
    auto context = std::make_unique<kx::IoContext>();
    auto c1      = context->close();
    auto c2      = context->close();
    std::atomic<bool> go{false};
    std::thread t1([&] {
      while (!go.load(std::memory_order_acquire)) {}
      EXPECT_TRUE(kvikio::test::wait_for(std::move(c1)).succeeded());
    });
    std::thread t2([&] {
      while (!go.load(std::memory_order_acquire)) {}
      EXPECT_TRUE(kvikio::test::wait_for(std::move(c2)).succeeded());
    });
    go.store(true, std::memory_order_release);
    t1.join();
    t2.join();
    context.reset();
  }
}

TEST_F(IoContextTest, concurrent_start_and_close_drains_without_race)
{
  PatternFile const file{4096};
  for (int round = 0; round < 40; ++round) {
    AlignedBuffer buffer{4096};
    auto context      = std::make_unique<kx::IoContext>();
    auto const object = context->open(file.path());
    auto read_sender  = context->read(object, {{0, 4096}, buffer.data()});
    auto close_sender = context->close();
    std::atomic<bool> go{false};
    std::thread reader([&] {
      while (!go.load(std::memory_order_acquire)) {}
      auto const outcome = kvikio::test::wait_for(std::move(read_sender));
      EXPECT_TRUE(outcome.succeeded() || outcome.stopped()) << outcome.what();
    });
    std::thread closer([&] {
      while (!go.load(std::memory_order_acquire)) {}
      EXPECT_TRUE(kvikio::test::wait_for(std::move(close_sender)).succeeded());
    });
    go.store(true, std::memory_order_release);
    closer.join();
    reader.join();
    context.reset();
  }
}

TEST_F(IoContextTest, two_contexts_are_independent)
{
  PatternFile const file{65536};
  AlignedBuffer buffer{65536};
  kx::IoContext first;
  kx::IoContext second;
  auto const from_first  = first.open(file.path());
  auto const from_second = second.open(file.path());
  ASSERT_TRUE(kvikio::test::wait_for(first.close()).succeeded());
  auto const result = kvikio::test::wait_for(second.read(from_second, {{0, 65536}, buffer.data()}));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 65536));
  // An IoObject is bound to the IoContext that opened it: metadata remains queryable after its
  // owning context closes, while another IoContext rejects it with std::invalid_argument.
  EXPECT_EQ(from_first.size(), 65536);
  EXPECT_FALSE(from_first.identity().empty());
  AlignedBuffer cross_buffer{64, 0xEE};
  EXPECT_THROW((void)second.read(from_first, {{1, 10}, cross_buffer.data()}),
               std::invalid_argument);
  std::vector<kx::ReadSlice> const cross_slices{{{1, 10}, cross_buffer.data()}};
  EXPECT_THROW((void)second.batch_read(from_first, cross_slices), std::invalid_argument);
  EXPECT_TRUE(cross_buffer.all(0xEE));
}

TEST_F(IoContextTest, empty_object_rejects_operations)
{
  kx::IoContext context;
  kx::IoObject const empty_object;
  AlignedBuffer buffer{64};
  EXPECT_THROW((void)context.read(empty_object, {{0, 1}, buffer.data()}), std::invalid_argument);
  std::vector<kx::ReadSlice> const read_slices{{{0, 1}, buffer.data()}};
  EXPECT_THROW((void)context.batch_read(empty_object, read_slices), std::invalid_argument);
  EXPECT_THROW((void)context.write(empty_object, {{0, 1}, buffer.data()}), std::invalid_argument);
  EXPECT_THROW((void)context.flush(empty_object), std::invalid_argument);
}

TEST_F(IoContextTest, dispatch_skips_stopped_reactors_while_healthy_ones_remain)
{
  constexpr std::size_t slice_bytes = 4096;
  constexpr std::size_t num_slices  = 4;
  PatternFile const file{num_slices * slice_bytes};
  AlignedBuffer buffer{num_slices * slice_bytes};

  kx::IoContextOptions options;
  options.io_uring.num_reactors = 2;
  kx::IoContext context{options};
  auto const object = context.open(file.path());

  // Stop reactor 0 so its queued_bytes() is 0 while reactor 1 stays healthy.
  kvikio::test::io_uring_of(context).reactors()[0]->shutdown();

  std::vector<kx::ReadSlice> slices;
  for (std::size_t i = 0; i < num_slices; ++i) {
    slices.push_back(
      kx::ReadSlice{{i * slice_bytes, slice_bytes}, buffer.data() + i * slice_bytes});
  }
  for (int round = 0; round < 4; ++round) {
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, num_slices * slice_bytes);
    EXPECT_TRUE(holds_pattern(buffer.data(), 0, num_slices * slice_bytes));
  }
}

TEST_F(IoContextTest, closing_an_idle_context_does_not_wait_for_the_poll_interval)
{
  // With a 20 ms poll timeout and no stop wakeup, 10 idle closes would take at least 200 ms.
  // Time only `close()` itself so thread creation and ring setup do not flake under CI or TSan.
  std::chrono::steady_clock::duration total_close_elapsed{0};
  for (int i = 0; i < 10; ++i) {
    kx::IoContext context;
    auto const started = std::chrono::steady_clock::now();
    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
    total_close_elapsed += std::chrono::steady_clock::now() - started;
  }
  EXPECT_LT(total_close_elapsed, std::chrono::milliseconds{150});
}

// -------------------------------------------------------------------------------------------------
// Operations defined but not implemented in this version

TEST_F(IoContextTest, writes_flushes_and_writable_opens_are_not_implemented)
{
  kvikio::test::TempDir dir;
  auto const path = (dir.path() / "new.bin").string();
  kx::IoContext context;
  kx::OpenOptions writable;
  writable.write_mode = kx::WriteMode::CREATE_OR_TRUNCATE;
  EXPECT_THROW((void)context.open(path, writable), kx::NotImplementedError);
  EXPECT_FALSE(std::filesystem::exists(path));

  PatternFile const file{4096};
  auto const object = context.open(file.path());
  std::vector<std::uint8_t> zeros(4096, 0);
  kx::WriteSlice const slice{{0, 4096}, zeros.data()};
  std::vector<kx::WriteSlice> slices{slice};
  EXPECT_THROW((void)context.write(object, slice), kx::NotImplementedError);
  EXPECT_THROW((void)context.write(object, slices), kx::NotImplementedError);
  EXPECT_THROW((void)context.flush(object), kx::NotImplementedError);
  AlignedBuffer buffer{4096};
  ASSERT_TRUE(kvikio::test::wait_for(context.read(object, {{0, 4096}, buffer.data()})).succeeded());
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 4096));
}

TEST_F(IoContextTest, reads_into_device_memory_are_not_implemented)
{
  PatternFile const file{4096};
  AlignedBuffer host{4096};
  kx::IoContext context;
  auto const object = context.open(file.path());
  kx::ReadSlice const device_slice{{0, 4096}, nullptr, {}, host.data()};
  kx::ReadOptions read_options;
  read_options.device_id = 0;
  EXPECT_THROW((void)context.read(object, device_slice, read_options), kx::NotImplementedError);
  std::vector<kx::ReadSlice> slices{device_slice};
  kx::ReadOptions batch_options;
  batch_options.device_id = 0;
  EXPECT_THROW((void)context.batch_read(object, slices, batch_options), kx::NotImplementedError);
  EXPECT_TRUE(host.all(0xEE));
}

TEST_F(IoContextTest, options_are_checked_before_the_transport_starts)
{
  EXPECT_EQ(kx::HostStagingOptions{}.budget_bytes, 0);
  kx::IoContextOptions none;
  none.io_uring.num_reactors = 0;
  EXPECT_THROW(kx::IoContext{none}, std::invalid_argument);
  kx::IoContextOptions odd_block;
  odd_block.host_staging.budget_bytes = std::size_t{64} << 20;
  odd_block.host_staging.block_bytes  = 1000;
  EXPECT_THROW(kx::IoContext{odd_block}, std::invalid_argument);
  kx::IoContextOptions tiny_budget;
  tiny_budget.host_staging.budget_bytes = 4096;
  tiny_budget.host_staging.block_bytes  = 8192;
  EXPECT_THROW(kx::IoContext{tiny_budget}, std::invalid_argument);
  kx::IoContextOptions valid_budget;
  valid_budget.host_staging.budget_bytes = std::size_t{64} << 20;
  valid_budget.host_staging.block_bytes  = std::size_t{1} << 20;
  EXPECT_THROW(kx::IoContext{valid_budget}, kx::NotImplementedError);
  kx::IoContextOptions groups;
  groups.reactor_groups.push_back(kx::ReactorGroup{0});
  EXPECT_THROW(kx::IoContext{groups}, kx::NotImplementedError);
  kx::IoContextOptions blocks;
  std::vector<std::uint8_t> block(4096);
  blocks.host_staging.blocks.push_back(block.data());
  EXPECT_THROW(kx::IoContext{blocks}, kx::NotImplementedError);
  kx::IoContextOptions blocks_owner_only;
  blocks_owner_only.host_staging.blocks_owner = std::make_shared<int>(1);
  EXPECT_THROW(kx::IoContext{blocks_owner_only}, kx::NotImplementedError);
  kx::IoContextOptions posix_zero_reactors;
  posix_zero_reactors.transport             = kx::TransportPolicy::POSIX_LIBCURL;
  posix_zero_reactors.io_uring.num_reactors = 0;
  EXPECT_THROW(kx::IoContext{posix_zero_reactors}, kx::NotImplementedError);
  kx::IoContextOptions bad_transport;
  bad_transport.transport = static_cast<kx::TransportPolicy>(99);
  EXPECT_THROW(kx::IoContext{bad_transport}, std::invalid_argument);
}

// -------------------------------------------------------------------------------------------------
// Transport selection

TEST_F(IoContextTest, default_context_prefers_and_uses_io_uring)
{
  kx::IoContext context;
  EXPECT_EQ(context.transport(), kx::TransportKind::IO_URING);
  EXPECT_EQ(kvikio::test::io_uring_of(context).reactors().size(),
            kx::IoUringOptions{}.num_reactors);
  kx::IoContextOptions only;
  only.transport = kx::TransportPolicy::IO_URING;
  kx::IoContext io_uring{only};
  EXPECT_EQ(io_uring.transport(), kx::TransportKind::IO_URING);
}

TEST_F(IoContextTest, a_failing_ring_setup_fails_the_construction_with_its_reason)
{
  namespace kd = kvikio::experimental::detail;
  kd::set_ring_setup_failure_for_testing(ENOMEM);
  try {
    kx::IoContext context;
    ADD_FAILURE() << "the context was constructed";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), std::errc::not_enough_memory);
    EXPECT_NE(std::string{e.what()}.find("RLIMIT_MEMLOCK"), std::string::npos) << e.what();
  }
  kd::set_ring_setup_failure_for_testing(0);
  EXPECT_NO_THROW(kx::IoContext{});
}

// The refusal tests do not skip: they forbid io_uring themselves, in a child process, before
// anything in it probed.

TEST(IoContextTransportTest, io_uring_and_prefer_io_uring_report_eperm_when_io_uring_is_forbidden)
{
#ifndef KVIKIO_IO_URING_FOUND
  GTEST_SKIP() << "KvikIO was built without io_uring";
#endif
  if (!kvikio::test::in_child_process()) {
    auto const status = kvikio::test::run_current_test_in_child();
    if (status == kvikio::test::child_skipped) GTEST_SKIP() << "cannot install a seccomp filter";
    EXPECT_EQ(status, 0);
    return;
  }
  if (!kvikio::test::deny_io_uring_setup(EPERM)) { std::_Exit(kvikio::test::child_skipped); }
  for (auto const selection :
       {kx::TransportPolicy::IO_URING, kx::TransportPolicy::PREFER_IO_URING}) {
    kx::IoContextOptions options;
    options.transport = selection;
    try {
      kx::IoContext context{options};
      ADD_FAILURE() << "the context was constructed";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::operation_not_permitted) << e.what();
    }
  }
}

TEST(IoContextTransportTest, posix_libcurl_is_not_implemented_and_never_probes_io_uring)
{
  if (!kvikio::test::in_child_process()) {
    auto const status = kvikio::test::run_current_test_in_child();
    if (status == kvikio::test::child_skipped) GTEST_SKIP() << "cannot install a seccomp filter";
    EXPECT_EQ(status, 0);  // a probe would have killed the child with SIGSYS
    return;
  }
  if (!kvikio::test::deny_io_uring_setup(EPERM, /*kill=*/true)) {
    std::_Exit(kvikio::test::child_skipped);
  }
  kx::IoContextOptions options;
  options.transport = kx::TransportPolicy::POSIX_LIBCURL;
  EXPECT_THROW(kx::IoContext{options}, kx::NotImplementedError);
}

TEST(IoContextTransportTest, probe_io_uring_does_not_cache_transient_emfile)
{
#ifndef KVIKIO_IO_URING_FOUND
  GTEST_SKIP() << "KvikIO was built without io_uring";
#endif
  if (!kvikio::test::in_child_process()) {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    EXPECT_EQ(kvikio::test::run_current_test_in_child(), 0);
    return;
  }

  rlimit limit{};
  ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &limit), 0);
  rlimit const low{std::min<rlim_t>(256, limit.rlim_cur), limit.rlim_max};
  ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &low), 0);

  std::vector<int> fds;
  for (;;) {
    int const fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      ASSERT_EQ(errno, EMFILE);
      break;
    }
    fds.push_back(fd);
  }

  // First probe fails with transient EMFILE and must not cache that failure.
  EXPECT_TRUE(kvikio::test::throws_system_error([] { (void)kx::IoContext{}; },
                                                std::errc::too_many_files_open));

  for (int const fd : fds) {
    ::close(fd);
  }
  fds.clear();

  // After freeing file descriptors, constructing an IoContext must succeed.
  EXPECT_NO_THROW((void)kx::IoContext{});
}

// -------------------------------------------------------------------------------------------------
// Schedulers

TEST_F(IoContextTest, io_uring_reads_complete_while_the_scheduler_never_runs)
{
  PatternFile const file{65536};
  AlignedBuffer buffer{65536};
  stdexec::run_loop paused;  // never run
  kx::IoContextOptions options;
  options.scheduler = stdexec::task_scheduler{paused.get_scheduler()};
  kx::IoContext context{options};
  auto const object = context.open(file.path());
  kx::ReadOptions request;
  request.scheduler = stdexec::task_scheduler{paused.get_scheduler()};
  auto const result =
    kvikio::test::wait_for(context.read(object, {{0, 65536}, buffer.data()}, request));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 65536));
}

TEST_F(IoContextTest, io_uring_alone_creates_no_default_scheduler_threads)
{
  if (!kvikio::test::in_child_process()) {
    EXPECT_EQ(kvikio::test::run_current_test_in_child(), 0);
    return;
  }
  PatternFile const file{65536};
  AlignedBuffer buffer{65536};
#if defined(__SANITIZE_THREAD__)
  // TSan lazily spawns its background thread on the first thread creation; trigger it before
  // snapshotting the baseline thread count.
  std::thread([] {}).join();
#endif
  auto const before = kvikio::test::thread_count();
  {
    kx::IoContext context;
    EXPECT_EQ(kvikio::test::thread_count(), before + kx::IoUringOptions{}.num_reactors);
    auto const object = context.open(file.path());
    ASSERT_TRUE(
      kvikio::test::wait_for(context.read(object, {{0, 65536}, buffer.data()})).succeeded());
    EXPECT_EQ(kvikio::test::thread_count(), before + kx::IoUringOptions{}.num_reactors);
  }
  EXPECT_EQ(kvikio::test::thread_count(), before);
}

// -------------------------------------------------------------------------------------------------
// Logging does not change results

TEST(IoContextLoggingTest, results_are_the_same_with_logging_on_and_off)
{
#ifndef KVIKIO_IO_URING_FOUND
  GTEST_SKIP() << "KvikIO was built without io_uring";
#endif
  if (!kvikio::test::in_child_process()) {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    kvikio::test::TempDir dir;
    auto const run = [&](std::string const& name, std::string const& level) {
      auto const summary = (dir.path() / (name + ".summary")).string();
      auto const log     = (dir.path() / (name + ".log")).string();
      EXPECT_EQ(kvikio::test::run_current_test_in_child({"KVIKIO_LOG_LEVEL=" + level,
                                                         "KVIKIO_LOG_FILE=" + log,
                                                         "KVIKIO_TEST_SUMMARY=" + summary}),
                0);
      std::ifstream in(summary);
      std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      std::ifstream log_in(log);
      std::string logged((std::istreambuf_iterator<char>(log_in)),
                         std::istreambuf_iterator<char>());
      return std::pair{text, logged};
    };
    auto const [on, on_log]   = run("on", "TRACE");
    auto const [off, off_log] = run("off", "OFF");
    EXPECT_FALSE(on.empty());
    EXPECT_EQ(on, off);
    // With logging on, the reactor that could not set up its ring said why.
    EXPECT_NE(on_log.find("cannot set up its io_uring"), std::string::npos) << on_log;
    EXPECT_TRUE(off_log.empty());
    return;
  }

  std::ostringstream summary;
  namespace kd = kvikio::experimental::detail;
  // A ring that cannot be set up: the construction fails the same way, logged or not.
  kd::set_ring_setup_failure_for_testing(ENOMEM);
  try {
    kx::IoContext context;
  } catch (std::system_error const& e) {
    summary << "ctor: " << e.code().value() << " " << e.what() << "\n";
  }
  kd::set_ring_setup_failure_for_testing(0);

  // A close with work in flight: every read still reaches a terminal state, logged or not.
  {
    PatternFile const file{8 << 20};
    AlignedBuffer buffer{8 << 20};
    kx::IoContext context;
    auto const object = context.open(file.path());
    std::vector<kvikio::test::Started<kx::BytesSender>> reads;
    for (std::size_t i = 0; i < 128; ++i) {
      reads.push_back(
        kvikio::test::start(context.read(object, {{i * 65536, 65536}, buffer.data() + i * 65536})));
    }
    auto const closed    = kvikio::test::wait_for(context.close());
    std::size_t terminal = 0;
    for (auto& read : reads) {
      auto const& result = read.wait(std::chrono::milliseconds{0});
      terminal += (result.succeeded() || result.stopped()) ? 1 : 0;
    }
    summary << "close: " << closed.succeeded() << " terminal: " << terminal << "\n";
  }
  std::ofstream out(std::getenv("KVIKIO_TEST_SUMMARY"));
  out << summary.str();
}

// -------------------------------------------------------------------------------------------------
// Borrowed-descriptor compile-time checks, zero-byte slices, self-destroying receivers & fairness

namespace {

template <class Range>
concept CanBatchRead = requires(kx::IoContext & ctx, kx::IoObject const& obj, Range&& r)
{
  ctx.batch_read(obj, std::forward<Range>(r));
};

template <class Arg>
concept CanWrite = requires(kx::IoContext & ctx, kx::IoObject const& obj, Arg&& arg)
{
  ctx.write(obj, std::forward<Arg>(arg));
};

static_assert(CanBatchRead<std::vector<kx::ReadSlice>&>);
static_assert(CanBatchRead<std::vector<kx::ReadSlice> const&>);
static_assert(CanBatchRead<std::array<kx::ReadSlice, 2>&>);
static_assert(CanBatchRead<std::span<kx::ReadSlice const>>);
static_assert(CanBatchRead<std::span<kx::ReadSlice>>);
static_assert(!CanBatchRead<std::vector<kx::ReadSlice>>);
static_assert(!CanBatchRead<std::vector<kx::ReadSlice>&&>);
static_assert(!CanBatchRead<std::array<kx::ReadSlice, 2>>);

static_assert(CanWrite<kx::WriteSlice>);
static_assert(CanWrite<kx::WriteSlice const&>);
static_assert(CanWrite<std::vector<kx::WriteSlice>&>);
static_assert(CanWrite<std::vector<kx::WriteSlice> const&>);
static_assert(CanWrite<std::span<kx::WriteSlice const>>);
static_assert(!CanWrite<std::vector<kx::WriteSlice>>);
static_assert(!CanWrite<std::vector<kx::WriteSlice>&&>);
static_assert(!CanWrite<std::array<kx::WriteSlice, 2>>);

}  // namespace

TEST_F(IoContextTest, batch_read_handles_leading_trailing_and_interleaved_zero_byte_slices)
{
  constexpr std::size_t piece = 4096;
  PatternFile const file{4 * piece};
  AlignedBuffer buf_a{piece};
  AlignedBuffer buf_b{piece};

  kx::IoContextOptions options;
  options.io_uring.num_reactors = 4;
  kx::IoContext context{options};
  auto const object = context.open(file.path());

  // 1. Trailing zero-byte slice on a single non-empty slice (must not create a 0-credit node).
  {
    std::vector<kx::ReadSlice> slices{
      kx::ReadSlice{{0, piece}, buf_a.data(), {}, {}, 10},
      kx::ReadSlice{{piece, 0}, nullptr, {}, {}, 11},
    };
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, piece);
    EXPECT_TRUE(holds_pattern(buf_a.data(), 0, piece));
  }

  // 2. Leading, interleaved, and trailing zero-byte slices split across 2 reactors.
  {
    std::fill_n(buf_a.data(), piece, static_cast<std::uint8_t>(0xEE));
    std::fill_n(buf_b.data(), piece, static_cast<std::uint8_t>(0xEE));
    std::vector<kx::ReadSlice> slices{
      kx::ReadSlice{{0, 0}, nullptr, {}, {}, 1},
      kx::ReadSlice{{piece, piece}, buf_a.data(), {}, {}, 2},
      kx::ReadSlice{{2 * piece, 0}, nullptr, {}, {}, 3},
      kx::ReadSlice{{3 * piece, piece}, buf_b.data(), {}, {}, 4},
      kx::ReadSlice{{4 * piece, 0}, nullptr, {}, {}, 5},
    };
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, 2 * piece);
    EXPECT_TRUE(holds_pattern(buf_a.data(), piece, piece));
    EXPECT_TRUE(holds_pattern(buf_b.data(), 3 * piece, piece));
  }

  // 3. All zero-byte slices succeed with 0.
  {
    std::vector<kx::ReadSlice> slices{
      kx::ReadSlice{{0, 0}, nullptr},
      kx::ReadSlice{{4 * piece, 0}, nullptr},
    };
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, 0);
  }
}

TEST_F(IoContextTest, connected_but_unstarted_operation_destroys_cleanly_without_io)
{
  PatternFile const file{8192};
  AlignedBuffer buffer{8192, 0xCC};
  kx::IoContext context;
  auto const object = context.open(file.path());

  struct DummyReceiver {
    using receiver_concept = stdexec::receiver_t;
    void set_value(std::size_t) && noexcept { ADD_FAILURE() << "unexpected set_value"; }
    void set_error(std::exception_ptr) && noexcept { ADD_FAILURE() << "unexpected set_error"; }
    void set_stopped() && noexcept { ADD_FAILURE() << "unexpected set_stopped"; }
  };

  {
    auto op = stdexec::connect(context.read(object, {{0, 8192}, buffer.data()}), DummyReceiver{});
    (void)op;
  }
  std::this_thread::sleep_for(std::chrono::milliseconds{10});
  EXPECT_TRUE(buffer.all(0xCC));
  EXPECT_EQ(kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }), 0);
}

TEST_F(IoContextTest, self_destroying_operation_in_completion_callback_is_safe_under_stop_races)
{
  constexpr std::size_t piece = 4096;
  PatternFile const file{8 * piece};
  kx::IoContext context;
  auto const object = context.open(file.path());

  struct Runner {
    static void run_round(kx::IoContext& ctx, kx::IoObject const& obj, bool race_stop)
    {
      struct Job {
        struct Receiver {
          using receiver_concept = stdexec::receiver_t;
          Job* self;
          stdexec::inplace_stop_token token;
          struct Env {
            stdexec::inplace_stop_token stop_token;
            [[nodiscard]] stdexec::inplace_stop_token query(
              stdexec::get_stop_token_t) const noexcept
            {
              return stop_token;
            }
          };
          [[nodiscard]] Env get_env() const noexcept { return Env{token}; }
          void set_value(std::size_t) && noexcept { self->destroy_and_signal(1); }
          void set_error(std::exception_ptr) && noexcept { self->destroy_and_signal(2); }
          void set_stopped() && noexcept { self->destroy_and_signal(3); }
        };

        AlignedBuffer buffer{8 * piece};
        std::vector<kx::ReadSlice> slices;
        std::atomic<int>* flag;
        // Declared after `slices` so `op` (and its inline `ReadOp`) destroys before `slices`.
        std::optional<stdexec::connect_result_t<kx::BytesSender, Receiver>> op;

        void destroy_and_signal(int code) noexcept
        {
          auto* const out = flag;
          delete this;
          out->store(code, std::memory_order_release);
        }
      };

      std::atomic<int> done{0};
      stdexec::inplace_stop_source stop_source;
      auto* job = new Job{};
      job->flag = &done;
      for (std::size_t i = 0; i < 8; ++i) {
        job->slices.push_back(kx::ReadSlice{{i * piece, piece}, job->buffer.data() + i * piece});
      }
      auto sender = ctx.batch_read(obj, job->slices);
      struct InPlace {
        kx::BytesSender sender;
        Job::Receiver receiver;
        operator stdexec::connect_result_t<kx::BytesSender, Job::Receiver>() &&
        {
          return stdexec::connect(std::move(sender), std::move(receiver));
        }
      };
      job->op.emplace(InPlace{std::move(sender), Job::Receiver{job, stop_source.get_token()}});
      stdexec::start(*job->op);
      if (race_stop) { stop_source.request_stop(); }
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
      while (done.load(std::memory_order_acquire) == 0 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      auto const outcome = done.load(std::memory_order_acquire);
      EXPECT_TRUE(outcome == 1 || (race_stop && outcome == 3));
    }
  };

  for (int i = 0; i < 64; ++i) {
    Runner::run_round(context, object, (i % 2) == 1);
  }
}

TEST_F(IoContextTest, small_high_read_does_not_starve_behind_large_high_batch)
{
  constexpr std::size_t n_large = 256;
  constexpr std::size_t stride  = 64 * 1024;
  PatternFile const file{n_large * stride};
  AlignedBuffer large_buf{n_large * stride};
  AlignedBuffer small_buf{stride};

  std::vector<kx::ReadSlice> large_slices;
  large_slices.reserve(n_large);
  for (std::size_t i = 0; i < n_large; ++i) {
    large_slices.push_back(kx::ReadSlice{{i * stride, stride}, large_buf.data() + i * stride});
  }

  kx::IoContextOptions options;
  options.io_uring.num_reactors    = 1;
  options.io_uring.slices_per_pass = 4;
  kx::IoContext context{options};
  auto const object = context.open(file.path());

  struct ProgressState {
    std::atomic<std::size_t> large_chunks_done{0};
    std::atomic<std::size_t> large_at_small_done{n_large};
    std::atomic<bool> small_started{false};
    std::atomic<bool> small_done{false};
    std::size_t small_bytes{0};
    bool small_ok{false};
  };

  struct SmallReceiver {
    using receiver_concept = stdexec::receiver_t;
    ProgressState* state;
    void set_value(std::size_t n) && noexcept
    {
      state->small_bytes = n;
      state->small_ok    = true;
      state->large_at_small_done.store(state->large_chunks_done.load(std::memory_order_acquire),
                                       std::memory_order_release);
      state->small_done.store(true, std::memory_order_release);
    }
    void set_error(std::exception_ptr) && noexcept
    {
      state->small_done.store(true, std::memory_order_release);
    }
    void set_stopped() && noexcept { state->small_done.store(true, std::memory_order_release); }
  };

  ProgressState state;
  auto small_op =
    stdexec::connect(context.read(object, {{0, stride}, small_buf.data()}), SmallReceiver{&state});

  struct CallbackCtx {
    ProgressState* state;
    decltype(small_op)* op;
  } cb_ctx{&state, &small_op};

  // Start `small_op` as soon as the first slice of `large_op` completes (while >200 slices remain
  // queued on the single reactor) and assert `small_op` completes well before `large_op` finishes.
  kx::ReadyChunkCallback const on_ready{
    [](std::span<kx::ReadyChunk const> chunks, void* user) noexcept {
      auto* ctx = static_cast<CallbackCtx*>(user);
      ctx->state->large_chunks_done.fetch_add(chunks.size(), std::memory_order_acq_rel);
      if (!ctx->state->small_started.exchange(true, std::memory_order_acq_rel)) {
        stdexec::start(*ctx->op);
      }
    },
    &cb_ctx};

  auto large_op = kvikio::test::start(context.batch_read(object, large_slices, {}, on_ready));
  auto const& large_res = large_op.wait();
  ASSERT_TRUE(large_res.succeeded()) << large_res.what();
  ASSERT_TRUE(eventually([&] { return state.small_done.load(std::memory_order_acquire); }));
  ASSERT_TRUE(state.small_ok);
  EXPECT_EQ(state.small_bytes, stride);
  EXPECT_EQ(*large_res.value, n_large * stride);
  EXPECT_LT(state.large_at_small_done.load(std::memory_order_acquire), n_large);
  EXPECT_TRUE(holds_pattern(small_buf.data(), 0, stride));
  EXPECT_TRUE(holds_pattern(large_buf.data(), 0, n_large * stride));
}

TEST_F(IoContextTest, invalid_priority_enum_throws_invalid_argument)
{
  PatternFile const file{4096};
  AlignedBuffer buf{4096};
  kx::IoContext context;
  auto const object = context.open(file.path());
  kx::ReadOptions bad_priority;
  bad_priority.priority = static_cast<kx::IoPriority>(99);
  EXPECT_THROW((void)context.read(object, {{0, 4096}, buf.data()}, bad_priority),
               std::invalid_argument);
  std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, 4096}, buf.data()}};
  EXPECT_THROW((void)context.batch_read(object, slices, bad_priority), std::invalid_argument);
}

TEST_F(IoContextTest, concurrent_stop_token_and_start_never_hangs)
{
  // Stress the ReadOp `start_bytes()` / `request_stop()` Dekker pair across 64 zero-sleep rounds.
  constexpr std::size_t bytes = 4096;
  PatternFile const file{bytes};
  AlignedBuffer buf{bytes};
  kx::IoContextOptions options;
  options.io_uring.num_reactors = 1;
  kx::IoContext context{options};
  auto const object = context.open(file.path());

  for (int round = 0; round < 64; ++round) {
    stdexec::inplace_stop_source stop_source;
    std::atomic<int> outcome{0};
    struct Recv {
      using receiver_concept = stdexec::receiver_t;
      stdexec::inplace_stop_token token;
      std::atomic<int>* out;
      auto get_env() const noexcept { return stdexec::prop{stdexec::get_stop_token, token}; }
      void set_value(std::size_t) && noexcept { out->store(1, std::memory_order_release); }
      void set_error(std::exception_ptr) && noexcept { out->store(2, std::memory_order_release); }
      void set_stopped() && noexcept { out->store(3, std::memory_order_release); }
    };
    auto op = stdexec::connect(context.read(object, {{0, bytes}, buf.data()}),
                               Recv{stop_source.get_token(), &outcome});
    std::atomic<bool> go{false};
    std::thread stopper([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      stop_source.request_stop();
    });
    go.store(true, std::memory_order_release);
    stdexec::start(op);
    stopper.join();
    ASSERT_TRUE(eventually([&] { return outcome.load(std::memory_order_acquire) != 0; }))
      << "round " << round;
    int const result = outcome.load(std::memory_order_acquire);
    EXPECT_TRUE(result == 1 || result == 3);
  }
}
