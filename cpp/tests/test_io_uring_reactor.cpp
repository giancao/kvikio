/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box tests for the io_uring reactor (planning, scheduling, priority, and direct I/O
// alignment).

#include <fcntl.h>
#include <poll.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <kvikio/experimental/io_context.hpp>

#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/local_file.hpp"
#include "experimental/request.hpp"
#include "utils/io_test_utils.hpp"
#include "utils/io_uring_test_utils.hpp"

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;
using kvikio::test::AlignedBuffer;
using kvikio::test::pattern_byte;
using kvikio::test::PatternFile;

namespace {

constexpr std::size_t block = 4096;

/// How a test request settled.
struct Settled {
  bool ok{false};
  bool stopped{false};
  std::size_t bytes{0};
  std::error_code code{};
  bool other_error{false};
};

/**
 * @brief A request enqueued directly on a reactor: one node of contiguous host slices.
 *
 * It must outlive the reactor's use of it: declare it before the reactor, or keep it until the
 * reactor shut down (the destructor waits a bounded time for the reactor to drop its node).
 */
class TestRequest final : public kd::RequestCore {
 public:
  using Callback = std::function<void(Settled const&)>;

  /// Slices of @p ranges read into @p destination at the same offsets.
  TestRequest(std::shared_ptr<kd::ObjectImpl const> object,
              std::vector<kx::ByteRange> const& ranges,
              std::uint8_t* destination,
              kx::IoPriority priority     = kx::IoPriority::HIGH,
              kd::SliceObserver* observer = nullptr)
    : _object{std::move(object)}
  {
    std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
    for (auto const& r : ranges) {
      targets.emplace_back(r, destination + r.offset);
    }
    init(targets, priority, observer);
  }

  /// Slices of @p targets (range, destination).
  TestRequest(std::shared_ptr<kd::ObjectImpl const> object,
              std::vector<std::pair<kx::ByteRange, std::uint8_t*>> const& targets,
              kx::IoPriority priority     = kx::IoPriority::HIGH,
              kd::SliceObserver* observer = nullptr)
    : _object{std::move(object)}
  {
    init(targets, priority, observer);
  }

  /// One slice of chunks.
  TestRequest(std::shared_ptr<kd::ObjectImpl const> object,
              kx::ByteRange slice,
              std::span<kx::HostChunk const> chunks,
              kx::IoPriority priority     = kx::IoPriority::HIGH,
              kd::SliceObserver* observer = nullptr)
    : _object{std::move(object)}
  {
    _slices.push_back(kx::ReadSlice{slice, nullptr, chunks});
    finish_init(priority, observer);
  }

  ~TestRequest()
  {
    if (_enqueued) {
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
      while (!_settled.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
    }
  }

  void on_settled(Callback cb) { _callback = std::move(cb); }

  void enqueue_on(kd::IoUringReactor& reactor)
  {
    _enqueued = true;
    reactor.enqueue(&_node);
  }

  [[nodiscard]] std::optional<Settled> wait(std::chrono::seconds timeout = std::chrono::seconds{30})
  {
    if (_future.wait_for(timeout) != std::future_status::ready) return std::nullopt;
    return _future.get();
  }

  void stop() noexcept { request_stop(); }

 protected:
  void resolved(std::exception_ptr error, bool stopped) noexcept override
  {
    Settled result;
    result.stopped = stopped;
    if (!stopped && error == nullptr) {
      result.ok    = true;
      result.bytes = bytes_requested();
    } else if (error != nullptr) {
      try {
        std::rethrow_exception(error);
      } catch (std::system_error const& e) {
        result.code = e.code();
      } catch (...) {
        result.other_error = true;
      }
    }
    if (_callback) _callback(result);
    _settled.store(true, std::memory_order_release);
    _promise.set_value(result);
  }

 private:
  void init(std::vector<std::pair<kx::ByteRange, std::uint8_t*>> const& targets,
            kx::IoPriority priority,
            kd::SliceObserver* observer)
  {
    for (auto const& [r, destination] : targets) {
      _slices.push_back(kx::ReadSlice{r, destination});
    }
    finish_init(priority, observer);
  }

  void finish_init(kx::IoPriority priority, kd::SliceObserver* observer)
  {
    std::size_t bytes     = 0;
    std::size_t non_empty = 0;
    for (auto const& slice : _slices) {
      if (slice.range.size == 0) continue;
      bytes += slice.range.size;
      ++non_empty;
    }
    reset_core(bytes, 1);
    _node.init(*this,
               *_object,
               observer,
               _slices.data(),
               0,
               _slices.size(),
               bytes,
               non_empty,
               priority == kx::IoPriority::AUTO ? kx::IoPriority::HIGH : priority);
    _future = _promise.get_future();
  }

  std::shared_ptr<kd::ObjectImpl const> _object;
  std::vector<kx::ReadSlice> _slices;
  kd::RequestNode _node;
  bool _enqueued{false};
  std::atomic<bool> _settled{false};
  std::promise<Settled> _promise;
  std::future<Settled> _future;
  Callback _callback;
};

/// A started reactor with @p slices_per_pass and @p low_service_interval.
class TestReactor {
 public:
  explicit TestReactor(std::size_t slices_per_pass,
                       std::size_t low_service_interval = kx::IoUringOptions{}.low_service_interval,
                       std::size_t submission_cap       = 0)
    : _reactor{kd::ReactorConfig{true, slices_per_pass, low_service_interval, submission_cap},
               "test-reactor"}
  {
    _reactor.start();
  }
  ~TestReactor() { _reactor.shutdown(); }

  [[nodiscard]] kd::IoUringReactor& get() noexcept { return _reactor; }

 private:
  kd::IoUringReactor _reactor;
};

[[nodiscard]] std::shared_ptr<kd::ObjectImpl const> open(PatternFile const& file)
{
  return kd::LocalFile::open_read(file.path(), true);
}

/// One contiguous slice per element; odd slices of a ragged layout are unaligned at both ends.
[[nodiscard]] std::vector<kx::ByteRange> slice_ranges(std::size_t count,
                                                      std::size_t stride,
                                                      bool ragged)
{
  std::vector<kx::ByteRange> out;
  for (std::size_t i = 0; i < count; ++i) {
    std::size_t const head = ragged && (i % 2 == 1) ? 7 : 0;
    std::size_t const tail = ragged && (i % 2 == 1) ? 5 : 0;
    out.push_back(kx::ByteRange{i * stride + head, stride - head - tail});
  }
  return out;
}

/**
 * Holds reactor workers inside a slice observer until released, so a test can fill a reactor's
 * queue while its worker provably takes nothing from it. Gives up after 30 s.
 */
class WorkerPlug final : public kd::SliceObserver {
 public:
  ~WorkerPlug() { release(); }

  void on_slice_progress(std::size_t,
                         kx::ReadSlice const&,
                         kx::ByteRange,
                         std::span<std::uint32_t const>,
                         bool) noexcept override
  {
    _entered.fetch_add(1);
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!_released.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }

  [[nodiscard]] bool wait_held(std::size_t count) const
  {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (_entered.load() < count) {
      if (std::chrono::steady_clock::now() >= deadline) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
  }

  void release() noexcept { _released.store(true); }

 private:
  std::atomic<std::size_t> _entered{0};
  std::atomic<bool> _released{false};
};

template <class Predicate>
bool eventually(Predicate predicate, std::chrono::seconds timeout = std::chrono::seconds{10})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::yield();
  }
  return true;
}

class ReactorTest : public ::testing::Test {
 protected:
  void SetUp() override { KVIKIO_SKIP_WITHOUT_IO_URING(); }
};

}  // namespace

// -------------------------------------------------------------------------------------------------
// Planning helpers

TEST(ReactorHelpers, direct_io_validation_covers_the_entire_readv)
{
  AlignedBuffer first{2 * block};
  AlignedBuffer second{block};
  std::array<iovec, 2> buffers{iovec{first.data(), 2 * block}, iovec{second.data(), block}};
  kd::DirectIoAlignment const page{4096, 4096, true};

  EXPECT_TRUE(kd::is_direct_io_compatible(kx::ByteRange{0, 3 * block}, buffers, page));
  EXPECT_FALSE(kd::is_direct_io_compatible(kx::ByteRange{1, 3 * block}, buffers, page));
  EXPECT_FALSE(kd::is_direct_io_compatible(kx::ByteRange{0, 3 * block - 1}, buffers, page));
  buffers[1].iov_base = second.data() + 1;
  EXPECT_FALSE(kd::is_direct_io_compatible(kx::ByteRange{0, 3 * block}, buffers, page));
  buffers[1].iov_base = second.data();
  buffers[1].iov_len -= 1;
  EXPECT_FALSE(kd::is_direct_io_compatible(kx::ByteRange{0, 3 * block - 1}, buffers, page));

  // The file's own alignment decides: 512-byte offsets with 4-byte buffers pass where 4 KiB fails,
  // and a file without direct I/O never qualifies.
  std::array<iovec, 1> small{iovec{first.data() + 4, 1024}};
  EXPECT_TRUE(kd::is_direct_io_compatible(
    kx::ByteRange{512, 1024}, small, kd::DirectIoAlignment{4, 512, true}));
  EXPECT_FALSE(kd::is_direct_io_compatible(kx::ByteRange{512, 1024}, small, page));
  std::array<iovec, 1> whole{iovec{first.data(), block}};
  EXPECT_FALSE(kd::is_direct_io_compatible(
    kx::ByteRange{0, block}, whole, kd::DirectIoAlignment{0, 0, false}));
}

TEST(ReactorHelpers, falls_back_when_odirect_is_unavailable_or_rejected)
{
  EXPECT_TRUE(kd::direct_io_available(true, 3));
  EXPECT_FALSE(kd::direct_io_available(false, 3));
  EXPECT_FALSE(kd::direct_io_available(true, -1));
  EXPECT_TRUE(kd::is_direct_io_runtime_error(EINVAL));
  EXPECT_TRUE(kd::is_direct_io_runtime_error(EOPNOTSUPP));
  EXPECT_FALSE(kd::is_direct_io_runtime_error(EIO));
}

TEST(ReactorHelpers, readv_resume_preserves_byte_order_after_short_reads)
{
  std::array<std::uint8_t, 600> storage{};
  std::array<iovec, 3> source{
    iovec{storage.data(), 100}, iovec{storage.data() + 100, 200}, iovec{storage.data() + 300, 300}};
  std::vector<iovec> remaining;

  kd::fill_remaining_iovecs(source, 100, remaining);  // an iovec boundary
  ASSERT_EQ(remaining.size(), 2);
  EXPECT_EQ(remaining[0].iov_base, storage.data() + 100);
  EXPECT_EQ(remaining[0].iov_len, 200);

  kd::fill_remaining_iovecs(source, 150, remaining);  // inside an iovec
  ASSERT_EQ(remaining.size(), 2);
  EXPECT_EQ(remaining[0].iov_base, storage.data() + 150);
  EXPECT_EQ(remaining[0].iov_len, 150);
  EXPECT_EQ(remaining[1].iov_base, storage.data() + 300);
  EXPECT_EQ(remaining[1].iov_len, 300);

  kd::fill_remaining_iovecs(source, 600, remaining);  // all consumed
  EXPECT_TRUE(remaining.empty());
}

TEST(ReactorHelpers, a_read_sqe_asks_for_at_most_one_gib)
{
  EXPECT_EQ(kd::read_sqe_length(block), block);
  // Cast to the SQE's 32 bits, a 4 GiB host chunk would ask for 0 bytes and read as EOF.
  EXPECT_EQ(kd::read_sqe_length(std::size_t{4} << 30), 1U << 30);
  EXPECT_EQ(kd::read_sqe_length((std::size_t{4} << 30) + block), 1U << 30);
}

TEST(ReactorHelpers, init_failures_explain_the_likely_cause)
{
  auto const eperm = kd::IoUringReactor::init_error_hint(EPERM);
  EXPECT_EQ(eperm.find("Operation not permitted"), std::string::npos);
  EXPECT_NE(eperm.find("seccomp"), std::string::npos);
  EXPECT_NE(eperm.find("kernel.io_uring_disabled"), std::string::npos);
  std::system_error const wrapped{std::error_code{EPERM, std::generic_category()}, eperm};
  std::string const what{wrapped.what()};
  auto const first = what.find("Operation not permitted");
  ASSERT_NE(first, std::string::npos);
  EXPECT_EQ(what.find("Operation not permitted", first + 1), std::string::npos);
  EXPECT_NE(kd::IoUringReactor::init_error_hint(ENOSYS).find("does not provide io_uring"),
            std::string::npos);
  EXPECT_NE(kd::IoUringReactor::init_error_hint(ENOMEM).find("RLIMIT_MEMLOCK"), std::string::npos);
}

// -------------------------------------------------------------------------------------------------
// Operations settle exactly once, observer first

namespace {

/// Records what each observer call saw and the credits left at that moment.
class RecordingObserver final : public kd::SliceObserver {
 public:
  explicit RecordingObserver(kd::RequestCore const& core) : _core{core} {}
  void on_slice_progress(std::size_t,
                         kx::ReadSlice const&,
                         kx::ByteRange done,
                         std::span<std::uint32_t const> chunks,
                         bool success) noexcept override
  {
    calls.push_back({done,
                     std::vector<std::uint32_t>(chunks.begin(), chunks.end()),
                     success,
                     _core.tasks_remaining()});
  }
  struct Call {
    kx::ByteRange done;
    std::vector<std::uint32_t> chunks;
    bool success;
    std::size_t credits;
  };
  std::vector<Call> calls;

 private:
  kd::RequestCore const& _core;
};

}  // namespace

TEST(ReactorOps, the_observer_runs_once_and_before_the_credit_is_settled)
{
  PatternFile const file{block};
  auto const object = open(file);
  AlignedBuffer buffer{block};
  TestRequest request{object, std::vector<kx::ByteRange>{{0, block}}, buffer.data()};
  RecordingObserver observer{request};

  kd::IoUringOp op;
  kx::ReadSlice const slice{{0, block}, buffer.data()};
  op.coordinator = &request;
  op.observer    = &observer;
  op.slice       = &slice;
  op.io_range    = kx::ByteRange{0, block};
  op.chunks.push_back(3);
  op.finish_success();
  op.finish_success();
  op.finish_error(std::make_error_code(std::errc::io_error));

  ASSERT_EQ(observer.calls.size(), 1);
  EXPECT_TRUE(observer.calls[0].success);
  EXPECT_EQ(observer.calls[0].credits, 1);
  EXPECT_EQ(observer.calls[0].chunks, std::vector<std::uint32_t>{3});
  auto const result = request.wait();
  ASSERT_TRUE(result && result->ok);
  EXPECT_EQ(result->bytes, block);
}

TEST(ReactorOps, physical_expansion_publishes_chunks_independently)
{
  PatternFile const file{2 * block};
  auto const object = open(file);
  AlignedBuffer buffer{2 * block};
  TestRequest request{object, std::vector<kx::ByteRange>{{0, 2 * block}}, buffer.data()};
  request.add_tasks(1);  // the slice became two operations
  RecordingObserver observer{request};
  kx::ReadSlice const slice{{0, 2 * block}, buffer.data()};

  kd::IoUringOp first;
  kd::IoUringOp second;
  for (auto* op : {&first, &second}) {
    op->coordinator = &request;
    op->observer    = &observer;
    op->slice       = &slice;
  }
  first.chunks.push_back(0);
  second.chunks.push_back(1);
  first.finish_success();
  EXPECT_EQ(request.tasks_remaining(), 1);
  ASSERT_EQ(observer.calls.size(), 1);
  EXPECT_EQ(observer.calls[0].chunks, std::vector<std::uint32_t>{0});
  second.finish_success();
  ASSERT_EQ(observer.calls.size(), 2);
  EXPECT_EQ(observer.calls[1].chunks, std::vector<std::uint32_t>{1});
  auto const result = request.wait();
  ASSERT_TRUE(result && result->ok);
  EXPECT_EQ(result->bytes, 2 * block);
}

// -------------------------------------------------------------------------------------------------
// Reactor admission and short reads

TEST_F(ReactorTest, cancels_rejected_work_outside_the_enqueue_lock)
{
  // A rejected node's cancellation resolves its request inline, and the resolution may submit
  // another request on the same reactor: enqueue() must have released its lock by then, or the
  // re-entry deadlocks on this thread.
  PatternFile const file{block};
  auto const object = open(file);
  auto buffer       = std::make_shared<AlignedBuffer>(block);
  auto finished     = std::make_shared<std::promise<std::pair<Settled, Settled>>>();
  auto watchdog     = finished->get_future();
  std::thread([object, buffer, finished] {
    kd::IoUringReactor reactor{kd::ReactorConfig{}, ""};
    reactor.start();
    reactor.shutdown();
    auto inner =
      std::make_unique<TestRequest>(object, std::vector<kx::ByteRange>{{0, 1}}, buffer->data());
    TestRequest outer{object, std::vector<kx::ByteRange>{{0, 1}}, buffer->data()};
    outer.on_settled([&](Settled const&) { inner->enqueue_on(reactor); });
    outer.enqueue_on(reactor);
    auto const a = outer.wait();
    auto const b = inner->wait();
    finished->set_value({a.value_or(Settled{}), b.value_or(Settled{})});
  }).detach();
  ASSERT_EQ(watchdog.wait_for(std::chrono::seconds{5}), std::future_status::ready);
  auto const [outer, inner] = watchdog.get();
  EXPECT_TRUE(outer.stopped);
  EXPECT_TRUE(inner.stopped);
}

TEST_F(ReactorTest, short_reads_resume_at_the_first_undelivered_byte)
{
  // Cap syscalls to 3000 bytes to force multi-part short-read resumption on contiguous and
  // chunked targets.
  constexpr std::size_t total = 64 * 1024;
  PatternFile const file{total};
  auto const object = open(file);
  AlignedBuffer contiguous{total};
  AlignedBuffer chunked{total};
  std::vector<kx::HostChunk> chunks;
  for (std::size_t at = 0; at < total; at += 10000) {
    chunks.push_back(
      kx::HostChunk{{at, std::min<std::size_t>(10000, total - at)}, chunked.data() + at, at});
  }
  {
    TestRequest whole{object, std::vector<kx::ByteRange>{{0, total}}, contiguous.data()};
    TestRequest pieces{object, kx::ByteRange{0, total}, chunks};
    TestReactor reactor{4, kx::IoUringOptions{}.low_service_interval, 3000};
    whole.enqueue_on(reactor.get());
    pieces.enqueue_on(reactor.get());
    auto const a = whole.wait();
    auto const b = pieces.wait();
    ASSERT_TRUE(a && a->ok);
    ASSERT_TRUE(b && b->ok);
    EXPECT_EQ(a->bytes, total);
    EXPECT_EQ(b->bytes, total);
    // More system calls than operations were submitted.
    EXPECT_GT(reactor.get().take_gauges().bytes_submitted, 0);
  }
  EXPECT_TRUE(kvikio::test::holds_pattern(contiguous.data(), 0, total));
  EXPECT_TRUE(kvikio::test::holds_pattern(chunked.data(), 0, total));
}

// -------------------------------------------------------------------------------------------------
// slices_per_pass

TEST_F(ReactorTest, slices_per_pass_sets_how_deep_a_single_request_queues)
{
  constexpr std::size_t n_slices = 64;
  constexpr std::size_t stride   = 64UL << 10;
  PatternFile const file{n_slices * stride};
  auto const ranges = slice_ranges(n_slices, stride, false);

  auto max_inflight = [&](std::size_t slices_per_pass) {
    AlignedBuffer destination{n_slices * stride};
    TestRequest request{open(file), ranges, destination.data()};
    TestReactor reactor{slices_per_pass};
    request.enqueue_on(reactor.get());
    auto const result = request.wait();
    EXPECT_TRUE(result && result->ok && result->bytes == n_slices * stride);
    return reactor.get().take_gauges().max_inflight_ops;
  };
  EXPECT_LE(max_inflight(1), 2);   // one read per pass, then a wait
  EXPECT_GE(max_inflight(8), 8);   // eight reads in the first pass
  EXPECT_GE(max_inflight(0), 32);  // no cap: the first pass fills the free slots
}

TEST_F(ReactorTest, slices_per_pass_holds_while_a_read_outlasts_the_poll_interval)
{
  // Non-completion eventfd wakeups must not expand additional passes; a pipe makes the slow read
  // deterministic.
  constexpr std::size_t n_slices = 8;
  constexpr std::size_t stride   = 4UL << 10;
  constexpr std::size_t total    = n_slices * stride;
  static_assert(stride <= PIPE_BUF, "a slice must be one atomic pipe write");

  std::array<int, 2> ends{-1, -1};
  ASSERT_EQ(::pipe2(ends.data(), O_CLOEXEC), 0);
  kd::FileDescriptor const reader{ends[0]};
  kd::FileDescriptor write_end{ends[1]};
  kd::FileDescriptor read_end{::fcntl(reader.get(), F_DUPFD_CLOEXEC, 0)};
  ASSERT_TRUE(read_end);
  // Only the write end is nonblocking: io_uring completes reads of an O_NONBLOCK pipe with EAGAIN.
  ASSERT_EQ(::fcntl(write_end.get(), F_SETFL, ::fcntl(write_end.get(), F_GETFL) | O_NONBLOCK), 0);

  // A pipe stats as empty: name the size the slices read. Not seekable: every slice reads {0,
  // stride}, each into its own part of the destination.
  auto object = std::make_shared<kd::LocalFile const>("pipe",
                                                      std::move(read_end),
                                                      kd::FileDescriptor{},
                                                      total,
                                                      "",
                                                      kd::DirectIoAlignment{0, 0, false});
  AlignedBuffer destination{total};
  std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
  for (std::size_t i = 0; i < n_slices; ++i) {
    targets.emplace_back(kx::ByteRange{0, stride}, destination.data() + i * stride);
  }
  TestRequest request{object, targets};
  TestReactor reactor{1};
  // Closing the write end before the reactor shuts down settles a read still waiting with EOF.
  struct CloseOnExit {
    kd::FileDescriptor& fd;
    ~CloseOnExit() { fd = kd::FileDescriptor{}; }
  } const close_writer{write_end};
  request.enqueue_on(reactor.get());

  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().max_inflight_ops == 1; }));
  // Actively fire non-completion `eventfd` wakeups while the slow pipe read stays in-flight and
  // verify spurious wakeups never expand additional `slices_per_pass` passes.
  for (int i = 0; i < 10; ++i) {
    reactor.get().wake();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(reactor.get().take_gauges().max_inflight_ops, 1);

  for (std::size_t i = 0; i < n_slices; ++i) {
    std::vector<std::uint8_t> const slice(stride, static_cast<std::uint8_t>(i + 1));
    std::span<std::uint8_t const> bytes{slice};
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!bytes.empty() && std::chrono::steady_clock::now() < deadline) {
      auto const written = ::write(write_end.get(), bytes.data(), bytes.size());
      if (written > 0) {
        bytes = bytes.subspan(static_cast<std::size_t>(written));
      } else {
        pollfd entry{write_end.get(), POLLOUT, 0};
        (void)::poll(&entry, 1, 10);
      }
    }
    ASSERT_TRUE(bytes.empty());
  }
  auto const result = request.wait();
  ASSERT_TRUE(result && result->ok);
  EXPECT_EQ(result->bytes, total);
  EXPECT_LE(reactor.get().take_gauges().max_inflight_ops, 2);
  std::vector<std::uint8_t> fills;
  for (std::size_t i = 0; i < n_slices; ++i) {
    auto const* slice = destination.data() + i * stride;
    EXPECT_TRUE(std::all_of(slice, slice + stride, [&](std::uint8_t b) { return b == *slice; }));
    fills.push_back(*slice);
  }
  std::sort(fills.begin(), fills.end());
  for (std::size_t i = 0; i < n_slices; ++i) {
    EXPECT_EQ(fills[i], static_cast<std::uint8_t>(i + 1));
  }
}

TEST_F(ReactorTest, slices_per_pass_never_changes_the_bytes_read)
{
  // More slices than slots, so the steady state (refilling freed slots) runs too; odd slices are
  // unaligned and take the page cache while their neighbours may use O_DIRECT.
  constexpr std::size_t n_slices   = 200;
  constexpr std::size_t stride     = 64UL << 10;
  constexpr std::size_t total      = n_slices * stride;
  constexpr std::uint8_t untouched = 0xA5;
  PatternFile const file{total};
  auto const ranges    = slice_ranges(n_slices, stride, true);
  std::size_t expected = 0;
  for (auto const& r : ranges) {
    expected += r.size;
  }
  for (std::size_t const slices_per_pass : {std::size_t{1}, std::size_t{8}, std::size_t{0}}) {
    SCOPED_TRACE(slices_per_pass);
    AlignedBuffer destination{total, untouched};
    TestRequest request{open(file), ranges, destination.data()};
    TestReactor reactor{slices_per_pass};
    request.enqueue_on(reactor.get());
    auto const result = request.wait();
    ASSERT_TRUE(result && result->ok);
    EXPECT_EQ(result->bytes, expected);
    std::size_t wrong = 0;
    std::size_t next  = 0;
    auto const* bytes = destination.data();
    for (auto const& r : ranges) {
      for (; next < r.offset; ++next) {
        wrong += bytes[next] != untouched ? 1 : 0;
      }
      for (; next < r.end(); ++next) {
        wrong += bytes[next] != pattern_byte(next) ? 1 : 0;
      }
    }
    for (; next < total; ++next) {
      wrong += bytes[next] != untouched ? 1 : 0;
    }
    EXPECT_EQ(wrong, 0);
  }
}

TEST_F(ReactorTest, shutdown_settles_a_large_active_request_with_an_uncapped_pass)
{
  // 65536 x 4 KiB slices (256 MiB, cycling over a 4 MiB file) take far longer to expand than it
  // takes to shut down, so the request is still active then.
  constexpr std::size_t file_bytes = 4UL << 20;
  constexpr std::size_t n_slices   = 65536;
  PatternFile const file{file_bytes};
  AlignedBuffer destination{n_slices * block};
  std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
  for (std::size_t i = 0; i < n_slices; ++i) {
    targets.emplace_back(kx::ByteRange{(i % (file_bytes / block)) * block, block},
                         destination.data() + i * block);
  }
  TestRequest request{open(file), targets};
  auto reactor = std::make_unique<TestReactor>(0);
  request.enqueue_on(reactor->get());
  ASSERT_TRUE(eventually([&] { return reactor->get().take_gauges().requests_started != 0; }));
  reactor->get().shutdown();
  auto const result = request.wait(std::chrono::seconds{0});
  ASSERT_TRUE(result);  // the shutdown settled everything the worker owned
  EXPECT_TRUE(result->ok || result->stopped);
  EXPECT_EQ(reactor->get().queued_bytes(), 0);
}

// -------------------------------------------------------------------------------------------------
// Priority

TEST_F(ReactorTest, parks_an_active_low_request_for_a_high_one_and_resumes_it)
{
  constexpr std::size_t n_slices = 512;
  constexpr std::size_t stride   = 64UL << 10;
  constexpr std::size_t total    = n_slices * stride;
  PatternFile const file{total};
  auto const ranges = slice_ranges(n_slices, stride, false);
  AlignedBuffer low_dst{total};
  AlignedBuffer high_dst{total};
  TestRequest low{open(file), ranges, low_dst.data(), kx::IoPriority::LOW};
  TestRequest high{open(file), std::vector<kx::ByteRange>{ranges.back()}, high_dst.data()};
  TestReactor reactor{1};
  low.enqueue_on(reactor.get());
  // Wait until the worker took the low request, so the high one has something to preempt.
  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().requests_started != 0; }));
  high.enqueue_on(reactor.get());

  auto const h = high.wait();
  auto const l = low.wait();
  ASSERT_TRUE(h && h->ok);
  ASSERT_TRUE(l && l->ok);
  EXPECT_EQ(l->bytes, total);
  EXPECT_GE(reactor.get().take_gauges().preemptions, 1);
  EXPECT_TRUE(kvikio::test::holds_pattern(low_dst.data(), 0, total));
  EXPECT_TRUE(kvikio::test::holds_pattern(
    high_dst.data() + ranges.back().offset, ranges.back().offset, stride));
}

namespace {

struct LowVsHighOutcome {
  bool low_ok{false};
  std::size_t highs_before_low{0};  ///< high requests done when the low one completed
  std::uint64_t grants{0};
};

/**
 * Queue @p n_high high requests and then one low request on a reactor expanding one slice per pass,
 * all while its worker is held, so the worker first sees the whole high backlog with the low
 * request behind it. Report how many high requests finished before the low one.
 */
LowVsHighOutcome race_low_against_high_backlog(std::size_t low_service_interval,
                                               std::size_t n_low_slices,
                                               std::size_t n_high,
                                               std::size_t high_slices)
{
  constexpr std::size_t stride = 64UL << 10;
  std::size_t const n_slices   = n_low_slices + high_slices;
  PatternFile const file{n_slices * stride};
  auto const all = slice_ranges(n_slices, stride, false);
  std::vector<kx::ByteRange> const low_ranges(
    all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n_low_slices));
  std::vector<kx::ByteRange> const high_ranges(
    all.begin() + static_cast<std::ptrdiff_t>(n_low_slices), all.end());
  auto const object = open(file);

  AlignedBuffer low_dst{n_slices * stride};
  std::size_t const high_req_bytes = high_slices * stride;
  AlignedBuffer high_dsts{n_high * high_req_bytes};
  AlignedBuffer plug_dst{block};
  std::atomic<std::size_t> highs_done{0};
  std::atomic<std::size_t> highs_before_low{0};
  std::atomic<bool> low_done{false};
  std::atomic<bool> low_ok{false};
  WorkerPlug plug;
  TestRequest plugged{
    object, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};
  std::vector<std::unique_ptr<TestRequest>> highs;
  for (std::size_t i = 0; i < n_high; ++i) {
    std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
    targets.reserve(high_ranges.size());
    auto* const base = high_dsts.data() + i * high_req_bytes;
    for (std::size_t s = 0; s < high_ranges.size(); ++s) {
      targets.emplace_back(high_ranges[s], base + s * stride);
    }
    highs.push_back(std::make_unique<TestRequest>(object, targets));
    highs.back()->on_settled([&](Settled const&) { highs_done.fetch_add(1); });
  }
  TestRequest low{object, low_ranges, low_dst.data(), kx::IoPriority::LOW};
  low.on_settled([&](Settled const& settled) {
    highs_before_low.store(highs_done.load());
    low_ok.store(settled.ok);
    low_done.store(true);
  });

  TestReactor reactor{1, low_service_interval};
  plugged.enqueue_on(reactor.get());
  EXPECT_TRUE(plug.wait_held(1));
  for (auto& high : highs) {
    high->enqueue_on(reactor.get());
  }
  low.enqueue_on(reactor.get());
  EXPECT_EQ(reactor.get().take_gauges().queued_requests, n_high + 1);
  plug.release();
  EXPECT_TRUE(eventually([&] { return low_done.load() && highs_done.load() == n_high; },
                         std::chrono::seconds{30}));
  EXPECT_TRUE(kvikio::test::holds_pattern(low_dst.data(), 0, n_low_slices * stride));
  return {low_ok.load(), highs_before_low.load(), reactor.get().take_gauges().low_service_grants};
}

}  // namespace

TEST(ReactorConfig, low_service_interval_defaults_to_bounded_service)
{
  EXPECT_EQ(kx::IoUringOptions{}.low_service_interval, 4);
  EXPECT_EQ(kx::IoUringOptions{}.slices_per_pass, 4);
}

TEST_F(ReactorTest, grants_a_waiting_low_request_bounded_service_under_a_high_backlog)
{
  constexpr std::size_t interval = 4;
  constexpr std::size_t n_low    = 4;
  constexpr std::size_t n_high   = 64;
  auto const outcome             = race_low_against_high_backlog(interval, n_low, n_high, 8);
  EXPECT_TRUE(outcome.low_ok);
  EXPECT_GE(outcome.grants, 1);
  // At most n_low * interval high starts precede the low request's last grant (plus the one that
  // preempted it), with a few more already in flight while its last slice completed.
  EXPECT_LE(outcome.highs_before_low, n_low * (interval + 1) + 4);
  EXPECT_LT(outcome.highs_before_low, n_high);
}

TEST_F(ReactorTest, low_service_interval_zero_keeps_priority_strict)
{
  constexpr std::size_t n_high = 64;
  auto const outcome           = race_low_against_high_backlog(0, 4, n_high, 8);
  EXPECT_TRUE(outcome.low_ok);
  EXPECT_EQ(outcome.grants, 0);
  EXPECT_GE(outcome.highs_before_low, n_high / 2);
}

TEST_F(ReactorTest, a_read_waiting_on_low_work_completes_while_high_traffic_continues)
{
  // A demand read blocks on an in-flight prefetch (a low request) while other demand (high) reads
  // keep arriving without a gap; under strict priority the wait would never end.
  constexpr std::size_t stride      = 64UL << 10;
  constexpr std::size_t n_low       = 32;
  constexpr std::size_t high_slices = 4;
  constexpr std::size_t max_backlog = 32;
  constexpr std::size_t n_slices    = n_low + high_slices;
  PatternFile const file{n_slices * stride};
  auto const all = slice_ranges(n_slices, stride, false);
  std::vector<kx::ByteRange> const low_ranges(all.begin(), all.begin() + n_low);
  std::vector<kx::ByteRange> const high_ranges(all.begin() + n_low, all.end());
  auto const object = open(file);
  AlignedBuffer low_dst{n_slices * stride};
  constexpr std::size_t high_req_bytes = high_slices * stride;
  AlignedBuffer high_pool{max_backlog * high_req_bytes};
  std::vector<std::size_t> free_bufs;
  free_bufs.reserve(max_backlog);
  for (std::size_t i = 0; i < max_backlog; ++i) {
    free_bufs.push_back(i);
  }

  std::atomic<std::size_t> highs_issued{0};
  std::atomic<std::size_t> highs_done{0};
  std::mutex highs_mutex;
  std::vector<std::unique_ptr<TestRequest>> highs;
  TestRequest prefetch{object, low_ranges, low_dst.data(), kx::IoPriority::LOW};
  TestReactor reactor{1};
  prefetch.enqueue_on(reactor.get());
  std::optional<Settled> waited;
  {
    std::jthread traffic([&](std::stop_token const& stop) {
      while (!stop.stop_requested()) {
        std::size_t buf_idx = max_backlog;
        {
          std::lock_guard lock(highs_mutex);
          if (!free_bufs.empty()) {
            buf_idx = free_bufs.back();
            free_bufs.pop_back();
          }
        }
        if (buf_idx == max_backlog) {
          std::this_thread::yield();
          continue;
        }
        std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
        targets.reserve(high_ranges.size());
        auto* const base = high_pool.data() + buf_idx * high_req_bytes;
        for (std::size_t s = 0; s < high_ranges.size(); ++s) {
          targets.emplace_back(high_ranges[s], base + s * stride);
        }
        highs_issued.fetch_add(1);
        auto high = std::make_unique<TestRequest>(object, targets);
        high->on_settled([&, buf_idx](Settled const&) {
          {
            std::lock_guard lock(highs_mutex);
            free_bufs.push_back(buf_idx);
          }
          highs_done.fetch_add(1);
        });
        auto* raw = high.get();
        {
          std::lock_guard lock(highs_mutex);
          highs.push_back(std::move(high));
        }
        raw->enqueue_on(reactor.get());
      }
    });
    waited = prefetch.wait();
  }
  auto const highs_while_waiting = highs_done.load();
  ASSERT_TRUE(
    eventually([&] { return highs_done.load() == highs_issued.load(); }, std::chrono::seconds{30}));
  ASSERT_TRUE(waited && waited->ok);
  EXPECT_EQ(waited->bytes, n_low * stride);
  EXPECT_GT(highs_while_waiting, 0);
  EXPECT_GE(reactor.get().take_gauges().low_service_grants, 1);
}

TEST_F(ReactorTest, cancels_a_parked_low_request_that_was_stopped)
{
  // Strict priority and a long high request keep the low request parked; stopping it must settle
  // it without waiting for the high tier to drain, and without disturbing the high request.
  constexpr std::size_t n_slices = 512;
  constexpr std::size_t stride   = 64UL << 10;
  constexpr std::size_t total    = n_slices * stride;
  PatternFile const file{total};
  auto const ranges = slice_ranges(n_slices, stride, false);
  AlignedBuffer low_dst{total};
  AlignedBuffer high_dst{total};
  TestRequest low{open(file), ranges, low_dst.data(), kx::IoPriority::LOW};
  TestRequest high{open(file), ranges, high_dst.data()};
  TestReactor reactor{1, 0};
  low.enqueue_on(reactor.get());
  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().requests_started != 0; }));
  high.enqueue_on(reactor.get());
  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().preemptions != 0; }));
  low.stop();
  auto const l = low.wait(std::chrono::seconds{10});
  ASSERT_TRUE(l);
  EXPECT_TRUE(l->stopped);
  auto const h = high.wait();
  ASSERT_TRUE(h && h->ok);
  EXPECT_TRUE(kvikio::test::holds_pattern(high_dst.data(), 0, total));
  EXPECT_TRUE(eventually([&] { return reactor.get().queued_bytes() == 0; }));
}

TEST_F(ReactorTest, settles_a_stopped_parked_low_request_under_continuous_high_traffic)
{
  // Strict priority and a high stream that never lets the high tier drain: the parked request is
  // never resumed, so only the per-pass check of its state can settle it.
  constexpr std::size_t stride      = 64UL << 10;
  constexpr std::size_t n_low       = 512;
  constexpr std::size_t high_slices = 4;
  constexpr std::size_t max_backlog = 32;
  PatternFile const file{(n_low + high_slices) * stride};
  auto const all = slice_ranges(n_low + high_slices, stride, false);
  std::vector<kx::ByteRange> const low_ranges(all.begin(), all.begin() + n_low);
  std::vector<kx::ByteRange> const high_ranges(all.begin() + n_low, all.end());
  auto const object = open(file);
  AlignedBuffer low_dst{(n_low + high_slices) * stride};
  constexpr std::size_t high_req_bytes = high_slices * stride;
  AlignedBuffer high_pool{max_backlog * high_req_bytes};
  std::vector<std::size_t> free_bufs;
  free_bufs.reserve(max_backlog);
  for (std::size_t i = 0; i < max_backlog; ++i) {
    free_bufs.push_back(i);
  }
  std::atomic<std::size_t> highs_issued{0};
  std::atomic<std::size_t> highs_done{0};
  std::mutex highs_mutex;
  std::vector<std::unique_ptr<TestRequest>> highs;
  TestRequest low{object, low_ranges, low_dst.data(), kx::IoPriority::LOW};
  TestReactor reactor{1, 0};
  low.enqueue_on(reactor.get());
  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().requests_started != 0; }));
  std::optional<Settled> low_result;
  {
    std::jthread traffic([&](std::stop_token const& stop) {
      while (!stop.stop_requested()) {
        std::size_t buf_idx = 0;
        {
          std::lock_guard lock(highs_mutex);
          if (free_bufs.empty()) {
            buf_idx = max_backlog;
          } else {
            buf_idx = free_bufs.back();
            free_bufs.pop_back();
          }
        }
        if (buf_idx == max_backlog) {
          std::this_thread::yield();
          continue;
        }
        std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
        targets.reserve(high_ranges.size());
        auto* const base = high_pool.data() + buf_idx * high_req_bytes;
        for (std::size_t s = 0; s < high_ranges.size(); ++s) {
          targets.emplace_back(high_ranges[s], base + s * stride);
        }
        highs_issued.fetch_add(1);
        auto high = std::make_unique<TestRequest>(object, targets);
        high->on_settled([&, buf_idx](Settled const&) {
          {
            std::lock_guard lock(highs_mutex);
            free_bufs.push_back(buf_idx);
          }
          highs_done.fetch_add(1);
        });
        auto* raw = high.get();
        {
          std::lock_guard lock(highs_mutex);
          highs.push_back(std::move(high));
        }
        raw->enqueue_on(reactor.get());
      }
    });
    EXPECT_TRUE(eventually([&] { return reactor.get().take_gauges().preemptions != 0; }));
    low.stop();
    low_result = low.wait(std::chrono::seconds{10});
  }
  ASSERT_TRUE(low_result);
  EXPECT_TRUE(low_result->stopped);
  EXPECT_TRUE(
    eventually([&] { return highs_done.load() == highs_issued.load(); }, std::chrono::seconds{30}));
}

TEST_F(ReactorTest, shutdown_cancels_a_parked_low_request)
{
  constexpr std::size_t n_slices = 512;
  constexpr std::size_t stride   = 64UL << 10;
  constexpr std::size_t total    = n_slices * stride;
  PatternFile const file{total};
  auto const ranges = slice_ranges(n_slices, stride, false);
  AlignedBuffer low_dst{total};
  AlignedBuffer high_dst{total};
  TestRequest low{open(file), ranges, low_dst.data(), kx::IoPriority::LOW};
  TestRequest high{open(file), ranges, high_dst.data()};
  auto reactor = std::make_unique<TestReactor>(1, 0);
  low.enqueue_on(reactor->get());
  ASSERT_TRUE(eventually([&] { return reactor->get().take_gauges().requests_started != 0; }));
  high.enqueue_on(reactor->get());
  ASSERT_TRUE(eventually([&] { return reactor->get().take_gauges().preemptions != 0; }));
  reactor->get().shutdown();
  auto const low_result  = low.wait(std::chrono::seconds{0});
  auto const high_result = high.wait(std::chrono::seconds{0});
  ASSERT_TRUE(low_result && high_result);
  EXPECT_TRUE(low_result->stopped);
  EXPECT_TRUE(high_result->ok || high_result->stopped);
  EXPECT_EQ(reactor->get().queued_bytes(), 0);
}

// -------------------------------------------------------------------------------------------------
// Dispatch over the reactors of a context

TEST_F(ReactorTest, a_wide_host_read_queues_one_entry_per_target_reactor)
{
  // One entry per target reactor (1 on a single reactor, 2 across a 4-reactor pool via
  // max_dispatch_fanout), replacing queue-level batch splitting with worker-local rotation.
  constexpr std::size_t n_ranges = 20;
  constexpr std::size_t stride   = 64UL << 10;
  PatternFile const file{n_ranges * stride};
  for (auto const [num_reactors, expected_entries] :
       {std::pair<std::size_t, std::uint64_t>{1, 1}, std::pair<std::size_t, std::uint64_t>{4, 2}}) {
    AlignedBuffer destination{n_ranges * stride};
    kx::IoContextOptions options;
    options.io_uring.num_reactors = num_reactors;
    kx::IoContext context{options};
    auto const object = context.open(file.path());
    std::vector<kx::ReadSlice> slices;
    for (auto const& r : slice_ranges(n_ranges, stride, true)) {
      slices.push_back(kx::ReadSlice{r, destination.data() + r.offset});
    }
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    for (auto const& slice : slices) {
      EXPECT_TRUE(
        kvikio::test::holds_pattern(slice.host_buffer, slice.range.offset, slice.range.size));
    }
    EXPECT_TRUE(eventually([&] {
      return kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }) ==
             expected_entries;
    }));
  }
}

TEST_F(ReactorTest, single_large_high_batch_does_not_starve_waiting_low_request)
{
  // With 1 node per request, bounded low service counts high passes (not only new request starts),
  // so one large HIGH batch still grants turns to waiting LOW work.
  constexpr std::size_t n_high_slices = 128;
  constexpr std::size_t n_low_slices  = 4;
  constexpr std::size_t stride        = 64UL << 10;
  PatternFile const file{(n_high_slices + n_low_slices) * stride};
  auto const all = slice_ranges(n_high_slices + n_low_slices, stride, false);
  std::vector<kx::ByteRange> const high_ranges(all.begin(), all.begin() + n_high_slices);
  std::vector<kx::ByteRange> const low_ranges(all.begin() + n_high_slices, all.end());
  auto const object = open(file);

  AlignedBuffer high_dst{(n_high_slices + n_low_slices) * stride};
  AlignedBuffer low_dst{(n_high_slices + n_low_slices) * stride};
  AlignedBuffer plug_dst{block};
  WorkerPlug plug;
  TestRequest plugged{
    object, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};
  TestRequest high{object, high_ranges, high_dst.data(), kx::IoPriority::HIGH};
  TestRequest low{object, low_ranges, low_dst.data(), kx::IoPriority::LOW};

  TestReactor reactor{1, /*low_service_interval=*/4};
  plugged.enqueue_on(reactor.get());
  ASSERT_TRUE(plug.wait_held(1));
  high.enqueue_on(reactor.get());
  low.enqueue_on(reactor.get());
  plug.release();

  auto const low_res  = low.wait();
  auto const high_res = high.wait();
  ASSERT_TRUE(low_res && low_res->ok);
  ASSERT_TRUE(high_res && high_res->ok);
  EXPECT_GE(reactor.get().take_gauges().low_service_grants, 1);
  EXPECT_TRUE(kvikio::test::holds_pattern(
    low_dst.data() + n_high_slices * stride, n_high_slices * stride, n_low_slices * stride));
}

TEST_F(ReactorTest, strict_priority_cancels_queued_low_request_under_continuous_high_traffic)
{
  // Under strict priority (low_service_interval = 0) and continuous HIGH traffic, a never-started
  // LOW request sitting in the worker-local low list is still cancelled promptly on request_stop().
  constexpr std::size_t stride = 64UL << 10;
  constexpr std::size_t n_low  = 16;
  constexpr std::size_t high_slices =
    16;  // 32 * 16 = 512 ops >> 64 slots so _local_high stays full
  constexpr std::size_t max_backlog = 32;
  PatternFile const file{(n_low + high_slices) * stride};
  auto const all = slice_ranges(n_low + high_slices, stride, false);
  std::vector<kx::ByteRange> const low_ranges(all.begin(), all.begin() + n_low);
  std::vector<kx::ByteRange> const high_ranges(all.begin() + n_low, all.end());
  auto const object = open(file);

  AlignedBuffer low_dst{(n_low + high_slices) * stride};
  constexpr std::size_t high_req_bytes = high_slices * stride;
  AlignedBuffer high_pool{max_backlog * high_req_bytes};
  std::vector<std::size_t> free_bufs;
  free_bufs.reserve(max_backlog);
  for (std::size_t i = 0; i < max_backlog; ++i) {
    free_bufs.push_back(i);
  }
  AlignedBuffer plug_dst{block};
  WorkerPlug plug;
  TestRequest plugged{
    object, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};
  TestRequest low{object, low_ranges, low_dst.data(), kx::IoPriority::LOW};

  std::atomic<std::size_t> highs_issued{0};
  std::atomic<std::size_t> highs_done{0};
  std::mutex highs_mutex;
  std::vector<std::unique_ptr<TestRequest>> highs;

  auto make_high_targets = [&](std::size_t buf_idx) {
    std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
    targets.reserve(high_ranges.size());
    auto* const base = high_pool.data() + buf_idx * high_req_bytes;
    for (std::size_t s = 0; s < high_ranges.size(); ++s) {
      targets.emplace_back(high_ranges[s], base + s * stride);
    }
    return targets;
  };

  TestReactor reactor{1, /*low_service_interval=*/0};
  plugged.enqueue_on(reactor.get());
  ASSERT_TRUE(plug.wait_held(1));

  // Queue initial HIGH work ahead of LOW, start the HIGH traffic thread while the plug is still
  // held so HIGH traffic is already active before releasing the plug, then verify stopping LOW
  // settles it promptly.
  for (std::size_t i = 0; i < 8; ++i) {
    std::size_t buf_idx = 0;
    {
      std::lock_guard lock(highs_mutex);
      buf_idx = free_bufs.back();
      free_bufs.pop_back();
    }
    highs_issued.fetch_add(1);
    auto high = std::make_unique<TestRequest>(object, make_high_targets(buf_idx));
    high->on_settled([&, buf_idx](Settled const&) {
      {
        std::lock_guard lock(highs_mutex);
        free_bufs.push_back(buf_idx);
      }
      highs_done.fetch_add(1);
    });
    high->enqueue_on(reactor.get());
    highs.push_back(std::move(high));
  }
  low.enqueue_on(reactor.get());

  std::optional<Settled> low_result;
  {
    std::jthread traffic([&](std::stop_token const& stop) {
      while (!stop.stop_requested()) {
        std::size_t buf_idx = max_backlog;
        {
          std::lock_guard lock(highs_mutex);
          if (!free_bufs.empty()) {
            buf_idx = free_bufs.back();
            free_bufs.pop_back();
          }
        }
        if (buf_idx == max_backlog) {
          std::this_thread::yield();
          continue;
        }
        highs_issued.fetch_add(1);
        auto high = std::make_unique<TestRequest>(object, make_high_targets(buf_idx));
        high->on_settled([&, buf_idx](Settled const&) {
          {
            std::lock_guard lock(highs_mutex);
            free_bufs.push_back(buf_idx);
          }
          highs_done.fetch_add(1);
        });
        auto* raw = high.get();
        {
          std::lock_guard lock(highs_mutex);
          highs.push_back(std::move(high));
        }
        raw->enqueue_on(reactor.get());
      }
    });
    ASSERT_TRUE(eventually([&] { return highs_issued.load() >= max_backlog; }));
    plug.release();
    ASSERT_TRUE(eventually([&] { return highs_done.load() >= 4; }));
    low.stop();
    low_result = low.wait(std::chrono::seconds{10});
  }
  ASSERT_TRUE(low_result);
  EXPECT_TRUE(low_result->stopped);
  EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 0);
  EXPECT_TRUE(
    eventually([&] { return highs_done.load() == highs_issued.load(); }, std::chrono::seconds{30}));
}

// -------------------------------------------------------------------------------------------------
// Direct I/O alignment from statx(STATX_DIOALIGN)

namespace {

/// The O_DIRECT operations @p reactor submitted for one aligned read of @p object.
std::uint64_t direct_ops_of_one_read(kd::IoUringReactor& reactor,
                                     std::shared_ptr<kd::ObjectImpl const> const& object)
{
  AlignedBuffer buffer{block};
  auto const before = reactor.take_gauges().direct_ops_submitted;
  TestRequest request{object, {{kx::ByteRange{block, block}, buffer.data()}}};
  request.enqueue_on(reactor);
  auto const settled = request.wait();
  EXPECT_TRUE(settled.has_value() && settled->ok);
  EXPECT_TRUE(kvikio::test::holds_pattern(buffer.data(), block, block));
  return reactor.take_gauges().direct_ops_submitted - before;
}

}  // namespace

TEST(LocalFileTest, query_direct_io_alignment_falls_back_on_error_and_reports_valid_file)
{
  auto const fallback = kd::query_direct_io_alignment(-1);
  EXPECT_TRUE(fallback.supported);
  EXPECT_EQ(fallback.mem_align, 4096);
  EXPECT_EQ(fallback.offset_align, 4096);

  PatternFile const file{block};
  auto const object    = kd::LocalFile::open_read(file.path(), true);
  auto const alignment = kd::query_direct_io_alignment(object->buffered_fd());
  if (alignment.supported) {
    EXPECT_GT(alignment.mem_align, 0U);
    EXPECT_GT(alignment.offset_align, 0U);
  }
}

TEST_F(ReactorTest, the_file_alignment_decides_whether_a_read_goes_odirect)
{
  PatternFile const file{4 * block};
  TestReactor reactor{4};
  {
    // Offset 4096 is a multiple of 512: O_DIRECT.
    auto const object = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{512, 512, true});
    EXPECT_EQ(object->alignment().offset_align, 512);
    EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 1);
  }
  {
    // Offset 4096 is not a multiple of 8192: the page cache.
    auto const object = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{8192, 8192, true});
    EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 0);
  }
  {
    // Default 4 KiB alignment: O_DIRECT.
    auto const object = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});
    EXPECT_EQ(object->alignment().offset_align, 4096);
    EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 1);
  }
  {
    // Unsupported direct I/O: no O_DIRECT descriptor at all, reads go through the page cache.
    auto const object =
      kd::LocalFile::open_read_for_testing(file.path(), true, kd::DirectIoAlignment{0, 0, false});
    EXPECT_EQ(object->direct_io_fd(), -1);
    EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 0);
  }
}

TEST_F(ReactorTest, unaligned_tail_chunk_does_not_demote_aligned_prefix_to_page_cache)
{
  constexpr std::size_t tail_bytes = 123;
  constexpr std::size_t total      = 3 * block + tail_bytes;
  PatternFile const file{total};
  auto const object = kd::LocalFile::open_read_for_testing(
    file.path(), true, kd::DirectIoAlignment{4096, 4096, true});
  if (object->direct_io_fd() < 0) GTEST_SKIP() << "O_DIRECT unavailable on test filesystem";

  AlignedBuffer buf{4 * block};
  std::vector<kx::HostChunk> chunks{
    kx::HostChunk{{0, block}, buf.data(), 0},
    kx::HostChunk{{block, block}, buf.data() + block, 1},
    kx::HostChunk{{2 * block, block}, buf.data() + 2 * block, 2},
    kx::HostChunk{{3 * block, tail_bytes}, buf.data() + 3 * block, 3},
  };
  kx::ReadSlice const slice{{0, total}, nullptr, chunks};
  TestRequest coordinator{object, slice.range, chunks};
  kd::RequestNode node;
  node.init(coordinator, *object, nullptr, &slice, 0, 1, total, 1, kx::IoPriority::HIGH);

  kd::IoUringOp first_op;
  auto const step1 = kd::plan_next_op_into(node, first_op, true, total);
  EXPECT_EQ(step1.bytes, 3 * block);
  EXPECT_FALSE(step1.finished_slice);
  EXPECT_FALSE(node.empty());
  // Leading 3 aligned chunks coalesce into one O_DIRECT readv; unaligned EOF tail runs buffered.
  EXPECT_TRUE(first_op.use_direct_io);
  EXPECT_EQ(first_op.io_range, (kx::ByteRange{0, 3 * block}));
  EXPECT_EQ(first_op.chunks.size(), 3);

  kd::IoUringOp second_op;
  auto const step2 = kd::plan_next_op_into(node, second_op, true, total);
  EXPECT_EQ(step2.bytes, tail_bytes);
  EXPECT_TRUE(step2.finished_slice);
  EXPECT_TRUE(node.empty());
  EXPECT_FALSE(second_op.use_direct_io);
  EXPECT_EQ(second_op.io_range, (kx::ByteRange{3 * block, tail_bytes}));
  EXPECT_EQ(second_op.chunks.size(), 1);

  // Consecutive unaligned chunks still coalesce into a single buffered readv.
  std::vector<kx::HostChunk> odd_chunks{
    kx::HostChunk{{1, 500}, buf.data() + 1, 10},
    kx::HostChunk{{501, 700}, buf.data() + 501, 11},
  };
  kx::ReadSlice const odd_slice{{1, 1200}, nullptr, odd_chunks};
  kd::RequestNode odd_node;
  odd_node.init(coordinator, *object, nullptr, &odd_slice, 0, 1, 1200, 1, kx::IoPriority::HIGH);
  kd::IoUringOp odd_op;
  auto const odd_step = kd::plan_next_op_into(odd_node, odd_op, true, 1200);
  EXPECT_EQ(odd_step.bytes, 1200);
  EXPECT_TRUE(odd_step.finished_slice);
  EXPECT_TRUE(odd_node.empty());
  EXPECT_FALSE(odd_op.use_direct_io);
  EXPECT_EQ(odd_op.chunks.size(), 2);
}

TEST_F(ReactorTest, the_odirect_descriptor_is_anchored_to_the_opened_file)
{
  // Rename the path and put another file there between the two opens: the O_DIRECT descriptor is
  // reopened from the first one, so it still names the opened file.
  PatternFile const file{block};
  struct SwapState {
    std::string path;
  } state{file.path()};
  auto const object = kd::LocalFile::open_read_for_testing(
    file.path(),
    true,
    std::nullopt,
    [](void* arg) {
      auto const& path = static_cast<SwapState*>(arg)->path;
      std::filesystem::rename(path, path + ".old");
      std::ofstream other(path, std::ios::binary);
      other << std::string(2 * block, 'z');
    },
    &state);
  auto const& local = static_cast<kd::LocalFile const&>(*object);
  ASSERT_GE(local.direct_io_fd(), 0);
  struct stat buffered_stat{};
  struct stat direct_stat{};
  ASSERT_EQ(::fstat(local.buffered_fd(), &buffered_stat), 0);
  ASSERT_EQ(::fstat(local.direct_io_fd(), &direct_stat), 0);
  EXPECT_EQ(buffered_stat.st_ino, direct_stat.st_ino);
  EXPECT_EQ(object->size(), block);
  std::filesystem::remove(file.path() + ".old");
}

TEST_F(ReactorTest, stop_requested_before_take_next_does_not_deadlock)
{
  // Reproduces the stop-sentinel swallow deadlock deterministically:
  // 1. A pre-stopped request wakes the worker from wait_for_events() while stop_token is unset.
  // 2. Cancelling that request invokes its completion callback, which calls reactor.request_stop()
  //    before wait_for_events() runs again.
  // 3. The worker must observe stop_token / closed queue and exit without blocking forever.
  PatternFile const file{block};
  auto const object = kd::LocalFile::open_read(file.path(), true);
  AlignedBuffer buffer{block};
  TestReactor reactor{4};

  TestRequest request{object, {{kx::ByteRange{0, block}, buffer.data()}}, kx::IoPriority::HIGH};
  request.on_settled([&](Settled const&) { reactor.get().request_stop(); });
  request.request_stop();
  request.enqueue_on(reactor.get());

  auto const settled = request.wait();
  ASSERT_TRUE(settled.has_value());
  EXPECT_TRUE(settled->stopped);
  // Must return promptly instead of hanging forever in wait_dequeue_timed(-1).
  reactor.get().shutdown();
}

TEST_F(ReactorTest, concurrent_lock_free_enqueue_and_request_stop_settles_every_request)
{
  constexpr std::size_t num_rounds  = 24;
  constexpr std::size_t num_threads = 4;
  constexpr std::size_t per_thread  = 16;
  constexpr std::size_t slice_bytes = block;
  PatternFile const file{slice_bytes};
  auto const object = open(file);
  AlignedBuffer buffer{num_threads * per_thread * slice_bytes};

  for (std::size_t round = 0; round < num_rounds; ++round) {
    kd::IoUringReactor reactor{kd::ReactorConfig{}, "lockfree-stress"};
    reactor.start();

    std::vector<std::unique_ptr<TestRequest>> requests;
    requests.reserve(num_threads * per_thread);
    for (std::size_t i = 0; i < num_threads * per_thread; ++i) {
      auto const priority = (i % 2 == 0) ? kx::IoPriority::HIGH : kx::IoPriority::LOW;
      requests.push_back(
        std::make_unique<TestRequest>(object,
                                      std::vector<std::pair<kx::ByteRange, std::uint8_t*>>{
                                        {{0, slice_bytes}, buffer.data() + i * slice_bytes}},
                                      priority));
    }

    std::atomic<bool> go{false};
    std::vector<std::thread> producers;
    producers.reserve(num_threads);
    for (std::size_t thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
      producers.emplace_back([&, thread_idx] {
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        for (std::size_t item_idx = 0; item_idx < per_thread; ++item_idx) {
          requests[thread_idx * per_thread + item_idx]->enqueue_on(reactor);
        }
      });
    }

    go.store(true, std::memory_order_release);
    if ((round % 2) == 1) { std::this_thread::yield(); }
    reactor.request_stop();

    // Join all producers before shutdown/destruction per the lock-free enqueue lifetime contract.
    for (auto& producer : producers) {
      producer.join();
    }
    reactor.shutdown();

    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto const settled = requests[i]->wait(std::chrono::seconds{0});
      ASSERT_TRUE(settled.has_value()) << "round " << round << " request " << i;
      EXPECT_TRUE(settled->ok || settled->stopped);
      if (settled->ok) {
        EXPECT_TRUE(kvikio::test::holds_pattern(buffer.data() + i * slice_bytes, 0, slice_bytes));
      }
    }
    EXPECT_EQ(reactor.queued_bytes(), 0);
    EXPECT_EQ(reactor.take_gauges().queued_requests, 0);
  }
}

TEST_F(ReactorTest, closed_drain_cancels_stranded_requests_in_fifo_order)
{
  constexpr std::size_t num_stranded = 12;
  PatternFile const file{block};
  auto const object = open(file);
  AlignedBuffer plug_dst{block};
  AlignedBuffer dst{num_stranded * block};

  std::mutex order_mutex;
  std::vector<std::size_t> cancel_order;
  WorkerPlug plug;
  TestRequest plugged{
    object, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};
  std::vector<std::unique_ptr<TestRequest>> stranded;
  stranded.reserve(num_stranded);
  for (std::size_t i = 0; i < num_stranded; ++i) {
    stranded.push_back(std::make_unique<TestRequest>(
      object,
      std::vector<std::pair<kx::ByteRange, std::uint8_t*>>{{{0, block}, dst.data() + i * block}},
      (i % 2 == 0) ? kx::IoPriority::HIGH : kx::IoPriority::LOW));
    stranded.back()->on_settled([&, i](Settled const& settled) {
      if (settled.stopped) {
        std::lock_guard lock(order_mutex);
        cancel_order.push_back(i);
      }
    });
  }

  kd::IoUringReactor reactor{kd::ReactorConfig{}, "closed-drain"};
  reactor.start();
  plugged.enqueue_on(reactor);
  ASSERT_TRUE(plug.wait_held(1));

  // Worker is parked inside the observer, so all enqueued nodes remain in `_incoming`.
  for (auto& req : stranded) {
    req->enqueue_on(reactor);
  }
  EXPECT_EQ(reactor.take_gauges().queued_requests, num_stranded);

  // request_stop() intercepts the stranded chain into `_closed_drain` without blocking or running
  // completion callbacks on the calling thread.
  reactor.request_stop();
  {
    std::lock_guard lock(order_mutex);
    EXPECT_TRUE(cancel_order.empty());
  }
  plug.release();
  reactor.shutdown();

  ASSERT_EQ(cancel_order.size(), num_stranded);
  for (std::size_t i = 0; i < num_stranded; ++i) {
    EXPECT_EQ(cancel_order[i], i);
    auto const settled = stranded[i]->wait(std::chrono::seconds{0});
    ASSERT_TRUE(settled.has_value());
    EXPECT_TRUE(settled->stopped);
  }
  EXPECT_EQ(reactor.queued_bytes(), 0);
  EXPECT_EQ(reactor.take_gauges().queued_requests, 0);
}

TEST_F(ReactorTest, ring_setup_failure_keeps_admission_closed_and_propagates_error)
{
  PatternFile const file{block};
  auto const object = open(file);
  AlignedBuffer buffer{block};

  struct FailureGuard {
    explicit FailureGuard(int errc) noexcept { kd::set_ring_setup_failure_for_testing(errc); }
    ~FailureGuard() noexcept { kd::set_ring_setup_failure_for_testing(0); }
  } const guard{ENOMEM};

  kd::IoUringReactor reactor{kd::ReactorConfig{}, "ring-fail"};
  EXPECT_FALSE(reactor.is_accepting());
  EXPECT_TRUE(
    kvikio::test::throws_system_error([&] { reactor.start(); }, std::errc::not_enough_memory));
  EXPECT_FALSE(reactor.is_accepting());

  TestRequest late{object, std::vector<kx::ByteRange>{{0, block}}, buffer.data()};
  late.enqueue_on(reactor);
  auto const settled = late.wait(std::chrono::seconds{0});
  ASSERT_TRUE(settled.has_value());
  EXPECT_FALSE(settled->ok);
  EXPECT_FALSE(settled->stopped);
  EXPECT_EQ(settled->code, std::errc::not_enough_memory);
  EXPECT_EQ(reactor.queued_bytes(), 0);
}

TEST(ReactorHelpers, zero_alignment_is_rejected_and_remaining_bytes_tracks_slices_in_o1)
{
  AlignedBuffer buf{block};
  iovec const iov{buf.data(), block};
  EXPECT_FALSE(kd::is_direct_io_compatible(
    {0, block}, std::span<iovec const>{&iov, 1}, kd::DirectIoAlignment{0, 4096, true}));
  EXPECT_FALSE(kd::is_direct_io_compatible(
    {0, block}, std::span<iovec const>{&iov, 1}, kd::DirectIoAlignment{4096, 0, true}));

  std::array<kx::ReadSlice, 4> slices{};
  slices[0].range = {0, 100};
  slices[1].range = {100, 0};  // interior zero-byte slice skipped automatically
  slices[2].range = {100, 250};
  slices[3].range = {350, 50};
  struct DummyObject final : kd::ObjectImpl {
    DummyObject() : ObjectImpl{Kind::LOCAL_FILE, "dummy"} {}
    [[nodiscard]] std::size_t size() const noexcept override { return 400; }
    [[nodiscard]] bool writable() const noexcept override { return false; }
    [[nodiscard]] std::string_view identity() const noexcept override { return {}; }
  } object;
  struct DummyCore final : kd::RequestCore {
    void resolved(std::exception_ptr, bool) noexcept override {}
  } core;
  kd::RequestNode node;
  node.init(core, object, nullptr, slices.data(), 0, slices.size(), 400, 3, kx::IoPriority::HIGH);
  EXPECT_EQ(node.remaining_bytes(), 400);
  EXPECT_EQ(node.remaining_slices(), 3);
  node.consume_bytes(100);
  node.finish_current_slice();
  EXPECT_EQ(node.slice_index, 2);  // skipped slices[1]
  EXPECT_EQ(node.remaining_bytes(), 300);
  EXPECT_EQ(node.remaining_slices(), 2);
  node.consume_bytes(250);
  node.finish_current_slice();
  EXPECT_EQ(node.remaining_bytes(), 50);
  EXPECT_EQ(node.remaining_slices(), 1);
  node.consume_bytes(50);
  node.finish_current_slice();
  EXPECT_EQ(node.remaining_bytes(), 0);
  EXPECT_EQ(node.remaining_slices(), 0);
  EXPECT_TRUE(node.empty());
}

TEST_F(ReactorTest, cannot_restart_after_shutdown)
{
  kd::IoUringReactor reactor{kd::ReactorConfig{}, "one-shot"};
  reactor.start();
  // Idempotent while running.
  reactor.start();
  reactor.shutdown();
  EXPECT_THROW(reactor.start(), std::logic_error);
}

TEST_F(ReactorTest, concurrent_start_callers_all_wait_until_ring_is_accepting)
{
  constexpr int num_threads = 6;
  for (int round = 0; round < 10; ++round) {
    kd::IoUringReactor reactor{kd::ReactorConfig{}, "conc-start"};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> not_accepting{0};
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (int i = 0; i < num_threads; ++i) {
      threads.emplace_back([&] {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        reactor.start();
        if (!reactor.is_accepting()) { not_accepting.fetch_add(1, std::memory_order_relaxed); }
      });
    }
    while (ready.load(std::memory_order_acquire) < num_threads) {
      std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& t : threads) {
      t.join();
    }
    EXPECT_EQ(not_accepting.load(), 0);
    reactor.shutdown();
  }
}

TEST_F(ReactorTest, large_scatter_slice_respects_slices_per_pass_physical_op_limit)
{
  // One scatter slice split into 6 physical readv ops (96 MiB / 16 MiB) must still obey
  // slices_per_pass = 1 instead of consuming all slots in one pass.
  constexpr std::size_t chunk_bytes = std::size_t{4} << 20;  // 4 MiB
  constexpr std::size_t n_chunks    = 24;                    // 96 MiB -> >= 6 physical ops
  constexpr std::size_t total       = n_chunks * chunk_bytes;
  PatternFile const file{total};
  auto const object = open(file);
  AlignedBuffer destination{total};

  std::vector<kx::HostChunk> chunks;
  chunks.reserve(n_chunks);
  for (std::size_t i = 0; i < n_chunks; ++i) {
    chunks.push_back(
      kx::HostChunk{{i * chunk_bytes, chunk_bytes}, destination.data() + i * chunk_bytes, i});
  }
  TestRequest request{object, kx::ByteRange{0, total}, chunks, kx::IoPriority::LOW};
  TestReactor reactor{/*slices_per_pass=*/1};
  request.enqueue_on(reactor.get());
  auto const result = request.wait();
  ASSERT_TRUE(result && result->ok);
  EXPECT_EQ(result->bytes, total);
  EXPECT_LE(reactor.get().take_gauges().max_inflight_ops, 2);
  EXPECT_TRUE(kvikio::test::holds_pattern(destination.data(), 0, total));
}

TEST_F(ReactorTest, multiple_queued_high_requests_fill_slots_in_one_pass)
{
  // With slices_per_pass = 4 and 8 queued HIGH requests (each with 8 slices), expand_work must not
  // break after the first request's 4 ops while 60 slots are still free.
  constexpr std::size_t n_requests = 8;
  constexpr std::size_t n_slices   = 8;
  constexpr std::size_t stride     = 64UL << 10;
  PatternFile const file{n_slices * stride};
  auto const object = open(file);
  auto const ranges = slice_ranges(n_slices, stride, false);

  AlignedBuffer plug_dst{block};
  WorkerPlug plug;
  TestRequest plugged{
    object, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};

  AlignedBuffer dsts{n_requests * n_slices * stride};
  std::vector<std::unique_ptr<TestRequest>> requests;
  requests.reserve(n_requests);
  for (std::size_t i = 0; i < n_requests; ++i) {
    requests.push_back(
      std::make_unique<TestRequest>(object, ranges, dsts.data() + i * n_slices * stride));
  }

  TestReactor reactor{/*slices_per_pass=*/4};
  plugged.enqueue_on(reactor.get());
  ASSERT_TRUE(plug.wait_held(1));
  for (auto& req : requests) {
    req->enqueue_on(reactor.get());
  }
  plug.release();

  for (auto& req : requests) {
    auto const res = req->wait();
    ASSERT_TRUE(res && res->ok);
  }
  EXPECT_GE(reactor.get().take_gauges().max_inflight_ops, 16);
}

TEST_F(ReactorTest, new_request_wakes_worker_immediately_while_slow_io_is_inflight)
{
  // Hold `_inflight == 1` with a blocked pipe read and verify sequential new HIGH reads wake the
  // worker immediately via eventfd instead of waiting on a 20 ms poll timeout.
  std::array<int, 2> ends{-1, -1};
  ASSERT_EQ(::pipe2(ends.data(), O_CLOEXEC), 0);
  kd::FileDescriptor read_end{ends[0]};
  kd::FileDescriptor write_end{ends[1]};
  struct CloseOnExit {
    kd::FileDescriptor& fd;
    ~CloseOnExit() { fd = kd::FileDescriptor{}; }
  } const close_writer{write_end};

  auto pipe_obj = std::make_shared<kd::LocalFile const>("pipe",
                                                        std::move(read_end),
                                                        kd::FileDescriptor{},
                                                        block,
                                                        "",
                                                        kd::DirectIoAlignment{0, 0, false});
  AlignedBuffer pipe_dst{block};
  TestRequest slow_pipe{pipe_obj, std::vector<kx::ByteRange>{{0, block}}, pipe_dst.data()};

  PatternFile const fast_file{block};
  auto const fast_obj = open(fast_file);
  AlignedBuffer fast_dst{block};

  TestReactor reactor{/*slices_per_pass=*/4};
  slow_pipe.enqueue_on(reactor.get());
  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().max_inflight_ops == 1; }));

  // Give the worker time to enter `wait_cqe()` with `_inflight == 1`.
  std::this_thread::sleep_for(std::chrono::milliseconds{5});

  // 5 sequential fast reads while the slow pipe op stays in-flight would take >= 100 ms under a
  // 20 ms poll interval; with eventfd wakeup they complete in a few milliseconds.
  auto const started = std::chrono::steady_clock::now();
  for (int round = 0; round < 5; ++round) {
    TestRequest fast_req{fast_obj, std::vector<kx::ByteRange>{{0, block}}, fast_dst.data()};
    fast_req.enqueue_on(reactor.get());
    auto const res = fast_req.wait(std::chrono::seconds{5});
    ASSERT_TRUE(res && res->ok);
    EXPECT_TRUE(kvikio::test::holds_pattern(fast_dst.data(), 0, block));
  }
  auto const elapsed = std::chrono::steady_clock::now() - started;
  EXPECT_LT(elapsed, std::chrono::milliseconds{60});

  // Unblock the slow pipe read cleanly by closing the write end (EOF -> EIO).
  write_end      = kd::FileDescriptor{};
  auto const res = slow_pipe.wait(std::chrono::seconds{5});
  ASSERT_TRUE(res.has_value());
  EXPECT_EQ(res->code, std::errc::io_error);
}

TEST_F(ReactorTest, saturated_reactor_serves_queued_work_on_cqe_and_cancels_stopped_queued_work)
{
  // Fill all 64 slots with blocked pipe reads (`wake_sleeping_full`), then verify both:
  // 1) a queued request cancelled via stop wakes the saturated worker and settles promptly;
  // 2) a queued valid request executes immediately as soon as a pipe read frees a slot.
  constexpr std::size_t num_slots = kd::max_slices_per_pass;
  std::array<int, 2> ends{-1, -1};
  ASSERT_EQ(::pipe2(ends.data(), O_CLOEXEC), 0);
  kd::FileDescriptor read_end{ends[0]};
  kd::FileDescriptor write_end{ends[1]};
  struct CloseOnExit {
    kd::FileDescriptor& fd;
    ~CloseOnExit() { fd = kd::FileDescriptor{}; }
  } const close_writer{write_end};

  auto pipe_obj = std::make_shared<kd::LocalFile const>("pipe",
                                                        std::move(read_end),
                                                        kd::FileDescriptor{},
                                                        num_slots * block,
                                                        "",
                                                        kd::DirectIoAlignment{0, 0, false});
  AlignedBuffer pipe_dst{num_slots * block};
  std::vector<std::pair<kx::ByteRange, std::uint8_t*>> pipe_targets;
  pipe_targets.reserve(num_slots);
  for (std::size_t i = 0; i < num_slots; ++i) {
    pipe_targets.emplace_back(kx::ByteRange{0, block}, pipe_dst.data() + i * block);
  }
  TestRequest saturating{pipe_obj, pipe_targets};

  PatternFile const fast_file{block};
  auto const fast_obj = open(fast_file);
  AlignedBuffer stopped_dst{block};
  AlignedBuffer valid_dst{block};
  TestRequest stopped_req{fast_obj, std::vector<kx::ByteRange>{{0, block}}, stopped_dst.data()};
  TestRequest valid_req{fast_obj, std::vector<kx::ByteRange>{{0, block}}, valid_dst.data()};

  TestReactor reactor{/*slices_per_pass=*/0};
  saturating.enqueue_on(reactor.get());
  ASSERT_TRUE(
    eventually([&] { return reactor.get().take_gauges().max_inflight_ops == num_slots; }));

  // Give the worker time to enter `wait_cqe()` in `wake_sleeping_full`.
  std::this_thread::sleep_for(std::chrono::milliseconds{5});

  // Enqueue both requests while all 64 slots are busy; cancelling `stopped_req` + waking must
  // settle it promptly without waiting for any pipe read to finish.
  stopped_req.enqueue_on(reactor.get());
  valid_req.enqueue_on(reactor.get());
  stopped_req.stop();
  reactor.get().wake();
  auto const stopped_res = stopped_req.wait(std::chrono::seconds{5});
  ASSERT_TRUE(stopped_res.has_value());
  EXPECT_TRUE(stopped_res->stopped);

  // Closing the pipe write end unblocks the 64 pipe reads (EOF -> EIO); `valid_req` must then
  // claim a freed slot and complete cleanly.
  write_end            = kd::FileDescriptor{};
  auto const valid_res = valid_req.wait(std::chrono::seconds{5});
  ASSERT_TRUE(valid_res && valid_res->ok);
  EXPECT_TRUE(kvikio::test::holds_pattern(valid_dst.data(), 0, block));
  auto const sat_res = saturating.wait(std::chrono::seconds{5});
  ASSERT_TRUE(sat_res.has_value());
  EXPECT_EQ(sat_res->code, std::errc::io_error);
}

TEST_F(ReactorTest, saturated_reactor_cancels_pre_stopped_and_raced_requests_without_sleep)
{
  // Fill all 64 slots with blocked pipe reads (`wake_sleeping_full`), then stress-race
  // `enqueue()` vs `stop()` + `wake()` with zero sleep across many rounds to verify the
  // `_stop_epoch` Dekker protocol never drops a cancellation while the worker sleeps unbounded.
  constexpr std::size_t num_slots = kd::max_slices_per_pass;
  std::array<int, 2> ends{-1, -1};
  ASSERT_EQ(::pipe2(ends.data(), O_CLOEXEC), 0);
  kd::FileDescriptor read_end{ends[0]};
  kd::FileDescriptor write_end{ends[1]};
  struct CloseOnExit {
    kd::FileDescriptor& fd;
    ~CloseOnExit() { fd = kd::FileDescriptor{}; }
  } const close_writer{write_end};

  auto pipe_obj = std::make_shared<kd::LocalFile const>("pipe",
                                                        std::move(read_end),
                                                        kd::FileDescriptor{},
                                                        num_slots * block,
                                                        "",
                                                        kd::DirectIoAlignment{0, 0, false});
  AlignedBuffer pipe_dst{num_slots * block};
  std::vector<std::pair<kx::ByteRange, std::uint8_t*>> pipe_targets;
  pipe_targets.reserve(num_slots);
  for (std::size_t i = 0; i < num_slots; ++i) {
    pipe_targets.emplace_back(kx::ByteRange{0, block}, pipe_dst.data() + i * block);
  }
  TestRequest saturating{pipe_obj, pipe_targets};

  PatternFile const fast_file{block};
  auto const fast_obj = open(fast_file);
  AlignedBuffer dst{block};

  TestReactor reactor{/*slices_per_pass=*/0};
  saturating.enqueue_on(reactor.get());
  ASSERT_TRUE(
    eventually([&] { return reactor.get().take_gauges().max_inflight_ops == num_slots; }));

  // 1. Pre-stopped request enqueued directly onto a saturated reactor settles immediately without
  //    calling `wake()` or unblocking any pipe read.
  {
    TestRequest pre_stopped{fast_obj, std::vector<kx::ByteRange>{{0, block}}, dst.data()};
    pre_stopped.stop();
    pre_stopped.enqueue_on(reactor.get());
    auto const res = pre_stopped.wait(std::chrono::seconds{5});
    ASSERT_TRUE(res.has_value());
    EXPECT_TRUE(res->stopped);
  }

  // 2. Concurrent zero-sleep race between enqueue() on thread A and stop()+wake() on thread B
  //    while all 64 slots remain blocked in the kernel.
  for (int round = 0; round < 64; ++round) {
    TestRequest req{fast_obj, std::vector<kx::ByteRange>{{0, block}}, dst.data()};
    std::atomic<bool> go{false};
    std::thread stopper([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      req.stop();
      reactor.get().wake();
    });
    go.store(true, std::memory_order_release);
    req.enqueue_on(reactor.get());
    stopper.join();
    auto const res = req.wait(std::chrono::seconds{5});
    ASSERT_TRUE(res.has_value()) << "lost cancellation on round " << round;
    EXPECT_TRUE(res->stopped);
  }

  write_end          = kd::FileDescriptor{};
  auto const sat_res = saturating.wait(std::chrono::seconds{5});
  ASSERT_TRUE(sat_res.has_value());
  EXPECT_EQ(sat_res->code, std::errc::io_error);
}
