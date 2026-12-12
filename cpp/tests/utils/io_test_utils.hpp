/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <stdexec/execution.hpp>

#include <kvikio/experimental/io_context.hpp>

namespace kvikio::test {

/// The byte a `pattern_file` holds at @p offset.
[[nodiscard]] inline std::uint8_t pattern_byte(std::size_t offset) noexcept
{
  return static_cast<std::uint8_t>((offset * 2654435761ULL) >> 11);
}

/// Whether @p data holds the pattern bytes of the file range starting at @p offset.
[[nodiscard]] inline bool holds_pattern(void const* data, std::size_t offset, std::size_t size)
{
  auto const* bytes = static_cast<std::uint8_t const*>(data);
  for (std::size_t i = 0; i < size; ++i) {
    if (bytes[i] != pattern_byte(offset + i)) return false;
  }
  return true;
}

/// A temporary file of @p bytes pattern bytes, removed on scope exit.
class PatternFile {
 public:
  explicit PatternFile(std::size_t bytes)
    : _path(std::filesystem::temp_directory_path() / ("kvikio_io_" + std::to_string(::getpid()) +
                                                      "_" + std::to_string(next_id()++) + ".bin"))
  {
    std::vector<char> data(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
      data[i] = static_cast<char>(pattern_byte(i));
    }
    std::ofstream out(_path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    if (!out) { throw std::runtime_error("pattern_file: cannot write " + _path.string()); }
  }
  ~PatternFile()
  {
    std::error_code ec;
    std::filesystem::remove(_path, ec);
  }
  PatternFile(PatternFile const&)            = delete;
  PatternFile& operator=(PatternFile const&) = delete;

  [[nodiscard]] std::string path() const { return _path.string(); }

 private:
  static std::atomic<int>& next_id()
  {
    static std::atomic<int> id{0};
    return id;
  }
  std::filesystem::path _path;
};

/// Host memory aligned to 4 KiB.
class AlignedBuffer {
 public:
  explicit AlignedBuffer(std::size_t bytes, std::uint8_t fill = 0xEE)
    : _size{bytes},
      _data{static_cast<std::uint8_t*>(std::aligned_alloc(4096, round_up(bytes == 0 ? 1 : bytes)))}
  {
    if (_data == nullptr) throw std::bad_alloc{};
    std::fill_n(_data, round_up(bytes == 0 ? 1 : bytes), fill);
  }
  ~AlignedBuffer() { std::free(_data); }
  AlignedBuffer(AlignedBuffer const&)            = delete;
  AlignedBuffer& operator=(AlignedBuffer const&) = delete;

  [[nodiscard]] std::uint8_t* data() const noexcept { return _data; }
  [[nodiscard]] std::size_t size() const noexcept { return _size; }
  [[nodiscard]] bool all(std::uint8_t value) const noexcept
  {
    for (std::size_t i = 0; i < _size; ++i) {
      if (_data[i] != value) return false;
    }
    return true;
  }

 private:
  static std::size_t round_up(std::size_t bytes) { return (bytes + 4095) / 4096 * 4096; }
  std::size_t _size;
  std::uint8_t* _data;
};

/// How a started sender ended.
template <class T>
struct Outcome {
  enum class Kind : std::uint8_t { PENDING, VALUE, ERROR, STOPPED } how{Kind::PENDING};
  std::conditional_t<std::is_void_v<T>, std::monostate, std::optional<T>> value{};
  std::exception_ptr error{};

  [[nodiscard]] bool ready() const noexcept { return how != Kind::PENDING; }
  [[nodiscard]] bool succeeded() const noexcept { return how == Kind::VALUE; }
  [[nodiscard]] bool stopped() const noexcept { return how == Kind::STOPPED; }
  /// The std::system_error code of a failure, or an empty code.
  [[nodiscard]] std::error_code error_code() const
  {
    if (error == nullptr) return {};
    try {
      std::rethrow_exception(error);
    } catch (std::system_error const& e) {
      return e.code();
    } catch (...) {
    }
    return {};
  }
  [[nodiscard]] std::string what() const
  {
    if (error == nullptr) return {};
    try {
      std::rethrow_exception(error);
    } catch (std::exception const& e) {
      return e.what();
    } catch (...) {
    }
    return "unknown";
  }
};

template <class T>
struct SharedOutcome {
  std::mutex mutex;
  std::condition_variable cv;
  Outcome<T> result;
  std::atomic<bool> done{false};
  std::thread::id completed_on{};

  void finish(Outcome<T>&& outcome)
  {
    {
      std::lock_guard lock(mutex);
      result       = std::move(outcome);
      completed_on = std::this_thread::get_id();
      done.store(true);
    }
    cv.notify_all();
  }
};

template <class T>
struct TestReceiver {
  using receiver_concept = stdexec::receiver_t;
  std::shared_ptr<SharedOutcome<T>> state;

  template <class... Values>
  void set_value(Values&&... values) && noexcept
  {
    // Keep the shared state alive across cv.notify_all() after the waiter may destroy Started.
    auto const keep_alive = std::move(state);
    Outcome<T> outcome;
    outcome.how = Outcome<T>::Kind::VALUE;
    if constexpr (!std::is_void_v<T>) { outcome.value.emplace(std::forward<Values>(values)...); }
    keep_alive->finish(std::move(outcome));
  }
  void set_error(std::exception_ptr error) && noexcept
  {
    auto const keep_alive = std::move(state);
    Outcome<T> outcome;
    outcome.how   = Outcome<T>::Kind::ERROR;
    outcome.error = std::move(error);
    keep_alive->finish(std::move(outcome));
  }
  void set_stopped() && noexcept
  {
    auto const keep_alive = std::move(state);
    Outcome<T> outcome;
    outcome.how = Outcome<T>::Kind::STOPPED;
    keep_alive->finish(std::move(outcome));
  }
};

template <class T>
struct StoppableTestReceiver : TestReceiver<T> {
  stdexec::inplace_stop_token token;

  StoppableTestReceiver(std::shared_ptr<SharedOutcome<T>> shared_state,
                        stdexec::inplace_stop_token stop_token) noexcept
    : TestReceiver<T>{std::move(shared_state)}, token{stop_token}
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

template <class Variant>
struct SingleValue;
template <>
struct SingleValue<std::variant<std::tuple<>>> {
  using type = void;
};
template <class T>
struct SingleValue<std::variant<std::tuple<T>>> {
  using type = T;
};

/// The value type of the single value completion of @p Sender (void for set_value()).
template <class Sender>
struct SenderValue {
  using type = typename SingleValue<
    stdexec::value_types_of_t<Sender, stdexec::env<>, std::tuple, std::variant>>::type;
};

/// Connected and started sender with bounded wait() so tests fail instead of hanging.
/// Leaks the operation state if it still has not completed on destruction.
template <class Sender, template <class> class Receiver = TestReceiver>
class Started {
 public:
  using value_type    = typename SenderValue<Sender>::type;
  using receiver_type = Receiver<value_type>;

  explicit Started(Sender&& sender)
    : _state{std::make_shared<SharedOutcome<value_type>>()},
      _holder{new Holder{std::move(sender), receiver_type{_state}}}
  {
    stdexec::start(_holder->op);
  }
  Started(Sender&& sender, stdexec::inplace_stop_token token)
    : _state{std::make_shared<SharedOutcome<value_type>>()},
      _holder{new Holder{std::move(sender), receiver_type{_state, token}}}
  {
    stdexec::start(_holder->op);
  }
  Started(Started&&) noexcept = default;
  ~Started()
  {
    if (_holder == nullptr) return;
    if (!wait(std::chrono::seconds{30}).ready()) { (void)_holder.release(); }
  }

  Outcome<value_type> const& wait(std::chrono::milliseconds timeout = std::chrono::seconds{30})
  {
    std::unique_lock lock(_state->mutex);
    _state->cv.wait_for(lock, timeout, [&] { return _state->done.load(); });
    return _state->result;
  }
  Outcome<value_type> take(std::chrono::milliseconds timeout = std::chrono::seconds{30})
  {
    wait(timeout);
    std::lock_guard lock(_state->mutex);
    return std::move(_state->result);
  }
  [[nodiscard]] bool done() const noexcept { return _state->done.load(); }
  [[nodiscard]] std::thread::id completed_on() const
  {
    std::lock_guard lock(_state->mutex);
    return _state->completed_on;
  }

 private:
  struct Holder {
    Holder(Sender&& sender, receiver_type receiver)
      : op{stdexec::connect(std::move(sender), std::move(receiver))}
    {
    }
    stdexec::connect_result_t<Sender, receiver_type> op;
  };
  std::shared_ptr<SharedOutcome<value_type>> _state;
  std::unique_ptr<Holder> _holder;
};

template <class Sender>
Started<Sender> start(Sender&& sender)
{
  return Started<Sender>{std::move(sender)};
}

template <class Sender>
Started<Sender, StoppableTestReceiver> start_with_stop(Sender&& sender,
                                                       stdexec::inplace_stop_token token)
{
  return Started<Sender, StoppableTestReceiver>{std::move(sender), token};
}

template <class Sender>
Outcome<typename SenderValue<Sender>::type> wait_for(
  Sender&& sender, std::chrono::milliseconds timeout = std::chrono::seconds{30})
{
  auto op = start(std::move(sender));
  return op.take(timeout);
}

template <class Sender>
Outcome<typename SenderValue<Sender>::type> wait_for_with_stop(
  Sender&& sender,
  stdexec::inplace_stop_token token,
  std::chrono::milliseconds timeout = std::chrono::seconds{30})
{
  auto op = start_with_stop(std::move(sender), token);
  return op.take(timeout);
}

/// User thread count of this process, excluding kernel io_uring workers (`iou-*`).
[[nodiscard]] inline std::size_t thread_count()
{
  std::size_t count = 0;
  for (auto const& entry : std::filesystem::directory_iterator("/proc/self/task")) {
    std::ifstream comm(entry.path() / "comm");
    std::string name;
    std::getline(comm, name);
    if (!name.starts_with("iou-")) ++count;
  }
  return count;
}

template <class Call>
[[nodiscard]] bool throws_system_error(Call&& call, std::errc code)
{
  try {
    call();
  } catch (std::system_error const& e) {
    return e.code() == code;
  } catch (...) {
    return false;
  }
  return false;
}

}  // namespace kvikio::test
