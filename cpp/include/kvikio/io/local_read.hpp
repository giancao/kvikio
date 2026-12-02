// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <kvikio/io/detail/local_read_state.hpp>

#include <stdexec/execution.hpp>

namespace kvikio::io {
namespace detail {
template <class T>
struct value_signature {
  using type = stdexec::set_value_t(T);
};
template <>
struct value_signature<void> {
  using type = stdexec::set_value_t();
};

template <class T, class Start>
class completion_sender {
 public:
  using sender_concept = stdexec::sender_tag;
  using completion_signatures =
    stdexec::completion_signatures<typename value_signature<T>::type,
                                   stdexec::set_error_t(std::exception_ptr),
                                   stdexec::set_stopped_t()>;

  explicit completion_sender(Start start) : _start(std::move(start)) {}
  completion_sender(completion_sender&&) = default;

  template <class Receiver>
  struct operation {
    using operation_state_concept = stdexec::operation_state_tag;
    Receiver receiver;
    // Build the terminal before taking the sender, so an allocation failure in
    // connect leaves an eager read observable. Installing the terminal is a move.
    exec::invocable<void(exec::try_t<T>&&) &&> terminal{[this](exec::try_t<T>&& result) noexcept {
      if (result.has_value()) {
        if constexpr (std::is_void_v<T>)
          stdexec::set_value(std::move(receiver));
        else
          stdexec::set_value(std::move(receiver), std::move(result).value());
      } else {
        try {
          std::rethrow_exception(result.exception());
        } catch (stream_closed const&) {
          stdexec::set_stopped(std::move(receiver));
        } catch (...) {
          stdexec::set_error(std::move(receiver), std::current_exception());
        }
      }
    }};
    Start initiate;
    operation(Receiver r, Start&& fn) : receiver(std::move(r)), initiate(std::move(fn)) {}
    operation(operation&&) = delete;
    void start() & noexcept
    {
      try {
        auto future = std::move(initiate)();
        std::move(future).install_callback(std::move(terminal));
      } catch (...) {
        stdexec::set_error(std::move(receiver), std::current_exception());
      }
    }
  };

  template <stdexec::receiver Receiver>
  auto connect(Receiver receiver) && -> operation<Receiver>
  { return {std::move(receiver), std::move(_start)}; }

 private:
  Start _start;
};

template <class T, class Start>
auto read_sender(Start start)
{ return completion_sender<T, Start>(std::move(start)); }
}  // namespace detail

/// A single consumer may have one started next() at a time. Destruction closes the stream.
class read_stream {
 public:
  explicit read_stream(std::shared_ptr<detail::read_window> state) : _state(std::move(state)) {}
  read_stream(read_stream&&) noexcept = default;
  read_stream(read_stream const&)     = delete;
  ~read_stream()
  {
    if (_state) detail::close_window(_state);
  }
  stdexec::sender auto close() const noexcept
  {
    if (_state) detail::close_window(_state);
    return detail::read_sender<void>([state = _state] { return detail::drained(state); });
  }

  /// A disengaged optional means natural end of input. Explicit close delivers stopped.
  [[nodiscard]] stdexec::sender auto next() const
  {
    return detail::read_sender<detail::next_chunk>(
      [state = _state] { return detail::next_chunk_async(state); });
  }

 private:
  std::shared_ptr<detail::read_window> _state;
};

/// The owning context must keep the started engine alive through shutdown/drain.
/// Destinations passed to read/read_at must remain valid until the read completes.
class local_file_reader {
 public:
  local_file_reader(engine& backend, std::shared_ptr<io_object const> file)
    : _backend(backend), _file(std::move(file))
  {
    if (!_file) throw std::invalid_argument("local_file_reader requires an open file");
  }

  /// Queue the read immediately. Starting the sender observes that single submission.
  [[nodiscard]] stdexec::sender auto read_at(std::size_t offset, std::span<std::uint8_t> dst) const
  {
    auto result = detail::read_into(_backend, _file, offset, dst);
    return detail::read_sender<std::size_t>(
      [result = std::move(result)]() mutable { return std::move(result); });
  }

  [[nodiscard]] stdexec::sender auto read(std::span<std::uint8_t> dst) const
  {
    auto size = _file->size();
    if (dst.size() < size) throw std::length_error("whole file does not fit in destination");
    return read_at(0, dst.first(size));
  }

  /// Start bounded prefetch now. Ranges must fit the file and are delivered in input order.
  [[nodiscard]] read_stream read(std::vector<range> ranges, ring_options ring) const
  { return read_stream{detail::open_window(_backend, _file, std::move(ranges), ring)}; }

 private:
  engine& _backend;
  std::shared_ptr<io_object const> _file;
};
}  // namespace kvikio::io
