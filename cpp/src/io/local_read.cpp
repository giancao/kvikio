// SPDX-License-Identifier: Apache-2.0
#include <kvikio/io/detail/local_read_state.hpp>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <kvikio/io/detail/shared_completion.hpp>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace kvikio::io::detail {
namespace {
using read_callback = exec::invocable<void(exec::try_t<std::size_t>&&) &&>;

void submit(
  engine& backend, io_object const& file, range bytes, std::uint8_t* dst, read_callback done)
{
  std::vector<prepared_io_slice> slices;
  slices.emplace_back(bytes, host_buffer{dst});
  // The terminal is allocated before the backend is given the destination.
  backend.read(file, std::move(slices)).install_callback(std::move(done));
}
}  // namespace

exec::semi_future<std::size_t> read_into(engine& backend,
                                         std::shared_ptr<io_object const> file,
                                         std::size_t offset,
                                         std::span<std::uint8_t> dst)
{
  auto const size  = file->size();
  auto const count = std::min(dst.size(), size - std::min(offset, size));
  if (!count) return exec::make_semi_future(std::size_t{0});
  exec::promise<std::size_t> promise;
  auto result = promise.get_semi_future();
  read_callback done{
    [file, count, promise = std::move(promise)](exec::try_t<std::size_t>&& r) mutable {
      if (r.has_value() && r.value() != count) {
        promise.set_exception(
          std::system_error(std::make_error_code(std::errc::io_error), "short file read"));
      } else {
        promise.set_try(std::move(r));
      }
    }};
  submit(backend, *file, {offset, count}, dst.data(), std::move(done));
  return result;
}

class read_window : public std::enable_shared_from_this<read_window> {
  struct slot {
    slot_view view;
    std::unique_ptr<std::uint8_t, decltype(&std::free)> allocation{nullptr, &std::free};
    range request{};
    std::size_t range_index{}, capacity{}, next_event{};
    bool ready{}, returned{};
    std::exception_ptr error;
  };
  static constexpr auto none = std::numeric_limits<std::size_t>::max();
  using next_promise         = exec::promise<next_chunk>;
  static_assert(std::atomic<std::size_t>::is_always_lock_free);
  static_assert(std::atomic<next_promise*>::is_always_lock_free);

 public:
  read_window(engine& backend,
              std::shared_ptr<io_object const> file,
              std::vector<range> plan,
              std::size_t slots,
              io_priority priority,
              dispatcher dispatch = {})
    : _backend(backend),
      _file(std::move(file)),
      _plan(std::move(plan)),
      _slots(slots),
      _order(slots),
      _priority(priority),
      _dispatch(std::move(dispatch))
  {
    if (!slots) throw std::invalid_argument("stream requires at least one slot");
    auto size = _file->size();
    for (auto r : _plan)
      if (r.offset > size || r.size > size - r.offset)
        throw std::out_of_range("stream range exceeds the open file size");
    _free.reserve(slots);
    for (std::size_t i = 0; i < slots; ++i)
      _free.push_back(slots - 1 - i);
  }

  void initialize(ring_options ring)
  {
    if (!ring.slot_bytes) throw std::invalid_argument("ring slots must be nonempty");
    for (auto& s : _slots) {
      void* p = nullptr;
      if (::posix_memalign(&p, IO_BLOCK_SIZE, ring.slot_bytes)) throw std::bad_alloc();
      s.allocation.reset(static_cast<std::uint8_t*>(p));
      s.view     = host_view{s.allocation.get(), ring.slot_bytes};
      s.capacity = ring.slot_bytes;
    }
  }

  void initialize(buffer_ring ring)
  {
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> extents;
    auto const* first = std::get_if<device_view>(&ring.slots.front());
    for (std::size_t i = 0; i < _slots.size(); ++i) {
      auto& s = _slots[i];
      s.view  = ring.slots[i];
      std::uint8_t* ptr;
      if (auto dev = std::get_if<device_view>(&s.view)) {
        if (!first || dev->device_id != first->device_id || dev->device_id < 0 ||
            dev->stream == CU_STREAM_PER_THREAD)
          throw std::invalid_argument(
            "device ring requires one explicit device and a transferable stream");
        s.capacity = dev->size;
        ptr        = dev->data;
      } else {
        if (first) throw std::invalid_argument("ring slots must have the same memory kind");
        auto host  = std::get<host_view>(s.view);
        s.capacity = host.size();
        ptr        = host.data();
      }
      auto addr = reinterpret_cast<std::uintptr_t>(ptr);
      if (!ptr || !s.capacity || s.capacity > UINTPTR_MAX - addr)
        throw std::invalid_argument("invalid ring slot");
      extents.emplace_back(addr, addr + s.capacity);
    }
    std::sort(extents.begin(), extents.end());
    for (std::size_t i = 1; i < extents.size(); ++i)
      if (extents[i].first < extents[i - 1].second)
        throw std::invalid_argument("overlapping ring slots");
  }

  exec::semi_future<next_chunk> next()
  {
    auto pending        = std::make_unique<next_promise>();
    auto future         = pending->get_semi_future();
    auto* node          = pending.release();
    next_promise* empty = nullptr;
    if (!_waiter.compare_exchange_strong(empty, node)) {
      delete node;
      throw std::logic_error("only one outstanding next() is supported");
    }
    pump();
    return future;
  }

  void close() noexcept
  {
    _closed.store(true);
    pump();
  }
  auto drained() { return _drained.observe(); }

  void release(std::size_t index) noexcept
  {
    _slots[index].returned = true;
    publish(index);
  }

  range file_range(std::size_t i) const noexcept { return _slots[i].request; }
  std::size_t range_index(std::size_t i) const noexcept { return _slots[i].range_index; }
  auto data(std::size_t i) const noexcept
    -> std::variant<std::span<std::uint8_t const>, device_view>
  {
    auto const& s = _slots[i];
    if (auto host = std::get_if<host_view>(&s.view)) return host->first(s.request.size);
    auto dev = std::get<device_view>(s.view);
    dev.size = s.request.size;
    return dev;
  }

  // Producers never wait for the consumer. Only the elected drainer touches the
  // plan cursor, FIFO order and free list. Inline callbacks just post another pass.
  void pump() noexcept
  {
    auto self = shared_from_this();
    if (_work.fetch_add(1) != 0) return;
    std::size_t count = 1;
    do {
      process(self);
      count = _work.fetch_sub(count) - count;
    } while (count != 0);
  }

 private:
  // Intrusive MPSC inbox. Exactly one producer owns an index at publication:
  // either its I/O terminal or the destructor of its exclusive lease.
  void publish(std::size_t index) noexcept
  {
    auto& link = _slots[index].next_event;
    link       = _events.load();
    while (!_events.compare_exchange_weak(link, index)) {}
    pump();
  }

  void process(std::shared_ptr<read_window> const& self) noexcept
  {
    auto index = _events.exchange(none);
    while (index != none) {
      auto& s   = _slots[index];
      auto next = s.next_event;
      if (s.returned) {
        s.returned = false;
        _free.push_back(index);
      } else {
        --_in_flight;
        s.ready = true;
        if (!_failure && s.error) _failure = s.error;
      }
      index = next;
    }
    while (_cursor < _plan.size() && !_closed.load() && !_failure) {
      auto& remaining = _plan[_cursor];
      if (remaining.empty()) {
        ++_cursor;
        continue;
      }
      if (_free.empty()) break;
      auto i = _free.back();
      _free.pop_back();
      auto& s                         = _slots[i];
      _order[_tail++ % _order.size()] = i;
      s.range_index                   = _cursor;
      s.request                       = {remaining.offset, std::min(s.capacity, remaining.size)};
      remaining.offset += s.request.size;
      remaining.size -= s.request.size;
      s.ready = false;
      ++_in_flight;
      try {
        auto issue = [self, i](std::exception_ptr dispatch_error) noexcept {
          try {
            if (dispatch_error) std::rethrow_exception(dispatch_error);
            if (self->_closed.load()) {
              self->publish(i);
              return;
            }
            auto& s = self->_slots[i];
            std::vector<prepared_io_slice> slices;
            if (auto h = std::get_if<host_view>(&s.view))
              slices.emplace_back(s.request, host_buffer{h->data()});
            else {
              auto d = std::get<device_view>(s.view);
              slices.emplace_back(s.request, device_buffer{d.data, d.stream, d.device_id});
            }
            slices.front().priority = self->_priority;
            read_callback done{[self, i](exec::try_t<std::size_t>&& r) {
              auto& completed = self->_slots[i];
              if (!r.has_value())
                completed.error = r.exception();
              else if (r.value() != completed.request.size)
                completed.error = self->_short_read;
              self->publish(i);
            }};
            self->_backend.read(*self->_file, std::move(slices)).install_callback(std::move(done));
          } catch (...) {
            self->_slots[i].error = std::current_exception();
            self->publish(i);
          }
        };
        if (_dispatch)
          _dispatch(std::move(issue));
        else
          issue({});
      } catch (...) {
        s.error = std::current_exception();
        publish(i);
      }
    }
    auto closed   = _closed.load();
    auto terminal = (closed || _failure) && _in_flight == 0;
    bool ready =
      !closed && !_failure && _head != _tail && _slots[_order[_head % _order.size()]].ready;
    if (terminal || ready || (_cursor == _plan.size() && _head == _tail)) {
      if (std::unique_ptr<next_promise> waiter{_waiter.exchange(nullptr)}) {
        if (closed)
          waiter->set_exception(_closed_error);
        else if (_failure)
          waiter->set_exception(_failure);
        else if (!ready)
          waiter->set_value(next_chunk{});
        else {
          auto i = _order[_head++ % _order.size()];
          waiter->set_value(next_chunk{chunk_lease(self, i, _slots[i].request.offset)});
        }
      }
    }
    if (closed && !_in_flight && !_drain_published) {
      _drain_published = true;
      _drained.publish(exec::try_t<void>::make_value());
    }
  }
  engine& _backend;
  std::shared_ptr<io_object const> _file;
  std::vector<range> _plan;
  std::vector<slot> _slots;
  std::vector<std::size_t> _order, _free;
  io_priority _priority;
  dispatcher _dispatch;
  std::size_t _cursor{}, _head{}, _tail{}, _in_flight{};
  bool _drain_published{};
  std::atomic<std::size_t> _events{none}, _work{};
  std::atomic<next_promise*> _waiter{};
  std::atomic<bool> _closed{};
  shared_completion<void> _drained;
  std::exception_ptr _failure;
  std::exception_ptr const _closed_error = std::make_exception_ptr(stream_closed{});
  std::exception_ptr const _short_read   = std::make_exception_ptr(
    std::system_error(std::make_error_code(std::errc::io_error), "short file read"));
};

std::shared_ptr<read_window> open_window(engine& backend,
                                         std::shared_ptr<io_object const> file,
                                         std::vector<range> plan,
                                         ring_options ring)
{
  auto w = std::make_shared<read_window>(
    backend, std::move(file), std::move(plan), ring.slots, io_priority::automatic);
  w->initialize(ring);
  w->pump();
  return w;
}
std::shared_ptr<read_window> open_window(engine& backend,
                                         std::shared_ptr<io_object const> file,
                                         std::vector<range> plan,
                                         buffer_ring ring,
                                         io_priority priority,
                                         dispatcher dispatch)
{
  auto w = std::make_shared<read_window>(
    backend, std::move(file), std::move(plan), ring.slots.size(), priority, std::move(dispatch));
  w->initialize(std::move(ring));
  w->pump();
  return w;
}
exec::semi_future<void> drained(std::shared_ptr<read_window> const& window)
{
  return window ? window->drained() : exec::make_semi_future<void>();
}
exec::semi_future<next_chunk> next_chunk_async(std::shared_ptr<read_window> const& window)
{
  if (!window) throw std::logic_error("next() on a moved-from stream");
  return window->next();
}
void close_window(std::shared_ptr<read_window> const& window) noexcept { window->close(); }
}  // namespace kvikio::io::detail

namespace kvikio::io {
chunk_lease::~chunk_lease()
{
  if (_window) _window->release(_slot);
}
chunk_lease& chunk_lease::operator=(chunk_lease&& other) noexcept
{
  if (this != &other) {
    chunk_lease previous(std::move(*this));
    _window = std::move(other._window);
    _slot   = other._slot;
    _offset = other._offset;
  }
  return *this;
}
std::span<std::uint8_t const> chunk_lease::bytes() const noexcept
{
  if (!_window) return {};
  auto view = data();
  if (auto* host = std::get_if<std::span<std::uint8_t const>>(&view)) return *host;
  return {};
}
std::size_t chunk_lease::range_index() const noexcept { return _window->range_index(_slot); }
range chunk_lease::file_range() const noexcept { return _window->file_range(_slot); }
std::variant<std::span<std::uint8_t const>, device_view> chunk_lease::data() const noexcept
{
  return _window->data(_slot);
}
}  // namespace kvikio::io
