// SPDX-License-Identifier: Apache-2.0
#include <kvikio/io/detail/local_read_state.hpp>

#include <algorithm>
#include <cstdlib>
#include <mutex>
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
 public:
  read_window(engine& backend,
              std::shared_ptr<io_object const> file,
              std::vector<range> plan,
              ring_options ring)
    : _backend(backend), _file(std::move(file)), _plan(std::move(plan)), _capacity(ring.slot_bytes)
  {
    if (!ring.slots || !_capacity) throw std::invalid_argument("ring dimensions must be positive");
    auto const size = _file->size();
    std::erase_if(_plan, [](range r) { return r.empty(); });
    for (auto r : _plan) {
      if (r.offset > size || r.size > size - r.offset)
        throw std::out_of_range("stream range exceeds the open file size");
    }
    _slots.resize(ring.slots);
    _order.resize(ring.slots);
    _free.reserve(ring.slots);
    for (std::size_t i = 0; i < ring.slots; ++i) {
      void* allocation = nullptr;
      if (::posix_memalign(&allocation, IO_BLOCK_SIZE, _capacity) != 0) throw std::bad_alloc();
      _slots[i].data.reset(static_cast<std::uint8_t*>(allocation));
      _free.push_back(i);
    }
  }

  exec::semi_future<next_chunk> next()
  {
    exec::promise<next_chunk> promise;
    auto future = promise.get_semi_future();
    {
      std::lock_guard lock(_mutex);
      if (_waiter) throw std::logic_error("only one outstanding next() is supported");
      _waiter.emplace(std::move(promise));
    }
    pump();
    return future;
  }

  void close() noexcept
  {
    {
      std::lock_guard lock(_mutex);
      _closed = true;
    }
    pump();
  }

  void release(std::size_t index) noexcept
  {
    {
      std::lock_guard lock(_mutex);
      _free.push_back(index);
    }
    pump();
  }

  std::span<std::uint8_t const> bytes(std::size_t index) const noexcept
  {
    auto const& slot = _slots[index];
    return {slot.data.get(), slot.request.size};
  }

  // One caller advances the window. Inline completions / lease returns only update
  // state while it runs. It drops the lock across every backend and consumer call.
  void pump() noexcept
  {
    auto self = shared_from_this();
    std::unique_lock lock(_mutex);
    if (_pumping) return;
    _pumping = true;
    for (;;) {
      bool exhausted = _cursor == _plan.size() && _head == _tail;
      bool ready     = _head != _tail && _slots[_order[_head % _order.size()]].ready;
      if (_waiter && (_closed || _failure || exhausted || ready)) {
        auto waiter = std::move(*_waiter);
        _waiter.reset();
        next_chunk chunk;
        auto error = _closed ? _closed_error : _failure;
        if (!error && ready) {
          auto index = _order[_head++ % _order.size()];
          chunk      = chunk_lease(self, index, _slots[index].request.offset);
        }
        lock.unlock();
        if (error)
          waiter.set_exception(std::move(error));
        else
          waiter.set_value(std::move(chunk));
        lock.lock();
      } else if (!_closed && !_failure && _cursor < _plan.size() && !_free.empty()) {
        auto index = _free.back();
        _free.pop_back();
        _order[_tail++ % _order.size()] = index;
        auto& remaining                 = _plan[_cursor];
        auto& slot                      = _slots[index];
        auto count                      = std::min(_capacity, remaining.size);
        slot.request                    = {remaining.offset, count};
        slot.ready                      = false;
        remaining.offset += count;
        remaining.size -= count;
        if (remaining.empty()) ++_cursor;
        lock.unlock();
        try {
          submit(_backend,
                 *_file,
                 slot.request,
                 slot.data.get(),
                 [self, index](exec::try_t<std::size_t>&& result) {
                   self->complete(index, std::move(result));
                 });
        } catch (...) {
          complete(index, std::current_exception());
        }
        lock.lock();
      } else {
        _pumping = false;
        return;
      }
    }
  }

 private:
  void complete(std::size_t index, exec::try_t<std::size_t> result) noexcept
  {
    {
      std::lock_guard lock(_mutex);
      auto& slot = _slots[index];
      if (!result.has_value() || result.value() != slot.request.size) {
        if (!_failure) _failure = result.has_exception() ? result.exception() : _short_read;
      } else {
        slot.ready = true;
      }
    }
    pump();
  }

  struct slot {
    std::unique_ptr<std::uint8_t, decltype(&std::free)> data{nullptr, &std::free};
    range request;
    bool ready{};
  };
  engine& _backend;
  std::shared_ptr<io_object const> _file;
  std::vector<range> _plan;
  std::size_t _capacity, _cursor{}, _head{}, _tail{};
  std::vector<slot> _slots;
  std::vector<std::size_t> _order, _free;
  std::mutex _mutex;
  bool _pumping{}, _closed{};
  std::optional<exec::promise<next_chunk>> _waiter;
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
  auto window = std::make_shared<read_window>(backend, std::move(file), std::move(plan), ring);
  window->pump();
  return window;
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
{ return _window ? _window->bytes(_slot) : std::span<std::uint8_t const>{}; }
}  // namespace kvikio::io
