// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <kvikio/io/engine.hpp>

#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace kvikio::io {
namespace detail {
class read_window;
}

/// Exclusive access to one completed host slot. Moving the lease transfers its lifetime.
class chunk_lease {
 public:
  chunk_lease(chunk_lease const&)            = delete;
  chunk_lease& operator=(chunk_lease const&) = delete;
  chunk_lease(chunk_lease&&) noexcept        = default;
  chunk_lease& operator=(chunk_lease&& other) noexcept;
  ~chunk_lease();
  [[nodiscard]] std::size_t offset() const noexcept { return _offset; }
  [[nodiscard]] std::span<std::uint8_t const> bytes() const noexcept;

 private:
  friend class detail::read_window;
  chunk_lease(std::shared_ptr<detail::read_window> window, std::size_t slot, std::size_t offset)
    : _window(std::move(window)), _slot(slot), _offset(offset)
  {
  }
  std::shared_ptr<detail::read_window> _window;
  std::size_t _slot;
  std::size_t _offset;
};

struct ring_options {
  std::size_t slots;
  std::size_t slot_bytes;
};

namespace detail {
struct stream_closed {};
using next_chunk = std::optional<chunk_lease>;
std::shared_ptr<read_window> open_window(engine&,
                                         std::shared_ptr<io_object const>,
                                         std::vector<range>,
                                         ring_options);
exec::semi_future<next_chunk> next_chunk_async(std::shared_ptr<read_window> const&);
void close_window(std::shared_ptr<read_window> const&) noexcept;
exec::semi_future<std::size_t> read_into(engine&,
                                         std::shared_ptr<io_object const>,
                                         std::size_t offset,
                                         std::span<std::uint8_t>);
}  // namespace detail
}  // namespace kvikio::io
