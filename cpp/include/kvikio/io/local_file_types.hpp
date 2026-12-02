// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <kvikio/io/detail/local_read_state.hpp>

namespace kvikio::io::local {
using object_handle = std::shared_ptr<io_object const>;
enum class gds_policy { automatic, prefer, require };
/// One exact cache fill. id is returned unchanged in its readiness record.
struct host_fragment {
  std::size_t file_offset;
  host_view bytes;
  fragment_handle id{};
};
using host_target = std::variant<host_view, std::vector<host_fragment>>;
/// A full device destination and optional sparse cache coverage in host memory.
struct paired_target {
  host_target host;
  device_view device;
};
/// Absolute file range and final destinations. Host-only fragments cover the range.
struct read_slice {
  range source;
  std::variant<host_target, device_view, paired_target> destination;
  fragment_handle id{};
};
/// Absolute placement, independent of the order in the request vector.
struct write_slice {
  range destination;
  std::variant<std::span<std::uint8_t const>, device_view> source;
};
enum class ready_target { host, device };
struct fragment_ready {
  std::size_t slice_index;
  fragment_handle id;
  range bytes;
  ready_target target;
};

namespace detail {
using kvikio::io::detail::dispatcher;
struct batch_state;
using ready_item = std::optional<fragment_ready>;
std::shared_ptr<batch_state> start_batch(
  engine&, object_handle, std::vector<read_slice>, io_priority, gds_policy, dispatcher);
exec::semi_future<std::size_t> total(std::shared_ptr<batch_state> const&);
exec::semi_future<ready_item> next(std::shared_ptr<batch_state> const&);
void stop(batch_state&) noexcept;
exec::semi_future<void> drained(std::shared_ptr<batch_state> const&);
struct write_queue;
std::shared_ptr<write_queue> make_queue(engine&, object_handle);
exec::semi_future<std::size_t> enqueue(std::shared_ptr<write_queue> const&,
                                       std::vector<write_slice>,
                                       io_priority,
                                       direct_io_policy,
                                       gds_policy,
                                       bool flush,
                                       dispatcher);
}  // namespace detail
}  // namespace kvikio::io::local
