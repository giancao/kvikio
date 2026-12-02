// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <exec/any_sender_of.hpp>
#include <exec/start_detached.hpp>
#include <kvikio/io/local_file_types.hpp>
#include <kvikio/io/local_read.hpp>

namespace kvikio::io::local {
using scheduler_handle = ::exec::any_scheduler<::exec::any_sender<
  ::exec::any_receiver<stdexec::completion_signatures<stdexec::set_value_t(),
                                                      stdexec::set_error_t(std::exception_ptr),
                                                      stdexec::set_stopped_t()>>>>;
struct context_options {
  std::optional<scheduler_handle> default_io_scheduler;
};
struct request_options {
  io_priority priority{io_priority::automatic};
  std::optional<scheduler_handle> io_scheduler{};
  gds_policy gds{gds_policy::automatic};
};
struct write_options {
  io_priority priority{io_priority::automatic};
  std::optional<scheduler_handle> io_scheduler{};
  direct_io_policy direct_io{direct_io_policy::automatic};
  gds_policy gds{gds_policy::automatic};
  bool flush{};
};

/// All allocated destinations progress independently of observation. Each
/// next_ready() consumes one record. completion() may be awaited independently.
class read_batch {
 public:
  explicit read_batch(std::shared_ptr<detail::batch_state> s) : _state(std::move(s)) {}
  read_batch(read_batch&&) noexcept = default;
  [[nodiscard]] stdexec::sender auto completion() const
  {
    return io::detail::read_sender<std::size_t>([s = _state] { return detail::total(s); });
  }
  [[nodiscard]] stdexec::sender auto next_ready() const
  {
    return io::detail::read_sender<detail::ready_item>([s = _state] { return detail::next(s); });
  }
  [[nodiscard]] stdexec::sender auto close() const
  {
    detail::stop(*_state);
    return io::detail::read_sender<void>([s = _state] { return detail::drained(s); });
  }

 private:
  std::shared_ptr<detail::batch_state> _state;
};

/// Copies share the same write admission order and durability fence.
class file_handle {
 public:
  [[nodiscard]] io_object const* operator->() const noexcept { return _file.get(); }

 private:
  friend class io_context;
  file_handle(engine& e, object_handle f)
    : _engine(&e), _file(std::move(f)), _writes(detail::make_queue(e, _file))
  {
  }
  engine* _engine;
  object_handle _file;
  std::shared_ptr<detail::write_queue> _writes;
};

/// Borrows a started local io_uring engine. Keep the engine, destination/source
/// storage and CUDA streams alive until completion or explicit stream drain.
/// Calls admit work eagerly. Native I/O progresses on the existing reactors.
/// CPU submission runs inline by default, or on the selected stdexec scheduler.
class io_context {
 public:
  explicit io_context(engine& backend, context_options options = {})
    : _engine(backend), _options(std::move(options))
  {
    if (_engine.name() != "uring")
      throw std::invalid_argument("local sender POC requires io_uring");
  }
  /// Adopt an object already opened by this same engine (e.g. a cache generation).
  [[nodiscard]] file_handle attach(object_handle object) const
  {
    if (!object) throw std::invalid_argument("missing file");
    return {_engine, std::move(object)};
  }
  [[nodiscard]] file_handle open(std::string path, open_options opts = {}) const
  {
    return {_engine, _engine.open(std::move(path), opts)};
  }
  [[nodiscard]] file_handle open(std::string path, write_open_options opts) const
  {
    return {_engine, _engine.open_for_write(std::move(path), opts)};
  }
  /// Exact ranges. Fragment notifications and the total can be consumed independently.
  [[nodiscard]] read_batch batch_read(file_handle const& f,
                                      std::vector<read_slice> slices,
                                      request_options opts = {}) const
  {
    check(f);
    return read_batch{detail::start_batch(
      _engine, f._file, std::move(slices), opts.priority, opts.gds, dispatch(opts.io_scheduler))};
  }
  /// Submit one range eagerly. Reading across EOF returns the available byte count.
  [[nodiscard]] stdexec::sender auto read(file_handle const& f,
                                          read_slice slice,
                                          request_options opts = {}) const
  {
    auto const size     = f->size();
    auto requested      = slice.source;
    slice.source.offset = std::min(slice.source.offset, size);
    slice.source.size   = std::min(slice.source.size, size - slice.source.offset);
    // At EOF, trim cache fragments along with the logical source range.
    auto trim = [&](host_target& h) {
      if (requested.size == slice.source.size && requested.offset == slice.source.offset) return;
      if (auto* parts = std::get_if<std::vector<host_fragment>>(&h)) {
        auto end = slice.source.offset + slice.source.size;
        std::erase_if(*parts, [end](auto& p) { return p.file_offset >= end; });
        for (auto& p : *parts)
          p.bytes = p.bytes.first(std::min(p.bytes.size(), end - p.file_offset));
      }
    };
    if (auto* h = std::get_if<host_target>(&slice.destination)) trim(*h);
    if (auto* p = std::get_if<paired_target>(&slice.destination)) trim(p->host);
    return batch_read(f, {std::move(slice)}, std::move(opts)).completion();
  }
  /// Eager bounded prefetch. next() yields leases in plan order until natural EOF.
  [[nodiscard]] read_stream stream_read(file_handle const& f,
                                        std::vector<range> plan,
                                        buffer_ring ring,
                                        request_options opts = {}) const
  {
    check(f);
    if (opts.gds == gds_policy::require && !ring.slots.empty() &&
        std::holds_alternative<device_view>(ring.slots.front()))
      throw std::system_error(std::make_error_code(std::errc::operation_not_supported));
    return read_stream{io::detail::open_window(_engine,
                                               f._file,
                                               std::move(plan),
                                               std::move(ring),
                                               opts.priority,
                                               dispatch(opts.io_scheduler))};
  }
  /// Admit writes in order for this open handle. flush=true also fences earlier writes.
  [[nodiscard]] stdexec::sender auto write(file_handle const& f,
                                           std::vector<write_slice> slices,
                                           write_options opts = {}) const
  {
    check(f);
    auto result = detail::enqueue(f._writes,
                                  std::move(slices),
                                  opts.priority,
                                  opts.direct_io,
                                  opts.gds,
                                  opts.flush,
                                  dispatch(opts.io_scheduler));
    return io::detail::read_sender<std::size_t>(
      [r = std::move(result)]() mutable { return std::move(r); });
  }
  [[nodiscard]] stdexec::sender auto flush(file_handle const& f) const
  {
    return write(f, {}, {.flush = true}) | stdexec::then([](std::size_t) {});
  }

 private:
  void check(file_handle const& f) const
  {
    if (f._engine != &_engine) throw std::invalid_argument("file belongs to a different engine");
  }
  io::detail::dispatcher dispatch(std::optional<scheduler_handle> const& override) const
  {
    auto const& selected = override ? override : _options.default_io_scheduler;
    if (!selected) return {};
    return [scheduler = *selected](io::detail::dispatch_job job) {
      auto cb = std::make_shared<io::detail::dispatch_job>(std::move(job));
      ::exec::start_detached(
        stdexec::schedule(scheduler) | stdexec::then([cb]() noexcept { (*cb)({}); }) |
        stdexec::upon_error([cb](std::exception_ptr e) noexcept { (*cb)(e); }) |
        stdexec::upon_stopped(
          [cb]() noexcept { (*cb)(std::make_exception_ptr(io::detail::stream_closed{})); }));
    };
  }
  engine& _engine;
  context_options _options;
};
}  // namespace kvikio::io::local
