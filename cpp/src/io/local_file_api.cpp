// SPDX-License-Identifier: Apache-2.0
#include <kvikio/io/detail/shared_completion.hpp>
#include <kvikio/io/local_file_types.hpp>

#include <algorithm>
#include <atomic>
#include <limits>
#include <system_error>

namespace kvikio::io::local::detail {
using kvikio::io::detail::shared_completion;
using kvikio::io::detail::stream_closed;
using byte_callback = exec::invocable<void(exec::try_t<std::size_t>&&) &&>;
using void_callback = exec::invocable<void(exec::try_t<void>&&) &&>;

namespace {
void check_device(device_view d, std::size_t n)
{
  if (d.size < n || (!d.data && n)) throw std::invalid_argument("invalid device view");
}
void check_gds(gds_policy gds)
{
  if (gds == gds_policy::require)
    throw std::system_error(std::make_error_code(std::errc::operation_not_supported),
                            "the local io_uring engine stages GPU transfers");
}
std::exception_ptr short_io()
{
  return std::make_exception_ptr(
    std::system_error(std::make_error_code(std::errc::io_error), "short local file transfer"));
}
struct piece {
  fragment_ready ready;
  std::vector<prepared_io_slice> request;
  byte_callback done;
};
}  // namespace

struct batch_state {
  struct record {
    exec::promise<ready_item> publisher;
    exec::semi_future<ready_item> reader = publisher.get_semi_future();
  };
  batch_state(object_handle f, std::size_t n, std::size_t bytes)
    : file(std::move(f)), records(n), failures(n), remaining(n), logical_bytes(bytes)
  {
  }
  object_handle file;
  std::vector<record> records;
  std::vector<std::exception_ptr> failures;
  std::atomic<std::size_t> remaining, published{}, consumed{};
  std::size_t logical_bytes;
  std::atomic<bool> closed{};
  shared_completion<std::size_t> completion;
  shared_completion<ready_item> end;
  shared_completion<void> drain;
  std::exception_ptr const short_read = short_io();
  std::exception_ptr const stopped    = std::make_exception_ptr(stream_closed{});

  void finish() noexcept
  {
    std::exception_ptr error;
    for (auto const& e : failures)
      if (e) {
        error = e;
        break;
      }
    if (!error && closed.load()) error = stopped;
    auto terminal = error ? exec::try_t<ready_item>{error} : exec::try_t<ready_item>{std::in_place};
    for (auto i = published.load(); i < records.size(); ++i)
      records[i].publisher.set_try(exec::try_t<ready_item>{terminal});
    end.publish(std::move(terminal));
    completion.publish(error ? exec::try_t<std::size_t>{error}
                             : exec::try_t<std::size_t>{logical_bytes});
    drain.publish(exec::try_t<void>::make_value());
  }

  void complete(std::size_t i, fragment_ready item, exec::try_t<std::size_t> result) noexcept
  {
    if (!result.has_value())
      failures[i] = result.exception();
    else if (result.value() != item.bytes.size)
      failures[i] = short_read;
    else if (!closed.load())
      records[published.fetch_add(1)].publisher.set_value(ready_item{item});
    if (remaining.fetch_sub(1) == 1) finish();
  }
};

std::shared_ptr<batch_state> start_batch(engine& backend,
                                         object_handle file,
                                         std::vector<read_slice> slices,
                                         io_priority priority,
                                         gds_policy gds,
                                         dispatcher dispatch)
{
  if (!file) throw std::invalid_argument("missing file");
  std::vector<piece> pieces;
  auto size               = file->size();
  std::size_t total_bytes = 0;
  for (std::size_t i = 0; i < slices.size(); ++i) {
    auto& slice = slices[i];
    auto r      = slice.source;
    if (r.offset > size || r.size > size - r.offset)
      throw std::out_of_range("batch range exceeds file");
    if (r.size > SIZE_MAX - total_bytes) throw std::overflow_error("batch byte count overflow");
    total_bytes += r.size;
    auto emit = [&](range bytes, auto buffer, fragment_handle id, ready_target kind) {
      auto& p = pieces.emplace_back();
      p.ready = {i, id, bytes, kind};
      if (!bytes.empty()) {
        p.request.emplace_back(bytes, std::move(buffer));
        p.request.back().priority = priority;
      }
    };
    auto device = [&](device_view d) {
      check_gds(gds);
      check_device(d, r.size);
      if (dispatch && (d.device_id < 0 || d.stream == CU_STREAM_PER_THREAD))
        throw std::invalid_argument(
          "scheduled GPU reads require an explicit device and a transferable stream");
      device_buffer b;
      b.data      = d.data;
      b.stream    = d.stream;
      b.device_id = d.device_id;
      emit(r, std::move(b), slice.id, ready_target::device);
    };
    auto host = [&](host_target& target, bool sparse) {
      if (auto h = std::get_if<host_view>(&target)) {
        if (h->size() < r.size) throw std::length_error("host destination too small");
        host_buffer b;
        if (!r.empty()) b = host_buffer{h->data()};
        emit(r, std::move(b), slice.id, ready_target::host);
        return;
      }
      auto& fragments = std::get<std::vector<host_fragment>>(target);
      std::sort(fragments.begin(), fragments.end(), [](auto& a, auto& b) {
        return a.file_offset < b.file_offset;
      });
      auto cursor = r.offset;
      auto end    = r.offset + r.size;
      for (auto f : fragments) {
        if (f.bytes.empty() || f.file_offset < cursor || f.file_offset > end ||
            f.bytes.size() > end - f.file_offset || (!sparse && cursor != f.file_offset))
          throw std::invalid_argument("invalid host fragment coverage");
        emit(
          {f.file_offset, f.bytes.size()}, host_buffer{f.bytes.data()}, f.id, ready_target::host);
        cursor = f.file_offset + f.bytes.size();
      }
      if (!sparse && cursor != end)
        throw std::invalid_argument("incomplete host fragment coverage");
    };
    if (auto paired = std::get_if<paired_target>(&slice.destination)) {
      host(paired->host, true);
      device(paired->device);
    } else if (auto h = std::get_if<host_target>(&slice.destination))
      host(*h, false);
    else
      device(std::get<device_view>(slice.destination));
  }

  // Allocate every result and callback before any borrowed target reaches the engine.
  auto state = std::make_shared<batch_state>(std::move(file), pieces.size(), total_bytes);
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    pieces[i].done =
      byte_callback{[state, i, item = pieces[i].ready](exec::try_t<std::size_t>&& r) {
        state->complete(i, item, std::move(r));
      }};
  }
  auto issue = [&backend, state](auto& requests, std::exception_ptr error) noexcept {
    if (requests.empty()) state->finish();
    for (auto& p : requests) {
      if (error)
        std::move(p.done)(exec::try_t<std::size_t>{error});
      else if (state->closed.load())
        std::move(p.done)(exec::try_t<std::size_t>{state->stopped});
      else if (p.request.empty())
        std::move(p.done)(exec::try_t<std::size_t>{std::size_t{0}});
      else
        backend.read(*state->file, std::move(p.request)).install_callback(std::move(p.done));
    }
  };
  if (dispatch) {
    auto requests = std::make_shared<std::vector<piece>>(std::move(pieces));
    dispatch([requests, issue](std::exception_ptr error) { issue(*requests, error); });
  } else
    issue(pieces, {});
  return state;
}

exec::semi_future<std::size_t> total(std::shared_ptr<batch_state> const& s)
{
  return s->completion.observe();
}
exec::semi_future<ready_item> next(std::shared_ptr<batch_state> const& s)
{
  auto n = s->consumed.fetch_add(1);
  return n < s->records.size() ? std::move(s->records[n].reader) : s->end.observe();
}
void stop(batch_state& s) noexcept { s.closed.store(true); }
exec::semi_future<void> drained(std::shared_ptr<batch_state> const& s)
{
  return s->drain.observe();
}

// Per-open admission order also defines the durability fence. Producers publish
// nodes to a stack. The sole drainer reverses each detached list into FIFO order.
// One write at a time keeps overlapping ranges and fsync barriers well defined.
struct write_queue : std::enable_shared_from_this<write_queue> {
  struct request {
    request* next{};
    std::vector<prepared_io_slice> slices;
    io_priority priority{};
    bool flush{};
    dispatcher dispatch;
    std::size_t expected{};
    exec::promise<std::size_t> result;
    byte_callback written;
    void_callback synced;
    exec::try_t<std::size_t> bytes;
    exec::try_t<void> sync_result;
    std::atomic<bool> done{};
  };
  write_queue(engine& e, object_handle f) : backend(e), file(std::move(f)) {}
  engine& backend;
  object_handle file;
  std::atomic<request*> incoming{};
  std::atomic<std::size_t> work{};
  request* pending{};
  std::unique_ptr<request> active;
  enum phase { writing, flushing } stage{};
  std::exception_ptr const short_write = short_io();

  void submit(request* node) noexcept
  {
    node->next = incoming.load();
    while (!incoming.compare_exchange_weak(node->next, node)) {}
    pump();
  }
  void pump() noexcept
  {
    auto self = shared_from_this();
    if (work.fetch_add(1) != 0) return;
    std::size_t n = 1;
    do {
      advance();
      n = work.fetch_sub(n) - n;
    } while (n);
  }
  void advance() noexcept
  {
    for (;;) {
      if (!active) {
        if (!pending) {
          auto* node = incoming.exchange(nullptr);
          while (node) {
            auto* next = node->next;
            node->next = pending;
            pending    = node;
            node       = next;
          }
          if (!pending) return;
        }
        active.reset(pending);
        pending = pending->next;
        stage   = writing;
        if (!active->slices.empty()) {
          auto issue = [this, p = active.get()](std::exception_ptr e) noexcept {
            // The completion can retire p on another drainer. Own the callback
            // on this stack before publishing either a dispatch error or bytes.
            auto written = std::move(p->written);
            if (e)
              std::move(written)(exec::try_t<std::size_t>{e});
            else
              backend.write(*file, std::move(p->slices)).install_callback(std::move(written));
          };
          try {
            if (active->dispatch)
              active->dispatch(issue);
            else
              issue({});
          } catch (...) {
            issue(std::current_exception());
          }
          return;
        }
        active->bytes = std::size_t{0};
      } else if (!active->done.exchange(false))
        return;

      if (stage == writing && active->bytes.has_value()) {
        if (active->bytes.value() != active->expected)
          active->bytes = short_write;
        else if (active->flush) {
          stage = flushing;
          backend.flush_async(*file, active->priority).install_callback(std::move(active->synced));
          return;
        }
      }
      if (stage == flushing && active->sync_result.has_exception())
        active->bytes = active->sync_result.exception();
      auto finished = std::move(active);
      finished->result.set_try(std::move(finished->bytes));
    }
  }
};

std::shared_ptr<write_queue> make_queue(engine& backend, object_handle file)
{
  return std::make_shared<write_queue>(backend, std::move(file));
}

exec::semi_future<std::size_t> enqueue(std::shared_ptr<write_queue> const& q,
                                       std::vector<write_slice> slices,
                                       io_priority priority,
                                       direct_io_policy direct,
                                       gds_policy gds,
                                       bool flush,
                                       dispatcher dispatch)
{
  auto node      = std::make_unique<write_queue::request>();
  node->flush    = flush;
  node->dispatch = std::move(dispatch);
  node->priority = priority;
  for (auto const& s : slices) {
    auto r = s.destination;
    if (r.size > SIZE_MAX - r.offset || r.size > SIZE_MAX - node->expected)
      throw std::overflow_error("write range overflow");
    if (r.empty()) continue;
    if (direct == direct_io_policy::require &&
        (r.offset % write_granule() || r.size % write_granule()))
      throw std::invalid_argument("strict direct write requires aligned file ranges");
    if (auto host = std::get_if<std::span<std::uint8_t const>>(&s.source)) {
      if (host->size() < r.size) throw std::length_error("write source too small");
      node->slices.push_back(make_host_write_slice(r, host->data(), priority));
    } else {
      auto d = std::get<device_view>(s.source);
      check_gds(gds);
      check_device(d, r.size);
      if (d.device_id < 0 || d.stream == CU_STREAM_PER_THREAD)
        throw std::invalid_argument(
          "queued device writes require an explicit device and a transferable stream");
      node->slices.push_back(make_device_write_slice(r, d.data, d.stream, d.device_id, priority));
    }
    node->slices.back().direct_io = direct;
    node->expected += r.size;
  }

  auto* p     = node.get();
  p->written  = byte_callback{[q, p](exec::try_t<std::size_t>&& r) {
    p->bytes = std::move(r);
    p->done.store(true);
    q->pump();
  }};
  p->synced   = void_callback{[q, p](exec::try_t<void>&& r) {
    p->sync_result = std::move(r);
    p->done.store(true);
    q->pump();
  }};
  auto future = p->result.get_semi_future();
  q->submit(node.release());
  return future;
}
}  // namespace kvikio::io::local::detail
