/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>
#include <kvikio/logger.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/http/errc.hpp"
#include "experimental/http/header_validation.hpp"
#include "experimental/http/http_object.hpp"
#include "experimental/http/http_reactor.hpp"
#include "experimental/http/http_transport.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/http/uri_parser.hpp"
#include "experimental/request.hpp"

namespace kvikio::experimental::detail {

namespace {

struct SlicePartition {
  std::size_t begin{0};
  std::size_t end{0};
  std::size_t bytes{0};
  std::size_t non_empty{0};
};

/// Partition `[first, last)` (trimmed so both endpoints are non-empty) into `parts` non-empty
/// contiguous sub-ranges balancing total byte volume.
[[nodiscard]] std::vector<SlicePartition> partition_slices(std::span<ReadSlice const> slices,
                                                           std::size_t first,
                                                           std::size_t last,
                                                           std::size_t total_bytes,
                                                           std::size_t non_empty_slices,
                                                           std::size_t parts)
{
  assert(parts >= 1U && parts <= non_empty_slices);
  std::vector<SlicePartition> result;
  result.reserve(parts);

  if (parts == 1U) {
    result.push_back(SlicePartition{first, last, total_bytes, non_empty_slices});
    return result;
  }

  if (parts == 2U) {
    std::size_t prefix_bytes     = 0;
    std::size_t prefix_non_empty = 0;
    std::size_t best_mid         = first + 1U;
    std::size_t best_left_bytes  = 0;
    std::size_t best_left_count  = 0;
    std::size_t best_peak        = total_bytes;

    for (std::size_t i = first; i < last; ++i) {
      auto const len = slices[i].range.size;
      if (len == 0) { continue; }
      prefix_bytes += len;
      ++prefix_non_empty;
      if (prefix_non_empty == non_empty_slices) { break; }
      auto const peak = std::max(prefix_bytes, total_bytes - prefix_bytes);
      if (best_left_count == 0 || peak < best_peak) {
        best_peak       = peak;
        best_mid        = i + 1U;
        best_left_bytes = prefix_bytes;
        best_left_count = prefix_non_empty;
      }
    }

    auto left_end = best_mid;
    while (left_end > first && slices[left_end - 1U].range.size == 0) {
      --left_end;
    }
    auto right_begin = best_mid;
    while (right_begin < last && slices[right_begin].range.size == 0) {
      ++right_begin;
    }
    result.push_back(SlicePartition{first, left_end, best_left_bytes, best_left_count});
    result.push_back(SlicePartition{
      right_begin, last, total_bytes - best_left_bytes, non_empty_slices - best_left_count});
    return result;
  }

  // General `parts >= 3`: balanced contiguous greedy partitioning preserving >= 1 non-empty slice
  // per remaining partition.
  std::size_t cursor        = first;
  std::size_t rem_bytes     = total_bytes;
  std::size_t rem_non_empty = non_empty_slices;
  for (std::size_t p = 0; p < parts; ++p) {
    while (cursor < last && slices[cursor].range.size == 0) {
      ++cursor;
    }
    if (p + 1U == parts) {
      auto end = last;
      while (end > cursor && slices[end - 1U].range.size == 0) {
        --end;
      }
      result.push_back(SlicePartition{cursor, end, rem_bytes, rem_non_empty});
      break;
    }

    std::size_t const rem_parts = parts - p;
    std::size_t const target    = rem_bytes / rem_parts;
    std::size_t const max_take  = rem_non_empty - (rem_parts - 1U);
    std::size_t part_begin      = cursor;
    std::size_t part_end        = cursor;
    std::size_t part_bytes      = 0;
    std::size_t part_non_empty  = 0;

    while (cursor < last && part_non_empty < max_take) {
      auto const len = slices[cursor].range.size;
      if (len == 0) {
        ++cursor;
        continue;
      }
      if (part_non_empty > 0 && part_bytes >= target) { break; }
      part_bytes += len;
      ++part_non_empty;
      part_end = cursor + 1U;
      ++cursor;
      // Stop right after crossing target if adding another slice would overshoot further.
      if (part_bytes >= target) { break; }
    }

    result.push_back(SlicePartition{part_begin, part_end, part_bytes, part_non_empty});
    rem_bytes -= part_bytes;
    rem_non_empty -= part_non_empty;
  }
  return result;
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// HttpTransport

HttpTransport::HttpTransport(HttpOptions options,
                             http::http_pool_placement placement,
                             WorkerExitListener* on_exit,
                             std::stop_token close_stop)
  : _options{std::move(options)},
    _placement{std::move(placement)},
    _close_stop{std::move(close_stop)}
{
  // Eagerly construct context-wide OpenSSL TLS provider and DNS resolver thread so any trust-store,
  // TLS config, or thread-start failure propagates immediately and rolls back cleanly.
  _services = std::make_unique<net::shared_services>(http::make_tls_config(_options.tls),
                                                     http::make_dns_options(_options));

  auto const num_reactors = _placement.plan.num_reactors;
  assert(num_reactors > 0);
  _reactors.reserve(num_reactors);
  for (std::size_t i = 0; i < num_reactors; ++i) {
    http::HttpReactorConfig rcfg{};
    rcfg.options       = &_options;
    rcfg.services      = _services.get();
    rcfg.plan          = &_placement.plan;
    rcfg.reactor_index = i;
    rcfg.thread_name   = "kvikio-http-" + std::to_string(i);
    rcfg.on_exit       = on_exit;
    _reactors.push_back(std::make_unique<http::HttpReactor>(std::move(rcfg)));
  }

  try {
    for (auto& reactor : _reactors) {
      reactor->start();
    }
  } catch (...) {
    for (auto& reactor : _reactors) {
      reactor->shutdown();
    }
    _reactors.clear();
    throw;
  }

  try {
    auto const desc = http::describe_http_pool(_placement.plan, _placement.nic, {});
    KVIKIO_LOG_INFO("%s", desc.c_str());
    (void)desc;
  } catch (...) {
  }
}

HttpTransport::~HttpTransport()
{
  request_stop();
  join();
  _reactors.clear();
}

bool HttpTransport::accepts(ObjectImpl const& object) const noexcept
{
  return object.kind() == ObjectImpl::Kind::REMOTE_OBJECT &&
         dynamic_cast<http::RemoteObjectImpl const*>(&object) != nullptr;
}

void HttpTransport::validate_read_direct_io(DirectIoPolicy policy) const
{
  switch (policy) {
    case DirectIoPolicy::AUTO:
    case DirectIoPolicy::BUFFERED:
    case DirectIoPolicy::PREFER: return;
    case DirectIoPolicy::REQUIRE:
      throw std::system_error(
        ENOTSUP,
        std::generic_category(),
        "kvikio: DirectIoPolicy::REQUIRE is not supported for remote HTTP/S3 objects");
    default: throw_invalid("unknown DirectIoPolicy value");
  }
}

http::HttpReactor* HttpTransport::pick_control_reactor() noexcept
{
  if (_reactors.empty()) { return nullptr; }
  auto const count        = _reactors.size();
  auto const start        = _next_control_reactor.fetch_add(1U, std::memory_order_relaxed) % count;
  http::HttpReactor* best = nullptr;
  std::size_t best_bytes  = std::numeric_limits<std::size_t>::max();
  for (std::size_t i = 0; i < count; ++i) {
    auto* const r = _reactors[(start + i) % count].get();
    if (!r->is_accepting()) { continue; }
    auto const q = r->queued_bytes();
    if (best == nullptr || q < best_bytes) {
      best       = r;
      best_bytes = q;
    }
  }
  return best != nullptr ? best : _reactors[start].get();
}

void HttpTransport::run_control_blocking(std::shared_ptr<http::HttpControlJob> const& job)
{
  if (current_thread_in_reactor_worker()) {
    throw std::logic_error(
      "kvikio: blocking HTTP control operation cannot be called from a reactor worker thread");
  }
  if (_close_stop.stop_requested()) {
    throw std::system_error(canceled_error(), "kvikio: IoContext closed during HTTP control op");
  }
  auto* const reactor = pick_control_reactor();
  if (reactor == nullptr) {
    throw std::system_error(canceled_error(), "kvikio: HTTP transport has no active reactors");
  }

  std::stop_callback const close_cb{_close_stop, [&]() noexcept {
                                      job->canceled.store(true, std::memory_order_release);
                                      reactor->wake_for_abort();
                                    }};

  std::exception_ptr fatal_error;
  if (!reactor->post_control(job, fatal_error)) {
    if (fatal_error != nullptr) { std::rethrow_exception(fatal_error); }
    throw std::system_error(canceled_error(), "kvikio: HTTP reactor stopped before control op");
  }
  job->wait();
}

std::shared_ptr<ObjectImpl const> HttpTransport::open(std::string_view path,
                                                      OpenOptions const& options)
{
  if (!options.known_size.has_value() && current_thread_in_reactor_worker()) {
    throw std::logic_error(
      "kvikio: blocking IoContext::open() cannot be called from a reactor worker thread");
  }
  if (options.write_mode.has_value()) {
    throw std::system_error(
      ENOTSUP, std::generic_category(), "kvikio: remote objects are read-only");
  }
  if (options.open_hint != OpenHint::NONE && options.open_hint != OpenHint::PARQUET_FOOTER_PROBE) {
    throw_invalid("unknown OpenHint value");
  }
  if (options.known_size.has_value() && options.open_hint == OpenHint::PARQUET_FOOTER_PROBE) {
    throw_invalid("OpenOptions::known_size cannot be combined with OpenHint::PARQUET_FOOTER_PROBE");
  }
  if (!options.etag.empty() && !options.known_size.has_value()) {
    throw_invalid("OpenOptions::etag requires OpenOptions::known_size");
  }

  auto const scheme = http::classify_uri(path);
  if (scheme == http::uri_scheme_kind::s3) {
    if (_options.authorizer == nullptr) {
      throw CredentialError("kvikio: opening an s3:// URI requires HttpOptions::authorizer");
    }
    auto ref = http::parse_s3_uri(path);
    http::validate_s3_static_headers(_options.default_headers);
    http::validate_s3_static_headers(options.headers);

    if (options.known_size.has_value()) {
      return http::RemoteObjectImpl::make_s3(std::string{path},
                                             std::move(ref),
                                             *options.known_size,
                                             options.etag,
                                             _options.default_headers,
                                             options.headers);
    }
    if (options.open_hint == OpenHint::PARQUET_FOOTER_PROBE) {
      throw NotImplementedError("kvikio: OpenHint::PARQUET_FOOTER_PROBE is not implemented yet");
    }

    auto job               = std::make_shared<http::HttpControlJob>();
    job->kind              = http::HttpControlJob::Kind::HEAD;
    job->origin            = http::RemoteObjectImpl::OriginKind::S3;
    job->s3_ref            = ref;
    job->redacted_path     = http::redact_url_for_log(path);
    job->static_headers    = http::merge_headers(_options.default_headers, options.headers);
    job->capture_full_etag = true;

    run_control_blocking(job);

    if (job->error != nullptr) { std::rethrow_exception(job->error); }
    if (job->ec) {
      throw std::system_error(job->ec, "kvikio: HEAD failed for " + job->redacted_path);
    }
    if (job->result.meta.status != 200U) {
      throw std::system_error(http::make_http_error(job->result.meta.status),
                              "kvikio: HEAD returned HTTP " +
                                std::to_string(job->result.meta.status) + " for " +
                                job->redacted_path);
    }
    if (!job->result.meta.content_length.has_value()) {
      throw std::system_error(
        http::make_error_code(http::errc::http_bad_message),
        "kvikio: HEAD response missing Content-Length for " + job->redacted_path);
    }
    std::string raw_etag = !job->result.full_etag.empty()
                             ? std::move(job->result.full_etag)
                             : std::string{job->result.meta.etag.view()};
    return http::RemoteObjectImpl::make_s3(std::string{path},
                                           std::move(ref),
                                           *job->result.meta.content_length,
                                           std::move(raw_etag),
                                           _options.default_headers,
                                           options.headers);
  }

  if (scheme == http::uri_scheme_kind::http || scheme == http::uri_scheme_kind::https) {
    auto binding = http::make_direct_http_binding(path, _options.default_headers, options.headers);
    bool const dynamic_url_auth =
      (_options.authorizer != nullptr && _options.authorizer->handles_url_auth());

    if (options.known_size.has_value()) {
      return http::RemoteObjectImpl::make_direct(std::string{path},
                                                 std::move(binding),
                                                 *options.known_size,
                                                 options.etag,
                                                 _options.default_headers,
                                                 options.headers,
                                                 dynamic_url_auth);
    }
    if (options.open_hint == OpenHint::PARQUET_FOOTER_PROBE) {
      throw NotImplementedError("kvikio: OpenHint::PARQUET_FOOTER_PROBE is not implemented yet");
    }

    auto job               = std::make_shared<http::HttpControlJob>();
    job->kind              = http::HttpControlJob::Kind::HEAD;
    job->origin            = http::RemoteObjectImpl::OriginKind::DIRECT_HTTP;
    job->direct_url        = std::string{path};
    job->redacted_path     = http::redact_url_for_log(path);
    job->direct_binding    = binding;
    job->static_headers    = http::merge_headers(_options.default_headers, options.headers);
    job->capture_full_etag = true;

    run_control_blocking(job);

    if (job->error != nullptr) { std::rethrow_exception(job->error); }
    if (job->ec) {
      throw std::system_error(job->ec, "kvikio: HEAD failed for " + job->redacted_path);
    }
    if (job->result.meta.status != 200U) {
      throw std::system_error(http::make_http_error(job->result.meta.status),
                              "kvikio: HEAD returned HTTP " +
                                std::to_string(job->result.meta.status) + " for " +
                                job->redacted_path);
    }
    if (!job->result.meta.content_length.has_value()) {
      throw std::system_error(
        http::make_error_code(http::errc::http_bad_message),
        "kvikio: HEAD response missing Content-Length for " + job->redacted_path);
    }
    std::string raw_etag = !job->result.full_etag.empty()
                             ? std::move(job->result.full_etag)
                             : std::string{job->result.meta.etag.view()};
    return http::RemoteObjectImpl::make_direct(std::string{path},
                                               std::move(binding),
                                               *job->result.meta.content_length,
                                               std::move(raw_etag),
                                               _options.default_headers,
                                               options.headers,
                                               dynamic_url_auth);
  }

  throw_invalid("URI is not a supported HTTP or S3 remote path");
}

void HttpTransport::submit(RequestCore& owner,
                           ObjectImpl const& object,
                           SliceObserver* observer,
                           std::span<ReadSlice const> slices,
                           std::size_t total_bytes,
                           std::size_t non_empty_slices,
                           IoPriority requested_priority,
                           std::span<RequestNode> inline_nodes,
                           int device_id,
                           CUstream stream,
                           bool has_device_target)
{
  assert(non_empty_slices != 0 && total_bytes != 0);
  if (has_device_target) {
    throw std::system_error(
      ENOTSUP,
      std::generic_category(),
      "kvikio: device reads require a host staging pool (configure HttpOptions::host_staging)");
  }
  if (_reactors.empty()) {
    throw std::system_error(
      ENOTSUP, std::generic_category(), "kvikio: HTTP transport has no read reactors");
  }

  auto const priority =
    requested_priority == IoPriority::AUTO ? IoPriority::HIGH : requested_priority;

  // Trim leading and trailing empty slices.
  std::size_t first = 0;
  while (first < slices.size() && slices[first].range.size == 0) {
    ++first;
  }
  std::size_t last = slices.size();
  while (last > first && slices[last - 1U].range.size == 0) {
    --last;
  }
  assert(first < last);

  // Select up to `effective_fan_out` least-backlogged accepting reactors (rotating tie-breaker).
  auto const count = _reactors.size();
  auto const start = _next_reactor.fetch_add(1U, std::memory_order_relaxed) % count;
  auto const effective_fan_out =
    std::min({std::max<std::size_t>(1U, _options.fan_out), count, non_empty_slices});

  std::vector<std::pair<std::size_t, std::size_t>> ranked;
  ranked.reserve(count);
  for (std::size_t dist = 0; dist < count; ++dist) {
    auto const& r = *_reactors[(start + dist) % count];
    if (!r.is_accepting()) { continue; }
    ranked.emplace_back(r.queued_bytes(), dist);
  }
  if (ranked.empty()) {
    ranked.emplace_back(0U, 0U);
  } else {
    auto const keep = std::min(ranked.size(), effective_fan_out);
    std::partial_sort(
      ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(keep), ranked.end());
    ranked.resize(keep);
  }

  auto const parts =
    partition_slices(slices, first, last, total_bytes, non_empty_slices, ranked.size());
  auto const num_parts = parts.size();
  assert(num_parts >= 1U && num_parts == ranked.size());

  // Pre-allocate heap nodes when `num_parts > inline_nodes.size()` BEFORE setting initial tasks so
  // any `std::bad_alloc` leaves zero credits published and rolls back cleanly.
  std::size_t const inline_cap = inline_nodes.size();
  std::vector<std::unique_ptr<RequestNode>> heap_nodes;
  if (num_parts > inline_cap) {
    heap_nodes.reserve(num_parts - inline_cap);
    for (std::size_t i = inline_cap; i < num_parts; ++i) {
      heap_nodes.push_back(std::make_unique<RequestNode>());
    }
  }

  for (std::size_t p = 0; p < num_parts; ++p) {
    auto* const node = (p < inline_cap) ? &inline_nodes[p] : heap_nodes[p - inline_cap].get();
    node->init(owner,
               object,
               observer,
               slices.data(),
               parts[p].begin,
               parts[p].end,
               parts[p].bytes,
               parts[p].non_empty,
               priority,
               device_id,
               stream);
  }

  owner.set_initial_tasks(num_parts);

  for (std::size_t p = 0; p < num_parts; ++p) {
    auto* const reactor   = _reactors[(start + ranked[p].second) % count].get();
    bool const heap_owned = (p >= inline_cap);
    RequestNode* node     = heap_owned ? heap_nodes[p - inline_cap].get() : &inline_nodes[p];
    try {
      // Transfer ownership of heap node only once `enqueue()` takes it without throwing.
      if (heap_owned) {
        // Note: if `enqueue()` throws `bad_alloc` inside `deque::push_back`, `node` was NOT
        // queued so `heap_nodes[p - inline_cap]` still owns and frees it cleanly.
        reactor->enqueue(node, /*heap_owned=*/true);
        (void)heap_nodes[p - inline_cap].release();
      } else {
        reactor->enqueue(node, /*heap_owned=*/false);
      }
    } catch (...) {
      if (p == 0) {
        // Nothing was enqueued yet: propagate cleanly to `ReadOp::start_bytes()`.
        throw;
      }
      // Earlier partitions are already live on reactors: settle remaining credits cleanly and
      // return normally so `ReadOp` lives until all live reactors settle.
      auto const err = std::current_exception();
      for (std::size_t rem = p; rem < num_parts; ++rem) {
        owner.report_error(err);
      }
      return;
    }
  }
}

void HttpTransport::wake() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->wake_for_abort();
  }
}

void HttpTransport::request_stop() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->request_stop();
  }
}

void HttpTransport::join() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->shutdown();
  }
}

bool HttpTransport::on_worker_thread() const noexcept
{
  return std::any_of(_reactors.begin(), _reactors.end(), [](auto const& reactor) {
    return reactor->on_worker_thread();
  });
}

HttpTransportStats HttpTransport::stats() const noexcept
{
  HttpTransportStats total{};
  for (auto const& reactor : _reactors) {
    total.merge(reactor->stats());
  }
  return total;
}

std::unique_ptr<Transport> make_http_transport(HttpOptions const& options,
                                               http::http_pool_placement const& placement,
                                               WorkerExitListener* on_exit,
                                               std::stop_token close_stop)
{
  return std::make_unique<HttpTransport>(options, placement, on_exit, std::move(close_stop));
}

}  // namespace kvikio::experimental::detail
