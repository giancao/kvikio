/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <kvikio/experimental/http_options.hpp>

#include "experimental/http/header_validation.hpp"
#include "experimental/http/http_object.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/net/uring_transport.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail::http {

/**
 * @brief One control-plane HTTP exchange (`HEAD`, and later `PROBE`/`LIST`/`WARM`) routed through
 * an `HttpReactor` worker thread.
 */
struct HttpControlJob {
  enum class Kind : std::uint8_t {
    HEAD,
    PROBE,
    LIST,
    WARM,
  };

  /// Optional caller-owned lease/budget object; declared first so it outlives `result`.
  std::shared_ptr<void> retained{};

  Kind kind{Kind::HEAD};
  RemoteObjectImpl::OriginKind origin{RemoteObjectImpl::OriginKind::S3};
  ObjectRef s3_ref{};
  std::string direct_url{};
  std::string redacted_path{};
  std::optional<direct_http_binding> direct_binding{};
  std::vector<HttpHeader> static_headers{};
  std::string bucket{};
  std::string query{};
  std::size_t probe_bytes{0};
  std::size_t tag{0};
  bool fresh_connection{false};
  bool capture_full_etag{true};

  std::size_t attempt{0};
  bool stale_retried{false};
  std::atomic<bool> canceled{false};

  // Outcome published by the worker before setting `done = true`.
  net::exchange_result result{};
  std::error_code ec{};
  bool exhausted{false};
  std::string last_error{};
  std::exception_ptr error{};

  /// Optional completion callback invoked on the worker thread after `done = true`.
  std::function<void(std::shared_ptr<HttpControlJob> const&)> on_done{};

  std::mutex mutex;
  std::condition_variable cv;
  bool done{false};

  void wait()
  {
    std::unique_lock lock{mutex};
    cv.wait(lock, [this] { return done; });
  }
};

/// Startup configuration for one `HttpReactor`.
struct HttpReactorConfig {
  HttpOptions const* options{nullptr};
  net::shared_services* services{nullptr};
  http_pool_plan const* plan{nullptr};
  std::size_t reactor_index{0};
  std::string thread_name{};
  WorkerExitListener* on_exit{nullptr};
  std::span<void* const> staging_blocks{};
  std::size_t staging_block_bytes{0};
};

/**
 * @brief Single-threaded HTTP/1.1 + TLS io_uring reactor worker.
 *
 * Owns its own `net::uring_transport`, connection slots, retry timer/heap, and 2-tier priority
 * intake queue protected by `_intake_mutex`. Supports both `HttpWaitMode::EPOLL` and
 * `HttpWaitMode::URING`.
 */
class HttpReactor final {
 public:
  explicit HttpReactor(HttpReactorConfig config);
  ~HttpReactor();

  HttpReactor(HttpReactor const&)            = delete;
  HttpReactor& operator=(HttpReactor const&) = delete;

  /// Spawn the worker thread and wait until ring setup, `watch_fd` probe (in URING mode), and
  /// placement finish. Propagates any startup error after joining the thread cleanly.
  void start();

  /// Enqueue a `RequestNode` onto the 2-tier priority intake queue. If `heap_owned` is true, the
  /// reactor deletes `node` once all slices in the node are expanded or canceled.
  /// If the reactor is no longer accepting, deletes `node` (when `heap_owned`) and settles its
  /// credit with an error/cancellation directly.
  void enqueue(RequestNode* node, bool heap_owned);

  /// Post a control-plane job (`HEAD`, etc.). Returns `false` (leaving `job` untouched) if the
  /// reactor is no longer accepting; when rejected due to a fatal worker fault, stores that
  /// exception in @p fatal_out (otherwise resets @p fatal_out to null).
  [[nodiscard]] bool post_control(std::shared_ptr<HttpControlJob> job,
                                  std::exception_ptr& fatal_out);

  /// Wake the worker immediately to scan for stopped data requests and canceled control jobs.
  void wake_for_abort() noexcept;

  /// Request asynchronous best-effort warm-up of idle connection slots for @p bucket.
  void warmup(std::string bucket) noexcept;

  /// Stop accepting new work and wake the worker to cancel and drain all in-flight operations.
  void request_stop() noexcept;

  /// Request stop and join the worker thread.
  void shutdown() noexcept;

  [[nodiscard]] bool on_worker_thread() const noexcept;
  [[nodiscard]] bool is_accepting() const noexcept
  {
    return _accepting_hint.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t queued_bytes() const noexcept
  {
    return _queued_bytes.load(std::memory_order_relaxed);
  }
  [[nodiscard]] HttpTransportStats stats() const noexcept;

 private:
  struct IncomingNode {
    RequestNode* node{nullptr};
    bool heap_owned{false};
    bool started{false};
  };

  struct WorkerState;

  void write_wakeup() noexcept;
  void worker_entry(std::mutex& start_mutex,
                    std::condition_variable& start_cv,
                    bool& start_done,
                    std::exception_ptr& start_error) noexcept;

  HttpReactorConfig _config;
  int _wakeup_fd{-1};

  std::mutex _intake_mutex;
  std::deque<IncomingNode> _high_incoming;
  std::deque<IncomingNode> _low_incoming;
  std::deque<std::shared_ptr<HttpControlJob>> _control_incoming;
  bool _abort_requested{false};
  bool _warm_requested{false};
  std::string _warm_bucket{};
  bool _stop_requested{false};
  bool _accepting{true};
  bool _sleeping{false};
  std::exception_ptr _fatal_error{};

  alignas(64) std::atomic<std::size_t> _queued_bytes{0};
  std::atomic<bool> _accepting_hint{true};

  mutable std::mutex _stats_mutex;
  HttpTransportStats _published_stats{};

  std::thread _worker;
  std::atomic<std::thread::id> _worker_id{};
};

/// Convert public `HttpTlsOptions` to internal `tls::config`.
[[nodiscard]] tls::config make_tls_config(HttpTlsOptions const& opts);

/// Build `net::dns_options` from `HttpOptions`.
[[nodiscard]] net::dns_options make_dns_options(HttpOptions const& opts) noexcept;

/// White-box test observer invoked inside `epoll_wait_precise` when the `epoll_pwait2` syscall
/// path executes (passing the exact `timespec` sent to the kernel, syscall rc, and errno).
using EpollPwait2Observer = void (*)(timespec const* timeout, int rc, int err) noexcept;

/// Install or clear a process-wide white-box observer for `epoll_pwait2` waits.
void set_epoll_pwait2_observer_for_testing(EpollPwait2Observer observer) noexcept;

/// White-box test observer invoked on every `HttpWaitMode::URING` reactor wait right before
/// `uring_transport::wait()` (`timeout_ns < 0` means infinite).
using UringWaitObserver = void (*)(std::int64_t timeout_ns) noexcept;

/// Install or clear a process-wide white-box observer for `URING` reactor waits.
void set_uring_wait_observer_for_testing(UringWaitObserver observer) noexcept;

/// White-box test toggle: bypasses the pure-device `hard_max` staging clamp so tests can exercise
/// deterministic `ENOMEM` exhaustion when zero blocks are held in flight.
void set_disable_staging_hard_cap_for_testing(bool disable) noexcept;

}  // namespace kvikio::experimental::detail::http
