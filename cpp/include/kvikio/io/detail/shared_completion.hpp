// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <kvikio/exec/semi_future.hpp>
#include <memory>
#include <optional>

namespace kvikio::io::detail {
/// One publisher, any number of observers. The sentinel is the address of this
/// object's list anchor. After publication the stored result is immutable.
template <typename T>
class shared_completion {
  struct link {
    link* next{};
  };
  struct observer : link {
    exec::promise<T> promise;
  };
  link _published;
  std::atomic<link*> _head{};
  std::optional<exec::try_t<T>> _result;
  static_assert(std::atomic<link*>::is_always_lock_free);

 public:
  exec::semi_future<T> observe()
  {
    auto pending = std::make_unique<observer>();
    auto result  = pending->promise.get_semi_future();
    auto* node   = pending.release();
    auto head    = _head.load(std::memory_order_acquire);
    while (head != &_published) {
      node->next = head;
      if (_head.compare_exchange_weak(head, node)) return result;
    }
    std::unique_ptr<observer> owner{node};
    node->promise.set_try(exec::try_t<T>{*_result});
    return result;
  }

  void publish(exec::try_t<T> result) noexcept
  {
    _result.emplace(std::move(result));
    auto* list = _head.exchange(&_published);
    while (list) {
      std::unique_ptr<observer> node{static_cast<observer*>(list)};
      list = node->next;
      node->promise.set_try(exec::try_t<T>{*_result});
    }
  }
  ~shared_completion()
  {
    auto* node = _head.load();
    while (node && node != &_published) {
      std::unique_ptr<observer> owner{static_cast<observer*>(node)};
      node = node->next;
    }
  }
};
}  // namespace kvikio::io::detail
