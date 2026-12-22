/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/s3/list_parser.hpp"

#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace kvikio::experimental::detail::http::s3 {

namespace {

[[nodiscard]] std::string xml_unescape(std::string_view s)
{
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    if (s[i] == '&') {
      if (s.compare(i, 5, "&amp;") == 0) {
        out.push_back('&');
        i += 5;
        continue;
      }
      if (s.compare(i, 4, "&lt;") == 0) {
        out.push_back('<');
        i += 4;
        continue;
      }
      if (s.compare(i, 4, "&gt;") == 0) {
        out.push_back('>');
        i += 4;
        continue;
      }
      if (s.compare(i, 6, "&quot;") == 0) {
        out.push_back('"');
        i += 6;
        continue;
      }
      if (s.compare(i, 6, "&apos;") == 0) {
        out.push_back('\'');
        i += 6;
        continue;
      }
    }
    out.push_back(s[i]);
    ++i;
  }
  return out;
}

[[nodiscard]] constexpr bool is_xml_space(char c) noexcept
{
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

[[nodiscard]] std::string_view trim(std::string_view s) noexcept
{
  std::size_t b = 0;
  std::size_t e = s.size();
  while (b < e && is_xml_space(s[b])) {
    ++b;
  }
  while (e > b && is_xml_space(s[e - 1U])) {
    --e;
  }
  return s.substr(b, e - b);
}

[[nodiscard]] std::optional<std::string_view> element_text(std::string_view xml,
                                                           std::string_view tag,
                                                           std::size_t from = 0)
{
  std::string const open  = "<" + std::string{tag} + ">";
  std::string const close = "</" + std::string{tag} + ">";
  auto const o            = xml.find(open, from);
  if (o == std::string_view::npos) { return std::nullopt; }
  auto const s = o + open.size();
  auto const c = xml.find(close, s);
  if (c == std::string_view::npos) {
    throw std::runtime_error("kvikio: parse_list_objects_v2 unclosed <" + std::string{tag} + ">");
  }
  return xml.substr(s, c - s);
}

[[nodiscard]] std::size_t parse_unsigned_decimal(std::string_view raw, std::string_view field_name)
{
  auto const text = trim(raw);
  if (text.empty()) {
    throw std::runtime_error("kvikio: parse_list_objects_v2 empty <" + std::string{field_name} +
                             ">");
  }
  std::size_t value = 0;
  for (char const c : text) {
    if (c < '0' || c > '9') {
      throw std::runtime_error("kvikio: parse_list_objects_v2 non-numeric <" +
                               std::string{field_name} + "> '" + std::string{text} + "'");
    }
    auto const digit = static_cast<std::size_t>(c - '0');
    if (value > (std::numeric_limits<std::size_t>::max() - digit) / 10U) {
      throw std::runtime_error("kvikio: parse_list_objects_v2 <" + std::string{field_name} + "> '" +
                               std::string{text} + "' overflows size_t");
    }
    value = value * 10U + digit;
  }
  return value;
}

}  // namespace

ListObjectsV2Page parse_list_objects_v2(std::string_view xml)
{
  constexpr std::string_view k_root_open  = "<ListBucketResult";
  constexpr std::string_view k_root_close = "</ListBucketResult>";

  std::size_t root_open = std::string_view::npos;
  for (auto cand = xml.find(k_root_open); cand != std::string_view::npos;
       cand      = xml.find(k_root_open, cand + 1U)) {
    auto const after = cand + k_root_open.size();
    if (after < xml.size() && (xml[after] == '>' || is_xml_space(xml[after]))) {
      root_open = cand;
      break;
    }
  }
  if (root_open == std::string_view::npos) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 not a ListObjectsV2 response (no <ListBucketResult>)");
  }

  auto const pre = trim(xml.substr(0, root_open));
  if (!pre.empty()) {
    bool prologue_only = false;
    if (pre.size() >= 5U && pre.substr(0, 5) == "<?xml") {
      auto const end = pre.find("?>");
      prologue_only  = end != std::string_view::npos && trim(pre.substr(end + 2U)).empty();
    }
    if (!prologue_only) {
      throw std::runtime_error(
        "kvikio: parse_list_objects_v2 unexpected content before <ListBucketResult>");
    }
  }

  auto const root_open_end = xml.find('>', root_open + k_root_open.size());
  if (root_open_end == std::string_view::npos) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 truncated response (unterminated <ListBucketResult> open "
      "tag)");
  }
  auto const root_close = xml.find(k_root_close, root_open_end + 1U);
  if (root_close == std::string_view::npos) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 truncated response (missing </ListBucketResult>)");
  }

  auto const body = xml.substr(root_open_end + 1U, root_close - root_open_end - 1U);

  ListObjectsV2Page page{};

  constexpr std::string_view k_contents_open  = "<Contents>";
  constexpr std::string_view k_contents_close = "</Contents>";
  for (std::size_t pos = 0;;) {
    auto const co        = body.find(k_contents_open, pos);
    auto const stray_end = body.find(k_contents_close, pos);
    if (co == std::string_view::npos) {
      if (stray_end != std::string_view::npos) {
        throw std::runtime_error(
          "kvikio: parse_list_objects_v2 malformed page (stray </Contents>)");
      }
      break;
    }
    if (stray_end != std::string_view::npos && stray_end < co) {
      throw std::runtime_error(
        "kvikio: parse_list_objects_v2 malformed page (stray </Contents> before <Contents>)");
    }
    auto const block_begin = co + k_contents_open.size();
    auto const ce          = body.find(k_contents_close, block_begin);
    if (ce == std::string_view::npos) {
      throw std::runtime_error(
        "kvikio: parse_list_objects_v2 truncated page (unclosed <Contents>)");
    }
    auto const block = body.substr(block_begin, ce - block_begin);
    if (block.find(k_contents_open) != std::string_view::npos) {
      throw std::runtime_error(
        "kvikio: parse_list_objects_v2 malformed page (nested or unclosed <Contents>)");
    }
    auto const key = element_text(block, "Key");
    if (!key.has_value()) {
      throw std::runtime_error(
        "kvikio: parse_list_objects_v2 malformed page (<Contents> without <Key>)");
    }
    auto object_key = xml_unescape(*key);
    if (object_key.empty()) {
      throw std::runtime_error(
        "kvikio: parse_list_objects_v2 malformed page (empty <Key> in <Contents>)");
    }
    auto const size = element_text(block, "Size");
    if (!size.has_value()) {
      throw std::runtime_error("kvikio: parse_list_objects_v2 <Contents> without <Size> for key '" +
                               object_key + "'");
    }
    auto const etag = element_text(block, "ETag");
    page.entries.push_back(ListEntry{std::move(object_key),
                                     parse_unsigned_decimal(*size, "Size"),
                                     etag.has_value() ? xml_unescape(trim(*etag)) : std::string{}});
    pos = ce + k_contents_close.size();
  }

  auto const truncated = element_text(body, "IsTruncated");
  if (!truncated.has_value()) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 malformed page (missing <IsTruncated>)");
  }
  auto const truncated_text = trim(*truncated);
  if (truncated_text == "true") {
    page.is_truncated = true;
  } else if (truncated_text == "false") {
    page.is_truncated = false;
  } else {
    throw std::runtime_error("kvikio: parse_list_objects_v2 invalid <IsTruncated> value '" +
                             std::string{truncated_text} + "'");
  }

  if (auto const token = element_text(body, "NextContinuationToken"); token.has_value()) {
    page.next_continuation_token = xml_unescape(trim(*token));
  }
  if (page.is_truncated && page.next_continuation_token.empty()) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 truncated page missing non-empty <NextContinuationToken>");
  }

  if (auto const key_count = element_text(body, "KeyCount"); key_count.has_value()) {
    page.key_count = parse_unsigned_decimal(*key_count, "KeyCount");
  } else {
    page.key_count = page.entries.size();
  }

  if (!trim(xml.substr(root_close + k_root_close.size())).empty()) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 unexpected content after </ListBucketResult>");
  }

  return page;
}

}  // namespace kvikio::experimental::detail::http::s3
