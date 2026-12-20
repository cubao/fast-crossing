// Synced with cubao/headers include/packedrtree.hpp.
// Adapted from cubao/notshapely@fd4faaf30363fb74ef5b4e6c99bd68313a35c65f
// src/notshapely/include/packedrtree.hpp. Keep the root-first FlatGeobuf
// storage layout and allow packing directly from indexed rows.

/******************************************************************************
 *
 * Project:  FlatGeobuf
 * Purpose:  Packed RTree management
 * Author:   Björn Harrtell <bjorn at wololo dot org>
 *
 ******************************************************************************
 * Copyright (c) 2018-2020, Björn Harrtell <bjorn at wololo dot org>
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 ****************************************************************************/

// NOTE: The upstream of this file is in
// https://github.com/bjornharrtell/flatgeobuf/tree/master/src/cpp

#ifndef FLATGEOBUF_PACKEDRTREE_H_
#define FLATGEOBUF_PACKEDRTREE_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace FlatGeobuf
{

struct NodeItem
{
    double minX;
    double minY;
    double maxX;
    double maxY;
    uint64_t offset;
    double width() const { return maxX - minX; }
    double height() const { return maxY - minY; }
    static NodeItem sum(NodeItem a, const NodeItem &b)
    {
        a.expand(b);
        return a;
    }
    static NodeItem create(uint64_t offset = 0)
    {
        return {std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(),
                -1 * std::numeric_limits<double>::infinity(),
                -1 * std::numeric_limits<double>::infinity(), offset};
    }
    const NodeItem &expand(const NodeItem &r)
    {
        if (r.minX < minX)
            minX = r.minX;
        if (r.minY < minY)
            minY = r.minY;
        if (r.maxX > maxX)
            maxX = r.maxX;
        if (r.maxY > maxY)
            maxY = r.maxY;
        return *this;
    }
    bool intersects(const NodeItem &r) const
    {
        // Evaluate all axes together when scanning groups of siblings.
        return (maxX >= r.minX) & (maxY >= r.minY) & (minX <= r.maxX) &
               (minY <= r.maxY);
    }
    bool covers(const NodeItem &r) const
    {
        return minX <= r.minX && minY <= r.minY && maxX >= r.maxX &&
               maxY >= r.maxY;
    }
    std::vector<double> toVector() const
    {
        return std::vector<double>{minX, minY, maxX, maxY};
    }
};

static_assert(offsetof(NodeItem, offset) == 32 && sizeof(NodeItem) == 40,
              "Packed R-tree requires four doubles and a 64-bit offset");

inline bool operator==(const NodeItem &lhs, const NodeItem &rhs)
{
    return lhs.minX == rhs.minX && lhs.minY == rhs.minY &&
           lhs.maxX == rhs.maxX && lhs.maxY == rhs.maxY &&
           lhs.offset == rhs.offset;
}

inline bool operator!=(const NodeItem &lhs, const NodeItem &rhs)
{
    return !(lhs == rhs);
}

struct Item
{
    NodeItem nodeItem;
};

struct SearchResultItem
{
    uint64_t offset;
    uint64_t index;
};

inline bool operator==(const SearchResultItem &lhs, const SearchResultItem &rhs)
{
    return lhs.index == rhs.index && lhs.offset == rhs.offset;
}

inline bool operator!=(const SearchResultItem &lhs, const SearchResultItem &rhs)
{
    return !(lhs == rhs);
}

// Based on public domain code at
// https://github.com/rawrunprotected/hilbert_curves
inline uint32_t hilbert(uint32_t x, uint32_t y)
{
    uint32_t a = x ^ y;
    uint32_t b = 0xFFFF ^ a;
    uint32_t c = 0xFFFF ^ (x | y);
    uint32_t d = x & (y ^ 0xFFFF);

    uint32_t A = a | (b >> 1);
    uint32_t B = (a >> 1) ^ a;
    uint32_t C = ((c >> 1) ^ (b & (d >> 1))) ^ c;
    uint32_t D = ((a & (c >> 1)) ^ (d >> 1)) ^ d;

    a = A;
    b = B;
    c = C;
    d = D;
    A = ((a & (a >> 2)) ^ (b & (b >> 2)));
    B = ((a & (b >> 2)) ^ (b & ((a ^ b) >> 2)));
    C ^= ((a & (c >> 2)) ^ (b & (d >> 2)));
    D ^= ((b & (c >> 2)) ^ ((a ^ b) & (d >> 2)));

    a = A;
    b = B;
    c = C;
    d = D;
    A = ((a & (a >> 4)) ^ (b & (b >> 4)));
    B = ((a & (b >> 4)) ^ (b & ((a ^ b) >> 4)));
    C ^= ((a & (c >> 4)) ^ (b & (d >> 4)));
    D ^= ((b & (c >> 4)) ^ ((a ^ b) & (d >> 4)));

    a = A;
    b = B;
    c = C;
    d = D;
    C ^= ((a & (c >> 8)) ^ (b & (d >> 8)));
    D ^= ((b & (c >> 8)) ^ ((a ^ b) & (d >> 8)));

    a = C ^ (C >> 1);
    b = D ^ (D >> 1);

    uint32_t i0 = x ^ y;
    uint32_t i1 = b | (0xFFFF ^ (i0 | a));

    i0 = (i0 | (i0 << 8)) & 0x00FF00FF;
    i0 = (i0 | (i0 << 4)) & 0x0F0F0F0F;
    i0 = (i0 | (i0 << 2)) & 0x33333333;
    i0 = (i0 | (i0 << 1)) & 0x55555555;

    i1 = (i1 | (i1 << 8)) & 0x00FF00FF;
    i1 = (i1 | (i1 << 4)) & 0x0F0F0F0F;
    i1 = (i1 | (i1 << 2)) & 0x33333333;
    i1 = (i1 | (i1 << 1)) & 0x55555555;

    uint32_t value = ((i1 << 1) | i0);

    return value;
}

namespace detail
{
// Quantization affects only packing. Clamp before the unsigned conversion.
inline uint32_t cell(double lo, double hi, double origin, double span,
                     uint32_t limit)
{
    double v = limit * ((lo + hi) * 0.5 - origin) / span;
    return uint32_t(std::min(double(limit), std::max(0.0, v)));
}
} // namespace detail

inline uint32_t hilbert(const NodeItem &r, uint32_t hilbertMax,
                        const double minX, const double minY,
                        const double width, const double height)
{
    auto x = width ? detail::cell(r.minX, r.maxX, minX, width, hilbertMax) : 0;
    auto y =
        height ? detail::cell(r.minY, r.maxY, minY, height, hilbertMax) : 0;
    return hilbert(x, y);
}

constexpr uint32_t HILBERT_MAX = (1 << 16) - 1;

inline NodeItem calcExtent(const std::vector<NodeItem> &nodes)
{
    return std::accumulate(
        nodes.begin(), nodes.end(), NodeItem::create(0),
        [](NodeItem a, const NodeItem &b) { return a.expand(b); });
}

inline NodeItem calcExtent(const std::vector<std::shared_ptr<Item>> &items)
{
    return std::accumulate(items.begin(), items.end(), NodeItem::create(0),
                           [](NodeItem a, const std::shared_ptr<Item> &b) {
                               return a.expand(b->nodeItem);
                           });
}

namespace detail
{
// Sort compact ranks, then gather each 40-byte box once. The ordering key
// never replaces the original bounds or the (possibly sparse) insertion ID.
struct Rank
{
    uint32_t key, row;
};
template <unsigned bits> void radix_sort(std::vector<Rank> &ranks)
{
    constexpr unsigned passes = (32 + bits - 1) / bits, bins = 1u << bits;
    std::array<std::array<uint32_t, bins>, passes> offsets{};
    for (auto r : ranks)
        for (unsigned pass = 0; pass < passes; ++pass)
            ++offsets[pass][(r.key >> (bits * pass)) % bins];
    std::vector<Rank> scratch(ranks.size());
    for (unsigned pass = 0; pass < passes; ++pass) {
        auto &pos = offsets[pass];
        // A pass with a single occupied bucket cannot change the order.
        if (pos[(ranks.front().key >> (bits * pass)) % bins] == ranks.size())
            continue;
        std::exclusive_scan(pos.begin(), pos.end(), pos.begin(), 0u);
        for (auto r : ranks)
            scratch[pos[(r.key >> (bits * pass)) % bins]++] = r;
        ranks.swap(scratch);
    }
}
inline uint32_t key(const NodeItem &b, const NodeItem &extent)
{
    // PackedRTree uses descending Hilbert order.
    return ~FlatGeobuf::hilbert(b, FlatGeobuf::HILBERT_MAX, extent.minX,
                                extent.minY, extent.width(), extent.height());
}
inline void sort_ranks(std::vector<Rank> &ranks)
{
    if (ranks.size() < 128)
        std::sort(ranks.begin(), ranks.end(), [](Rank a, Rank b) {
            return a.key == b.key ? a.row < b.row : a.key < b.key;
        });
    else if (ranks.size() < 2048)
        radix_sort<8>(ranks);
    else
        radix_sort<11>(ranks);
}
// Append directly to the final storage, keeping each original offset intact.
template <class Items, class Get, class Bounds>
void appendHilbert(Items &out, size_t count, const NodeItem &extent, Get get,
                   Bounds bounds)
{
    auto append_all = [&] {
        for (size_t i = 0; i < count; ++i)
            out.push_back(get(i));
    };
    // Scaling the center by 65535 must not overflow.
    if (!std::isfinite(extent.width()) || !std::isfinite(extent.height()) ||
        std::max({std::abs(extent.minX), std::abs(extent.minY),
                  std::abs(extent.maxX), std::abs(extent.maxY)}) >= 1e300) {
        append_all();
        return;
    }
    if (count > UINT32_MAX) {
        auto first = out.size();
        append_all();
        std::sort(out.begin() + first, out.end(),
                  [&](const auto &a, const auto &b) {
                      return key(bounds(a), extent) < key(bounds(b), extent);
                  });
        return;
    }
    // Hoist the collapsed-axis checks out of the loop so the compiler
    // can vectorize the Hilbert transform. Equal endpoints map to cell 0.
    auto fill = [&](std::vector<Rank> &group, const NodeItem &e) {
        double sx = e.width() == 0 ? 1.0 : e.width();
        double sy = e.height() == 0 ? 1.0 : e.height();
        for (auto &rank : group) {
            const auto b = bounds(get(rank.row));
            auto x = cell(b.minX, b.maxX, e.minX, sx, HILBERT_MAX);
            auto y = cell(b.minY, b.maxY, e.minY, sy, HILBERT_MAX);
            rank.key = ~FlatGeobuf::hilbert(x, y);
        }
    };
    std::vector<Rank> ranks(count);
    for (size_t i = 0; i < count; ++i)
        ranks[i].row = uint32_t(i);
    fill(ranks, extent);
    sort_ranks(ranks);
    // A remote outlier can map a dense cluster to a single Hilbert cell.
    // Refine large ties once using the local extent.
    for (size_t i = 0; i < ranks.size();) {
        size_t end = i + 1;
        while (end < ranks.size() && ranks[end].key == ranks[i].key)
            ++end;
        if (end - i >= 128) {
            NodeItem local = NodeItem::create();
            for (size_t j = i; j < end; ++j)
                local.expand(bounds(get(ranks[j].row)));
            if ((local.width() || local.height()) && local != extent) {
                std::vector<Rank> group(ranks.begin() + i, ranks.begin() + end);
                fill(group, local);
                sort_ranks(group);
                std::copy(group.begin(), group.end(), ranks.begin() + i);
            }
        }
        i = end;
    }
    for (auto r : ranks)
        out.push_back(get(r.row));
}
template <class Items, class Bounds>
void appendHilbert(Items &out, const Items &entries, const NodeItem &extent,
                   Bounds bounds)
{
    appendHilbert(
        out, entries.size(),
        extent, [&](size_t i) -> const auto & { return entries[i]; }, bounds);
}
inline constexpr auto identity = [](const NodeItem &v) -> const NodeItem & {
    return v;
};
} // namespace detail

template <class ITEM_TYPE> void hilbertSort(std::deque<ITEM_TYPE> &items)
{
    auto extent = NodeItem::create();
    for (const auto &item : items)
        extent.expand(item.nodeItem);
    std::deque<ITEM_TYPE> sorted;
    detail::appendHilbert(
        sorted, items, extent,
        [](const auto &v) -> const NodeItem & { return v.nodeItem; });
    items.swap(sorted);
}

inline void hilbertSort(std::vector<NodeItem> &items, const NodeItem &extent)
{
    std::vector<NodeItem> sorted;
    sorted.reserve(items.size());
    detail::appendHilbert(sorted, items, extent, detail::identity);
    items.swap(sorted);
}
inline void hilbertSort(std::vector<NodeItem> &items)
{
    hilbertSort(items, calcExtent(items));
}
inline void hilbertSort(std::vector<std::shared_ptr<Item>> &items,
                        const NodeItem &extent)
{
    std::vector<std::shared_ptr<Item>> sorted;
    sorted.reserve(items.size());
    detail::appendHilbert(
        sorted, items, extent,
        [](const auto &v) -> const NodeItem & { return v->nodeItem; });
    items.swap(sorted);
}
inline void hilbertSort(std::vector<std::shared_ptr<Item>> &items)
{
    hilbertSort(items, calcExtent(items));
}

/**
 * Packed R-Tree
 * Based on https://github.com/mourner/flatbush
 */
class PackedRTree
{
  public:
    using Hit = std::pair<double, uint64_t>;
    using Filter = std::function<bool(const NodeItem &)>;
    enum class LeafOrder
    {
        Hilbert,
        Preserve
    };

  private:
    NodeItem _extent = NodeItem::create();
    std::vector<NodeItem> _nodeItems;
    uint64_t _numItems = 0;
    uint64_t _numNodes = 0;
    uint16_t _nodeSize = 0;
    std::vector<std::pair<uint64_t, uint64_t>> _levelBounds;
    void init(const uint16_t nodeSize)
    {
        _nodeSize = nodeSize;
        _levelBounds = generateLevelBounds(_numItems, _nodeSize);
        _numNodes = _levelBounds.front().second;
        if (_numNodes > _nodeItems.max_size())
            throw std::length_error("Packed tree too large");
        _nodeItems.reserve(_numNodes);
        _nodeItems.resize(_numNodes - _numItems);
    }
    void generateNodes(bool checkOffsets = false)
    {
        for (uint32_t i = 0; i < _levelBounds.size() - 1; i++) {
            auto pos = _levelBounds[i].first;
            auto end = _levelBounds[i].second;
            auto newpos = _levelBounds[i + 1].first;
            while (pos < end) {
                if (checkOffsets && _nodeItems[newpos].offset != pos)
                    throw std::invalid_argument("Invalid tree offset");
                NodeItem node = NodeItem::create(pos);
                for (uint32_t j = 0; j < _nodeSize && pos < end; j++)
                    node.expand(_nodeItems[pos++]);
                _nodeItems[newpos++] = node;
            }
        }
    }

  public:
    PackedRTree() = default;
    // Read rows on demand so callers with their own coordinate storage
    // can pack directly into the tree without a temporary vector of boxes.
    template <class GetNode>
    PackedRTree(size_t count, uint16_t nodeSize, GetNode get,
                LeafOrder order = LeafOrder::Hilbert)
        : _numItems(count)
    {
        init(nodeSize);
        for (size_t i = 0; i < count; ++i)
            _extent.expand(get(i));
        if (order == LeafOrder::Hilbert && count > nodeSize)
            detail::appendHilbert(_nodeItems, count, _extent, get,
                                  detail::identity);
        else
            for (size_t i = 0; i < count; ++i)
                _nodeItems.push_back(get(i));
        generateNodes();
    }

    explicit PackedRTree(const std::vector<NodeItem> &nodes,
                         uint16_t nodeSize = 16,
                         LeafOrder order = LeafOrder::Hilbert)
        : PackedRTree(
              nodes.size(), nodeSize,
              [&](size_t i) -> const NodeItem & { return nodes[i]; }, order)
    {
    }

    // Existing callers that supply an extent have already ordered the leaves.
    PackedRTree(const std::vector<NodeItem> &nodes, const NodeItem &extent,
                const uint16_t nodeSize = 16)
        : _extent(extent), _numItems(nodes.size())
    {
        init(nodeSize);
        _nodeItems.insert(_nodeItems.end(), nodes.begin(), nodes.end());
        generateNodes();
    }
    PackedRTree(const std::vector<std::shared_ptr<Item>> &items,
                const NodeItem &extent, const uint16_t nodeSize = 16)
        : _extent(extent), _numItems(items.size())
    {
        init(nodeSize);
        for (const auto &item : items)
            _nodeItems.push_back(item->nodeItem);
        generateNodes();
    }

    // The packed stream can start at an unaligned protobuf byte offset.
    // Never reorder imported leaves. Validate child links before using the
    // contiguous-range shortcut and reconstruct bounds from the leaves.
    PackedRTree(const void *data, const uint64_t numItems,
                const uint16_t nodeSize)
        : _numItems(numItems)
    {
        if (!data)
            throw std::invalid_argument("Missing packed tree data");
        init(nodeSize);
        _nodeItems.resize(_numNodes);
        std::memcpy(_nodeItems.data(), data, size());
        generateNodes(true);
        _extent.expand(_nodeItems.front());
    }

    const auto &getNodes() const { return _nodeItems; }
    const auto &getLevelBounds() const { return _levelBounds; }
    template <class F> void leaves(F fn) const
    {
        for (auto i = _numNodes - _numItems; i < _numNodes; ++i)
            fn(_nodeItems[i]);
    }

  private:
    static double distance(const NodeItem &b, double x, double y)
    {
        return std::hypot(std::max({0., b.minX - x, x - b.maxX}),
                          std::max({0., b.minY - y, y - b.maxY}));
    }

    // For a short, unfiltered result list, descend into the closest child
    // first. Its hits tighten the radius before visiting any siblings. Keep
    // ties at the cutoff eligible for a smaller insertion ID.
    void nearest_small(size_t i, size_t level, double x, double y, size_t k,
                       double &radius, std::vector<Hit> &hits) const
    {
        auto first = _nodeItems[i].offset;
        auto end = std::min(first + _nodeSize, _levelBounds[level - 1].second);
        if (level == 1) {
            for (auto j = first; j < end; ++j) {
                auto &v = _nodeItems[j];
                Hit hit{distance(v, x, y), v.offset};
                if (hit.first > radius ||
                    (hits.size() == k && hit >= hits.back()))
                    continue;
                if (hits.size() == k)
                    hits.pop_back();
                hits.insert(std::lower_bound(hits.begin(), hits.end(), hit),
                            hit);
                if (hits.size() == k)
                    radius = hits.back().first;
            }
            return;
        }
        std::array<double, 32> bounds;
        auto closest = first;
        for (auto j = first; j < end; ++j) {
            bounds[j - first] = distance(_nodeItems[j], x, y);
            if (bounds[j - first] < bounds[closest - first])
                closest = j;
        }
        if (bounds[closest - first] > radius)
            return;
        nearest_small(closest, level - 1, x, y, k, radius, hits);
        for (auto j = first; j < end; ++j)
            if (j != closest && bounds[j - first] <= radius)
                nearest_small(j, level - 1, x, y, k, radius, hits);
    }

  public:
    template <class F> bool visit_ranges(const NodeItem &q, F fn) const
    {
        // Choose once per query. Small nodes have too few siblings to
        // amortize a grouped scan and the handling of its final partial group.
        if (!_numItems)
            return false;
        return _nodeSize >= 12 ? traverse<true>(q, fn) : traverse<false>(q, fn);
    }

  private:
    template <bool grouped, class F>
    bool traverse(const NodeItem &q, F &fn) const
    {
        auto walk = [&](auto &&self, size_t i, size_t level) -> bool {
            auto &v = _nodeItems[i];
            auto start = v.offset;
            auto end =
                std::min(start + _nodeSize, _levelBounds[level - 1].second);
            // All descendants of a covered node occupy one leaf interval.
            if (q.covers(v)) {
                while (--level) {
                    start = _nodeItems[start].offset;
                    end = std::min(_nodeItems[end - 1].offset + _nodeSize,
                                   _levelBounds[level - 1].second);
                }
                return fn(_nodeItems.data() + start, size_t(end - start));
            }
            auto scan = [&](auto child) {
                auto j = start;
                // Test independent siblings together. Process hits in order
                // so scalar filters and early exit keep their semantics.
                if constexpr (grouped) {
                    for (; j + 3 < end; j += 4) {
                        bool a = q.intersects(_nodeItems[j]),
                             b = q.intersects(_nodeItems[j + 1]);
                        bool c = q.intersects(_nodeItems[j + 2]),
                             d = q.intersects(_nodeItems[j + 3]);
                        if (!(a | b | c | d))
                            continue;
                        if ((a && child(j)) || (b && child(j + 1)) ||
                            (c && child(j + 2)) || (d && child(j + 3)))
                            return true;
                    }
                }
                for (; j < end; ++j)
                    if (q.intersects(_nodeItems[j]) && child(j))
                        return true;
                return false;
            };
            if (level == 1)
                return scan([&](auto j) {
                    return fn(_nodeItems.data() + j, size_t(1));
                });
            return scan([&](auto j) { return self(self, j, level - 1); });
        };
        return q.intersects(_nodeItems[0]) &&
               walk(walk, 0, _levelBounds.size() - 1);
    }

  public:
    template <class F> bool visit(const NodeItem &q, F fn) const
    {
        return visit_ranges(q, [&](const NodeItem *start, size_t count) {
            for (size_t i = 0; i < count; ++i)
                if (fn(start[i]))
                    return true;
            return false;
        });
    }
    template <class Index>
    void append_matches(const NodeItem &q, std::vector<Index> &ids) const
    {
        visit_ranges(q, [&](const NodeItem *start, size_t count) {
            if (count == 1)
                ids.push_back(Index(start->offset));
            else {
                size_t first = ids.size();
                ids.resize(first + count);
                for (size_t i = 0; i < count; ++i)
                    ids[first + i] = Index(start[i].offset);
            }
            return false;
        });
    }
    std::vector<Hit> nearest(double x, double y, size_t k, double radius,
                             const Filter &accept) const
    {
        std::vector<Hit> hits;
        if (!k || !_numItems)
            return hits;
        if (!accept && k <= 16 && _nodeSize <= 32) {
            hits.reserve(k);
            nearest_small(0, _levelBounds.size() - 1, x, y, k, radius, hits);
            return hits;
        }
        if (!accept && k >= _numItems && std::isinf(radius)) {
            hits.reserve(_numItems);
            leaves([&](const NodeItem &b) {
                hits.emplace_back(distance(b, x, y), b.offset);
            });
            std::sort(hits.begin(), hits.end());
            return hits;
        }
        // Filters observe best-first candidate order, including reentrant
        // queries. Keep the queue local to this call.
        using Entry = std::tuple<double, size_t, size_t>;
        std::vector<Entry> queue;
        queue.reserve(std::min<size_t>(_numItems, 128));
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>>
            pending(std::greater<Entry>{}, std::move(queue));
        hits.reserve(std::min({getNumItems(), k, size_t(128)}));
        pending.emplace(distance(_nodeItems[0], x, y), _levelBounds.size() - 1,
                        0);
        while (!pending.empty()) {
            auto [d, level, i] = pending.top();
            if (d > radius)
                break;
            pending.pop();
            auto &v = _nodeItems[i];
            if (!level) {
                if (!accept || accept(v)) {
                    hits.emplace_back(d, v.offset);
                    if (hits.size() == k)
                        radius = d;
                }
                continue;
            }
            auto end =
                std::min(v.offset + _nodeSize, _levelBounds[level - 1].second);
            for (auto j = v.offset; j < end; ++j) {
                auto dist = distance(_nodeItems[j], x, y);
                if (dist <= radius)
                    pending.emplace(dist, level - 1, j);
            }
        }
        // Best-first traversal emits distances in order. Only ties can
        // leave insertion IDs out of order, including ties at the cutoff.
        if (!std::is_sorted(hits.begin(), hits.end()))
            std::sort(hits.begin(), hits.end());
        if (hits.size() > k)
            hits.resize(k);
        return hits;
    }

    std::vector<SearchResultItem> search(double minX, double minY, double maxX,
                                         double maxY) const
    {
        std::vector<SearchResultItem> results;
        visit_ranges({minX, minY, maxX, maxY, 0},
                     [&](const NodeItem *p, size_t count) {
                         auto first = uint64_t(p - _nodeItems.data()) -
                                      (_numNodes - _numItems);
                         for (size_t i = 0; i < count; ++i)
                             results.push_back({p[i].offset, first + i});
                         return false;
                     });
        return results;
    }

  private:
    // A single leaf still has its own root. Use the same recurrence to
    // validate buffer sizes and to build the level table.
    template <class F>
    static uint64_t levels(uint64_t n, uint16_t nodeSize, F emit)
    {
        if (nodeSize < 2)
            throw std::invalid_argument("Node size must be at least 2");
        if (!n)
            throw std::invalid_argument("Cannot create empty tree");
        if (n > (uint64_t{1} << 56))
            throw std::overflow_error("Number of items too large");
        uint64_t total = n;
        emit(0, n);
        do {
            n = (n + nodeSize - 1) / nodeSize;
            emit(total, total + n);
            total += n;
        } while (n != 1);
        return total;
    }

  public:
    static std::vector<std::pair<uint64_t, uint64_t>>
    generateLevelBounds(uint64_t numItems, uint16_t nodeSize)
    {
        std::vector<std::pair<uint64_t, uint64_t>> bounds;
        const auto total =
            levels(numItems, nodeSize,
                   [&](uint64_t a, uint64_t b) { bounds.emplace_back(a, b); });
        // The stream stores the root first. Level zero remains the leaves.
        for (auto &range : bounds)
            range = {total - range.second, total - range.first};
        return bounds;
    }
    static uint64_t nodeCount(uint64_t numItems, uint16_t nodeSize)
    {
        return levels(numItems, nodeSize, [](uint64_t, uint64_t) {});
    }
    uint64_t size() const { return _numNodes * sizeof(NodeItem); }
    static uint64_t size(uint64_t numItems, uint16_t nodeSize = 16)
    {
        return nodeCount(numItems, nodeSize) * sizeof(NodeItem);
    }
    void streamWrite(
        const std::function<void(const uint8_t *, size_t)> &writeData) const
    {
        writeData(reinterpret_cast<const uint8_t *>(_nodeItems.data()),
                  static_cast<size_t>(_numNodes * sizeof(NodeItem)));
    }

    NodeItem getExtent() const { return _extent; }
    size_t getNumItems() const { return _numItems; }
    size_t getNumNodes() const { return _numNodes; }
    size_t getNodeSize() const { return _nodeSize; }
};

} // namespace FlatGeobuf

#endif
