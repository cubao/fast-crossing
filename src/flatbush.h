// should sync
// - https://github.com/cubao/fast-crossing/blob/master/src/flatbush.h
// - https://github.com/cubao/headers/tree/main/include/cubao/flatbush.h

#pragma once

// based on https://github.com/IMQS/flatbush/blob/master/flatbush.h

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include "packedrtree.hpp"

namespace flatbush
{

template <typename TCoord> class FlatBush
{
  public:
    using LabelType = Eigen::Vector2i;
    using BoxType = Eigen::Vector4d;
    using BoxesType = Eigen::Matrix<double, Eigen::Dynamic, 4, Eigen::RowMajor>;
    using LabelsType = Eigen::Matrix<int, Eigen::Dynamic, 2, Eigen::RowMajor>;
    using PolylineType =
        Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor>;

    struct Box
    {
        int Index;
        TCoord MinX;
        TCoord MinY;
        TCoord MaxX;
        TCoord MaxY;
        bool PositiveUnion(const Box &b) const
        {
            return b.MaxX >= MinX && b.MinX <= MaxX && //
                   b.MaxY >= MinY && b.MinY <= MaxY;
        }
    };

    int NodeSize = 16;

    FlatBush() = default;
    FlatBush(int N) { Reserve(N); }
    void Reserve(int size);
    int Add(TCoord minX, TCoord minY, TCoord maxX, TCoord maxY, //
            int label0 = -1,
            int label1 = -1); // Return the insertion index.
    int Add(const Eigen::Ref<const PolylineType> &polyline, int label0 = -1);
    void Finish();                        // Build the index
    void Search(TCoord minX, TCoord minY, //
                TCoord maxX, TCoord maxY,
                std::vector<int> &results) const;     // Search for items
    std::vector<int> Search(TCoord minX, TCoord minY, // Search for items
                            TCoord maxX, TCoord maxY) const;
    int Size() const { return index_ ? int(index_->getNumItems()) : 0; }
    // A batch can keep querying this tree while its owner is rebuilt.
    std::shared_ptr<const FlatGeobuf::PackedRTree> snapshot() const
    {
        return index_;
    }

    Eigen::Map<const BoxesType> boxes() const
    {
        return Eigen::Map<const BoxesType>(
            raw_Boxes.empty() ? nullptr : raw_Boxes.front().data(),
            raw_Boxes.size(), 4);
    }
    Eigen::Map<const LabelsType> labels() const
    {
        return Eigen::Map<const LabelsType>(
            Labels.empty() ? nullptr : Labels.front().data(), Labels.size(), 2);
    }

    Eigen::Vector4d box(int index) const { return raw_Boxes[index]; }
    Eigen::Vector2i label(int index) const { return Labels[index]; }

  private:
    std::vector<BoxType, Eigen::aligned_allocator<BoxType>> raw_Boxes;
    std::vector<LabelType, Eigen::aligned_allocator<LabelType>> Labels;
    std::shared_ptr<const FlatGeobuf::PackedRTree> index_;
};

template <typename TCoord> void FlatBush<TCoord>::Reserve(int size)
{
    raw_Boxes.reserve(size);
    Labels.reserve(size);
}

template <typename TCoord>
int FlatBush<TCoord>::Add(TCoord x0, TCoord y0, TCoord x1, TCoord y1,
                          int label0, int label1)
{
    if (raw_Boxes.size() >= std::numeric_limits<int>::max())
        throw std::length_error("FlatBush index too large");
    int index = raw_Boxes.size();
    raw_Boxes.emplace_back(x0, y0, x1, y1);
    Labels.emplace_back(label0, label1);
    index_.reset();
    return index;
}

template <typename TCoord>
int FlatBush<TCoord>::Add(const Eigen::Ref<const PolylineType> &polyline,
                          int label0)
{
    int index = raw_Boxes.size();
    int r = polyline.rows();
    for (int i = 0; i < r - 1; ++i) {
        const auto prev = polyline.row(i);
        const auto curr = polyline.row(i + 1);
        Add(prev[0], prev[1], curr[0], curr[1], label0, i);
    }
    return index;
}

template <typename TCoord> void FlatBush<TCoord>::Finish()
{
    if (raw_Boxes.empty() || index_)
        return;
    NodeSize = std::clamp(NodeSize, 2, 65535);
    // Keep the raw segment direction and labels in insertion order. Only
    // normalized XY bounds and their insertion IDs go into the packed tree.
    index_ = std::make_shared<FlatGeobuf::PackedRTree>(
        raw_Boxes.size(), uint16_t(NodeSize), [&](size_t i) {
            const auto &b = raw_Boxes[i];
            return FlatGeobuf::NodeItem{
                std::min(b[0], b[2]), std::min(b[1], b[3]),
                std::max(b[0], b[2]), std::max(b[1], b[3]), i};
        });
}

template <typename TCoord>
std::vector<int> FlatBush<TCoord>::Search(TCoord minX, TCoord minY, //
                                          TCoord maxX, TCoord maxY) const
{
    std::vector<int> results;
    Search(minX, minY, maxX, maxY, results);
    return results;
}

template <typename TCoord>
void FlatBush<TCoord>::Search(TCoord minX, TCoord minY, //
                              TCoord maxX, TCoord maxY,
                              std::vector<int> &results) const
{
    if (index_)
        index_->append_matches(
            {double(minX), double(minY), double(maxX), double(maxY), 0},
            results);
}

// From https://github.com/rawrunprotected/hilbert_curves (public domain)
inline uint32_t Interleave(uint32_t x)
{
    x = (x | (x << 8)) & 0x00FF00FF;
    x = (x | (x << 4)) & 0x0F0F0F0F;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 1)) & 0x55555555;
    return x;
}

inline uint32_t HilbertXYToIndex(uint32_t n, uint32_t x, uint32_t y)
{
    return FlatGeobuf::hilbert(x << (16 - n), y << (16 - n)) >> (32 - 2 * n);
}
} // namespace flatbush
