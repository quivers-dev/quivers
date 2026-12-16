#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

namespace {
using Index = int64_t;
using torch::stable::Tensor;
using Scalar = torch::headeronly::ScalarType;

Index representative(Index* parents, Index node) {
    while (parents[node] != node) {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    return node;
}

Tensor cluster_t_maximum(
    const Tensor& sums, const Tensor& squares, const Tensor& source, const Tensor& target,
    double count, double threshold
) {
    if (sums.sizes().size() != 2 || squares.sizes().size() != 1
        || source.sizes().size() != 1 || target.sizes().size() != 1
        || sums.sizes()[1] != squares.numel() || source.numel() != target.numel()
        || sums.scalar_type() != Scalar::Double || squares.scalar_type() != Scalar::Double
        || source.scalar_type() != Scalar::Long || target.scalar_type() != Scalar::Long
        || !sums.is_contiguous() || !squares.is_contiguous()
        || !source.is_contiguous() || !target.is_contiguous()) {
        throw std::invalid_argument("cluster t maximum needs contiguous, aligned CPU operands");
    }

    const Index rows = sums.sizes()[0];
    const Index width = sums.sizes()[1];
    const Index edges = source.numel();
    auto result = torch::stable::new_empty(sums, std::array<Index, 1>{rows});
    auto* output = static_cast<double*>(result.mutable_data_ptr());
    const double unavailable = std::numeric_limits<double>::quiet_NaN();
    if (count <= 1.0 || !std::isfinite(threshold) || width <= 0) {
        std::fill_n(output, rows, unavailable);
        return result;
    }

    const auto* sources = static_cast<const Index*>(source.const_data_ptr());
    const auto* targets = static_cast<const Index*>(target.const_data_ptr());
    std::vector<Index> offsets(width + 1, 0), neighbors(edges);
    for (Index edge = 0; edge < edges; ++edge) {
        if (sources[edge] < 0 || sources[edge] >= width
            || targets[edge] < 0 || targets[edge] >= width) {
            std::fill_n(output, rows, unavailable);
            return result;
        }
        ++offsets[sources[edge] + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto positions = offsets;
    for (Index edge = 0; edge < edges; ++edge) {
        neighbors[positions[sources[edge]]++] = targets[edge];
    }

    const auto* dot = static_cast<const double*>(sums.const_data_ptr());
    const auto* squares_data = static_cast<const double*>(squares.const_data_ptr());
    const auto scan = [&](Index first, Index last) {
        std::vector<Index> parents(width), active;
        std::vector<unsigned char> mask(width);
        std::vector<double> masses(width), values;
        active.reserve(width);
        values.reserve(width);
        for (Index row = first; row < last; ++row) {
            active.clear();
            values.clear();
            bool valid = true;
            for (Index node = 0; node < width; ++node) {
                const double mean = dot[row * width + node] / count;
                const double square = mean * mean;
                // Round the product before the subtraction, as the checked operations do.
                volatile const double weighted = count * square;
                const double variance = (squares_data[node] - weighted) / (count - 1.0);
                const double scale = std::sqrt(variance / count);
                const double stat = mean / scale;
                if (!std::isfinite(stat) || scale == 0.0) {
                    valid = false;
                    break;
                }
                mask[node] = stat > threshold;
                if (mask[node]) {
                    parents[node] = node;
                    masses[node] = 0.0;
                    active.push_back(node);
                    values.push_back(stat);
                }
            }
            if (!valid) {
                output[row] = unavailable;
                continue;
            }
            for (const Index node : active) {
                for (Index slot = offsets[node]; slot < offsets[node + 1]; ++slot) {
                    const Index neighbor = neighbors[slot];
                    if (mask[neighbor]) {
                        const Index left = representative(parents.data(), node);
                        const Index right = representative(parents.data(), neighbor);
                        parents[std::max(left, right)] = std::min(left, right);
                    }
                }
            }
            // Accumulate in node order, as the dense scatter does.
            for (Index entry = 0; entry < static_cast<Index>(active.size()); ++entry) {
                masses[representative(parents.data(), active[entry])] += values[entry];
            }
            Index groups = 0;
            double greatest = -std::numeric_limits<double>::infinity();
            for (const Index node : active) {
                if (parents[node] == node) {
                    valid &= std::isfinite(masses[node]);
                    ++groups;
                    greatest = std::max(greatest, masses[node]);
                }
            }
            // The checked scatter leaves every unoccupied slot at zero.
            output[row] = valid ? (groups < width ? std::max(0.0, greatest) : greatest)
                                : unavailable;
        }
    };
    constexpr Index grain = 16;
    if (rows <= grain) {
        scan(0, rows);
    } else {
        torch::stable::parallel_for(0, rows, grain, scan);
    }
    return result;
}
}  // namespace

STABLE_TORCH_LIBRARY(quivers_clusters, library) {
    library.def("t_maximum(Tensor sums, Tensor squares, Tensor source, Tensor target, float count, float threshold) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(quivers_clusters, CPU, library) {
    library.impl("t_maximum", TORCH_BOX(&cluster_t_maximum));
}
