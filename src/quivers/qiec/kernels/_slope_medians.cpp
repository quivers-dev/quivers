#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

namespace {
using Index = int64_t;
using torch::stable::Tensor;
using Scalar = torch::headeronly::ScalarType;

struct NanLast {
    bool operator()(double left, double right) const {
        return !std::isnan(left) && (std::isnan(right) || left < right);
    }
};

template <class Less>
double center(std::vector<double>& slopes, Index count, Less less) {
    const auto middle = slopes.begin() + count / 2;
    std::nth_element(slopes.begin(), middle, slopes.end(), less);
    const double lower = count % 2 == 1 ? *middle : *std::max_element(slopes.begin(), middle, less);
    const volatile double half_lower = 0.5 * lower;
    const volatile double half_upper = 0.5 * *middle;
    // Match the tensor row sum's zero initializer after the two rounded products.
    return (0.0 + half_lower) + half_upper;
}

Tensor slope_medians(const Tensor& x, const Tensor& y) {
    if (x.sizes().size() != 1 || y.sizes().size() != 1
        || x.numel() != y.numel() || x.numel() < 2
        || x.scalar_type() != Scalar::Double || y.scalar_type() != Scalar::Double
        || !x.is_contiguous() || !y.is_contiguous()) {
        throw std::invalid_argument("slope medians require equally sized contiguous double vectors");
    }
    const Index n = x.numel();
    auto result = torch::stable::new_empty(x, std::array<Index, 1>{n});
    const auto* source = static_cast<const double*>(x.const_data_ptr());
    const auto* target = static_cast<const double*>(y.const_data_ptr());
    auto* medians = static_cast<double*>(result.mutable_data_ptr());
    const double sentinel = std::numeric_limits<double>::infinity();
    const auto evaluate = [&](Index begin, Index end) {
        std::vector<double> slopes(n);
        for (Index i = begin; i < end; ++i) {
            Index count = 0;
            bool has_nan = false;
            for (Index j = 0; j < n; ++j) {
                const double width = source[j] - source[i];
                if (width == 0.0) {
                    slopes[j] = sentinel;
                } else {
                    const double slope = (target[j] - target[i]) / width;
                    slopes[j] = slope;
                    has_nan |= std::isnan(slope);
                    ++count;
                }
            }
            if (count == 0) {
                medians[i] = std::numeric_limits<double>::quiet_NaN();
            } else if (has_nan) {
                medians[i] = center(slopes, count, NanLast{});
            } else {
                medians[i] = center(slopes, count, std::less<double>{});
            }
        }
    };
    torch::stable::parallel_for(0, n, 32, evaluate);
    return result;
}
}  // namespace

STABLE_TORCH_LIBRARY(quivers_axis, library) {
    library.def("slope_medians(Tensor x, Tensor y) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(quivers_axis, CPU, library) {
    library.impl("slope_medians", TORCH_BOX(&slope_medians));
}
