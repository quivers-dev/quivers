#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

namespace {
using Index = int64_t;
using torch::stable::Tensor;
using Scalar = torch::headeronly::ScalarType;

Tensor segmented_fir(
    const Tensor& x, const Tensor& taps, const Tensor& first, Index count, bool transpose
) {
    const auto shape = x.sizes();
    if (shape.size() == 0 || taps.sizes().size() != 1 || first.sizes().size() != 1
        || first.numel() != shape[shape.size() - 1] || count < 0 || count > taps.numel()
        || x.scalar_type() != Scalar::Double || taps.scalar_type() != Scalar::Double
        || first.scalar_type() != Scalar::Bool || !x.is_contiguous()
        || !taps.is_contiguous() || !first.is_contiguous()) {
        throw std::invalid_argument("segmented FIR needs aligned contiguous CPU operands");
    }

    auto result = torch::stable::new_empty(x, shape);
    const Index length = first.numel();
    if (x.numel() == 0) {
        return result;
    }
    const Index rows = x.numel() / length;
    auto* output = static_cast<double*>(result.mutable_data_ptr());
    const auto* samples = static_cast<const double*>(x.const_data_ptr());
    const auto* coefficients = static_cast<const double*>(taps.const_data_ptr());
    const auto* starts = static_cast<const bool*>(first.const_data_ptr());
    const Index stride = transpose ? 1 : -1;
    for (Index start = 0; start < length;) {
        Index stop = start + 1;
        while (stop < length && !starts[stop]) {
            ++stop;
        }
        for (Index row = 0; row < rows; ++row) {
            for (Index t = start; t < stop; ++t) {
                const Index support = std::min(count, transpose ? stop - t : t - start + 1);
                const Index position = row * length + t;
                double total = 0.0;
                for (Index lag = 0; lag < support; ++lag) {
                    // Round the multiplication independently of the accumulating add.
                    const volatile double product = coefficients[lag] * samples[position + stride * lag];
                    total += product;
                }
                output[position] = total;
            }
        }
        start = stop;
    }
    return result;
}
}  // namespace

STABLE_TORCH_LIBRARY(quivers_signal, library) {
    library.def("segmented_fir(Tensor x, Tensor taps, Tensor first, int count, bool transpose) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(quivers_signal, CPU, library) {
    library.impl("segmented_fir", TORCH_BOX(&segmented_fir));
}
