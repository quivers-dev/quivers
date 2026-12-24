#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

namespace {
using Tensor = torch::stable::Tensor;
using Scalar = torch::headeronly::ScalarType;
using Index = int64_t;

void mean_out(Tensor& out, const Tensor& values) {
    using torch::stable::detail::from;
    using torch::stable::detail::to;
    const std::array<Index, 1> axis{-1};
    std::array<StableIValue, 5> stack{
        from(values),
        from(std::optional<torch::headeronly::IntHeaderOnlyArrayRef>(axis)),
        from(false),
        from(std::optional<Scalar>()),
        from(out),
    };
    STABLE_TORCH_ERROR_CODE_CHECK(torch_call_dispatcher(
        "aten::mean", "out", stack.data(), TORCH_ABI_VERSION));
    (void)to<Tensor>(stack[0]);
}

// Compile only the pointwise loop twice where the ELF loader can select
// an AVX2 version at run time. Other targets use the baseline loop.
#if defined(__linux__) && defined(__GLIBC__) && defined(__x86_64__) && defined(__has_attribute)
#if __has_attribute(target_clones)
__attribute__((target_clones("avx2", "default")))
#endif
#endif
void square_product_row(const double* samples, const double* weights,
                        double* __restrict squares, std::size_t width) {
    // Only the freshly allocated scratch is disjoint. The inputs may alias.
    // Use pointer-width offsets even on wasm32 and leave the reduction to ATen.
#if defined(__wasm_simd128__) && defined(__clang__)
#pragma clang loop vectorize_width(2) interleave_count(4)
#endif
    for (std::size_t point = 0; point < width; ++point) {
        // The checked product rounds before the second multiplication.
        const double product = samples[point] * weights[point];
        squares[point] = product * product;
    }
}

#if defined(__wasm_simd128__)
// Two complete planes use the same samples. Keep each pair of samples in
// registers for both factors, writing the same row-major layout for ATen.
// Input views can overlap. Only the two output rows are disjoint.
void square_product_pair(const double* samples, const double* weights,
                         double* __restrict first, double* __restrict second,
                         std::size_t width) {
#pragma clang loop vectorize_width(2) interleave_count(2)
    for (std::size_t point = 0; point < width; ++point) {
        const double value = samples[point];
        const double a = value * weights[point];
        const double b = value * weights[point + width];
        first[point] = a * a;
        second[point] = b * b;
    }
}
#endif

Tensor squared_product_mean(const Tensor& rows, const Tensor& weights, Index entries) {
    const auto x = rows.sizes();
    const auto w = weights.sizes();
    if (x.size() != 3 || w.size() != 3 || x[0] != 1 || w[1] != 1
        || x[2] != w[2] || x[2] <= 0 || x[1] < 2 || w[0] < 2
        || !rows.is_contiguous() || !weights.is_contiguous()
        || rows.scalar_type() != Scalar::Double || weights.scalar_type() != Scalar::Double) {
        throw std::invalid_argument("expected aligned contiguous double rows and weights");
    }
    const Index channels = x[1];
    const Index width = x[2];
    const Index count = w[0] * channels;
    const auto block = std::min(count, std::max<Index>(2, entries / width));
    const auto longest = block + (count % block == 1);
    auto scratch = torch::stable::new_empty(rows, std::array<Index, 2>{longest, width});
    auto result = torch::stable::new_empty(rows, std::array<Index, 1>{count});
    const auto* samples = static_cast<const double*>(rows.const_data_ptr());
    const auto* coefficients = static_cast<const double*>(weights.const_data_ptr());
    auto* squares = static_cast<double*>(scratch.mutable_data_ptr());
    for (Index start = 0; start < count - 1; start += block) {
        Index stop = std::min(start + block, count);
        stop += count - stop == 1;
        Index row = start;
#if defined(__wasm_simd128__)
        // A tile may start partway through a plane. Rows exactly one
        // plane apart still have the same sample offset.
        const auto plane = static_cast<std::size_t>(channels * width);
        while (stop - row >= 2 * channels) {
            const Index end = row + channels;
            for (; row < end; ++row) {
                const auto* x_row = samples + (row % channels) * width;
                const auto* w_row = coefficients + (row / channels) * width;
                auto* out_row = squares + (row - start) * width;
                square_product_pair(x_row, w_row, out_row, out_row + plane, width);
            }
            row += channels;
        }
#endif
        for (; row < stop; ++row) {
            const auto* x_row = samples + (row % channels) * width;
            const auto* w_row = coefficients + (row / channels) * width;
            auto* out_row = squares + (row - start) * width;
            square_product_row(x_row, w_row, out_row, width);
        }
        const Index size = stop - start;
        const auto tile = size == longest ? scratch : torch::stable::narrow(scratch, 0, 0, size);
        auto output = torch::stable::narrow(result, 0, start, size);
        mean_out(output, tile);
    }
    return torch::stable::view(result, std::array<Index, 2>{w[0], channels});
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(quivers_signal, library) {
    library.def("squared_product_mean(Tensor rows, Tensor weights, int tile_entries) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(quivers_signal, CPU, library) {
    library.impl("squared_product_mean", TORCH_BOX(&squared_product_mean));
}
