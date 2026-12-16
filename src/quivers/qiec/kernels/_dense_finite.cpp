#include <bit>
#include <cstdint>
#include <stdexcept>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

namespace {
using torch::stable::Tensor;

bool all_finite(const Tensor& input) {
    if (input.scalar_type() != torch::headeronly::ScalarType::Double
        || !input.is_contiguous()) {
        throw std::invalid_argument("the finite check needs contiguous binary64");
    }
    constexpr uint64_t exponent = UINT64_C(0x7ff0000000000000);
    const auto* values = input.const_data_ptr<double>();
    const int64_t count = input.numel();
    // Inspect every exponent in storage order so the loop can vectorize.
    bool invalid = false;
    for (int64_t i = 0; i < count; ++i) {
        invalid |= (std::bit_cast<uint64_t>(values[i]) & exponent) == exponent;
    }
    return !invalid;
}
}  // namespace

STABLE_TORCH_LIBRARY(quivers_linalg, library) {
    library.def("all_finite(Tensor input) -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(quivers_linalg, CPU, library) {
    library.impl("all_finite", TORCH_BOX(&all_finite));
}
