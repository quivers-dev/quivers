#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

namespace quivers::special {
std::pair<double, double> incomplete_gamma(double, double, bool, bool, bool);
std::pair<double, double> incomplete_beta(double, double, double, bool, bool, bool);
}  // namespace quivers::special

namespace {
using torch::stable::Tensor;
using Output = std::tuple<Tensor, std::optional<Tensor>>;

template <typename... Operands>
void check_operands(const Tensor& point, const Operands&... operands) {
    const auto point_sizes = point.sizes();
    const auto matches_point = [&](const Tensor& operand) {
        const auto operand_sizes = operand.sizes();
        return operand.scalar_type() == torch::headeronly::ScalarType::Double
            && std::equal(operand_sizes.begin(), operand_sizes.end(),
                          point_sizes.begin(), point_sizes.end());
    };
    if (point.scalar_type() != torch::headeronly::ScalarType::Double
        || !(matches_point(operands) && ...)) {
        throw std::invalid_argument(
            "incomplete beta and gamma require equally shaped float64 operands");
    }
}

const Tensor& contiguous_operand(const Tensor& tensor, std::optional<Tensor>& copy) {
    if (tensor.is_contiguous()) {
        return tensor;
    }
    return copy.emplace(
        torch::stable::contiguous(tensor, torch::headeronly::MemoryFormat::Contiguous));
}

template <typename Evaluate>
Output evaluate_tensor(const Tensor& point, bool differentiate, const Evaluate& evaluate) {
    auto value = torch::stable::empty_like(point);
    auto slope = differentiate
        ? std::optional{torch::stable::empty_like(point)}
        : std::nullopt;
    // The point was validated as binary64, which empty_like preserves.
    auto* values = static_cast<double*>(value.mutable_data_ptr());
    auto* slopes = differentiate ? static_cast<double*>(slope->mutable_data_ptr()) : nullptr;
    const auto count = point.numel();
    const auto evaluate_range = [&](int64_t start, int64_t end) {
        for (int64_t position = start; position < end; ++position) {
            const auto [result, derivative] = evaluate(position);
            values[position] = result;
            if (differentiate) {
                slopes[position] = derivative;
            }
        }
    };
    constexpr int64_t grain_size = 4096;
    if (count <= grain_size) {
        evaluate_range(0, count);
    } else {
        torch::stable::parallel_for(0, count, grain_size, evaluate_range);
    }
    return {std::move(value), std::move(slope)};
}

Output gamma_cpu(
    const Tensor& a, const Tensor& x, bool upper, bool logarithm, bool density
) {
    check_operands(x, a);
    std::optional<Tensor> a_copy;
    std::optional<Tensor> x_copy;
    const auto& shape = contiguous_operand(a, a_copy);
    const auto& point = contiguous_operand(x, x_copy);
    const auto* shapes = static_cast<const double*>(shape.const_data_ptr());
    const auto* points = static_cast<const double*>(point.const_data_ptr());
    return evaluate_tensor(point, density, [&](int64_t position) {
        return quivers::special::incomplete_gamma(
            shapes[position], points[position], upper, logarithm, density);
    });
}

Output beta_cpu(
    const Tensor& a, const Tensor& b, const Tensor& x,
    bool upper, bool logarithm, bool density
) {
    check_operands(x, a, b);
    std::optional<Tensor> a_copy;
    std::optional<Tensor> b_copy;
    std::optional<Tensor> x_copy;
    const auto& shape_a = contiguous_operand(a, a_copy);
    const auto& shape_b = contiguous_operand(b, b_copy);
    const auto& point = contiguous_operand(x, x_copy);
    const auto* shapes_a = static_cast<const double*>(shape_a.const_data_ptr());
    const auto* shapes_b = static_cast<const double*>(shape_b.const_data_ptr());
    const auto* points = static_cast<const double*>(point.const_data_ptr());
    return evaluate_tensor(point, density, [&](int64_t position) {
        return quivers::special::incomplete_beta(
            shapes_a[position], shapes_b[position], points[position], upper, logarithm, density);
    });
}
}  // namespace

STABLE_TORCH_LIBRARY(quivers_special, library) {
    library.def("gamma(Tensor a, Tensor x, bool upper, bool logarithm, bool density) -> (Tensor, Tensor?)");
    library.def("beta(Tensor a, Tensor b, Tensor x, bool upper, bool logarithm, bool density) -> (Tensor, Tensor?)");
}

STABLE_TORCH_LIBRARY_IMPL(quivers_special, CPU, library) {
    library.impl("gamma", TORCH_BOX(&gamma_cpu));
    library.impl("beta", TORCH_BOX(&beta_cpu));
}
