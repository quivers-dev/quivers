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

void check_operand(const Tensor& operand, const Tensor& point) {
    const auto operand_sizes = operand.sizes();
    const auto point_sizes = point.sizes();
    if (operand.scalar_type() != torch::headeronly::ScalarType::Double
        || !std::equal(operand_sizes.begin(), operand_sizes.end(),
                       point_sizes.begin(), point_sizes.end())) {
        throw std::invalid_argument(
            "incomplete beta and gamma require equally shaped float64 operands");
    }
}

Tensor contiguous_operand(const Tensor& tensor) {
    return tensor.is_contiguous()
        ? tensor
        : torch::stable::contiguous(tensor, torch::headeronly::MemoryFormat::Contiguous);
}

template <typename Evaluate>
Output evaluate_tensor(const Tensor& point, bool differentiate, const Evaluate& evaluate) {
    auto value = torch::stable::empty_like(point);
    auto slope = differentiate
        ? std::optional{torch::stable::empty_like(point)}
        : std::nullopt;
    auto* values = value.mutable_data_ptr<double>();
    auto* slopes = differentiate ? slope->mutable_data_ptr<double>() : nullptr;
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
    return {value, slope};
}

Output gamma_cpu(
    const Tensor& a, const Tensor& x, bool upper, bool logarithm, bool density
) {
    check_operand(a, x);
    check_operand(x, x);
    const auto shape = contiguous_operand(a);
    const auto point = contiguous_operand(x);
    const auto* shapes = shape.const_data_ptr<double>();
    const auto* points = point.const_data_ptr<double>();
    return evaluate_tensor(point, density, [&](int64_t position) {
        return quivers::special::incomplete_gamma(
            shapes[position], points[position], upper, logarithm, density);
    });
}

Output beta_cpu(
    const Tensor& a, const Tensor& b, const Tensor& x,
    bool upper, bool logarithm, bool density
) {
    check_operand(a, x);
    check_operand(b, x);
    check_operand(x, x);
    const auto shape_a = contiguous_operand(a);
    const auto shape_b = contiguous_operand(b);
    const auto point = contiguous_operand(x);
    const auto* shapes_a = shape_a.const_data_ptr<double>();
    const auto* shapes_b = shape_b.const_data_ptr<double>();
    const auto* points = point.const_data_ptr<double>();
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
