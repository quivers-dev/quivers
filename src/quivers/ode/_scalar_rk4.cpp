#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

#include "_pointwise_program.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace {
using torch::headeronly::HeaderOnlyArrayRef;
using torch::stable::Tensor;
using Output = std::tuple<Tensor, std::optional<Tensor>, int64_t>;

using quivers::ode::Instruction;
using quivers::ode::Operation;
using quivers::ode::instructions;

struct Dual {
    double value;
    double slope;
    bool active = false;
};

Dual operator+(Dual a, Dual b) {
    return {a.value + b.value,
            a.active && b.active ? a.slope + b.slope : a.active ? a.slope : b.slope,
            a.active || b.active};
}

Dual operator-(Dual a, Dual b) {
    return {a.value - b.value,
            a.active && b.active ? a.slope - b.slope : a.active ? a.slope : -b.slope,
            a.active || b.active};
}

Dual operator*(Dual a, Dual b) {
    const double left = a.active ? a.slope * b.value : 0.0;
    const double right = b.active ? a.value * b.slope : 0.0;
    return {a.value * b.value, a.active && b.active ? left + right : a.active ? left : right,
            a.active || b.active};
}

Dual operator-(Dual a) {
    return {-a.value, -a.slope, a.active};
}

template <typename Scalar>
Scalar literal(double value);

template <>
double literal(double value) {
    return value;
}

template <>
Dual literal(double value) {
    return {value, 0.0};
}

template <typename Scalar>
class Field {
public:
    Field(
        const std::vector<Instruction>& code, int64_t result,
        HeaderOnlyArrayRef<Tensor> captures, HeaderOnlyArrayRef<double> constants
    ) : code_(code), result_(result), first_(2 + captures.size() + constants.size()),
        values_(first_ + code.size()) {
        auto index = 2;
        for (const Tensor& capture : captures) {
            values_[index++] = literal<Scalar>(*static_cast<const double*>(capture.const_data_ptr()));
        }
        for (double constant : constants) {
            values_[index++] = literal<Scalar>(constant);
        }
    }

    Scalar operator()(double time, Scalar state) {
        values_[0] = literal<Scalar>(time);
        values_[1] = state;
        auto output = first_;
        for (const Instruction& instruction : code_) {
            const Scalar a = values_[instruction.left];
            const Scalar b = values_[instruction.right];
            switch (instruction.operation) {
                case Operation::add: values_[output] = a + b; break;
                case Operation::subtract: values_[output] = a - b; break;
                case Operation::multiply: values_[output] = a * b; break;
                case Operation::negate: values_[output] = -a; break;
            }
            ++output;
        }
        return values_[result_];
    }

private:
    const std::vector<Instruction>& code_;
    int64_t result_;
    int64_t first_;
    std::vector<Scalar> values_;
};

template <typename Scalar>
Scalar step(Field<Scalar>& field, double start, double width, Scalar state,
            HeaderOnlyArrayRef<double> weights) {
    const Scalar half = literal<Scalar>(0.5);
    const Scalar stride = literal<Scalar>(width);
    const double midpoint = start + 0.5 * width;
    const double endpoint = start + width;
    const Scalar k1 = field(start, state);
    const Scalar k2 = field(midpoint, state + (k1 * half) * stride);
    const Scalar k3 = field(midpoint, state + (k2 * half) * stride);
    const Scalar k4 = field(endpoint, state + k3 * stride);
    return state + (k1 * literal<Scalar>(weights[0]) + k2 * literal<Scalar>(weights[1])
        + k3 * literal<Scalar>(weights[2]) + k4 * literal<Scalar>(weights[3])) * stride;
}

void check_operand(const Tensor& tensor) {
    if (!tensor.is_cpu() || tensor.scalar_type() != torch::headeronly::ScalarType::Double
        || tensor.layout() != torch::headeronly::Layout::Strided) {
        throw std::invalid_argument("scalar RK4 reads strided CPU binary64 tensors");
    }
}

Tensor contiguous_input(const Tensor& values) {
    return values.is_contiguous() ? values
        : torch::stable::contiguous(values, torch::headeronly::MemoryFormat::Contiguous);
}

Output scalar_rk4(
    const Tensor& initial, const Tensor& times, HeaderOnlyArrayRef<Tensor> captures,
    HeaderOnlyArrayRef<int64_t> program, HeaderOnlyArrayRef<double> constants,
    int64_t result, HeaderOnlyArrayRef<double> weights, bool differentiate
) {
    check_operand(initial);
    check_operand(times);
    const int64_t count = times.numel();
    if (initial.sizes().size() != 1 || initial.numel() != 1
        || times.sizes().size() != 1 || count <= 0 || weights.size() != 4
        || captures.size() > 32 || constants.size() > 64) {
        throw std::invalid_argument("scalar RK4 reads one state and one nonempty grid");
    }
    for (const Tensor& capture : captures) {
        check_operand(capture);
        if (capture.sizes().size() > 1 || capture.numel() != 1) {
            throw std::invalid_argument("scalar RK4 captures hold one coordinate");
        }
    }
    const auto code = instructions(program, 2 + captures.size() + constants.size(), result);
    const Tensor grid = contiguous_input(times);
    const auto* at = static_cast<const double*>(grid.const_data_ptr());
    const std::array<int64_t, 2> shape = {count, 1};
    const std::array<int64_t, 1> transitions = {count - 1};
    auto path = torch::stable::new_empty(initial, shape);
    auto tangent = differentiate
        ? std::optional{torch::stable::new_empty(initial, transitions)} : std::nullopt;
    auto* y = static_cast<double*>(path.mutable_data_ptr());
    auto* slopes = differentiate ? static_cast<double*>(tangent->mutable_data_ptr()) : nullptr;
    y[0] = *static_cast<const double*>(initial.const_data_ptr());
    int64_t failure = -1;
    if (differentiate) {
        Field<Dual> field(code, result, captures, constants);
        bool valid_slopes = true;
        for (int64_t index = 1; index < count; ++index) {
            const Dual value = step(
                field, at[index - 1], at[index] - at[index - 1],
                Dual{y[index - 1], 1.0, true}, weights);
            if (!std::isfinite(value.value)) {
                failure = index;
                break;
            }
            y[index] = value.value;
            slopes[index - 1] = value.slope;
            valid_slopes = valid_slopes && std::isfinite(value.slope);
        }
        if (!valid_slopes) {
            tangent.reset();
        }
    } else {
        Field<double> field(code, result, captures, constants);
        for (int64_t index = 1; index < count; ++index) {
            const double value = step(
                field, at[index - 1], at[index] - at[index - 1], y[index - 1], weights);
            if (!std::isfinite(value)) {
                failure = index;
                break;
            }
            y[index] = value;
        }
    }
    return {std::move(path), std::move(tangent), failure};
}

Tensor scalar_rk4_adjoint(const Tensor& slopes, const Tensor& gradient) {
    check_operand(slopes);
    check_operand(gradient);
    const int64_t count = slopes.numel();
    if (slopes.sizes().size() != 1 || gradient.sizes().size() != 2
        || gradient.sizes()[0] != count + 1 || gradient.sizes()[1] != 1) {
        throw std::invalid_argument("scalar RK4 adjoint reads one cotangent per time");
    }
    const auto tangent = contiguous_input(slopes);
    const auto cotangent = contiguous_input(gradient);
    const auto* updates = static_cast<const double*>(tangent.const_data_ptr());
    const auto* terms = static_cast<const double*>(cotangent.const_data_ptr());
    double total = terms[count];
    for (int64_t index = count; index > 0; --index) {
        total = terms[index - 1] + updates[index - 1] * total;
    }
    const std::array<int64_t, 1> shape = {1};
    auto result = torch::stable::new_empty(slopes, shape);
    *static_cast<double*>(result.mutable_data_ptr()) = total;
    return result;
}

bool contiguous_double(const Tensor& tensor) {
    return tensor.scalar_type() == torch::headeronly::ScalarType::Double
        && tensor.is_contiguous();
}

std::optional<bool> finite_state(const Tensor& state) {
    if (!contiguous_double(state)) {
        return std::nullopt;
    }
    const auto* data = state.const_data_ptr<double>();
    const auto count = state.numel();
    for (int64_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

std::optional<double> small_error_ratio(
    const Tensor& before, const Tensor& after, const Tensor& error, double rtol, double atol
) {
    // One or two coordinates have the same reduction order in Torch.
    const auto count = before.numel();
    const auto shape = before.sizes();
    const auto compatible = [&](const Tensor& value) {
        const auto sizes = value.sizes();
        return contiguous_double(value)
            && std::equal(shape.begin(), shape.end(), sizes.begin(), sizes.end());
    };
    if ((count != 1 && count != 2) || !contiguous_double(before)
        || !compatible(after) || !compatible(error)) {
        return std::nullopt;
    }
    const auto* start = before.const_data_ptr<double>();
    const auto* stop = after.const_data_ptr<double>();
    const auto* estimate = error.const_data_ptr<double>();
    double squares = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        if (!std::isfinite(stop[i]) || std::isnan(start[i])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double magnitude = std::max(std::abs(start[i]), std::abs(stop[i]));
        const double scale = atol + rtol * magnitude;
        const double scaled = estimate[i] / scale;
        squares += scaled * scaled;
    }
    return std::sqrt(squares / static_cast<double>(count));
}

std::optional<Tensor> weighted_update(
    const std::optional<Tensor>& base, const Tensor& scale,
    HeaderOnlyArrayRef<Tensor> stages, HeaderOnlyArrayRef<double> weights
) {
    const auto compatible = [](const Tensor& value) {
        return value.is_cpu() && value.layout() == torch::headeronly::Layout::Strided
            && contiguous_double(value);
    };
    if (stages.empty() || stages.size() > 8 || weights.size() < stages.size()
        || scale.dim() != 0 || !compatible(scale)) {
        return std::nullopt;
    }
    const auto& pattern = stages[0];
    if (!compatible(pattern)) {
        return std::nullopt;
    }
    const auto shape = pattern.sizes();
    const auto count = pattern.numel();
    const auto matches = [&](const Tensor& value) {
        if (!compatible(value)) {
            return false;
        }
        const auto sizes = value.sizes();
        return std::equal(shape.begin(), shape.end(), sizes.begin(), sizes.end());
    };
    if ((count != 1 && count != 2) || (base && !matches(*base))) {
        return std::nullopt;
    }

    std::array<const double*, 8> data;
    std::array<double, 8> active_weights;
    size_t active = 0;
    for (size_t stage = 0; stage < stages.size(); ++stage) {
        if (weights[stage] == 0.0) {
            continue;
        }
        if (stage != 0 && !matches(stages[stage])) {
            return std::nullopt;
        }
        active_weights[active] = weights[stage];
        data[active++] = stages[stage].const_data_ptr<double>();
    }
    if (active < 3) {
        return std::nullopt;
    }

    const auto* start = base ? base->const_data_ptr<double>() : nullptr;
    const double step = *scale.const_data_ptr<double>();
    auto output = torch::stable::new_empty(pattern, shape);
    auto* target = output.mutable_data_ptr<double>();
    for (int64_t index = 0; index < count; ++index) {
        // Follow the tensor solver's left-associated sum and skip unit products.
        double total = active_weights[0] == 1.0
            ? data[0][index] : data[0][index] * active_weights[0];
        for (size_t stage = 1; stage < active; ++stage) {
            const double term = active_weights[stage] == 1.0
                ? data[stage][index] : data[stage][index] * active_weights[stage];
            total += term;
        }
        const double scaled = total * step;
        target[index] = start ? start[index] + scaled : scaled;
    }
    return output;
}
}  // namespace

STABLE_TORCH_LIBRARY(quivers_ode, library) {
    library.def("scalar_rk4(Tensor initial, Tensor times, Tensor[] captures, int[] program, float[] constants, int result, float[] weights, bool differentiate) -> (Tensor, Tensor?, int)");
    library.def("scalar_rk4_adjoint(Tensor slopes, Tensor gradient) -> Tensor");
    library.def("finite_state(Tensor state) -> bool?");
    library.def("small_error_ratio(Tensor before, Tensor after, Tensor error, float rtol, float atol) -> float?");
    library.def("weighted_update(Tensor? base, Tensor scale, Tensor[] stages, float[] weights) -> Tensor?");
}

STABLE_TORCH_LIBRARY_IMPL(quivers_ode, CPU, library) {
    library.impl("scalar_rk4", TORCH_BOX(&scalar_rk4));
    library.impl("scalar_rk4_adjoint", TORCH_BOX(&scalar_rk4_adjoint));
    library.impl("finite_state", TORCH_BOX(&finite_state));
    library.impl("small_error_ratio", TORCH_BOX(&small_error_ratio));
}

STABLE_TORCH_LIBRARY_IMPL(quivers_ode, CompositeExplicitAutograd, library) {
    library.impl("weighted_update", TORCH_BOX(&weighted_update));
}
