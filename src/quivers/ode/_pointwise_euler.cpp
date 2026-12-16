#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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
using quivers::ode::HeaderOnlyArrayRef;
using quivers::ode::Instruction;
using quivers::ode::Operation;
using quivers::ode::instructions;
using quivers::ode::live_slots;
using torch::stable::Tensor;
using Path = std::tuple<Tensor, int64_t>;
using Gradients = std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>>;

const double* data(const Tensor& values) {
    return static_cast<const double*>(values.const_data_ptr());
}

double* writable(Tensor& values) {
    return static_cast<double*>(values.mutable_data_ptr());
}

Tensor contiguous_input(const Tensor& values) {
    return values.is_contiguous() ? values
        : torch::stable::contiguous(values, torch::headeronly::MemoryFormat::Contiguous);
}

void check_operand(const Tensor& tensor) {
    if (!tensor.is_cpu() || tensor.scalar_type() != torch::headeronly::ScalarType::Double
        || tensor.layout() != torch::headeronly::Layout::Strided) {
        throw std::invalid_argument("pointwise Euler reads strided CPU binary64 tensors");
    }
}

struct Programs {
    HeaderOnlyArrayRef<int64_t> drift;
    HeaderOnlyArrayRef<double> drift_constants;
    int64_t drift_result;
    HeaderOnlyArrayRef<int64_t> diffusion;
    HeaderOnlyArrayRef<double> diffusion_constants;
    int64_t diffusion_result;
    int64_t drift_captures;
};

class Field {
public:
    Field(
        int64_t width, HeaderOnlyArrayRef<Tensor> captures, HeaderOnlyArrayRef<int64_t> program,
        HeaderOnlyArrayRef<double> constants, int64_t result, bool differentiate
    ) : width_(width), result_(result), first_(2 + captures.size() + constants.size()),
        code_(instructions(program, first_, result)), live_(live_slots(code_, first_, result)),
        values_(width * (first_ + code_.size())),
        gradients_(differentiate ? values_.size() : 0) {
        if (captures.size() > 32 || constants.size() > 64) {
            throw std::invalid_argument("pointwise Euler field is too large");
        }
        int64_t slot = 2;
        for (const Tensor& capture : captures) {
            check_operand(capture);
            if (capture.sizes().size() > 1 || (capture.numel() != 1 && capture.numel() != width)) {
                throw std::invalid_argument("pointwise Euler captures are scalar or state-shaped");
            }
            const auto current = contiguous_input(capture);
            if (current.numel() == 1) {
                std::fill_n(values(slot), width_, *data(current));
            } else {
                std::copy_n(data(current), width_, values(slot));
            }
            ++slot;
        }
        for (double constant : constants) {
            std::fill_n(values(slot++), width_, constant);
        }
    }

    const double* evaluate(double time, const double* state) {
        std::fill_n(values(0), width_, time);
        std::copy_n(state, width_, values(1));
        int64_t position = first_;
        for (const Instruction& item : code_) {
            const auto* left = values(item.left);
            const auto* right = values(item.right);
            auto* result = values(position++);
            switch (item.operation) {
                case Operation::add:
                    for (int64_t j = 0; j < width_; ++j) result[j] = left[j] + right[j];
                    break;
                case Operation::subtract:
                    for (int64_t j = 0; j < width_; ++j) result[j] = left[j] - right[j];
                    break;
                case Operation::multiply:
                    for (int64_t j = 0; j < width_; ++j) result[j] = left[j] * right[j];
                    break;
                case Operation::negate:
                    for (int64_t j = 0; j < width_; ++j) result[j] = -left[j];
                    break;
            }
        }
        return values(result_);
    }

    void pullback(const double* seed) {
        std::fill(gradients_.begin(), gradients_.end(), 0.0);
        std::copy_n(seed, width_, gradient(result_));
        for (std::size_t index = code_.size(); index > 0; --index) {
            const int64_t position = first_ + index - 1;
            if (!live_[position]) continue;
            const Instruction& item = code_[index - 1];
            const auto* bar = gradient(position);
            auto* left = gradient(item.left);
            auto* right = gradient(item.right);
            switch (item.operation) {
                case Operation::add:
                    for (int64_t j = 0; j < width_; ++j) {
                        left[j] += bar[j];
                        right[j] += bar[j];
                    }
                    break;
                case Operation::subtract:
                    for (int64_t j = 0; j < width_; ++j) {
                        left[j] += bar[j];
                        right[j] -= bar[j];
                    }
                    break;
                case Operation::multiply: {
                    const auto* a = values(item.left);
                    const auto* b = values(item.right);
                    for (int64_t j = 0; j < width_; ++j) {
                        left[j] += bar[j] * b[j];
                        right[j] += bar[j] * a[j];
                    }
                    break;
                }
                case Operation::negate:
                    for (int64_t j = 0; j < width_; ++j) left[j] -= bar[j];
                    break;
            }
        }
    }

    double* gradient(int64_t position) {
        return gradients_.data() + position * width_;
    }

    void collect(HeaderOnlyArrayRef<Tensor> captures, const std::vector<double*>& destination,
                 std::size_t offset) {
        for (std::size_t index = 0; index < captures.size(); ++index) {
            if (!live_[index + 2]) continue;
            const auto* source = gradient(index + 2);
            if (captures[index].numel() == 1) {
                double total = 0.0;
                for (int64_t j = 0; j < width_; ++j) total += source[j];
                *destination[offset + index] += total;
            } else {
                for (int64_t j = 0; j < width_; ++j) destination[offset + index][j] += source[j];
            }
        }
    }

private:
    double* values(int64_t position) {
        return values_.data() + position * width_;
    }

    int64_t width_;
    int64_t result_;
    int64_t first_;
    std::vector<Instruction> code_;
    std::vector<bool> live_;
    std::vector<double> values_;
    std::vector<double> gradients_;
};

void check_shapes(
    const Tensor& times, const Tensor& noise, int64_t width,
    HeaderOnlyArrayRef<Tensor> captures, const Programs& programs
) {
    check_operand(times);
    check_operand(noise);
    const auto count = times.numel();
    if (times.sizes().size() != 1 || count < 2 || width < 1
        || noise.sizes().size() != 2 || noise.sizes()[0] != count - 1 || noise.sizes()[1] != width
        || programs.drift_captures < 0
        || programs.drift_captures > static_cast<int64_t>(captures.size())) {
        throw std::invalid_argument("pointwise Euler operands have inconsistent shapes");
    }
    const auto slots = 4 + captures.size() + programs.drift_constants.size()
        + programs.diffusion_constants.size() + (programs.drift.size() + programs.diffusion.size()) / 3;
    if (width > (int64_t{1} << 20) / static_cast<int64_t>(slots)) {
        throw std::invalid_argument("pointwise Euler field workspace exceeds the bound");
    }
}

Path pointwise_euler(
    const Tensor& initial, const Tensor& times, const Tensor& noise,
    HeaderOnlyArrayRef<Tensor> captures, int64_t drift_captures,
    HeaderOnlyArrayRef<int64_t> drift, HeaderOnlyArrayRef<double> drift_constants, int64_t drift_result,
    HeaderOnlyArrayRef<int64_t> diffusion, HeaderOnlyArrayRef<double> diffusion_constants,
    int64_t diffusion_result
) {
    const Programs programs{drift, drift_constants, drift_result, diffusion, diffusion_constants,
                            diffusion_result, drift_captures};
    check_operand(initial);
    const int64_t width = initial.numel();
    const int64_t count = times.numel();
    if (initial.sizes().size() != 1) {
        throw std::invalid_argument("pointwise Euler state is one tensor axis");
    }
    check_shapes(times, noise, width, captures, programs);
    Field drift_field(width, captures.slice(0, drift_captures), drift, drift_constants, drift_result, false);
    Field diffusion_field(width, captures.slice(drift_captures), diffusion, diffusion_constants,
                          diffusion_result, false);

    const auto start = contiguous_input(initial);
    const auto grid = contiguous_input(times);
    const auto innovations = contiguous_input(noise);
    auto path = torch::stable::new_empty(initial, std::array<int64_t, 2>{count, width});
    auto* states = writable(path);
    std::copy_n(data(start), width, states);
    const auto* at = data(grid);
    const auto* normals = data(innovations);
    int64_t failure = -1;
    for (int64_t index = 1; index < count; ++index) {
        const double time = at[index - 1];
        const double step = at[index] - time;
        const double root = std::sqrt(step);
        const auto* before = states + (index - 1) * width;
        auto* after = states + index * width;
        const auto* normal = normals + (index - 1) * width;
        const auto* slope = drift_field.evaluate(time, before);
        const auto* spread = diffusion_field.evaluate(time, before);
        bool finite = true;
        for (int64_t j = 0; j < width; ++j) {
            after[j] = before[j] + step * slope[j] + spread[j] * (root * normal[j]);
            finite &= std::isfinite(after[j]);
        }
        if (!finite) {
            failure = index;
            break;
        }
    }
    return {std::move(path), failure};
}

std::tuple<Gradients, bool> pullback(
    const Tensor& path, const Tensor& times, const Tensor& noise, const Tensor& gradient,
    HeaderOnlyArrayRef<Tensor> captures, const Programs& programs
) {
    check_operand(path);
    check_operand(gradient);
    const int64_t count = times.numel();
    if (path.sizes().size() != 2 || gradient.sizes().size() != 2
        || path.sizes()[0] != count || gradient.sizes()[0] != count
        || path.sizes()[1] != gradient.sizes()[1]) {
        throw std::invalid_argument("pointwise Euler needs one cotangent per trajectory coordinate");
    }
    const int64_t width = path.sizes()[1];
    check_shapes(times, noise, width, captures, programs);
    const auto drift_captures = captures.slice(0, programs.drift_captures);
    const auto diffusion_captures = captures.slice(programs.drift_captures);
    Field drift(width, drift_captures, programs.drift, programs.drift_constants,
                programs.drift_result, true);
    Field diffusion(width, diffusion_captures, programs.diffusion, programs.diffusion_constants,
                    programs.diffusion_result, true);

    const auto states = contiguous_input(path);
    const auto grid = contiguous_input(times);
    const auto innovations = contiguous_input(noise);
    const auto cotangents = contiguous_input(gradient);
    auto initial_gradient = torch::stable::new_empty(path, std::array<int64_t, 1>{width});
    auto time_gradient = torch::stable::new_empty(times, std::array<int64_t, 1>{count});
    auto noise_gradient = torch::stable::new_empty(noise, std::array<int64_t, 2>{count - 1, width});
    std::vector<Tensor> capture_gradients;
    std::vector<double*> capture_pointers;
    for (const auto& capture : captures) {
        auto value = torch::stable::new_empty(capture, capture.sizes());
        auto* current = writable(value);
        std::fill_n(current, capture.numel(), 0.0);
        capture_pointers.push_back(current);
        capture_gradients.push_back(std::move(value));
    }
    const auto* at = data(grid);
    const auto* normal = data(innovations);
    const auto* forward = data(states);
    const auto* seed = data(cotangents);
    auto* carry = writable(initial_gradient);
    auto* time_bar = writable(time_gradient);
    auto* noise_bar = writable(noise_gradient);
    std::copy_n(seed + (count - 1) * width, width, carry);
    std::fill_n(time_bar, count, 0.0);
    std::vector<double> drift_seed(width);
    std::vector<double> diffusion_seed(width);
    bool finite = true;
    for (int64_t index = count - 1; index > 0; --index) {
        const double time = at[index - 1];
        const double step = at[index] - time;
        const double root = std::sqrt(step);
        const auto* before = forward + (index - 1) * width;
        const auto* normal_row = normal + (index - 1) * width;
        const auto* prior_seed = seed + (index - 1) * width;
        auto* prior_noise_bar = noise_bar + (index - 1) * width;
        const auto* slope = drift.evaluate(time, before);
        const auto* spread = diffusion.evaluate(time, before);
        double step_bar = 0.0;
        double root_bar = 0.0;
        for (int64_t j = 0; j < width; ++j) {
            const double increment_bar = spread[j] * carry[j];
            drift_seed[j] = step * carry[j];
            diffusion_seed[j] = (root * normal_row[j]) * carry[j];
            prior_noise_bar[j] = root * increment_bar;
            step_bar += slope[j] * carry[j];
            root_bar += normal_row[j] * increment_bar;
            finite &= std::isfinite(prior_noise_bar[j]);
        }
        drift.pullback(drift_seed.data());
        diffusion.pullback(diffusion_seed.data());
        drift.collect(drift_captures, capture_pointers, 0);
        diffusion.collect(diffusion_captures, capture_pointers, programs.drift_captures);
        const auto* drift_state = drift.gradient(1);
        const auto* diffusion_state = diffusion.gradient(1);
        const auto* drift_time = drift.gradient(0);
        const auto* diffusion_time = diffusion.gradient(0);
        double explicit_time_bar = 0.0;
        for (int64_t j = 0; j < width; ++j) {
            carry[j] = prior_seed[j] + (carry[j] + drift_state[j] + diffusion_state[j]);
            explicit_time_bar += drift_time[j] + diffusion_time[j];
            finite &= std::isfinite(carry[j]);
        }
        const double width_bar = step_bar + root_bar / (2.0 * root);
        time_bar[index] += width_bar;
        time_bar[index - 1] += explicit_time_bar - width_bar;
        finite &= std::isfinite(time_bar[index]);
    }
    finite &= std::isfinite(time_bar[0]);
    for (const auto& capture_gradient : capture_gradients) {
        const auto* values = data(capture_gradient);
        finite &= std::all_of(values, values + capture_gradient.numel(),
                              [](double value) { return std::isfinite(value); });
    }
    return {Gradients{std::move(initial_gradient), std::move(time_gradient), std::move(noise_gradient),
                       std::move(capture_gradients)}, finite};
}

std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>, bool> pointwise_euler_adjoint(
    const Tensor& path, const Tensor& times, const Tensor& noise, const Tensor& gradient,
    HeaderOnlyArrayRef<Tensor> captures, int64_t drift_captures,
    HeaderOnlyArrayRef<int64_t> drift, HeaderOnlyArrayRef<double> drift_constants, int64_t drift_result,
    HeaderOnlyArrayRef<int64_t> diffusion, HeaderOnlyArrayRef<double> diffusion_constants,
    int64_t diffusion_result
) {
    const Programs programs{drift, drift_constants, drift_result, diffusion, diffusion_constants,
                            diffusion_result, drift_captures};
    auto [gradients, finite] = pullback(path, times, noise, gradient, captures, programs);
    return std::tuple_cat(std::move(gradients), std::tuple{finite});
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(quivers_ode, library) {
    library.def("pointwise_euler(Tensor initial, Tensor times, Tensor noise, Tensor[] captures, int drift_captures, int[] drift, float[] drift_constants, int drift_result, int[] diffusion, float[] diffusion_constants, int diffusion_result) -> (Tensor, int)");
    library.def("pointwise_euler_adjoint(Tensor path, Tensor times, Tensor noise, Tensor gradient, Tensor[] captures, int drift_captures, int[] drift, float[] drift_constants, int drift_result, int[] diffusion, float[] diffusion_constants, int diffusion_result) -> (Tensor, Tensor, Tensor, Tensor[], bool)");
}

STABLE_TORCH_LIBRARY_IMPL(quivers_ode, CPU, library) {
    library.impl("pointwise_euler", TORCH_BOX(&pointwise_euler));
    library.impl("pointwise_euler_adjoint", TORCH_BOX(&pointwise_euler_adjoint));
}
