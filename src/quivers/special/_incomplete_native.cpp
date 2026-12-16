#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "incomplete_coefficients.h"

namespace quivers::special {
namespace {
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double log_half = -0.69314718055994530942;
constexpr double half_log_two_pi = 0.91893853320467274178;
constexpr int fraction_limit = 100000;
constexpr std::array stirling = {
    1.0 / 12.0, -1.0 / 360.0, 1.0 / 1260.0, -1.0 / 1680.0,
    1.0 / 1188.0, -691.0 / 360360.0, 1.0 / 156.0, -3617.0 / 122400.0,
};

template <typename Coefficients>
double polynomial(const Coefficients& coefficients, double x) {
    double result = coefficients.back();
    for (auto it = coefficients.rbegin() + 1; it != coefficients.rend(); ++it) {
        result = result * x + *it;
    }
    return result;
}

double stirling_correction(double shape) {
    const double inverse = 1.0 / shape;
    return inverse * polynomial(stirling, inverse * inverse);
}

double log1pmx_ratio(double x) {
    if (std::abs(x) >= 0.25) {
        return (std::log1p(x) - x) / (x * x);
    }
    constexpr auto coefficients = [] {
        std::array<double, 29> values{};
        for (int k = 2; k <= 30; ++k) {
            values[k - 2] = (k % 2 == 0 ? -1.0 : 1.0) / k;
        }
        return values;
    }();
    return polynomial(coefficients, x);
}

double log1pmx(double x) {
    return x * x * log1pmx_ratio(x);
}

double log_gamma_one_plus(double shape) {
    if (shape >= 0.2) {
        return std::lgamma(1.0 + shape);
    }
    return shape * polynomial(log_gamma_coefficients, shape);
}

double log_complement(double log_value) {
    if (log_value > log_half) {
        return std::log(-std::expm1(log_value));
    }
    return std::log1p(-std::exp(log_value));
}

double probability(double log_value, bool direct, bool logarithm) {
    if (logarithm) {
        return direct ? log_value : log_complement(log_value);
    }
    return direct ? std::exp(log_value) : -std::expm1(log_value);
}

double gamma_prefactor(double shape, double point) {
    if (shape < 10.0) {
        return shape * std::log(point) - point - log_gamma_one_plus(shape);
    }
    const double offset = point - shape;
    const double exponent = point >= 0.5 * shape
        ? shape * log1pmx(offset / shape)
        : shape * (std::log(point) - std::log(shape)) - offset;
    return exponent - 0.5 * std::log(shape) - half_log_two_pi
        - stirling_correction(shape);
}

double gamma_series(double shape, double point) {
    double term = 1.0;
    double sum = 1.0;
    for (int step = 1; step <= 88; ++step) {
        term *= point / (shape + step);
        sum += term;
        if (term <= epsilon * sum) {
            return std::log(sum);
        }
    }
    throw std::runtime_error("quivers special-function nonconvergence: the incomplete gamma power series did not converge");
}

double small_shape_gamma_tail(double shape, double point) {
    double power = 1.0;
    double sum = 0.0;
    for (int step = 1; step <= 40; ++step) {
        power *= -point / step;
        const double term = power / (shape + step);
        sum += term;
        if (std::abs(term) <= epsilon * std::abs(sum)) {
            const double exponent = shape * std::log(point) - log_gamma_one_plus(shape);
            return std::log(-std::expm1(exponent) - std::exp(exponent) * shape * sum);
        }
    }
    throw std::runtime_error("quivers special-function nonconvergence: the small-shape incomplete gamma series did not converge");
}

// Evaluate the upper-tail fraction by the modified Lentz recurrence.
double gamma_fraction(double shape, double point) {
    const double lead = point - shape + 1.0;
    double fraction = lead;
    double c = lead;
    double d = 0.0;
    for (int step = 1; step <= 128; ++step) {
        const double numerator = (shape - step) * step;
        const double denominator = lead + 2.0 * step;
        c = denominator + numerator / c;
        d = 1.0 / (denominator + numerator * d);
        const double change = c * d;
        fraction *= change;
        if (std::abs(change - 1.0) <= 2.0 * epsilon) {
            return std::log(fraction);
        }
    }
    throw std::runtime_error("quivers special-function nonconvergence: the incomplete gamma continued fraction did not converge");
}

// Scaled complementary error function for a nonnegative argument.
double erfcx_positive(double point) {
    if (point < 25.0) {
        return std::exp(point * point) * std::erfc(point);
    }
    const double inverse = 1.0 / point;
    const double ratio = -0.5 * inverse * inverse;
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k <= 9; ++k) {
        term *= (2.0 * k - 1.0) * ratio;
        sum += term;
    }
    return 0.56418958354775628695 * inverse * sum;
}

std::pair<double, bool> gamma_uniform(double shape, double point) {
    const double mu = (point - shape) / shape;
    const double ratio = log1pmx_ratio(mu);
    const double eta = mu * std::sqrt(-2.0 * ratio);
    const bool upper = eta >= 0.0;
    double correction = 0.0;
    for (auto it = temme.rbegin(); it != temme.rend(); ++it) {
        correction = correction / shape + polynomial(*it, eta);
    }
    correction *= 0.39894228040143267794 / std::sqrt(shape);
    const double scaled = eta * std::sqrt(0.5 * shape);
    const double tail = 0.5 * erfcx_positive(std::abs(scaled));
    return {shape * (mu * mu * ratio) + std::log(tail + (upper ? correction : -correction)),
            upper};
}

double large_beta_prefactor(double a, double b, double log_x, double log_y) {
    const double total = a + b;
    const double difference = -(total - 0.5) * std::log1p(b / a)
        - b * std::log(a) + b + stirling_correction(a) - stirling_correction(total);
    return a * log_x + b * log_y - std::lgamma(b) - difference;
}

double beta_prefactor(double a, double b, double x, double y, double log_x, double log_y) {
    if (a < 10.0 && b < 10.0) {
        return a * log_x + b * log_y - std::lgamma(a) - std::lgamma(b) + std::lgamma(a + b);
    }
    if (b < 10.0) {
        return large_beta_prefactor(a, b, log_x, log_y);
    }
    if (a < 10.0) {
        return large_beta_prefactor(b, a, log_y, log_x);
    }
    const double total = a + b;
    const double center = a / total;
    const double complement = b / total;
    double exponent;
    if (x >= 0.5 * center && y >= 0.5 * complement) {
        const double offset = x <= 0.5 ? x - center : complement - y;
        exponent = a * log1pmx(offset / center) + b * log1pmx(-offset / complement);
    } else {
        exponent = a * (log_x - std::log(center)) + b * (log_y - std::log(complement));
    }
    return exponent + 0.5 * std::log(a * complement) - half_log_two_pi
        - stirling_correction(a) - stirling_correction(b) + stirling_correction(total);
}

std::pair<double, double> beta_convergents(double a, double b, double x, int depth) {
    double full = 0.0;
    double short_tail = 0.0;
    for (int m = depth; m > 0; --m) {
        const double twice = a + 2.0 * m;
        const double odd = (-(a + m) / twice) * ((a + b + m) / (twice + 1.0)) * x;
        const double even = ((b - m) / (twice - 1.0)) * (m / twice) * x;
        full = even / (1.0 + odd / (1.0 + full));
        if (m <= depth - 4) {
            short_tail = even / (1.0 + odd / (1.0 + short_tail));
        }
    }
    const double first = -((a + b) / (a + 1.0)) * x;
    return {1.0 / (1.0 + first / (1.0 + full)), 1.0 / (1.0 + first / (1.0 + short_tail))};
}

// Compare two depths of the A&S 26.5.8 fraction as in the tensor expansion.
double beta_fraction(double a, double b, double x) {
    const double estimated = 12.0 + 2.5 * std::sqrt(b * x);
    int depth = static_cast<int>(std::min(estimated, static_cast<double>(fraction_limit)));
    for (;;) {
        const auto [full, check] = beta_convergents(a, b, x, depth);
        if (std::abs(full - check) <= 4.0 * epsilon * std::abs(full)) {
            return std::log(full);
        }
        if (depth >= fraction_limit) {
            throw std::runtime_error("quivers special-function nonconvergence: the incomplete beta continued fraction did not converge");
        }
        depth = std::min(2 * depth, fraction_limit);
    }
}

double log_gamma_shift(double b, double a) {
    double sum = 0.0;
    while (b < 10.0) {
        sum -= std::log1p(a / b);
        b += 1.0;
    }
    return sum + (b + a - 0.5) * std::log1p(a / b) + a * std::log(b) - a
        + stirling_correction(b + a) - stirling_correction(b);
}

double beta_small_shape_tail(double a, double b, double x, double log_x) {
    double coefficient = 1.0;
    double sum = 0.0;
    for (int j = 1; j <= fraction_limit; ++j) {
        coefficient *= ((j - b) / j) * x;
        const double term = coefficient / (a + j);
        sum += term;
        if (std::abs(term) <= epsilon * std::abs(sum)) {
            const double exponent = a * log_x - log_gamma_one_plus(a) + log_gamma_shift(b, a);
            return std::log(-std::expm1(exponent) - std::exp(exponent) * a * sum);
        }
    }
    throw std::runtime_error("quivers special-function nonconvergence: the incomplete beta power series did not converge");
}
}  // namespace

// Return the value and, when requested, its derivative in the integration limit.
std::pair<double, double> incomplete_gamma(
    double shape, double point, bool upper, bool logarithm, bool density
) {
    if (!std::isfinite(shape) || !(shape > 0.0) || !(point >= 0.0)) {
        return {nan, nan};
    }
    const double sign = upper ? -1.0 : 1.0;
    if (point == 0.0) {
        double slope = nan;
        if (!(logarithm && !upper)) {
            slope = sign * (shape > 1.0 ? 0.0 : (shape == 1.0 ? 1.0 : infinity));
        }
        return {probability(-infinity, !upper, logarithm), slope};
    }
    if (point == infinity) {
        return {probability(-infinity, upper, logarithm), logarithm && upper ? nan : 0.0};
    }
    const double prefactor = gamma_prefactor(shape, point);
    double log_value;
    bool computed_upper;
    if (shape >= 20.0 && std::abs(point - shape) < 0.4 * shape) {
        std::tie(log_value, computed_upper) = gamma_uniform(shape, point);
    } else if (point >= shape + 1.0) {
        log_value = prefactor + std::log(shape) - gamma_fraction(shape, point);
        computed_upper = true;
    } else if (shape < 1.0 && point < 1.5 &&
               (log_value = small_shape_gamma_tail(shape, point)) <= log_half) {
        computed_upper = true;
    } else {
        log_value = prefactor + gamma_series(shape, point);
        computed_upper = false;
    }
    const double result = probability(log_value, upper == computed_upper, logarithm);
    const double slope = density
        ? sign * std::exp(prefactor + std::log(shape) - std::log(point)
            - (logarithm ? result : 0.0))
        : 0.0;
    return {result, slope};
}

std::pair<double, double> incomplete_beta(
    double a, double b, double point, bool upper, bool logarithm, bool density
) {
    if (!std::isfinite(a) || !std::isfinite(b) || !(a > 0.0 && b > 0.0)
        || !(point >= 0.0 && point <= 1.0)) {
        return {nan, nan};
    }
    if (point == 0.0 || point == 1.0) {
        return {probability(-infinity, upper == (point == 1.0), logarithm), nan};
    }
    const double other = 1.0 - point;
    const double log_point = std::log(point);
    const double log_other = std::log1p(-point);
    const bool swap = point > (a + 1.0) / (a + b + 2.0);
    const double aa = swap ? b : a;
    const double bb = swap ? a : b;
    const double x = swap ? other : point;
    const double y = swap ? point : other;
    const double log_x = swap ? log_other : log_point;
    const double log_y = swap ? log_point : log_other;
    const double prefactor = beta_prefactor(aa, bb, x, y, log_x, log_y);
    double log_value = prefactor - std::log(aa) + beta_fraction(aa, bb, x);
    const bool redo = log_value > log_half && aa <= 1.0;
    if (redo) {
        log_value = beta_small_shape_tail(aa, bb, x, log_x);
    }
    const double result = probability(log_value, upper == (swap != redo), logarithm);
    const double slope = density
        ? (upper ? -1.0 : 1.0) * std::exp(prefactor - log_x - log_y - (logarithm ? result : 0.0))
        : 0.0;
    return {result, slope};
}
}  // namespace quivers::special
