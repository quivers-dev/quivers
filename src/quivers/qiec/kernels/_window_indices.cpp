#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

namespace {
using Index = int64_t;
using torch::stable::Tensor;
using Scalar = torch::headeronly::ScalarType;

bool coordinate_vector(const Tensor& values) {
    return values.sizes().size() == 1 && values.scalar_type() == Scalar::Double
        && values.is_contiguous();
}

// Match the two separately rounded Torch operations at support boundaries.
double lag(double query, double event, double scale) {
    const volatile double distance = query - event;
    return distance * scale;
}

std::tuple<Tensor, Tensor> window_indices(
    const Tensor& starts, const Tensor& stops, const Tensor& queries,
    const Tensor& rate, const Tensor& minimum, const Tensor& maximum, bool held) {
    if (!coordinate_vector(starts) || !coordinate_vector(stops)
        || !coordinate_vector(queries) || starts.numel() != stops.numel()) {
        throw std::invalid_argument("window indices require contiguous double coordinate vectors");
    }
    for (const Tensor* bound : {&rate, &minimum, &maximum}) {
        if (!bound->sizes().empty() || bound->scalar_type() != Scalar::Double) {
            throw std::invalid_argument("window scale and bounds require double scalars");
        }
    }
    const double scale = *static_cast<const double*>(rate.const_data_ptr());
    const double low = *static_cast<const double*>(minimum.const_data_ptr());
    const double high = *static_cast<const double*>(maximum.const_data_ptr());
    const Index events = starts.numel();
    const Index count = queries.numel();
    if (events && count > std::numeric_limits<Index>::max() / events) {
        throw std::overflow_error("window index table is too large");
    }
    const std::array<Index, 1> shape{count * events};
    auto query_index = torch::stable::new_empty(queries, shape, Scalar::Long);
    auto event_index = torch::stable::new_empty(starts, shape, Scalar::Long);
    auto* rows = static_cast<Index*>(query_index.mutable_data_ptr());
    auto* columns = static_cast<Index*>(event_index.mutable_data_ptr());
    const auto* start = static_cast<const double*>(starts.const_data_ptr());
    const auto* stop = static_cast<const double*>(stops.const_data_ptr());
    const auto* at = static_cast<const double*>(queries.const_data_ptr());
    const auto sorted_finite = [](const double* data, Index size) {
        for (Index index = 0; index < size; ++index) {
            if (!std::isfinite(data[index]) || (index && data[index] < data[index - 1])) {
                return false;
            }
        }
        return true;
    };
    const bool ordered = !held && std::isfinite(scale) && scale > 0
        && std::isfinite(low) && std::isfinite(high) && low <= high
        && sorted_finite(start, events) && sorted_finite(at, count);
    Index active = 0;
    Index first = 0;
    Index end = 0;
    for (Index query = 0; query < count; ++query) {
        if (ordered) {
            // With both coordinates ordered and positive scale, the two
            // rounded lag boundaries advance through the original event rows.
            while (first < events && lag(at[query], start[first], scale) > high) {
                ++first;
            }
            end = std::max(end, first);
            while (end < events && lag(at[query], start[end], scale) >= low) {
                ++end;
            }
            for (Index event = first; event < end; ++event) {
                rows[active] = query;
                columns[active] = event;
                ++active;
            }
            continue;
        }
        for (Index event = 0; event < events; ++event) {
            const double upper = lag(at[query], start[event], scale);
            const bool supported = held
                ? upper > low && lag(at[query], stop[event], scale) < high
                : upper >= low && upper <= high;
            if (supported) {
                rows[active] = query;
                columns[active] = event;
                ++active;
            }
        }
    }
    return {torch::stable::narrow(query_index, 0, 0, active),
            torch::stable::narrow(event_index, 0, 0, active)};
}
}  // namespace

STABLE_TORCH_LIBRARY_IMPL(quivers_axis, CPU, library) {
    library.impl("window_indices", TORCH_BOX(&window_indices));
}
