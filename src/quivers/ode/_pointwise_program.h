#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <torch/headeronly/util/HeaderOnlyArrayRef.h>

namespace quivers::ode {
using torch::headeronly::HeaderOnlyArrayRef;

enum class Operation : int64_t { add, subtract, multiply, negate };

struct Instruction {
    Operation operation;
    int64_t left;
    int64_t right;
};

inline std::vector<Instruction> instructions(
    HeaderOnlyArrayRef<int64_t> encoded, int64_t input_count, int64_t result
) {
    if (encoded.size() % 3 != 0 || encoded.size() > 3 * 64
        || result < 0 || result >= input_count + static_cast<int64_t>(encoded.size() / 3)) {
        throw std::invalid_argument("invalid scalar field instructions");
    }
    std::vector<Instruction> code;
    for (std::size_t offset = 0; offset < encoded.size(); offset += 3) {
        const int64_t operation = encoded[offset];
        const int64_t left = encoded[offset + 1];
        const int64_t right = encoded[offset + 2];
        const int64_t available = input_count + static_cast<int64_t>(offset / 3);
        if (operation < 0 || operation > static_cast<int64_t>(Operation::negate)
            || left < 0 || left >= available || right < 0 || right >= available) {
            throw std::invalid_argument("invalid scalar field instruction");
        }
        code.push_back({static_cast<Operation>(operation), left, right});
    }
    return code;
}

inline std::vector<bool> live_slots(
    const std::vector<Instruction>& code, int64_t first_instruction, int64_t result
) {
    std::vector<bool> live(first_instruction + code.size(), false);
    live[result] = true;
    for (std::size_t index = code.size(); index > 0; --index) {
        if (live[first_instruction + index - 1]) {
            const auto& operation = code[index - 1];
            live[operation.left] = true;
            if (operation.operation != Operation::negate) {
                live[operation.right] = true;
            }
        }
    }
    return live;
}
}  // namespace quivers::ode
