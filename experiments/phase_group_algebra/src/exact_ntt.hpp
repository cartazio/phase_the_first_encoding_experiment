#pragma once

#include "phase_group_algebra.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace pga {

inline uint32_t mod_pow(uint32_t base, uint64_t exponent, uint32_t modulus) {
    uint64_t result = 1;
    uint64_t x = base;
    while (exponent != 0) {
        if (exponent & 1U) result = (result * x) % modulus;
        x = (x * x) % modulus;
        exponent >>= 1U;
    }
    return static_cast<uint32_t>(result);
}

inline uint32_t mod_inverse(uint32_t x, uint32_t modulus) {
    return mod_pow(x, modulus - 2, modulus);
}

struct ExactTorusTransform {
    TorusSpec spec;
    uint32_t modulus;
    uint32_t primitive_root;

    std::array<std::vector<uint32_t>, 3> forward_matrix;
    std::array<std::vector<uint32_t>, 3> inverse_matrix;
    std::array<uint32_t, 3> inverse_lengths{};

    ExactTorusTransform(TorusSpec s, uint32_t p, uint32_t generator)
        : spec(s), modulus(p), primitive_root(generator) {
        const std::array<uint32_t, 3> lengths{spec.m1, spec.m2, spec.m3};
        for (size_t axis = 0; axis < 3; ++axis) {
            const uint32_t length = lengths[axis];
            if ((modulus - 1) % length != 0) {
                throw std::runtime_error("axis length does not divide field multiplicative order");
            }
            const uint32_t root = mod_pow(primitive_root, (modulus - 1) / length, modulus);
            const uint32_t inverse_root = mod_inverse(root, modulus);
            forward_matrix[axis].resize(length * length);
            inverse_matrix[axis].resize(length * length);
            for (uint32_t k = 0; k < length; ++k) {
                for (uint32_t n = 0; n < length; ++n) {
                    forward_matrix[axis][k * length + n] = mod_pow(root, static_cast<uint64_t>(k) * n, modulus);
                    inverse_matrix[axis][k * length + n] = mod_pow(inverse_root, static_cast<uint64_t>(k) * n, modulus);
                }
            }
            inverse_lengths[axis] = mod_inverse(length, modulus);
        }
    }

    void transform_axis(
        std::vector<uint32_t>& data,
        int axis,
        const std::vector<uint32_t>& matrix,
        uint32_t post_scale
    ) const {
        const uint32_t A = spec.m1;
        const uint32_t B = spec.m2;
        const uint32_t C = spec.m3;
        std::vector<uint32_t> scratch(data.size());

        if (axis == 2) {
            #pragma omp parallel for schedule(static)
            for (int64_t ab = 0; ab < static_cast<int64_t>(A) * B; ++ab) {
                const uint32_t base = static_cast<uint32_t>(ab) * C;
                for (uint32_t k = 0; k < C; ++k) {
                    uint64_t acc = 0;
                    const uint32_t* row = &matrix[k * C];
                    for (uint32_t n = 0; n < C; ++n) {
                        acc += static_cast<uint64_t>(data[base + n]) * row[n];
                    }
                    scratch[base + k] = static_cast<uint32_t>((acc % modulus) * post_scale % modulus);
                }
            }
        } else if (axis == 1) {
            #pragma omp parallel for collapse(2) schedule(static)
            for (uint32_t a = 0; a < A; ++a) {
                for (uint32_t c = 0; c < C; ++c) {
                    for (uint32_t k = 0; k < B; ++k) {
                        uint64_t acc = 0;
                        const uint32_t* row = &matrix[k * B];
                        for (uint32_t n = 0; n < B; ++n) {
                            const uint32_t index = (a * B + n) * C + c;
                            acc += static_cast<uint64_t>(data[index]) * row[n];
                        }
                        scratch[(a * B + k) * C + c] = static_cast<uint32_t>((acc % modulus) * post_scale % modulus);
                    }
                }
            }
        } else {
            #pragma omp parallel for collapse(2) schedule(static)
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t c = 0; c < C; ++c) {
                    for (uint32_t k = 0; k < A; ++k) {
                        uint64_t acc = 0;
                        const uint32_t* row = &matrix[k * A];
                        for (uint32_t n = 0; n < A; ++n) {
                            const uint32_t index = (n * B + b) * C + c;
                            acc += static_cast<uint64_t>(data[index]) * row[n];
                        }
                        scratch[(k * B + b) * C + c] = static_cast<uint32_t>((acc % modulus) * post_scale % modulus);
                    }
                }
            }
        }
        data.swap(scratch);
    }

    void forward(std::vector<uint32_t>& data) const {
        assert(data.size() == spec.size());
        transform_axis(data, 2, forward_matrix[2], 1);
        transform_axis(data, 1, forward_matrix[1], 1);
        transform_axis(data, 0, forward_matrix[0], 1);
    }

    void inverse(std::vector<uint32_t>& data) const {
        assert(data.size() == spec.size());
        transform_axis(data, 2, inverse_matrix[2], inverse_lengths[2]);
        transform_axis(data, 1, inverse_matrix[1], inverse_lengths[1]);
        transform_axis(data, 0, inverse_matrix[0], inverse_lengths[0]);
    }

    [[nodiscard]] uint32_t character_multiplier(Torus3 frequency, Torus3 shift) const {
        const std::array<uint32_t, 3> lengths{spec.m1, spec.m2, spec.m3};
        const std::array<uint32_t, 3> ks{frequency.a, frequency.b, frequency.c};
        const std::array<uint32_t, 3> hs{shift.a, shift.b, shift.c};
        uint64_t product = 1;
        for (size_t axis = 0; axis < 3; ++axis) {
            const uint32_t root = mod_pow(primitive_root, (modulus - 1) / lengths[axis], modulus);
            const uint32_t factor = mod_pow(root, static_cast<uint64_t>(ks[axis]) * hs[axis], modulus);
            product = product * factor % modulus;
        }
        return static_cast<uint32_t>(product);
    }
};

inline std::vector<uint32_t> dense_from_sparse_mod(
    const SparseState<int64_t>& state,
    uint32_t modulus
) {
    std::vector<uint32_t> out(state.spec.size(), 0);
    for (const auto& atom : state.atoms) {
        int64_t value = atom.coeff % static_cast<int64_t>(modulus);
        if (value < 0) value += modulus;
        out[atom.index] = static_cast<uint32_t>(value);
    }
    return out;
}

inline SparseState<int64_t> sparse_from_dense_centered(
    TorusSpec spec,
    const std::vector<uint32_t>& dense,
    uint32_t modulus
) {
    std::vector<Atom<int64_t>> atoms;
    for (uint32_t i = 0; i < dense.size(); ++i) {
        if (dense[i] == 0) continue;
        int64_t value = dense[i];
        if (value > modulus / 2) value -= modulus;
        atoms.push_back({i, value});
    }
    return SparseState<int64_t>(spec, std::move(atoms));
}

}  // namespace pga
