#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <numbers>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pga {

struct Torus3 {
    uint16_t a{};
    uint16_t b{};
    uint16_t c{};

    bool operator==(const Torus3&) const = default;
};

struct TorusSpec {
    uint32_t m1;
    uint32_t m2;
    uint32_t m3;

    [[nodiscard]] uint32_t size() const { return m1 * m2 * m3; }

    [[nodiscard]] uint32_t pack(Torus3 g) const {
        assert(g.a < m1 && g.b < m2 && g.c < m3);
        return (static_cast<uint32_t>(g.a) * m2 + g.b) * m3 + g.c;
    }

    [[nodiscard]] Torus3 unpack(uint32_t index) const {
        const uint32_t c = index % m3;
        index /= m3;
        const uint32_t b = index % m2;
        const uint32_t a = index / m2;
        return Torus3{static_cast<uint16_t>(a), static_cast<uint16_t>(b), static_cast<uint16_t>(c)};
    }

    [[nodiscard]] Torus3 add(Torus3 x, Torus3 y) const {
        return Torus3{
            static_cast<uint16_t>((x.a + y.a) % m1),
            static_cast<uint16_t>((x.b + y.b) % m2),
            static_cast<uint16_t>((x.c + y.c) % m3),
        };
    }

    [[nodiscard]] Torus3 neg(Torus3 x) const {
        return Torus3{
            static_cast<uint16_t>(x.a == 0 ? 0 : m1 - x.a),
            static_cast<uint16_t>(x.b == 0 ? 0 : m2 - x.b),
            static_cast<uint16_t>(x.c == 0 ? 0 : m3 - x.c),
        };
    }

    [[nodiscard]] Torus3 sub(Torus3 x, Torus3 y) const { return add(x, neg(y)); }

    [[nodiscard]] Torus3 codepoint(uint32_t value) const {
        return Torus3{
            static_cast<uint16_t>(value % m1),
            static_cast<uint16_t>(value % m2),
            static_cast<uint16_t>(value % m3),
        };
    }
};

inline int64_t egcd(int64_t a, int64_t b, int64_t& x, int64_t& y) {
    if (b == 0) {
        x = 1;
        y = 0;
        return a;
    }
    int64_t x1 = 0, y1 = 0;
    const int64_t g = egcd(b, a % b, x1, y1);
    x = y1;
    y = x1 - (a / b) * y1;
    return g;
}

inline uint32_t crt3(Torus3 residues, const TorusSpec& spec) {
    const std::array<uint32_t, 3> rs{residues.a, residues.b, residues.c};
    const std::array<uint32_t, 3> ms{spec.m1, spec.m2, spec.m3};
    int64_t value = 0;
    int64_t modulus = 1;
    for (size_t i = 0; i < 3; ++i) {
        int64_t inv = 0, unused = 0;
        const int64_t g = egcd(modulus, ms[i], inv, unused);
        if ((static_cast<int64_t>(rs[i]) - value) % g != 0) {
            throw std::runtime_error("inconsistent generalized CRT residues");
        }
        const int64_t next_mod = ms[i] / g;
        int64_t step = ((static_cast<int64_t>(rs[i]) - value) / g) % next_mod;
        step = (step * inv) % next_mod;
        if (step < 0) step += next_mod;
        value += modulus * step;
        modulus *= next_mod;
        value %= modulus;
        if (value < 0) value += modulus;
    }
    return static_cast<uint32_t>(value);
}

template <class Coeff>
struct Atom {
    uint32_t index{};
    Coeff coeff{};
};

template <class Coeff>
class SparseState {
public:
    TorusSpec spec;
    std::vector<Atom<Coeff>> atoms;

    explicit SparseState(TorusSpec s) : spec(s) {}

    SparseState(TorusSpec s, std::vector<Atom<Coeff>> xs) : spec(s), atoms(std::move(xs)) {
        canonicalize();
    }

    static SparseState pure(TorusSpec spec, Torus3 point, Coeff emphasis = Coeff{1}) {
        return SparseState(spec, {{spec.pack(point), emphasis}});
    }

    void canonicalize() {
        std::sort(atoms.begin(), atoms.end(), [](const auto& x, const auto& y) {
            return x.index < y.index;
        });
        size_t write = 0;
        for (size_t read = 0; read < atoms.size();) {
            const uint32_t index = atoms[read].index;
            Coeff total{};
            while (read < atoms.size() && atoms[read].index == index) {
                total += atoms[read].coeff;
                ++read;
            }
            if (total != Coeff{}) {
                atoms[write++] = Atom<Coeff>{index, total};
            }
        }
        atoms.resize(write);
    }

    [[nodiscard]] SparseState shifted(Torus3 delta) const {
        std::vector<Atom<Coeff>> out;
        out.reserve(atoms.size());
        for (const auto& atom : atoms) {
            const Torus3 point = spec.unpack(atom.index);
            out.push_back({spec.pack(spec.add(point, delta)), atom.coeff});
        }
        return SparseState(spec, std::move(out));
    }

    [[nodiscard]] SparseState involution() const {
        std::vector<Atom<Coeff>> out;
        out.reserve(atoms.size());
        for (const auto& atom : atoms) {
            out.push_back({spec.pack(spec.neg(spec.unpack(atom.index))), atom.coeff});
        }
        return SparseState(spec, std::move(out));
    }

    [[nodiscard]] SparseState plus(const SparseState& rhs) const {
        assert(spec.size() == rhs.spec.size());
        std::vector<Atom<Coeff>> out;
        out.reserve(atoms.size() + rhs.atoms.size());
        out.insert(out.end(), atoms.begin(), atoms.end());
        out.insert(out.end(), rhs.atoms.begin(), rhs.atoms.end());
        return SparseState(spec, std::move(out));
    }

    [[nodiscard]] SparseState scaled(Coeff scale) const {
        std::vector<Atom<Coeff>> out = atoms;
        for (auto& atom : out) atom.coeff *= scale;
        return SparseState(spec, std::move(out));
    }

    [[nodiscard]] SparseState finite_difference(Torus3 step) const {
        return shifted(step).plus(scaled(Coeff{-1}));
    }

    [[nodiscard]] SparseState convolve(const SparseState& rhs) const {
        assert(spec.size() == rhs.spec.size());
        std::vector<Atom<Coeff>> out;
        out.reserve(atoms.size() * rhs.atoms.size());
        for (const auto& x : atoms) {
            const Torus3 gx = spec.unpack(x.index);
            for (const auto& y : rhs.atoms) {
                const Torus3 gy = spec.unpack(y.index);
                out.push_back({spec.pack(spec.add(gx, gy)), x.coeff * y.coeff});
            }
        }
        return SparseState(spec, std::move(out));
    }

    [[nodiscard]] long double l2_norm() const {
        long double sum = 0;
        for (const auto& atom : atoms) {
            const long double x = static_cast<long double>(atom.coeff);
            sum += x * x;
        }
        return std::sqrt(sum);
    }

    [[nodiscard]] std::complex<long double> character(std::array<uint32_t, 3> frequency) const {
        std::complex<long double> total{0, 0};
        constexpr long double tau = 2.0L * std::numbers::pi_v<long double>;
        for (const auto& atom : atoms) {
            const Torus3 point = spec.unpack(atom.index);
            const long double phase = tau * (
                static_cast<long double>(frequency[0]) * point.a / spec.m1
                + static_cast<long double>(frequency[1]) * point.b / spec.m2
                + static_cast<long double>(frequency[2]) * point.c / spec.m3
            );
            total += static_cast<long double>(atom.coeff) * std::polar(1.0L, phase);
        }
        return total;
    }
};

}  // namespace pga

namespace pga {

/// Exact sparse element of the cyclic group algebra A[C_N].
/// For pairwise-coprime clocks, CRT identifies the multi-clock torus with C_N,
/// so codepoint/group addition is just integer addition modulo N.
template <class Coeff>
class CyclicSparseState {
public:
    uint32_t modulus;
    std::vector<Atom<Coeff>> atoms;

    explicit CyclicSparseState(uint32_t n) : modulus(n) {}

    CyclicSparseState(uint32_t n, std::vector<Atom<Coeff>> xs)
        : modulus(n), atoms(std::move(xs)) {
        canonicalize();
    }

    static CyclicSparseState pure(uint32_t n, uint32_t point, Coeff emphasis = Coeff{1}) {
        return CyclicSparseState(n, {{point % n, emphasis}});
    }

    void canonicalize() {
        std::sort(atoms.begin(), atoms.end(), [](const auto& x, const auto& y) {
            return x.index < y.index;
        });
        size_t write = 0;
        for (size_t read = 0; read < atoms.size();) {
            const uint32_t index = atoms[read].index;
            Coeff total{};
            while (read < atoms.size() && atoms[read].index == index) {
                total += atoms[read].coeff;
                ++read;
            }
            if (total != Coeff{}) atoms[write++] = {index, total};
        }
        atoms.resize(write);
    }

    [[nodiscard]] CyclicSparseState shifted(uint32_t delta) const {
        delta %= modulus;
        std::vector<Atom<Coeff>> out;
        out.reserve(atoms.size());
        for (const auto& atom : atoms) {
            uint32_t index = atom.index + delta;
            if (index >= modulus) index -= modulus;
            out.push_back({index, atom.coeff});
        }
        return CyclicSparseState(modulus, std::move(out));
    }

    [[nodiscard]] CyclicSparseState involution() const {
        std::vector<Atom<Coeff>> out;
        out.reserve(atoms.size());
        for (const auto& atom : atoms) {
            out.push_back({atom.index == 0 ? 0 : modulus - atom.index, atom.coeff});
        }
        return CyclicSparseState(modulus, std::move(out));
    }

    [[nodiscard]] CyclicSparseState plus(const CyclicSparseState& rhs) const {
        assert(modulus == rhs.modulus);
        std::vector<Atom<Coeff>> out;
        out.reserve(atoms.size() + rhs.atoms.size());
        out.insert(out.end(), atoms.begin(), atoms.end());
        out.insert(out.end(), rhs.atoms.begin(), rhs.atoms.end());
        return CyclicSparseState(modulus, std::move(out));
    }

    [[nodiscard]] CyclicSparseState scaled(Coeff factor) const {
        auto out = atoms;
        for (auto& atom : out) atom.coeff *= factor;
        return CyclicSparseState(modulus, std::move(out));
    }

    [[nodiscard]] CyclicSparseState finite_difference(uint32_t step) const {
        return shifted(step).plus(scaled(Coeff{-1}));
    }

    [[nodiscard]] CyclicSparseState convolve_sort(const CyclicSparseState& rhs) const {
        assert(modulus == rhs.modulus);
        std::vector<Atom<Coeff>> out;
        out.reserve(atoms.size() * rhs.atoms.size());
        for (const auto& x : atoms) {
            for (const auto& y : rhs.atoms) {
                uint32_t index = x.index + y.index;
                if (index >= modulus) index -= modulus;
                out.push_back({index, x.coeff * y.coeff});
            }
        }
        return CyclicSparseState(modulus, std::move(out));
    }

    /// Exact sparse convolution using a reusable dense accumulator. This is
    /// generally preferable once the pair count is large enough that sorting
    /// every product dominates.
    [[nodiscard]] CyclicSparseState convolve_accumulate(
        const CyclicSparseState& rhs,
        std::vector<Coeff>& accumulator,
        std::vector<uint32_t>& touched
    ) const {
        assert(modulus == rhs.modulus);
        if (accumulator.size() != modulus) accumulator.assign(modulus, Coeff{});
        touched.clear();
        touched.reserve(std::min<uint64_t>(modulus, atoms.size() * rhs.atoms.size()));
        for (const auto& x : atoms) {
            for (const auto& y : rhs.atoms) {
                uint32_t index = x.index + y.index;
                if (index >= modulus) index -= modulus;
                if (accumulator[index] == Coeff{}) touched.push_back(index);
                accumulator[index] += x.coeff * y.coeff;
            }
        }
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
        std::vector<Atom<Coeff>> out;
        out.reserve(touched.size());
        for (const uint32_t index : touched) {
            const Coeff value = accumulator[index];
            if (value != Coeff{}) out.push_back({index, value});
            accumulator[index] = Coeff{};
        }
        return CyclicSparseState(modulus, std::move(out));
    }

    [[nodiscard]] std::complex<long double> character(uint32_t frequency) const {
        constexpr long double tau = 2.0L * std::numbers::pi_v<long double>;
        std::complex<long double> total{0, 0};
        for (const auto& atom : atoms) {
            const long double phase = tau * static_cast<long double>(frequency) * atom.index / modulus;
            total += static_cast<long double>(atom.coeff) * std::polar(1.0L, phase);
        }
        return total;
    }
};

}  // namespace pga
