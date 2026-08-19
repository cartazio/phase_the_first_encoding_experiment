#include "exact_ntt.hpp"
#include "phase_group_algebra.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;
using namespace pga;

template <class F>
double median_seconds(F&& f, int repeats) {
    std::vector<double> samples;
    samples.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        const auto start = Clock::now();
        f();
        const auto stop = Clock::now();
        samples.push_back(std::chrono::duration<double>(stop - start).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

SparseState<int64_t> random_sparse(
    TorusSpec spec,
    size_t support,
    std::mt19937_64& rng,
    int coefficient_bound = 3
) {
    std::uniform_int_distribution<uint32_t> index_dist(0, spec.size() - 1);
    std::uniform_int_distribution<int> coeff_dist(-coefficient_bound, coefficient_bound);
    std::vector<Atom<int64_t>> atoms;
    atoms.reserve(support);
    while (atoms.size() < support) {
        int coeff = 0;
        while (coeff == 0) coeff = coeff_dist(rng);
        atoms.push_back({index_dist(rng), coeff});
    }
    return SparseState<int64_t>(spec, std::move(atoms));
}


CyclicSparseState<int64_t> random_cyclic_sparse(
    uint32_t modulus,
    size_t support,
    std::mt19937_64& rng,
    int coefficient_bound = 3
) {
    std::uniform_int_distribution<uint32_t> index_dist(0, modulus - 1);
    std::uniform_int_distribution<int> coeff_dist(-coefficient_bound, coefficient_bound);
    std::vector<Atom<int64_t>> atoms;
    atoms.reserve(support);
    while (atoms.size() < support) {
        int coeff = 0;
        while (coeff == 0) coeff = coeff_dist(rng);
        atoms.push_back({index_dist(rng), coeff});
    }
    return CyclicSparseState<int64_t>(modulus, std::move(atoms));
}

bool equal_cyclic(const CyclicSparseState<int64_t>& x, const CyclicSparseState<int64_t>& y) {
    if (x.modulus != y.modulus || x.atoms.size() != y.atoms.size()) return false;
    for (size_t i = 0; i < x.atoms.size(); ++i) {
        if (x.atoms[i].index != y.atoms[i].index || x.atoms[i].coeff != y.atoms[i].coeff) return false;
    }
    return true;
}

bool equal_sparse(const SparseState<int64_t>& x, const SparseState<int64_t>& y) {
    if (x.atoms.size() != y.atoms.size()) return false;
    for (size_t i = 0; i < x.atoms.size(); ++i) {
        if (x.atoms[i].index != y.atoms[i].index || x.atoms[i].coeff != y.atoms[i].coeff) {
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    const std::string out_dir = argc > 1 ? argv[1] : "results";
    std::filesystem::create_directories(out_dir);

#ifdef _OPENMP
    const int threads = std::min(5, omp_get_max_threads());
    omp_set_num_threads(threads);
#else
    const int threads = 1;
#endif

    const TorusSpec unicode{101, 103, 109};
    constexpr uint32_t unicode_count = 0x110000;
    constexpr uint32_t field_modulus = 15874979;
    constexpr uint32_t primitive_root = 6;

    std::cout << "threads=" << threads << " group_size=" << unicode.size() << "\n";

    // ------------------------------------------------------------------
    // Pure codepoint carrier, exact binding/unbinding, and finite difference.
    // ------------------------------------------------------------------
    if (unicode.size() <= unicode_count) { std::cerr << "carrier period does not cover Unicode\n"; return 1; }
    for (uint32_t c : {0U, 1U, 65U, 0x10FFFFU}) {
        const Torus3 g = unicode.codepoint(c);
        const uint32_t decoded = crt3(g, unicode);
        if (decoded != c) {
            std::cerr << "CRT decode failed for " << c << " -> " << decoded << "\n";
            return 2;
        }
    }

    const auto x = SparseState<int64_t>::pure(unicode, unicode.codepoint(123456), 7);
    const auto role = SparseState<int64_t>::pure(unicode, unicode.codepoint(4001), 1);
    const auto bound = x.convolve(role);
    const auto recovered = bound.convolve(role.involution());
    if (!equal_sparse(x, recovered)) {
        std::cerr << "bind/unbind failed\n";
        return 3;
    }

    const Torus3 step = unicode.codepoint(17);
    const auto second_difference = x.finite_difference(step).finite_difference(step);
    if (second_difference.atoms.size() != 3) {
        std::cerr << "unexpected second finite difference support\n";
        return 4;
    }

    // Exact marginal collision from the prior experiment, now held distinctly.
    const auto pair_a = SparseState<int64_t>::pure(unicode, unicode.codepoint(0))
        .plus(SparseState<int64_t>::pure(unicode, unicode.codepoint(1)));
    const auto pair_b = SparseState<int64_t>::pure(unicode, unicode.codepoint(213313))
        .plus(SparseState<int64_t>::pure(unicode, unicode.codepoint(920615)));
    if (equal_sparse(pair_a, pair_b)) {
        std::cerr << "exact module collapsed distinct mixtures\n";
        return 5;
    }

    const std::array<std::array<uint32_t, 3>, 3> coordinate_characters{{
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1}
    }};
    long double sketch_distance_sq = 0;
    for (const auto& frequency : coordinate_characters) {
        const auto delta = pair_a.character(frequency) - pair_b.character(frequency);
        sketch_distance_sq += std::norm(delta);
    }

    // ------------------------------------------------------------------
    // Sparse exact execution timings on the full Unicode torus.
    // ------------------------------------------------------------------
    std::mt19937_64 rng(20260804);
    std::ofstream sparse_csv(out_dir + "/sparse_timings.csv");
    sparse_csv << "support,shift_ns_per_atom,difference_ns_per_atom,convolution_ns_per_pair,output_support\n";

    volatile int64_t sink = 0;
    for (size_t support : {1UL, 4UL, 16UL, 64UL, 256UL, 1024UL, 4096UL}) {
        auto state = random_sparse(unicode, support, rng);
        auto other = random_sparse(unicode, std::min<size_t>(support, 64), rng);
        const int shift_repeats = support <= 64 ? 20000 : (support <= 1024 ? 2000 : 500);
        const double shift_s = median_seconds([&] {
            for (int repeat = 0; repeat < shift_repeats; ++repeat) {
                auto y = state.shifted(step);
                sink += y.atoms.empty() ? 0 : y.atoms.front().coeff;
            }
        }, 7);
        const double diff_s = median_seconds([&] {
            for (int repeat = 0; repeat < shift_repeats; ++repeat) {
                auto y = state.finite_difference(step);
                sink += y.atoms.empty() ? 0 : y.atoms.front().coeff;
            }
        }, 7);

        const size_t pairs = state.atoms.size() * other.atoms.size();
        const int conv_repeats = pairs <= 4096 ? 2000 : (pairs <= 65536 ? 200 : 20);
        size_t output_support = 0;
        const double conv_s = median_seconds([&] {
            for (int repeat = 0; repeat < conv_repeats; ++repeat) {
                auto y = state.convolve(other);
                output_support = y.atoms.size();
                sink += y.atoms.empty() ? 0 : y.atoms.front().coeff;
            }
        }, 5);

        sparse_csv
            << state.atoms.size() << ','
            << shift_s * 1e9 / (shift_repeats * state.atoms.size()) << ','
            << diff_s * 1e9 / (shift_repeats * state.atoms.size()) << ','
            << conv_s * 1e9 / (conv_repeats * pairs) << ','
            << output_support << '\n';
    }
    sparse_csv.close();

    // ------------------------------------------------------------------
    // Cyclic-CRT representation: exact scalar-index group arithmetic and
    // sparse/dense crossover. This is the hot representation for coprime clocks.
    // ------------------------------------------------------------------
    const uint32_t cyclic_modulus = unicode.size();
    const auto cyclic_x = CyclicSparseState<int64_t>::pure(cyclic_modulus, 123456, 7);
    const auto cyclic_role = CyclicSparseState<int64_t>::pure(cyclic_modulus, 4001, 1);
    const auto cyclic_recovered = cyclic_x.convolve_sort(cyclic_role).convolve_sort(cyclic_role.involution());
    if (!equal_cyclic(cyclic_x, cyclic_recovered)) {
        std::cerr << "cyclic bind/unbind failed\n";
        return 8;
    }

    std::ofstream crossover_csv(out_dir + "/cyclic_convolution_crossover.csv");
    crossover_csv << "support_left,support_right,pairs,sort_seconds,accumulate_seconds,output_support\n";
    std::vector<int64_t> accumulator(cyclic_modulus, 0);
    std::vector<uint32_t> touched;
    for (size_t support : {16UL, 32UL, 64UL, 128UL, 256UL, 512UL, 1024UL, 2048UL, 4096UL, 8192UL}) {
        auto left = random_cyclic_sparse(cyclic_modulus, support, rng, 3);
        auto right = random_cyclic_sparse(cyclic_modulus, support, rng, 3);
        const uint64_t pairs = static_cast<uint64_t>(left.atoms.size()) * right.atoms.size();
        const int repeats = support <= 128 ? 7 : (support <= 512 ? 3 : 1);
        double sort_seconds = -1.0;
        if (support <= 2048) {
            sort_seconds = median_seconds([&] {
                auto y = left.convolve_sort(right);
                sink += y.atoms.empty() ? 0 : y.atoms.front().coeff;
            }, repeats);
        }
        size_t output_support = 0;
        const double accumulate_seconds = median_seconds([&] {
            auto y = left.convolve_accumulate(right, accumulator, touched);
            output_support = y.atoms.size();
            sink += y.atoms.empty() ? 0 : y.atoms.front().coeff;
        }, repeats);
        crossover_csv << left.atoms.size() << ',' << right.atoms.size() << ',' << pairs << ','
                      << sort_seconds << ',' << accumulate_seconds << ',' << output_support << '\n';
    }
    crossover_csv.close();

    // ------------------------------------------------------------------
    // Exact full Unicode-torus NTT convolution.
    // ------------------------------------------------------------------
    ExactTorusTransform transform(unicode, field_modulus, primitive_root);
    auto sparse_left = random_sparse(unicode, 128, rng, 5);
    auto sparse_right = random_sparse(unicode, 128, rng, 5);
    const auto sparse_reference = sparse_left.convolve(sparse_right);

    auto left_dense = dense_from_sparse_mod(sparse_left, field_modulus);
    auto right_dense = dense_from_sparse_mod(sparse_right, field_modulus);

    const double left_forward_s = median_seconds([&] {
        auto tmp = left_dense;
        transform.forward(tmp);
        sink += tmp[123];
    }, 3);
    const double right_forward_s = median_seconds([&] {
        auto tmp = right_dense;
        transform.forward(tmp);
        sink += tmp[321];
    }, 3);

    auto left_spectrum = left_dense;
    auto right_spectrum = right_dense;
    transform.forward(left_spectrum);
    transform.forward(right_spectrum);

    const double pointwise_s = median_seconds([&] {
        std::vector<uint32_t> tmp(left_spectrum.size());
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(tmp.size()); ++i) {
            tmp[i] = static_cast<uint64_t>(left_spectrum[i]) * right_spectrum[i] % field_modulus;
        }
        sink += tmp[777];
    }, 7);

    std::vector<uint32_t> product_spectrum(left_spectrum.size());
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(product_spectrum.size()); ++i) {
        product_spectrum[i] = static_cast<uint64_t>(left_spectrum[i]) * right_spectrum[i] % field_modulus;
    }

    const double inverse_s = median_seconds([&] {
        auto tmp = product_spectrum;
        transform.inverse(tmp);
        sink += tmp[999];
    }, 3);

    auto product_dense = product_spectrum;
    transform.inverse(product_dense);
    const auto spectral_result = sparse_from_dense_centered(unicode, product_dense, field_modulus);
    if (!equal_sparse(sparse_reference, spectral_result)) {
        std::cerr << "exact NTT convolution mismatch: reference support=" << sparse_reference.atoms.size()
                  << " spectral support=" << spectral_result.atoms.size() << "\n";
        return 6;
    }

    // Finite difference exchange: F(shift_h x - x) = (chi_h - 1) F(x).
    auto diff_dense = dense_from_sparse_mod(sparse_left.finite_difference(step), field_modulus);
    transform.forward(diff_dense);
    auto left_check = left_dense;
    transform.forward(left_check);
    for (uint32_t index = 0; index < unicode.size(); ++index) {
        const Torus3 frequency = unicode.unpack(index);
        const uint32_t chi = transform.character_multiplier(frequency, step);
        const uint32_t multiplier = chi == 0 ? field_modulus - 1 : chi - 1;
        const uint32_t expected = static_cast<uint64_t>(left_check[index]) * multiplier % field_modulus;
        if (diff_dense[index] != expected) {
            std::cerr << "finite-difference spectral identity failed at " << index
                      << " expected=" << expected << " got=" << diff_dense[index] << "\n";
            return 7;
        }
    }

    // Full transform distinguishes the marginal-collision witness.
    auto pair_a_dense = dense_from_sparse_mod(pair_a, field_modulus);
    auto pair_b_dense = dense_from_sparse_mod(pair_b, field_modulus);
    transform.forward(pair_a_dense);
    transform.forward(pair_b_dense);
    size_t spectral_difference_count = 0;
    for (size_t i = 0; i < pair_a_dense.size(); ++i) {
        spectral_difference_count += pair_a_dense[i] != pair_b_dense[i];
    }

    std::ofstream summary(out_dir + "/summary.csv");
    summary << "metric,value\n";
    summary << "unicode_group_size," << unicode.size() << '\n';
    summary << "unicode_dense_state_bytes_fp32," << unicode.size() * sizeof(float) << '\n';
    summary << "unicode_sparse_pure_bytes_nominal," << sizeof(Atom<float>) << '\n';
    summary << "coordinate_character_collision_distance," << std::setprecision(18)
            << std::sqrt(sketch_distance_sq) << '\n';
    summary << "full_spectrum_different_coordinates," << spectral_difference_count << '\n';
    summary << "ntt_forward_left_seconds," << left_forward_s << '\n';
    summary << "ntt_forward_right_seconds," << right_forward_s << '\n';
    summary << "ntt_pointwise_seconds," << pointwise_s << '\n';
    summary << "ntt_inverse_seconds," << inverse_s << '\n';
    summary << "ntt_total_convolution_seconds," << left_forward_s + right_forward_s + pointwise_s + inverse_s << '\n';
    summary << "sparse_reference_support," << sparse_reference.atoms.size() << '\n';
    summary << "openmp_threads," << threads << '\n';
    summary.close();

    std::ofstream checks(out_dir + "/exact_checks.txt");
    checks << "CRT codepoint roundtrip: PASS\n";
    checks << "pure bind/unbind: PASS\n";
    checks << "finite difference support identity: PASS\n";
    checks << "exact sparse mixture distinction: PASS\n";
    checks << "three coordinate-character witness collision distance: " << std::setprecision(18)
         << std::sqrt(sketch_distance_sq) << "\n";
    checks << "full exact spectrum different coordinates: " << spectral_difference_count << " / "
         << unicode.size() << "\n";
    checks << "full Unicode-torus NTT convolution equals sparse convolution: PASS\n";
    checks << "finite difference becomes pointwise character multiplier: PASS\n";
    checks.close();

    std::cout << "all exact checks PASS; sink=" << sink << "\n";
    std::cout << "exact full-group convolution seconds="
              << left_forward_s + right_forward_s + pointwise_s + inverse_s << "\n";
    return 0;
}
