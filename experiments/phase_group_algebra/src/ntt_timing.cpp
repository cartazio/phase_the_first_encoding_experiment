#include "exact_ntt.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;
using namespace pga;

int main(int argc, char** argv) {
    const std::string out_dir = argc > 1 ? argv[1] : "results";
    std::filesystem::create_directories(out_dir);
#ifdef _OPENMP
    omp_set_num_threads(std::min(5, omp_get_max_threads()));
#endif
    const TorusSpec spec{101, 103, 109};
    constexpr uint32_t p = 15874979;
    constexpr uint32_t generator = 6;
    ExactTorusTransform transform(spec, p, generator);

    std::mt19937 rng(20260804);
    std::uniform_int_distribution<uint32_t> dist(0, p - 1);
    std::vector<uint32_t> x(spec.size()), y(spec.size());
    for (auto& v : x) v = dist(rng);
    for (auto& v : y) v = dist(rng);

    std::ofstream csv(out_dir + "/ntt_timing_repeats.csv");
    csv << "repeat,forward_x_seconds,forward_y_seconds,pointwise_seconds,inverse_seconds,total_seconds\n";
    volatile uint32_t sink = 0;
    std::vector<double> totals;
    for (int repeat = 0; repeat < 9; ++repeat) {
        auto fx = x;
        auto fy = y;
        auto start = Clock::now();
        transform.forward(fx);
        auto t1 = Clock::now();
        transform.forward(fy);
        auto t2 = Clock::now();
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(fx.size()); ++i) {
            fx[i] = static_cast<uint64_t>(fx[i]) * fy[i] % p;
        }
        auto t3 = Clock::now();
        transform.inverse(fx);
        auto t4 = Clock::now();
        sink += fx[repeat];
        const double a = std::chrono::duration<double>(t1 - start).count();
        const double b = std::chrono::duration<double>(t2 - t1).count();
        const double c = std::chrono::duration<double>(t3 - t2).count();
        const double d = std::chrono::duration<double>(t4 - t3).count();
        const double total = a + b + c + d;
        totals.push_back(total);
        csv << repeat << ',' << a << ',' << b << ',' << c << ',' << d << ',' << total << '\n';
    }
    csv.close();
    std::sort(totals.begin(), totals.end());
    std::ofstream summary(out_dir + "/ntt_timing_summary.csv");
    summary << "metric,value\n";
    summary << "median_total_seconds," << totals[totals.size()/2] << '\n';
    summary << "min_total_seconds," << totals.front() << '\n';
    summary << "max_total_seconds," << totals.back() << '\n';
    summary << "group_size," << spec.size() << '\n';
    summary << "sink," << sink << '\n';
    std::cout << "median exact convolution " << totals[totals.size()/2] << " s\n";
    return 0;
}
