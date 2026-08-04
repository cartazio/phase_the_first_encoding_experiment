#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static constexpr double TAU = 6.283185307179586476925286766559;
static constexpr int K = 8;
static constexpr std::array<int, K> FREQ = {1,3,5,7,11,13,17,19};

template<class Real> using Vec = std::array<std::complex<Real>, K>;

template<class Real>
static std::array<Vec<Real>,256> make_table() {
    std::array<Vec<Real>,256> t{};
    for (int b=0;b<256;++b) for (int j=0;j<K;++j) {
        Real a = Real(TAU * double(FREQ[j] * b) / 256.0);
        t[b][j] = {std::cos(a), std::sin(a)};
    }
    return t;
}

template<class Real>
static uint8_t decode(const Vec<Real>& z, const std::array<Vec<Real>,256>& table) {
    Real best = -Real(1e30); int arg = 0;
    for (int b=0;b<256;++b) {
        Real s = 0;
        for (int j=0;j<K;++j) s += std::real(z[j] * std::conj(table[b][j]));
        if (s > best) { best=s; arg=b; }
    }
    return static_cast<uint8_t>(arg);
}

template<class Real>
static void run_case(const char* name, const std::vector<uint8_t>& x, size_t snap_period) {
    auto table = make_table<Real>();
    Vec<Real> state{}; for (auto& z:state) z={Real(1),Real(0)};
    uint8_t checksum=0;
    auto t0=std::chrono::steady_clock::now();
    for (size_t i=0;i<x.size();++i) {
        checksum=static_cast<uint8_t>(checksum+x[i]);
        for (int j=0;j<K;++j) state[j]*=table[x[i]][j];
        if (snap_period && ((i+1)%snap_period==0)) {
            uint8_t b=decode(state,table);
            state=table[b];
        } else if (((i+1)&1023u)==0u) {
            for (auto& z:state) z/=std::abs(z);
        }
    }
    auto t1=std::chrono::steady_clock::now();
    uint8_t got=decode(state,table);
    auto t2=std::chrono::steady_clock::now();
    double update=std::chrono::duration<double,std::nano>(t1-t0).count()/double(x.size());
    double dec=std::chrono::duration<double,std::nano>(t2-t1).count();
    std::printf("%s,%zu,%u,%u,%d,%.6f,%.3f,%zu,%zu\n", name,x.size(),unsigned(got),unsigned(checksum),got==checksum,update,dec,sizeof(Real)*2*K,snap_period);
}

int main(int argc,char**argv){
    size_t n=argc>1?std::strtoull(argv[1],nullptr,10):1000000;
    std::mt19937 rng(20260803u); std::uniform_int_distribution<int>d(0,255);
    std::vector<uint8_t>x(n); for(auto&v:x)v=static_cast<uint8_t>(d(rng));
    std::printf("variant,n,phase_checksum,uint8_checksum,correct,update_ns_per_byte,decode_ns,state_bytes,snap_period\n");
    run_case<float>("float32",x,0);
    run_case<float>("float32_snap1024",x,1024);
    run_case<float>("float32_snap256",x,256);
    run_case<double>("float64",x,0);
}
