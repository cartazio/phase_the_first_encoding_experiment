#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static volatile double g_sink = 0.0;

struct C32 {
    float re = 0.0f;
    float im = 0.0f;
};

inline C32 cadd(C32 a, C32 b) { return {a.re + b.re, a.im + b.im}; }
inline C32 cmul(C32 a, C32 b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
inline C32 cconj(C32 a) { return {a.re, -a.im}; }
inline C32 cscale(C32 a, float x) { return {a.re * x, a.im * x}; }
inline float cnorm2(C32 a) { return a.re * a.re + a.im * a.im; }
inline C32 cunit(C32 a, float eps = 1e-6f) {
    return cscale(a, 1.0f / std::sqrt(cnorm2(a) + eps * eps));
}
inline C32 cpolar(float r, float theta) { return {r * std::cos(theta), r * std::sin(theta)}; }

struct Rng {
    std::mt19937_64 g;
    std::normal_distribution<float> n{0.0f, 1.0f};
    std::uniform_real_distribution<float> u{0.0f, 1.0f};
    explicit Rng(uint64_t seed) : g(seed) {}
    float normal() { return n(g); }
    C32 phase() {
        float t = 2.0f * float(M_PI) * u(g);
        return {std::cos(t), std::sin(t)};
    }
};

template<class F>
double median_us(F&& f, int warmup = 4, int reps = 17) {
    for (int i = 0; i < warmup; ++i) f();
    std::vector<double> x;
    x.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        f();
        auto t1 = Clock::now();
        x.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}

struct RealMemory {
    int a, v, r;
    std::vector<float> decay, weight, state;
    RealMemory(int address, int value, int modes)
        : a(address), v(value), r(modes), decay(size_t(r) * a), weight(r),
          state(size_t(r) * a * v) {
        for (int m = 0; m < r; ++m) {
            weight[m] = 1.0f / r;
            float rho = 0.90f + 0.095f * float(m) / std::max(1, r - 1);
            for (int i = 0; i < a; ++i) decay[size_t(m) * a + i] = rho;
        }
    }
    void reset() { std::fill(state.begin(), state.end(), 0.0f); }
    void write(const float* k, const float* value) {
        for (int m = 0; m < r; ++m) for (int i = 0; i < a; ++i) {
            float lam = decay[size_t(m) * a + i];
            float* row = &state[(size_t(m) * a + i) * v];
            float ki = k[i];
            for (int j = 0; j < v; ++j) row[j] = lam * row[j] + ki * value[j];
        }
    }
    void read(const float* qr, const float* qi, C32* out) const {
        std::fill(out, out + v, C32{});
        for (int m = 0; m < r; ++m) for (int i = 0; i < a; ++i) {
            const float* row = &state[(size_t(m) * a + i) * v];
            float wr = weight[m] * qr[i], wi = weight[m] * qi[i];
            for (int j = 0; j < v; ++j) {
                out[j].re += wr * row[j];
                out[j].im += wi * row[j];
            }
        }
    }
    size_t scalars() const { return state.size(); }
};

struct ComplexMemory {
    int d, v, r;
    bool normalize, track_mass;
    float eps = 1e-6f;
    std::vector<C32> decay, weight, state, count;
    ComplexMemory(int key, int value, int modes, bool norm, bool mass = false)
        : d(key), v(value), r(modes), normalize(norm), track_mass(mass),
          decay(size_t(r) * d), weight(r), state(size_t(r) * d * v),
          count(mass ? size_t(r) * d : 0) {
        for (int m = 0; m < r; ++m) {
            weight[m] = {1.0f / (r * d), 0.0f};
            float rho = 0.90f + 0.095f * float(m) / std::max(1, r - 1);
            for (int i = 0; i < d; ++i) {
                float omega = 0.013f * (i + 1) + 0.071f * m;
                decay[size_t(m) * d + i] = cpolar(rho, omega);
            }
        }
    }
    C32 addr(C32 z) const { return normalize ? cunit(z, eps) : z; }
    void reset() {
        std::fill(state.begin(), state.end(), C32{});
        std::fill(count.begin(), count.end(), C32{});
    }
    void write(const C32* k, const float* value) {
        for (int m = 0; m < r; ++m) for (int i = 0; i < d; ++i) {
            size_t ci = size_t(m) * d + i;
            C32 lam = decay[ci], kb = cconj(addr(k[i]));
            if (track_mass) count[ci] = cadd(cmul(lam, count[ci]), kb);
            C32* row = &state[ci * v];
            for (int j = 0; j < v; ++j) row[j] = cadd(cmul(lam, row[j]), cscale(kb, value[j]));
        }
    }
    void read(const C32* q, C32* out) const {
        std::fill(out, out + v, C32{});
        for (int m = 0; m < r; ++m) for (int i = 0; i < d; ++i) {
            C32 coeff = cmul(weight[m], addr(q[i]));
            const C32* row = &state[(size_t(m) * d + i) * v];
            for (int j = 0; j < v; ++j) out[j] = cadd(out[j], cmul(coeff, row[j]));
        }
    }
    C32 mass(const C32* q) const {
        if (!track_mass) throw std::logic_error("mass requested without mass tracking");
        C32 z{};
        for (int m = 0; m < r; ++m) for (int i = 0; i < d; ++i) {
            z = cadd(z, cmul(cmul(weight[m], addr(q[i])), count[size_t(m) * d + i]));
        }
        return z;
    }
    void read_normalized(const C32* q, C32* out) const {
        read(q, out);
        C32 z = mass(q);
        C32 inv = cscale(cconj(z), 1.0f / (cnorm2(z) + eps * eps));
        for (int j = 0; j < v; ++j) out[j] = cmul(out[j], inv);
    }
    size_t scalars() const { return 2 * state.size() + 2 * count.size(); }
};

// Exact real-scalar expansion of ComplexMemory. It uses the same complex
// roots, weights, phase normalization, writes, and reads, but stores the two
// state components in separate float arrays. This is the matched baseline for
// asking whether native complex structs buy anything beyond the algebra.
struct RealPairPhaseMemory {
    int d, v, r;
    bool normalize;
    float eps = 1e-6f;
    std::vector<C32> decay, weight;
    std::vector<float> state_re, state_im;
    RealPairPhaseMemory(int key, int value, int modes, bool norm)
        : d(key), v(value), r(modes), normalize(norm), decay(size_t(r) * d),
          weight(r), state_re(size_t(r) * d * v), state_im(size_t(r) * d * v) {
        for (int m = 0; m < r; ++m) {
            weight[m] = {1.0f / (r * d), 0.0f};
            float rho = 0.90f + 0.095f * float(m) / std::max(1, r - 1);
            for (int i = 0; i < d; ++i) {
                float omega = 0.013f * (i + 1) + 0.071f * m;
                decay[size_t(m) * d + i] = cpolar(rho, omega);
            }
        }
    }
    C32 addr(C32 z) const { return normalize ? cunit(z, eps) : z; }
    void reset() {
        std::fill(state_re.begin(), state_re.end(), 0.0f);
        std::fill(state_im.begin(), state_im.end(), 0.0f);
    }
    void write(const C32* k, const float* value) {
        for (int m = 0; m < r; ++m) for (int i = 0; i < d; ++i) {
            size_t ci = size_t(m) * d + i;
            C32 lam = decay[ci], kb = cconj(addr(k[i]));
            float* rr = &state_re[ci * v];
            float* ri = &state_im[ci * v];
            for (int j = 0; j < v; ++j) {
                float old_re = rr[j], old_im = ri[j];
                rr[j] = lam.re * old_re - lam.im * old_im + kb.re * value[j];
                ri[j] = lam.re * old_im + lam.im * old_re + kb.im * value[j];
            }
        }
    }
    void read(const C32* q, C32* out) const {
        std::fill(out, out + v, C32{});
        for (int m = 0; m < r; ++m) for (int i = 0; i < d; ++i) {
            C32 coeff = cmul(weight[m], addr(q[i]));
            size_t base = (size_t(m) * d + i) * v;
            for (int j = 0; j < v; ++j) {
                float sr = state_re[base + j], si = state_im[base + j];
                out[j].re += coeff.re * sr - coeff.im * si;
                out[j].im += coeff.re * si + coeff.im * sr;
            }
        }
    }
    size_t scalars() const { return state_re.size() + state_im.size(); }
};

struct Hybrid {
    ComplexMemory global;
    int w, next = 0, len = 0;
    float recency = 28.0f, slope = 12.0f, threshold = 0.65f;
    std::vector<C32> keys;
    std::vector<float> values;
    std::vector<C32> scratch_global, scratch_q;
    std::vector<float> scratch_align, scratch_score, scratch_local;
    Hybrid(int d, int v, int r, int window)
        : global(d, v, r, true, true), w(window), keys(size_t(w) * d),
          values(size_t(w) * v), scratch_global(v), scratch_q(d),
          scratch_align(w), scratch_score(w), scratch_local(v) {}
    void reset() { global.reset(); std::fill(keys.begin(), keys.end(), C32{}); std::fill(values.begin(), values.end(), 0.0f); next=0;len=0; }
    void write(const C32* k, const float* value) {
        global.write(k, value);
        for (int i=0;i<global.d;++i) keys[size_t(next)*global.d+i]=cunit(k[i]);
        std::copy(value,value+global.v,&values[size_t(next)*global.v]);
        next=(next+1)%w; len=std::min(len+1,w);
    }
    int slot(int rank) const { int oldest=len<w?0:next; return (oldest+rank)%w; }
    void read(const C32* q0, C32* out) {
        if(!len){global.read_normalized(q0,out);return;}
        global.read_normalized(q0,scratch_global.data());
        for(int i=0;i<global.d;++i)scratch_q[i]=cunit(q0[i]);
        float max_align=-1e30f,max_score=-1e30f;
        for(int rank=0;rank<len;++rank){int s=slot(rank);float x=0;for(int i=0;i<global.d;++i)x+=cmul(scratch_q[i],cconj(keys[size_t(s)*global.d+i])).re;x/=global.d;scratch_align[rank]=x;max_align=std::max(max_align,x);float age=len==1?0.0f:-float(len-1-rank)/float(len-1);scratch_score[rank]=x+recency*age;max_score=std::max(max_score,scratch_score[rank]);}
        float sum=0;for(int rank=0;rank<len;++rank){scratch_score[rank]=std::exp(scratch_score[rank]-max_score);sum+=scratch_score[rank];}float inv=1.0f/sum;
        std::fill(scratch_local.begin(),scratch_local.end(),0.0f);for(int rank=0;rank<len;++rank){int s=slot(rank);float p=scratch_score[rank]*inv;for(int j=0;j<global.v;++j)scratch_local[j]+=p*values[size_t(s)*global.v+j];}
        float gate=1.0f/(1.0f+std::exp(-slope*(max_align-threshold)));
        for(int j=0;j<global.v;++j)out[j]={(1-gate)*scratch_global[j].re+gate*scratch_local[j],(1-gate)*scratch_global[j].im};
    }
    // Inference path for overwrite/exact-retrieval semantics. Training can use
    // the soft local mixture above; deployment selects the best recency-biased
    // phase match, avoiding the W-by-V value blend.
    void read_hard(const C32* q0, C32* out) {
        if(!len){global.read_normalized(q0,out);return;}
        global.read_normalized(q0,scratch_global.data());
        for(int i=0;i<global.d;++i)scratch_q[i]=cunit(q0[i]);
        float max_align=-1e30f,best_score=-1e30f;int best_slot=slot(len-1);
        for(int rank=0;rank<len;++rank){int s=slot(rank);float x=0;for(int i=0;i<global.d;++i)x+=cmul(scratch_q[i],cconj(keys[size_t(s)*global.d+i])).re;x/=global.d;max_align=std::max(max_align,x);float age=len==1?0.0f:-float(len-1-rank)/float(len-1);float score=x+recency*age;if(score>best_score){best_score=score;best_slot=s;}}
        float gate=1.0f/(1.0f+std::exp(-slope*(max_align-threshold)));
        for(int j=0;j<global.v;++j){float local=values[size_t(best_slot)*global.v+j];out[j]={(1-gate)*scratch_global[j].re+gate*local,(1-gate)*scratch_global[j].im};}
    }
    size_t scalars()const{return global.scalars()+2*keys.size()+values.size();}
};

struct Data {
    int n,d,v;
    std::vector<C32> q,k;
    std::vector<float> value;
    Data(int n_,int d_,int v_,uint64_t seed):n(n_),d(d_),v(v_),q(size_t(n)*d),k(size_t(n)*d),value(size_t(n)*v){Rng rng(seed);for(auto&z:q)z=rng.phase();for(auto&z:k)z=rng.phase();for(auto&x:value)x=rng.normal();}
};

void correctness(const std::string& path){
    std::ofstream f(path); f<<"check,value\n"<<std::setprecision(10);
    // Native complex and explicit paired-real implementations of the same
    // multi-mode recurrent operator must agree throughout a stream.
    int d=7,v=5,r=3,n=64;Rng rng(1);std::vector<C32> q(d),k(d),yc(v),yr(v);std::vector<float> val(v);
    ComplexMemory cm(d,v,r,true); RealPairPhaseMemory rp(d,v,r,true);
    float pair_error=0;
    for(int t=0;t<n;++t){
        for(auto&z:q)z=cscale(rng.phase(),0.1f+2.0f*rng.u(rng.g));
        for(auto&z:k)z=cscale(rng.phase(),0.1f+2.0f*rng.u(rng.g));
        for(auto&x:val)x=rng.normal();
        cm.write(k.data(),val.data());rp.write(k.data(),val.data());
        cm.read(q.data(),yc.data());rp.read(q.data(),yr.data());
        for(int j=0;j<v;++j){pair_error=std::max(pair_error,std::abs(yc[j].re-yr[j].re));pair_error=std::max(pair_error,std::abs(yc[j].im-yr[j].im));}
    }
    f<<"complex_vs_real_pair_stream_max_abs,"<<pair_error<<"\n";
    // Positive rescaling invariance.
    ComplexMemory p1(d,v,1,true),p2(d,v,1,true);std::fill(p1.decay.begin(),p1.decay.end(),C32{1,0});std::fill(p2.decay.begin(),p2.decay.end(),C32{1,0});p1.weight[0]=p2.weight[0]={1.0f/d,0};std::vector<C32> qs=q,ks=k;for(int i=0;i<d;++i){qs[i]=cscale(qs[i],0.2f+i);ks[i]=cscale(ks[i],2.0f+0.3f*i);}p1.write(k.data(),val.data());p2.write(ks.data(),val.data());std::vector<C32>a(v),b(v);p1.read(q.data(),a.data());p2.read(qs.data(),b.data());float scale_error=0;for(int j=0;j<v;++j){scale_error=std::max(scale_error,std::abs(a[j].re-b[j].re));scale_error=std::max(scale_error,std::abs(a[j].im-b[j].im));}f<<"phase_scale_invariance_max_abs,"<<scale_error<<"\n";
    // Latest overwrite.
    Hybrid h(16,8,1,8);std::fill(h.global.decay.begin(),h.global.decay.end(),C32{1,0});h.global.weight[0]={1.0f/16,0};std::vector<C32> hk(16);for(auto&z:hk)z=rng.phase();for(int c=0;c<20;++c){std::vector<float>x(8);x[c%8]=1;h.write(hk.data(),x.data());}std::vector<C32>ho(8);h.read(hk.data(),ho.data());int best=0;for(int j=1;j<8;++j)if(ho[j].re>ho[best].re)best=j;f<<"hybrid_latest_class,"<<best<<"\n";h.read_hard(hk.data(),ho.data());int best_hard=0;for(int j=1;j<8;++j)if(ho[j].re>ho[best_hard].re)best_hard=j;f<<"hybrid_hard_latest_class,"<<best_hard<<"\n";
    if(pair_error>3e-5f||scale_error>3e-5f||best!=3||best_hard!=3)throw std::runtime_error("correctness failed");
}

void benchmark(const std::string& path){
    std::ofstream f(path);f<<"model,n,complex_key_width,value_width,modes,local_window,median_us,ns_per_token,tokens_per_second,recurrent_scalars\n"<<std::setprecision(10);
    const int d=16,v=64,r=4,w=64;
    for(int n:{128,256,512,1024,2048,4096,8192}){
        Data data(n,d,v,99+n);std::vector<float> rk(size_t(n)*2*d),rqr(size_t(n)*2*d),rqi(size_t(n)*2*d);for(int t=0;t<n;++t)for(int i=0;i<d;++i){C32 kk=data.k[size_t(t)*d+i],qq=data.q[size_t(t)*d+i];rk[(size_t(t)*2*d)+2*i]=kk.re;rk[(size_t(t)*2*d)+2*i+1]=kk.im;rqr[(size_t(t)*2*d)+2*i]=qq.re;rqr[(size_t(t)*2*d)+2*i+1]=qq.im;rqi[(size_t(t)*2*d)+2*i]=qq.im;rqi[(size_t(t)*2*d)+2*i+1]=-qq.re;}
        std::vector<C32> out(v);
        RealMemory real(2*d,v,r);RealPairPhaseMemory pair(d,v,r,true);ComplexMemory raw(d,v,r,false),phase(d,v,r,true);Hybrid hybrid(d,v,r,w),hybrid_hard(d,v,r,w);
        auto run_real=[&]{real.reset();double s=0;for(int t=0;t<n;++t){real.write(&rk[size_t(t)*2*d],&data.value[size_t(t)*v]);real.read(&rqr[size_t(t)*2*d],&rqi[size_t(t)*2*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        auto run_pair=[&]{pair.reset();double s=0;for(int t=0;t<n;++t){pair.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);pair.read(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        auto run_raw=[&]{raw.reset();double s=0;for(int t=0;t<n;++t){raw.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);raw.read(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        auto run_phase=[&]{phase.reset();double s=0;for(int t=0;t<n;++t){phase.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);phase.read(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        auto run_hybrid=[&]{hybrid.reset();double s=0;for(int t=0;t<n;++t){hybrid.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);hybrid.read(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        auto run_hybrid_hard=[&]{hybrid_hard.reset();double s=0;for(int t=0;t<n;++t){hybrid_hard.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);hybrid_hard.read_hard(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        struct Case{const char*name;size_t scalars;int win;double us;};std::vector<Case> cases;
        cases.push_back({"real_linear",real.scalars(),0,median_us(run_real)});cases.push_back({"real_pair_phase",pair.scalars(),0,median_us(run_pair)});cases.push_back({"complex_raw",raw.scalars(),0,median_us(run_raw)});cases.push_back({"amp_phase",phase.scalars(),0,median_us(run_phase)});cases.push_back({"phase_local",hybrid.scalars(),w,median_us(run_hybrid)});cases.push_back({"phase_local_hard",hybrid_hard.scalars(),w,median_us(run_hybrid_hard)});
        for(auto&c:cases){double ns=c.us*1000/n;f<<c.name<<','<<n<<','<<d<<','<<v<<','<<r<<','<<c.win<<','<<c.us<<','<<ns<<','<<1e9/ns<<','<<c.scalars<<"\n";}
    }
}


void benchmark_local_windows(const std::string& path){
    std::ofstream f(path);f<<"model,n,complex_key_width,value_width,modes,local_window,median_us,ns_per_token,tokens_per_second,recurrent_scalars\n"<<std::setprecision(10);
    const int n=2048,d=16,v=64,r=4;Data data(n,d,v,881);
    std::vector<C32> out(v);
    for(int w:{4,8,16,32,64,128}){
        Hybrid soft(d,v,r,w),hard(d,v,r,w);
        auto run_soft=[&]{soft.reset();double s=0;for(int t=0;t<n;++t){soft.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);soft.read(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        auto run_hard=[&]{hard.reset();double s=0;for(int t=0;t<n;++t){hard.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);hard.read_hard(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        double us=median_us(run_soft);double ns=us*1000/n;
        f<<"phase_local,"<<n<<','<<d<<','<<v<<','<<r<<','<<w<<','<<us<<','<<ns<<','<<1e9/ns<<','<<soft.scalars()<<"\n";
        us=median_us(run_hard);ns=us*1000/n;
        f<<"phase_local_hard,"<<n<<','<<d<<','<<v<<','<<r<<','<<w<<','<<us<<','<<ns<<','<<1e9/ns<<','<<hard.scalars()<<"\n";
    }
}

void benchmark_widths(const std::string& path){
    std::ofstream f(path);f<<"model,n,complex_key_width,value_width,modes,median_us,ns_per_token,tokens_per_second,recurrent_scalars\n"<<std::setprecision(10);
    const int n=2048,v=64,r=4;
    for(int d:{4,8,16,32,64}){
        Data data(n,d,v,1771+d);std::vector<C32> out(v);
        std::vector<float> rk(size_t(n)*2*d),rqr(size_t(n)*2*d),rqi(size_t(n)*2*d);
        for(int t=0;t<n;++t)for(int i=0;i<d;++i){C32 kk=data.k[size_t(t)*d+i],qq=data.q[size_t(t)*d+i];rk[(size_t(t)*2*d)+2*i]=kk.re;rk[(size_t(t)*2*d)+2*i+1]=kk.im;rqr[(size_t(t)*2*d)+2*i]=qq.re;rqr[(size_t(t)*2*d)+2*i+1]=qq.im;rqi[(size_t(t)*2*d)+2*i]=qq.im;rqi[(size_t(t)*2*d)+2*i+1]=-qq.re;}
        RealMemory real(2*d,v,r);RealPairPhaseMemory pair(d,v,r,true);ComplexMemory phase(d,v,r,true);
        auto rr=[&]{real.reset();double s=0;for(int t=0;t<n;++t){real.write(&rk[size_t(t)*2*d],&data.value[size_t(t)*v]);real.read(&rqr[size_t(t)*2*d],&rqi[size_t(t)*2*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        auto rpair=[&]{pair.reset();double s=0;for(int t=0;t<n;++t){pair.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);pair.read(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        auto rp=[&]{phase.reset();double s=0;for(int t=0;t<n;++t){phase.write(&data.k[size_t(t)*d],&data.value[size_t(t)*v]);phase.read(&data.q[size_t(t)*d],out.data());s+=out[t%v].re;}g_sink+=s;};
        double ur=median_us(rr),upr=median_us(rpair),up=median_us(rp);double nr=ur*1000/n,npr=upr*1000/n,np=up*1000/n;
        f<<"real_linear,"<<n<<','<<d<<','<<v<<','<<r<<','<<ur<<','<<nr<<','<<1e9/nr<<','<<real.scalars()<<"\n";
        f<<"real_pair_phase,"<<n<<','<<d<<','<<v<<','<<r<<','<<upr<<','<<npr<<','<<1e9/npr<<','<<pair.scalars()<<"\n";
        f<<"amp_phase,"<<n<<','<<d<<','<<v<<','<<r<<','<<up<<','<<np<<','<<1e9/np<<','<<phase.scalars()<<"\n";
    }
}

int main(int argc,char**argv){std::string dir=argc>1?argv[1]:".";correctness(dir+"/phase_memory_correctness.csv");benchmark(dir+"/phase_memory_timing.csv");benchmark_local_windows(dir+"/phase_memory_local_windows.csv");benchmark_widths(dir+"/phase_memory_widths.csv");std::cerr<<"sink="<<g_sink<<"\n";}
