// tests/models/qwen4exp/kernels/krater_moe_parity.cpp
// Parity + cold-weight bench for krater_moe (shared + routed NVFP4 experts in 2 launches) vs the 5-launch sequence it
// replaces (shared_expert_multi, native_expert_grouped, native_moe_combine_multi).  Synthetic weights, no model file.
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"

#include <basalt/gpu/runtime.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "GPU error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template<typename T> static T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template<typename T> static T* up(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    return p;
}
static std::vector<float> down(const float* p, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost), "down");
    return v;
}

static int g_bad = 0;
static void cmp(const char* what, int T, const std::vector<float>& a, const std::vector<float>& b) {
    size_t diff = 0;
    double mx = 0, ref = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) ++diff;
        mx = std::max(mx, std::fabs((double) a[i] - b[i]));
        ref = std::max(ref, std::fabs((double) a[i]));
    }
    const double tol = 1e-6 * std::max(1.0, ref);
    const bool fail = !std::isfinite(mx) || mx > tol;
    if (fail) ++g_bad;
    std::printf("T %d %-7s %8zu of %8zu differ, max |d| %.3g of max |v| %.3g%s\n",
                T, what, diff, a.size(), mx, ref, fail ? "  FAIL" : (diff ? "  (<=1e-6 ULP)" : ""));
}

int main(int argc, char** argv) {
    const bool bench = argc > 1 && !std::strcmp(argv[1], "bench");
    constexpr int N = 2048, F = 512, K = 8;
    const int E = bench ? 640 : 40;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const k::NativeExpertLayout L = k::native_expert_layout(40, 40, N, F);
    std::vector<uint8_t*> blob;
    std::vector<uint8_t> b(L.bytes);
    for (int e = 0; e < E; ++e) {
        if (bench && e > 0) { blob.push_back(up(b)); continue; }
        for (auto& x : b) x = (uint8_t) byte(rng);
        const size_t tail = L.bytes - 16;
        for (size_t o = 0; o + 36 <= tail; o += 36)
            for (int j = 0; j < 4; ++j) {
                const int m = (byte(rng) + j + (int) (o / 36)) % 12;
                // Cover normal exponents, subnormals (0x01, 0x07), zero (0x00), and NaN/special (0x7F, 0xFF).
                if (m == 0) b[o + j] = 0x00;
                else if (m == 1) b[o + j] = 0x01;
                else if (m == 2) b[o + j] = 0x07;
                else if (m == 3) b[o + j] = 0x7F;
                else if (m == 4) b[o + j] = 0xFF;
                else b[o + j] = (uint8_t) (((1 + byte(rng) % 4) << 3) | (byte(rng) & 7));
            }
        const float t[4] = {0.02f, 0.02f, 0.5f, 0.0f};
        std::memcpy(&b[tail], t, 16);
        blob.push_back(up(b));
    }
    auto i8 = [&](int rows, int n, float s) {
        std::vector<uint8_t> w((size_t) rows * n + rows * 4);
        for (int i = 0; i < rows * n; ++i) w[i] = (uint8_t) (int8_t) (byte(rng) - 128);
        for (int r = 0; r < rows; ++r) {
            const float v = s * (1.0f + 0.3f * nd(rng));
            std::memcpy(&w[(size_t) rows * n + 4 * r], &v, 4);
        }
        return up(w);
    };
    k::NativeSharedWeights sw;
    sw.gate_type = sw.up_type = sw.down_type = k::kNativeI8Row;
    sw.gate_data = i8(F, N, 0.0004f);
    sw.up_data = i8(F, N, 0.0004f);
    sw.down_data = i8(N, F, 0.001f);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");

    if (bench) {
        std::printf("expert %zu bytes\n", (size_t) L.bytes);
        for (int T = 1; T <= 8; ++T)
            for (const int G : {8, 16, 24, 40}) {
                if (G > T * K || (T > 1 && G < 16)) continue;
                constexpr int SETS = 16;
                const int cap = T * K;
                std::vector<unsigned long long*> dp(SETS);
                for (int i = 0; i < SETS; ++i) {
                    std::vector<unsigned long long> ptr;
                    for (int g = 0; g < G; ++g) ptr.push_back((unsigned long long) blob[(i * G + g) % E]);
                    dp[i] = up(ptr);
                }
                std::vector<int32_t> start{0}, dst, tok, ng{G};
                for (int g = 0; g < G; ++g) {
                    for (int d = g; d < cap; d += G) { dst.push_back(d); tok.push_back(d / K); }
                    start.push_back((int32_t) dst.size());
                }
                auto *ds = up(start), *dd = up(dst), *dt = up(tok), *dn = up(ng);
                std::vector<float> x((size_t) T * N, 0.5f), w(cap, 0.1f), gg(T, 0.f);
                float *dx = up(x), *dw = up(w), *dg = up(gg);
                void* xq = dalloc<uint8_t>((size_t) T * (N / 32) * 36);
                k::native_quantize_q8_1(dx, xq, N, T, s);
                void* scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap, F));
                k::KraterShared ks;
                ks.w_gate = sw.gate_data; ks.w_up = sw.up_data; ks.w_down = sw.down_data;
                ks.gate = dalloc<float>((size_t) T * F); ks.up = dalloc<float>((size_t) T * F); ks.g = dg;
                ks.hq = dalloc<uint8_t>((size_t) T * (F / 32) * 36);
                ks.out = dalloc<float>((size_t) T * N);
                ks.weights = dw;
                ks.sum = dalloc<float>((size_t) T * N);
                ks.n_tok = T; ks.n_embd = N; ks.n_ff = F; ks.k = K;
                float* parts = dalloc<float>((size_t) cap * N);
                sw.q8_1 = xq; sw.x_q8_ready = true;

                std::vector<double> v_old, v_kr;
                for (int r = 0; r < 6; ++r) {
                    ck(cudaStreamSynchronize(s), "sync");
                    const auto a0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 120; ++i) {
                        k::shared_expert_multi(T, dx, sw, nullptr, ks.gate, ks.up, dg, ks.out, N, F, s);
                        k::native_expert_grouped(L, dp[i % SETS], ds, dn, dd, dt, cap, cap, xq, scr, parts, s);
                        k::native_moe_combine_multi(parts, dw, ks.out, ks.sum, N, K, T, s);
                    }
                    ck(cudaStreamSynchronize(s), "sync");
                    if (r) v_old.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a0).count() / 120);

                    const auto a1 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 120; ++i)
                        k::krater_moe(L, ks, dp[i % SETS], ds, dn, dd, dt, cap, cap, xq, scr, parts, s);
                    ck(cudaStreamSynchronize(s), "sync");
                    if (r) v_kr.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a1).count() / 120);
                }
                std::sort(v_old.begin(), v_old.end());
                std::sort(v_kr.begin(), v_kr.end());
                const double mb = (double) G * L.bytes + 3.0 * N * F;
                std::printf("T %d G %2d | old %6.1f us (%3.0f GB/s) | krater %6.1f us (%3.0f GB/s) | %.2fx\n",
                            T, G, v_old[2], mb / v_old[2] / 1e3, v_kr[2], mb / v_kr[2] / 1e3, v_old[2] / v_kr[2]);
            }
        return 0;
    }

    for (int T = 1; T <= 8; ++T)
        for (int rep = 0; rep < 3; ++rep) {
            const int cap = T * K;
            std::vector<float> x((size_t) T * N), w(cap), g(T);
            for (auto& v : x) v = nd(rng);
            for (auto& v : w) v = std::fabs(nd(rng)) * 0.2f;
            for (auto& v : g) v = nd(rng);
            const int pool = rep == 0 ? E : rep == 1 ? 14 : K;
            std::vector<std::vector<int>> by(E);
            for (int t = 0; t < T; ++t) {
                std::vector<int> p(pool);
                for (int i = 0; i < pool; ++i) p[i] = i;
                std::shuffle(p.begin(), p.end(), rng);
                for (int i = 0; i < K; ++i) by[p[i]].push_back(t * K + i);
            }
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start{0}, dst, tok;
            for (int e = 0; e < E; ++e) if (!by[e].empty()) {
                ptr.push_back((unsigned long long) blob[e]);
                for (int d : by[e]) { dst.push_back(d); tok.push_back(d / K); }
                start.push_back((int32_t) dst.size());
            }
            std::vector<int32_t> ng{(int32_t) ptr.size()};
            auto *dp = up(ptr);
            auto *ds = up(start), *dd = up(dst), *dt = up(tok), *dn = up(ng);
            float *dx = up(x), *dw = up(w), *dg = up(g);
            void* xq = dalloc<uint8_t>((size_t) T * (N / 32) * 36);
            k::native_quantize_q8_1(dx, xq, N, T, s);
            void* scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap, F));
            float *gate = dalloc<float>((size_t) T * F), *u = dalloc<float>((size_t) T * F);
            float *sh[2], *parts[2], *sum[2];
            for (int i = 0; i < 2; ++i) {
                sh[i] = dalloc<float>((size_t) T * N);
                parts[i] = dalloc<float>((size_t) cap * N);
                sum[i] = dalloc<float>((size_t) T * N);
            }
            sw.q8_1 = xq; sw.x_q8_ready = true;
            k::shared_expert_multi(T, dx, sw, nullptr, gate, u, dg, sh[0], N, F, s);
            const auto g0 = (ck(cudaStreamSynchronize(s), "sync"), down(gate, (size_t) T * F));

            // 1-entry-per-group reference fixes rounding independent of group size.
            std::vector<unsigned long long> ptr1;
            std::vector<int32_t> start1{0};
            for (int gg = 0; gg < ng[0]; ++gg)
                for (int e = start[gg]; e < start[gg + 1]; ++e) { ptr1.push_back(ptr[gg]); start1.push_back(e + 1); }
            auto *dp1 = up(ptr1);
            auto *ds1 = up(start1), *dn1 = up(std::vector<int32_t>{(int32_t) ptr1.size()});
            k::native_expert_grouped(L, dp1, ds1, dn1, dd, dt, cap, cap, xq, scr, parts[0], s);
            k::native_moe_combine_multi(parts[0], dw, sh[0], sum[0], N, K, T, s);

            k::KraterShared ks;
            ks.w_gate = sw.gate_data; ks.w_up = sw.up_data; ks.w_down = sw.down_data;
            ks.gate = gate; ks.up = u; ks.g = dg;
            ks.hq = dalloc<uint8_t>((size_t) T * (F / 32) * 36);
            ks.out = sh[1]; ks.weights = dw; ks.sum = sum[1];
            ks.n_tok = T; ks.n_embd = N; ks.n_ff = F; ks.k = K;
            if (!k::krater_moe_ok(L, ks, cap)) { std::printf("krater_moe_ok: no\n"); return 1; }
            for (int i = 0; i < 3; ++i)
                k::krater_moe(L, ks, dp, ds, dn, dd, dt, cap, cap, xq, scr, parts[1], s);
            ck(cudaStreamSynchronize(s), "sync");
            std::printf("groups %d  ", ng[0]);
            cmp("gate", T, g0, down(gate, (size_t) T * F));
            cmp("shared", T, down(sh[0], (size_t) T * N), down(sh[1], (size_t) T * N));
            cmp("parts", T, down(parts[0], (size_t) cap * N), down(parts[1], (size_t) cap * N));
            cmp("sum", T, down(sum[0], (size_t) T * N), down(sum[1], (size_t) T * N));

            // Also verify sum == nullptr (partial-residency / hit-only mode used when some experts live on CPU).
            ks.sum = nullptr;
            ck(cudaMemsetAsync(sh[1], 0, (size_t) T * N * 4, s), "zero sh");
            ck(cudaMemsetAsync(parts[1], 0, (size_t) cap * N * 4, s), "zero parts");
            k::krater_moe(L, ks, dp, ds, dn, dd, dt, cap, cap, xq, scr, parts[1], s);
            ck(cudaStreamSynchronize(s), "sync");
            cmp("sh_noS", T, down(sh[0], (size_t) T * N), down(sh[1], (size_t) T * N));
            cmp("pt_noS", T, down(parts[0], (size_t) cap * N), down(parts[1], (size_t) cap * N));

            for (void* p : {(void*) dp, (void*) dp1, (void*) ds, (void*) ds1, (void*) dd, (void*) dt, (void*) dn, (void*) dn1,
                            (void*) dx, (void*) dw, (void*) dg, xq, scr, (void*) gate, (void*) u, ks.hq,
                            (void*) sh[0], (void*) sh[1], (void*) parts[0], (void*) parts[1], (void*) sum[0], (void*) sum[1]})
                cudaFree(p);
        }

    // Edge case: ng == 0 (all routed experts on CPU — shared expert must still finish cleanly).
    {
        const int T = 2, cap = T * K;
        std::vector<float> x((size_t) T * N), g(T);
        for (auto& v : x) v = nd(rng);
        for (auto& v : g) v = nd(rng);
        float *dx = up(x), *dg = up(g);
        void* xq = dalloc<uint8_t>((size_t) T * (N / 32) * 36);
        k::native_quantize_q8_1(dx, xq, N, T, s);
        void* scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap, F));
        float *gate = dalloc<float>((size_t) T * F), *u = dalloc<float>((size_t) T * F);
        float *sh0 = dalloc<float>((size_t) T * N), *sh1 = dalloc<float>((size_t) T * N);
        float* parts = dalloc<float>((size_t) cap * N);
        auto *dp = dalloc<unsigned long long>(1);
        auto *ds = dalloc<int32_t>(2), *dd = dalloc<int32_t>(cap), *dt = dalloc<int32_t>(cap);
        auto *dn = up(std::vector<int32_t>{0});
        sw.q8_1 = xq; sw.x_q8_ready = true;
        k::shared_expert_multi(T, dx, sw, nullptr, gate, u, dg, sh0, N, F, s);
        k::KraterShared ks;
        ks.w_gate = sw.gate_data; ks.w_up = sw.up_data; ks.w_down = sw.down_data;
        ks.gate = gate; ks.up = u; ks.g = dg;
        ks.hq = dalloc<uint8_t>((size_t) T * (F / 32) * 36);
        ks.out = sh1; ks.weights = nullptr; ks.sum = nullptr;
        ks.n_tok = T; ks.n_embd = N; ks.n_ff = F; ks.k = K;
        k::krater_moe(L, ks, dp, ds, dn, dd, dt, cap, cap, xq, scr, parts, s);
        ck(cudaStreamSynchronize(s), "sync ng0");
        cmp("sh_ng0", T, down(sh0, (size_t) T * N), down(sh1, (size_t) T * N));
        for (void* p : {(void*) dx, (void*) dg, xq, scr, (void*) gate, (void*) u, ks.hq, (void*) sh0, (void*) sh1,
                        (void*) parts, (void*) dp, (void*) ds, (void*) dd, (void*) dt, (void*) dn})
            cudaFree(p);
    }

    std::printf(g_bad ? "%d comparisons differ\n" : "PASS\n", g_bad);
    return g_bad ? 1 : 0;
}
