// src/models/museglimmer/kernels/stq_dense_ws.cu - weight-stationary dense STQ-Trellis (PAIR1) decode kernels for
// T = 9..64: unified 4-warp 32-row band-pair all-register kernels (ws16 for T = 9..16 at 4 blk/SM, ws32 for
// T = 17..32 with grid.y = 1 and T = 33..64 with grid.y = 2 at 4 blk/SM). Every variant executes the exact same 4
// K-block partition, mma.m16n8k16 order, FP16 block accumulation, FP32 fold order, and warp reduction order as
// stq_dense.cu (T = 1..8), guaranteeing 32-bit row identity across T = 1..64.
#include "stq_dense_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {
namespace {

namespace bk = basalt::kernels;

// The decode policies of stq_dense.cu's twin kernels here: the dynamic policy resolves the rate and decode
// parameters per matrix (m = 0: w0, m = 1: w1) of a dual launch, the static one ignores m.
template<int N>
struct StaticWsPolicy {
#if defined(BASALT_HIP_GFX12)
    using LW = StaticPairWin<N, false>;
#else
    using LW = StaticPairWin<N>;
#endif
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&, int) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynWsPolicy {
#if defined(BASALT_HIP_GFX12)
    using LW = DynPairWin<KIND, false>;
#else
    using LW = DynPairWin<KIND>;
#endif
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a, int m) { return m == 0 ? a.n : a.n1; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, af);
    }
};

// ---- WS16 (T = 9..16) / WS32 (T = 17..64 via grid.y = 1 or 2): unified 4-warp 32-row band-pair kernel ---------------
// Each warp owns one K-slice (b0..b1) and G_MAX * 8 tokens starting at tok0 = blockIdx.y * T_MAX, decoding every weight
// tile once with no cross-warp barriers inside the K-loop (ws16: 4 blk/SM, 8 KiB SMEM; ws32: 4 blk/SM, 16 KiB SMEM).

template<int T_MAX>
union Ws4Smem {
    uint32_t wsmem[kDecodeWarps][2][256];    // 8 KiB (live during the K-loop)
    float part[2][kDecodeWarps][T_MAX][16];  // 8 KiB (ws16) or 16 KiB (ws32), live after the K-loop
};

template<int G_MAX, int T_MAX, bool AHEAD, class Policy>
__device__ __forceinline__ void ws4_stage(const DenseRowsArgs& a, unsigned bx, unsigned by, int warp, int lane,
                                          Ws4Smem<T_MAX>& sm
#if defined(BASALT_HIP_GFX12)
                                          , uint32_t (*apack)[2][32][4]
#endif
                                          ) {
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int tok0 = (G_MAX == 2) ? 0 : (int) by * T_MAX;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) sm.wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
#if defined(BASALT_HIP_GFX12)
    constexpr int NG = G_MAX / 2;
    bk::pdl_wait();
    const int l_r = lane & 15, l_h = lane >> 4;
    const int kt_stride = a.T * 2;  // uint4 units (16 halfs = 2 uint4s per token)
    const uint4* __restrict__ hi_m = (const uint4*) a.hi + (size_t) m * (size_t) kt_n * (size_t) kt_stride + l_h;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;
    int t_off[NG], t_tok[NG];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        t_tok[g] = min(tok0 + 16 * g + l_r, a.T - 1);
        t_off[g] = 2 * t_tok[g];
    }

    float rh0[NG][8] = {};
    float rh1[NG][8] = {};

    auto load_half_regs = [&](int hidx, uint4& p0, uint4& p1) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        if (lane < n) p0 = src4[lane];
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) p1 = src4[lane + 32];
        }
    };
    auto store_half_smem = [&](int stage, const uint4& p0, const uint4& p1) {
        uint4* dst4 = (uint4*) sm.wsmem[warp][stage];
        if (lane < n) dst4[lane] = p0;
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) dst4[lane + 32] = p1;
        }
    };

    if (b0 < b1) {
        uint4 p0{}, p1{};
        load_half_regs(2 * b0, p0, p1);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            basalt::gpu::wmma_v8f32 dh0[NG];
            basalt::gpu::wmma_v8f32 dh1[NG];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                dh0[g] = {0, 0, 0, 0, 0, 0, 0, 0};
                dh1[g] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                store_half_smem(stage, p0, p1);
                const bool has_next = (half == 0) || (b + 1 < b1);
                uint4 np0{}, np1{};
                if (has_next) load_half_regs(2 * b + half + 1, np0, np1);
                const uint32_t* cur = sm.wsmem[warp][stage];
                const uint4* xh_i = hi_m + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
                uint4 hvb[4][NG];
                if constexpr (AHEAD) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int g = 0; g < NG; ++g) hvb[i][g] = __ldg(xh_i + (size_t) i * (size_t) kt_stride + t_off[g]);
                    }
                }
                constexpr int kUnroll = AHEAD ? 4 : 1;
#pragma unroll kUnroll
                for (int i = 0; i < 4; ++i) {
                    uint4 hv[NG];
#pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if constexpr (AHEAD) hv[g] = hvb[i][g];
                        else hv[g] = __ldg(xh_i + t_off[g]);
                    }
                    xh_i += kt_stride;
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], w1[LW::NW], af0[4], af1[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w1[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af0);
                    Policy::frag(lw, w1, pp, af1);
                    basalt::gpu::wmma_v8f16 va0, va1;
                    wmma_pack_a_pair_lds_gfx12(af0, af1, va0, va1, apack[warp], lane);
#pragma unroll
                    for (int g = 0; g < NG; ++g) wmma_accum_gfx12(dh0[g], va0, hv[g]);
#pragma unroll
                    for (int g = 0; g < NG; ++g) wmma_accum_gfx12(dh1[g], va1, hv[g]);
                }
                p0 = np0;
                p1 = np1;
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
#pragma unroll
            for (int g = 0; g < NG; ++g) fold_wmma_gfx12(rh0[g], rh1[g], dh0[g], dh1[g], __ldg(inv_b + t_tok[g]));
        }
    }
    bk::pdl_launch_dependents();
    __syncthreads();
    const int n_tok = min(T_MAX, a.T - tok0);
    const int rbase = l_h * 8;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int lc = 16 * g + l_r;
        if (lc < n_tok) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                sm.part[0][warp][lc][rbase + r] = rh0[g][r];
                sm.part[1][warp][lc][rbase + r] = rh1[g][r];
            }
        }
    }
#else
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int kt_stride = a.T * 4;
    const uint2* __restrict__ hi_m = (const uint2*) a.hi + (size_t) m * (size_t) kt_n * (size_t) kt_stride + tig;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;
    int t_off[G_MAX];
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) t_off[g] = 4 * min(tok0 + 8 * g + gid, a.T - 1);

    float rh0[G_MAX][4] = {};
    float rh1[G_MAX][4] = {};

    if (b0 < b1) {
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[G_MAX][2] = {};
            uint32_t dh1[G_MAX][2] = {};
            uint2 hvb[AHEAD ? 2 : 1][AHEAD ? 4 : 1][G_MAX];
            if constexpr (AHEAD) {
                // One K block's activations read into registers up front (#4543).
                const uint2* xh_b = hi_m + (size_t) (8 * b) * (size_t) kt_stride;
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint2* xh = xh_b + (size_t) (4 * h + i) * (size_t) kt_stride;
#pragma unroll
                        for (int g = 0; g < G_MAX; ++g) hvb[h][i][g] = __ldg(xh + t_off[g]);
                    }
            }
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = sm.wsmem[warp][stage];
                const uint2* xh_i = hi_m + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
                constexpr int kUnroll = AHEAD ? 4 : 1;
#pragma unroll kUnroll
                for (int i = 0; i < 4; ++i) {
                    uint2 hv[G_MAX];
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if constexpr (AHEAD) hv[g] = hvb[half][i][g];
                        else hv[g] = __ldg(xh_i + t_off[g]);
                    }
                    xh_i += kt_stride;
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh0[g], af, hv[g].x, hv[g].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh1[g], af, hv[g].x, hv[g].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                const int c0 = min(tok0 + 8 * g + 2 * tig, a.T - 1);
                const int c1 = min(tok0 + 8 * g + 2 * tig + 1, a.T - 1);
                fold_f16_block(rh0[g], rh1[g], dh0[g], dh1[g], __ldg(inv_b + c0), __ldg(inv_b + c1));
            }
        }
    }
    // Signal dependents only after the K-loop: launching them earlier parks their blocks on SM slots while they wait.
    bk::pdl_launch_dependents();
    __syncthreads();
    const int n_tok = min(T_MAX, a.T - tok0);
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        const int lc0 = 8 * g + 2 * tig, lc1 = lc0 + 1;
        if (lc0 < n_tok) {
            sm.part[0][warp][lc0][gid] = rh0[g][0];
            sm.part[0][warp][lc0][gid + 8] = rh0[g][2];
            sm.part[1][warp][lc0][gid] = rh1[g][0];
            sm.part[1][warp][lc0][gid + 8] = rh1[g][2];
        }
        if (lc1 < n_tok) {
            sm.part[0][warp][lc1][gid] = rh0[g][1];
            sm.part[0][warp][lc1][gid + 8] = rh0[g][3];
            sm.part[1][warp][lc1][gid] = rh1[g][1];
            sm.part[1][warp][lc1][gid + 8] = rh1[g][3];
        }
    }
#endif
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * n_tok; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = sm.part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += sm.part[s2][w][c][o16];
        om[(size_t) (tok0 + c) * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 4) stq_dense_ws16_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws4Smem<16> sm;
#if defined(BASALT_HIP_GFX12)
    alignas(16) __shared__ uint32_t apack[kDecodeWarps][2][32][4];
    ws4_stage<2, 16, true, Policy>(a, blockIdx.x, 0u, threadIdx.x >> 5, threadIdx.x & 31, sm, apack);
#else
    ws4_stage<2, 16, true, Policy>(a, blockIdx.x, 0u, threadIdx.x >> 5, threadIdx.x & 31, sm);
#endif
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 4) stq_dense_ws32_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws4Smem<32> sm;
#if defined(BASALT_HIP_GFX12)
    alignas(16) __shared__ uint32_t apack[kDecodeWarps][2][32][4];
    ws4_stage<4, 32, false, Policy>(a, blockIdx.x, blockIdx.y, threadIdx.x >> 5, threadIdx.x & 31, sm, apack);
#else
    ws4_stage<4, 32, false, Policy>(a, blockIdx.x, blockIdx.y, threadIdx.x >> 5, threadIdx.x & 31, sm);
#endif
}

template<class Kernel>
void launch_ws_grid(Kernel kernel, dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, const DenseRowsArgs& a) {
    // Same Blackwell sub-wave PDL load-imbalance guard as stq_dense.cu (launch_t8_grid): grids smaller than 1 full
    // wave (sm_count * blk_per_sm) launch plain so all SMs receive an even share of blocks.
    const unsigned wave = (unsigned) current_device_sm_count() * (unsigned) blk_per_sm;
    if (grd.x * grd.y < wave) {
        (void) bk::pdl_consume_plain();
        kernel<<<grd, blk, 0, st>>>(a);
    } else {
        bk::launch_pdl(kernel, grd, blk, 0, st, a);
    }
}

struct LaunchWs16 {
    template<class Policy>
    static void run(dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, const DenseRowsArgs& a) {
        launch_ws_grid(stq_dense_ws16_kernel<Policy>, grd, blk, blk_per_sm, st, a);
    }
};
struct LaunchWs32 {
    template<class Policy>
    static void run(dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, const DenseRowsArgs& a) {
        launch_ws_grid(stq_dense_ws32_kernel<Policy>, grd, blk, blk_per_sm, st, a);
    }
};

template<class Launcher>
void dispatch_ws(const DenseRowsArgs& a, dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st) {
    if (a.n_mat == 2 && a.n != a.n1) {
        // Mixed-rate dual: stq_dense_swiglu / stq_dense_mlp keep both rates within one Dyn bucket.
        if (a.n <= 42 && a.n1 <= 42) Launcher::template run<DynWsPolicy<1>>(grd, blk, blk_per_sm, st, a);
        else Launcher::template run<DynWsPolicy<2>>(grd, blk, blk_per_sm, st, a);
    } else {
        // Static rates: cover STQ 2.50bpw/3.00bpw/3.50bpw hot rates (32..64); every other rate runs dynamic.
        switch (a.n) {
            case 32: Launcher::template run<StaticWsPolicy<32>>(grd, blk, blk_per_sm, st, a); break;
            case 34: Launcher::template run<StaticWsPolicy<34>>(grd, blk, blk_per_sm, st, a); break;
            case 36: Launcher::template run<StaticWsPolicy<36>>(grd, blk, blk_per_sm, st, a); break;
            case 38: Launcher::template run<StaticWsPolicy<38>>(grd, blk, blk_per_sm, st, a); break;
            case 40: Launcher::template run<StaticWsPolicy<40>>(grd, blk, blk_per_sm, st, a); break;
            case 42: Launcher::template run<StaticWsPolicy<42>>(grd, blk, blk_per_sm, st, a); break;
            case 44: Launcher::template run<StaticWsPolicy<44>>(grd, blk, blk_per_sm, st, a); break;
            case 46: Launcher::template run<StaticWsPolicy<46>>(grd, blk, blk_per_sm, st, a); break;
            case 48: Launcher::template run<StaticWsPolicy<48>>(grd, blk, blk_per_sm, st, a); break;
            case 50: Launcher::template run<StaticWsPolicy<50>>(grd, blk, blk_per_sm, st, a); break;
            case 52: Launcher::template run<StaticWsPolicy<52>>(grd, blk, blk_per_sm, st, a); break;
            case 54: Launcher::template run<StaticWsPolicy<54>>(grd, blk, blk_per_sm, st, a); break;
            case 56: Launcher::template run<StaticWsPolicy<56>>(grd, blk, blk_per_sm, st, a); break;
            case 58: Launcher::template run<StaticWsPolicy<58>>(grd, blk, blk_per_sm, st, a); break;
            case 60: Launcher::template run<StaticWsPolicy<60>>(grd, blk, blk_per_sm, st, a); break;
            case 62: Launcher::template run<StaticWsPolicy<62>>(grd, blk, blk_per_sm, st, a); break;
            case 64: Launcher::template run<StaticWsPolicy<64>>(grd, blk, blk_per_sm, st, a); break;
            default:
                if (a.n <= 42) Launcher::template run<DynWsPolicy<1>>(grd, blk, blk_per_sm, st, a);
                else Launcher::template run<DynWsPolicy<2>>(grd, blk, blk_per_sm, st, a);
                break;
        }
    }
}

}  // namespace

void launch_dense_ws(const DenseRowsArgs& a, cudaStream_t st) {
    const unsigned gx = (unsigned) (a.n_mat * (a.rows / 32));
    const dim3 blk(32 * kDecodeWarps);
    if (a.T <= 16) {
        dispatch_ws<LaunchWs16>(a, dim3(gx, 1u), blk, 4, st);
    } else {
        const unsigned gy = a.T <= 32 ? 1u : 2u;
        dispatch_ws<LaunchWs32>(a, dim3(gx, gy), blk, 4, st);
    }
}

}  // namespace basalt::models::museglimmer::stq_detail
