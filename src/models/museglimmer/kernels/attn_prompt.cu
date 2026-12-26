// src/models/museglimmer/kernels/attn_prompt.cu - a prompt chunk's attention on the fp16 tensor cores, flash style, the
// warps specialized: a producer stages each tile of keys and values with tensor copies (cp.async.bulk.tensor, a tile's
// rows in a few copies) into a ring of stages, an mbarrier a stage full and one a stage free, and 7 consumer warps compute
// without a block barrier a tile. A block takes the query heads of one key/value head over a run of positions: its rows
// are (head, position) pairs, head-major, 16 a warp. The keys of tile t + 1 are scored while tile t's softmax and values
// run. An int8 or E4M3 cache's raw rows come into a ring of their own and a helper warp converts them to fp16 tiles.
// The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values through
// ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT). The softmax is online, in fp32,
// base 2 (the hardware's ex2); a row's output is multiplied by sigmoid of its gate as it is stored.
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"

#if !defined(__HIPCC__)
#include <cuda.h>
#endif
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
constexpr int HD = kHeadDim;
constexpr float kLog2e = 1.4426950408889634f;

#if !defined(__HIPCC__)
__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
#if defined(__HIPCC__)
struct alignas(64) MapArg {
    unsigned long long w[16];
};

// Native dual-transpose FlashAttention-2 prompt kernel for HIP (RDNA4/RDNA3 WMMA, RDNA2 fdot2).
// S^T = K * Q^T (M=16 keys, N=16 query rows, K=16 dims), O^T = V^T * P^T (M=16 dims, N=16 query rows, K=16 keys).
// Each warp owns 16 (head, pos) rows with lane & 15 = query row, so softmax needs only one xor-16 shuffle.
constexpr int kHipWarps = 4;
constexpr int kHipThreads = kHipWarps * 32;
constexpr int kHipKeys = 32;
constexpr int kHipSub = kHipKeys / 16;
constexpr int kHipKLd = HD + 8;       // 136 halves, 16B-aligned
constexpr int kHipVLd = kHipKeys + 8; // 40 halves, 16B-aligned
constexpr size_t kHipSmemBytes = (size_t) (kHipKeys * kHipKLd + HD * kHipVLd) * 2; // 18,944 B

__device__ __forceinline__ float hip_exp2(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

struct PromptArgsHip {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    int big, split, small, cells;
};

template <int KF, int WARPS = kHipWarps, int MIN_BLK = 3>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK) attn_prompt_hip_kernel(const PromptArgsHip a, int rows) {
    constexpr int kThreads = WARPS * 32;
    using v8f32 = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
    using vf16 = _Float16 __attribute__((ext_vector_type(8)));
#else
    using vf16 = _Float16 __attribute__((ext_vector_type(16)));
#endif
    constexpr int KS = HD / 16;
    extern __shared__ __align__(16) uint8_t sm[];
    __half* Kt = reinterpret_cast<__half*>(sm);
    __half* Vt = Kt + kHipKeys * kHipKLd;

    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int l_row = lane & 15, half = lane >> 4;

    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j_blk = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * WARPS / G : a.small;
    const int last = top - 1 - j_blk * per, first = max(0, top - (j_blk + 1) * per);
    const int P = last - first + 1;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kHipKeys, t1 = kmax / kHipKeys;

    const int rr = wp * 16 + l_row;
    const bool rok = rr < P * G;
    const int rrow = rok ? first + rr % P : last;
    const int rhead = h * G + (rok ? rr / P : 0);
    const int rhi = (int) a.pos0 + rrow;
    const int rlo = W > 0 ? max(0, rhi - W + 1) : 0;

    // Load Q into WMMA B-fragments once per block.
    vf16 qf[KS];
    const float* q_row = a.q + ((size_t) rrow * sh.n_head + rhead) * HD;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#if defined(__gfx1200__) || defined(__gfx1201__)
        const float* qp = q_row + ks * 16 + half * 8;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
        __half2 qh[4] = {__floats2half2_rn(q0.x, q0.y), __floats2half2_rn(q0.z, q0.w),
                         __floats2half2_rn(q1.x, q1.y), __floats2half2_rn(q1.z, q1.w)};
        __builtin_memcpy(&qf[ks], qh, 16);
#else
        const float* qp = q_row + ks * 16;
        __half2 qh[8];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 4 * u);
            qh[2 * u + 0] = __floats2half2_rn(qv.x, qv.y);
            qh[2 * u + 1] = __floats2half2_rn(qv.z, qv.w);
        }
        __builtin_memcpy(&qf[ks], qh, 32);
#endif
    }

    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kHipKeys - kbase;
        return c >= cap ? c - cap : c;
    };

    const auto decode8 = [&](const uint8_t* base, int64_t stride, int cell, int c, bool ok) -> uint4 {
        if (!ok) return make_uint4(0u, 0u, 0u, 0u);
        const uint8_t* row_ptr = base + (int64_t) cell * stride;
        if constexpr (KF == (int) KvType::F16) {
            return *reinterpret_cast<const uint4*>(row_ptr + (int64_t) h * HD * 2 + 16 * c);
        } else if constexpr (KF == (int) KvType::F8) {
            const uint2 w2 = *reinterpret_cast<const uint2*>(row_ptr + (int64_t) h * HD + 8 * c);
            const unsigned w[2] = {w2.x, w2.y};
            __half2 o2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                o2[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[k >> 1] >> (16 * (k & 1))), __NV_E4M3));
            return *reinterpret_cast<const uint4*>(o2);
        } else if constexpr (KF == (int) KvType::I8) {
            const uint2 w2 = *reinterpret_cast<const uint2*>(row_ptr + (int64_t) h * HD + 8 * c);
            const unsigned w[2] = {w2.x, w2.y};
            const __half sch = *reinterpret_cast<const __half*>(
                row_ptr + (int64_t) sh.n_kv * HD + (int64_t) (h * (HD / kKvGroup) + (8 * c) / kKvGroup) * 2);
            const float sc = __half2float(sch);
            __half2 o2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned u = w[k >> 1] >> (16 * (k & 1));
                o2[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
            }
            return *reinterpret_cast<const uint4*>(o2);
        } else { // KvType::N4
            const uint32_t codes = *reinterpret_cast<const uint32_t*>(row_ptr + (int64_t) h * (HD / 2) + 4 * c);
            const uint8_t sc = *(row_ptr + (int64_t) sh.n_kv * (HD / 2) + (int64_t) h * (HD / kKvGroup4) + c / 2);
            return kv4_decode8(codes, sc);
        }
    };

    const auto load_tile = [&](int tile) {
        constexpr int per_row = HD / 8; // 16
        static_assert((kHipKeys * per_row) % kThreads == 0, "tile must divide threads evenly");
        constexpr int kItems = kHipKeys * per_row / kThreads; // 4 (W=4), 2 (W=8), 1 (W=16)
        const int c0 = cell0(tile);
        const uint8_t* kbase_p = static_cast<const uint8_t*>(cache.k);
        const uint8_t* vbase_p = static_cast<const uint8_t*>(cache.v);
#pragma unroll
        for (int u = 0; u < kItems; ++u) {
            const int x = tid + u * kThreads;
            const int j = x / per_row, c = x - j * per_row;
            const int cell = c0 + j;
            const bool ok = cell < a.cells;
            *reinterpret_cast<uint4*>(Kt + (size_t) j * kHipKLd + 8 * c) = decode8(kbase_p, cache.cs, cell, c, ok);
            const uint4 vv = decode8(vbase_p, cache.vcs, cell, c, ok);
            __half vh[8];
            __builtin_memcpy(vh, &vv, 16);
#pragma unroll
            for (int e = 0; e < 8; ++e) Vt[(size_t) (8 * c + e) * kHipVLd + j] = vh[e];
        }
    };

    auto lds_sync = []() {
#if defined(__gfx1200__) || defined(__gfx1201__)
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
#else
        __syncthreads();
#endif
    };

    v8f32 o[KS];
#pragma unroll
    for (int dt = 0; dt < KS; ++dt) o[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY, l = 0.f;

    for (int tile = t0; tile <= t1; ++tile) {
        if (tile > t0) lds_sync();
        load_tile(tile);
        lds_sync();

        v8f32 s[kHipSub];
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) s[sb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(BASALT_HIP_GFX11)
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ks = 0; ks < KS; ++ks) {
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
            for (int sb = 0; sb < kHipSub; ++sb) {
                const __half* kp = Kt + (size_t) (sb * 16 + l_row) * kHipKLd + ks * 16 + half * 8;
                const uint4 kv = *reinterpret_cast<const uint4*>(kp);
                vf16 kf;
                __builtin_memcpy(&kf, &kv, 16);
                s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf[ks], s[sb]);
            }
#elif defined(BASALT_HIP_GFX103)
            using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
            v2f16 qv[8];
            __builtin_memcpy(qv, &qf[ks], 32);
#pragma unroll
            for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k_row = sb * 16 + half + 2 * i;
                    const __half* kp = Kt + (size_t) k_row * kHipKLd + ks * 16;
                    const uint4 kv0 = *reinterpret_cast<const uint4*>(kp);
                    const uint4 kv1 = *reinterpret_cast<const uint4*>(kp + 8);
                    v2f16 kv[8];
                    __builtin_memcpy(&kv[0], &kv0, 16);
                    __builtin_memcpy(&kv[4], &kv1, 16);
                    float acc = s[sb][i];
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) acc = __builtin_amdgcn_fdot2(kv[kk], qv[kk], acc, false);
                    s[sb][i] = acc;
                }
            }
#else
#pragma unroll
            for (int sb = 0; sb < kHipSub; ++sb) {
                const __half* kp = Kt + (size_t) (sb * 16 + l_row) * kHipKLd + ks * 16;
                const uint4 kv0 = *reinterpret_cast<const uint4*>(kp);
                const uint4 kv1 = *reinterpret_cast<const uint4*>(kp + 8);
                const uint4 kpair[2] = {kv0, kv1};
                vf16 kf;
                __builtin_memcpy(&kf, kpair, 32);
                s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[ks], s[sb]);
            }
#endif
        }

        float mx = -INFINITY;
#if defined(__gfx1200__) || defined(__gfx1201__)
        const bool need_mask = (tile * kHipKeys + kHipKeys - 1 > (int) a.pos0 + first) ||
                               (W > 0 && tile * kHipKeys < kmax - W + 1);
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s[sb][i] *= kLog2e;
        }
        if (need_mask) {
#pragma unroll
            for (int sb = 0; sb < kHipSub; ++sb) {
                const int ki0 = sb * 16 + half * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = tile * kHipKeys + ki0 + i;
                    if (key < rlo || key > rhi) s[sb][i] = -INFINITY;
                }
            }
        }
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mx = fmaxf(mx, s[sb][i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) continue;
        const float mn = active ? fmaxf(m, mx) : m;
        const float corr = (!active || mn == -INFINITY) ? 1.f : hip_exp2(m - mn);
        vf16 pf[kHipSub];
        float sum = 0.f;
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float pv = (!active || s[sb][i] == -INFINITY) ? 0.f : hip_exp2(s[sb][i] - mn);
                sum += pv;
                pf[sb][i] = static_cast<_Float16>(__float2half_rn(pv));
            }
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (active) {
            l = l * corr + sum;
            m = mn;
        }
        if (__any_sync(0xffffffffu, active && corr != 1.f)) {
            if (active && corr != 1.f) {
#pragma unroll
                for (int dt = 0; dt < KS; ++dt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[dt][i] *= corr;
            }
        }
#pragma unroll 1
        for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
                const int d_row = dt * 16 + l_row;
                const uint4 vv = *reinterpret_cast<const uint4*>(Vt + (size_t) d_row * kHipVLd + sb * 16 + half * 8);
                vf16 vf_a;
                __builtin_memcpy(&vf_a, &vv, 16);
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf_a, pf[sb], o[dt]);
            }
        }
#else
        float v[kHipSub][8];
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ki = sb * 16 + half + 2 * i;
                const int key = tile * kHipKeys + ki;
                const bool ok = key >= rlo && key <= rhi;
                v[sb][i] = ok ? s[sb][i] * kLog2e : -INFINITY;
                mx = fmaxf(mx, v[sb][i]);
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) continue;
        const float mn = active ? fmaxf(m, mx) : m;
        const float corr = (!active || mn == -INFINITY) ? 1.f : exp2f(m - mn);
        float p_val[kHipSub][8], sum = 0.f;
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                p_val[sb][i] = (!active || v[sb][i] == -INFINITY) ? 0.f : exp2f(v[sb][i] - mn);
                sum += p_val[sb][i];
            }
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (active) {
            l = l * corr + sum;
            m = mn;
#pragma unroll
            for (int dt = 0; dt < KS; ++dt)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[dt][i] *= corr;
        }
        vf16 pf[kHipSub];
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) {
            uint32_t my_h2[4], ot_h2[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) my_h2[i] = h2(p_val[sb][2 * i], p_val[sb][2 * i + 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) ot_h2[i] = __shfl_xor_sync(0xffffffffu, my_h2[i], 16);
            __half p_reg[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t ev = half == 0 ? my_h2[i] : ot_h2[i];
                const uint32_t od = half == 0 ? ot_h2[i] : my_h2[i];
                const __half2 eh = *reinterpret_cast<const __half2*>(&ev);
                const __half2 oh = *reinterpret_cast<const __half2*>(&od);
                p_reg[4 * i + 0] = __low2half(eh);
                p_reg[4 * i + 1] = __low2half(oh);
                p_reg[4 * i + 2] = __high2half(eh);
                p_reg[4 * i + 3] = __high2half(oh);
            }
            __builtin_memcpy(&pf[sb], p_reg, 32);
        }
        const bool partial = active && (tile * kHipKeys < rlo || tile * kHipKeys + kHipKeys - 1 > rhi);
        const bool any_full = __any_sync(0xffffffffu, active && !partial);
        if (any_full) {
#if defined(BASALT_HIP_GFX103)
            using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
                v8f32 o_next = o[dt];
#pragma unroll
                for (int sb = 0; sb < kHipSub; ++sb) {
                    v2f16 pf_v[8];
                    __builtin_memcpy(pf_v, &pf[sb], 32);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int d_i = dt * 16 + half + 2 * i;
                        const __half* vp = Vt + (size_t) d_i * kHipVLd + sb * 16;
                        const uint4 vv0 = *reinterpret_cast<const uint4*>(vp);
                        const uint4 vv1 = *reinterpret_cast<const uint4*>(vp + 8);
                        v2f16 vv[8];
                        __builtin_memcpy(&vv[0], &vv0, 16);
                        __builtin_memcpy(&vv[4], &vv1, 16);
                        float acc = o_next[i];
#pragma unroll
                        for (int kk = 0; kk < 8; ++kk) acc = __builtin_amdgcn_fdot2(vv[kk], pf_v[kk], acc, false);
                        o_next[i] = acc;
                    }
                }
                if (active && !partial) o[dt] = o_next;
            }
#else
#if defined(BASALT_HIP_GFX11)
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int dt = 0; dt < KS; ++dt) {
                const int d_row = dt * 16 + l_row;
                v8f32 o_next = o[dt];
#pragma unroll
                for (int sb = 0; sb < kHipSub; ++sb) {
                    const __half* vp = Vt + (size_t) d_row * kHipVLd + sb * 16;
                    const uint4 vpair[2] = {*reinterpret_cast<const uint4*>(vp), *reinterpret_cast<const uint4*>(vp + 8)};
                    vf16 vf_a;
                    __builtin_memcpy(&vf_a, vpair, 32);
                    o_next = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf_a, pf[sb], o_next);
                }
                if (active && !partial) o[dt] = o_next;
            }
#endif
        }
        if (__any_sync(0xffffffffu, partial)) {
            if (partial) {
                const int k_lo = max(0, rlo - tile * kHipKeys);
                const int k_hi = min(kHipKeys - 1, rhi - tile * kHipKeys);
                for (int k = k_lo; k <= k_hi; ++k) {
                    const int sb_k = k >> 4, ki_k = k & 15;
                    const float pk = static_cast<float>(pf[sb_k][ki_k]);
#pragma unroll
                    for (int dt = 0; dt < KS; ++dt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int d_i = dt * 16 + half + 2 * i;
                            o[dt][i] += pk * __half2float(Vt[(size_t) d_i * kHipVLd + k]);
                        }
                }
            }
        }
#endif
    }

    if (rok) {
        const float inv = 1.f / l;
        float* out = a.out + ((size_t) rrow * sh.n_head + rhead) * HD;
        const float* gt = a.gate + (size_t) rrow * a.ld_gate + (size_t) rhead * HD;
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
            const int d0 = dt * 16 + half * 8;
            const float4 g0 = *reinterpret_cast<const float4*>(gt + d0);
            const float4 g1 = *reinterpret_cast<const float4*>(gt + d0 + 4);
            *reinterpret_cast<float4*>(out + d0) = make_float4(
                o[dt][0] * inv * (1.f / (1.f + hip_exp2(-g0.x * kLog2e))),
                o[dt][1] * inv * (1.f / (1.f + hip_exp2(-g0.y * kLog2e))),
                o[dt][2] * inv * (1.f / (1.f + hip_exp2(-g0.z * kLog2e))),
                o[dt][3] * inv * (1.f / (1.f + hip_exp2(-g0.w * kLog2e))));
            *reinterpret_cast<float4*>(out + d0 + 4) = make_float4(
                o[dt][4] * inv * (1.f / (1.f + hip_exp2(-g1.x * kLog2e))),
                o[dt][5] * inv * (1.f / (1.f + hip_exp2(-g1.y * kLog2e))),
                o[dt][6] * inv * (1.f / (1.f + hip_exp2(-g1.z * kLog2e))),
                o[dt][7] * inv * (1.f / (1.f + hip_exp2(-g1.w * kLog2e))));
        }
#else
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = dt * 16 + half + 2 * i;
                out[d] = o[dt][i] * inv * (1.f / (1.f + expf(-gt[d])));
            }
        }
#endif
    }
}

template <int WARPS>
int shape_hip(PromptArgsHip& a, int rows, int G) {
    int dev = 0, sms = 1;
    (void) cudaGetDevice(&dev);
    (void) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.sh.n_kv, per = 16 * WARPS / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

template <int KF, int WARPS = kHipWarps, int MIN_BLK = 3>
void launch_hip(PromptArgsHip a, int rows, int G, cudaStream_t st) {
    static_assert(kHipSmemBytes <= 64 * 1024, "fits in 64 KiB LDS");
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kHipKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    a.cells = (int) std::min<int64_t>(kv.cap, a.pos0 + rows);
    const dim3 grid((unsigned) shape_hip<WARPS>(a, rows, G));
    const auto kernel = attn_prompt_hip_kernel<KF, WARPS, MIN_BLK>;
    (void) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kHipSmemBytes);
    bk::launch_pdl(kernel, grid, dim3(WARPS * 32), kHipSmemBytes, st, a, rows);
}

template <int KF>
void launch_hip_dispatch(PromptArgsHip a, int rows, int G, cudaStream_t st) {
    // 16-warp global attention (kItems=1, 18,944 B LDS, 176 VGPRs, 1 blk/CU) halves KV re-reads vs 8 warps.
    if (a.sh.window == 0 && rows >= 512) {
        launch_hip<KF, 16, 1>(a, rows, G, st);
        return;
    }
    if (a.sh.window == 0 && rows >= 256) {
        launch_hip<KF, 8, 2>(a, rows, G, st);
        return;
    }
    launch_hip<KF, 4, 3>(a, rows, G, st);
}

// Decode one global NVFP4 cache [0..cells-1] into contiguous [cells][n_kv][HD] FP16 planes once per layer.
__global__ void stage_kv_n4_to_fp16_hip_kernel(const uint8_t* __restrict__ k_in, int64_t k_cs,
                                               const uint8_t* __restrict__ v_in, int64_t v_cs,
                                               __half* __restrict__ k_out, __half* __restrict__ v_out,
                                               int cells, int n_kv) {
    const int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int g8 = (int) (idx & 15);
    const int64_t ch = idx >> 4;
    if (ch >= (int64_t) cells * n_kv) return;
    const int64_t cell = ch / n_kv;
    const int h = (int) (ch - cell * n_kv);
    const bool is_v = blockIdx.y != 0;
    const uint8_t* src = (is_v ? v_in : k_in) + cell * (is_v ? v_cs : k_cs);
    __half* dst = (is_v ? v_out : k_out) + ch * HD + 8 * g8;
    constexpr int kRowB = HD / 2;
    const uint32_t codes = *reinterpret_cast<const uint32_t*>(src + h * kRowB + 4 * g8);
    const uint8_t sc = src[n_kv * kRowB + h * (HD / kKvGroup4) + (g8 >> 1)];
    *reinterpret_cast<uint4*>(dst) = kv4_decode8(codes, sc);
}
#else
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(su32(b)),
        "r"(parity)
        : "memory");
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(void* dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const void* map, int c0, int c1, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(su32(b))
                 : "memory");
}

// A tensor map as a kernel argument (as fp4_dense.cu: the bytes at the alignment the hardware needs)
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

// A tile of kKeys rows of HD halves in shared memory: two [kKeys][64] halves of the columns, each in the 128-byte swizzle
// the tensor copies write (a row's 16-byte pieces in the order of their index xor the row's index mod 8), so the
// ldmatrix reads of 8 rows find 8 different banks.
template <int kKeys> __device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

struct PromptArgs {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    MapArg kmap, vmap;     // [cells][n_kv][HD] of the keys, of the values (fp16: halves, box 64 x 1 x kKeys; else bytes, 128)
    MapArg ksmap, vsmap;   // int8: [cells][16] bytes from the cell's scales on (box 16 x kKeys)
    // the blocks (blockIdx.x, kv heads alternating): the first `big` take 16 * kConsumers / G positions each from the
    // chunk's end down, the rest `small` positions each from row `split` down (shape(), so the last wave is not a few
    // full blocks on a card otherwise idle)
    int big, small, split;
    int cells;
};

constexpr int kConsumers = 7;   // a block's computing warps; one more stages (fp16) or fetches and converts (int8, E4M3)

// KF: the cache format (KvType); kKeys keys a tile, kStages fp16 tile stages, kRawStages raw ones (int8, E4M3)
template <int KF, int kKeys, int kStages, int kRawStages>
struct Cfg {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr int kThreads = (kConsumers + 1) * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    // a raw stage (int8, E4M3): the keys' codes, the values' codes, then (int8) each row's 16 bytes of scales
    // (NVFP4: a row's codes are HD / 2 bytes, and like int8 each row takes 16 bytes of scales: 8 a head)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr int kRawCodes = 2 * kKeys * kRowB;
    static constexpr int kRaw = kRawCodes + (KF == (int) KvType::I8 || KF == (int) KvType::N4 ? 2 * kKeys * 16 : 0);
    static constexpr int kRawAt = kStages * kStage;
    static constexpr int kBarAt = kRawAt + (kDirect ? 0 : kRawStages * kRaw);
    static constexpr size_t smem() { return (size_t) kBarAt + (2 * kStages + kRawStages) * 8; }   // then the barriers
};

template <int KF, int kKeys, int kStages, int kRawStages>
__global__ void __launch_bounds__((Cfg<KF, kKeys, kStages, kRawStages>::kThreads), 1)
#if defined(__HIPCC__)
    attn_prompt_kernel(const PromptArgs a, int rows) {
#else
    attn_prompt_kernel(const __grid_constant__ PromptArgs a, int rows) {
#endif
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;   // static: read inside lambdas (MSVC)
    extern __shared__ __align__(1024) uint8_t sm[];   // 1024: the swizzle's pattern is of the address
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::kBarAt);   // a stage's tile in
    uint64_t* empty = full + kStages;                                 // a stage read by every consumer
    uint64_t* rfull = empty + kStages;                                // a raw stage's rows in
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], the longest key runs first
    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kConsumers / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;                   // positions a block
    const int active = (P * G + 15) / 16;             // its consumers holding rows
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    if (tid == 0) {
#if defined(__HIPCC__)
        for (int s = 0; s < kStages; ++s) bar_init(full + s, 32), bar_init(empty + s, active);
        for (int s = 0; s < kRawStages; ++s) bar_init(rfull + s, 32);
#else
        for (int s = 0; s < kStages; ++s) bar_init(full + s, C::kDirect ? 1 : 32), bar_init(empty + s, active);
        for (int s = 0; s < kRawStages; ++s) bar_init(rfull + s, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    }
    __syncthreads();
    // a tile's first cell: a block's keys span less than a ring and a ring is whole tiles, so a tile is consecutive cells;
    // keys past the map's cells (the chunk's end) come in as zeros, keys of a tile outside [kmin, kmax] are written cells
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
#if defined(__HIPCC__)
    if (wp == kConsumers && C::kDirect) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        constexpr int per_row = HD / 8, n = kKeys * per_row;
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, c0 = cell0(t0 + i);
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            __half* st = reinterpret_cast<__half*>(sm + s * C::kStage);
            for (int x = lane; x < n; x += 32) {
                const int rr = x / per_row, c = x - rr * per_row;
                const int cell = c0 + rr;
                const bool ok = cell < a.cells;
                const uint4 kv4 = ok ? *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache.k) + (int64_t) cell * cache.cs + (int64_t) h * HD * 2 + 16 * c) : zero4;
                const uint4 vv4 = ok ? *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache.v) + (int64_t) cell * cache.vcs + (int64_t) h * HD * 2 + 16 * c) : zero4;
                *reinterpret_cast<uint4*>(st + sw<kKeys>(rr, 8 * c)) = kv4;
                *reinterpret_cast<uint4*>(st + kKeys * HD + sw<kKeys>(rr, 8 * c)) = vv4;
            }
            bar_arrive(full + s);
        }
        return;
    }
#else
    if (wp == kConsumers && C::kDirect) {
        if (lane != 0) return;   // the producer: tile i into stage i % kStages once its last use is released
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, c0 = cell0(t0 + i);
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            uint8_t* st = sm + s * C::kStage;
            bar_expect(full + s, C::kStage);
            tma3(st, &a.kmap, 0, h, c0, full + s);
            tma3(st + kKeys * 128, &a.kmap, 64, h, c0, full + s);
            tma3(st + kKeys * HD * 2, &a.vmap, 0, h, c0, full + s);
            tma3(st + kKeys * HD * 2 + kKeys * 128, &a.vmap, 64, h, c0, full + s);
        }
        return;
    }
#endif
    if constexpr (!C::kDirect) if (wp == kConsumers) {   // int8, E4M3: tile i's raw rows into raw stage i % kRawStages (lane
                                                       // 0), converted into stage i % kStages by the warp
#if defined(__HIPCC__)
        const auto fetch_sync = [&](int i, uint8_t* raw) {
            const int c0 = cell0(t0 + i);
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            constexpr int per_row = C::kRowB / 16, n = kKeys * per_row;
            for (int x = lane; x < n; x += 32) {
                const int rr = x / per_row, c = x - rr * per_row;
                const int cell = c0 + rr;
                const bool ok = cell < a.cells;
                *reinterpret_cast<uint4*>(raw + rr * C::kRowB + 16 * c) =
                    ok ? *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache.k) + (int64_t) cell * cache.cs + (int64_t) h * C::kRowB + 16 * c) : zero4;
                *reinterpret_cast<uint4*>(raw + kKeys * C::kRowB + rr * C::kRowB + 16 * c) =
                    ok ? *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache.v) + (int64_t) cell * cache.vcs + (int64_t) h * C::kRowB + 16 * c) : zero4;
            }
            if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
                const int64_t at = (int64_t) sh.n_kv * C::kRowB;
                for (int rr = lane; rr < kKeys; rr += 32) {
                    const int cell = c0 + rr;
                    const bool ok = cell < a.cells;
                    *reinterpret_cast<uint4*>(raw + C::kRawCodes + rr * 16) =
                        ok ? *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache.k) + (int64_t) cell * cache.cs + at) : zero4;
                    *reinterpret_cast<uint4*>(raw + C::kRawCodes + kKeys * 16 + rr * 16) =
                        ok ? *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(cache.v) + (int64_t) cell * cache.vcs + at) : zero4;
                }
            }
        };
#else
        const auto fetch = [&](int i) {
            if (lane != 0) return;
            const int r = i % kRawStages, c0 = cell0(t0 + i);
            uint8_t* raw = sm + C::kRawAt + r * C::kRaw;
            bar_expect(rfull + r, C::kRaw);
            tma3(raw, &a.kmap, 0, h, c0, rfull + r);
            tma3(raw + kKeys * C::kRowB, &a.vmap, 0, h, c0, rfull + r);
            if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
                tma2(raw + C::kRawCodes, &a.ksmap, 0, c0, rfull + r);
                tma2(raw + C::kRawCodes + kKeys * 16, &a.vsmap, 0, c0, rfull + r);
            }
        };
#endif
        const auto convert = [&](const uint8_t* raw, __half* kt, int x0, int step) {
            constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;   // 8-code pieces
#pragma unroll 4
            for (int x = x0; x < n; x += step) {
                const int row = x / per_row, c = x - row * per_row;   // key rows then value rows
                uint4 out;
                if constexpr (KF == (int) KvType::N4) {   // the row's 4 code bytes of piece c, its group's scale byte
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(raw + row * C::kRowB + 4 * c),
                                      raw[C::kRawCodes + row * 16 + h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    // code c exactly as fp16 (0x6400 | (c ^ 0x80) is 1024 + c + 128), times the scale rounded once: the
                    // product of an int8 and an fp16 is exact in fp32, so this is (float) c * scale rounded to fp16
                    const __half* scales = reinterpret_cast<const __half*>(raw + C::kRawCodes + row * 16);
                    const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                    const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                    const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                    unsigned q[4];
                    q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                    q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                    q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                    q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                        q[k] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                }
                const int part = row >= kKeys, rr = row - part * kKeys;
                *reinterpret_cast<uint4*>(kt + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
            }
        };
#if defined(__HIPCC__)
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages;
            uint8_t* raw = sm + C::kRawAt;
            fetch_sync(i, raw);
            __syncwarp();
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            convert(raw, reinterpret_cast<__half*>(sm + s * C::kStage), lane, 32);
            bar_arrive(full + s);
            __syncwarp();
        }
#else
        for (int i = 0; i < kRawStages && t0 + i <= t1; ++i) fetch(i);
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, r = i % kRawStages;
            bar_wait(rfull + r, (unsigned) ((i / kRawStages) & 1));
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            convert(sm + C::kRawAt + r * C::kRaw, reinterpret_cast<__half*>(sm + s * C::kStage), lane, 32);
            bar_arrive(full + s);   // every lane: its rows written
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // its reads of the raw stage before the refill
            __syncwarp();
            if (t0 + i + kRawStages <= t1) fetch(i + kRawStages);
        }
#endif
        return;
    }
    if (wp >= active) return;   // no rows: off the tensor pipe
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        const int p = (int) a.pos0 + rrow[e];
        rhi[e] = p;
        rlo[e] = W > 0 ? p - W + 1 : 0;
    }
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            qf[ks][r] = h2(v.x, v.y);
        }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const auto keys_of = [&](int s) { return reinterpret_cast<const __half*>(sm + s * C::kStage); };
    const auto qk = [&](const __half* Kt, float (&s)[NK][4]) {
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
    };
    const auto soft_pv = [&](int tile, const float (&s)[NK][4], const __half* Vt) {
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) v[nt][c] = s[nt][2 * e + c] * kLog2e;
            // Only a tile touching a boundary of the block's positions can need a mask.
            if (tile * kKeys + kKeys - 1 > (int) a.pos0 + first || (W > 0 && tile * kKeys < kmax - W + 1)) {
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int key = tile * kKeys + nt * 8 + 2 * t + c;
                        if (key < rlo[e] || key > rhi[e]) v[nt][c] = -INFINITY;
                    }
            }
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) mx = fmaxf(mx, v[nt][c]);
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    };
    float sc[NK][4] = {};
    bar_wait(full, 0);
    qk(keys_of(0), sc);
    for (int i = 0; t0 + i <= t1; ++i) {
        const int s = i % kStages, tile = t0 + i;
        float sn[NK][4] = {};
        if (tile < t1) {
            const int s1 = (i + 1) % kStages;
            bar_wait(full + s1, (unsigned) (((i + 1) / kStages) & 1));
            qk(keys_of(s1), sn);
        }
        soft_pv(tile, sc, keys_of(s) + kKeys * HD);
#if !defined(__HIPCC__)
        if constexpr (C::kDirect) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // reads before the refill
#endif
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
#pragma unroll
        for (int x = 0; x < NK; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) sc[x][y] = sn[x][y];
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

#if !defined(__HIPCC__)
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

MapArg encode(CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dim, const cuuint64_t* stride,
              const cuuint32_t* box, CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) throw std::runtime_error("museglimmer attn_prompt: cuTensorMapEncodeTiled is unavailable");
    const cuuint32_t es[3] = {1, 1, 1};
    CUtensorMap m;
    if (f(&m, type, (cuuint32_t) rank, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("museglimmer attn_prompt: a cache's tensor map failed");
    MapArg d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}
#endif

// The blocks of a chunk: full ones while they fill whole waves of the card's SMs (one block an SM), then the remaining
// positions in at most one wave of smaller blocks, so the last wave's positions spread over every SM (a consumer alone on
// its scheduler runs faster than two sharing one).  Every row's arithmetic is the same in any block.
int shape(PromptArgs& a, int rows, int G) {
    int dev = 0, sms = 1;   // the card it runs on (a split's cards differ)
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.sh.n_kv, per = 16 * kConsumers / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;   // whole waves, whole kv heads
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

template <int KF, int kKeys, int kStages, int kRawStages = 0>
void launch(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
#if defined(__HIPCC__)
    static_assert(C::smem() <= 64 * 1024, "fits in 64 KiB LDS");
#else
    static_assert(C::smem() <= 99 * 1024, "one block an SM");
#endif
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    a.cells = (int) std::min<int64_t>(kv.cap, a.pos0 + rows);
#if !defined(__HIPCC__)
    const cuuint64_t cells = (cuuint64_t) a.cells, nkv = (cuuint64_t) a.sh.n_kv;
    if constexpr (C::kDirect) {
        const cuuint64_t dim[3] = {HD, nkv, cells};
        const cuuint32_t box[3] = {64, 1, kKeys};
        const cuuint64_t ks[2] = {HD * 2, (cuuint64_t) kv.cs}, vs[2] = {HD * 2, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_128B);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
        const cuuint64_t rb = C::kRowB;   // a head's bytes of a row
        const cuuint64_t dim[3] = {rb, nkv, cells};
        const cuuint32_t box[3] = {(cuuint32_t) rb, 1, kKeys};
        const cuuint64_t ks[2] = {rb, (cuuint64_t) kv.cs}, vs[2] = {rb, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
            const cuuint64_t sdim[2] = {16, cells}, kss[1] = {(cuuint64_t) kv.cs}, vss[1] = {(cuuint64_t) kv.vcs};
            const cuuint32_t sbox[2] = {16, kKeys};
            const int64_t at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes
            const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
            a.ksmap = encode(u8, 2, static_cast<const uint8_t*>(kv.k) + at, sdim, kss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
            a.vsmap = encode(u8, 2, static_cast<const uint8_t*>(kv.v) + at, sdim, vss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
        }
    }
#endif
    const dim3 grid((unsigned) shape(a, rows, G));
    const auto kernel = attn_prompt_kernel<KF, kKeys, kStages, kRawStages>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    bk::launch_pdl(kernel, grid, dim3(C::kThreads), C::smem(), st, a, rows);
}
#endif

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
#if defined(__HIPCC__)
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || (16 * kHipWarps) % G ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    PromptArgsHip a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, 0, 0, 0, 0};
    const int64_t stage_cells = std::min<int64_t>(p.kv.cap, p.pos0 + rows);
    const size_t plane_bytes = (size_t) stage_cells * (size_t) p.sh.n_kv * HD * sizeof(__half);
    if (p.sh.window == 0 && p.kv_type == KvType::N4 && stage_cells > 0 &&
        p.stage_k != nullptr && p.stage_v != nullptr && plane_bytes <= p.stage_bytes) {
        const int64_t cb = kv_cell_bytes(KvType::N4, p.sh.n_kv, HD);
        const int64_t k_cs = p.kv.cs ? p.kv.cs : cb;
        const int64_t v_cs = p.kv.vcs ? p.kv.vcs : cb;
        const int64_t items = stage_cells * (int64_t) p.sh.n_kv * 16;
        const dim3 sg((unsigned) ((items + 255) / 256), 2u);
        stage_kv_n4_to_fp16_hip_kernel<<<sg, 256, 0, st>>>(
            static_cast<const uint8_t*>(p.kv.k), k_cs, static_cast<const uint8_t*>(p.kv.v), v_cs,
            static_cast<__half*>(p.stage_k), static_cast<__half*>(p.stage_v), (int) stage_cells, p.sh.n_kv);
        a.kv.k = p.stage_k;
        a.kv.v = p.stage_v;
        a.kv.cs = a.kv.vcs = (int64_t) p.sh.n_kv * HD * sizeof(__half);
        launch_hip_dispatch<F16>(a, rows, G, st);
    } else if (p.kv_type == KvType::F16) launch_hip_dispatch<F16>(a, rows, G, st);
    else if (p.kv_type == KvType::I8) launch_hip_dispatch<I8>(a, rows, G, st);
    else if (p.kv_type == KvType::N4) launch_hip_dispatch<N4>(a, rows, G, st);
    else launch_hip_dispatch<F8>(a, rows, G, st);
#else
    // a block's 16 * kConsumers rows are whole positions' heads
    // an int8 cell's scales of every head in the 16 bytes a row stages
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || (16 * kConsumers) % G ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    PromptArgs a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, {}, {}, {}, {}, 0, 0, 0, 0};
    // tiles of 48 keys (32 from an int8 cache, its conversion the slower), as many stages as fit one block an SM
    if (p.kv_type == KvType::F16) launch<F16, 48, 3>(a, rows, G, st);
    else if (p.kv_type == KvType::I8) launch<I8, 32, 4, 3>(a, rows, G, st);
    else if (p.kv_type == KvType::N4) launch<N4, 32, 4, 3>(a, rows, G, st);
    else launch<F8, 48, 3, 2>(a, rows, G, st);
#endif
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
