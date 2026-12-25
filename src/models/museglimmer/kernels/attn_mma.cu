// src/models/museglimmer/kernels/attn_mma.cu - the decode attention's chunks (attn_split.cuh) on the fp16 tensor cores,
// flash style. Adapted from the gemma4 model's attn_mma.cu for one head width (128) and an fp16 cache whose keys are
// stored. The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values
// through ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT).
//
// A block takes one chunk of one row's keys for the query heads of one key/value head: one group of 16 rows, the heads
// first (the rest padding), its result the chunk's unnormalized output with its max and sum. Keys stream in tiles of 16
// on a fixed grid of positions, the cache rows of the next tile loading while the current one is computed. The softmax
// is online, in fp32, base 2. (The prompt attention is attn_prompt.cu.)
#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

// What a launch reads: the decode rows at their own positions in their segments' caches, `out` the scratch
struct MmaArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    LayerShape sh;
    KvSegs kv;
    KvType kv_type = KvType::F16;
    float* out = nullptr;
    const int32_t* tree = nullptr;   // decode: the rows' key tables (kernels.hpp kTreeSlots), or null
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kDecKeys = 16;               // keys a tile
constexpr int kDecRows = 4;                // a decode window's rows a block
constexpr float kLog2e = 1.4426950408889634f;
constexpr int HD = kHeadDim;

template <int RG, int kKeys>
struct Cfg {
    static constexpr int kThreads = RG * 32;
    static constexpr int kLd = HD + 8;               // a tile row in halves, padded: ldmatrix without bank conflicts
    static constexpr int kTile = 2 * kKeys * kLd * 2;   // bytes of a stage of fp16 key and value tiles
    // a stage of raw rows (an E4M3 or int8 cache): the keys' codes, the values' codes, then (int8) their scales
    static constexpr int kRawCodes = 2 * kKeys * HD, kRawScales = 2 * kKeys * (HD / kKvGroup) * 2;
    static constexpr int kRaw = kRawCodes + kRawScales;
    // a one-row decode block over an E4M3 or int8 cache reads its fragments from the raw rows (no fp16 tiles): rows padded
    // to kRowF bytes so a fragment's rows fall in different banks
    static constexpr int kRowF = HD + 16;
    static constexpr int kRawCodesF = 2 * kKeys * kRowF, kRawF = kRawCodesF + kRawScales;
    // two stages of tiles, then (an E4M3 or int8 cache) two stages of raw rows; `frag`: two stages of raw rows alone
    static constexpr size_t smem(bool direct, bool frag = false) {
        return frag ? 2 * (size_t) kRawF : 2 * (size_t) kTile + (direct ? 0 : 2 * (size_t) kRaw);
    }
};

// a kernel's raw stages: kFrag (a one-row block over an E4M3 or int8 cache) keeps raw rows alone, padded
template <int RG, int KF, int kKeys>
struct RawLayout {
    using C = Cfg<RG, kKeys>;
    static constexpr bool kFrag = RG == 1 && KF != (int) KvType::F16 && KF != (int) KvType::N4;
    static constexpr int kRow = kFrag ? C::kRowF : HD;   // a raw row's bytes
    static constexpr int kCodes = kFrag ? C::kRawCodesF : C::kRawCodes, kStage = kFrag ? C::kRawF : C::kRaw;
    static constexpr int kOff = kFrag ? 0 : 2 * C::kTile;   // the raw stages' offset
};

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

#if defined(__HIPCC__)
constexpr int kHipKLd = HD + 8;       // 136 halves, 16B-aligned
constexpr int kHipVLd = kDecKeys + 8; // 24 halves, 16B-aligned
constexpr size_t kHipSmemBytes = (size_t) (kDecKeys * kHipKLd + HD * kHipVLd) * 2; // 10,496 B

template <int RG, int KF>
__global__ void __launch_bounds__(RG * 32, RG <= 4 ? 2 : 1) attn_mma_hip_kernel(MmaArgs a, int rows) {
    using v8f32 = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
    using vf16 = _Float16 __attribute__((ext_vector_type(8)));
#else
    using vf16 = _Float16 __attribute__((ext_vector_type(16)));
#endif
    constexpr int KS = HD / 16;
    constexpr int kThreads = RG * 32;
    extern __shared__ __align__(16) uint8_t sm[];
    __half* Kt = reinterpret_cast<__half*>(sm);
    __half* Vt = Kt + kDecKeys * kHipKLd;

    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5;
    const int l_row = lane & 15, half = lane >> 4;

    const int r0 = (blockIdx.y / sh.n_kv) * RG;
    const int h = blockIdx.y % sh.n_kv, ch = blockIdx.x;
    int kmin = INT_MAX, kmax = -1, wlo = 0, whi = -1, w0_min = INT_MAX;
    for (int j = 0; j < RG && r0 + j < rows; ++j) {
        const Split sp = split_of(a.pos[r0 + j], W);
        if (ch >= sp.chunks) continue;
        const int lo = (int) (sp.lo + ch * sp.len), hi = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (a.tree) w0_min = min(w0_min, a.tree[(size_t) (r0 + j) * kTreeSlots]);
        if (j == rg) wlo = lo, whi = hi;
    }
    if (kmax < 0) return;
    const int r = r0 + rg < rows ? r0 + rg : r0;
    const bool wact = r0 + rg < rows && whi >= 0;
    const int wt0 = wlo / kDecKeys, wt1 = whi / kDecKeys;
    const SegKv cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, r) : 0];

    const bool rok = l_row < G;
    const int rrow = r;
    const int rhead = h * G + (rok ? l_row : 0);
    const int rlo = wlo, rhi = whi;
    const int t0 = kmin / kDecKeys, t1 = kmax / kDecKeys;

    // Two-term fp16 queries to preserve fp32 query precision.
    vf16 qf[KS], ql[KS];
    const float* q_ptr = a.q + ((size_t) rrow * sh.n_head + rhead) * HD;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#if defined(__gfx1200__) || defined(__gfx1201__)
        __half2 qh[4], qlo[4];
        if (rok) {
            const float* qp = q_ptr + ks * 16 + half * 8;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 v = *reinterpret_cast<const float2*>(qp + 2 * u);
                const __half2 hi = __floats2half2_rn(v.x, v.y);
                const float2 hv = __half22float2(hi);
                qh[u] = hi;
                qlo[u] = __floats2half2_rn(v.x - hv.x, v.y - hv.y);
            }
        } else {
            const __half2 z = __floats2half2_rn(0.f, 0.f);
            qh[0] = qh[1] = qh[2] = qh[3] = z;
            qlo[0] = qlo[1] = qlo[2] = qlo[3] = z;
        }
        __builtin_memcpy(&qf[ks], qh, 16);
        __builtin_memcpy(&ql[ks], qlo, 16);
#else
        __half2 qh[8], qlo[8];
        if (rok) {
            const float* qp = q_ptr + ks * 16;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 v = *reinterpret_cast<const float2*>(qp + 2 * u);
                const __half2 hi = __floats2half2_rn(v.x, v.y);
                const float2 hv = __half22float2(hi);
                qh[u] = hi;
                qlo[u] = __floats2half2_rn(v.x - hv.x, v.y - hv.y);
            }
        } else {
            const __half2 z = __floats2half2_rn(0.f, 0.f);
#pragma unroll
            for (int u = 0; u < 8; ++u) qh[u] = qlo[u] = z;
        }
        __builtin_memcpy(&qf[ks], qh, 32);
        __builtin_memcpy(&ql[ks], qlo, 32);
#endif
    }

    const auto decode8 = [&](const void* base, int64_t stride, int cell, int c, bool ok) -> uint4 {
        if (!ok) return make_uint4(0u, 0u, 0u, 0u);
        if constexpr (KF == (int) KvType::F16) {
            const __half* src = static_cast<const __half*>(base) + kv_elem(stride, cell, sh.n_kv, h, HD, 2) + 8 * c;
            return *reinterpret_cast<const uint4*>(src);
        } else if constexpr (KF == (int) KvType::F8) {
            const uint8_t* src = static_cast<const uint8_t*>(base) + kv_elem(stride, cell, sh.n_kv, h, HD, 1) + 8 * c;
            const uint2 w2 = *reinterpret_cast<const uint2*>(src);
            const unsigned w[2] = {w2.x, w2.y};
            __half2 o2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                o2[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[k >> 1] >> (16 * (k & 1))), __NV_E4M3));
            return *reinterpret_cast<const uint4*>(o2);
        } else if constexpr (KF == (int) KvType::I8) {
            const uint8_t* bp = static_cast<const uint8_t*>(base);
            const uint2 w2 = *reinterpret_cast<const uint2*>(bp + kv_elem(stride, cell, sh.n_kv, h, HD, 1) + 8 * c);
            const unsigned w[2] = {w2.x, w2.y};
            const __half sch = *reinterpret_cast<const __half*>(
                bp + kv_elem(stride, cell, sh.n_kv, 0, HD, 1) + (int64_t) sh.n_kv * HD +
                (int64_t) (h * (HD / kKvGroup) + (8 * c) / kKvGroup) * 2);
            const float sc = __half2float(sch);
            __half2 o2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned u = w[k >> 1] >> (16 * (k & 1));
                o2[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
            }
            return *reinterpret_cast<const uint4*>(o2);
        } else { // KvType::N4
            constexpr int64_t head_bytes = HD / 2;
            const uint8_t* bp = static_cast<const uint8_t*>(base);
            const uint32_t codes = *reinterpret_cast<const uint32_t*>(
                bp + kv_elem(stride, cell, sh.n_kv, h, (int) head_bytes, 1) + 4 * c);
            const uint8_t sc = *(bp + kv_elem(stride, cell, sh.n_kv, 0, (int) head_bytes, 1) +
                                 (int64_t) sh.n_kv * head_bytes + (int64_t) h * (HD / kKvGroup4) + c / 2);
            return kv4_decode8(codes, sc);
        }
    };

    const auto load_tile_row = [&](int tile, const int32_t* tree_row, int r_hi) {
        const auto cell_of_r = [&](int key) { return (tree_row ? tree_cell(tree_row, key) : key) % cache.cap; };
        constexpr int per_row = HD / 8; // 16
        constexpr int kTotal = kDecKeys * per_row; // 256
        auto load_one = [&](int x) {
            const int j = x / per_row, c = x - j * per_row;
            const int key = tile * kDecKeys + j;
            bool ok = key >= kmin && key <= r_hi;
            if (ok && tree_row && key >= tree_row[0] && (key - tree_row[0]) >= (kTreeSlots - 1)) ok = false;
            const int cell = ok ? (int) cell_of_r(key) : 0;
            *reinterpret_cast<uint4*>(Kt + (size_t) j * kHipKLd + 8 * c) = decode8(cache.k, cache.cs, cell, c, ok);
            const uint4 vv = decode8(cache.v, cache.vcs, cell, c, ok);
            __half vh[8];
            __builtin_memcpy(vh, &vv, 16);
#pragma unroll
            for (int e = 0; e < 8; ++e) Vt[(size_t) (8 * c + e) * kHipVLd + j] = vh[e];
        };
        if constexpr (kThreads > kTotal) {
            if (tid < kTotal) load_one(tid);
        } else {
            constexpr int kItems = kTotal / kThreads; // 8 for RG=1, 2 for RG=4, 1 for RG=8
#pragma unroll
            for (int u = 0; u < kItems; ++u) load_one(tid + u * kThreads);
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

    // All prefix tiles strictly before w0_min share the exact same KV cells across all RG tree rows.
    const int t_shared_end = !a.tree ? t1 : min(t1, w0_min > 0 ? (w0_min / kDecKeys) - 1 : -1);
    const auto compute_tile = [&](int tile) {
        if (!wact || tile < wt0 || tile > wt1) return;

        v8f32 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(BASALT_HIP_GFX11)
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ks = 0; ks < KS; ++ks) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            const __half* kp = Kt + (size_t) l_row * kHipKLd + ks * 16 + half * 8;
            const uint4 kv = *reinterpret_cast<const uint4*>(kp);
            vf16 kf;
            __builtin_memcpy(&kf, &kv, 16);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf[ks], s);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, ql[ks], s);
#elif defined(BASALT_HIP_GFX103)
            using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
            v2f16 qfv[8], qlv[8];
            __builtin_memcpy(qfv, &qf[ks], 32);
            __builtin_memcpy(qlv, &ql[ks], 32);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_row = half + 2 * i;
                const __half* kp = Kt + (size_t) k_row * kHipKLd + ks * 16;
                const uint4 kv0 = *reinterpret_cast<const uint4*>(kp);
                const uint4 kv1 = *reinterpret_cast<const uint4*>(kp + 8);
                v2f16 kv[8];
                __builtin_memcpy(&kv[0], &kv0, 16);
                __builtin_memcpy(&kv[4], &kv1, 16);
                float acc = s[i];
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) acc = __builtin_amdgcn_fdot2(kv[kk], qfv[kk], acc, false);
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) acc = __builtin_amdgcn_fdot2(kv[kk], qlv[kk], acc, false);
                s[i] = acc;
            }
#else
            const __half* kp = Kt + (size_t) l_row * kHipKLd + ks * 16;
            const uint4 kpair[2] = {*reinterpret_cast<const uint4*>(kp), *reinterpret_cast<const uint4*>(kp + 8)};
            vf16 kf;
            __builtin_memcpy(&kf, kpair, 32);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[ks], s);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, ql[ks], s);
#endif
        }

        float mx = -INFINITY;
#if defined(__gfx1200__) || defined(__gfx1201__)
        const int ki0 = half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = tile * kDecKeys + ki0 + i;
            const bool ok = key >= rlo && key <= rhi;
            s[i] = ok ? s[i] * kLog2e : -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) return;
        const float mn = active ? fmaxf(m, mx) : m;
        const float corr = (!active || mn == -INFINITY) ? 1.f : exp2f(m - mn);
        vf16 pf;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float pv = (!active || s[i] == -INFINITY) ? 0.f : exp2f(s[i] - mn);
            sum += pv;
            pf[i] = static_cast<_Float16>(__float2half_rn(pv));
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (active) {
            l = l * corr + sum;
            m = mn;
            if (corr != 1.f) {
#pragma unroll
                for (int dt = 0; dt < KS; ++dt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[dt][i] *= corr;
            }
        }
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
            const int d_row = dt * 16 + l_row;
            const uint4 vv = *reinterpret_cast<const uint4*>(Vt + (size_t) d_row * kHipVLd + half * 8);
            vf16 vf_a;
            __builtin_memcpy(&vf_a, &vv, 16);
            o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf_a, pf, o[dt]);
        }
#else
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ki = half + 2 * i;
            const int key = tile * kDecKeys + ki;
            const bool ok = key >= rlo && key <= rhi;
            v[i] = ok ? s[i] * kLog2e : -INFINITY;
            mx = fmaxf(mx, v[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) return;
        const float mn = active ? fmaxf(m, mx) : m;
        const float corr = (!active || mn == -INFINITY) ? 1.f : exp2f(m - mn);
        float p_val[8], sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p_val[i] = (!active || v[i] == -INFINITY) ? 0.f : exp2f(v[i] - mn);
            sum += p_val[i];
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
        vf16 pf;
        uint32_t my_h2[4], ot_h2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) my_h2[i] = pack_h2(p_val[2 * i], p_val[2 * i + 1]);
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
        __builtin_memcpy(&pf, p_reg, 32);

        const bool partial = active && (tile * kDecKeys < rlo || tile * kDecKeys + kDecKeys - 1 > rhi);
        const bool any_full = __any_sync(0xffffffffu, active && !partial);
        if (any_full) {
#if defined(BASALT_HIP_GFX103)
            using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
            v2f16 pf_v[8];
            __builtin_memcpy(pf_v, &pf, 32);
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
                v8f32 o_next = o[dt];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d_i = dt * 16 + half + 2 * i;
                    const __half* vp = Vt + (size_t) d_i * kHipVLd;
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
                const __half* vp = Vt + (size_t) d_row * kHipVLd;
                const uint4 vpair[2] = {*reinterpret_cast<const uint4*>(vp), *reinterpret_cast<const uint4*>(vp + 8)};
                vf16 vf_a;
                __builtin_memcpy(&vf_a, vpair, 32);
                const v8f32 o_next = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf_a, pf, o[dt]);
                if (active && !partial) o[dt] = o_next;
            }
#endif
        }
        if (__any_sync(0xffffffffu, partial)) {
            if (partial) {
                const int k_lo = max(0, rlo - tile * kDecKeys);
                const int k_hi = min(kDecKeys - 1, rhi - tile * kDecKeys);
                for (int k = k_lo; k <= k_hi; ++k) {
                    const float pk = static_cast<float>(pf[k]);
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
    };

    // Shared prefix loop: all RG rows share one cooperative load_tile_row per tile.
    for (int tile = t0; tile <= t_shared_end; ++tile) {
        if (tile > t0) lds_sync();
        load_tile_row(tile, nullptr, kmax);
        lds_sync();
        compute_tile(tile);
    }
    // Tree tail loop (<= 2 boundary/tree tiles): load each active row's tree tile into the same Kt/Vt buffer (0 extra LDS).
    for (int tile = max(t0, t_shared_end + 1); tile <= t1; ++tile) {
        for (int j = 0; j < RG && r0 + j < rows; ++j) {
            const Split sp_j = split_of(a.pos[r0 + j], W);
            if (ch >= sp_j.chunks) continue;
            const int lo_j = (int) (sp_j.lo + ch * sp_j.len);
            const int hi_j = (int) min(sp_j.lo + (ch + 1) * sp_j.len, sp_j.lo + sp_j.n) - 1;
            if (tile < lo_j / kDecKeys || tile > hi_j / kDecKeys) continue;
            lds_sync();
            load_tile_row(tile, a.tree + (size_t) (r0 + j) * kTreeSlots, hi_j);
            lds_sync();
            if (rg == j) compute_tile(tile);
        }
    }

    if (rok && wact) {
        const size_t at = ((size_t) rrow * sh.n_head + rhead) * kMaxChunks + ch;
        float* out = a.out + at * HD;
        if (half == 0)
            *reinterpret_cast<float2*>(a.out + part_ml(rows, sh.n_head) + 2 * at) = make_float2(m * 0.6931471805599453f, l);
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
            const int d0 = dt * 16 + half * 8;
            *reinterpret_cast<float4*>(out + d0) = make_float4(o[dt][0], o[dt][1], o[dt][2], o[dt][3]);
            *reinterpret_cast<float4*>(out + d0 + 4) = make_float4(o[dt][4], o[dt][5], o[dt][6], o[dt][7]);
        }
#else
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) out[dt * 16 + half + 2 * i] = o[dt][i];
        }
#endif
    }
}

template <int RG, int KF>
void launch_kf(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    static_assert(kHipSmemBytes <= 64 * 1024, "fits in 64 KiB LDS");
    const auto kernel = attn_mma_hip_kernel<RG, KF>;
    (void) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kHipSmemBytes);
    bk::launch_pdl(kernel, grid, dim3(RG * 32), kHipSmemBytes, st, a, rows);
}
#else
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// KF: the cache format (KvType). An fp16 cache's rows go straight into the tiles (cp.async), a tile ahead; an E4M3 or
// int8 one's raw rows are staged two tiles ahead and converted to fp16 tiles one tile ahead, so a tile costs one barrier
// either way. A one-row block (RG 1) over an E4M3 or int8 cache stages its raw rows a tile ahead and converts
// each key and value as its fragment reads it, the conversion of the tiles' (so the same fp16 values reach the tensor
// cores): a third of the shared memory, so an SM holds a few times the blocks.
template <int RG, int KF, int kKeys = kDecKeys>
__global__ void __launch_bounds__((Cfg<RG, kKeys>::kThreads), 1) attn_mma_kernel(MmaArgs a, int rows) {
    using C = Cfg<RG, kKeys>;
    using R = RawLayout<RG, KF, kKeys>;
    constexpr int KS = HD / 16, NT = HD / 8;   // 16-dim steps and 8-dim output tiles
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int W = sh.window;
    // RG rows of one segment a block (a warp a row), chunk ch of each: the tiles of their keys' union [kmin, kmax] staged
    // once, each warp computing its own row's tiles as a block of one row would
    const int r0 = (blockIdx.y / sh.n_kv) * RG;
    const int h = blockIdx.y % sh.n_kv, ch = blockIdx.x;
    int kmin = INT_MAX, kmax = -1, wlo = 0, whi = -1, w0_min = INT_MAX;
    for (int j = 0; j < RG && r0 + j < rows; ++j) {
        const Split sp = split_of(a.pos[r0 + j], W);
        if (ch >= sp.chunks) continue;
        const int lo = (int) (sp.lo + ch * sp.len), hi = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (a.tree) w0_min = min(w0_min, a.tree[(size_t) (r0 + j) * kTreeSlots]);
        if (j == rg) wlo = lo, whi = hi;
    }
    if (kmax < 0) return;
    const int r = r0 + rg < rows ? r0 + rg : r0;
    const bool wact = r0 + rg < rows && whi >= 0;   // this warp's row has this chunk
    const int wt0 = wlo / kKeys, wt1 = whi / kKeys;   // and these tiles of it
    const SegKv cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, r) : 0];
    // this thread's rows g and g + 8 of the group: (query head, row) and their keys [rlo, rhi]; a padding row reads a
    // real one and is not stored
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = g + 8 * e;
        rok[e] = rr < G;
        rrow[e] = r;
        rhead[e] = h * G + (rok[e] ? rr : 0);
        rlo[e] = wlo, rhi[e] = whi;
    }
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    // the queries as A fragments: 8 steps of 16 dims, as two fp16 terms (the rounding and what it leaves), so the scores
    // keep the fp32 queries' precision
    unsigned qf[KS][4], ql[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qf[ks][r] = rok[e] ? *reinterpret_cast<const unsigned*>(&hi) : 0u;
            const float2 hv = __half22float2(hi);
            ql[ks][r] = rok[e] ? pack_h2(v.x - hv.x, v.y - hv.y) : 0u;
        }

    constexpr bool kDirect = KF == (int) KvType::F16;
    const int32_t* tt = a.tree ? a.tree + (size_t) rrow[0] * kTreeSlots : nullptr;   // a one-row block's tree
    const auto cell_of = [&](int key) { return tree_cell(tt, key) % cache.cap; };
    const auto stage_tiles = [&](int tile, int buf) {   // fp16: the rows into the tiles
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        __half* kt = reinterpret_cast<__half*>(sm + buf * C::kTile);
        for (int i = tid; i < n; i += C::kThreads) {
            const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const __half* src = static_cast<const __half*>(isv ? cache.v : cache.k) +
                                kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, h, HD, 2) + 8 * c;
            cp16(kt + (isv ? kKeys * C::kLd : 0) + j * C::kLd + 8 * c, src, ok);
        }
    };
    // E4M3, int8: the codes (and scales) of a tile's key and value rows as stored
    const auto stage_raw = [&](int tile, int buf) {
        if constexpr (KF == (int) KvType::N4) {   // NVFP4: a row's 64 code bytes of head h, then its 8 scale bytes, in a 128-byte raw row
            constexpr int per_row = HD / 32, n = 2 * kKeys * per_row;
            constexpr int64_t head_bytes = HD / 2;
            uint8_t* raw = sm + R::kOff + buf * R::kStage;
            for (int i = tid; i < n; i += C::kThreads) {
                const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
                const int key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                     kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, h, (int) head_bytes, 1) + 16 * c;
                cp16(raw + (isv * kKeys + j) * R::kRow + 16 * c, src, ok);
            }
            for (int i = tid; i < 2 * kKeys; i += C::kThreads) {
                const int isv = i >= kKeys, j = isv ? i - kKeys : i, key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                     kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, 0, (int) head_bytes, 1) +
                                     (int64_t) sh.n_kv * head_bytes + h * (HD / kKvGroup4);
                cp8(raw + i * R::kRow + (int) head_bytes, src, ok);
            }
            return;
        }
        constexpr int per_row = HD / 16, n = 2 * kKeys * per_row, ng = HD / kKvGroup;
        uint8_t* raw = sm + R::kOff + buf * R::kStage;
        for (int i = tid; i < n; i += C::kThreads) {
            const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                 kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, h, HD, 1) + 16 * c;
            cp16(raw + (isv * kKeys + j) * R::kRow + 16 * c, src, ok);
        }
        if constexpr (KF == (int) KvType::I8) {   // each row's ng scales of head h: 4 bytes a row (ng = 2)
            static_assert(HD / kKvGroup == 2, "a row's scales in one 4-byte copy");
            for (int i = tid; i < 2 * kKeys; i += C::kThreads) {
                const int isv = i >= kKeys, j = isv ? i - kKeys : i, key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                     kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, 0, HD, 1) + (int64_t) sh.n_kv * HD +
                                     h * ng * 2;
                cp4(raw + R::kCodes + i * ng * 2, src, ok);
            }
        }
    };
    // raw stage `from` into tile stage `to` (rows outside the keys are zero)
    const auto convert = [&](int from, int to) {
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        const uint8_t* raw = sm + 2 * C::kTile + from * C::kRaw;
        __half* kt = reinterpret_cast<__half*>(sm + to * C::kTile);
        for (int i = tid; i < n; i += C::kThreads) {
            const int r = i / per_row, c = i - r * per_row;   // r: key rows then value rows
            if constexpr (KF == (int) KvType::N4) {
                const uint4 o4 = kv4_decode8(*reinterpret_cast<const uint32_t*>(raw + r * HD + 4 * c), raw[r * HD + HD / 2 + c / 2]);
                *reinterpret_cast<uint4*>(kt + r * C::kLd + 8 * c) = o4;
                continue;
            }
            const uint2 w2 = *reinterpret_cast<const uint2*>(raw + r * HD + 8 * c);
            const unsigned w[2] = {w2.x, w2.y};
            __half2 o2[4];
            if constexpr (KF == (int) KvType::F8) {
#pragma unroll
                for (int k = 0; k < 4; ++k) o2[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[k >> 1] >> (16 * (k & 1))), __NV_E4M3));
            } else {
                const float sc = __half2float(reinterpret_cast<const __half*>(raw + C::kRawCodes)[r * (HD / kKvGroup) + (8 * c) / kKvGroup]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const unsigned u = w[k >> 1] >> (16 * (k & 1));
                    o2[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
                }
            }
            *reinterpret_cast<uint4*>(kt + r * C::kLd + 8 * c) = *reinterpret_cast<const uint4*>(o2);
        }
    };

    // R::kFrag: raw row r's (keys, then values) codes at byte d and d + 1 as two fp16 values, as convert makes them; a
    // value row pair (r, r + 1) at byte d likewise
    const auto conv2 = [&](const uint8_t* raw, int r0, int d0, int r1, int d1) -> unsigned {
        const unsigned u0 = raw[r0 * R::kRow + d0], u1 = raw[r1 * R::kRow + d1];
        if constexpr (KF == (int) KvType::F8) {
            const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u0 | (u1 << 8)), __NV_E4M3));
            return *reinterpret_cast<const unsigned*>(&h2);
        } else {
            const __half* sc = reinterpret_cast<const __half*>(raw + R::kCodes);
            const float s0 = __half2float(sc[r0 * (HD / kKvGroup) + d0 / kKvGroup]);
            const float s1 = __half2float(sc[r1 * (HD / kKvGroup) + d1 / kKvGroup]);
            return pack_h2((float) (int8_t) u0 * s0, (float) (int8_t) u1 * s1);
        }
    };

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

    // the tile's scores (keys at Kt) into s, then (soft_pv) the online softmax and its values (at Vt) into o; R::kFrag:
    // Kt and Vt both point at the tile's raw stage
    const auto qk = [&](const __half* Kt, float (&s)[kKeys / 8][4]) {
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < HD / 16; ++ks) {
                unsigned b0, b1, b2, b3;
                if constexpr (R::kFrag) {   // ldmatrix's fragments: key g (and 8 + g), dims 2t, 2t + 1 (and 8 more)
                    const uint8_t* Rt = reinterpret_cast<const uint8_t*>(Kt);
                    const int k0 = kb * 16 + g, d = ks * 16 + 2 * t;
                    b0 = conv2(Rt, k0, d, k0, d + 1), b1 = conv2(Rt, k0, d + 8, k0, d + 9);
                    b2 = conv2(Rt, k0 + 8, d, k0 + 8, d + 1), b3 = conv2(Rt, k0 + 8, d + 8, k0 + 8, d + 9);
                } else {
                    ldsm_x4(b0, b1, b2, b3, Kt + (kb * 16 + (lane & 7) + ((lane >> 4) << 3)) * C::kLd + ks * 16 + ((lane >> 3) & 1) * 8);
                }
                mma16816(s[2 * kb], qf[ks], b0, b1);
                mma16816(s[2 * kb + 1], qf[ks], b2, b3);
                mma16816(s[2 * kb], ql[ks], b0, b1);
                mma16816(s[2 * kb + 1], ql[ks], b2, b3);
            }
    };
    const auto soft_pv = [&](int tile, const float (&s)[kKeys / 8][4], const __half* Vt) {
        float p[2][kKeys / 8][2];   // [row e][n-tile][key]
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[kKeys / 8][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < kKeys / 8; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : exp2f(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < kKeys / 8; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < HD / 8; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {   // 16 keys a step
            const unsigned pa[4] = {pack_h2(p[0][2 * kb][0], p[0][2 * kb][1]), pack_h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    pack_h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), pack_h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < HD / 8; dt += 2) {
                unsigned b0, b1, b2, b3;
                if constexpr (R::kFrag) {   // the transposed fragments: keys 2t, 2t + 1 (and 8 more), dim g of tiles dt, dt + 1
                    const uint8_t* Rt = reinterpret_cast<const uint8_t*>(Vt);
                    const int v0 = kKeys + kb * 16 + 2 * t, d = dt * 8 + g;
                    b0 = conv2(Rt, v0, d, v0 + 1, d), b1 = conv2(Rt, v0 + 8, d, v0 + 9, d);
                    b2 = conv2(Rt, v0, d + 8, v0 + 1, d + 8), b3 = conv2(Rt, v0 + 8, d + 8, v0 + 9, d + 8);
                } else {
                    ldsm_x4_t(b0, b1, b2, b3, Vt + (kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * C::kLd + dt * 8 + (lane >> 4) * 8);
                }
                mma16816(o[dt], pa, b0, b1);
                mma16816(o[dt + 1], pa, b2, b3);
            }
        }
    };

    if constexpr (kDirect) {
        stage_tiles(t0, 0);
    } else if constexpr (R::kFrag) {
        stage_raw(t0, 0);
    } else {   // tile t0 converted, t0 + 1 staged
        stage_raw(t0, 0);
        cp_commit();
        cp_wait_all();
        __syncthreads();
        convert(0, 0);
        if (t0 < t1) stage_raw(t0 + 1, 1);
    }
    cp_commit();
    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = (int) ((tile - t0) & 1);
        cp_wait_all();
        __syncthreads();   // the tile is in (fp16: its rows; else converted, and the next one's raw rows); every warp is
                           // done with the last tile
        if constexpr (kDirect) {
            if (tile < t1) stage_tiles(tile + 1, buf ^ 1);
        } else if constexpr (R::kFrag) {
            if (tile < t1) stage_raw(tile + 1, buf ^ 1);
        } else if (tile < t1) {
            convert(buf ^ 1, buf ^ 1);
            if (tile + 1 < t1) stage_raw(tile + 2, buf);
        }
        cp_commit();
        if (!wact || tile < wt0 || tile > wt1) continue;   // another row's tile
        float s[kKeys / 8][4] = {};
        if constexpr (R::kFrag) {
            const __half* Rt = reinterpret_cast<const __half*>(sm + buf * R::kStage);
            qk(Rt, s);
            soft_pv(tile, s, Rt);
        } else {
            const __half* Kt = reinterpret_cast<const __half*>(sm + buf * C::kTile);
            qk(Kt, s);
            soft_pv(tile, s, Kt + kKeys * C::kLd);
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e] || !wact) continue;
        // the chunk's unnormalized output, its max (natural log units) and sum (attn_split.cuh)
        const size_t at = ((size_t) rrow[e] * sh.n_head + rhead[e]) * kMaxChunks + ch;
        float* out = a.out + at * HD + 2 * t;
        if (t == 0)
            *reinterpret_cast<float2*>(a.out + part_ml(rows, sh.n_head) + 2 * at) = make_float2(m[e] * 0.6931471805599453f, L);
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
    }
}

template <int RG, int KF>
void launch_kf(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    using C = Cfg<RG, kDecKeys>;
    const auto kernel = attn_mma_kernel<RG, KF>;
    const size_t smem = C::smem(KF == (int) KvType::F16, RawLayout<RG, KF, kDecKeys>::kFrag);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(kernel, grid, dim3(C::kThreads), smem, st, a, rows);
}
#endif

template <int RG>
void launch(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    if (a.kv_type == KvType::N4) launch_kf<RG, (int) KvType::N4>(a, rows, grid, st);
    else if (a.kv_type == KvType::F8) launch_kf<RG, (int) KvType::F8>(a, rows, grid, st);
    else if (a.kv_type == KvType::I8) launch_kf<RG, (int) KvType::I8>(a, rows, grid, st);
    else launch_kf<RG, (int) KvType::F16>(a, rows, grid, st);
}

void check_shape(const LayerShape& sh) {
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (sh.hd != HD || G < 1 || sh.n_head % sh.n_kv || G > kMaxGroup || (G & (G - 1)) || sh.rot < 0 || sh.rot > sh.hd / 2)
        throw std::invalid_argument("museglimmer attention: unsupported shape");
}

}  // namespace

void attn_chunks(const Attn& d, int rows, cudaStream_t st) {
    check_shape(d.sh);
    MmaArgs a;
    a.q = d.q, a.pos = d.pos, a.sh = d.sh, a.kv = d.kv, a.kv_type = d.kv_type, a.tree = d.tree;
    a.out = d.scratch;
    const int64_t keys = d.sh.window > 0 && d.max_keys > d.sh.window ? d.sh.window : d.max_keys;
    // a window's rows share their tiles: kDecRows (or 8/16 on HIP) rows of one segment a block (including tree prefix sharing)
#if defined(__HIPCC__)
    const int rg = (rows > 1 && d.kv.at.n == 0) ? (rows > 8 ? 16 : rows > 4 ? 8 : kDecRows) : 1;
    const dim3 grid((unsigned) chunk_bound(keys), (unsigned) ((rows + rg - 1) / rg * d.sh.n_kv));
    if (rg == 16) launch<16>(a, rows, grid, st);
    else if (rg == 8) launch<8>(a, rows, grid, st);
    else if (rg > 1) launch<kDecRows>(a, rows, grid, st);
    else launch<1>(a, rows, grid, st);
#else
    const int rg = rows > 1 && !d.tree && d.kv.at.n == 0 ? kDecRows : 1;
    const dim3 grid((unsigned) chunk_bound(keys), (unsigned) ((rows + rg - 1) / rg * d.sh.n_kv));
    if (rg > 1) launch<kDecRows>(a, rows, grid, st);
    else launch<1>(a, rows, grid, st);
#endif
    check("attn_chunks");
}

}  // namespace basalt::models::museglimmer
