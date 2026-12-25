// src/models/museglimmer/kernels/stq_prompt_mxfp8.cu - Blackwell sm_120 MXFP8 (kind::mxf8f6f4.m16n8k32) prompt path
// for Muse Glimmer's dense STQ-Trellis (PAIR1) projections:
//   - PAIR1 -> MXFP8 (E4M3 + UE8M0 per 32 K) strip dequantization into existing aliased prompt scratch (0 B extra VRAM)
//   - Row-invariant 128x128x128 double-buffered cp.async.cg MXFP8 tensor-core GEMM (FP32 accum, full 4x Blackwell rate)
//     with fused output Hadamard-128 * svh epilogue reusing dead K-loop SMEM (zero extra global round-trip)
//   - Fused FP32 RMS norm + gate/up input Hadamard-128 + MXFP8 quantization (zero [M][E] normed FP32 write/read)
//   - SwiGLU + fused down input Hadamard-128 + MXFP8 quantization
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer::stq_detail {
namespace {

namespace bk = basalt::kernels;

#if defined(BASALT_BACKEND_HIP)
constexpr int kMxBT = 64;
constexpr int kMxBR = 128;
constexpr int kMxBK = 128;
constexpr int kMxNS = 1;
constexpr int kMxThreads = 256;
constexpr int kMxStageACodes = kMxBT * kMxBK;                  // 8192 B
constexpr int kMxStageAScales = kMxBT * 4;                     // 256 B
constexpr int kMxStageBCodes = kMxBR * kMxBK;                  // 16384 B
constexpr int kMxStageBScales = kMxBR * 4;                     // 512 B
constexpr int kMxStageCodes = kMxStageBCodes;
constexpr int kMxStageABytes = kMxStageACodes + kMxStageAScales; // 8448 B
constexpr int kMxStageBBytes = kMxStageBCodes + kMxStageBScales; // 16896 B
constexpr int kMxStageBytes = kMxStageBBytes;
constexpr int kMxSmemBytes = kMxStageABytes + kMxStageBBytes;    // 25344 B (2 blk/CU on gfx1201!)
static_assert(kMxSmemBytes >= 32 * 128 * 4 + 2 * 128 * 4, "half-tile epilogue Hadamard staging must fit in K-loop LDS");
#else
constexpr int kMxBT = 128;
constexpr int kMxBR = 128;
constexpr int kMxBK = 128;
constexpr int kMxNS = 2;
constexpr int kMxThreads = 256;
constexpr int kMxStageCodes = kMxBT * kMxBK;                  // 16384 B
constexpr int kMxStageScales = kMxBT * 4;                     // 512 B (4 UE8M0 per row)
constexpr int kMxStageBytes = kMxStageCodes + kMxStageScales; // 16896 B
constexpr int kMxSmemBytes = kMxNS * 2 * kMxStageBytes;       // 67584 B (CUDA)
static_assert(kMxSmemBytes >= 128 * 128 * 4 + 2 * 128 * 4, "epilogue Hadamard staging must fit in K-loop SMEM");
#endif

void check_cuda_mx(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

#if !defined(BASALT_BACKEND_HIP)
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
#endif

__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#if defined(BASALT_BACKEND_HIP)
    basalt::gpu::ldmatrix_x4(r0, r1, r2, r3, p);
#else
    const unsigned addr = smem_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}

__device__ __forceinline__ void cp_async_ca_4(void* dst, const void* src) {
#if defined(BASALT_BACKEND_HIP)
    basalt::gpu::cp_sync_4(dst, src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
#endif
}

__device__ __forceinline__ int sw128(int row, int byte) { return row * kMxBK + (byte ^ ((row & 7) << 4)); }

#if defined(BASALT_BACKEND_HIP)
__device__ __forceinline__ float ue8m0_to_f32(uint32_t sb) {
    return sb == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(sb << 23);
}
#endif

template<int KS>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
#if defined(BASALT_BACKEND_HIP)
    const int lane = (int) threadIdx.x & 31;
    const float sa_lane = ue8m0_to_f32((sfa >> (KS * 8)) & 0xFFu);
    const float sb_lane = ue8m0_to_f32((sfb >> (KS * 8)) & 0xFFu);
    const float sa0 = __shfl_sync(0xffffffffu, sa_lane, (lane & ~3) | 0);
    const float sa1 = __shfl_sync(0xffffffffu, sa_lane, (lane & ~3) | 1);
    const int col0 = (lane & 3) * 2;
    const float sb0 = __shfl_sync(0xffffffffu, sb_lane, col0 * 4);
    const float sb1 = __shfl_sync(0xffffffffu, sb_lane, (col0 + 1) * 4);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    basalt::gpu::mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a[0], a[1], a[2], a[3], b0, b1);
    c[0] = fmaf(d0, sa0 * sb0, c[0]);
    c[1] = fmaf(d1, sa0 * sb1, c[1]);
    c[2] = fmaf(d2, sa1 * sb0, c[2]);
    c[3] = fmaf(d3, sa1 * sb1, c[3]);
#else
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#endif
}

__device__ __forceinline__ void ue8m0_from_amax(float amax, uint8_t& sb, float& inv) {
    sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
}

// Quantizes 128 contiguous floats held by a 128-thread group (4 warps = 4 MXFP8 32-element blocks) into coalesced
// E4M3 codes (32 x uint32_t stores) and 4 UE8M0 scales (1 x uint32_t store). `sbuf` holds 128 bytes + 4 bytes/group.
__device__ __forceinline__ void quant128_mxfp8(float v, uint8_t* sbuf, uint8_t* codes, uint8_t* scales,
                                               size_t row, int K, int blk, int i128) {
    const int w = i128 >> 5, lane = i128 & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    uint8_t sb;
    float inv;
    ue8m0_from_amax(amax, sb, inv);
    const uint8_t code = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    sbuf[i128] = code;
    if (lane == 0) sbuf[128 + w] = sb;
    __syncthreads();
    if (i128 < 32) {
        reinterpret_cast<uint32_t*>(codes + row * (size_t) K + (size_t) blk * kHad)[i128] =
            reinterpret_cast<const uint32_t*>(sbuf)[i128];
    }
    if (i128 == 0) {
        *reinterpret_cast<uint32_t*>(scales + row * (size_t) (K >> 5) + (size_t) blk * 4) =
            *reinterpret_cast<const uint32_t*>(sbuf + 128);
    }
    __syncthreads();
}

// ---- Stage 1a: input Hadamard-128 + MXFP8 quantize (single matrix or dual gate+up) -----------------------------------

__global__ void __launch_bounds__(kHad) stq_prompt_mxfp8_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                                   const uint16_t* suh1, uint8_t* codes,
                                                                   uint8_t* scales, int K, int M) {
    __shared__ float sm[kHad];
    alignas(16) __shared__ uint8_t sbuf[132];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    quant128_mxfp8(v, sbuf, codes, scales, (size_t) m * (size_t) M + (size_t) t, K, b, i128);
}

// ---- Stage 1b (Stage-3 fusion): FP32 RMS norm + gate/up Hadamard-128 + MXFP8 quantize in ONE pass --------------------
// 1024 threads/token = 8 groups of 128 threads; each group owns whole 128-element Hadamard blocks so zero [M][E]
// normed FP32 buffer is ever written or read back.

constexpr int kNormMxThreads = 1024;
constexpr int kNormMxHeld = 8;

__global__ void __launch_bounds__(kNormMxThreads) stq_prompt_norm_mxfp8_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    uint8_t* codes, uint8_t* scales, int K, int M) {
    __shared__ float part[kNormMxThreads / 32];
    __shared__ float inv_s;
    __shared__ float sm[8][kHad];
    alignas(16) __shared__ uint8_t sbuf[8][136];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;

    float xv[kNormMxHeld];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kNormMxHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.0f;
        }
    }
    float wsum = ss;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
    if ((tid & 31) == 0) part[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < kNormMxThreads / 32; ++i) s += part[i];
        inv_s = 1.0f / sqrtf(s / (float) K + eps);
    }
    __syncthreads();
    const float inv_rms = inv_s;

    const int n_mat = suh1 ? 2 : 1;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.0f;
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.0f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float amax = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            uint8_t sb;
            float inv;
            ue8m0_from_amax(amax, sb, inv);
            sbuf[grp][i128] = (uint8_t) __nv_cvt_float_to_fp8(vh * inv, __NV_SATFINITE, __NV_E4M3);
            if (lane == 0) sbuf[grp][128 + w] = sb;
            __syncthreads();
            if (live) {
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                if (i128 < 32) {
                    reinterpret_cast<uint32_t*>(codes + row * (size_t) K + (size_t) blk * kHad)[i128] =
                        reinterpret_cast<const uint32_t*>(sbuf[grp])[i128];
                }
                if (i128 == 0) {
                    *reinterpret_cast<uint32_t*>(scales + row * (size_t) (K >> 5) + (size_t) blk * 4) =
                        *reinterpret_cast<const uint32_t*>(sbuf[grp] + 128);
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2a: PAIR1 -> MXFP8 (E4M3 + UE8M0) strip dequantization ----------------------------------------------------

struct DequantArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    uint8_t* w_codes;
    uint8_t* w_scales;
    int K, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
    int dst_m_off;   // first strip matrix of this launch (0; 1 for the up matrix of a mixed-rate dual)
};

template<int N>
struct StaticDqPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DequantArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DequantArgs&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynDqPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DequantArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DequantArgs& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

__device__ __forceinline__ void pack_row_mxfp8(uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
                                               uint8_t* dst32, uint8_t& sb_out, int tig) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    uint8_t sb;
    float inv;
    ue8m0_from_amax(amax, sb, inv);
    *reinterpret_cast<uint16_t*>(dst32 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 8 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 16 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 24 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3);
    if (tig == 0) sb_out = sb;
}

template<class Policy>
__global__ void __launch_bounds__(128) stq_dequant_pair1_mxfp8_kernel(DequantArgs a) {
    alignas(16) __shared__ uint8_t smem_w[4][16][32];   // 2 KiB
    alignas(4) __shared__ uint8_t smem_s[32][4];        // 128 B
    // Wait for any prior strip's GEMM to finish reading w_pool before overwriting w_codes/w_scales.
    bk::pdl_wait();
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int pb_strip = a.strip_rows / 32;
    const int m = (int) blockIdx.x / pb_strip;
    const int dst_m = a.dst_m_off + m;
    const int pb_local = (int) blockIdx.x % pb_strip;
    const int pb_global = (a.row0 >> 5) + pb_local;
    const int kt_n = a.K / 16;
    const int bk = 4 * (int) blockIdx.y + warp;
    const uint32_t* base = (m == 0 ? a.w0 : a.w1) + (size_t) pb_global * (size_t) kt_n * (size_t) n;
    const uint32_t* t0_base = base + (size_t) (2 * bk) * (size_t) n;
    const uint32_t* t1_base = base + (size_t) (2 * bk + 1) * (size_t) n;

    for (int bd = 0; bd < 2; ++bd) {
        const uint32_t* p0 = t0_base + bd * W;
        const uint32_t* p1 = t1_base + bd * W;
        uint32_t w0[LW::NW], af0[4], af1[4];
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p0 + lw.idx[j]);
        Policy::frag(lw, w0, a, af0);
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p1 + lw.idx[j]);
        Policy::frag(lw, w0, a, af1);

        pack_row_mxfp8(af0[0], af0[2], af1[0], af1[2], smem_w[warp][gid], smem_s[bd * 16 + gid][warp], tig);
        pack_row_mxfp8(af0[1], af0[3], af1[1], af1[3], smem_w[warp][gid + 8], smem_s[bd * 16 + gid + 8][warp], tig);
        __syncwarp();
        const int rl = lane >> 1, half16 = lane & 1;
        const size_t dst_row = (size_t) dst_m * (size_t) a.strip_rows + (size_t) (32 * pb_local + 16 * bd + rl);
        *reinterpret_cast<uint4*>(a.w_codes + dst_row * (size_t) a.K + (size_t) bk * 32 + (size_t) half16 * 16) =
            *reinterpret_cast<const uint4*>(&smem_w[warp][rl][half16 * 16]);
        __syncwarp();
    }
    __syncthreads();
    if (tx < 32) {
        const size_t dst_row = (size_t) dst_m * (size_t) a.strip_rows + (size_t) (32 * pb_local + tx);
        *reinterpret_cast<uint32_t*>(a.w_scales + dst_row * (size_t) (a.K >> 5) + (size_t) blockIdx.y * 4) =
            *reinterpret_cast<const uint32_t*>(smem_s[tx]);
    }
    bk::pdl_launch_dependents();
}

// ---- Stage 2b: Row-invariant MXFP8 (mxf8f6f4.m16n8k32) GEMM + fused output Hadamard-128 * svh epilogue ---------------

struct MxGemmArgs {
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const uint8_t* w_codes;
    const uint8_t* w_scales;
    const uint16_t* svh0;
    const uint16_t* svh1;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n_mat;
};

#if defined(BASALT_BACKEND_HIP)
__global__ void __launch_bounds__(kMxThreads, 2) stq_mxfp8_gemm_kernel(const MxGemmArgs a) {
#else
__global__ void __launch_bounds__(kMxThreads, 1) stq_mxfp8_gemm_kernel(const MxGemmArgs a) {
#endif
    extern __shared__ __align__(1024) uint8_t smem[];
    bk::pdl_wait();

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token halves (64 tok) x 4 row quarters (32 rows)
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    const int n_tiles = a.strip_rows / kMxBR;
    const int m = (int) blockIdx.x / n_tiles;
    const int block_n = (int) blockIdx.x % n_tiles;
    const int block_m = (int) blockIdx.y;
    const int nkt = a.K / kMxBK;
    const int ks_stride = a.K >> 5;

    const uint8_t* a_codes_m = a.a_codes + (size_t) m * (size_t) a.M * (size_t) a.K;
    const uint8_t* a_scales_m = a.a_scales + (size_t) m * (size_t) a.M * (size_t) ks_stride;
    const uint8_t* w_codes_m = a.w_codes + ((size_t) m * (size_t) a.strip_rows + (size_t) block_n * kMxBR) * (size_t) a.K;
    const uint8_t* w_scales_m = a.w_scales + ((size_t) m * (size_t) a.strip_rows + (size_t) block_n * kMxBR) * (size_t) ks_stride;

#if defined(BASALT_BACKEND_HIP)
    auto load_stage_hip = [&](int kt) {
        uint8_t* as = smem;
        uint8_t* bs = smem + kMxStageABytes;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * kMxThreads;
            const int r = idx >> 3, q = idx & 7;
            const int tok = min(block_m * kMxBT + r, a.M - 1);
            cp_async_cg_16(as + sw128(r, q << 4), a_codes_m + (size_t) tok * (size_t) a.K + (size_t) kt * kMxBK + (q << 4));
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * kMxThreads;
            const int r = idx >> 3, q = idx & 7;
            cp_async_cg_16(bs + sw128(r, q << 4), w_codes_m + (size_t) r * (size_t) a.K + (size_t) kt * kMxBK + (q << 4));
        }
        if (tid < kMxBT) {
            const int tok = min(block_m * kMxBT + tid, a.M - 1);
            cp_async_ca_4(as + kMxStageACodes + tid * 4, a_scales_m + (size_t) tok * (size_t) ks_stride + (size_t) kt * 4);
        } else if (tid < kMxBT + kMxBR) {
            const int r = tid - kMxBT;
            cp_async_ca_4(bs + kMxStageBCodes + r * 4, w_scales_m + (size_t) r * (size_t) ks_stride + (size_t) kt * 4);
        }
    };
#else
    auto load_stage = [&](int stage, int kt) {
        uint8_t* as = smem + stage * kMxStageBytes;
        uint8_t* bs = smem + kMxNS * kMxStageBytes + stage * kMxStageBytes;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * kMxThreads;
            const int r = idx >> 3, q = idx & 7;
            const int tok = min(block_m * kMxBT + r, a.M - 1);
            cp_async_cg_16(as + sw128(r, q << 4), a_codes_m + (size_t) tok * (size_t) a.K + (size_t) kt * kMxBK + (q << 4));
            cp_async_cg_16(bs + sw128(r, q << 4), w_codes_m + (size_t) r * (size_t) a.K + (size_t) kt * kMxBK + (q << 4));
        }
        if (tid < kMxBT) {
            const int tok = min(block_m * kMxBT + tid, a.M - 1);
            cp_async_ca_4(as + kMxStageCodes + tid * 4, a_scales_m + (size_t) tok * (size_t) ks_stride + (size_t) kt * 4);
        } else {
            const int r = tid - kMxBT;
            cp_async_ca_4(bs + kMxStageCodes + r * 4, w_scales_m + (size_t) r * (size_t) ks_stride + (size_t) kt * 4);
        }
    };
#endif

#if defined(BASALT_HIP_GFX12)
    // Native RDNA4 (gfx12) 16x16x16 FP8 WMMA, 64x128 tile (25.3 KiB LDS -> 2 blocks/CU).
    // Per warp: 2 token tiles (32 tok) x 2 weight-row tiles (32 rows) = 32 VGPR acc (0 spills, high occupancy!).
    const int l_r = lane & 15, l_h = lane >> 4;
    basalt::gpu::wmma_v8f32 acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) acc[mt][nt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        load_stage_hip(kt);
        __syncthreads();
        const uint8_t* as = smem;
        const uint8_t* bs = smem + kMxStageABytes;
        const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kMxStageACodes);
        const uint32_t* bsc = reinterpret_cast<const uint32_t*>(bs + kMxStageBCodes);

        const uint32_t sfb_u0 = bsc[warp_n * 32 + l_r];
        const uint32_t sfb_u1 = bsc[warp_n * 32 + 16 + l_r];

#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int shift = ks * 8;
            const int kb0 = ks * 32 + 8 * l_h;
            const int kb1 = kb0 + 16;
            const int wr0 = warp_n * 32 + l_r;
            const int wr1 = wr0 + 16;
            {
                const int eb0 = (int) ((sfb_u0 >> shift) & 0xFFu) - 254;
                const uint2 v0 = *reinterpret_cast<const uint2*>(bs + sw128(wr0, kb0));
                const uint2 v1 = *reinterpret_cast<const uint2*>(bs + sw128(wr0, kb1));
                const basalt::gpu::wmma_v2i32 vb0 = {(int) v0.x, (int) v0.y};
                const basalt::gpu::wmma_v2i32 vb1 = {(int) v1.x, (int) v1.y};
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int tok_r = warp_m * 32 + mt * 16 + l_r;
                    const uint2 u0 = *reinterpret_cast<const uint2*>(as + sw128(tok_r, kb0));
                    const uint2 u1 = *reinterpret_cast<const uint2*>(as + sw128(tok_r, kb1));
                    basalt::gpu::wmma_v8f32 d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({(int) u0.x, (int) u0.y}, vb0, d);
                    d = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({(int) u1.x, (int) u1.y}, vb1, d);
                    const int abase = warp_m * 32 + mt * 16 + 8 * l_h;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        acc[mt][0][r] += __builtin_amdgcn_ldexpf(d[r], (int) ((asc[abase + r] >> shift) & 0xFFu) + eb0);
                }
            }
            {
                const int eb1 = (int) ((sfb_u1 >> shift) & 0xFFu) - 254;
                const uint2 v0 = *reinterpret_cast<const uint2*>(bs + sw128(wr1, kb0));
                const uint2 v1 = *reinterpret_cast<const uint2*>(bs + sw128(wr1, kb1));
                const basalt::gpu::wmma_v2i32 vb0 = {(int) v0.x, (int) v0.y};
                const basalt::gpu::wmma_v2i32 vb1 = {(int) v1.x, (int) v1.y};
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int tok_r = warp_m * 32 + mt * 16 + l_r;
                    const uint2 u0 = *reinterpret_cast<const uint2*>(as + sw128(tok_r, kb0));
                    const uint2 u1 = *reinterpret_cast<const uint2*>(as + sw128(tok_r, kb1));
                    basalt::gpu::wmma_v8f32 d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({(int) u0.x, (int) u0.y}, vb0, d);
                    d = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12({(int) u1.x, (int) u1.y}, vb1, d);
                    const int abase = warp_m * 32 + mt * 16 + 8 * l_h;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        acc[mt][1][r] += __builtin_amdgcn_ldexpf(d[r], (int) ((asc[abase + r] >> shift) & 0xFFu) + eb1);
                }
            }
        }
        __syncthreads();
    }

    bk::pdl_launch_dependents();

    const int grp = tid >> 7, i128 = tid & 127;
    const uint16_t* svh_m = m == 0 ? a.svh0 : a.svh1;
    const float sv = svh_m ? __half2float(__ushort_as_half(svh_m[a.row0 + block_n * 128 + i128])) : 1.0f;
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int col_out = block_n * 128 + i128;
    float* out_sm = reinterpret_cast<float*>(smem);
    float* fw_sm = reinterpret_cast<float*>(smem + 32 * 128 * sizeof(float));
    float* my_fw = fw_sm + grp * 128;
    for (int half = 0; half < 2; ++half) {
        if (warp_m == half) {
            const int lr0 = warp_n * 32 + l_r;
            const int lr1 = lr0 + 16;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int lt_base = mt * 16 + 8 * l_h;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    out_sm[(lt_base + r) * 128 + lr0] = acc[mt][0][r];
                    out_sm[(lt_base + r) * 128 + lr1] = acc[mt][1][r];
                }
            }
        }
        __syncthreads();
        const int base_t = half * 32;
        const int lim = min(32, max(0, a.M - (block_m * kMxBT + base_t)));
        const int n_it = (lim + 1) >> 1;
        for (int it = 0; it < n_it; ++it) {
            const int lt = 2 * it + grp;
            float v = out_sm[lt * 128 + i128];
            if (svh_m) v = fwht128(v, my_fw, i128) * sv;
            const int gt = block_m * kMxBT + base_t + lt;
            if (gt < a.M) om[(size_t) gt * (size_t) a.ld_y + (size_t) col_out] = v;
        }
        __syncthreads();
    }
#else
#if defined(BASALT_BACKEND_HIP)
    float acc[2][4][4] = {};
#else
    float acc[4][4][4] = {};
    if (nkt > 0) {
        load_stage(0, 0);
        cp_async_commit();
    }
#endif

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
#if defined(BASALT_BACKEND_HIP)
        load_stage_hip(kt);
        __syncthreads();
        const uint8_t* as = smem;
        const uint8_t* bs = smem + kMxStageABytes;
        const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kMxStageACodes);
        const uint32_t* bsc = reinterpret_cast<const uint32_t*>(bs + kMxStageBCodes);
        constexpr int kMt = 2;
        constexpr int kWmStride = 32;
#else
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int st = kt & 1;
        const uint8_t* as = smem + st * kMxStageBytes;
        const uint8_t* bs = smem + kMxNS * kMxStageBytes + st * kMxStageBytes;
        const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kMxStageCodes);
        const uint32_t* bsc = reinterpret_cast<const uint32_t*>(bs + kMxStageCodes);
        constexpr int kMt = 4;
        constexpr int kWmStride = 64;
#endif

        unsigned sfa[kMt], sfb[4];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) sfa[mt] = asc[warp_m * kWmStride + mt * 16 + sfa_row];
#pragma unroll
        for (int r = 0; r < 4; ++r) sfb[r] = bsc[warp_n * 32 + r * 8 + group];

        auto step = [&]<int KS>() {
            unsigned af[kMt][4];
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                      as + sw128(warp_m * kWmStride + mt * 16 + a_row, KS * 32 + a_col));
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = warp_n * 32 + r * 8 + group;
                const unsigned b0 = *reinterpret_cast<const uint32_t*>(bs + sw128(sr, KS * 32 + 4 * tig));
                const unsigned b1 = *reinterpret_cast<const uint32_t*>(bs + sw128(sr, KS * 32 + 16 + 4 * tig));
#pragma unroll
                for (int mt = 0; mt < kMt; ++mt) mma_mxfp8<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
        __syncthreads();
    }

    // Signal dependents only after the K-loop so multi-wave GEMMs never lose SM slots to waiting consumers.
    bk::pdl_launch_dependents();

    // Fused epilogue: scatter tokens x 128 rows into dead K-loop SMEM, apply exact fwht128 * svh, coalesced store.
    const int grp = tid >> 7, i128 = tid & 127;
    const uint16_t* svh_m = m == 0 ? a.svh0 : a.svh1;
    const float sv = svh_m ? __half2float(__ushort_as_half(svh_m[a.row0 + block_n * 128 + i128])) : 1.0f;
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int col_out = block_n * 128 + i128;
#if defined(BASALT_BACKEND_HIP)
    float* out_sm = reinterpret_cast<float*>(smem);
    float* fw_sm = reinterpret_cast<float*>(smem + 32 * 128 * sizeof(float));
    float* my_fw = fw_sm + grp * 128;
    for (int half = 0; half < 2; ++half) {
        if (warp_m == half) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int lt0 = mt * 16 + group;
                const int lt1 = lt0 + 8;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int lr0 = warp_n * 32 + r * 8 + 2 * tig;
                    out_sm[lt0 * 128 + lr0] = acc[mt][r][0];
                    out_sm[lt0 * 128 + lr0 + 1] = acc[mt][r][1];
                    out_sm[lt1 * 128 + lr0] = acc[mt][r][2];
                    out_sm[lt1 * 128 + lr0 + 1] = acc[mt][r][3];
                }
            }
        }
        __syncthreads();
        const int base_t = half * 32;
        const int lim = min(32, max(0, a.M - (block_m * kMxBT + base_t)));
        const int n_it = (lim + 1) >> 1;
        for (int it = 0; it < n_it; ++it) {
            const int lt = 2 * it + grp;
            float v = out_sm[lt * 128 + i128];
            if (svh_m) v = fwht128(v, my_fw, i128) * sv;
            const int gt = block_m * kMxBT + base_t + lt;
            if (gt < a.M) om[(size_t) gt * (size_t) a.ld_y + (size_t) col_out] = v;
        }
        __syncthreads();
    }
#else
    float* out_sm = reinterpret_cast<float*>(smem);
    float* fw_sm = reinterpret_cast<float*>(smem + 128 * 128 * sizeof(float));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int lt0 = warp_m * 64 + mt * 16 + group;
        const int lt1 = lt0 + 8;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int lr0 = warp_n * 32 + r * 8 + 2 * tig;
            out_sm[lt0 * 128 + lr0] = acc[mt][r][0];
            out_sm[lt0 * 128 + lr0 + 1] = acc[mt][r][1];
            out_sm[lt1 * 128 + lr0] = acc[mt][r][2];
            out_sm[lt1 * 128 + lr0 + 1] = acc[mt][r][3];
        }
    }
    __syncthreads();

    float* my_fw = fw_sm + grp * 128;
    const int lim = min(kMxBT, a.M - block_m * kMxBT);
    const int n_it = (lim + 1) >> 1;
    for (int it = 0; it < n_it; ++it) {
        const int lt = 2 * it + grp;
        float v = out_sm[lt * 128 + i128];
        if (svh_m) v = fwht128(v, my_fw, i128) * sv;
        const int gt = block_m * 128 + lt;
        if (gt < a.M) om[(size_t) gt * (size_t) a.ld_y + (size_t) col_out] = v;
    }
#endif
#endif
}

// ---- Stage 3: SwiGLU (inputs already Hadamard*svh from GEMM epilogue) + fused down Hadamard-128 + MXFP8 quant --------

__global__ void __launch_bounds__(kHad) stq_prompt_mxfp8_swiglu_strip_kernel(
    const float* g_in, const float* u_in, int row0, int strip_rows, int total_rows, int M,
    float* y_f32, uint16_t* act_h, const uint16_t* down_suh, uint8_t* down_codes, uint8_t* down_scales) {
    __shared__ float sm[kHad];
    alignas(16) __shared__ uint8_t sbuf[132];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = g_in[idx_s];
    const float uv = u_in[idx_s];
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        quant128_mxfp8(dv, sbuf, down_codes, down_scales, (size_t) t, total_rows, (row0 / kHad) + (int) blockIdx.x,
                       (int) threadIdx.x);
    }
}

// ---- Host helpers: dynamic SMEM setup, pool carving, and launchers ---------------------------------------------------

std::atomic<uint64_t> g_mxfp8_smem_mask{0};

void ensure_mxfp8_smem() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (dev >= 0 && dev < 64 && (g_mxfp8_smem_mask.load(std::memory_order_acquire) & (1ULL << dev))) return;
    const cudaError_t e = cudaFuncSetAttribute(stq_mxfp8_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMxSmemBytes);
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer stq_mxfp8 smem attr: ") + cudaGetErrorString(e));
    if (dev >= 0 && dev < 64) g_mxfp8_smem_mask.fetch_or(1ULL << dev, std::memory_order_release);
}

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

void launch_dequant(const StqDenseMat& m0, const StqDenseMat* m1, uint8_t* w_codes, uint8_t* w_scales,
                    int row0, int strip_rows, int dst_m_off, cudaStream_t st) {
    const PairRow pr = pair_row(m0.rate_n);
    DequantArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.w_codes = w_codes;
    a.w_scales = w_scales;
    a.K = (int) m0.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.dst_m_off = dst_m_off;
    const dim3 grd((unsigned) (a.n_mat * (strip_rows / 32)), (unsigned) (a.K / kHad));
    const dim3 blk(128);
    switch (a.n) {
        case 32: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<32>>, grd, blk, 0, st, a); break;
        case 34: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<34>>, grd, blk, 0, st, a); break;
        case 36: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<36>>, grd, blk, 0, st, a); break;
        case 38: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<38>>, grd, blk, 0, st, a); break;
        case 40: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<40>>, grd, blk, 0, st, a); break;
        case 42: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<42>>, grd, blk, 0, st, a); break;
        case 44: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<44>>, grd, blk, 0, st, a); break;
        case 46: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<46>>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<48>>, grd, blk, 0, st, a); break;
        case 50: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<50>>, grd, blk, 0, st, a); break;
        case 52: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<52>>, grd, blk, 0, st, a); break;
        case 54: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<54>>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<56>>, grd, blk, 0, st, a); break;
        case 58: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<58>>, grd, blk, 0, st, a); break;
        case 60: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<60>>, grd, blk, 0, st, a); break;
        case 62: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<62>>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<64>>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<DynDqPolicy<1>>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<DynDqPolicy<2>>, grd, blk, 0, st, a);
            break;
    }
    check_cuda_mx("stq_dequant_pair1_mxfp8");
}

void launch_mx_gemm(const uint8_t* a_codes, const uint8_t* a_scales, const uint8_t* w_codes, const uint8_t* w_scales,
                    const uint16_t* svh0, const uint16_t* svh1, float* out, int64_t ld_y,
                    int K, int M, int row0, int strip_rows, int n_mat, cudaStream_t st) {
    ensure_mxfp8_smem();
    MxGemmArgs a{a_codes, a_scales, w_codes, w_scales, svh0, svh1, out, ld_y, K, M, row0, strip_rows, n_mat};
    const dim3 grd((unsigned) (n_mat * (strip_rows / kMxBR)), (unsigned) ((M + kMxBT - 1) / kMxBT));
    const dim3 blk(kMxThreads);
    bk::launch_pdl(stq_mxfp8_gemm_kernel, grd, blk, kMxSmemBytes, st, a);
    check_cuda_mx("stq_mxfp8_gemm");
}

int max_strip_rows_for(size_t free_bytes, int K, int n_mat, int cap_rows) {
    const size_t row_bytes = (size_t) n_mat * ((size_t) K + (size_t) (K >> 5));
    if (free_bytes <= 512u || row_bytes == 0) return 0;
    const int fit = (int) ((free_bytes - 512u) / row_bytes);
    const int aligned = (fit / 128) * 128;
    return std::min(cap_rows, aligned);
}

void run_single_mxfp8_strips(const StqDenseMat& m, const uint8_t* a_codes, const uint8_t* a_scales,
                             uint8_t* w_pool, size_t w_pool_bytes, float* y, int64_t ld_y, int M, cudaStream_t st) {
    const int strip_max = max_strip_rows_for(w_pool_bytes, (int) m.K, 1, StqPromptScratch::kStripRows);
    if (strip_max < 128) throw std::runtime_error("stq_prompt_mxfp8: weight strip pool too small");
    const int total = (int) m.rows;
    // Reuse one fixed-offset strip slot so the dequantized MXFP8 strip stays L2-resident across rounds.
    const size_t codes_max = align256((size_t) strip_max * (size_t) m.K);
    uint8_t* w_codes = w_pool;
    uint8_t* w_scales = w_pool + codes_max;
    for (int r0 = 0; r0 < total; r0 += strip_max) {
        const int strip = std::min(strip_max, total - r0);
        launch_dequant(m, nullptr, w_codes, w_scales, r0, strip, 0, st);
        launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, m.svh, nullptr, y + r0, ld_y, (int) m.K, M, r0, strip, 1, st);
    }
}

void run_swiglu_mxfp8_impl(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                           const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                           const uint16_t* down_suh, uint8_t* down_codes, uint8_t* down_scales,
                           uint8_t* a_codes, uint8_t* a_scales, uint8_t* w_pool, size_t w_pool_bytes,
                           const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) gate.K;
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_mxfp8_in_kernel, dim3((unsigned) M), dim3(kNormMxThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, a_codes, a_scales, K, M);
        check_cuda_mx("stq_prompt_norm_mxfp8_in");
    } else {
        bk::launch_pdl(stq_prompt_mxfp8_in_kernel, dim3((unsigned) (2 * (K / kHad)), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, gate.suh, up.suh, a_codes, a_scales, K, M);
        check_cuda_mx("stq_prompt_mxfp8_in_gu");
    }
    // Merge untied mixed-rate gate+up into one n_mat=2 strip whenever the pool fits 128 rows of both.
    int n_mat = 2;
    int strip_max = max_strip_rows_for(w_pool_bytes, K, 2, StqPromptScratch::kStripRows);
    if (strip_max < 128) {
        n_mat = 1;
        strip_max = max_strip_rows_for(w_pool_bytes, K, 1, StqPromptScratch::kStripRows);
    }
    if (strip_max < 128) throw std::runtime_error("stq_prompt_mxfp8: gate/up weight strip pool too small");
    const bool fused = gate.rate_n == up.rate_n;
    const int F = (int) gate.rows;
    const size_t codes_max = align256((size_t) n_mat * (size_t) strip_max * (size_t) K);
    uint8_t* w_codes = w_pool;
    uint8_t* w_scales = w_pool + codes_max;
    for (int f0 = 0; f0 < F; f0 += strip_max) {
        const int strip = std::min(strip_max, F - f0);
        float* g_out = sc.u_gu;
        float* u_out = sc.u_gu + (size_t) M * (size_t) strip;
        if (n_mat == 2) {
            if (fused) {
                launch_dequant(gate, &up, w_codes, w_scales, f0, strip, 0, st);
            } else {
                launch_dequant(gate, nullptr, w_codes, w_scales, f0, strip, 0, st);
                launch_dequant(up, nullptr, w_codes, w_scales, f0, strip, 1, st);
            }
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, gate.svh, up.svh, sc.u_gu, strip, K, M, f0, strip, 2, st);
        } else {
            launch_dequant(gate, nullptr, w_codes, w_scales, f0, strip, 0, st);
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, gate.svh, nullptr, g_out, strip, K, M, f0, strip, 1, st);
            launch_dequant(up, nullptr, w_codes, w_scales, f0, strip, 0, st);
            launch_mx_gemm(a_codes + (size_t) M * (size_t) K, a_scales + (size_t) M * (size_t) (K >> 5),
                           w_codes, w_scales, up.svh, nullptr, u_out, strip, K, M, f0, strip, 1, st);
        }
        bk::launch_pdl(stq_prompt_mxfp8_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad),
                       0, st, g_out, u_out, f0, strip, F, M, y_f32, act_h, down_suh, down_codes, down_scales);
        check_cuda_mx("stq_prompt_mxfp8_swiglu_strip");
    }
}

}  // namespace

void stq_prompt_mxfp8_prepare_device() { ensure_mxfp8_smem(); }

void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = (m.K > sc.max_e) ? sc.mlp_pool_bytes : sc.attn_pool_bytes;
    const size_t a_codes_b = align256((size_t) M * (size_t) m.K);
    const size_t a_scales_b = align256((size_t) M * (size_t) (m.K >> 5));
    if (a_codes_b + a_scales_b >= pool_bytes) throw std::runtime_error("stq_prompt_mxfp8_gemm: scratch pool too small");
    uint8_t* a_codes = pool;
    uint8_t* a_scales = pool + a_codes_b;
    uint8_t* w_pool = a_scales + a_scales_b;
    const size_t w_pool_bytes = pool_bytes - (a_codes_b + a_scales_b);
    bk::launch_pdl(stq_prompt_mxfp8_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st,
                   x, x_bf16, m.suh, m.suh, a_codes, a_scales, (int) m.K, M);
    check_cuda_mx("stq_prompt_mxfp8_in");
    run_single_mxfp8_strips(m, a_codes, a_scales, w_pool, w_pool_bytes, y, ld_y, M, st);
}

void stq_prompt_mxfp8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                             uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_codes_b = align256(2u * (size_t) M * (size_t) gate.K);
    const size_t a_scales_b = align256(2u * (size_t) M * (size_t) (gate.K >> 5));
    if (a_codes_b + a_scales_b >= pool_bytes) throw std::runtime_error("stq_prompt_mxfp8_swiglu: scratch pool too small");
    uint8_t* a_codes = pool;
    uint8_t* a_scales = pool + a_codes_b;
    uint8_t* w_pool = a_scales + a_scales_b;
    const size_t w_pool_bytes = pool_bytes - (a_codes_b + a_scales_b);
    run_swiglu_mxfp8_impl(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr,
                          a_codes, a_scales, w_pool, w_pool_bytes, sc, st);
}

void stq_prompt_mxfp8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_in_c = align256(2u * (size_t) M * (size_t) gate.K);
    const size_t a_in_s = align256(2u * (size_t) M * (size_t) (gate.K >> 5));
    const size_t a_dn_c = align256((size_t) M * (size_t) down.K);
    const size_t a_dn_s = align256((size_t) M * (size_t) (down.K >> 5));
    const size_t act_total = a_in_c + a_in_s + a_dn_c + a_dn_s;
    if (act_total >= pool_bytes) throw std::runtime_error("stq_prompt_mxfp8_mlp: scratch pool too small");
    uint8_t* a_in_codes = pool;
    uint8_t* a_in_scales = a_in_codes + a_in_c;
    uint8_t* a_dn_codes = a_in_scales + a_in_s;
    uint8_t* a_dn_scales = a_dn_codes + a_dn_c;
    uint8_t* w_pool = a_dn_scales + a_dn_s;
    const size_t w_pool_bytes = pool_bytes - act_total;

    run_swiglu_mxfp8_impl(gate, up, x, x_bf16, norm_w, eps, M, nullptr, nullptr, down.suh, a_dn_codes, a_dn_scales,
                          a_in_codes, a_in_scales, w_pool, w_pool_bytes, sc, st);
    // After gate+up finishes, a_in_codes/a_in_scales are dead; w_pool after a_dn_scales still holds >= 64 MiB on 30B
    // (enough for a full 2048 x 19968 down strip = 40.2 MiB without moving a_dn).
    run_single_mxfp8_strips(down, a_dn_codes, a_dn_scales, w_pool, w_pool_bytes, y, ld_y, M, st);
}

}  // namespace basalt::models::museglimmer::stq_detail
