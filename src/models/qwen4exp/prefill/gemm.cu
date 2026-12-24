#include <vector>
// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#define BASALT_GPU_INCLUDE_BLAS
#include "basalt/gpu/runtime.hpp"
#include "basalt/gpu/hip_mma.cuh"
#if !defined(BASALT_BACKEND_HIP)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <algorithm>
#include <atomic>


#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <tuple>
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "ple_warm.hpp"


namespace basalt::prefill {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) basalt::log::warn("basalt", "prefill gemm: %s: cuBLAS status %d (continuing)", what, (int) s);
}



// ---------------------------------------------------------------- thin products
// Y[T, N] = X[T, K] . W[N, K]^T for N <= kThinMaxN (a GDN gate pair, a router, a one-row gate): one kernel of our own
// instead of cuBLAS, whose first launch of each shape's kernel costs milliseconds of host heuristics and a lazy module
// load inside the first prompt.  A block takes 64 tokens x 64 rows of W over the whole K in steps of 64 (cp.async, three
// stages), each warp 32 tokens x 32 rows on m16n8k16 (FP32 accumulate); W rows past N and tokens past T read zeros.
// The sum order depends on nothing but K, so every card gives the same bits.
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
constexpr int TH_BM = 64, TH_BN = 64, TH_BK = 64, TH_ST = 1;
constexpr int TH_SMEM = 0;
#else
constexpr int TH_BM = 64, TH_BN = 64, TH_BK = 64, TH_ST = 3;
constexpr int TH_SMEM = TH_ST * (TH_BM + TH_BN) * TH_BK * 2;
#endif
__device__ __forceinline__ int th_at(int row, int ch) { return row * TH_BK + ((ch ^ (row & 7)) << 3); }
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    if (valid) *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
    else *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
}
__device__ __forceinline__ void th_cp_commit() {}
template <int N> __device__ __forceinline__ void th_cp_wait() {}
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    basalt::gpu::ldmatrix_x4(r[0], r[1], r[2], r[3], smem);
}
template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        basalt::gpu::mma_m16n8k16_f32_f16(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
    else
        basalt::gpu::mma_m16n8k16_f32_bf16(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
}
#else
__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void th_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void th_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
// up to three weight matrices over the same X in one launch: segment s covers x-tiles [tile0[s], tile0[s + 1])
struct ThinSegs {
    const uint16_t* W[3];
    float* Y[3];
    int N[3], tile0[4];
    int64_t ldy[3];
    int n;
};
template <bool F16>
__global__ void __launch_bounds__(128) thin_kernel(const uint16_t* __restrict__ X, const __grid_constant__ ThinSegs sg,
                                                   int T, int K, float beta) {
    int seg = 0;
    while (seg + 1 < sg.n && (int) blockIdx.x >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * TH_BM;
    const int n0 = ((int) blockIdx.x - sg.tile0[seg]) * TH_BN, KT = K / TH_BK;
    const int wm = warp >> 1, wn = warp & 1;   // the warp's 32 tokens and 32 rows of the block
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(BASALT_HIP_GFX103)
    using v8f32 = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8f16 = _Float16 __attribute__((ext_vector_type(8)));
    using v8bf16 = __bf16 __attribute__((ext_vector_type(8)));
#else
    using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
    using v16bf16 = __bf16 __attribute__((ext_vector_type(16)));
#endif
    alignas(16) __shared__ uint16_t As[TH_BM][72];
    alignas(16) __shared__ uint16_t Bs[TH_BN][72];
    v8f32 acc[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };
    auto prefetch = [&](int kt, uint4 (&pa)[4], uint4 (&pb)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            pa[i] = ok ? *reinterpret_cast<const uint4*>(X + (t0 + row) * K + kt * TH_BK + ch * 8)
                       : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            pb[i] = ok ? *reinterpret_cast<const uint4*>(W + (int64_t)(n0 + row) * K + kt * TH_BK + ch * 8)
                       : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_lds = [&](const uint4 (&pa)[4], const uint4 (&pb)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            *reinterpret_cast<uint4*>(&As[row][ch * 8]) = pa[i];
            *reinterpret_cast<uint4*>(&Bs[row][ch * 8]) = pb[i];
        }
    };
    const int l_row = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int l_hk = (lane >> 4) * 8;
#endif
    uint4 pa[4], pb[4];
    if (KT > 0) prefetch(0, pa, pb);
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        store_lds(pa, pb);
        __syncthreads();
        if (kt + 1 < KT) prefetch(kt + 1, pa, pb);
#pragma unroll
        for (int ks = 0; ks < TH_BK; ks += 16) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            if constexpr (F16) {
                const v8f16 a0 = *reinterpret_cast<const v8f16*>(&As[wm * 32 + 0  + l_row][ks + l_hk]);
                const v8f16 a1 = *reinterpret_cast<const v8f16*>(&As[wm * 32 + 16 + l_row][ks + l_hk]);
                const v8f16 b0 = *reinterpret_cast<const v8f16*>(&Bs[wn * 32 + 0  + l_row][ks + l_hk]);
                const v8f16 b1 = *reinterpret_cast<const v8f16*>(&Bs[wn * 32 + 16 + l_row][ks + l_hk]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc[1][1]);
            } else {
                const v8bf16 a0 = *reinterpret_cast<const v8bf16*>(&As[wm * 32 + 0  + l_row][ks + l_hk]);
                const v8bf16 a1 = *reinterpret_cast<const v8bf16*>(&As[wm * 32 + 16 + l_row][ks + l_hk]);
                const v8bf16 b0 = *reinterpret_cast<const v8bf16*>(&Bs[wn * 32 + 0  + l_row][ks + l_hk]);
                const v8bf16 b1 = *reinterpret_cast<const v8bf16*>(&Bs[wn * 32 + 16 + l_row][ks + l_hk]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc[1][1]);
            }
#else
            if constexpr (F16) {
                const v16f16 a0 = *reinterpret_cast<const v16f16*>(&As[wm * 32 + 0  + l_row][ks]);
                const v16f16 a1 = *reinterpret_cast<const v16f16*>(&As[wm * 32 + 16 + l_row][ks]);
                const v16f16 b0 = *reinterpret_cast<const v16f16*>(&Bs[wn * 32 + 0  + l_row][ks]);
                const v16f16 b1 = *reinterpret_cast<const v16f16*>(&Bs[wn * 32 + 16 + l_row][ks]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
            } else {
                const v16bf16 a0 = *reinterpret_cast<const v16bf16*>(&As[wm * 32 + 0  + l_row][ks]);
                const v16bf16 a1 = *reinterpret_cast<const v16bf16*>(&As[wm * 32 + 16 + l_row][ks]);
                const v16bf16 b0 = *reinterpret_cast<const v16bf16*>(&Bs[wn * 32 + 0  + l_row][ks]);
                const v16bf16 b1 = *reinterpret_cast<const v16bf16*>(&Bs[wn * 32 + 16 + l_row][ks]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
            }
#endif
        }
        __syncthreads();
    }
    const int d_col = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int d_r0 = (lane >> 4) * 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int n = n0 + wn * 32 + nt * 16 + d_col;
        if (n >= N) continue;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = t0 + wm * 32 + mt * 16 + d_r0 + i;
                if (t < T) {
                    float* y = Y + t * ldy + n;
                    *y = beta != 0.0f ? *y + acc[mt][nt][i] : acc[mt][nt][i];
                }
            }
        }
    }
#else
    const int d_half = lane >> 4;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int n = n0 + wn * 32 + nt * 16 + d_col;
        if (n >= N) continue;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = t0 + wm * 32 + mt * 16 + d_half + 2 * i;
                if (t < T) {
                    float* y = Y + t * ldy + n;
                    *y = beta != 0.0f ? *y + acc[mt][nt][i] : acc[mt][nt][i];
                }
            }
        }
    }
#endif
#else
    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + TH_ST * TH_BM * TH_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            th_cp16(As + st * TH_BM * TH_BK + th_at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            th_cp16(Bs + st * TH_BN * TH_BK + th_at(row, ch), W + (ok ? (int64_t) (n0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
        th_cp_commit();
    };
    float acc[2][4][4] = {};
#pragma unroll
    for (int s = 0; s < TH_ST - 1; ++s) {
        if (s < KT) load(s, s);
        else th_cp_commit();
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        th_cp_wait<TH_ST - 2>();
        __syncthreads();
        if (kt + TH_ST - 1 < KT) load((kt + TH_ST - 1) % TH_ST, kt + TH_ST - 1);
        else th_cp_commit();
        const uint16_t* a_s = As + (kt % TH_ST) * TH_BM * TH_BK;
        const uint16_t* b_s = Bs + (kt % TH_ST) * TH_BN * TH_BK;
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) th_ldsm4(a[mt], a_s + th_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb], b_s + th_at(wn * 32 + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    th_mma<F16>(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int n = n0 + wn * 32 + nt * 8 + 2 * q + e;
                    if (n >= N) continue;
                    float* y = Y + t * ldy + n;
                    *y = beta != 0.0f ? *y + acc[mt][nt][rh * 2 + e] : acc[mt][nt][rh * 2 + e];
                }
        }
#endif
}
constexpr int64_t kThinMaxN = 256;
// the thin kernel's operands: K a whole number of steps, 16-byte aligned rows
bool thin_fits(const uint16_t* X, const uint16_t* W, int64_t N, int64_t K, float beta) {
    return N <= kThinMaxN && K % TH_BK == 0 && ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0 &&
           (beta == 0.0f || beta == 1.0f);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s);
void thin(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
          float beta, cudaStream_t s) {
    ThinSegs sg{};
    sg.n = 1; sg.W[0] = W; sg.Y[0] = Y; sg.N[0] = (int) N; sg.ldy[0] = ldy; sg.tile0[0] = 0;
    thin_launch(f16, X, sg, T, K, beta, s);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s) {
    int tiles = 0;
    for (int i = 0; i < sg.n; ++i) { sg.tile0[i] = tiles; tiles += (sg.N[i] + TH_BN - 1) / TH_BN; }
    sg.tile0[sg.n] = tiles;
    const dim3 grid((unsigned) tiles, (unsigned) ((T + TH_BM - 1) / TH_BM));
    if (f16) thin_kernel<true><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    else thin_kernel<false><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin product: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
static __device__ __forceinline__ void lds_barrier_gfx11() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
#else
    __syncthreads();
#endif
}

// Native RDNA3 (gfx11) FP16/BF16 WMMA v1 GEMM: Y[T, N] = beta * Y + X[T, K] * W[N, K]^T
// Bypasses hipblasLt per-call descriptor/heuristic overhead and MT32x32x64 fallback on gfx1100.
template <int BM, int BN, int WM, int WN, int BK = 32, bool IsBF16 = false>
__global__ void __launch_bounds__((BM / (WM * 16)) * (BN / (WN * 16)) * 32, (BM == 128 && BN == 128 && BK == 64) ? 2 : 1)
f16_wmma_gfx11_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                      float* __restrict__ Y, int T, int N, int K, int64_t ldy, float beta) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX103)
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8f16   = _Float16 __attribute__((ext_vector_type(8)));
    using v8bf16  = __bf16   __attribute__((ext_vector_type(8)));
    using v_frag  = std::conditional_t<IsBF16, v8bf16, v8f16>;
#else
    using v16f16  = _Float16 __attribute__((ext_vector_type(16)));
    using v16bf16 = short __attribute__((ext_vector_type(16)));
    using v_frag  = std::conditional_t<IsBF16, v16bf16, v16f16>;
#endif
    using v8f32   = float __attribute__((ext_vector_type(8)));
    constexpr bool kSwz = (BK == 64);
    constexpr int STR = kSwz ? BK : (BK + 8);
    constexpr int CH = BK / 8;
    constexpr int NW_M = BM / (WM * 16);
    constexpr int NW_N = BN / (WN * 16);
    constexpr int NTH = NW_M * NW_N * 32;
    constexpr int NA = (BM * CH + NTH - 1) / NTH;
    constexpr int NB = (BN * CH + NTH - 1) / NTH;
    __shared__ __align__(16) uint16_t As[BM * STR];
    __shared__ __align__(16) uint16_t Bs[BN * STR];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / NW_N, wn = warp % NW_N;
    const int l_row = lane & 15, l_half = lane >> 4;
    int bx = (int) blockIdx.x, by = (int) blockIdx.y;
    if constexpr (BM >= 64 && BN >= 64) {
        constexpr int kGrpM = 8;
        const int ng = (int) gridDim.x, mg = (int) gridDim.y;
        const int lin = by * ng + bx;
        const int gsize = kGrpM * ng;
        const int grp = lin / gsize;
        const int first_m = grp * kGrpM;
        const int gm = (first_m + kGrpM <= mg) ? kGrpM : (mg - first_m);
        const int in_grp = lin - grp * gsize;
        by = first_m + (in_grp % gm);
        bx = in_grp / gm;
    }
    const int64_t t0 = (int64_t) by * BM;
    const int n0 = bx * BN;
    v8f32 acc[WM][WN];
#pragma unroll
    for (int mt = 0; mt < WM; ++mt)
#pragma unroll
        for (int nt = 0; nt < WN; ++nt) acc[mt][nt] = {0,0,0,0,0,0,0,0};
    auto prefetch = [&](int kt, uint4 (&pa)[NA], uint4 (&pb)[NB]) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int id = tid + i * NTH;
            if (id < BM * CH) {
                const int row = id / CH, ch = id % CH;
                const bool ok = t0 + row < T;
                pa[i] = ok ? *reinterpret_cast<const uint4*>(X + (t0 + row) * K + kt + ch * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int id = tid + i * NTH;
            if (id < BN * CH) {
                const int row = id / CH, ch = id % CH;
                const bool ok = n0 + row < N;
                pb[i] = ok ? *reinterpret_cast<const uint4*>(W + (int64_t) (n0 + row) * K + kt + ch * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_lds = [&](const uint4 (&pa)[NA], const uint4 (&pb)[NB]) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int id = tid + i * NTH;
            if (id < BM * CH) {
                const int row = id / CH, ch = id % CH;
                const int sw_ch = kSwz ? (ch ^ (row & 7)) : ch;
                *reinterpret_cast<uint4*>(As + row * STR + sw_ch * 8) = pa[i];
            }
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int id = tid + i * NTH;
            if (id < BN * CH) {
                const int row = id / CH, ch = id % CH;
                const int sw_ch = kSwz ? (ch ^ (row & 7)) : ch;
                *reinterpret_cast<uint4*>(Bs + row * STR + sw_ch * 8) = pb[i];
            }
        }
    };
    uint4 pa[NA], pb[NB];
    if (K > 0) prefetch(0, pa, pb);
#pragma unroll 1
    for (int kt = 0; kt < K; kt += BK) {
        store_lds(pa, pb);
        if constexpr (NTH > 32) lds_barrier_gfx11();
        if (kt + BK < K) prefetch(kt + BK, pa, pb);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ch0 = kk >> 3;
            v_frag vb[WN];
#pragma unroll
            for (int nt = 0; nt < WN; ++nt) {
                const int br = (wn * WN + nt) * 16 + l_row;
                const uint16_t* brow = Bs + br * STR;
                const int swz = kSwz ? (br & 7) : 0;
#if defined(__gfx1200__) || defined(__gfx1201__)
                vb[nt] = *reinterpret_cast<const v_frag*>(brow + ((ch0 + l_half) ^ swz) * 8);
#else
                uint4 p[2] = {
                    *reinterpret_cast<const uint4*>(brow + (ch0 ^ swz) * 8),
                    *reinterpret_cast<const uint4*>(brow + ((ch0 + 1) ^ swz) * 8)
                };
                __builtin_memcpy(&vb[nt], p, 32);
#endif
            }
#pragma unroll
            for (int mt = 0; mt < WM; ++mt) {
                const int ar = (wm * WM + mt) * 16 + l_row;
                const uint16_t* arow = As + ar * STR;
                const int swz = kSwz ? (ar & 7) : 0;
#if defined(__gfx1200__) || defined(__gfx1201__)
                const v_frag va = *reinterpret_cast<const v_frag*>(arow + ((ch0 + l_half) ^ swz) * 8);
#else
                uint4 p[2] = {
                    *reinterpret_cast<const uint4*>(arow + (ch0 ^ swz) * 8),
                    *reinterpret_cast<const uint4*>(arow + ((ch0 + 1) ^ swz) * 8)
                };
                v_frag va;
                __builtin_memcpy(&va, p, 32);
#endif
#pragma unroll
                for (int nt = 0; nt < WN; ++nt) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    if constexpr (IsBF16)
                        acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb[nt], acc[mt][nt]);
                    else
                        acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb[nt], acc[mt][nt]);
#else
                    if constexpr (IsBF16)
                        acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb[nt], acc[mt][nt]);
                    else
                        acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb[nt], acc[mt][nt]);
#endif
                }
            }
        }
        if constexpr (NTH > 32) lds_barrier_gfx11();
    }
    // A = As (T), B = Bs (N) => lane & 15 is n (contiguous in Y[t * ldy + n]) -> 100% coalesced 64B stores.
#pragma unroll
    for (int nt = 0; nt < WN; ++nt) {
        const int n = n0 + (wn * WN + nt) * 16 + l_row;
        if (n >= N) continue;
#pragma unroll
        for (int mt = 0; mt < WM; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const int64_t t = t0 + (wm * WM + mt) * 16 + l_half * 8 + i;
#else
                const int64_t t = t0 + (wm * WM + mt) * 16 + l_half + 2 * i;
#endif
                if (t < T) {
                    float* y = Y + t * ldy + n;
                    *y = beta != 0.0f ? *y + acc[mt][nt][i] : acc[mt][nt][i];
                }
            }
        }
    }
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

struct F16GroupDevItem {
    const uint16_t* X;
    const uint16_t* W;
    float* Y;
    int T;
    int ty0;
};
struct F16GroupDevArgs {
    F16GroupDevItem item[16];
    int n;
};

// Grouped FP16 WMMA kernel for RDNA3 (gfx11): executes up to 4 experts sharing (N, K) in one launch,
// filling all 84 CUs without shrinking tile size or paying Split-K reduction overhead.
template <int BM, int BN, int WM, int WN, int BK = 32>
__global__ void __launch_bounds__((BM / (WM * 16)) * (BN / (WN * 16)) * 32, (BM == 128 && BN == 128 && BK == 64) ? 2 : 1)
f16_wmma_gfx11_grouped_kernel(F16GroupDevArgs args, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX103)
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v_frag = _Float16 __attribute__((ext_vector_type(8)));
#else
    using v_frag = _Float16 __attribute__((ext_vector_type(16)));
#endif
    using v8f32 = float    __attribute__((ext_vector_type(8)));
    constexpr bool kSwz = (BK == 64);
    constexpr int STR = kSwz ? BK : (BK + 8);
    constexpr int CH = BK / 8;
    constexpr int NW_M = BM / (WM * 16);
    constexpr int NW_N = BN / (WN * 16);
    constexpr int NTH = NW_M * NW_N * 32;
    constexpr int NA = (BM * CH + NTH - 1) / NTH;
    constexpr int NB = (BN * CH + NTH - 1) / NTH;
    __shared__ __align__(16) uint16_t As[BM * STR];
    __shared__ __align__(16) uint16_t Bs[BN * STR];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / NW_N, wn = warp % NW_N;
    const int l_row = lane & 15, l_half = lane >> 4;
    const int by = (int) blockIdx.y;
    int gi = 0;
    while (gi + 1 < args.n && by >= args.item[gi + 1].ty0) ++gi;
    const F16GroupDevItem& it = args.item[gi];
    const uint16_t* __restrict__ X = it.X;
    const uint16_t* __restrict__ W = it.W;
    float* __restrict__ Y = it.Y;
    const int T = it.T;
    const int64_t t0 = (int64_t) (by - it.ty0) * BM;
    const int n0 = (int) blockIdx.x * BN;
    v8f32 acc[WM][WN];
#pragma unroll
    for (int mt = 0; mt < WM; ++mt)
#pragma unroll
        for (int nt = 0; nt < WN; ++nt) acc[mt][nt] = {0,0,0,0,0,0,0,0};
    auto prefetch = [&](int kt, uint4 (&pa)[NA], uint4 (&pb)[NB]) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int id = tid + i * NTH;
            if (id < BM * CH) {
                const int row = id / CH, ch = id % CH;
                const bool ok = t0 + row < T;
                pa[i] = ok ? *reinterpret_cast<const uint4*>(X + (t0 + row) * K + kt + ch * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int id = tid + i * NTH;
            if (id < BN * CH) {
                const int row = id / CH, ch = id % CH;
                const bool ok = n0 + row < N;
                pb[i] = ok ? *reinterpret_cast<const uint4*>(W + (int64_t) (n0 + row) * K + kt + ch * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_lds = [&](const uint4 (&pa)[NA], const uint4 (&pb)[NB]) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int id = tid + i * NTH;
            if (id < BM * CH) {
                const int row = id / CH, ch = id % CH;
                const int sw_ch = kSwz ? (ch ^ (row & 7)) : ch;
                *reinterpret_cast<uint4*>(As + row * STR + sw_ch * 8) = pa[i];
            }
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int id = tid + i * NTH;
            if (id < BN * CH) {
                const int row = id / CH, ch = id % CH;
                const int sw_ch = kSwz ? (ch ^ (row & 7)) : ch;
                *reinterpret_cast<uint4*>(Bs + row * STR + sw_ch * 8) = pb[i];
            }
        }
    };
    uint4 pa[NA], pb[NB];
    if (K > 0) prefetch(0, pa, pb);
#pragma unroll 1
    for (int kt = 0; kt < K; kt += BK) {
        store_lds(pa, pb);
        if constexpr (NTH > 32) lds_barrier_gfx11();
        if (kt + BK < K) prefetch(kt + BK, pa, pb);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ch0 = kk >> 3;
            v_frag vb[WN];
#pragma unroll
            for (int nt = 0; nt < WN; ++nt) {
                const int br = (wn * WN + nt) * 16 + l_row;
                const uint16_t* brow = Bs + br * STR;
                const int swz = kSwz ? (br & 7) : 0;
#if defined(__gfx1200__) || defined(__gfx1201__)
                vb[nt] = *reinterpret_cast<const v_frag*>(brow + ((ch0 + l_half) ^ swz) * 8);
#else
                uint4 p[2] = {
                    *reinterpret_cast<const uint4*>(brow + (ch0 ^ swz) * 8),
                    *reinterpret_cast<const uint4*>(brow + ((ch0 + 1) ^ swz) * 8)
                };
                __builtin_memcpy(&vb[nt], p, 32);
#endif
            }
#pragma unroll
            for (int mt = 0; mt < WM; ++mt) {
                const int ar = (wm * WM + mt) * 16 + l_row;
                const uint16_t* arow = As + ar * STR;
                const int swz = kSwz ? (ar & 7) : 0;
#if defined(__gfx1200__) || defined(__gfx1201__)
                const v_frag va = *reinterpret_cast<const v_frag*>(arow + ((ch0 + l_half) ^ swz) * 8);
#else
                uint4 p[2] = {
                    *reinterpret_cast<const uint4*>(arow + (ch0 ^ swz) * 8),
                    *reinterpret_cast<const uint4*>(arow + ((ch0 + 1) ^ swz) * 8)
                };
                v_frag va;
                __builtin_memcpy(&va, p, 32);
#endif
#pragma unroll
                for (int nt = 0; nt < WN; ++nt)
#if defined(__gfx1200__) || defined(__gfx1201__)
                    acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb[nt], acc[mt][nt]);
#else
                    acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb[nt], acc[mt][nt]);
#endif
            }
        }
        if constexpr (NTH > 32) lds_barrier_gfx11();
    }
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
    for (int mt = 0; mt < WM; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = t0 + (wm * WM + mt) * 16 + l_half * 8 + i;
            if (t >= T) continue;
            float* yr = Y + t * N;
#pragma unroll
            for (int nt = 0; nt < WN; ++nt) {
                const int n = n0 + (wn * WN + nt) * 16 + l_row;
                if (n < N) yr[n] = acc[mt][nt][i];
            }
        }
    }
#else
#pragma unroll
    for (int nt = 0; nt < WN; ++nt) {
        const int n = n0 + (wn * WN + nt) * 16 + l_row;
        if (n >= N) continue;
#pragma unroll
        for (int mt = 0; mt < WM; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = t0 + (wm * WM + mt) * 16 + l_half + 2 * i;
                if (t < T) Y[t * N + n] = acc[mt][nt][i];
            }
        }
    }
#endif
#else
    (void) args; (void) N; (void) K;
#endif
}

// Small-M split-K FP16/BF16 WMMA kernel for RDNA3 (gfx11): saturates all 84 CUs when grid.x * grid.y is small.
template <int BM, int BN, int WM, int WN, int BK = 32, bool IsBF16 = false>
__global__ void __launch_bounds__((BM / (WM * 16)) * (BN / (WN * 16)) * 32)
f16_wmma_gfx11_splitk_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                             float* __restrict__ part, int T, int N, int K, int k_per_split) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX103)
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8f16   = _Float16 __attribute__((ext_vector_type(8)));
    using v8bf16  = __bf16   __attribute__((ext_vector_type(8)));
    using v_frag  = std::conditional_t<IsBF16, v8bf16, v8f16>;
#else
    using v16f16  = _Float16 __attribute__((ext_vector_type(16)));
    using v16bf16 = short __attribute__((ext_vector_type(16)));
    using v_frag  = std::conditional_t<IsBF16, v16bf16, v16f16>;
#endif
    using v8f32   = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr bool kSwiz = ((BM + BN) * (BK + 8) * 2 > 32768) && ((BK & (BK - 1)) == 0);
    constexpr int STR = kSwiz ? BK : (BK + 8);
#else
    constexpr bool kSwiz = false;
    constexpr int STR = BK + 8;
#endif
    constexpr int CH = BK / 8;
    constexpr int NW_M = BM / (WM * 16);
    constexpr int NW_N = BN / (WN * 16);
    constexpr int NTH = NW_M * NW_N * 32;
    constexpr int NA = (BM * CH + NTH - 1) / NTH;
    constexpr int NB = (BN * CH + NTH - 1) / NTH;
    __shared__ __align__(16) uint16_t As[BM * STR];
    __shared__ __align__(16) uint16_t Bs[BN * STR];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / NW_N, wn = warp % NW_N;
    const int l_row = lane & 15, l_half = lane >> 4;
    const int bx = (int) blockIdx.x, by = (int) blockIdx.y, sp = (int) blockIdx.z;
    const int k0 = sp * k_per_split;
    const int k1 = k0 + k_per_split < K ? k0 + k_per_split : K;
    const int64_t t0 = (int64_t) by * BM;
    const int n0 = bx * BN;
    v8f32 acc[WM][WN];
#pragma unroll
    for (int mt = 0; mt < WM; ++mt)
#pragma unroll
        for (int nt = 0; nt < WN; ++nt) acc[mt][nt] = {0,0,0,0,0,0,0,0};
    auto prefetch = [&](int kt, uint4 (&pa)[NA], uint4 (&pb)[NB]) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int id = tid + i * NTH;
            if (id < BM * CH) {
                const int row = id / CH, ch = id % CH;
                const bool ok = t0 + row < T;
                pa[i] = ok ? *reinterpret_cast<const uint4*>(X + (t0 + row) * K + kt + ch * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int id = tid + i * NTH;
            if (id < BN * CH) {
                const int row = id / CH, ch = id % CH;
                const bool ok = n0 + row < N;
                pb[i] = ok ? *reinterpret_cast<const uint4*>(W + (int64_t) (n0 + row) * K + kt + ch * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_lds = [&](const uint4 (&pa)[NA], const uint4 (&pb)[NB]) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int id = tid + i * NTH;
            if (id < BM * CH) {
                const int row = id / CH, ch = id % CH;
                const int c8 = kSwiz ? (ch ^ (row & (CH - 1))) : ch;
                *reinterpret_cast<uint4*>(As + row * STR + c8 * 8) = pa[i];
            }
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int id = tid + i * NTH;
            if (id < BN * CH) {
                const int row = id / CH, ch = id % CH;
                const int c8 = kSwiz ? (ch ^ (row & (CH - 1))) : ch;
                *reinterpret_cast<uint4*>(Bs + row * STR + c8 * 8) = pb[i];
            }
        }
    };
    uint4 pa[NA], pb[NB];
    if (k0 < k1) prefetch(k0, pa, pb);
#pragma unroll 1
    for (int kt = k0; kt < k1; kt += BK) {
        store_lds(pa, pb);
        if constexpr (NTH > 32) lds_barrier_gfx11();
        if (kt + BK < k1) prefetch(kt + BK, pa, pb);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            v_frag vb[WN];
#pragma unroll
            for (int nt = 0; nt < WN; ++nt) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const int br = (wn * WN + nt) * 16 + l_row;
                const int bc8 = ((kk >> 3) + l_half) ^ (kSwiz ? (br & (CH - 1)) : 0);
                vb[nt] = *reinterpret_cast<const v_frag*>(Bs + br * STR + bc8 * 8);
#else
                const uint16_t* bp = Bs + ((wn * WN + nt) * 16 + l_row) * STR + kk;
                uint4 p[2] = {*reinterpret_cast<const uint4*>(bp), *reinterpret_cast<const uint4*>(bp + 8)};
                __builtin_memcpy(&vb[nt], p, 32);
#endif
            }
#pragma unroll
            for (int mt = 0; mt < WM; ++mt) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const int ar = (wm * WM + mt) * 16 + l_row;
                const int ac8 = ((kk >> 3) + l_half) ^ (kSwiz ? (ar & (CH - 1)) : 0);
                const v_frag va = *reinterpret_cast<const v_frag*>(As + ar * STR + ac8 * 8);
#else
                const uint16_t* ap = As + ((wm * WM + mt) * 16 + l_row) * STR + kk;
                uint4 p[2] = {*reinterpret_cast<const uint4*>(ap), *reinterpret_cast<const uint4*>(ap + 8)};
                v_frag va;
                __builtin_memcpy(&va, p, 32);
#endif
#pragma unroll
                for (int nt = 0; nt < WN; ++nt) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    if constexpr (IsBF16)
                        acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb[nt], acc[mt][nt]);
                    else
                        acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb[nt], acc[mt][nt]);
#else
                    if constexpr (IsBF16)
                        acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb[nt], acc[mt][nt]);
                    else
                        acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb[nt], acc[mt][nt]);
#endif
                }
            }
        }
        if constexpr (NTH > 32) lds_barrier_gfx11();
    }
    float* out_sp = part + (size_t) sp * (size_t) T * (size_t) N;
#pragma unroll
    for (int nt = 0; nt < WN; ++nt) {
        const int n = n0 + (wn * WN + nt) * 16 + l_row;
        if (n >= N) continue;
#pragma unroll
        for (int mt = 0; mt < WM; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                const int64_t t = t0 + (wm * WM + mt) * 16 + l_half * 8 + i;
#else
                const int64_t t = t0 + (wm * WM + mt) * 16 + l_half + 2 * i;
#endif
                if (t < T) out_sp[t * N + n] = acc[mt][nt][i];
            }
        }
    }
#else
    (void) X; (void) W; (void) part; (void) T; (void) N; (void) K; (void) k_per_split;
#endif
}

template <int SK>
__global__ void __launch_bounds__(256)
wmma_splitk_reduce_kernel(const float* __restrict__ part, float* __restrict__ Y,
                          int T, int N, int64_t ldy, float beta) {
    const size_t stride = (size_t) T * (size_t) N;
    if ((N & 3) == 0 && (ldy & 3) == 0) {
        const size_t idx4 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
        const size_t n4 = (size_t) (N >> 2);
        const size_t total4 = (size_t) T * n4;
        if (idx4 >= total4) return;
        const size_t t = idx4 / n4;
        const size_t c4 = (idx4 - t * n4) << 2;
        const size_t base = t * (size_t) N + c4;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int sp = 0; sp < SK; ++sp) {
            const float4 p = *reinterpret_cast<const float4*>(part + (size_t) sp * stride + base);
            s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
        }
        float4* dst = reinterpret_cast<float4*>(Y + (int64_t) t * ldy + c4);
        if (beta != 0.0f) {
            const float4 old = *dst;
            s.x += old.x; s.y += old.y; s.z += old.z; s.w += old.w;
        }
        *dst = s;
    } else {
        const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= stride) return;
        const size_t t = idx / (size_t) N;
        const size_t n = idx - t * (size_t) N;
        float s = 0.0f;
#pragma unroll
        for (int sp = 0; sp < SK; ++sp) s += part[(size_t) sp * stride + idx];
        float* dst = Y + (int64_t) t * ldy + n;
        *dst = beta != 0.0f ? *dst + s : s;
    }
}

bool hip_is_gfx12(int dev);

template <bool IsBF16>
static void launch_wmma_gfx11(const uint16_t* X, const uint16_t* W, float* Y,
                              int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                              void* ws, size_t ws_bytes, cudaStream_t s, bool is12 = false) {
    auto try_splitk = [&](int bm, int bn, int nth, int gx, int gy) -> bool {
        if (!ws || K < 256) return false;
        const int tiles = gx * gy;
        if (tiles > 128) return false;
        int sk = 0;
        if (tiles <= 64 && (K % 256) == 0 && (size_t) 8 * (size_t) T * (size_t) N * sizeof(float) <= ws_bytes)
            sk = 8;
        else if ((K % 128) == 0 && (size_t) 4 * (size_t) T * (size_t) N * sizeof(float) <= ws_bytes)
            sk = 4;
        if (sk == 0) return false;
        const int k_per_split = (int) (K / sk);
        const dim3 grid((unsigned) gx, (unsigned) gy, (unsigned) sk);
        float* part = static_cast<float*>(ws);
        if (bm == 16 && bn == 16)
            f16_wmma_gfx11_splitk_kernel<16, 16, 1, 1, 32, IsBF16><<<grid, nth, 0, s>>>(X, W, part, (int) T, (int) N, (int) K, k_per_split);
        else
            f16_wmma_gfx11_splitk_kernel<16, 32, 1, 1, 32, IsBF16><<<grid, nth, 0, s>>>(X, W, part, (int) T, (int) N, (int) K, k_per_split);
        const size_t elems = ((N & 3) == 0 && (ldy & 3) == 0) ? ((size_t) T * (size_t) (N >> 2)) : ((size_t) T * (size_t) N);
        const unsigned rgrid = (unsigned) ((elems + 255) / 256);
        if (sk == 8)
            wmma_splitk_reduce_kernel<8><<<rgrid, 256, 0, s>>>(part, Y, (int) T, (int) N, ldy, beta);
        else
            wmma_splitk_reduce_kernel<4><<<rgrid, 256, 0, s>>>(part, Y, (int) T, (int) N, ldy, beta);
        return true;
    };
    if (T <= 16) {
        const int gx = (int) ((N + 15) / 16);
        if (try_splitk(16, 16, 32, gx, 1)) return;
        f16_wmma_gfx11_kernel<16, 16, 1, 1, 32, IsBF16><<<dim3((unsigned) gx, 1u), 32, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else if (T <= 64) {
        const int gx = (int) ((N + 31) / 32), gy = (int) ((T + 15) / 16);
        if (try_splitk(16, 32, 64, gx, gy)) return;
        f16_wmma_gfx11_kernel<16, 32, 1, 1, 32, IsBF16><<<dim3((unsigned) gx, (unsigned) gy), 64, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else if (!is12 && T >= 96 && N >= 4096 && (K % 64) == 0 && (((N + 127) / 128) * ((T + 127) / 128) >= 128)) {
        const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128));
        f16_wmma_gfx11_kernel<128, 128, 4, 2, 64, IsBF16><<<grid, 256, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else if (is12 && T >= 64 && N >= 128 && (K % 64) == 0) {
        const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((T + 63) / 64));
        f16_wmma_gfx11_kernel<64, 128, 2, 4, 64, IsBF16><<<grid, 128, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else if (T >= 128 && N >= 128 && (K % 64) == 0 && (((N + 127) / 128) * ((T + 127) / 128) >= 128)) {
        const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128));
        f16_wmma_gfx11_kernel<128, 128, 4, 2, 64, IsBF16><<<grid, 256, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else if (!is12 && T >= 64 && N >= 128 && (K % 64) == 0) {
        const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((T + 63) / 64));
        f16_wmma_gfx11_kernel<64, 128, 2, 4, 64, IsBF16><<<grid, 128, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else if (T <= 128) {
        const dim3 grid((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32));
        f16_wmma_gfx11_kernel<32, 32, 1, 1, 32, IsBF16><<<grid, 128, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else if (T >= 128 && N >= 128) {
        const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128));
        f16_wmma_gfx11_kernel<128, 128, 4, 2, 32, IsBF16><<<grid, 256, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else if ((K % 64) == 0) {
        const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64));
        f16_wmma_gfx11_kernel<64, 64, 2, 2, 64, IsBF16><<<grid, 128, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else {
        const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64));
        f16_wmma_gfx11_kernel<64, 64, 2, 2, 32, IsBF16><<<grid, 128, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    }
}

bool hip_is_gfx11(int dev) {
    static std::atomic<int> cache[64];
    if (dev < 0 || dev >= 64) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0;
        (void) cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        v = (maj == 11) ? 1 : -1;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

bool hip_is_gfx12(int dev) {
    static std::atomic<int> cache[64];
    if (dev < 0 || dev >= 64) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0;
        (void) cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        v = (maj == 12) ? 1 : -1;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

bool hip_is_gfx103(int dev) {
    static std::atomic<int> cache[64];
    if (dev < 0 || dev >= 64) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        (void) cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        (void) cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        v = (maj == 10 && min >= 3) ? 1 : -1;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

template <bool IsBF16>
__device__ __forceinline__ void gfx103_load4(const uint16_t* p, int64_t rem_k, bool aligned8, float out[4]) {
    if (aligned8 && rem_k >= 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        if constexpr (IsBF16) {
            const uint32_t b0 = (v.x & 0xffffu) << 16;
            const uint32_t b1 = (v.x & 0xffff0000u);
            const uint32_t b2 = (v.y & 0xffffu) << 16;
            const uint32_t b3 = (v.y & 0xffff0000u);
            __builtin_memcpy(&out[0], &b0, 4);
            __builtin_memcpy(&out[1], &b1, 4);
            __builtin_memcpy(&out[2], &b2, 4);
            __builtin_memcpy(&out[3], &b3, 4);
        } else {
            __half2 h0, h1;
            __builtin_memcpy(&h0, &v.x, 4);
            __builtin_memcpy(&h1, &v.y, 4);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            out[0] = f0.x;
            out[1] = f0.y;
            out[2] = f1.x;
            out[3] = f1.y;
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < rem_k) {
            if constexpr (IsBF16) {
                const uint32_t b = (uint32_t) p[i] << 16;
                __builtin_memcpy(&out[i], &b, 4);
            } else {
                out[i] = __half2float(*reinterpret_cast<const __half*>(&p[i]));
            }
        } else {
            out[i] = 0.0f;
        }
    }
}

template <int BM, int BN, int BK, bool IsBF16>
__global__ void __launch_bounds__((BM / 4) * (BN / 4))
f16_tiled_gfx103_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                        float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, bool aligned8) {
    constexpr int STR = BK + 4;
    __shared__ __align__(16) float As[BM * STR];
    __shared__ __align__(16) float Bs[BN * STR];
    const int tid = (int) threadIdx.x;
    const int tx = tid & ((BN / 4) - 1);
    const int ty = tid / (BN / 4);
    const int64_t t0 = (int64_t) blockIdx.y * BM;
    const int64_t n0 = (int64_t) blockIdx.x * BN;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    const int lr = tid >> 2;
    const int lc = (tid & 3) * 4;
    constexpr int NTH = (BM / 4) * (BN / 4);
    constexpr int ROWS_PER_STEP = NTH / (BK / 4);

    for (int64_t kt = 0; kt < K; kt += BK) {
        const int64_t rem = K - kt - lc;
        #pragma unroll
        for (int r = lr; r < BM; r += ROWS_PER_STEP) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (t0 + r < T && rem > 0) {
                gfx103_load4<IsBF16>(X + (t0 + r) * K + kt + lc, rem, aligned8, v);
            }
            *reinterpret_cast<float4*>(&As[r * STR + lc]) = make_float4(v[0], v[1], v[2], v[3]);
        }
        #pragma unroll
        for (int r = lr; r < BN; r += ROWS_PER_STEP) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (n0 + r < N && rem > 0) {
                gfx103_load4<IsBF16>(W + (n0 + r) * K + kt + lc, rem, aligned8, v);
            }
            *reinterpret_cast<float4*>(&Bs[r * STR + lc]) = make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[(ty * 4 + i) * STR + k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[(tx * 4 + j) * STR + k];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t t = t0 + ty * 4 + i;
        if (t >= T) continue;
        float* yr = Y + t * ldy;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t n = n0 + tx * 4 + j;
            if (n < N) {
                yr[n] = (beta == 0.0f) ? acc[i][j] : (acc[i][j] + beta * yr[n]);
            }
        }
    }
}

template <int BM, int BN, int BK>
__global__ void __launch_bounds__((BM / 4) * (BN / 4))
f16_tiled_gfx103_grouped_kernel(F16GroupDevArgs args, int N, int K, bool aligned8) {
    constexpr int STR = BK + 4;
    __shared__ __align__(16) float As[BM * STR];
    __shared__ __align__(16) float Bs[BN * STR];
    const int tid = (int) threadIdx.x;
    const int tx = tid & ((BN / 4) - 1);
    const int ty = tid / (BN / 4);
    const int by = (int) blockIdx.y;

    int idx = 0;
    for (int i = 1; i < args.n; ++i) {
        if (by >= args.item[i].ty0) idx = i;
    }
    const auto& it = args.item[idx];
    const int T = it.T;
    const int64_t t0 = (int64_t) (by - it.ty0) * BM;
    const int64_t n0 = (int64_t) blockIdx.x * BN;
    const uint16_t* __restrict__ X = it.X;
    const uint16_t* __restrict__ W = it.W;
    float* __restrict__ Y = it.Y;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    const int lr = tid >> 2;
    const int lc = (tid & 3) * 4;
    constexpr int NTH = (BM / 4) * (BN / 4);
    constexpr int ROWS_PER_STEP = NTH / (BK / 4);

    for (int kt = 0; kt < K; kt += BK) {
        const int rem = K - kt - lc;
        #pragma unroll
        for (int r = lr; r < BM; r += ROWS_PER_STEP) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (t0 + r < T && rem > 0) {
                gfx103_load4<false>(X + (t0 + r) * K + kt + lc, rem, aligned8, v);
            }
            *reinterpret_cast<float4*>(&As[r * STR + lc]) = make_float4(v[0], v[1], v[2], v[3]);
        }
        #pragma unroll
        for (int r = lr; r < BN; r += ROWS_PER_STEP) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (n0 + r < N && rem > 0) {
                gfx103_load4<false>(W + (n0 + r) * K + kt + lc, rem, aligned8, v);
            }
            *reinterpret_cast<float4*>(&Bs[r * STR + lc]) = make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[(ty * 4 + i) * STR + k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[(tx * 4 + j) * STR + k];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t t = t0 + ty * 4 + i;
        if (t >= T) continue;
        float* yr = Y + t * N;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t n = n0 + tx * 4 + j;
            if (n < N) yr[n] = acc[i][j];
        }
    }
}

template <bool IsBF16>
void launch_f16_tiled_gfx103(const uint16_t* X, const uint16_t* W, float* Y,
                             int64_t T, int64_t N, int64_t K, int64_t ldy,
                             float beta, cudaStream_t s) {
    const bool aligned8 = ((K & 3) == 0) && (((uintptr_t) X & 7) == 0) && (((uintptr_t) W & 7) == 0);
    if (T <= 32) {
        const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((T + 31) / 32));
        f16_tiled_gfx103_kernel<32, 64, 16, IsBF16><<<grid, 128, 0, s>>>(X, W, Y, T, N, K, ldy, beta, aligned8);
    } else {
        const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64));
        f16_tiled_gfx103_kernel<64, 64, 16, IsBF16><<<grid, 256, 0, s>>>(X, W, Y, T, N, K, ldy, beta, aligned8);
    }
}

template <bool IsBF16>
__global__ void f16_fallback_gfx103_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                           float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                                           float beta) {
    const int64_t n = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = (int64_t) blockIdx.y;
    if (n >= N || t >= T) return;
    const uint16_t* xr = X + t * K;
    const uint16_t* wr = W + n * K;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        float xv, wv;
        if constexpr (IsBF16) {
            uint32_t xb = (uint32_t) xr[k] << 16, wb = (uint32_t) wr[k] << 16;
            __builtin_memcpy(&xv, &xb, 4);
            __builtin_memcpy(&wv, &wb, 4);
        } else {
            xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
            wv = __half2float(*reinterpret_cast<const __half*>(&wr[k]));
        }
        acc = fmaf(xv, wv, acc);
    }
    float& dst = Y[t * ldy + n];
    dst = (beta == 0.0f) ? acc : (acc + beta * dst);
}

struct HipLtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};
struct HipLtShape {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    bool has_algo = false;
    hipblasLtMatmulAlgo_t algo{};
};
std::mutex g_hip_lt_mu;
std::map<std::tuple<int, int, int64_t, int64_t, int64_t, int64_t>, HipLtPlan> g_hip_lt_cache;
std::map<std::tuple<int, int, int64_t, int64_t, int64_t, int>, HipLtShape> g_hip_lt_shapes;

static int hip_lt_t_bucket(int64_t T) {
    if (T <= 64) return 0;
    if (T <= 256) return 1;
    if (T <= 1024) return 2;
    return 3;
}

void hip_lt_gemm(cublasLtHandle_t lt, cudaDataType_t dt, int64_t N, int64_t T, int64_t K, const void* W, const void* X,
                 float* Y, int64_t ldy, float beta, void* ws, size_t ws_bytes, cudaStream_t stream, const char* what) {
    const float alpha = 1.0f;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    const auto key = std::make_tuple(dev, (int) dt, N, T, K, ldy);
    HipLtPlan plan{};
    bool reused_shape_algo = false;
    {
        std::lock_guard<std::mutex> lk(g_hip_lt_mu);
        auto it = g_hip_lt_cache.find(key);
        if (it != g_hip_lt_cache.end()) {
            plan = it->second;
        } else {
            const auto skey = std::make_tuple(dev, (int) dt, N, K, ldy, hip_lt_t_bucket(T));
            HipLtShape& sh = g_hip_lt_shapes[skey];
            if (!sh.op) {
                const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
                ck(cublasLtMatmulDescCreate(&sh.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), what);
                ck(cublasLtMatmulDescSetAttribute(sh.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta), what);
                ck(cublasLtMatmulDescSetAttribute(sh.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb), what);
                ck(cublasLtMatrixLayoutCreate(&sh.a, dt, (uint64_t) K, (uint64_t) N, K), what);
            }
            plan.op = sh.op;
            plan.a = sh.a;
            ck(cublasLtMatrixLayoutCreate(&plan.b, dt, (uint64_t) K, (uint64_t) T, K), what);
            ck(cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy), what);
            if (sh.has_algo) {
                plan.algo = sh.algo;
                reused_shape_algo = true;
            } else {
                cublasLtMatmulPreference_t pref = nullptr;
                ck(cublasLtMatmulPreferenceCreate(&pref), what);
                ck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof ws_bytes), what);
                cublasLtMatmulHeuristicResult_t res{};
                int got = 0;
                ck(cublasLtMatmulAlgoGetHeuristic(lt, plan.op, plan.a, plan.b, plan.c, plan.c, pref, 1, &res, &got), what);
                cublasLtMatmulPreferenceDestroy(pref);
                if (got == 0 || res.state != CUBLAS_STATUS_SUCCESS) {
                    basalt::log::error("basalt", "prefill gemm (%s): hipblasLtMatmulAlgoGetHeuristic found no algo for %lldx%lldx%lld",
                                       what, (long long) N, (long long) T, (long long) K);
                    std::exit(1);
                }
                plan.algo = res.algo;
                sh.algo = res.algo;
                sh.has_algo = true;
            }
            g_hip_lt_cache.emplace(key, plan);
        }
    }
    cublasStatus_t st = cublasLtMatmul(lt, plan.op, &alpha, W, plan.a, X, plan.b, &beta, Y, plan.c, Y, plan.c,
                                       &plan.algo, ws, ws_bytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS && reused_shape_algo) {
        std::lock_guard<std::mutex> lk(g_hip_lt_mu);
        cublasLtMatmulPreference_t pref = nullptr;
        ck(cublasLtMatmulPreferenceCreate(&pref), what);
        ck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof ws_bytes), what);
        cublasLtMatmulHeuristicResult_t res{};
        int got = 0;
        ck(cublasLtMatmulAlgoGetHeuristic(lt, plan.op, plan.a, plan.b, plan.c, plan.c, pref, 1, &res, &got), what);
        cublasLtMatmulPreferenceDestroy(pref);
        if (got == 0 || res.state != CUBLAS_STATUS_SUCCESS) {
            basalt::log::error("basalt", "prefill gemm (%s): hipblasLtMatmulAlgoGetHeuristic found no algo for %lldx%lldx%lld",
                               what, (long long) N, (long long) T, (long long) K);
            std::exit(1);
        }
        plan.algo = res.algo;
        g_hip_lt_cache[key].algo = res.algo;
        st = cublasLtMatmul(lt, plan.op, &alpha, W, plan.a, X, plan.b, &beta, Y, plan.c, Y, plan.c,
                            &plan.algo, ws, ws_bytes, stream);
    }
    ck(st, what);
}
#else
// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full
// window is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt.  A shape whose algorithm is not valid at every probed width takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

struct PinnedWidth {
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    bool ok = false;
    size_t need_ws = 0;
};

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<std::pair<int, int64_t>, PinnedWidth> bc;   // (device, T) -> (X, Y, algo_check)
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldy)];
    if (p.tried) return p;
    p.tried = true;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);                       // the heuristic of the card that must define the bits
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) PIN_T, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) PIN_T, ldy) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    bool found = false;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
    for (int i = 0; ok && i < got && !found; i++) {    // the best that keeps the K reduction in one pass
        int sp = 0;
        size_t ret = 0;
        if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
            cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                CUBLAS_STATUS_SUCCESS &&
            sp == 1) {
            p.algo = rs[i].algo;
            p.need_ws = rs[i].workspaceSize;
            found = true;
        }
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    ok = ok && found;                       // no split-K 1 candidate: every width takes cublasGemmEx
    for (int64_t t : PIN_PROBE) {           // the same algorithm has to be valid at every width
        if (!ok) break;
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        if (cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
        } else {
            cublasLtMatmulHeuristicResult_t chk{};
            ok = cublasLtMatmulAlgoCheck(g_pin_lt, p.op, p.a, bt, ct, ct, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS;
        }
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
    }
    p.ok = ok;
    if (!ok)
        basalt::log::warn("basalt", "prefill gemm: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return p;
}

// (X, Y) layouts and algo check of one (device, width) of a shape, made once.
PinnedWidth pinned_layouts(Pinned& p, cublasLtHandle_t lt, int device, int type, int64_t N, int64_t K, int64_t T,
                           int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    const auto key = std::make_pair(device, T);
    if (const auto it = p.bc.find(key); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {};
    }
    cublasLtMatmulHeuristicResult_t chk{};
    const bool ok = cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS;
    return p.bc.emplace(key, PinnedWidth{b, c, ok, ok ? chk.workspaceSize : 0}).first->second;
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's.  Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    basalt::log::warn("basalt", "prefill gemm: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
}

#endif  // !BASALT_BACKEND_HIP
detail::PleWarmGate& ple_warm_gate() {
    static detail::PleWarmGate gate;
    return gate;
}

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    (void) err;
    warm_prompt_kernels();
    {
        cudaFuncAttributes fa;
        (void) cudaFuncGetAttributes(&fa, thin_kernel<false>);
        (void) cudaGetLastError();
    }
    // Warm hipBLASLt Tensile library load during init instead of stalling the first prompt (~440 ms).
    // RDNA 2 (gfx103x) does not ship hipBLASLt Tensile libraries in ROCm 7.0.1 and uses launch_wmma_gfx11 / rocBLAS.
    if (!hip_is_gfx103(dev)) {
        cublasLtHandle_t lt = nullptr;
        uint8_t* tmp = nullptr;
        if (cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS &&
            cudaMalloc((void**) &tmp, 128u << 10) == cudaSuccess) {
            (void) cudaMemset(tmp, 0, 128u << 10);
            const void* W = tmp;
            const void* X = tmp + (32u << 10);
            float* Y = (float*) (tmp + (64u << 10));
            hip_lt_gemm(lt, CUDA_R_16BF, 64, 64, 64, W, X, Y, 64, 0.0f, nullptr, 0, nullptr, "hip_lt warmup bf16");
            hip_lt_gemm(lt, CUDA_R_16F, 64, 64, 64, W, X, Y, 64, 0.0f, nullptr, 0, nullptr, "hip_lt warmup f16");
            (void) cudaDeviceSynchronize();
        }
        if (tmp) (void) cudaFree(tmp);
        if (lt) cublasLtDestroy(lt);
        (void) cudaGetLastError();
    }
    return true;
#else
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev] != nullptr) return true;
    if (const cublasStatus_t s = cublasCreate(&g_prepared[dev]); s != CUBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    // The prompt path's kernel files, and cuBLAS's products at the prompt's shapes, now, on zeroed memory of its own:
    // each loads its kernels on the first launch (milliseconds to tens of milliseconds each, cuBLAS's heuristics too),
    // which would otherwise stall the first prompt.  The thin products (N <= 256) are our own kernel; cuBLAS keeps the
    // FP16 native projections and the PLE block's key and value products (BF16, at the chunk sizes of the list below).
    warm_prompt_kernels();
    {
        cudaFuncAttributes fa;
        (void) cudaFuncGetAttributes(&fa, thin_kernel<false>);
        (void) cudaGetLastError();
    }
    // The PLE products run over sub-batches of a long chunk (up to the whole chunk), and cuBLAS picks a different kernel
    // for a long M than for a short one: each distinct kernel loads on its first launch (about ten milliseconds the first
    // long one).  Warm a short and the long sizes a prompt chunk reaches; the long ones when the card has the room.
    const int64_t T16 = 256, N16 = 8192, K16 = 2048, E = basalt::kernels::ple_n_embd(), HD = basalt::kernels::ple_hc_dim();
    size_t free_b = 0, total_b = 0;
    const bool have_mem = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
    if (!have_mem) (void) cudaGetLastError();
    auto warm_need = [&](int64_t t) -> size_t {
        return (size_t) t * std::max(HD, E) * 4 + (size_t) t * std::max(K16, E) * 2 +
               (size_t) std::max(N16 * K16, HD * E) * 2 + (96u << 20);
    };
    if (!have_mem || !detail::ple_warm_fits(free_b, warm_need(4096))) return true;
    std::vector<int64_t> warm_t = {4096};
    for (const int64_t t : {16384, 32768}) {
        if (detail::ple_warm_fits(free_b, warm_need(t), 4ull << 30)) warm_t.push_back(t);   // leave the card's other users their room
    }
    const int64_t kWarmMax = warm_t.back();
    const size_t wb = (size_t) std::max(N16 * K16, HD * E) * 2, xb = (size_t) kWarmMax * std::max(K16, E) * 2,
                 yb = (size_t) kWarmMax * std::max(N16, HD) * 4, wsb = 32u << 20;
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, wb + xb + yb + wsb) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;   // no room for the warm-up: the first prompt pays the loads
    }
    cublasHandle_t h = g_prepared[dev];
    void *W = tmp, *X = tmp + wb, *ws = tmp + wb + xb + yb;
    float* Y = (float*) (tmp + wb + xb);
    const float alpha = 1.0f, beta = 0.0f;
    cudaMemset(tmp, 0, wb + xb);
    note(cublasSetWorkspace(h, ws, wsb), "cublasSetWorkspace");
    note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N16, (int) T16, (int) K16, &alpha, W, CUDA_R_16F, (int) K16, X,
                      CUDA_R_16F, (int) K16, &beta, Y, CUDA_R_32F, (int) N16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
         "cublasGemmEx f16 warm-up");
    for (const int64_t wt : warm_t)
        for (const int64_t n : {HD, E})
            note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) wt, (int) E, &alpha, W, CUDA_R_16BF, (int) E, X,
                              CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx bf16 warm-up");
    cudaDeviceSynchronize();
    note(cublasSetWorkspace(h, nullptr, 0), "cublasSetWorkspace");
    cudaFree(tmp);
    return true;
#endif
}

void Gemm::warm_ple_products(int64_t rows) {
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    (void) rows;
    return;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const int64_t E = basalt::kernels::ple_n_embd(), HD = basalt::kernels::ple_hc_dim();
    auto query_free = [](size_t& free_b) -> bool {
        size_t total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    ple_warm_gate().try_schedule(dev, rows, E, HD, query_free, [dev, rows, E, HD](const detail::PleWarmPlan& plan) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess ||
            !detail::ple_warm_fits(free_b, plan.need_bytes)) {
            (void) cudaGetLastError();
            return;
        }
        cublasHandle_t h = nullptr;
        cudaStream_t st = nullptr;
        uint8_t* tmp = nullptr;
        if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS &&
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
            cudaMalloc((void**) &tmp, plan.alloc_bytes) == cudaSuccess) {
            void *W = tmp, *X = tmp + plan.wb, *ws = tmp + plan.wb + plan.xb + plan.yb;
            float* Y = (float*) (tmp + plan.wb + plan.xb);
            const float alpha = 1.0f, beta = 0.0f;
            cudaMemsetAsync(tmp, 0, plan.wb + plan.xb, st);
            cublasSetStream(h, st);
            cublasSetWorkspace(h, ws, plan.wsb);
            for (const int64_t n : {HD, E})
                cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) rows, (int) E, &alpha, W, CUDA_R_16BF,
                             (int) E, X, CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaStreamSynchronize(st);
        }
        if (h != nullptr) cublasDestroy(h);
        if (st != nullptr) cudaStreamDestroy(st);
        if (tmp != nullptr) cudaFree(tmp);
        (void) cudaGetLastError();
    });
#endif
}

Gemm::~Gemm() {
    const core::OnDevice od(device_);
#if !defined(BASALT_BACKEND_HIP) && !defined(__HIPCC__)
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
#endif
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    device_ = dev;
    stream_ = stream;
    external_ = true;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    if (const cublasStatus_t s = cublasLtCreate((cublasLtHandle_t*) &lt_); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: hipblasLtCreate: status " + std::to_string((int) s);
        return false;
    }
#else
    cublasHandle_t h = nullptr;
    if (dev >= 0 && dev < 16 && g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
#endif
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
#if !defined(BASALT_BACKEND_HIP) && !defined(__HIPCC__)
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
#endif
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) device_ = dev;
    stream_ = stream;
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    ws_bytes_ = ws;
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    if (const cublasStatus_t s = cublasLtCreate((cublasLtHandle_t*) &lt_); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: hipblasLtCreate: status " + std::to_string((int) s);
        return false;
    }
#else
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
#endif
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16BF, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx");
}

void Gemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   float beta, const char* what) {
    if ((type == CUDA_R_16BF || type == CUDA_R_16F) && thin_fits(X, W, N, K, beta)) {
        thin(type == CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, (cudaStream_t) stream_);
        return;
    }
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    if ((type == CUDA_R_16F || type == CUDA_R_16BF) && hip_is_gfx103(device_)) {
        const cudaStream_t s = (cudaStream_t) stream_;
        if (type == CUDA_R_16BF)
            launch_f16_tiled_gfx103<true>(X, W, Y, T, N, K, ldy, beta, s);
        else
            launch_f16_tiled_gfx103<false>(X, W, Y, T, N, K, ldy, beta, s);
        return;
    }
    if ((type == CUDA_R_16F || type == CUDA_R_16BF) &&
        (hip_is_gfx11(device_) || hip_is_gfx12(device_)) && (K % 32) == 0 &&
        ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0 && (beta == 0.0f || beta == 1.0f)) {
        const cudaStream_t s = (cudaStream_t) stream_;
        const bool is12 = hip_is_gfx12(device_);
        if (type == CUDA_R_16BF)
            launch_wmma_gfx11<true>(X, W, Y, T, N, K, ldy, beta, workspace_, ws_bytes_, s, is12);
        else
            launch_wmma_gfx11<false>(X, W, Y, T, N, K, ldy, beta, workspace_, ws_bytes_, s, is12);
        return;
    }
    hip_lt_gemm((cublasLtHandle_t) lt_, (cudaDataType_t) type, N, T, K, W, X, Y, ldy, beta, workspace_, ws_bytes_,
                (cudaStream_t) stream_, what);
    return;
#else
    const float alpha = 1.0f;
    if (lt_ != nullptr && (device_ == 0 || basalt::core::diagnostics().main_card_bits)) {
        // The shape's one algorithm, whatever this launch's width (#132).  A peer stage keeps its own cuBLAS choice
        // unless the diagnostic asks it to read with the main card's bits, as before.
        Pinned& p = pinned(type, N, K, ldy, ws_bytes_);
        if (p.ok && p.need_ws <= ws_bytes_) {
            const PinnedWidth w = pinned_layouts(p, (cublasLtHandle_t) lt_, device_, type, N, K, T, ldy);
            if (w.b != nullptr && w.ok && w.need_ws <= ws_bytes_) {
                ck(cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, w.b, &beta, Y, w.c, Y, w.c,
                                  &p.algo, workspace_, ws_bytes_, (cudaStream_t) stream_),
                   "cublasLtMatmul");
                return;
            }
            warn_width_fallback(p, T, N, K);
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) K, X, (cudaDataType_t) type, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
#endif
}

void Gemm::i8_multi(const uint16_t* X, int x_type, int64_t T, int64_t K, const I8Out* outs, int n, prefill::i8::Epilogue epi) {
    if (T <= 0 || n <= 0) return;
    if (prefill::i8::plane_bytes(T, K) > i8_act_bytes_) {
        basalt::log::error("basalt", "prefill i8: %lld x %lld activations past the bound plane", (long long) T, (long long) K);
        std::exit(1);
    }
    if (X != nullptr)
        prefill::i8::quantize(X, x_type == 1 ? prefill::i8::In::F16 : prefill::i8::In::BF16, T, K, K, i8_act_, stream_);
    prefill::i8::Segment seg[prefill::i8::kMaxSegments];
    for (int i = 0; i < n; ++i)
        seg[i] = {outs[i].codes, outs[i].N, outs[i].Y, outs[i].ldy > 0 ? outs[i].ldy : outs[i].N, (const float*) outs[i].scales};
    // the dequantization scratch is free between products: a split-K product's int32 sums
    prefill::i8::gemm_segmented(seg, n, K, i8_act_, T, epi, stream_, scratch_, (size_t) scratch_elems_ * sizeof(uint16_t));
}

void Gemm::bind_i8(void* plane, size_t bytes) {
    i8_act_ = plane;
    i8_act_bytes_ = bytes;
}

void Gemm::i8(const uint16_t* X, int x_type, const void* codes, const void* scales, float* Y, int64_t T, int64_t N, int64_t K,
              int64_t ldy, float beta) {
    const I8Out o{codes, scales, N, Y, ldy};
    i8_multi(X, x_type, T, K, &o, 1, beta != 0.0f ? prefill::i8::Epilogue::Add : prefill::i8::Epilogue::Store);
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    basalt::kernels::Hc8View v;
    if (basalt::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::kernels::hc8_dequant_bf16(v, r0, n, scratch_, stream_);
            bf16(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy);
}

void Gemm::bf16_multi(const uint16_t* X, const BF16Seg* segs, int n, int64_t T, int64_t K) {
    bool one_launch = n >= 1 && n <= 3;
    for (int i = 0; one_launch && i < n; ++i) {
        basalt::kernels::Hc8View v;
        one_launch = !(basalt::kernels::hc8_view(segs[i].W, v) && v.owned) && thin_fits(X, segs[i].W, segs[i].N, K, 0.0f);
    }
    if (!one_launch) {
        for (int i = 0; i < n; ++i) bf16_w(X, segs[i].W, segs[i].Y, T, segs[i].N, K, segs[i].ldy);
        return;
    }
    ThinSegs sg{};
    sg.n = n;
    for (int i = 0; i < n; ++i) {
        sg.W[i] = segs[i].W; sg.Y[i] = segs[i].Y; sg.N[i] = (int) segs[i].N;
        sg.ldy[i] = segs[i].ldy > 0 ? segs[i].ldy : segs[i].N;
    }
    thin_launch(false, X, sg, T, K, 0.0f, (cudaStream_t) stream_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin products: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::kernels::Hc8View v;
    if (!basalt::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    basalt::kernels::hc8_dequant_bf16(v, 0, N, scratch_, stream_);
    return scratch_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx f16");
}

#if defined(__HIPCC__)
struct Fp8W128GroupDevItem {
    const uint16_t* X;
    const uint8_t* W;
    const float* Ws;
    float* Y;
    int T;
    int tile_y0;
};

struct Fp8W128GroupDevArgs {
    Fp8W128GroupDevItem item[16];
    int n;
};

#if defined(__gfx1200__) || defined(__gfx1201__)
using fp8_g_v2i32 = int __attribute__((ext_vector_type(2)));
using fp8_g_v8f32 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t pack4_fp8_e4m3_f32(float a0, float a1, float a2, float a3) {
    uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(a0, a1, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(a2, a3, p, true);
}

__device__ __forceinline__ uint4 quant16_f16_to_fp8(uint4 r0, uint4 r1, float inv) {
    const __half* h0 = reinterpret_cast<const __half*>(&r0);
    const __half* h1 = reinterpret_cast<const __half*>(&r1);
    auto qf = [&](__half h) {
        return fmaxf(-448.0f, fminf(448.0f, __half2float(h) * inv));
    };
    uint4 out;
    out.x = pack4_fp8_e4m3_f32(qf(h0[0]), qf(h0[1]), qf(h0[2]), qf(h0[3]));
    out.y = pack4_fp8_e4m3_f32(qf(h0[4]), qf(h0[5]), qf(h0[6]), qf(h0[7]));
    out.z = pack4_fp8_e4m3_f32(qf(h1[0]), qf(h1[1]), qf(h1[2]), qf(h1[3]));
    out.w = pack4_fp8_e4m3_f32(qf(h1[4]), qf(h1[5]), qf(h1[6]), qf(h1[7]));
    return out;
}

__device__ __forceinline__ float amax8_f16(uint4 r) {
    const __half* h = reinterpret_cast<const __half*>(&r);
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(__half2float(h[i])));
    return m;
}
#endif

// Native gfx12 FP8 (e4m3) grouped WMMA GEMM with block-128 weight scales and on-the-fly block-128 X quantization.
// Supports (BM=64, BN=128, WM=2, WN=2) and (BM=16, BN=128, WM=1, WN=4), both 128 threads (4 warps), BK=128.
template<int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32)
fp8_wmma_gfx12_grouped_kernel(Fp8W128GroupDevArgs args, int N, int K) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BK = 128;
    constexpr int MT = (BM / WM) / 16;
    constexpr int NT = (BN / WN) / 16;
    const int by = (int) blockIdx.y;
    int gi = 0;
    while (gi + 1 < args.n && by >= args.item[gi + 1].tile_y0) ++gi;
    const Fp8W128GroupDevItem& it = args.item[gi];
    const int T = it.T;
    const int m0 = (by - it.tile_y0) * BM;
    const int n0 = (int) blockIdx.x * BN;
    if (m0 >= T || n0 >= N) return;

    __shared__ __align__(16) uint8_t As[BM][BK];
    __shared__ __align__(16) uint8_t Bs[BN][BK];
    __shared__ float xs[BM];
    __shared__ float ws[BN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WN;
    const int wn = warp % WN;
    const int m_warp = wm * (BM / WM);
    const int n_warp = wn * (BN / WN);
    const int l_row = lane & 15;
    const int l_hk = (lane >> 4) * 8;
    const int d_col = lane & 15;
    const int d_r0 = (lane >> 4) * 8;

    fp8_g_v8f32 acc_tot[MT][NT];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int nj = 0; nj < NT; ++nj)
            acc_tot[mi][nj] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int nkb = K / BK;
    for (int kb = 0; kb < nkb; ++kb) {
        const int k0 = kb * BK;

        // 1. Load & quantize X [BM, 128] FP16 -> FP8 into XOR-swizzled As[BM][128] + xs[BM]
        if constexpr (BM == 64) {
            const int r = tid >> 1;
            const int seg = tid & 1;   // 0: k 0..63, 1: k 64..127
            const int gr = m0 + r;
            uint4 raw[8];
            if (gr < T) {
                const uint4* xp = reinterpret_cast<const uint4*>(it.X + (size_t) gr * K + k0 + seg * 64);
#pragma unroll
                for (int u = 0; u < 8; ++u) raw[u] = xp[u];
            } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) raw[u] = {0u, 0u, 0u, 0u};
            }
            float amax = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) amax = fmaxf(amax, amax8_f16(raw[u]));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            if (seg == 0) xs[r] = amax * (1.0f / 448.0f);
            const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int blk = seg * 4 + u;
                const int swz = (blk ^ (r & 7)) * 16;
                *reinterpret_cast<uint4*>(&As[r][swz]) = quant16_f16_to_fp8(raw[2 * u], raw[2 * u + 1], inv);
            }
        } else {
            // BM == 16: 8 threads per row, each thread handles 16 FP16s (1 uint4 of FP8)
            const int r = tid >> 3;
            const int seg = tid & 7;
            const int gr = m0 + r;
            uint4 r0 = {0u, 0u, 0u, 0u}, r1 = {0u, 0u, 0u, 0u};
            if (gr < T) {
                const uint4* xp = reinterpret_cast<const uint4*>(it.X + (size_t) gr * K + k0 + seg * 16);
                r0 = xp[0];
                r1 = xp[1];
            }
            float amax = fmaxf(amax8_f16(r0), amax8_f16(r1));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            if (seg == 0) xs[r] = amax * (1.0f / 448.0f);
            const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            const int swz = (seg ^ (r & 7)) * 16;
            *reinterpret_cast<uint4*>(&As[r][swz]) = quant16_f16_to_fp8(r0, r1, inv);
        }

        // 2. Load W [128, 128] FP8 into XOR-swizzled Bs[128][128] + ws[128] (1 row per thread, burst-loaded)
        {
            const int gn = n0 + tid;
            if (gn < N) {
                const uint4* wp = reinterpret_cast<const uint4*>(it.W + (size_t) gn * K + k0);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int swz = (u ^ (tid & 7)) * 16;
                    *reinterpret_cast<uint4*>(&Bs[tid][swz]) = wp[u];
                }
                ws[tid] = it.Ws[(size_t) gn * nkb + kb];
            } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int swz = (u ^ (tid & 7)) * 16;
                    *reinterpret_cast<uint4*>(&Bs[tid][swz]) = {0u, 0u, 0u, 0u};
                }
                ws[tid] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Compute 8 x 16-K FP8 WMMA steps into block accumulator, then scale-accumulate
        fp8_g_v8f32 acc_blk[MT][NT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi)
#pragma unroll
            for (int nj = 0; nj < NT; ++nj)
                acc_blk[mi][nj] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        __builtin_amdgcn_s_setprio(1);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            fp8_g_v2i32 a[MT], b[NT];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int ar = m_warp + mi * 16 + l_row;
                a[mi] = *reinterpret_cast<const fp8_g_v2i32*>(&As[ar][((u ^ (ar & 7)) * 16) + l_hk]);
            }
#pragma unroll
            for (int nj = 0; nj < NT; ++nj) {
                const int br = n_warp + nj * 16 + l_row;
                b[nj] = *reinterpret_cast<const fp8_g_v2i32*>(&Bs[br][((u ^ (br & 7)) * 16) + l_hk]);
            }
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int nj = 0; nj < NT; ++nj)
                    acc_blk[mi][nj] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a[mi], b[nj], acc_blk[mi][nj]);
        }
        __builtin_amdgcn_s_setprio(0);

        float sw[NT];
#pragma unroll
        for (int nj = 0; nj < NT; ++nj) sw[nj] = ws[n_warp + nj * 16 + d_col];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sx = xs[m_warp + mi * 16 + d_r0 + i];
#pragma unroll
                for (int nj = 0; nj < NT; ++nj)
                    acc_tot[mi][nj][i] = fmaf(acc_blk[mi][nj][i], sx * sw[nj], acc_tot[mi][nj][i]);
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: store FP32 Y
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gr = m0 + m_warp + mi * 16 + d_r0 + i;
            if (gr >= T) continue;
            float* yp = it.Y + (size_t) gr * N;
#pragma unroll
            for (int nj = 0; nj < NT; ++nj) {
                const int gc = n0 + n_warp + nj * 16 + d_col;
                if (gc < N) yp[gc] = acc_tot[mi][nj][i];
            }
        }
    }
#else
    (void) args; (void) N; (void) K;
#endif
}
#endif

void Gemm::f16_grouped(const F16GroupItem* items, int n, int64_t N, int64_t K) {
    if (n <= 0 || N <= 0) return;
#if defined(__HIPCC__)
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (n > 1 && n <= 16 && hip_is_gfx103(dev) && K > 0) {
        const cudaStream_t s = (cudaStream_t) stream_;
        bool aligned8 = (K & 3) == 0;
        if (aligned8) {
            for (int i = 0; i < n; ++i) {
                if (items[i].T <= 0) continue;
                if ((((uintptr_t) items[i].X | (uintptr_t) items[i].W) & 7u) != 0) {
                    aligned8 = false;
                    break;
                }
            }
        }
        F16GroupItem b0[16], b1[16];
        int n0 = 0, n1 = 0;
        for (int i = 0; i < n; ++i) {
            if (items[i].T <= 0) continue;
            if (items[i].T > 32) b0[n0++] = items[i];
            else b1[n1++] = items[i];
        }
        auto dispatch_gfx103 = [&](const F16GroupItem* b, int nb, int bm, int nth) {
            if (nb <= 0) return;
            if (nb == 1) {
                launch_f16_tiled_gfx103<false>(b[0].X, b[0].W, b[0].Y, b[0].T, N, K, N, 0.0f, s);
                return;
            }
            F16GroupDevArgs args{};
            args.n = nb;
            int ty = 0;
            for (int i = 0; i < nb; ++i) {
                args.item[i] = {b[i].X, b[i].W, b[i].Y, (int) b[i].T, ty};
                ty += (int) ((b[i].T + bm - 1) / bm);
            }
            const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ty);
            if (bm == 64)
                f16_tiled_gfx103_grouped_kernel<64, 64, 16><<<grid, nth, 0, s>>>(args, (int) N, (int) K, aligned8);
            else
                f16_tiled_gfx103_grouped_kernel<32, 64, 16><<<grid, nth, 0, s>>>(args, (int) N, (int) K, aligned8);
        };
        dispatch_gfx103(b0, n0, 64, 256);
        dispatch_gfx103(b1, n1, 32, 128);
        return;
    }
    if (n > 1 && n <= 16 && (hip_is_gfx11(dev) || hip_is_gfx12(dev)) && (K % 32) == 0 && K > 0) {
        bool aligned = true;
        for (int i = 0; i < n; ++i) {
            if (items[i].T <= 0) continue;
            if ((((uintptr_t) items[i].X | (uintptr_t) items[i].W) & 15u) != 0) {
                aligned = false;
                break;
            }
        }
        if (aligned) {
            const cudaStream_t s = (cudaStream_t) stream_;
            const bool is12 = hip_is_gfx12(dev);
            const bool can128 = (N >= 128 && (K % 64) == 0);
            const int b0_min_t = is12 ? 48 : 96;
            // Bucket 0: T >= 96 (gfx11: 128x128x64) or T >= 48 (gfx12: 64x128x64, 2 WGs/CU), Bucket 1: 32 < T < b0_min_t, Bucket 2: T <= 32
            F16GroupItem b0[16], b1[16], b2[16];
            int n0 = 0, n1 = 0, n2 = 0;
            int64_t max2 = 0;
            for (int i = 0; i < n; ++i) {
                if (items[i].T <= 0) continue;
                if (can128 && items[i].T >= b0_min_t) b0[n0++] = items[i];
                else if (items[i].T > 32) b1[n1++] = items[i];
                else {
                    b2[n2++] = items[i];
                    if (items[i].T > max2) max2 = items[i].T;
                }
            }
            auto dispatch_bucket = [&](const F16GroupItem* b, int nb, int bm, int bn, int nth, int mode) {
                if (nb <= 0) return;
                if (nb == 1) {
                    launch_wmma_gfx11<false>(b[0].X, b[0].W, b[0].Y, b[0].T, N, K, N, 0.0f, workspace_, ws_bytes_, s, is12);
                    return;
                }
                F16GroupDevArgs args{};
                args.n = nb;
                int ty = 0;
                for (int i = 0; i < nb; ++i) {
                    args.item[i] = {b[i].X, b[i].W, b[i].Y, (int) b[i].T, ty};
                    ty += (int) ((b[i].T + bm - 1) / bm);
                }
                const int gx = (int) ((N + bn - 1) / bn);
                const dim3 grid((unsigned) gx, (unsigned) ty);
                if (mode == 0)
                    f16_wmma_gfx11_grouped_kernel<128, 128, 4, 2, 64><<<grid, nth, 0, s>>>(args, (int) N, (int) K);
                else if (mode == 4)
                    f16_wmma_gfx11_grouped_kernel<64, 128, 2, 4, 64><<<grid, nth, 0, s>>>(args, (int) N, (int) K);
                else if (mode == 1)
                    f16_wmma_gfx11_grouped_kernel<32, 32, 1, 1, 32><<<grid, nth, 0, s>>>(args, (int) N, (int) K);
                else if (mode == 2)
                    f16_wmma_gfx11_grouped_kernel<16, 32, 1, 1, 32><<<grid, nth, 0, s>>>(args, (int) N, (int) K);
                else
                    f16_wmma_gfx11_grouped_kernel<16, 16, 1, 1, 32><<<grid, nth, 0, s>>>(args, (int) N, (int) K);
            };
            if (is12) {
                dispatch_bucket(b0, n0, 64, 128, 128, 4);
                dispatch_bucket(b1, n1, 32, 32, 128, 1);
            } else {
                dispatch_bucket(b0, n0, 128, 128, 256, 0);
                if (can128 && hip_is_gfx11(dev))
                    dispatch_bucket(b1, n1, 64, 128, 128, 4);
                else
                    dispatch_bucket(b1, n1, 32, 32, 128, 1);
            }
            if (max2 <= 16)
                dispatch_bucket(b2, n2, 16, 16, 32, 3);
            else
                dispatch_bucket(b2, n2, 16, 32, 64, 2);
            return;
        }
    }
#endif
    for (int i = 0; i < n; ++i) f16(items[i].X, items[i].W, items[i].Y, items[i].T, N, K);
}

void Gemm::fp8_w128_grouped(const Fp8W128GroupItem* items, int n, int64_t N, int64_t K) {
    if (n <= 0 || N <= 0 || K <= 0) return;
#if defined(__HIPCC__)
    const cudaStream_t s = (cudaStream_t) stream_;
    Fp8W128GroupItem b_big[16], b_sml[16];
    int n_big = 0, n_sml = 0;
    for (int i = 0; i < n && i < 16; ++i) {
        if (items[i].T <= 0) continue;
        if (items[i].T >= 32) b_big[n_big++] = items[i];
        else b_sml[n_sml++] = items[i];
    }
    auto dispatch = [&](const Fp8W128GroupItem* b, int nb, int bm) {
        if (nb <= 0) return;
        Fp8W128GroupDevArgs args{};
        args.n = nb;
        int ty = 0;
        for (int i = 0; i < nb; ++i) {
            args.item[i] = {b[i].X, b[i].W, b[i].Ws, b[i].Y, (int) b[i].T, ty};
            ty += (int) ((b[i].T + bm - 1) / bm);
        }
        const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ty);
        if (bm == 64)
            fp8_wmma_gfx12_grouped_kernel<64, 128, 2, 2><<<grid, 128, 0, s>>>(args, (int) N, (int) K);
        else
            fp8_wmma_gfx12_grouped_kernel<16, 128, 1, 4><<<grid, 128, 0, s>>>(args, (int) N, (int) K);
    };
    dispatch(b_big, n_big, 64);
    dispatch(b_sml, n_sml, 16);
#else
    (void) items; (void) n; (void) N; (void) K;
#endif
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (ldy <= 0) ldy = N;
    if (ggml_type == kQ8_0) {   // the int8 tensor cores (q8_multi)
        const Q8Out o{W_blocks, N, Y, ldy};
        q8_multi(X, T, K, &o, 1, beta != 0.0f ? prefill::q8::Epilogue::Add : prefill::q8::Epilogue::Store);
        return;
    }
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

void Gemm::q8_act(const uint16_t* X, int64_t T, int64_t K) {
    if (prefill::q8::act_bytes(T, K) > i8_act_bytes_) {
        basalt::log::error("basalt", "prefill q8: %lld x %lld activations past the bound plane", (long long) T, (long long) K);
        std::exit(1);
    }
    prefill::q8::quantize_h(X, false, T, K, K, i8_act_, stream_);
}

int64_t Gemm::q8_rows(int64_t N, int64_t K) const {
    // the most rows (all of them, or a multiple of 128) whose planes fit the scratch
    const auto fits = [&](int64_t n) {
        return (((size_t) n * (size_t) K + 15) & ~size_t(15)) + prefill::q8::scale_plane_bytes(n, K) <=
               (size_t) scratch_elems_ * sizeof(uint16_t);
    };
    if (fits(N)) return N;
    int64_t n = (N / 128) * 128;
    while (n > 0 && !fits(n)) n -= 128;
    if (n <= 0) {
        basalt::log::error("basalt", "prefill q8: no scratch for the planes of 128 rows of %lld", (long long) K);
        std::exit(1);
    }
    return n;
}

prefill::q8::Segment Gemm::q8_planes(const void* W_blocks, int64_t r0, int64_t n, int64_t K, float* Y, int64_t ldy) {
    int8_t* codes = reinterpret_cast<int8_t*>(scratch_);
    uint16_t* scales = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(scratch_) +
                                                   (((size_t) n * (size_t) K + 15) & ~size_t(15)));
    prefill::q8::from_q8_0(W_blocks, r0, n, K, codes, scales, stream_);
    return prefill::q8::Segment{codes, n, scales, Y, ldy};
}

void Gemm::q8_multi(const uint16_t* X, int64_t T, int64_t K, const Q8Out* outs, int n, prefill::q8::Epilogue epi) {
    if (T <= 0 || n <= 0) return;
    q8_act(X, T, K);   // once for every output
    const bool bf = epi == prefill::q8::Epilogue::StoreBF16;
    const auto out_ptr = [&](const Q8Out& o, int64_t r0) {
        return bf ? reinterpret_cast<float*>(static_cast<uint16_t*>(o.Y) + r0) : static_cast<float*>(o.Y) + r0;
    };
    const auto plane_bytes = [&](int64_t rows) {
        return (((size_t) rows * (size_t) K + 15) & ~size_t(15)) + ((prefill::q8::scale_plane_bytes(rows, K) + 15) & ~size_t(15));
    };
    // every output's planes side by side in the scratch when they fit: one launch for up to three outputs
    size_t all = 0;
    for (int i = 0; i < n; ++i) all += plane_bytes(outs[i].N);
    if (n <= 3 && all <= (size_t) scratch_elems_ * sizeof(uint16_t)) {
        prefill::q8::Segment sg[3];
        uint8_t* at = reinterpret_cast<uint8_t*>(scratch_);
        for (int i = 0; i < n; ++i) {
            const Q8Out& o = outs[i];
            int8_t* codes = reinterpret_cast<int8_t*>(at);
            uint16_t* scales = reinterpret_cast<uint16_t*>(at + (((size_t) o.N * (size_t) K + 15) & ~size_t(15)));
            prefill::q8::from_q8_0(o.W_blocks, 0, o.N, K, codes, scales, stream_);
            sg[i] = prefill::q8::Segment{codes, o.N, scales, out_ptr(o, 0), o.ldy > 0 ? o.ldy : o.N};
            at += plane_bytes(o.N);
        }
        prefill::q8::gemm_segmented(sg, n, K, i8_act_, T, epi, stream_);
        return;
    }
    for (int i = 0; i < n; ++i) {
        const Q8Out& o = outs[i];
        const int64_t ldy = o.ldy > 0 ? o.ldy : o.N;
        const int64_t rows = q8_rows(o.N, K);
        for (int64_t r0 = 0; r0 < o.N; r0 += rows) {
            const int64_t m = std::min(rows, o.N - r0);
            const prefill::q8::Segment sg = q8_planes(o.W_blocks, r0, m, K, out_ptr(o, r0), ldy);
            prefill::q8::gemm_segmented(&sg, 1, K, i8_act_, T, epi, stream_);
        }
    }
}

namespace {
template <int Pack>
__global__ void narrow_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t rows, int64_t width,
                                   int64_t ldy) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * Pack;
    if (i >= rows * width) return;
    const int64_t j = width == ldy ? i : i + (i / width) * (ldy - width);
    if constexpr (Pack == 4) {
        const float4 v = *reinterpret_cast<const float4*>(src + i);
        const uint32_t b0 = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.x)) |
                            ((uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.y)) << 16);
        const uint32_t b1 = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.z)) |
                            ((uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.w)) << 16);
        *reinterpret_cast<uint2*>(dst + j) = make_uint2(b0, b1);
    } else {
        dst[j] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
    }
}
__global__ void swiglu_pair_f16_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                       uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __uint_as_float((uint32_t) g[i] << 16), b = __uint_as_float((uint32_t) u[i] << 16);
    const float h = a / (1.0f + __expf(-a)) * b;
    out[i] = __half_as_ushort(__float2half_rn(isnan(h) ? h : fminf(fmaxf(h, -65504.0f), 65504.0f)));
}
unsigned blocks_of(int64_t n) { return (unsigned) ((n + 255) / 256); }
}  // namespace

void Gemm::native_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y, int64_t T, int64_t N, int64_t K,
                       int64_t ldy) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ggml_type == kQ8_0) {   // the int8 tensor cores (q8_multi), the BF16 rows written by the product itself
        const Q8Out o{W_blocks, N, Y, ldy};
        q8_multi(X, T, K, &o, 1, prefill::q8::Epilogue::StoreBF16);
        return;
    }
    // the weight's rows dequantized once (in row slices when the scratch cannot hold them all), then every token of the
    // chunk against them, as many at a time as the FP32 buffer holds
    const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
    if (rows <= 0 || scratch_ == nullptr || nat_ == nullptr || nat_elems_ < rows) {
        basalt::log::error("basalt", "prefill gemm: no buffer for a native product of %lld x %lld", (long long) N, (long long) K);
        std::exit(1);
    }
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min<int64_t>(rows, N - r0);
        basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
        const int64_t tb = nat_elems_ / n;
        for (int64_t t0 = 0; t0 < T; t0 += tb) {
            const int64_t m = std::min<int64_t>(tb, T - t0);
            f16(X + t0 * K, scratch_, nat_, m, n, K, n);
            uint16_t* dst = Y + t0 * ldy + r0;
            // A slice may start inside a row. All its rows must keep the vector alignment.
            if (n % 4 == 0 && ldy % 4 == 0 && ((uintptr_t) nat_ & 15) == 0 && ((uintptr_t) dst & 7) == 0)
                narrow_bf16_kernel<4><<<blocks_of(m * n / 4), 256, 0, (cudaStream_t) stream_>>>(nat_, dst, m, n, ldy);
            else
                narrow_bf16_kernel<1><<<blocks_of(m * n), 256, 0, (cudaStream_t) stream_>>>(nat_, dst, m, n, ldy);
        }
    }
}

void swiglu_pair_f16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t rows, int64_t width, void* stream) {
    if (rows > 0) swiglu_pair_f16_kernel<<<blocks_of(rows * width), 256, 0, (cudaStream_t) stream>>>(g, u, out, rows * width);
}

}  // namespace basalt::prefill
