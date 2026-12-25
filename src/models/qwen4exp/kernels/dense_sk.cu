// src/models/qwen4exp/kernels/dense_sk.cu - int8-row projections of a decode window of any width: tiles of 1 to 8 tokens
// in one pass over the weights, and windows past 8 tokens in dense_sk_mma_kernel, the same arithmetic on tensor cores.
// In the tile kernel a warp owns a weight row and every lane holds a contiguous run of it in registers before the
// activations arrive (the loads are in flight beside the previous kernel's tail); the window's q8_1 rows are staged in shared memory
// once per CTA.  The shape follows NInfer's sliced-K projection kernels (Apache-2.0).
//
// A row's float arithmetic is dense_tc's int8 path, term for term, so a window's rows carry the bits of the tensor-core
// kernels (and of the mid chain, which shares them) at any window size: exact int32 dots of the 32-value blocks, each
// logical warp's blocks added in order (acc = fmaf(d_x, dot, acc)), the logical warps' sums in dense_tc's order, the row
// scale last.  Logical warp w = 4 q + h owns blocks 16 c + 4 h .. + 3 of the 512-value chunks c = q, q + Q, .. (Q = 2
// at K = 2048, the pair kernel; 6 at K = 4096, the one-matrix kernel's 24 logical warps).
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/gpu/hip_mma.cuh"
#if !defined(BASALT_BACKEND_HIP)
#include <cuda_fp16.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kRowsPerCta = 8;   // a warp a row
constexpr int kQ81B = 36;        // q8_1 block: half2 (d, sum), 32 codes

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
__device__ __forceinline__ uint4 dense_stream16(const void* p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX11)
    using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(__builtin_nontemporal_load(q + 0), __builtin_nontemporal_load(q + 1),
                      __builtin_nontemporal_load(q + 2), __builtin_nontemporal_load(q + 3));
#endif
}
#endif

__device__ __forceinline__ void dense_lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
#elif defined(BASALT_HIP_GFX11)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
#else
    __syncthreads();
#endif
}

// The lanes' share of a row: CH 16-byte chunks (NBL = CH / 2 blocks).  K = 4096: lane L holds logical warp
// (q, h)'s chunk c = L / 4 (h = L % 4) whole; K = 2048: lanes 2 G and 2 G + 1 split chunk-quarter G's four blocks.
// A logical warp's chain runs through its lanes in order: step(L) is the lane's place in it, pred(L) the lane before.
template <int CH>
struct Chain {
    static constexpr int K = CH * 512, NB = K / 32, NBL = CH / 2, Q = CH == 5 ? 5 : CH == 12 ? 4 : (CH >= 6 ? 6 : 2), NC = K / 512;
    static constexpr int kSteps = CH == 8 ? 2 : ((CH == 5 || CH == 6 || CH == 12) ? 1 : 4);
    __device__ static int step(int L) {
        return CH == 8 ? (L >> 2 >= Q ? 1 : 0) :
               CH == 12 ? (L < 16 ? 0 : -1) :
               CH == 6 ? (L < 24 ? 0 : -1) :
               CH == 5 ? (L < 20 ? 0 : -1) :
               (((L >> 3) >> 1) * 2 + (L & 1));
    }
    __device__ static int pred(int L) {
        return CH == 8 ? L - 4 * Q : ((CH == 5 || CH == 6 || CH == 12) ? L : ((L & 1) ? L - 1 : L - 15));
    }
    // the lane ending logical warp (q, h)'s chain
    __device__ static int last(int q, int h) {
        if constexpr (CH == 12) return 4 * q + h;
        const int c = q + (NC - 1 - q) / Q * Q;   // its last chunk
        return CH >= 5 ? 4 * c + h : 2 * (4 * c + h) + 1;
    }
    // shared-memory offset of lane run L's 16-byte chunk j: the chunks swizzled within the run, so a quarter warp's
    // reads of one chunk index fall in distinct banks
    __device__ static int chunk_off(int L, int j) { return L * CH * 16 + 16 * (j ^ (CH >= 6 ? (L & 7) : ((L >> 1) & 3))); }
};
static_assert(Chain<4>::K == 2048 && Chain<5>::K == 2560 && Chain<6>::K == 3072 && Chain<8>::K == 4096 && Chain<12>::K == 6144, "chain shapes");

template <int T, int CH>
__global__ void __launch_bounds__(kRowsPerCta * 32) dense_sk_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                                    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                                    const uint8_t* __restrict__ x) {
    static_assert(T >= 1 && T <= 8, "a tile of one to eight columns");
    using C = Chain<CH>;
    constexpr int K = C::K, NB = C::NB, NBL = C::NBL;
#if defined(BASALT_HIP_GFX12) || defined(BASALT_HIP_GFX11)
    constexpr int TB = (T > 4 && CH > 4) ? 4 : T;
#else
    constexpr int TB = T > 4 ? 4 : T;
#endif
    // Stage TB tokens per pass: halves LDS for T=5..8 (45 KB -> 22.5 KB at CH=8, 26.6 KB -> 13.3 KB at CH=4),
    // doubling workgroup occupancy on RDNA3/4 (64 KiB LDS/CU) with identical weight memory traffic.
    __shared__ __align__(16) int8_t codes[TB][K];
    __shared__ float dsc[TB][NB];
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#if defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12)
    __shared__ int smem_dot[kRowsPerCta][NB + (NB >> 5) + 1];
#else
    __shared__ int smem_dot[kRowsPerCta][NB];
#endif
#endif
    __shared__ float part[kRowsPerCta][TB][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // blockIdx.y: the window's tile of T columns (a column's dots and sums are its own: its bits do not depend on the tile)
    x += (size_t) blockIdx.y * T * NB * kQ81B;
    const int g = blockIdx.x * kRowsPerCta + warp;
    const bool second = g >= n0;
    const int row = second ? g - n0 : g, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    uint4 wv[CH];
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    // Issue all CH coalesced 512-byte nontemporal weight loads in flight simultaneously (no serial LDS transpose stalls).
    if (g < n0 + n1) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(wm + (size_t) row * K);
#pragma unroll
        for (int c = 0; c < CH; ++c) wv[c] = dense_stream16(wr4 + c * 32 + lane);
    }
#else
    if (g < n0 + n1) {
        const uint8_t* wr = wm + (size_t) row * K + (size_t) lane * CH * 16;
#pragma unroll
        for (int i = 0; i < CH; ++i) wv[i] = __ldg(reinterpret_cast<const uint4*>(wr) + i);
    }
#endif
    const float rscale = g < n0 + n1 ? __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row) : 0.0f;
    pdl_wait();
    pdl_launch_dependents();
    float* y = (second ? y1 : y0) + (size_t) blockIdx.y * T * n_out;   // the output pointers only after the wait (pdl_order)
    const int my_step = C::step(lane), pred = C::pred(lane) & 31;
#pragma unroll
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int nt = (T - t0 < TB) ? (T - t0) : TB;
        // stage up to TB tokens: block b of token t0 + tt -> its 32 codes and its scale
        for (int u = tid; u < nt * NB; u += kRowsPerCta * 32) {
            const int tt = u / NB, b = u - tt * NB;
            const uint8_t* blk = x + ((size_t) (t0 + tt) * NB + b) * kQ81B;
            dsc[tt][b] = __half2float(*reinterpret_cast<const __half*>(blk));
            const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
            uint4 a0, a1;
            a0.x = q[0]; a0.y = q[1]; a0.z = q[2]; a0.w = q[3];
            a1.x = q[4]; a1.y = q[5]; a1.z = q[6]; a1.w = q[7];
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
            uint4* c4 = reinterpret_cast<uint4*>(codes[tt]);
            c4[2 * b] = a0;
            c4[2 * b + 1] = a1;
#else
            *reinterpret_cast<uint4*>(&codes[tt][C::chunk_off(b / NBL, 2 * (b % NBL))]) = a0;
            *reinterpret_cast<uint4*>(&codes[tt][C::chunk_off(b / NBL, 2 * (b % NBL) + 1)]) = a1;
#endif
        }
        dense_lds_barrier();
        if (g < n0 + n1) {
            constexpr int kDotN = (CH == 5 || CH == 6) ? 4 : CH == 12 ? 12 : NBL;
            int dot[TB][kDotN];
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
#pragma unroll
            for (int tt = 0; tt < TB; ++tt) {
                if (tt < nt) {
                    const uint4* c4 = reinterpret_cast<const uint4*>(codes[tt]);
#if defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12)
                    uint4 a[CH];
#pragma unroll
                    for (int c = 0; c < CH; ++c) a[c] = c4[c * 32 + lane];
                    int sv[CH];
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const uint4 b = wv[c];
                        int s = __dp4a((int) b.x, (int) a[c].x, 0);
                        s = __dp4a((int) b.y, (int) a[c].y, s);
                        s = __dp4a((int) b.z, (int) a[c].z, s);
                        s = __dp4a((int) b.w, (int) a[c].w, s);
                        sv[c] = s;
                    }
#pragma unroll
                    for (int c = 0; c < CH; ++c) sv[c] += __shfl_xor_sync(0xffffffffu, sv[c], 1);
#if defined(BASALT_HIP_GFX12) || defined(BASALT_HIP_GFX11)
                    if constexpr (CH == 4) {
                        const int grp = lane >> 3;
                        const int src0 = (lane & 7) * 4;
                        const int src1 = src0 + 2;
                        const int s0_0 = __shfl_sync(0xffffffffu, sv[0], src0);
                        const int s1_0 = __shfl_sync(0xffffffffu, sv[1], src0);
                        const int s2_0 = __shfl_sync(0xffffffffu, sv[2], src0);
                        const int s3_0 = __shfl_sync(0xffffffffu, sv[3], src0);
                        const int s0_1 = __shfl_sync(0xffffffffu, sv[0], src1);
                        const int s1_1 = __shfl_sync(0xffffffffu, sv[1], src1);
                        const int s2_1 = __shfl_sync(0xffffffffu, sv[2], src1);
                        const int s3_1 = __shfl_sync(0xffffffffu, sv[3], src1);
                        dot[tt][0] = (grp == 0) ? s0_0 : (grp == 1) ? s1_0 : (grp == 2) ? s2_0 : s3_0;
                        dot[tt][1] = (grp == 0) ? s0_1 : (grp == 1) ? s1_1 : (grp == 2) ? s2_1 : s3_1;
                    } else
#endif
                    {
                    if ((lane & 1) == 0) {
#pragma unroll
                        for (int c = 0; c < CH; ++c) {
                            const int idx = c * 16 + (lane >> 1);
                            smem_dot[warp][idx + (idx >> 5)] = sv[c];
                        }
                    }
                    __syncwarp();
                    if constexpr (CH == 12) {
                        if (lane < 16) {
                            const int q = lane >> 2, h = lane & 3;
#pragma unroll
                            for (int m = 0; m < 3; ++m)
#pragma unroll
                                for (int k = 0; k < 4; ++k) {
                                    const int idx = (q + 4 * m) * 16 + 4 * h + k;
                                    dot[tt][m * 4 + k] = smem_dot[warp][idx + (idx >> 5)];
                                }
                        }
                    } else if constexpr (CH == 5 || CH == 6) {
                        if (lane < 4 * CH) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const int idx = lane * 4 + k;
                                dot[tt][k] = smem_dot[warp][idx + (idx >> 5)];
                            }
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < NBL; ++k) {
                            const int idx = lane * NBL + k;
                            dot[tt][k] = smem_dot[warp][idx + (idx >> 5)];
                        }
                    }
                    }
#else
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const uint4 a = c4[c * 32 + lane];
                        const uint4 b = wv[c];
                        int s = __dp4a((int) b.x, (int) a.x, 0);
                        s = __dp4a((int) b.y, (int) a.y, s);
                        s = __dp4a((int) b.z, (int) a.z, s);
                        s = __dp4a((int) b.w, (int) a.w, s);
                        s += __shfl_xor_sync(0xffffffffu, s, 1);
                        if ((lane & 1) == 0) smem_dot[warp][c * 16 + (lane >> 1)] = s;
                    }
                    __syncwarp();
                    if constexpr (CH == 12) {
                        if (lane < 16) {
                            const int q = lane >> 2, h = lane & 3;
#pragma unroll
                            for (int m = 0; m < 3; ++m)
#pragma unroll
                                for (int k = 0; k < 4; ++k)
                                    dot[tt][m * 4 + k] = smem_dot[warp][(q + 4 * m) * 16 + 4 * h + k];
                        }
                    } else if constexpr (CH == 5 || CH == 6) {
                        if (lane < 4 * CH) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) dot[tt][k] = smem_dot[warp][lane * 4 + k];
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < NBL; ++k) dot[tt][k] = smem_dot[warp][lane * NBL + k];
                    }
#endif
                }
            }
#else
#pragma unroll
            for (int tt = 0; tt < TB; ++tt) {
                if (tt < nt) {
#pragma unroll
                    for (int k = 0; k < NBL; ++k) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(&codes[tt][C::chunk_off(lane, 2 * k)]);
                        const uint4 a1 = *reinterpret_cast<const uint4*>(&codes[tt][C::chunk_off(lane, 2 * k + 1)]);
                        const uint4 b0 = wv[2 * k], b1 = wv[2 * k + 1];
                        int s = __dp4a((int) b0.x, (int) a0.x, 0);
                        s = __dp4a((int) b0.y, (int) a0.y, s);
                        s = __dp4a((int) b0.z, (int) a0.z, s);
                        s = __dp4a((int) b0.w, (int) a0.w, s);
                        s = __dp4a((int) b1.x, (int) a1.x, s);
                        s = __dp4a((int) b1.y, (int) a1.y, s);
                        s = __dp4a((int) b1.z, (int) a1.z, s);
                        s = __dp4a((int) b1.w, (int) a1.w, s);
                        dot[tt][k] = s;
                    }
                }
            }
#endif
            float acc[TB];
#pragma unroll
            for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0f;
#pragma unroll
            for (int st = 0; st < C::kSteps; ++st) {
#pragma unroll
                for (int tt = 0; tt < TB; ++tt) {
                    if (tt < nt) {
                        const float in = st == 0 ? 0.0f : __shfl_sync(0xffffffffu, acc[tt], pred);
                        if (my_step == st) {
                            float a = in;
                            if constexpr (CH == 12) {
                                const int q = lane >> 2, h = lane & 3;
#pragma unroll
                                for (int m = 0; m < 3; ++m)
#pragma unroll
                                    for (int k = 0; k < 4; ++k)
                                        a = fmaf(dsc[tt][(q + 4 * m) * 16 + 4 * h + k], (float) dot[tt][m * 4 + k], a);
                            } else {
#pragma unroll
                                for (int k = 0; k < kDotN; ++k) a = fmaf(dsc[tt][lane * kDotN + k], (float) dot[tt][k], a);
                            }
                            acc[tt] = a;
                        }
                    }
                }
            }
#if defined(BASALT_HIP_GFX12)
            if constexpr (T == 1) {
                float h[4];
#pragma unroll
                for (int hb = 0; hb < 4; ++hb) {
                    float v = __shfl_sync(0xffffffffu, acc[0], C::last(0, hb));
#pragma unroll
                    for (int q = 1; q < C::Q; ++q) v += __shfl_sync(0xffffffffu, acc[0], C::last(q, hb));
                    h[hb] = v;
                }
                if (lane == 0) y[(size_t) t0 * n_out + row] = __fmul_rn((h[0] + h[1]) + (h[2] + h[3]), rscale);
            } else
#endif
            {
#pragma unroll
                for (int tt = 0; tt < TB; ++tt) {
                    if (tt < nt) part[warp][tt][lane] = acc[tt];
                }
                __syncwarp();
                if (lane < nt) {   // the logical warps' sums: h = w(0, h) + w(1, h) + .., then (h0 + h1) + (h2 + h3)
                    const float* pw = part[warp][lane];
                    float h[4];
#pragma unroll
                    for (int hb = 0; hb < 4; ++hb) {
                        float v = pw[C::last(0, hb)];
#pragma unroll
                        for (int q = 1; q < C::Q; ++q) v += pw[C::last(q, hb)];
                        h[hb] = v;
                    }
                    y[(size_t) (t0 + lane) * n_out + row] = __fmul_rn((h[0] + h[1]) + (h[2] + h[3]), rscale);
                }
            }
        }
        if (t0 + TB < T) dense_lds_barrier();
    }
}

// The tensor-core form of dense_sk_kernel for wide windows: the same arithmetic, so a column's bits are the ones the
// dp4a form gives it.  A block's int32 dot is exact either way (m16n8k32 over the block's 32 codes); the float side
// replays dense_sk_kernel's order exactly: logical warp (q, h)'s chain takes the blocks of chunks c = q, q + Q, ..
// (blocks 4 (4 c + h) .. + 3) in order, each fmaf(block scale, dot, a) from a = 0; h = chain(0, h) + chain(1, h) + ..;
// then ((h0 + h1) + (h2 + h3)) * row scale.  The chains are independent, so a CTA walks K chain after chain (h, then q,
// then the chain's chunks): one running chain per output, its h sum, and the finished pair (h0 + h1) and h2.
//
// A CTA takes BM rows by BN tokens (blockIdx.y the token tile) in four warps of (BM / 2) x (BN / 2); each step stages a
// chain's 128-byte piece of K (four blocks) for the rows and the tokens in shared memory (cp.async, kStages deep), and
// each block is one m16n8k32 per fragment.  The dot leaves the MMA biased by 1.5 * 2^23 (its accumulator input), so the
// float it is in is one subtraction away and exact (|dot| <= 32 * 127 * 127 < 2^22).
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    basalt::gpu::mma_m16n8k32_s32_s8(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    basalt::gpu::ldmatrix_x4(r[0], r[1], r[2], r[3], p);
#else
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#endif
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
#endif
}
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {   // zero-filled when !valid
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    if (valid) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(valid ? 16 : 0));
#endif
}
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
__device__ __forceinline__ void cp_commit() {}
template <int N> __device__ __forceinline__ void cp_wait() {}
#else
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
#endif

constexpr int kMmaWideFrom = 8;   // windows of more columns take the tensor-core form
constexpr int kMmaBias = 0x4B400000;   // 1.5 * 2^23 as a float's bits
// the shared offset of 16-byte piece j (0..7) of row r of a 128-byte-row tile: swizzled so ldmatrix's eight rows hit
// distinct banks
__device__ __forceinline__ int sw(int r, int j) { return r * 128 + ((j ^ (r & 7)) << 4); }

// the step order: step i (0 .. 4 NC - 1) is chain piece (h, c); first / last: the chain's first and last chunk
template <int CH>
struct Steps {
    using C = Chain<CH>;
    static constexpr int N = 4 * C::NC;
    __host__ __device__ static constexpr int h(int i) { return i / C::NC; }
    __host__ __device__ static constexpr int c(int i) {   // the j-th chunk of an h: chain q = 0's chunks, then q = 1's, ..
        int j = i % C::NC;
        for (int q = 0; q < C::Q; ++q) {
            const int len = (C::NC - 1 - q) / C::Q + 1;
            if (j < len) return q + j * C::Q;
            j -= len;
        }
        return 0;
    }
};

template <int CH, int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__(32 * WM * WN) dense_sk_mma_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                           const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                           const uint8_t* __restrict__ x, int ncols) {
    using C = Chain<CH>;
    using S = Steps<CH>;
    constexpr int NT = 32 * WM * WN, K = C::K, NB = C::NB, Q = C::Q, TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 8;
    constexpr int SPAN = 4 * kQ81B;   // a token's four q8_1 blocks of a step, 16-byte aligned (NB and the step's first block are multiples of 4)
    static_assert(TM % 16 == 0 && TN % 8 == 0, "warp tiles of 16 rows by 8 tokens");
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* const sa = smem;                       // [ST][BM][128], swizzled
    uint8_t* const sb = smem + ST * BM * 128;       // [ST][BN][SPAN], the q8_1 blocks as they are
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q4 = lane & 3;
    const int wr = warp / WN, wc = warp % WN;
    const int r0 = blockIdx.x * BM;   // over both matrices (each a multiple of BM rows)
    const bool second = r0 >= n0;
    const int row0 = second ? r0 - n0 : r0, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    const int tok0 = blockIdx.y * BN;
    const uint8_t* wrow = wm + (size_t) row0 * K;
    const int nvalid = min(BN, ncols - tok0);

    auto load_a = [&](int st, int i) {
        const int off = S::c(i) * 512 + S::h(i) * 128;
        uint8_t* d = sa + st * BM * 128;
#pragma unroll
        for (int u = 0; u < BM * 8 / NT; ++u) {
            const int e = tid + u * NT, r = e >> 3, j = e & 7;
            cp16(d + sw(r, j), wrow + (size_t) r * K + off + j * 16);
        }
    };
    auto load_b = [&](int st, int i) {
        const uint8_t* src = x + ((size_t) tok0 * NB + 4 * (4 * S::c(i) + S::h(i))) * kQ81B;
        uint8_t* d = sb + st * BN * SPAN;
        for (int e = tid; e < BN * (SPAN / 16); e += NT) {
            const int n = e / (SPAN / 16), j = e - n * (SPAN / 16);
            cp16z(d + n * SPAN + j * 16, src + (size_t) (n < nvalid ? n : 0) * NB * kQ81B + j * 16, n < nvalid);
        }
    };
    // weights first: they do not depend on the kernel before
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) load_a(st, st);
    pdl_wait();
    pdl_launch_dependents();
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
        load_b(st, st);
        cp_commit();
    }

    float acc[MI][NI][4], vh[MI][NI][4], pa[MI][NI][4], pb[MI][NI][4];
    const float bias = __int_as_float(kMmaBias);
#pragma unroll 1
    for (int i = 0; i < S::N; ++i) {
        cp_wait<ST - 2>();
        __syncthreads();
        {   // the next stage's loads go out before this one's products
            const int nx = i + ST - 1;
            if (nx < S::N) {
                load_a(nx % ST, nx);
                load_b(nx % ST, nx);
            }
            cp_commit();
        }
        const int st = i % ST, c = S::c(i), h = S::h(i);
        if (c < Q) {   // a chain's first chunk
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;
        }
        const uint8_t* A = sa + st * BM * 128;
        const uint8_t* B = sb + st * BN * SPAN + (wc * TN + g) * SPAN;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t a[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {   // rows +0..7 / +8..15 by k 0..15 / 16..31
                const int r = wr * TM + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldsm_x4(a[mi], A + sw(r, 2 * k + (lane >> 4)));
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const uint8_t* bt = B + ni * 8 * SPAN + k * kQ81B;   // token g of the fragment: its block k
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bt + 4 + 4 * q4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bt + 20 + 4 * q4);
                const uint8_t* bs = B + (ni * 8 + 2 * q4 - g) * SPAN + k * kQ81B;   // the scales of tokens 2 q4, 2 q4 + 1
                const float s0 = __half2float(*reinterpret_cast<const __half*>(bs));
                const float s1 = __half2float(*reinterpret_cast<const __half*>(bs + SPAN));
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    int d[4] = {kMmaBias, kMmaBias, kMmaBias, kMmaBias};
                    mma_s8(d, a[mi], b0, b1);
                    acc[mi][ni][0] = fmaf(s0, __int_as_float(d[0]) - bias, acc[mi][ni][0]);   // row g, column 2 q4
                    acc[mi][ni][1] = fmaf(s1, __int_as_float(d[1]) - bias, acc[mi][ni][1]);   // row g, column 2 q4 + 1
                    acc[mi][ni][2] = fmaf(s0, __int_as_float(d[2]) - bias, acc[mi][ni][2]);   // row g + 8
                    acc[mi][ni][3] = fmaf(s1, __int_as_float(d[3]) - bias, acc[mi][ni][3]);
                }
            }
        }
        if (c + Q >= C::NC) {   // a chain's last chunk: into its h's sum
            const bool q0 = c % Q == 0, hl = c % Q == Q - 1;   // hl: the h's last chain
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = q0 ? acc[mi][ni][e] : vh[mi][ni][e] + acc[mi][ni][e];
                        vh[mi][ni][e] = v;
                        if (hl) {
                            if (h == 0) pa[mi][ni][e] = v;
                            else if (h == 1) pa[mi][ni][e] = pa[mi][ni][e] + v;
                            else if (h == 2) pb[mi][ni][e] = v;
                            else pa[mi][ni][e] = pa[mi][ni][e] + (pb[mi][ni][e] + v);
                        }
                    }
        }
    }
    cp_wait<0>();
    float* y = second ? y1 : y0;
    const float* rs = reinterpret_cast<const float*>(wm + (size_t) n_out * K);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        const int r = row0 + wr * TM + mi * 16 + g;
        const float rs0 = __ldg(rs + r), rs1 = __ldg(rs + r + 8);
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int t = tok0 + wc * TN + ni * 8 + 2 * q4;
            if (t < ncols) {
                y[(size_t) t * n_out + r] = __fmul_rn(pa[mi][ni][0], rs0);
                y[(size_t) t * n_out + r + 8] = __fmul_rn(pa[mi][ni][2], rs1);
            }
            if (t + 1 < ncols) {
                y[(size_t) (t + 1) * n_out + r] = __fmul_rn(pa[mi][ni][1], rs0);
                y[(size_t) (t + 1) * n_out + r + 8] = __fmul_rn(pa[mi][ni][3], rs1);
            }
        }
    }
}

#if defined(BASALT_BACKEND_HIP)
template <int CH, int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__(32 * WM * WN) dense_sk_wmma_gfx11_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
    const uint8_t* __restrict__ x, int ncols) {
#if defined(__GFX11__)
    using C = Chain<CH>;
    using S = Steps<CH>;
    using v4i32 = int __attribute__((ext_vector_type(4)));
    using v8i32 = int __attribute__((ext_vector_type(8)));
    constexpr int NT = 32 * WM * WN, K = C::K, NB = C::NB, Q = C::Q, TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 16;
    constexpr int SPAN = 4 * kQ81B;
    static_assert(TM % 16 == 0 && TN % 16 == 0, "gfx11 wmma tiles of 16 rows by 16 tokens");
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* const sa = smem;
    uint8_t* const sb = smem + ST * BM * 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l_row = lane & 15, l_half = lane >> 4;
    const int wr = warp / WN, wc = warp % WN;
    const int r0 = blockIdx.x * BM;
    const bool second = r0 >= n0;
    const int row0 = second ? r0 - n0 : r0, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    const int tok0 = blockIdx.y * BN;
    const uint8_t* wrow = wm + (size_t) row0 * K;
    const int nvalid = min(BN, ncols - tok0);

    auto load_a = [&](int st, int i) {
        const int off = S::c(i) * 512 + S::h(i) * 128;
        uint8_t* d = sa + st * BM * 128;
#pragma unroll
        for (int u = 0; u < BM * 8 / NT; ++u) {
            const int e = tid + u * NT, r = e >> 3, j = e & 7;
            *reinterpret_cast<uint4*>(d + sw(r, j)) = *reinterpret_cast<const uint4*>(wrow + (size_t) r * K + off + j * 16);
        }
    };
    auto load_b = [&](int st, int i) {
        const uint8_t* src = x + ((size_t) tok0 * NB + 4 * (4 * S::c(i) + S::h(i))) * kQ81B;
        uint8_t* d = sb + st * BN * SPAN;
        for (int e = tid; e < BN * (SPAN / 16); e += NT) {
            const int n = e / (SPAN / 16), j = e - n * (SPAN / 16);
            *reinterpret_cast<uint4*>(d + n * SPAN + j * 16) =
                (n < nvalid) ? *reinterpret_cast<const uint4*>(src + (size_t) n * NB * kQ81B + j * 16) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

#pragma unroll
    for (int st = 0; st < ST - 1; ++st) load_a(st, st);
    pdl_wait();
    pdl_launch_dependents();
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) load_b(st, st);
    __syncthreads();

    float acc[MI][NI][8], vh[MI][NI][8], pa[MI][NI][8], pb[MI][NI][8];
#pragma unroll 1
    for (int i = 0; i < S::N; ++i) {
        const int st = i % ST, c = S::c(i), h = S::h(i);
        if (c < Q) {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[mi][ni][e] = 0.0f;
        }
        const uint8_t* A = sa + st * BM * 128;
        const uint8_t* B = sb + st * BN * SPAN;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v4i32 va0[MI], va1[MI];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r = wr * TM + mi * 16 + l_row;
                const uint4 u0 = *reinterpret_cast<const uint4*>(A + sw(r, 2 * k + 0));
                const uint4 u1 = *reinterpret_cast<const uint4*>(A + sw(r, 2 * k + 1));
                __builtin_memcpy(&va0[mi], &u0, 16);
                __builtin_memcpy(&va1[mi], &u1, 16);
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const uint8_t* bt = B + (wc * TN + ni * 16 + l_row) * SPAN + k * kQ81B;
                const float s = __half2float(*reinterpret_cast<const __half*>(bt));
                const uint4 b0 = *reinterpret_cast<const uint4*>(bt + 4);
                const uint4 b1 = *reinterpret_cast<const uint4*>(bt + 20);
                v4i32 vb0, vb1;
                __builtin_memcpy(&vb0, &b0, 16);
                __builtin_memcpy(&vb1, &b1, 16);
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    v8i32 d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0[mi], true, vb0, d, false);
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1[mi], true, vb1, d, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[mi][ni][e] = fmaf(s, (float) d[e], acc[mi][ni][e]);
                }
            }
        }
        if (c + Q >= C::NC) {
            const bool q0 = c % Q == 0, hl = c % Q == Q - 1;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float v = q0 ? acc[mi][ni][e] : vh[mi][ni][e] + acc[mi][ni][e];
                        vh[mi][ni][e] = v;
                        if (hl) {
                            if (h == 0) pa[mi][ni][e] = v;
                            else if (h == 1) pa[mi][ni][e] = pa[mi][ni][e] + v;
                            else if (h == 2) pb[mi][ni][e] = v;
                            else pa[mi][ni][e] = pa[mi][ni][e] + (pb[mi][ni][e] + v);
                        }
                    }
        }
        const int nx = i + ST - 1;
        __syncthreads();
        if (nx < S::N) {
            load_a(nx % ST, nx);
            load_b(nx % ST, nx);
            __syncthreads();
        }
    }
    float* y = second ? y1 : y0;
    const float* rs = reinterpret_cast<const float*>(wm + (size_t) n_out * K);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int t = tok0 + wc * TN + ni * 16 + l_row;
            if (t < ncols) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = row0 + wr * TM + mi * 16 + l_half + 2 * e;
                    y[(size_t) t * n_out + r] = __fmul_rn(pa[mi][ni][e], __ldg(rs + r));
                }
            }
        }
    }
#else
    (void) w0; (void) y0; (void) n0; (void) w1; (void) y1; (void) n1; (void) x; (void) ncols;
#endif
}

template <int CH, int BM, int BN, int WM, int WN, int ST>
void launch_mma_gfx11(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int bytes = ST * (BM * 128 + BN * 4 * kQ81B);
    static_assert(bytes <= 64 * 1024, "gfx11 stages fit 64 KiB LDS");
    launch_pdl(dense_sk_wmma_gfx11_kernel<CH, BM, BN, WM, WN, ST>,
               dim3((unsigned) ((n0 + n1) / BM), (unsigned) ((ncols + BN - 1) / BN)),
               dim3(32 * WM * WN), (size_t) bytes, s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x, ncols);
}

// Native gfx12 (RDNA 4) Wave32 int8 WMMA version of dense_sk_mma_kernel: zero ds_bpermute / ldsm_x4 shuffles,
// bitwise identical Chain<CH> reduction order.
template <int CH, int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__(32 * WM * WN) dense_sk_wmma_gfx12_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
    const uint8_t* __restrict__ x, int ncols) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using C = Chain<CH>;
    using S = Steps<CH>;
    using v2i32 = int __attribute__((ext_vector_type(2)));
    using v8i32 = int __attribute__((ext_vector_type(8)));
    constexpr int NT = 32 * WM * WN, K = C::K, NB = C::NB, Q = C::Q, TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 16;
    constexpr int SPAN = 4 * kQ81B;
    static_assert(TM % 16 == 0 && TN % 16 == 0, "gfx12 wmma tiles of 16 rows by 16 tokens");
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* const sa = smem;
    uint8_t* const sb = smem + ST * BM * 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int l_row = lane & 15, l_half = lane >> 4;
    const int wr = warp / WN, wc = warp % WN;
    const int r0 = blockIdx.x * BM;
    const bool second = r0 >= n0;
    const int row0 = second ? r0 - n0 : r0, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    const int tok0 = blockIdx.y * BN;
    const uint8_t* wrow = wm + (size_t) row0 * K;
    const int nvalid = min(BN, ncols - tok0);

    auto load_a = [&](int st, int i) {
        const int off = S::c(i) * 512 + S::h(i) * 128;
        uint8_t* d = sa + st * BM * 128;
#pragma unroll
        for (int u = 0; u < BM * 8 / NT; ++u) {
            const int e = tid + u * NT, r = e >> 3, j = e & 7;
            *reinterpret_cast<uint4*>(d + sw(r, j)) = *reinterpret_cast<const uint4*>(wrow + (size_t) r * K + off + j * 16);
        }
    };
    auto load_b = [&](int st, int i) {
        const uint8_t* src = x + ((size_t) tok0 * NB + 4 * (4 * S::c(i) + S::h(i))) * kQ81B;
        uint8_t* d = sb + st * BN * SPAN;
        for (int e = tid; e < BN * (SPAN / 16); e += NT) {
            const int n = e / (SPAN / 16), j = e - n * (SPAN / 16);
            *reinterpret_cast<uint4*>(d + n * SPAN + j * 16) =
                (n < nvalid) ? *reinterpret_cast<const uint4*>(src + (size_t) n * NB * kQ81B + j * 16) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

#pragma unroll
    for (int st = 0; st < ST - 1; ++st) load_a(st, st);
    pdl_wait();
    pdl_launch_dependents();
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) load_b(st, st);
    __syncthreads();

    float acc[MI][NI][8], vh[MI][NI][8], pa[MI][NI][8], pb[MI][NI][8];
#pragma unroll 1
    for (int i = 0; i < S::N; ++i) {
        const int st = i % ST, c = S::c(i), h = S::h(i);
        if (c < Q) {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[mi][ni][e] = 0.0f;
        }
        const uint8_t* A = sa + st * BM * 128;
        const uint8_t* B = sb + st * BN * SPAN;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v2i32 va0[MI], va1[MI];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r = wr * TM + mi * 16 + l_row;
                __builtin_memcpy(&va0[mi], A + sw(r, 2 * k + 0) + l_half * 8, 8);
                __builtin_memcpy(&va1[mi], A + sw(r, 2 * k + 1) + l_half * 8, 8);
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const uint8_t* bt = B + (wc * TN + ni * 16 + l_row) * SPAN + k * kQ81B;
                const float s = __half2float(*reinterpret_cast<const __half*>(bt));
                v2i32 vb0, vb1;
                __builtin_memcpy(&vb0, bt + 4 + l_half * 8, 8);
                __builtin_memcpy(&vb1, bt + 20 + l_half * 8, 8);
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    v8i32 d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0[mi], true, vb0, d, false);
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1[mi], true, vb1, d, false);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[mi][ni][e] = fmaf(s, (float) d[e], acc[mi][ni][e]);
                }
            }
        }
        if (c + Q >= C::NC) {
            const bool q0 = c % Q == 0, hl = c % Q == Q - 1;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float v = q0 ? acc[mi][ni][e] : vh[mi][ni][e] + acc[mi][ni][e];
                        vh[mi][ni][e] = v;
                        if (hl) {
                            if (h == 0) pa[mi][ni][e] = v;
                            else if (h == 1) pa[mi][ni][e] = pa[mi][ni][e] + v;
                            else if (h == 2) pb[mi][ni][e] = v;
                            else pa[mi][ni][e] = pa[mi][ni][e] + (pb[mi][ni][e] + v);
                        }
                    }
        }
        const int nx = i + ST - 1;
        __syncthreads();
        if (nx < S::N) {
            load_a(nx % ST, nx);
            load_b(nx % ST, nx);
            __syncthreads();
        }
    }
    float* y = second ? y1 : y0;
    const float* rs = reinterpret_cast<const float*>(wm + (size_t) n_out * K);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int t = tok0 + wc * TN + ni * 16 + l_row;
            if (t < ncols) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = row0 + wr * TM + mi * 16 + l_half * 8 + e;
                    y[(size_t) t * n_out + r] = __fmul_rn(pa[mi][ni][e], __ldg(rs + r));
                }
            }
        }
    }
#else
    (void) w0; (void) y0; (void) n0; (void) w1; (void) y1; (void) n1; (void) x; (void) ncols;
#endif
}

template <int CH, int BM, int BN, int WM, int WN, int ST>
void launch_mma_gfx12(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int bytes = ST * (BM * 128 + BN * 4 * kQ81B);
    static_assert(bytes <= 64 * 1024, "gfx12 stages fit 64 KiB LDS");
    launch_pdl(dense_sk_wmma_gfx12_kernel<CH, BM, BN, WM, WN, ST>,
               dim3((unsigned) ((n0 + n1) / BM), (unsigned) ((ncols + BN - 1) / BN)),
               dim3(32 * WM * WN), (size_t) bytes, s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x, ncols);
}
#endif

template <int CH, int BM, int BN, int WM, int WN, int ST>
void launch_mma(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int bytes = ST * (BM * 128 + BN * 4 * kQ81B);
    static_assert(bytes <= 99 * 1024, "the stages fit a CTA's shared memory");
    constexpr int kMaxDevices = 16;   // the attribute belongs to the device's copy of the kernel: once a device
    static std::atomic<bool> done[kMaxDevices];
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (bytes > 48 * 1024 && (dev < 0 || dev >= kMaxDevices || !done[dev].load(std::memory_order_acquire))) {
        (void) cudaFuncSetAttribute(dense_sk_mma_kernel<CH, BM, BN, WM, WN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (dev >= 0 && dev < kMaxDevices) done[dev].store(true, std::memory_order_release);
    }
    launch_pdl(dense_sk_mma_kernel<CH, BM, BN, WM, WN, ST>, dim3((unsigned) ((n0 + n1) / BM), (unsigned) ((ncols + BN - 1) / BN)),
               dim3(32 * WM * WN), (size_t) bytes, s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x, ncols);
}

#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
// Persistent T == 1 direct-x kernel for CH == 4 and CH == 8: hoists Q8_1 codes and scales into registers once per warp
// with no codes/dsc LDS staging and no workgroup barrier, preserving exact Chain<CH> reduction order.
template <int CH, int R = 2>
__global__ void __launch_bounds__(R * 32) dense_sk_t1_direct_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                                    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                                    const uint8_t* __restrict__ x) {
    static_assert(CH == 4 || CH == 8, "direct T==1 persistent kernel is specialized for CH=4 and CH=8");
    using C = Chain<CH>;
    constexpr int K = C::K, NB = C::NB, NBL = C::NBL;
    constexpr int kSmemCols = (CH == 4) ? 1 : (NB + (NB >> 5) + 1);
    __shared__ int smem_dot[R][kSmemCols];
    __shared__ float part[R][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    x += (size_t) blockIdx.y * NB * kQ81B;
    const int my_step = C::step(lane), pred = C::pred(lane) & 31;
    uint4 a[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const uint8_t* blk = x + (size_t) (c * 16 + (lane >> 1)) * kQ81B;
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4 + ((lane & 1) << 4));
        a[c].x = q[0]; a[c].y = q[1]; a[c].z = q[2]; a[c].w = q[3];
    }
    float dsc_l[NBL];
#pragma unroll
    for (int k = 0; k < NBL; ++k)
        dsc_l[k] = __half2float(*reinterpret_cast<const __half*>(x + (size_t) (lane * NBL + k) * kQ81B));
    const int stride = gridDim.x * R;
    const int total = n0 + n1;
    int g0 = blockIdx.x * R + warp;
    if (g0 >= total) return;
    uint4 wv[CH];
    {
        const bool second0 = g0 >= n0;
        const int row0 = second0 ? g0 - n0 : g0;
        const uint8_t* wm0 = second0 ? w1 : w0;
        const uint4* wr4_0 = reinterpret_cast<const uint4*>(wm0 + (size_t) row0 * K);
#pragma unroll
        for (int c = 0; c < CH; ++c) wv[c] = dense_stream16(wr4_0 + c * 32 + lane);
    }
    for (int g = g0; g < total; g += stride) {
        const bool second = g >= n0;
        const int row = second ? g - n0 : g, n_out = second ? n1 : n0;
        const uint8_t* wm = second ? w1 : w0;
        const float rscale = __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row);
        float* y = (second ? y1 : y0) + (size_t) blockIdx.y * n_out;
        int sv[CH];
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            const uint4 b = wv[c];
            int s = __dp4a((int) b.x, (int) a[c].x, 0);
            s = __dp4a((int) b.y, (int) a[c].y, s);
            s = __dp4a((int) b.z, (int) a[c].z, s);
            s = __dp4a((int) b.w, (int) a[c].w, s);
            sv[c] = s;
        }
        const int gn = g + stride;
        if (gn < total) {
            const bool second_n = gn >= n0;
            const int row_n = second_n ? gn - n0 : gn;
            const uint8_t* wm_n = second_n ? w1 : w0;
            const uint4* wr4_n = reinterpret_cast<const uint4*>(wm_n + (size_t) row_n * K);
#pragma unroll
            for (int c = 0; c < CH; ++c) wv[c] = dense_stream16(wr4_n + c * 32 + lane);
        }
#pragma unroll
        for (int c = 0; c < CH; ++c) sv[c] += __shfl_xor_sync(0xffffffffu, sv[c], 1);
        int dot[NBL];
        if constexpr (CH == 4) {
            const int grp = lane >> 3;
            const int src0 = (lane & 7) * 4;
            const int src1 = src0 + 2;
            const int s0_0 = __shfl_sync(0xffffffffu, sv[0], src0);
            const int s1_0 = __shfl_sync(0xffffffffu, sv[1], src0);
            const int s2_0 = __shfl_sync(0xffffffffu, sv[2], src0);
            const int s3_0 = __shfl_sync(0xffffffffu, sv[3], src0);
            const int s0_1 = __shfl_sync(0xffffffffu, sv[0], src1);
            const int s1_1 = __shfl_sync(0xffffffffu, sv[1], src1);
            const int s2_1 = __shfl_sync(0xffffffffu, sv[2], src1);
            const int s3_1 = __shfl_sync(0xffffffffu, sv[3], src1);
            dot[0] = (grp == 0) ? s0_0 : (grp == 1) ? s1_0 : (grp == 2) ? s2_0 : s3_0;
            dot[1] = (grp == 0) ? s0_1 : (grp == 1) ? s1_1 : (grp == 2) ? s2_1 : s3_1;
        } else {
            if ((lane & 1) == 0) {
#pragma unroll
                for (int c = 0; c < CH; ++c) {
                    const int idx = c * 16 + (lane >> 1);
                    smem_dot[warp][idx + (idx >> 5)] = sv[c];
                }
            }
            __syncwarp();
#pragma unroll
            for (int k = 0; k < NBL; ++k) {
                const int idx = lane * NBL + k;
                dot[k] = smem_dot[warp][idx + (idx >> 5)];
            }
        }
        float acc = 0.0f;
#pragma unroll
        for (int st = 0; st < C::kSteps; ++st) {
            const float in = st == 0 ? 0.0f : __shfl_sync(0xffffffffu, acc, pred);
            if (my_step == st) {
                float aa = in;
#pragma unroll
                for (int k = 0; k < NBL; ++k) aa = fmaf(dsc_l[k], (float) dot[k], aa);
                acc = aa;
            }
        }
        part[warp][lane] = acc;
        __syncwarp();
        if (lane == 0) {
            const float* pw = part[warp];
            float h[4];
#pragma unroll
            for (int hb = 0; hb < 4; ++hb) {
                float v = pw[C::last(0, hb)];
#pragma unroll
                for (int q = 1; q < C::Q; ++q) v += pw[C::last(q, hb)];
                h[hb] = v;
            }
            y[row] = __fmul_rn((h[0] + h[1]) + (h[2] + h[3]), rscale);
        }
    }
}
#endif

template <int T, int CH>
void launch_sk(int tiles, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
#if defined(BASALT_BACKEND_HIP)
    if constexpr (T == 1 && (CH == 4 || CH == 8)) {
        static int arch_major[64] = {};
        static int sm_count[64] = {};
        int dev = 0;
        (void) cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && arch_major[dev] == 0) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                arch_major[dev] = prop.major;
                sm_count[dev] = prop.multiProcessorCount;
            }
        }
        if (dev >= 0 && dev < 64 && arch_major[dev] == 11) {
            constexpr int R = (CH == 4) ? 4 : 2;
            const int max_blocks = (n0 + n1) / R;
            const int mult = 8;
            const int pers_blocks = sm_count[dev] > 0 ? sm_count[dev] * mult : max_blocks;
            const int grid = max_blocks < pers_blocks ? max_blocks : pers_blocks;
            launch_pdl(dense_sk_t1_direct_kernel<CH, R>, dim3((unsigned) grid, (unsigned) tiles),
                       dim3(R * 32), (size_t) 0, s,
                       (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x);
            return;
        }
    }
#endif
    launch_pdl(dense_sk_kernel<T, CH>, dim3((unsigned) ((n0 + n1) / kRowsPerCta), (unsigned) tiles), dim3(kRowsPerCta * 32), (size_t) 0,
               s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x);
}

// tiles of eight columns in one launch, then the last tile of fewer (its own launch)
template <int CH>
void launch_ch(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int NB = Chain<CH>::NB;
    // the tensor-core form past eight columns, the same bits; a projection of few rows keeps the tiles of eight up to 32
    // columns (its weights read in more CTAs).  The tile shapes are the fastest measured on the RTX 5090 at each width.
    const int rows = n0 + n1;
    const bool by128 = n0 % 128 == 0 && n1 % 128 == 0;
    if (ncols > kMmaWideFrom && n0 % 64 == 0 && n1 % 64 == 0 && (rows > 2048 || ncols > 32)) {
#if defined(BASALT_BACKEND_HIP)
        static int arch_major[64] = {};
        int dev = 0;
        (void) cudaGetDevice(&dev);
        if (arch_major[dev] == 0) {
            cudaDeviceProp prop{};
            arch_major[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) ? prop.major : -1;
        }
        if (arch_major[dev] == 11) {
            if (ncols <= 128) launch_mma_gfx11<CH, 64, 32, 2, 2, 2>(ncols, w0, y0, n0, w1, y1, n1, x, s);
            else launch_mma_gfx11<CH, 64, 64, 2, 4, 2>(ncols, w0, y0, n0, w1, y1, n1, x, s);
            return;
        }
        if (arch_major[dev] == 12) {
            if (ncols <= 128) launch_mma_gfx12<CH, 64, 32, 2, 2, 2>(ncols, w0, y0, n0, w1, y1, n1, x, s);
            else launch_mma_gfx12<CH, 64, 64, 2, 4, 2>(ncols, w0, y0, n0, w1, y1, n1, x, s);
            return;
        }
#endif
        if (rows >= 4096 && by128) {
            if (ncols <= 32) launch_mma<CH, 128, 32, 4, 1, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
            else launch_mma<CH, 128, 64, 4, 2, 2>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else if (ncols <= 128) {
            launch_mma<CH, 32, 32, 2, 2, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else if (rows >= 2048 && by128) {
            launch_mma<CH, 128, 64, 4, 2, 2>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        } else {
            launch_mma<CH, 64, 32, 2, 2, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        }
        return;
    }
    const int full = ncols / 8, rest = ncols % 8;
    if (full > 0) launch_sk<8, CH>(full, w0, y0, n0, w1, y1, n1, x, s);
    if (rest == 0) return;
    const size_t c0 = (size_t) full * 8;
    const void* xr = (const uint8_t*) x + c0 * NB * kQ81B;
    float* y0r = y0 + c0 * n0;
    float* y1r = y1 != nullptr ? y1 + c0 * n1 : nullptr;
    switch (rest) {
        case 1: launch_sk<1, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 2: launch_sk<2, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 3: launch_sk<3, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 4: launch_sk<4, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 5: launch_sk<5, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 6: launch_sk<6, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        default: launch_sk<7, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
    }
}

}  // namespace

bool dense_sk_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x) noexcept {
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    const bool n_in_ok = (n_in == 2048 || n_in == 2560 || n_in == 3072 || n_in == 4096 || n_in == 6144);
#else
    const bool n_in_ok = (n_in == 2048 || n_in == 4096);
#endif
    return n_in_ok && ncols >= 1 && ncols <= 8 * 65535 && n_out0 % kRowsPerCta == 0 && (w1 == nullptr || n_out1 % kRowsPerCta == 0) &&
           ((uintptr_t) w0 & 15) == 0 && (w1 == nullptr || ((uintptr_t) w1 & 15) == 0) && ((uintptr_t) x & 3) == 0;
}

void dense_sk(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in, int ncols,
              void* stream) {
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_ch<4>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    else if (n_in == 2560) launch_ch<5>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    else if (n_in == 3072) launch_ch<6>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    else if (n_in == 6144) launch_ch<12>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
#endif
    else launch_ch<8>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_sk: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
