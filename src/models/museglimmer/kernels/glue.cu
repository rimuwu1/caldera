// src/models/museglimmer/kernels/glue.cu - the glue between the products (basalt/models/museglimmer/kernels.hpp): a block
// per row, its sums in a fixed order, so a row's bits do not depend on the rows beside it.
#include "basalt/models/museglimmer/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#if defined(BASALT_BACKEND_HIP)
#include "basalt/gpu/hip_mma.cuh"
#endif

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kEndThreads = 1024;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// The block's sum of v (every thread gets it), in a fixed order.
template <int T = kThreads>
__device__ float block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// 1 / rms of a row of `width` values.
template <int T = kThreads>
__device__ float inv_rms(const float* __restrict__ x, int width, float eps) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += T) ss += x[i] * x[i];
    return 1.0f / sqrtf(block_sum<T>(ss) / (float) width + eps);
}

__device__ __forceinline__ float e2m1(int c) {
    constexpr float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return c & 8 ? -v[c & 7] : v[c & 7];
}

// One row: its NVFP4 values (code x group scale x tensor scale) into shared memory, then the weightless norm.
constexpr int kEmbHeld = 16;   // code bytes a thread holds: rows up to 2 * 16 * kThreads values
__global__ void __launch_bounds__(kThreads) embed_kernel(const uint8_t* __restrict__ table, const float* __restrict__ scale,
                                                          int64_t n_rows, const int32_t* __restrict__ tokens, int width, float eps,
                                                          bool norm, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    extern __shared__ float row[];
    const int r = blockIdx.x;
    const int64_t tok = tokens[r];
    const uint8_t* codes = table + tok * (width / 2);
    const uint8_t* scales = table + bk::nvfp4p::scale_offset(n_rows, width);
    const float s2 = *scale;
    // the thread's codes and their scales all loaded first (the row is cold: one wait, not one a step), then the values
    // and the sum in the loop's order
    uint8_t cv[kEmbHeld], sv[kEmbHeld];
#pragma unroll
    for (int j = 0; j < kEmbHeld; ++j) {
        const int b = threadIdx.x + j * kThreads;
        if (b < width / 2) cv[j] = codes[b], sv[j] = scales[bk::nvfp4p::scale_index(tok, b / 8, width)];
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEmbHeld; ++j) {
        const int b = threadIdx.x + j * kThreads;
        if (b >= width / 2) break;
        const uint8_t c = cv[j];
        const float gs = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&sv[j])) * s2;
        const float lo = e2m1(c & 15) * gs, hi = e2m1(c >> 4) * gs;
        row[2 * b] = lo;
        row[2 * b + 1] = hi;
        ss += lo * lo + hi * hi;
    }
    const float total = block_sum(ss);
    const float inv = norm ? 1.0f / sqrtf(total / (float) width + eps) : 1.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) out[(size_t) r * width + i] = row[i] * inv;
}

// The rows' kernels below hold a thread's values in registers (thread t: values t, t + T, ...), read their weights before
// the wait and every row value in one pass after it; the sums and products are the plain loops' (inv_rms, block_sum) in
// their order, so the bits are those of a thread per value walking the row.
constexpr int kHeld = 32;        // values a thread holds at kThreads: rows up to 8192
constexpr int kEndHeld = 8;      // at kEndThreads
constexpr int kPackThreads = 512;   // add_norm_pack: window_gemm's norm_pack order
constexpr int kPackHeld = 16;

__global__ void __launch_bounds__(kThreads) add_norm_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                             const float* __restrict__ w, float eps, int width) {
    const int tid = threadIdx.x, n = (width - tid + kThreads - 1) / kThreads;
    float wv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) wv[j] = j < n ? w[tid + j * kThreads] : 0.f;
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* xr = x + (size_t) r * width;
    float yv[kHeld], xv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) ss = __fmaf_rn(yv[j], yv[j], ss);   // the ops spelled out: add_norm_pack repeats them bit for bit
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) xr[tid + j * kThreads] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
}

// add_norm, then the next product's input rms(x) * w_next as bf16 rows, in norm_pack's order (window_gemm.cu: 512 threads,
// thread t's values t, t + 512, ..., the warps' sums added in order by every thread, rsqrtf): the bits of add_norm then
// norm_pack, one kernel.  The add's norm runs on the first kThreads threads in add_norm's order.
__global__ void __launch_bounds__(kPackThreads) add_norm_pack_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                                      const float* __restrict__ w, float eps,
                                                                      const float* __restrict__ w_next, float eps_next,
                                                                      uint16_t* __restrict__ act, int width) {
    __shared__ float part[kPackThreads / 32];
    __shared__ float total;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = (width - tid + kPackThreads - 1) / kPackThreads;
    float wv[kPackHeld], nv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kPackThreads] : 0.f;
        nv[j] = j < n ? w_next[tid + j * kPackThreads] : 0.f;
    }
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    float* xr = x + (size_t) r * width;
    // add_norm's sum of squares: kThreads threads, thread t's values t, t + kThreads, ...
    const int n1 = tid < kThreads ? (width - tid + kThreads - 1) / kThreads : 0;
    float y1[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) y1[j] = j < n1 ? yr[tid + j * kThreads] : 0.f;
    float yv[kPackHeld], xv[kPackHeld];
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j) {
        yv[j] = j < n ? yr[tid + j * kPackThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kPackThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n1) ss = __fmaf_rn(y1[j], y1[j], ss);   // add_norm's ops, not left to contraction
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0 && warp < kThreads / 32) part[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(total / (float) width + eps);
    __syncthreads();   // part is reused
    // the new residual, its sum of squares in norm_pack's order
    float s2 = 0.f;
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j)
        if (j < n) {
            xv[j] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
            xr[tid + j * kPackThreads] = xv[j];
            s2 = fmaf(xv[j], xv[j], s2);
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (lane == 0) part[warp] = s2;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < kPackThreads / 32; ++i) t += part[i];
    const float in = rsqrtf(t / (float) width + eps_next);
    uint16_t* o = act + (size_t) r * width;
#pragma unroll
    for (int j = 0; j < kPackHeld; ++j)
        if (j < n) o[tid + j * kPackThreads] = __bfloat16_as_ushort(__float2bfloat16_rn(xv[j] * in * nv[j]));
}

__global__ void __launch_bounds__(kEndThreads) ffn_end_kernel(FfnEnd f, int width) {
    const int tid = threadIdx.x, n = (width - tid + kEndThreads - 1) / kEndThreads;
    float pv[kEndHeld], nw[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        pv[j] = j < n ? f.n_post[tid + j * kEndThreads] : 0.f;
        nw[j] = j < n && f.next_w ? f.next_w[tid + j * kEndThreads] : 0.f;
    }
    bk::pdl_launch_dependents();   // the product after it stages its weights meanwhile
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* mlp = f.mlp + (size_t) r * width;
    float* x = f.x + (size_t) r * width;
    float mv[kEndHeld], xv[kEndHeld];
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j) {
        mv[j] = j < n ? mlp[tid + j * kEndThreads] : 0.f;
        xv[j] = j < n ? x[tid + j * kEndThreads] : 0.f;
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) ss += mv[j] * mv[j];
    const float ip = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps_post);
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) {
            const float v = xv[j] + mv[j] * ip * pv[j];
            xv[j] = v;
            x[tid + j * kEndThreads] = v;
            ss += v * v;
        }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps);
#pragma unroll
    for (int j = 0; j < kEndHeld; ++j)
        if (j < n) {
            const float v = xv[j] * in * nw[j];
            if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + tid + j * kEndThreads] = bk::bf16_from_f32(v);
            if (f.xn) f.xn[(size_t) r * width + tid + j * kEndThreads] = v;
        }
}

__global__ void softcap_kernel(const float* __restrict__ in, int64_t ld_in, int64_t n, float mult, float cap, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const float inv = 1.0f / cap;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[r * n + i] = cap * tanhf(in[r * ld_in + i] * mult * inv);
}

}  // namespace

void embed_rows(const uint8_t* table, const float* scale, int64_t n_rows, const int32_t* tokens, int rows, int width, float eps,
                float* out, void* stream, bool norm) {
    if (rows <= 0) return;
    if (width % 64) throw std::invalid_argument("museglimmer embed_rows: a width not a multiple of 64");
    if (width > 2 * kEmbHeld * kThreads) throw std::invalid_argument("museglimmer embed_rows: a row wider than 8192");
    const size_t smem = (size_t) width * sizeof(float);
    cudaFuncSetAttribute(embed_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(embed_kernel, dim3((unsigned) rows), dim3(kThreads), smem, (cudaStream_t) stream, table, scale, n_rows, tokens,
                   width, eps, norm, out);
    check("embed_rows");
}

void add_norm(float* x, const float* y, const float* w, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width > kHeld * kThreads) throw std::invalid_argument("museglimmer add_norm: a row wider than 8192");
    bk::launch_pdl(add_norm_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, y, w, eps, width);
    check("add_norm");
}

void add_norm_pack(float* x, const float* y, const float* w, float eps, const float* w_next, float eps_next, void* act, int rows,
                   int width, void* stream) {
    if (rows <= 0) return;
    if (width > kPackHeld * kPackThreads) throw std::invalid_argument("museglimmer add_norm_pack: a row wider than 8192");
    bk::launch_pdl(add_norm_pack_kernel, dim3((unsigned) rows), dim3(kPackThreads), 0, (cudaStream_t) stream, x, y, w, eps, w_next,
                   eps_next, static_cast<uint16_t*>(act), width);
    check("add_norm_pack");
}

void ffn_end(const FfnEnd& f, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width > kEndHeld * kEndThreads) throw std::invalid_argument("museglimmer ffn_end: a row wider than 8192");
    bk::launch_pdl(ffn_end_kernel, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, f, width);
    check("ffn_end");
}

void softcap_rows(const float* in, int64_t ld_in, int rows, int64_t n, float mult, float cap, float* out, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(softcap_kernel, dim3(64, (unsigned) rows), dim3(256), 0, (cudaStream_t) stream, in, ld_in, n, mult, cap, out);
    check("softcap_rows");
}

#if defined(BASALT_BACKEND_HIP)
namespace {
// Tile: BM=64 tokens x BN=64 output cols x BK=32 K, 256 threads (8 warps: 2 token halves x 4 col quarters).
// Each warp computes 2x1 WMMA tiles (32 tok x 16 cols) using native gfx12 BF16 WMMA with 0 shuffles in K-loop.
__global__ void __launch_bounds__(256) bf16_gemm_scaled_gfx12_kernel(
    int M, int N, int K, const float* __restrict__ scale_ptr,
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ act,
    float* __restrict__ y, int64_t ld) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 64, BN = 64, BK = 32;
    alignas(16) __shared__ uint16_t as[BM][BK];  // 4 KiB
    alignas(16) __shared__ uint16_t bs[BN][BK];  // 4 KiB

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int l_r = lane & 15, l_h = lane >> 4;
    const int m0 = (int) blockIdx.y * BM;
    const int n0 = (int) blockIdx.x * BN;
    const int lr = tid >> 2, lc = (tid & 3) * 8;  // 64 rows x 4 uint4s = 256 threads

    basalt::gpu::wmma_v8f32 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    basalt::gpu::wmma_v8f32 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        const uint4 z = {0, 0, 0, 0};
        const int ga = m0 + lr, gb = n0 + lr;
        const bool ok_k = (k0 + lc + 7) < K;
        uint4 va_ld = z, vb_ld = z;
        if (ga < M && ok_k) va_ld = *reinterpret_cast<const uint4*>(act + (size_t) ga * (size_t) K + (size_t) (k0 + lc));
        else if (ga < M) {
            uint16_t tmp[8] = {};
            for (int i = 0; i < 8; ++i)
                if (k0 + lc + i < K) tmp[i] = act[(size_t) ga * (size_t) K + (size_t) (k0 + lc + i)];
            __builtin_memcpy(&va_ld, tmp, 16);
        }
        if (gb < N && ok_k) vb_ld = *reinterpret_cast<const uint4*>(w + (size_t) gb * (size_t) K + (size_t) (k0 + lc));
        else if (gb < N) {
            uint16_t tmp[8] = {};
            for (int i = 0; i < 8; ++i)
                if (k0 + lc + i < K) tmp[i] = w[(size_t) gb * (size_t) K + (size_t) (k0 + lc + i)];
            __builtin_memcpy(&vb_ld, tmp, 16);
        }
        *reinterpret_cast<uint4*>(&as[lr][lc]) = va_ld;
        *reinterpret_cast<uint4*>(&bs[lr][lc]) = vb_ld;
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const int kb = ks + 8 * l_h;
            const uint4 a0u = *reinterpret_cast<const uint4*>(&as[wm * 32 + l_r][kb]);
            const uint4 a1u = *reinterpret_cast<const uint4*>(&as[wm * 32 + 16 + l_r][kb]);
            const uint4 b0u = *reinterpret_cast<const uint4*>(&bs[wn * 16 + l_r][kb]);
            basalt::gpu::wmma_v8bf16 va0, va1, vb0;
            __builtin_memcpy(&va0, &a0u, 16);
            __builtin_memcpy(&va1, &a1u, 16);
            __builtin_memcpy(&vb0, &b0u, 16);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va0, vb0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va1, vb0, acc1);
        }
        __syncthreads();
    }

    const float sc = scale_ptr ? *scale_ptr : 1.0f;
    const int gn = n0 + wn * 16 + l_r;
    if (gn < N) {
        const int gm0 = m0 + wm * 32 + 8 * l_h;
        const int gm1 = gm0 + 16;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (gm0 + r < M) y[(size_t) (gm0 + r) * (size_t) ld + (size_t) gn] = sc * acc0[r];
            if (gm1 + r < M) y[(size_t) (gm1 + r) * (size_t) ld + (size_t) gn] = sc * acc1[r];
        }
    }
#endif
}
__device__ __forceinline__ float ue4m3_f32_g(uint8_t b) {
    const uint32_t u = uint32_t(b) & 0x7Fu;
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t mant = u & 0x7u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    if (exp == 15u && mant == 7u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

__global__ void __launch_bounds__(256) bf16_gemm_scaled_nvfp4_gfx12_kernel(
    int M, int N, int K, const float* __restrict__ scale_ptr,
    const uint8_t* __restrict__ w_planes, const uint16_t* __restrict__ act,
    float* __restrict__ y, int64_t ld) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 64, BN = 64, BK = 32;
    alignas(16) __shared__ uint16_t as[BM][BK];  // 4 KiB
    alignas(16) __shared__ uint16_t bs[BN][BK];  // 4 KiB

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int l_r = lane & 15, l_h = lane >> 4;
    const int m0 = (int) blockIdx.y * BM;
    const int n0 = (int) blockIdx.x * BN;
    const int lr = tid >> 2, lc = (tid & 3) * 8;  // 64 rows x 4 uint4s = 256 threads
    const uint8_t* w_scales = w_planes + bk::nvfp4p::scale_offset(N, K);
    constexpr float kE2m1[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

    basalt::gpu::wmma_v8f32 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    basalt::gpu::wmma_v8f32 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        const uint4 z = {0, 0, 0, 0};
        const int ga = m0 + lr, gb = n0 + lr;
        const int k = k0 + lc;
        const bool ok_k = (k + 7) < K;
        uint4 va_ld = z, vb_ld = z;
        if (ga < M && ok_k) va_ld = *reinterpret_cast<const uint4*>(act + (size_t) ga * (size_t) K + (size_t) k);
        else if (ga < M) {
            uint16_t tmp[8] = {};
            for (int i = 0; i < 8; ++i)
                if (k + i < K) tmp[i] = act[(size_t) ga * (size_t) K + (size_t) (k + i)];
            __builtin_memcpy(&va_ld, tmp, 16);
        }
        if (gb < N && ok_k) {
            const float s = ue4m3_f32_g(w_scales[bk::nvfp4p::scale_index(gb, k >> 4, K)]);
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(w_planes + (size_t) gb * (size_t) (K >> 1) + (size_t) (k >> 1));
            uint32_t out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned q = (packed >> (8 * j)) & 0xffu;
                const float lo = (q & 8u ? -1.f : 1.f) * kE2m1[q & 7u] * s;
                const float hi = (q & 128u ? -1.f : 1.f) * kE2m1[(q >> 4) & 7u] * s;
                out[j] = (uint32_t) bk::bf16_from_f32(lo) | ((uint32_t) bk::bf16_from_f32(hi) << 16);
            }
            vb_ld = make_uint4(out[0], out[1], out[2], out[3]);
        }
        *reinterpret_cast<uint4*>(&as[lr][lc]) = va_ld;
        *reinterpret_cast<uint4*>(&bs[lr][lc]) = vb_ld;
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const int kb = ks + 8 * l_h;
            const uint4 a0u = *reinterpret_cast<const uint4*>(&as[wm * 32 + l_r][kb]);
            const uint4 a1u = *reinterpret_cast<const uint4*>(&as[wm * 32 + 16 + l_r][kb]);
            const uint4 b0u = *reinterpret_cast<const uint4*>(&bs[wn * 16 + l_r][kb]);
            basalt::gpu::wmma_v8bf16 va0, va1, vb0;
            __builtin_memcpy(&va0, &a0u, 16);
            __builtin_memcpy(&va1, &a1u, 16);
            __builtin_memcpy(&vb0, &b0u, 16);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va0, vb0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va1, vb0, acc1);
        }
        __syncthreads();
    }

    const float sc = scale_ptr ? *scale_ptr : 1.0f;
    const int gn = n0 + wn * 16 + l_r;
    if (gn < N) {
        const int gm0 = m0 + wm * 32 + 8 * l_h;
        const int gm1 = gm0 + 16;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (gm0 + r < M) y[(size_t) (gm0 + r) * (size_t) ld + (size_t) gn] = sc * acc0[r];
            if (gm1 + r < M) y[(size_t) (gm1 + r) * (size_t) ld + (size_t) gn] = sc * acc1[r];
        }
    }
#endif
}
}  // namespace
#endif

bool bf16_gemm_scaled_supported() {
#if defined(BASALT_BACKEND_HIP)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> cache[64];  // 0 = unknown, 1 = non-gfx12, 2 = gfx12
    if (dev >= 0 && dev < 64) {
        const int v = cache[dev].load(std::memory_order_relaxed);
        if (v != 0) return v == 2;
    }
    hipDeviceProp_t prop{};
    const bool arch_ok = hipGetDeviceProperties(&prop, dev) == hipSuccess &&
                         (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 ||
                          std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0) &&
                         (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':');
    const bool ok = arch_ok;
    (void) hipGetLastError();
    if (dev >= 0 && dev < 64) cache[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
#else
    return false;
#endif
}

bool bf16_gemm_scaled(int rows, int cols, int K, const float* scale, const void* w, const void* act, float* y, int64_t ld, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    if (!bf16_gemm_scaled_supported()) return false;
    if (rows <= 0 || cols <= 0 || K <= 0) return true;
    const dim3 grd((unsigned) ((cols + 63) / 64), (unsigned) ((rows + 63) / 64));
    bf16_gemm_scaled_gfx12_kernel<<<grd, dim3(256), 0, (cudaStream_t) stream>>>(
        rows, cols, K, scale, static_cast<const uint16_t*>(w), static_cast<const uint16_t*>(act), y, ld);
    check("bf16_gemm_scaled");
    return true;
#else
    (void) rows; (void) cols; (void) K; (void) scale; (void) w; (void) act; (void) y; (void) ld; (void) stream;
    return false;
#endif
}

bool bf16_gemm_scaled_nvfp4(int rows, int cols, int K, const float* scale, const uint8_t* w_planes, const void* act, float* y, int64_t ld, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    if (!bf16_gemm_scaled_supported()) return false;
    if (rows <= 0 || cols <= 0 || K <= 0) return true;
    if (!bk::nvfp4p::fits(cols, K)) return false;
    const dim3 grd((unsigned) ((cols + 63) / 64), (unsigned) ((rows + 63) / 64));
    bf16_gemm_scaled_nvfp4_gfx12_kernel<<<grd, dim3(256), 0, (cudaStream_t) stream>>>(
        rows, cols, K, scale, w_planes, static_cast<const uint16_t*>(act), y, ld);
    check("bf16_gemm_scaled_nvfp4");
    return true;
#else
    (void) rows; (void) cols; (void) K; (void) scale; (void) w_planes; (void) act; (void) y; (void) ld; (void) stream;
    return false;
#endif
}

}  // namespace basalt::models::museglimmer
