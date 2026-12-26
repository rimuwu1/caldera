// src/kernels/cuda/krater_moe.cuh - adapted from Krater (MIT) for HIP gfx11/gfx12 (RDNA3/RDNA4).
// One expert layer of a small decode window (1..8 tokens) in two launches instead of five. HIP on Windows runs
// launches strictly one after another, so the shared expert and the routed experts only overlap inside one launch.
//   krater_gu_kernel    shared gate/up rows | routed gate/up rows; the last of the 8 blocks (32 gate and 32 up rows) of
//                       a q8_1 block also writes the activation's blocks
//   krater_down_kernel  shared down rows (with the sigmoid gate) | routed down rows (and optional combine when sum != null)
// The arithmetic of every value matches native_i8row_gemv_kernel, hip_i8row_swiglu_down_scale_kernel,
// native_gu_multi_kernel, swiglu_q8_1_entries_kernel and native_down_sub8_kernel.
// Included by iq_kernels.cu.
#if defined(BASALT_BACKEND_HIP)
namespace {
constexpr int kKrMaxGroups = 96, kKrMaxFf32 = 16;
__device__ unsigned g_kr_cnt[(kKrMaxGroups + 1) * kKrMaxFf32];   // the last row: the shared expert's
__device__ unsigned g_kr_dcnt[64];                               // a down block (32 columns) of every group and the shared expert

struct KrShared {
    const int8_t *w_gate, *w_up, *w_down;
    const float *s_gate, *s_up, *s_down;
    float *gate, *up;
    const float* g;
    block_q8_1* hq;
    float* out;
    const float* weights;
    float* sum;
    int n_in, n_ff, blocks, k;
};

__device__ __forceinline__ uint4 kr_load16(const void* p) {
#if defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12)
    using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
    using g_v4u32 = __attribute__((address_space(1))) v4u32;
    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const g_v4u32*>((uintptr_t) p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ int kr_dot16(const uint4& w, const int* u) {
    return DP4A(int(w.x), u[0], DP4A(int(w.y), u[1], DP4A(int(w.z), u[2], DP4A(int(w.w), u[3], 0))));
}

__device__ __forceinline__ float kr_sum32(float a) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));   // lane 0: shfl_down's tree
    return a;
}

// Every block of a q8_1 block's rows arrives once, its stores done; true in the last one, which alone acquires visibility.
__device__ __forceinline__ bool kr_last(unsigned* cnt, unsigned arrivals, int& s_last) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prev = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        s_last = prev == arrivals - 1u;
        if (prev == arrivals - 1u) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    const bool last = s_last != 0;
    if (last) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __syncthreads();
    return last;
}

// Another block's stores, after kr_last's acquire: read once from global memory.
__device__ __forceinline__ float kr_fresh(const float* p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) float*) (uintptr_t) p);
}

__device__ __forceinline__ float kr_out_scale(unsigned long long blob, const NativeExpertLayout& L, int m) {
    return kr_fresh(nvfp4_tail((const void*) blob, L) + m);
}

__device__ __forceinline__ void kr_swiglu_block(const float* gate, const float* up, block_q8_1* hq, long long i) {
    const float g = kr_fresh(gate + i);
    const float u = kr_fresh(up + i);
    q8_1_store(__fmul_rn(g / (1.0f + __expf(-g)), u), hq, i);
}

// The shared expert's own rounding (hip_i8row_swiglu_down_scale_kernel: x * (127 / amax) to nearest even).
__device__ __forceinline__ void kr_swiglu_block_shared(const float* gate, const float* up, block_q8_1* hq, long long i) {
    const float g = kr_fresh(gate + i);
    const float u = kr_fresh(up + i);
    const float xi = __fmul_rn(__fdividef(g, __fadd_rn(1.0f, __expf(-g))), u);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = isfinite(amax / 127.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(xi * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    hq[i / 32].qs[i % 32] = (int8_t) (d > 0.0f ? q : 0);
    if (i % 32 == 0) hq[i / 32].ds = __halves2half2(__float2half(d), __float2half(isfinite(sum) ? sum : 0.0f));
}

// nvfp4_scale_dev without its branches: code bits are FP16 * 128 (matches all 256 byte values).
__device__ __forceinline__ float kr_fp4_scale(uint32_t x) {
    uint32_t v = x & 0x7Fu;
    v = v == 0x7Fu ? 0u : v;
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (v << 7)) * 128.0f;
}

// One NVFP4 row (STEP 8: 2048 values over the warp's 32 lanes; STEP 2: 512 values over 8 lanes) against N activations of
// q8_1 blocks at x[c]. Uses explicit address_space(1) non-temporal global loads so LLVM emits global_load instead of flat_load.
template<int STEP, int N, bool LATE>
__device__ __forceinline__ void kr_row(const uint8_t* row, const uint8_t* const (&x)[N], int t, float (&s)[N]) {
#if defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12)
    using v2u32_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
    using g_v2u32 = __attribute__((address_space(1))) v2u32_a4;
    using g_u32 = __attribute__((address_space(1))) uint32_t;
    using v4u32_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    const int iqs = t & 3, kbx0 = t >> 2;
    const uintptr_t base = (uintptr_t) ((const block_nvfp4*) row + kbx0);
    v2u32_a4 q[4];
    uint32_t d[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 4; ++i)
        q[i] = __builtin_nontemporal_load((const g_v2u32*) (base + STEP * i * sizeof(block_nvfp4) + offsetof(block_nvfp4, qs) + 8 * iqs));
    if (iqs == 0)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            d[i] = __builtin_nontemporal_load((const g_u32*) (base + STEP * i * sizeof(block_nvfp4) + offsetof(block_nvfp4, d)));
    const uint32_t o0 = (uint32_t) (kbx0 * 2 + (iqs >> 1)) * 36u, half = 4u + 16u * (iqs & 1);
    float a[2][N], dep = 0.0f;
    float b[2][N];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t q0 = q[i][0], q1 = q[i][1];
        if constexpr (LATE && N > 1)
            if (i > 0) asm("" : "+v"(q0), "+v"(q1) : "v"(dep));
        const int2 v0 = get_int_from_table_16((int) q0, kvalues_fp4), v1 = get_int_from_table_16((int) q1, kvalues_fp4);
        const float d4 = kr_fp4_scale((kr_quad0(d[i]) >> (8 * iqs)) & 0xFFu);
        uint32_t o = o0 + (uint32_t) (STEP * i * 2 * 36);
        if constexpr (N > 2)
            if (i > 0) asm("" : "+v"(o) : "v"(dep));
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const v4u32_a4 u = *reinterpret_cast<const v4u32_a4*>(x[c] + (o + half));
            const float f = __low2float(*reinterpret_cast<const half2*>(x[c] + o)) * d4;
            const float n = (float) DP4A(v1.y, (int) u[3], DP4A(v1.x, (int) u[1], DP4A(v0.y, (int) u[2], DP4A(v0.x, (int) u[0], 0))));
            dep = n;
            if constexpr (STEP == 8) s[c] = i == 0 ? f * n : fmaf(f, n, s[c]);
            else if (i < 2) { a[i][c] = f; b[i][c] = n; }
            else a[i - 2][c] = fmaf(a[i - 2][c], b[i - 2][c], f * n);
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        if constexpr (STEP == 8) s[c] = warp_sum(s[c]);
        else {
            s[c] = a[0][c] + a[1][c];
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
#endif
}

__device__ __forceinline__ int kr_uniform(int v) {
#if defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

template<int NC, typename F>
__device__ __forceinline__ void kr_exact(int n, const F& f) {
    if (n == 1) f.template operator()<1>();
    else if (n == 2) { if constexpr (NC >= 2) f.template operator()<2>(); }
    else if (n == 3) { if constexpr (NC >= 3) f.template operator()<3>(); }
    else if (n == 4) { if constexpr (NC >= 4) f.template operator()<4>(); }
    else if (n == 5) { if constexpr (NC >= 5) f.template operator()<5>(); }
    else if (n == 6) { if constexpr (NC >= 6) f.template operator()<6>(); }
}

template<int NC>
__global__ void __launch_bounds__(256, 4) krater_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                        float* gate, float* up, block_q8_1* hq, int gx, int gy,
                                                        KrShared S) {
    __shared__ int s_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if ((int) blockIdx.x < S.blocks) {   // shared expert: rows 0 .. 2 n_ff, a warp a row
        const int row = (int) blockIdx.x * 8 + warp;
        const bool is_up = row >= S.n_ff;
        const int r = is_up ? row - S.n_ff : row;
        const uint8_t* wr = reinterpret_cast<const uint8_t*>((is_up ? S.w_up : S.w_gate) + (size_t) r * S.n_in) + 16 * lane;
        const int b = lane >> 1, h = lane & 1, nb = S.n_in / 32;
        uint4 wq[4];   // n_in 2048
#pragma unroll
        for (int i = 0; i < 4; ++i) wq[i] = kr_load16(wr + (size_t) i * 512);
        const float sc = __ldg((is_up ? S.s_up : S.s_gate) + r);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const block_q8_1* xb = xq + (size_t) c * nb + i * 16 + b;
                a = fmaf(__low2float(xb->ds), float(kr_dot16(wq[i], reinterpret_cast<const int*>(xb->qs) + 4 * h)), a);
            }
            a = kr_sum32(a);
            if (lane == 0) (is_up ? S.up : S.gate)[(size_t) c * S.n_ff + r] = __fmul_rn(a, sc);
        }
        const int q = ((is_up ? (int) blockIdx.x * 8 - S.n_ff : (int) blockIdx.x * 8)) >> 5;
        if (kr_last(&g_kr_cnt[kKrMaxGroups * kKrMaxFf32 + q], 8u, s_last) && warp < NC)
            kr_swiglu_block_shared(S.gate, S.up, S.hq, (long long) warp * S.n_ff + q * 32 + lane);
        return;
    }
    const int bi = (int) blockIdx.x - S.blocks, by = bi / gx, bx = bi - by * gx;
    const int ng = *n_groups;
    if (by >= ng) return;
    const int row = bx * GU_ROWS + warp;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const int q = (bx * GU_ROWS - (is_up ? (int) L.n_ff : 0)) >> 5;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int xb = (int) (L.n_embd / 32);
    float* dst = is_up ? up : gate;
    for (int g = by; g < ng; g += gy) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const float sc = kr_out_scale(grp_ptr[g], L, is_up ? 1 : 0);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            const auto run = [&]<int N>() {
                const uint8_t* x[N];
#pragma unroll
                for (int c = 0; c < N; ++c) x[c] = (const uint8_t*) (xq + kr_uniform(ent_tok[e + c]) * xb);
                float v[N];
                kr_row<8, N, (NC > 4)>(wr, x, lane, v);
                tail_scale<40>(v, sc);
#pragma unroll
                for (int c = 0; c < N; ++c)
                    if (lane == c) dst[(size_t) (e + c) * L.n_ff + r] = v[c];
            };
            kr_exact<NC>(n, run);
        }
        if (kr_last(&g_kr_cnt[g * kKrMaxFf32 + q], 8u, s_last))
            for (int e = e0 + warp; e < e1; e += 8) kr_swiglu_block(gate, up, hq, (long long) e * L.n_ff + q * 32 + lane);
    }
}

// native_moe_combine_multi for down block bx (32 columns) across all NC rows.
template<int NC>
__device__ __forceinline__ void kr_combine(const float* parts, const KrShared& S, int bx, int warp, int lane) {
    if (warp >= NC) return;
    const int col = bx * 32 + lane;
    const float* p = parts + (size_t) warp * S.k * S.n_in + col;
    const float* w = S.weights + (size_t) warp * S.k;
    float sum = kr_fresh(p) * w[0];
    for (int e = 1; e < S.k; ++e) sum += kr_fresh(p + (size_t) e * S.n_in) * w[e];
    sum += kr_fresh(S.out + (size_t) warp * S.n_in + col);
    S.sum[(size_t) warp * S.n_in + col] = sum;
}

constexpr int kKrDownRows = 4;   // shared expert down rows per warp (n_ff 512: one 16B load per lane per row)
template<int NC>
__global__ void __launch_bounds__(256, 4) krater_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* out, int gx, int gy, KrShared S) {
    __shared__ int s_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if ((int) blockIdx.x < S.blocks) {
        const int b = lane >> 1, h = lane & 1;
        const int r0 = ((int) blockIdx.x * 8 + warp) * kKrDownRows;
        uint4 wq[kKrDownRows];
#pragma unroll
        for (int i = 0; i < kKrDownRows; ++i)
            wq[i] = kr_load16(reinterpret_cast<const uint8_t*>(S.w_down + (size_t) (r0 + i) * 512) + 16 * lane);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1* xb = S.hq + (size_t) c * 16 + b;
            const int* up = reinterpret_cast<const int*>(xb->qs) + 4 * h;
            const int u[4] = { up[0], up[1], up[2], up[3] };
            const float dx = __low2float(xb->ds);
            const float gt = __fdividef(1.0f, 1.0f + __expf(-S.g[c]));
#pragma unroll
            for (int i = 0; i < kKrDownRows; ++i) {
                float a;
                if constexpr (NC == 1) a = kr_sum32(dx * float(kr_dot16(wq[i], u)));
                else a = kr_sum32(fmaf(dx, float(kr_dot16(wq[i], u)), 0.0f));
                if (lane == 0) S.out[(size_t) c * S.n_in + r0 + i] = (a * S.s_down[r0 + i]) * gt;
            }
        }
        if (S.sum != nullptr) {
            const unsigned arr = (unsigned) *n_groups + 1u;
            if (kr_last(&g_kr_dcnt[blockIdx.x], arr, s_last)) kr_combine<NC>(out, S, (int) blockIdx.x, warp, lane);
        }
        return;
    }
    const int bi = (int) blockIdx.x - S.blocks, by = bi / gx, bx = bi - by * gx;
    const int ng = *n_groups;
    if (by >= ng) return;
    const int r = bx * kDownSub8Rows + (threadIdx.x >> 3), t = threadIdx.x & 7;
    const int hb = (int) (L.n_ff / 32);
    const size_t w_off = L.down_off + (size_t) r * L.d_row;
    for (int g = by; g < ng; g += gy) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const float sc = kr_out_scale(grp_ptr[g], L, 2);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            const auto run = [&]<int N>() {
                const uint8_t* x[N];
#pragma unroll
                for (int c = 0; c < N; ++c) x[c] = (const uint8_t*) (hq + (kr_uniform(e) + c) * hb);
                float v[N];
                kr_row<2, N, (NC > 4)>(wr, x, t, v);
                tail_scale<40>(v, sc);
#pragma unroll
                for (int c = 0; c < N; ++c)
                    if (t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = v[c];
            };
            kr_exact<NC>(n, run);
        }
        if (S.sum != nullptr && kr_last(&g_kr_dcnt[bx], (unsigned) ng + 1u, s_last)) kr_combine<NC>(out, S, bx, warp, lane);
    }
}

bool kr_gfx11_or_12() {
    static const bool on = [] {
        int dev = 0;
        cudaDeviceProp prop{};
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
               (prop.major == 11 || prop.major == 12);
    }();
    return on;
}

template<int NC>
void krater_launch(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, const block_q8_1* X,
                   float* gate, float* up, block_q8_1* hq, float* out, int gy, KrShared S, cudaStream_t s) {
    const int gx = (int) (2 * L.n_ff / GU_ROWS), dx = (int) (L.n_embd / kDownSub8Rows);
    S.blocks = 2 * S.n_ff / 8;
    krater_gu_kernel<NC><<<dim3((unsigned) (S.blocks + gx * gy)), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L,
                                                                              gate, up, hq, gx, gy, S);
    check("krater/gu");
    S.blocks = S.n_in / (8 * kKrDownRows);
    krater_down_kernel<NC><<<dim3((unsigned) (S.blocks + dx * gy)), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq,
                                                                                L, out, dx, gy, S);
    check("krater/down");
}
}  // namespace
#endif

bool krater_moe_ok([[maybe_unused]] const NativeExpertLayout& L, [[maybe_unused]] const KraterShared& sh,
                   [[maybe_unused]] int64_t cap_groups) {
#if defined(BASALT_BACKEND_HIP)
    return kr_gfx11_or_12() && L.gu_type == 40 && L.up_type == 40 && L.d_type == 40 && L.n_embd == 2048 && L.n_ff == 512 &&
           L.relu2_cap <= 0.0f && !L.gelu && L.gate_softcap <= 0.0f && L.up_softcap <= 0.0f && L.swiglu_limit <= 0.0f &&
           !g_old_kernels && !g_grouped_v1 && cap_groups > 0 && cap_groups <= kKrMaxGroups && sh.n_tok >= 1 && sh.n_tok <= 8 &&
           sh.n_embd == 2048 && sh.n_ff == 512 && (sh.sum == nullptr || (sh.k >= 1 && sh.weights != nullptr)) &&
           (((uintptr_t) sh.w_gate | (uintptr_t) sh.w_up | (uintptr_t) sh.w_down) & 15u) == 0;
#else
    return false;
#endif
}

void krater_moe([[maybe_unused]] const NativeExpertLayout& L, [[maybe_unused]] const KraterShared& sh,
                [[maybe_unused]] const unsigned long long* grp_ptr, [[maybe_unused]] const int32_t* grp_start,
                [[maybe_unused]] const int32_t* n_groups, [[maybe_unused]] const int32_t* ent_dst,
                [[maybe_unused]] const int32_t* ent_tok, [[maybe_unused]] int64_t cap_groups,
                [[maybe_unused]] int64_t cap_entries, [[maybe_unused]] const void* x_q8_1, [[maybe_unused]] void* scratch,
                [[maybe_unused]] float* out, [[maybe_unused]] void* stream) {
#if defined(BASALT_BACKEND_HIP)
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const int gy = (int) std::min<int64_t>(cap_groups, g_dec_gy);
    KrShared S{};
    S.w_gate = (const int8_t*) sh.w_gate; S.s_gate = (const float*) (S.w_gate + (size_t) sh.n_ff * sh.n_embd);
    S.w_up = (const int8_t*) sh.w_up;     S.s_up = (const float*) (S.w_up + (size_t) sh.n_ff * sh.n_embd);
    S.w_down = (const int8_t*) sh.w_down; S.s_down = (const float*) (S.w_down + (size_t) sh.n_ff * sh.n_embd);
    S.gate = sh.gate; S.up = sh.up; S.g = sh.g; S.hq = (block_q8_1*) sh.hq; S.out = sh.out;
    S.n_in = sh.n_embd; S.n_ff = sh.n_ff; S.k = sh.k; S.weights = sh.weights; S.sum = sh.sum;
    if (x_q8_1 == sh.hq) {
        basalt::log::error("basalt", "krater_moe: x_q8_1 must not alias sh.hq");
        std::exit(1);
    }
    const auto* X = (const block_q8_1*) x_q8_1;
    cudaStream_t s = (cudaStream_t) stream;
    switch (sh.n_tok) {
#define KR_CASE(N) case N: krater_launch<N>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, hq, out, gy, S, s); break;
        KR_CASE(1) KR_CASE(2) KR_CASE(3) KR_CASE(4) KR_CASE(5) KR_CASE(6) KR_CASE(7) KR_CASE(8)
#undef KR_CASE
        default: basalt::log::error("basalt", "krater_moe: %d rows", sh.n_tok); std::exit(1);
    }
#endif
}
