// tests/core/krater_wait_alias_test.cpp - tests for Windows HIP HostAlias guard and KraterWait mapped-memory spin wait.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/krater_wait.hpp"
#include "basalt/gpu/host_alias.hpp"
#include "basalt/gpu/runtime.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int main() {
    // 1. HostAlias guard: registered host buffer's device pointer range must not be allocatable on host.
    {
        constexpr size_t kBytes = 16u << 20;   // 16 MiB
        void* h = nullptr;
#if defined(_WIN32)
        h = VirtualAlloc(nullptr, kBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        h = std::malloc(kBytes);
#endif
        if (!h) {
            std::fprintf(stderr, "FAIL: host alloc failed\n");
            return 1;
        }
        std::memset(h, 0x5A, kBytes);
        ck(cudaHostRegister(h, kBytes, cudaHostRegisterMapped), "cudaHostRegister");

        const auto st = basalt::gpu::HostAlias::get().stats();
        std::printf("HostAlias: on=%d ranges=%llu bytes=%llu taken=%llu rerouted=%llu\n",
                    (int) basalt::gpu::HostAlias::get().on(),
                    (unsigned long long) st.ranges,
                    (unsigned long long) st.bytes,
                    (unsigned long long) st.taken,
                    (unsigned long long) st.rerouted);

        if (basalt::gpu::HostAlias::get().on() && st.ranges > 0) {
            void* alias = basalt::gpu::HostAlias::get().provoke(65536);
            if (alias != nullptr) {
                std::fprintf(stderr, "FAIL: HostAlias allowed allocation inside registered device range at %p\n", alias);
#if defined(_WIN32)
                VirtualFree(alias, 0, MEM_RELEASE);
#endif
                return 1;
            }
            std::printf("HostAlias: provoke(65536) blocked cleanly\n");
        }

        // Round-trip copy from a normal stack buffer to device and back.
        uint32_t src[16], dst[16]{};
        for (uint32_t i = 0; i < 16; ++i) src[i] = 0xA5000000u + i;
        void* d = nullptr;
        ck(cudaMalloc(&d, sizeof(src)), "cudaMalloc");
        ck(cudaMemcpy(d, src, sizeof(src), cudaMemcpyHostToDevice), "H2D");
        ck(cudaMemcpy(dst, d, sizeof(dst), cudaMemcpyDeviceToHost), "D2H");
        if (std::memcmp(src, dst, sizeof(src)) != 0) {
            std::fprintf(stderr, "FAIL: H2D/D2H round-trip mismatch\n");
            return 1;
        }
        ck(cudaFree(d), "cudaFree");
        ck(cudaHostUnregister(h), "cudaHostUnregister");
#if defined(_WIN32)
        VirtualFree(h, 0, MEM_RELEASE);
#else
        std::free(h);
#endif
    }

    // 2. KraterWait correctness + latency comparison (200 iterations each).
    {
        cudaStream_t s = nullptr;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate");
        unsigned* mapped = nullptr;
        ck(cudaMallocHost((void**) &mapped, 64), "cudaMallocHost");
        *mapped = 0;

        basalt::core::KraterWait kw;
        constexpr int kIters = 200;

        // Warmup
        basalt::core::gpu_flag(mapped, 999, s);
        kw.mark(s, true);
        ck(kw.wait(s), "warmup wait");
        if (*mapped != 999) {
            std::fprintf(stderr, "FAIL: warmup mapped word=%u expected=999\n", *mapped);
            return 1;
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 1; i <= kIters; ++i) {
            basalt::core::gpu_flag(mapped, (unsigned) i, s);
            kw.mark(s, true);
            ck(kw.wait(s), "kw.wait(send=true)");
            if (*mapped != (unsigned) i) {
                std::fprintf(stderr, "FAIL: iter %d mapped=%u\n", i, *mapped);
                return 1;
            }
        }
        const double spin_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;

        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 1; i <= kIters; ++i) {
            basalt::core::gpu_flag(mapped, (unsigned) (1000 + i), s);
            kw.mark(s, false);
            ck(kw.wait(s), "kw.wait(send=false)");
            if (*mapped != (unsigned) (1000 + i)) {
                std::fprintf(stderr, "FAIL: lazy iter %d mapped=%u\n", i, *mapped);
                return 1;
            }
        }
        const double lazy_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / kIters;

        const auto t2 = std::chrono::steady_clock::now();
        for (int i = 1; i <= kIters; ++i) {
            basalt::core::gpu_flag(mapped, (unsigned) (2000 + i), s);
            ck(cudaStreamSynchronize(s), "cudaStreamSynchronize");
            if (*mapped != (unsigned) (2000 + i)) {
                std::fprintf(stderr, "FAIL: sync iter %d mapped=%u\n", i, *mapped);
                return 1;
            }
        }
        const double sync_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t2).count() / kIters;

        std::printf("KraterWait (%d iters): spin=%.1f us/iter  lazy=%.1f us/iter  cudaStreamSynchronize=%.1f us/iter\n",
                    kIters, spin_us, lazy_us, sync_us);

        ck(cudaFreeHost(mapped), "cudaFreeHost");
        ck(cudaStreamDestroy(s), "cudaStreamDestroy");
    }

    // 3. DXGI WDDM local-segment VRAM budget probe (Windows HIP).
    {
        size_t hip_free = 0, hip_total = 0;
        ck(cudaMemGetInfo(&hip_free, &hip_total), "cudaMemGetInfo");
        size_t g_free = 0, g_total = 0;
        ck(basalt::core::gpu_mem_info(&g_free, &g_total), "gpu_mem_info");
        size_t dxgi_free = 0, dxgi_budget = 0;
        const bool ok = basalt::core::dxgi_local_budget_free(hip_total, dxgi_free, &dxgi_budget);
        std::printf("DXGI: ok=%d hip_free=%.1f MiB hip_total=%.1f MiB dxgi_free=%.1f MiB dxgi_budget=%.1f MiB gpu_mem_info_free=%.1f MiB\n",
                    (int) ok,
                    hip_free / (1024.0 * 1024.0),
                    hip_total / (1024.0 * 1024.0),
                    dxgi_free / (1024.0 * 1024.0),
                    dxgi_budget / (1024.0 * 1024.0),
                    g_free / (1024.0 * 1024.0));
#if defined(_WIN32) && defined(BASALT_BACKEND_HIP)
        const char* dxgi_env = std::getenv("BASALT_DXGI_BUDGET");
        const bool dxgi_enabled = (dxgi_env == nullptr || std::atoi(dxgi_env) != 0);
        if (dxgi_enabled && !basalt::core::current_device_integrated()) {
            if (!ok || dxgi_budget == 0) {
                std::fprintf(stderr, "FAIL: DXGI local budget query returned ok=%d budget=%llu\n",
                             (int) ok, (unsigned long long) dxgi_budget);
                return 1;
            }
            if (g_free > dxgi_free) {
                std::fprintf(stderr, "FAIL: gpu_mem_info free (%llu) exceeded DXGI budget free (%llu)\n",
                             (unsigned long long) g_free, (unsigned long long) dxgi_free);
                return 1;
            }
        }
#endif
    }

    std::printf("PASS: krater_wait_alias_test\n");
    return 0;
}
