// src/core/krater_wait.cpp - the host's wait for the GPU, polled in mapped memory (krater_wait.hpp).
// Adapted from Krater (MIT).
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/krater_wait.hpp"

#include "basalt/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(_WIN32) && defined(BASALT_BACKEND_HIP)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_4.h>
#endif

namespace basalt::core {

KraterWait::~KraterWait() {
    if (word_ != nullptr) {
        if (set_) (void) wait(stream_);
        (void) cudaFreeHost(word_);
        word_ = nullptr;
    }
}

void KraterWait::mark(cudaStream_t s, bool send) {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = [] {
        const char* v = std::getenv("BASALT_KRATER_SPIN");
        return v == nullptr || std::atoi(v) != 0;
    }();
    set_ = false;
    if (!on) return;
    if (word_ == nullptr) {
        if (cudaMallocHost((void**) &word_, 64) != cudaSuccess) {
            (void) cudaGetLastError();
            word_ = nullptr;
            return;
        }
        *word_ = 0;
    }
    gpu_flag(word_, ++next_, s);
    if (cudaGetLastError() != cudaSuccess) return;
    if (send) (void) cudaStreamQuery(s);   // HIP holds launches back until something asks for them
    stream_ = s;
    sent_ = send;
    set_ = true;
#else
    (void) s;
    (void) send;
    set_ = false;
#endif
}

cudaError_t KraterWait::wait(cudaStream_t s) {
    if (!set_) return cudaStreamSynchronize(s);
    set_ = false;
    if (!sent_ && *(volatile unsigned*) word_ != next_) (void) cudaStreamQuery(s);
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 1; *(volatile unsigned*) word_ != next_; ++i) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
        if ((i & 0xFFFFu) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) {
            const cudaError_t q = cudaStreamQuery(s);
            const auto t1 = std::chrono::steady_clock::now();
            const cudaError_t e = cudaStreamSynchronize(s);
            basalt::log::warn(
                "basalt",
                "krater wait: no answer after 2 s (mark %u, word %u, stream %s); driver wait took %.1f ms, word then %u",
                next_, *(volatile unsigned*) word_, q == cudaSuccess ? "idle" : "busy",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count(),
                *(volatile unsigned*) word_);
            return e;
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return cudaSuccess;
}

bool dxgi_local_budget_free(size_t total_hint, size_t& budget_free, size_t* budget_total_out) {
#if defined(_WIN32) && defined(BASALT_BACKEND_HIP)
    static const bool on = [] {
        const char* e = std::getenv("BASALT_DXGI_BUDGET");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!on) return false;
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    static HMODULE dxgi = LoadLibraryA("dxgi.dll");
    static CreateFactoryFn create_factory =
        dxgi ? reinterpret_cast<CreateFactoryFn>(GetProcAddress(dxgi, "CreateDXGIFactory1")) : nullptr;
    if (!create_factory) return false;
    IDXGIFactory1* fac = nullptr;
    if (FAILED(create_factory(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fac))) || !fac) return false;
    int dev = 0;
    char dev_luid[8]{};
    unsigned int node_mask = 0;
    const bool has_luid = (cudaGetDevice(&dev) == cudaSuccess) &&
                          (hipDeviceGetLuid(dev_luid, &node_mask, dev) == hipSuccess);
    if (!has_luid) (void) cudaGetLastError();
    const size_t fifth = total_hint / 5;
    const size_t lo = total_hint - fifth;
    const size_t hi = (total_hint <= SIZE_MAX - fifth) ? (total_hint + fifth) : SIZE_MAX;
    bool found = false;
    for (UINT i = 0; ; ++i) {
        IDXGIAdapter1* ad = nullptr;
        const HRESULT hr = fac->EnumAdapters1(i, &ad);
        if (FAILED(hr) || !ad) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(ad->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
            const size_t ded = (size_t) desc.DedicatedVideoMemory;
            const bool match = has_luid
                ? (std::memcmp(&desc.AdapterLuid, dev_luid, sizeof(dev_luid)) == 0)
                : (desc.VendorId == 0x1002u && (total_hint == 0 || (ded >= lo && ded <= hi)));
            if (match) {
                IDXGIAdapter3* ad3 = nullptr;
                if (SUCCEEDED(ad->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&ad3))) && ad3) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
                    if (SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi)) && vmi.Budget > 0) {
                        budget_free = vmi.Budget > vmi.CurrentUsage ? (size_t) (vmi.Budget - vmi.CurrentUsage) : 0;
                        if (budget_total_out) *budget_total_out = (size_t) vmi.Budget;
                        found = true;
                    }
                    ad3->Release();
                }
            }
        }
        ad->Release();
        if (found) break;
    }
    fac->Release();
    return found;
#else
    (void) total_hint;
    (void) budget_free;
    (void) budget_total_out;
    return false;
#endif
}

}  // namespace basalt::core
