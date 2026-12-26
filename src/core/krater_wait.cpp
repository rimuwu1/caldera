// src/core/krater_wait.cpp - the host's wait for the GPU, polled in mapped memory (krater_wait.hpp).
// Adapted from Krater (MIT).
#include "basalt/core/krater_wait.hpp"

#include "basalt/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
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

}  // namespace basalt::core
