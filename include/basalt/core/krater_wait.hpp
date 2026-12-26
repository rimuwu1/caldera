// include/basalt/core/krater_wait.hpp - the host's wait for the GPU, polled in mapped memory.
// Adapted from Krater (MIT).
#pragma once

#include "basalt/gpu/runtime.hpp"

namespace basalt::core {

/// Writes `v` into the mapped word `p` (one thread) after a system fence: signals that prior stream work is done.
void gpu_flag(unsigned* p, unsigned v, void* stream);

/// Replaces slow Windows WDDM cudaStreamSynchronize wake-ups with a mapped-memory spin wait (BASALT_KRATER_SPIN=0 disables).
struct KraterWait {
    /// Queues a kernel writing the next counter value into mapped memory. With `send` false, flushes lazily with the next
    /// query/event so HIP doesn't split the submission prematurely.
    void mark(cudaStream_t s, bool send = true);
    /// Spins until the marked value appears (2 s fallback to cudaStreamSynchronize), or falls back immediately if unmarked.
    cudaError_t wait(cudaStream_t s);
    bool marked() const { return set_; }

    KraterWait() = default;
    ~KraterWait();
    KraterWait(const KraterWait&) = delete;
    KraterWait& operator=(const KraterWait&) = delete;

private:
    unsigned* word_ = nullptr;
    cudaStream_t stream_ = nullptr;
    unsigned next_ = 0;
    bool set_ = false, sent_ = false;
};

}  // namespace basalt::core
