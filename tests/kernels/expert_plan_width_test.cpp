#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/expert_plan.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template <typename T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t size) { check(cudaMalloc((void**) &ptr, size * sizeof(T))); }
    ~Buffer() { (void) cudaFree(ptr); }
    void set(const std::vector<T>& v) { check(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t size) const {
        std::vector<T> v(size);
        check(cudaMemcpy(v.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

void test(int experts, int rows, int k) {
    using namespace basalt::kernels;
    const int pairs = rows * k;
    std::vector<int32_t> ids(pairs), tally(experts, 0), start, dst, tok;
    std::vector<unsigned long long> blobs(experts), ptr, ahead(kPlanAhead, 0);
    for (int e = 0; e < experts; ++e) if (e % 17 != 0) blobs[e] = 0x10000ull + 256ull * e;
    for (int i = 0; i < pairs; ++i) ids[i] = i % 29 == 0 ? -1 : (i * 173 + experts - 1) % experts;
    for (int e = 0; e < experts; ++e) {
        if (!blobs[e]) continue;
        const auto n = dst.size();
        for (int i = 0; i < pairs; ++i) if (ids[i] == e) { dst.push_back(i); tok.push_back(i / k); }
        if (dst.size() != n) {
            tally[e] = static_cast<int32_t>(dst.size() - n);
            start.push_back(static_cast<int32_t>(n));
            if (ptr.size() < ahead.size()) ahead[ptr.size()] = blobs[e];
            ptr.push_back(blobs[e]);
        }
    }
    start.push_back(static_cast<int32_t>(dst.size()));
    start.push_back(static_cast<int32_t>(dst.size()));
    Buffer<int32_t> di(pairs), ds(pairs + 2), ng(1), dd(pairs), dt(pairs), rn(1);
    Buffer<unsigned long long> db(experts), dp(pairs), da(kPlanAhead);
    Buffer<uint32_t> ta(experts);
    di.set(ids);
    db.set(blobs);
    ta.set(std::vector<uint32_t>(experts, 0));
    moe_plan(di.ptr, rows, k, experts, db.ptr, dp.ptr, ds.ptr, ng.ptr, dd.ptr, dt.ptr, nullptr, ta.ptr, da.ptr, rn.ptr);
    check(cudaDeviceSynchronize());
    if (ng.get(1)[0] != static_cast<int>(ptr.size()) || dp.get(ptr.size()) != ptr || ds.get(start.size()) != start ||
        dd.get(dst.size()) != dst || dt.get(tok.size()) != tok || da.get(ahead.size()) != ahead ||
        ta.get(experts) != std::vector<uint32_t>(tally.begin(), tally.end()) ||
        rn.get(1)[0] != static_cast<int>(ptr.size() < ahead.size() ? ptr.size() : ahead.size()))
        throw std::runtime_error("GPU routing differs from serial grouping (counts/order/pointers/tally)");
    std::printf("moe_plan: %d experts, %d pairs, %zu groups match serial reference\n", experts, pairs, ptr.size());
}
}  // namespace

int main() {
    try {
        test(256, 128, 10);
        test(512, 128, 10);
        test(512, 256, 16);
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
