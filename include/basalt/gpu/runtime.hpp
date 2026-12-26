// include/basalt/gpu/runtime.hpp - thin GPU runtime HAL (CUDA pass-through / AMD HIP mapping).
//
// On CUDA builds (!defined(BASALT_BACKEND_HIP)), this header is a zero-overhead pass-through to
// <cuda_runtime.h> (and optionally <cublas_v2.h> / <cublasLt.h> when BASALT_GPU_INCLUDE_BLAS is defined).
//
// On HIP builds (defined(BASALT_BACKEND_HIP)), it includes <hip/hip_runtime.h> and provides inline /
// alias mappings for the CUDA runtime types, constants, and functions used across Basalt's host and
// portable device code.
#ifndef BASALT_GPU_RUNTIME_HPP
#define BASALT_GPU_RUNTIME_HPP

#if !defined(BASALT_BACKEND_HIP)

#include <cuda_runtime.h>
#if defined(BASALT_GPU_INCLUDE_BLAS)
#include <cublas_v2.h>
#include <cublasLt.h>
#endif

namespace basalt::gpu {
inline constexpr bool kIsHip = false;
inline constexpr bool kIsCuda = true;
inline constexpr const char* kBackendName = "CUDA";
}  // namespace basalt::gpu

#else  // BASALT_BACKEND_HIP

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_runtime.h>
#include "basalt/gpu/host_alias.hpp"
#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#ifndef BASALT_HIP_GFX11
#define BASALT_HIP_GFX11 1
#endif
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
#ifndef BASALT_HIP_GFX12
#define BASALT_HIP_GFX12 1
#endif
#endif
#endif


#define CUDART_VERSION 12000
#ifndef CUDART_CB
#define CUDART_CB
#endif
#ifndef __grid_constant__
#define __grid_constant__
#endif

#include <cstddef>
#include <cstdint>

namespace basalt::gpu {
inline constexpr bool kIsHip = true;
inline constexpr bool kIsCuda = false;
inline constexpr const char* kBackendName = "HIP";
}  // namespace basalt::gpu

// ---- Core runtime types -------------------------------------------------------------------------
using cudaError_t             = hipError_t;
using cudaStream_t            = hipStream_t;
using cudaEvent_t             = hipEvent_t;
using cudaGraph_t             = hipGraph_t;
using cudaGraphExec_t         = hipGraphExec_t;
using cudaGraphNode_t         = hipGraphNode_t;
using cudaDeviceProp          = hipDeviceProp_t;
using cudaFuncAttributes      = hipFuncAttributes;
using cudaMemcpyKind          = hipMemcpyKind;
using cudaPointerAttributes   = hipPointerAttribute_t;
using cudaStreamCaptureMode   = hipStreamCaptureMode;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaDeviceAttr          = hipDeviceAttribute_t;

// ---- Error codes --------------------------------------------------------------------------------
inline constexpr cudaError_t cudaSuccess                       = hipSuccess;
inline constexpr cudaError_t cudaErrorMemoryAllocation         = hipErrorOutOfMemory;
inline constexpr cudaError_t cudaErrorInvalidValue             = hipErrorInvalidValue;
inline constexpr cudaError_t cudaErrorInvalidDevice            = hipErrorInvalidDevice;
inline constexpr cudaError_t cudaErrorNotReady                 = hipErrorNotReady;
inline constexpr cudaError_t cudaErrorPeerAccessAlreadyEnabled = hipErrorPeerAccessAlreadyEnabled;
inline constexpr cudaError_t cudaErrorNotSupported             = hipErrorNotSupported;
inline constexpr cudaError_t cudaErrorStreamCaptureUnsupported = hipErrorStreamCaptureUnsupported;
inline constexpr cudaError_t cudaErrorStreamCaptureInvalidated = hipErrorStreamCaptureInvalidated;
inline constexpr cudaError_t cudaErrorLaunchFailure            = hipErrorLaunchFailure;

// ---- Memcpy kinds -------------------------------------------------------------------------------
inline constexpr cudaMemcpyKind cudaMemcpyHostToHost     = hipMemcpyHostToHost;
inline constexpr cudaMemcpyKind cudaMemcpyHostToDevice   = hipMemcpyHostToDevice;
inline constexpr cudaMemcpyKind cudaMemcpyDeviceToHost   = hipMemcpyDeviceToHost;
inline constexpr cudaMemcpyKind cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;
inline constexpr cudaMemcpyKind cudaMemcpyDefault        = hipMemcpyDefault;

// ---- Memory / pointer types ---------------------------------------------------------------------
inline constexpr hipMemoryType cudaMemoryTypeUnregistered = hipMemoryTypeUnregistered;
inline constexpr hipMemoryType cudaMemoryTypeHost         = hipMemoryTypeHost;
inline constexpr hipMemoryType cudaMemoryTypeDevice       = hipMemoryTypeDevice;
inline constexpr hipMemoryType cudaMemoryTypeManaged      = hipMemoryTypeManaged;

// ---- Flags & attributes -------------------------------------------------------------------------
inline constexpr unsigned int cudaStreamDefault        = hipStreamDefault;
inline constexpr unsigned int cudaStreamNonBlocking    = hipStreamNonBlocking;
inline constexpr unsigned int cudaEventDefault         = hipEventDefault;
inline constexpr unsigned int cudaEventBlockingSync    = hipEventBlockingSync;
inline constexpr unsigned int cudaEventDisableTiming   = hipEventDisableTiming;
#ifdef hipEventWaitExternal
inline constexpr unsigned int cudaEventWaitExternal    = hipEventWaitExternal;
#else
inline constexpr unsigned int cudaEventWaitExternal    = 0u;
#endif
#ifdef hipEventRecordExternal
inline constexpr unsigned int cudaEventRecordExternal  = hipEventRecordExternal;
#else
inline constexpr unsigned int cudaEventRecordExternal  = 0u;
#endif

inline constexpr unsigned int cudaHostAllocDefault     = hipHostMallocDefault;
inline constexpr unsigned int cudaHostAllocPortable    = hipHostMallocPortable;
inline constexpr unsigned int cudaHostAllocMapped      = hipHostMallocMapped;

inline constexpr unsigned int cudaHostRegisterDefault  = hipHostRegisterDefault;
inline constexpr unsigned int cudaHostRegisterPortable = hipHostRegisterPortable;
inline constexpr unsigned int cudaHostRegisterMapped   = hipHostRegisterMapped;

inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeGlobal      = hipStreamCaptureModeGlobal;
inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeThreadLocal = hipStreamCaptureModeThreadLocal;
inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeRelaxed     = hipStreamCaptureModeRelaxed;

inline constexpr cudaDeviceAttr cudaDevAttrMultiProcessorCount    = hipDeviceAttributeMultiprocessorCount;
inline constexpr cudaDeviceAttr cudaDevAttrIntegrated             = hipDeviceAttributeIntegrated;
inline constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMajor = hipDeviceAttributeComputeCapabilityMajor;
inline constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMinor = hipDeviceAttributeComputeCapabilityMinor;
inline constexpr cudaDeviceAttr cudaDevAttrMaxSharedMemoryPerBlock      = hipDeviceAttributeMaxSharedMemoryPerBlock;
inline constexpr cudaDeviceAttr cudaDevAttrMaxSharedMemoryPerBlockOptin = hipDeviceAttributeMaxSharedMemoryPerBlock;
inline constexpr cudaDeviceAttr cudaDevAttrWarpSize                     = hipDeviceAttributeWarpSize;
inline constexpr cudaDeviceAttr cudaDevAttrClockRate                    = hipDeviceAttributeClockRate;
inline constexpr cudaDeviceAttr cudaDevAttrMemoryClockRate              = hipDeviceAttributeMemoryClockRate;
inline constexpr cudaDeviceAttr cudaDevAttrGlobalMemoryBusWidth         = hipDeviceAttributeMemoryBusWidth;
inline constexpr cudaDeviceAttr cudaDevAttrL2CacheSize                  = hipDeviceAttributeL2CacheSize;
inline constexpr cudaDeviceAttr cudaDevAttrCooperativeLaunch            = hipDeviceAttributeCooperativeLaunch;

using cudaFuncAttribute = hipFuncAttribute;
inline constexpr cudaFuncAttribute cudaFuncAttributeMaxDynamicSharedMemorySize =
    hipFuncAttributeMaxDynamicSharedMemorySize;
inline constexpr cudaFuncAttribute cudaFuncAttributePreferredSharedMemoryCarveout =
    hipFuncAttributePreferredSharedMemoryCarveout;
inline constexpr int cudaSharedmemCarveoutMaxShared = 100;

inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusNone        = hipStreamCaptureStatusNone;
inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusActive      = hipStreamCaptureStatusActive;
inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusInvalidated = hipStreamCaptureStatusInvalidated;

// ---- Error handling -----------------------------------------------------------------------------
inline const char* cudaGetErrorString(cudaError_t e) { return hipGetErrorString(e); }
inline const char* cudaGetErrorName(cudaError_t e)   { return hipGetErrorName(e); }
inline cudaError_t cudaGetLastError()                { return hipGetLastError(); }
inline cudaError_t cudaPeekAtLastError()             { return hipPeekAtLastError(); }

// ---- Device management --------------------------------------------------------------------------
inline cudaError_t cudaGetDeviceCount(int* count) { return hipGetDeviceCount(count); }
inline cudaError_t cudaGetDevice(int* device)     { return hipGetDevice(device); }
inline cudaError_t cudaSetDevice(int device)      { return hipSetDevice(device); }
inline cudaError_t cudaDeviceSynchronize()        { return hipDeviceSynchronize(); }
inline cudaError_t cudaDeviceReset()              { return hipDeviceReset(); }
inline cudaError_t cudaDriverGetVersion(int* v)   { return hipDriverGetVersion(v); }
inline cudaError_t cudaRuntimeGetVersion(int* v)  { return hipRuntimeGetVersion(v); }

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
    return hipGetDeviceProperties(prop, device);
}
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
    return hipDeviceGetAttribute(value, attr, device);
}
inline cudaError_t cudaDeviceGetPCIBusId(char* pciBusId, int len, int device) {
    return hipDeviceGetPCIBusId(pciBusId, len, device);
}
inline cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
    return hipDeviceCanAccessPeer(canAccessPeer, device, peerDevice);
}
inline cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
    return hipDeviceEnablePeerAccess(peerDevice, flags);
}
inline cudaError_t cudaDeviceDisablePeerAccess(int peerDevice) {
    return hipDeviceDisablePeerAccess(peerDevice);
}
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    return hipDeviceGetStreamPriorityRange(leastPriority, greatestPriority);
}
inline cudaError_t cudaInitDevice(int device, unsigned int /*deviceFlags*/ = 0, unsigned int /*flags*/ = 0) {
    int count = 0;
    const cudaError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess) return e;
    if (device < 0 || device >= count) return hipErrorInvalidDevice;
    return hipInit(0);
}

// ---- Memory management --------------------------------------------------------------------------
inline cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    return hipMemGetInfo(free_bytes, total_bytes);
}
inline cudaError_t cudaMalloc(void** devPtr, size_t size) {
    return hipMalloc(devPtr, size);
}
template <typename T>
inline cudaError_t cudaMalloc(T** devPtr, size_t size) {
    return hipMalloc(reinterpret_cast<void**>(devPtr), size);
}
inline cudaError_t cudaFree(void* devPtr) {
    return hipFree(devPtr);
}
inline cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
    return hipHostMalloc(pHost, size, flags);
}
template <typename T>
inline cudaError_t cudaHostAlloc(T** pHost, size_t size, unsigned int flags) {
    return hipHostMalloc(reinterpret_cast<void**>(pHost), size, flags);
}
inline cudaError_t cudaMallocHost(void** ptr, size_t size) {
    return hipHostMalloc(ptr, size, hipHostMallocDefault);
}
template <typename T>
inline cudaError_t cudaMallocHost(T** ptr, size_t size) {
    return hipHostMalloc(reinterpret_cast<void**>(ptr), size, hipHostMallocDefault);
}
inline cudaError_t cudaFreeHost(void* ptr) {
    return hipHostFree(ptr);
}
inline cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    const hipError_t e = hipHostRegister(ptr, size, flags);
    if (e == hipSuccess) basalt::gpu::HostAlias::get().added(ptr, size);
    return e;
}
inline cudaError_t cudaHostUnregister(void* ptr) {
    const hipError_t e = hipHostUnregister(ptr);
    if (e == hipSuccess) basalt::gpu::HostAlias::get().removed(ptr);
    return e;
}
inline cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags) {
    return hipHostGetDevicePointer(pDevice, pHost, flags);
}
template <typename T>
inline cudaError_t cudaHostGetDevicePointer(T** pDevice, void* pHost, unsigned int flags) {
    return hipHostGetDevicePointer(reinterpret_cast<void**>(pDevice), pHost, flags);
}
inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr) {
    return hipPointerGetAttributes(attributes, ptr);
}

// ---- Memory transfers & memset ------------------------------------------------------------------
// Host memory whose address HIP mistakes for registered RAM (gpu/host_alias.hpp) is copied through a pinned buffer.
inline bool krater_reroute(const void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    return count > 0 && (kind == hipMemcpyHostToDevice || kind == hipMemcpyDeviceToHost) &&
           basalt::gpu::HostAlias::get().reroute(kind == hipMemcpyHostToDevice ? src : dst, count);
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    if (krater_reroute(dst, src, count, kind)) return basalt::gpu::HostAlias::get().copy(dst, src, count, kind, nullptr);
    return hipMemcpy(dst, src, count, kind);
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                   cudaStream_t stream = nullptr) {
    if (krater_reroute(dst, src, count, kind)) return basalt::gpu::HostAlias::get().copy(dst, src, count, kind, stream);
    return hipMemcpyAsync(dst, src, count, kind, stream);
}
inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                size_t width, size_t height, cudaMemcpyKind kind) {
    return hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind kind,
                                     cudaStream_t stream = nullptr) {
    return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream);
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice,
                                       size_t count, cudaStream_t stream = nullptr) {
    return hipMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, stream);
}
inline cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
    return hipMemset(devPtr, value, count);
}
inline cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = nullptr) {
    return hipMemsetAsync(devPtr, value, count, stream);
}

// ---- Streams ------------------------------------------------------------------------------------
inline cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
    return hipStreamCreate(pStream);
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
    return hipStreamCreateWithFlags(pStream, flags);
}
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) {
    return hipStreamCreateWithPriority(pStream, flags, priority);
}
inline cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    return hipStreamDestroy(stream);
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    return hipStreamSynchronize(stream);
}
inline cudaError_t cudaStreamQuery(cudaStream_t stream) {
    return hipStreamQuery(stream);
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) {
    return hipStreamWaitEvent(stream, event, flags);
}

// ---- Events -------------------------------------------------------------------------------------
inline cudaError_t cudaEventCreate(cudaEvent_t* event) {
    return hipEventCreate(event);
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    return hipEventCreateWithFlags(event, flags);
}
inline cudaError_t cudaEventDestroy(cudaEvent_t event) {
    return hipEventDestroy(event);
}
inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr) {
    return hipEventRecord(event, stream);
}
inline cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream = nullptr, unsigned int flags = 0) {
    return hipEventRecordWithFlags(event, stream, flags);
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    return hipEventSynchronize(event);
}
inline cudaError_t cudaEventQuery(cudaEvent_t event) {
    return hipEventQuery(event);
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    return hipEventElapsedTime(ms, start, end);
}

// ---- Graphs -------------------------------------------------------------------------------------
inline cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
    return hipStreamBeginCapture(stream, mode);
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
    return hipStreamEndCapture(stream, pGraph);
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* pCaptureStatus) {
    return hipStreamIsCapturing(stream, pCaptureStatus);
}
inline cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes) {
    return hipGraphGetNodes(graph, nodes, numNodes);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                        cudaGraphNode_t* pErrorNode, char* pLogBuffer, size_t bufferSize) {
    return hipGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                        unsigned long long flags = 0) {
    return hipGraphInstantiateWithFlags(pGraphExec, graph, flags);
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
    return hipGraphLaunch(graphExec, stream);
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
    return hipGraphExecDestroy(graphExec);
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    return hipGraphDestroy(graph);
}

// ---- Kernel function attributes -----------------------------------------------------------------
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func) {
    return hipFuncGetAttributes(attr, func);
}
template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, T* func) {
    return hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}
inline cudaError_t cudaFuncSetAttribute(const void* func, cudaFuncAttribute attr, int value) {
    return hipFuncSetAttribute(func, attr, value);
}
template <typename T>
inline cudaError_t cudaFuncSetAttribute(T* func, cudaFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}
template <typename T>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, T* func, int blockSize,
                                                                 size_t dynamicSMemSize) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, reinterpret_cast<const void*>(func), blockSize,
                                                        dynamicSMemSize);
}
using cudaHostFn_t = hipHostFn_t;
inline cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
    return hipLaunchHostFunc(stream, fn, userData);
}

#if defined(__HIPCC__)
// ---- Device FP16 / BF16 / FP8 & cache-streaming load aliases ------------------------------------
using __nv_bfloat16       = __hip_bfloat16;
using __nv_bfloat162      = __hip_bfloat162;
using __nv_fp8_e4m3       = __hip_fp8_e4m3;
using __nv_fp8x2_e4m3     = __hip_fp8x2_e4m3;
using __nv_fp8x4_e4m3     = __hip_fp8x4_e4m3;
using __nv_fp8_storage_t   = __hip_fp8_storage_t;
using __nv_fp8x2_storage_t = __hip_fp8x2_storage_t;
using __nv_fp8x4_storage_t = __hip_fp8x4_storage_t;

inline constexpr __hip_fp8_interpretation_t __NV_E4M3      = __HIP_E4M3;
inline constexpr __hip_saturation_t         __NV_SATFINITE = __HIP_SATFINITE;

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __hip_saturation_t sat,
                                                                             __hip_fp8_interpretation_t interp) {
    return __hip_cvt_float_to_fp8(x, sat, interp);
}
__host__ __device__ __forceinline__ __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(float2 x, __hip_saturation_t sat,
                                                                                  __hip_fp8_interpretation_t interp) {
    return __hip_cvt_float2_to_fp8x2(x, sat, interp);
}
__host__ __device__ __forceinline__ __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t x,
                                                                       __hip_fp8_interpretation_t interp) {
    return __hip_cvt_fp8_to_halfraw(x, interp);
}
__host__ __device__ __forceinline__ __half2_raw __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t x,
                                                                           __hip_fp8_interpretation_t interp) {
    return __hip_cvt_fp8x2_to_halfraw2(x, interp);
}


template <typename T>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}
template <typename T>
__device__ __forceinline__ T __ldcg(const T* ptr) {
    return *ptr;
}

__device__ __forceinline__ int __vsubss4(int a, int b) {
    uint32_t out = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int sa = static_cast<int>(static_cast<int8_t>((static_cast<uint32_t>(a) >> (i * 8)) & 0xFFu));
        int sb = static_cast<int>(static_cast<int8_t>((static_cast<uint32_t>(b) >> (i * 8)) & 0xFFu));
        int d = sa - sb;
        if (d > 127) d = 127;
        else if (d < -128) d = -128;
        out |= (static_cast<uint32_t>(static_cast<uint8_t>(d)) << (i * 8));
    }
    return static_cast<int>(out);
}

__device__ __host__ inline __nv_bfloat16 __float2bfloat16_rn(float a) {
    return __float2bfloat16(a);
}

__device__ __host__ inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b));
}

__device__ __forceinline__ void __trap() {
    __builtin_trap();
}

__device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    unsigned int r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (((a >> (i * 8)) & 0xffu) != ((b >> (i * 8)) & 0xffu)) r |= (0xffu << (i * 8));
    }
    return r;
}

__device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {
    unsigned int r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int d = (((a >> (i * 8)) & 0xffu) - ((b >> (i * 8)) & 0xffu)) & 0xffu;
        r |= (d << (i * 8));
    }
    return r;
}

// ROCm HIP's *_sync warp primitives require a 64-bit mask (uint64_t), whereas CUDA code passes 32-bit 0xFFFFFFFFu.
// Promote any integer mask to uint64_t so all Wave32 kernels work unchanged.
namespace basalt_hip_warp {
// Krater (gfx11/gfx12): HIP sends every shuffle through the LDS unit (ds_bpermute_b32). A xor shuffle whose distance
// is known at compile time is a DPP move inside the ALU: row_xmask within 16 lanes, permlanex16 across them.
#if (defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12)) && !defined(BASALT_HIP_BPERMUTE)
__device__ __forceinline__ uint32_t kr_xor_dpp(uint32_t v, int m) {
    switch (m) {
#define KR_X(M) case M: return __builtin_amdgcn_update_dpp(0u, v, 0x160 + M, 0xf, 0xf, true);
        KR_X(1) KR_X(2) KR_X(3) KR_X(4) KR_X(5) KR_X(6) KR_X(7) KR_X(8)
        KR_X(9) KR_X(10) KR_X(11) KR_X(12) KR_X(13) KR_X(14) KR_X(15)
#undef KR_X
        case 16: return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, false, true);
        default: return v;
    }
}
#endif
template <typename T>
__device__ __forceinline__ T shfl_sync(uint64_t mask, T var, int srcLane, int width = 32) {
    return ::__shfl_sync(mask, var, srcLane, width);
}
template <typename T>
__device__ __forceinline__ T shfl_down_sync(uint64_t mask, T var, unsigned int delta, int width = 32) {
    return ::__shfl_down_sync(mask, var, delta, width);
}
template <typename T>
__device__ __forceinline__ T shfl_up_sync(uint64_t mask, T var, unsigned int delta, int width = 32) {
    return ::__shfl_up_sync(mask, var, delta, width);
}
template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint64_t mask, T var, int laneMask, int width = 32) {
#if (defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12)) && !defined(BASALT_HIP_BPERMUTE)
    if constexpr (sizeof(T) == 4 && __is_trivially_copyable(T)) {
        if (__builtin_constant_p(laneMask) && laneMask >= 0 && laneMask <= 16 && width == 32 &&
            (mask & 0xffffffffull) == 0xffffffffull) {
            return __builtin_bit_cast(T, kr_xor_dpp(__builtin_bit_cast(uint32_t, var), laneMask));
        }
    }
#endif
    return ::__shfl_xor_sync(mask, var, laneMask, width);
}
__device__ __forceinline__ uint64_t ballot_sync(uint64_t mask, int predicate) {
    return ::__ballot_sync(mask, predicate);
}
__device__ __forceinline__ int any_sync(uint64_t mask, int predicate) {
    return ::__any_sync(mask, predicate);
}
__device__ __forceinline__ int all_sync(uint64_t mask, int predicate) {
    return ::__all_sync(mask, predicate);
}
template <typename T>
__device__ __forceinline__ uint64_t match_any_sync(uint64_t mask, T value) {
    return ::__match_any_sync(mask, value);
}
template <typename T>
__device__ __forceinline__ T reduce_add_sync(uint64_t mask, T value) {
    (void) mask;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        value += ::__shfl_xor(value, off, 32);
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_max_sync(uint64_t mask, T value) {
    (void) mask;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const T other = ::__shfl_xor(value, off, 32);
        value = other > value ? other : value;
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_min_sync(uint64_t mask, T value) {
    (void) mask;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const T other = ::__shfl_xor(value, off, 32);
        value = other < value ? other : value;
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_and_sync(uint64_t mask, T value) {
    (void) mask;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        value &= ::__shfl_xor(value, off, 32);
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_or_sync(uint64_t mask, T value) {
    (void) mask;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        value |= ::__shfl_xor(value, off, 32);
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_xor_sync(uint64_t mask, T value) {
    (void) mask;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        value ^= ::__shfl_xor(value, off, 32);
    }
    return value;
}
__device__ __forceinline__ void syncwarp(uint64_t = 0xFFFFFFFFull) {
    __builtin_amdgcn_wave_barrier();
}
// ROCm's __byte_perm lowers a runtime selector to a local byte[8] array promoted to 16 KiB LDS
// (ds_store_b64 + 8x ds_load_u8 per call). Expand the 4x3-bit PTX prmt selector into v_perm_b32's
// 4x8-bit byte selector so both constant and dynamic selectors emit native v_perm_b32 with 0 LDS.
__device__ __forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint32_t sel = (s & 0x0007u)
                       | ((s & 0x0070u) << 4)
                       | ((s & 0x0700u) << 8)
                       | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}
}  // namespace basalt_hip_warp

#undef __byte_perm
#define __byte_perm(x, y, s)        basalt_hip_warp::byte_perm(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(s))

#define __shfl_sync(mask, ...)      basalt_hip_warp::shfl_sync(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_down_sync(mask, ...) basalt_hip_warp::shfl_down_sync(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_up_sync(mask, ...)   basalt_hip_warp::shfl_up_sync(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_xor_sync(mask, ...)  basalt_hip_warp::shfl_xor_sync(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __ballot_sync(mask, pred)   basalt_hip_warp::ballot_sync(static_cast<uint64_t>(mask), (pred))
#define __any_sync(mask, pred)      basalt_hip_warp::any_sync(static_cast<uint64_t>(mask), (pred))
#define __all_sync(mask, pred)      basalt_hip_warp::all_sync(static_cast<uint64_t>(mask), (pred))
#define __match_any_sync(mask, val) basalt_hip_warp::match_any_sync(static_cast<uint64_t>(mask), (val))
#define __reduce_add_sync(mask, v)  basalt_hip_warp::reduce_add_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_max_sync(mask, v)  basalt_hip_warp::reduce_max_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_min_sync(mask, v)  basalt_hip_warp::reduce_min_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_and_sync(mask, v)  basalt_hip_warp::reduce_and_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_or_sync(mask, v)   basalt_hip_warp::reduce_or_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_xor_sync(mask, v)  basalt_hip_warp::reduce_xor_sync(static_cast<uint64_t>(mask), (v))
#define __syncwarp(...)             basalt_hip_warp::syncwarp(__VA_ARGS__)

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
#ifndef BASALT_HIP_GFX103
#define BASALT_HIP_GFX103 1
#endif
namespace basalt_hip_gfx103 {
using v2f16   = _Float16 __attribute__((ext_vector_type(2)));
using v4i32   = int __attribute__((ext_vector_type(4)));
using v8i32   = int __attribute__((ext_vector_type(8)));
using v8f32   = float __attribute__((ext_vector_type(8)));
using v16f16  = _Float16 __attribute__((ext_vector_type(16)));
using v16bf16 = __bf16 __attribute__((ext_vector_type(16)));

// Wave32 16x16x16 WMMA emulators for RDNA 2 (gfx103x) matching gfx11 fragment & accumulator layout:
// - Input A: lane l holds row (l & 15), k = 0..15 (replicated across both 16-lane halves).
// - Input B: lane l holds col (l & 15), k = 0..15 (replicated across both 16-lane halves).
// - Output C/D: lane l holds col (l & 15), element i in 0..7 holds row = 2*i + (l >> 4).
template <typename VecA, typename VecB>
__device__ __forceinline__ v8f32 wmma_f32_16x16x16_f16_w32(VecA a, VecB b, v8f32 c) {
    static_assert(sizeof(VecA) == 32 && sizeof(VecB) == 32);
    const int half = static_cast<int>(__lane_id()) >> 4;
    uint32_t a32[8];
    v2f16 b2[8];
    __builtin_memcpy(a32, &a, 32);
    __builtin_memcpy(b2, &b, 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int src = 2 * i + half;
        float acc = c[i];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t ap = __shfl(a32[p], src, 32);
            v2f16 a2;
            __builtin_memcpy(&a2, &ap, 4);
            acc = __builtin_amdgcn_fdot2(a2, b2[p], acc, false);
        }
        c[i] = acc;
    }
    return c;
}

template <typename VecA, typename VecB>
__device__ __forceinline__ v8f32 wmma_f32_16x16x16_bf16_w32(VecA a, VecB b, v8f32 c) {
    static_assert(sizeof(VecA) == 32 && sizeof(VecB) == 32);
    const int half = static_cast<int>(__lane_id()) >> 4;
    uint32_t a32[8], b32[8];
    __builtin_memcpy(a32, &a, 32);
    __builtin_memcpy(b32, &b, 32);
    float bf[16];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        bf[2 * p]     = __uint_as_float(b32[p] << 16);
        bf[2 * p + 1] = __uint_as_float(b32[p] & 0xffff0000u);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int src = 2 * i + half;
        float acc = c[i];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t ap = __shfl(a32[p], src, 32);
            acc = fmaf(__uint_as_float(ap << 16), bf[2 * p], acc);
            acc = fmaf(__uint_as_float(ap & 0xffff0000u), bf[2 * p + 1], acc);
        }
        c[i] = acc;
    }
    return c;
}

template <typename VecA, typename VecB>
__device__ __forceinline__ v8i32 wmma_i32_16x16x16_iu8_w32(bool sign_a, VecA a_in, bool sign_b, VecB b_in, v8i32 c) {
    static_assert(sizeof(VecA) == 16 && sizeof(VecB) == 16);
    v4i32 a, b;
    __builtin_memcpy(&a, &a_in, 16);
    __builtin_memcpy(&b, &b_in, 16);
    const int half = static_cast<int>(__lane_id()) >> 4;
    if (sign_a && sign_b) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src = 2 * i + half;
            int acc = c[i];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ap = __shfl(a[p], src, 32);
                acc = __builtin_amdgcn_sdot4(ap, b[p], acc, false);
            }
            c[i] = acc;
        }
    } else if (!sign_a && !sign_b) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src = 2 * i + half;
            unsigned acc = static_cast<unsigned>(c[i]);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const unsigned ap = static_cast<unsigned>(__shfl(a[p], src, 32));
                acc = __builtin_amdgcn_udot4(ap, static_cast<unsigned>(b[p]), acc, false);
            }
            c[i] = static_cast<int>(acc);
        }
    } else if (!sign_a && sign_b) {
        int b_sum = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) b_sum = __builtin_amdgcn_sdot4(0x01010101, b[p], b_sum, false);
        b_sum <<= 7;
        int ax[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) ax[p] = static_cast<int>(static_cast<unsigned>(a[p]) ^ 0x80808080u);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src = 2 * i + half;
            int acc = c[i] + b_sum;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ap = __shfl(ax[p], src, 32);
                acc = __builtin_amdgcn_sdot4(ap, b[p], acc, false);
            }
            c[i] = acc;
        }
    } else {
        int a_sum = 0;
        int bx[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            a_sum = __builtin_amdgcn_sdot4(0x01010101, a[p], a_sum, false);
            bx[p] = static_cast<int>(static_cast<unsigned>(b[p]) ^ 0x80808080u);
        }
        a_sum <<= 7;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src = 2 * i + half;
            int acc = c[i] + __shfl(a_sum, src, 32);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ap = __shfl(a[p], src, 32);
                acc = __builtin_amdgcn_sdot4(ap, bx[p], acc, false);
            }
            c[i] = acc;
        }
    }
    return c;
}
}  // namespace basalt_hip_gfx103

#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c) \
    basalt_hip_gfx103::wmma_f32_16x16x16_f16_w32((a), (b), (c))
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c) \
    basalt_hip_gfx103::wmma_f32_16x16x16_bf16_w32((a), (b), (c))
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(sa, a, sb, b, c, clamp) \
    basalt_hip_gfx103::wmma_i32_16x16x16_iu8_w32((sa), (a), (sb), (b), (c))
#endif

__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(BASALT_HIP_GFX103)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
}
__device__ __forceinline__ uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
#if defined(BASALT_HIP_GFX103)
    return __builtin_amdgcn_udot4(a, b, c, false);
#else
    return static_cast<uint32_t>(__builtin_amdgcn_sudot4(false, static_cast<int>(a), false, static_cast<int>(b), static_cast<int>(c), false));
#endif
}
__device__ __forceinline__ __half2 __hmax2(__half2 a, __half2 b) {
    return __halves2half2(__hmax(__low2half(a), __low2half(b)), __hmax(__high2half(a), __high2half(b)));
}
__device__ __forceinline__ __half2 __hmin2(__half2 a, __half2 b) {
    return __halves2half2(__hmin(__low2half(a), __low2half(b)), __hmin(__high2half(a), __high2half(b)));
}
__device__ __forceinline__ void __nanosleep(unsigned int ns) {
    (void) ns;
    __builtin_amdgcn_s_sleep(1);
}
template <typename T>
__device__ __forceinline__ T __ldcv(const T* ptr) {
    return *ptr;
}
template <typename T>
__device__ __forceinline__ void __stcs(T* ptr, T val) {
    *ptr = val;
}
__device__ __forceinline__ float __fmaf_ru(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ float __fsub_rd(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float __fadd_ru(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ double __dmul_ru(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double __dadd_ru(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double __dsqrt_ru(double a) { return __dsqrt_rn(a); }
__device__ __forceinline__ int __vadd4(int a, int b) {
    const unsigned int ua = static_cast<unsigned int>(a);
    const unsigned int ub = static_cast<unsigned int>(b);
    const unsigned int b0 = ((ua & 0xFFu) + (ub & 0xFFu)) & 0xFFu;
    const unsigned int b1 = (((ua >> 8) & 0xFFu) + ((ub >> 8) & 0xFFu)) & 0xFFu;
    const unsigned int b2 = (((ua >> 16) & 0xFFu) + ((ub >> 16) & 0xFFu)) & 0xFFu;
    const unsigned int b3 = (((ua >> 24) & 0xFFu) + ((ub >> 24) & 0xFFu)) & 0xFFu;
    return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}
__device__ __forceinline__ unsigned int __vabs4(unsigned int a) {
    auto abs8 = [](unsigned int x) -> unsigned int {
        const int s = static_cast<int>(static_cast<signed char>(x & 0xFFu));
        return static_cast<unsigned int>(s < 0 ? -s : s) & 0xFFu;
    };
    return abs8(a) | (abs8(a >> 8) << 8) | (abs8(a >> 16) << 16) | (abs8(a >> 24) << 24);
}
__device__ __forceinline__ int __vabs4(int a) {
    return static_cast<int>(__vabs4(static_cast<unsigned int>(a)));
}
#endif  // __HIPCC__

#ifndef cudaLaunchKernel
#define cudaLaunchKernel hipLaunchKernel
#endif
#ifndef cudaLaunchCooperativeKernel
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#endif
#ifndef cudaLaunchConfig_t
#define cudaLaunchConfig_t hipLaunchConfig_t
#endif
#ifndef cudaLaunchAttribute
#define cudaLaunchAttribute hipLaunchAttribute
#endif
#ifndef cudaLaunchAttributeCooperative
#define cudaLaunchAttributeCooperative hipLaunchAttributeCooperative
#endif
#ifndef cudaLaunchAttributeClusterDimension
#define cudaLaunchAttributeClusterDimension hipLaunchAttributeClusterDimension
#endif
#ifndef cudaLaunchKernelEx
#define cudaLaunchKernelEx hipLaunchKernelEx
#endif
#ifndef cudaThreadExchangeStreamCaptureMode
#define cudaThreadExchangeStreamCaptureMode hipThreadExchangeStreamCaptureMode
#endif
#ifndef cudaMemset2DAsync
#define cudaMemset2DAsync hipMemset2DAsync
#endif
#ifndef cudaMemcpyPeer
#define cudaMemcpyPeer hipMemcpyPeer
#endif
#ifndef cudaGraphInstantiateFlagUseNodePriority
#define cudaGraphInstantiateFlagUseNodePriority hipGraphInstantiateFlagUseNodePriority
#endif
#ifndef cudaGraphInstantiateWithFlags
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#endif
#ifndef cudaGraphUpload
#define cudaGraphUpload hipGraphUpload
#endif
#ifndef cudaGraphCreate
#define cudaGraphCreate hipGraphCreate
#endif
#ifndef cudaGraphAddChildGraphNode
#define cudaGraphAddChildGraphNode hipGraphAddChildGraphNode
#endif
#ifndef cudaDevAttrAsyncEngineCount
#define cudaDevAttrAsyncEngineCount hipDeviceAttributeConcurrentKernels
#endif
#ifndef cudaDevAttrConcurrentKernels
#define cudaDevAttrConcurrentKernels hipDeviceAttributeConcurrentKernels
#endif
#ifndef cudaDeviceScheduleSpin
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin
#endif
#ifndef cudaDeviceMapHost
#define cudaDeviceMapHost hipDeviceMapHost
#endif
#ifndef cudaStreamLegacy
#define cudaStreamLegacy hipStreamLegacy
#endif
#ifndef cudaLimitStackSize
#define cudaLimitStackSize hipLimitStackSize
#endif
#ifndef cudaDeviceSetLimit
#define cudaDeviceSetLimit hipDeviceSetLimit
#endif
#ifndef cudaEventRecordDefault
#define cudaEventRecordDefault hipEventRecordDefault
#endif
#ifndef cudaDevAttrMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#endif
#ifndef cudaDevAttrReservedSharedMemoryPerBlock
#define cudaDevAttrReservedSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#endif
#ifndef cudaMemcpyToSymbol
#define cudaMemcpyToSymbol hipMemcpyToSymbol
#endif

#endif  // BASALT_BACKEND_HIP
#endif  // BASALT_GPU_RUNTIME_HPP

// ---- Optional cuBLASLt -> hipBLASLt mapping (outside main guard so late #define BASALT_GPU_INCLUDE_BLAS works) ----
#if defined(BASALT_BACKEND_HIP) && defined(BASALT_GPU_INCLUDE_BLAS) && !defined(BASALT_GPU_RUNTIME_BLAS_HPP)
#define BASALT_GPU_RUNTIME_BLAS_HPP
#include <hipblaslt/hipblaslt.h>
using cublasStatus_t               = hipblasStatus_t;
using cublasLtHandle_t             = hipblasLtHandle_t;
using cublasLtMatmulDesc_t         = hipblasLtMatmulDesc_t;
using cublasLtMatrixLayout_t       = hipblasLtMatrixLayout_t;
using cublasLtMatmulPreference_t   = hipblasLtMatmulPreference_t;
using cublasLtMatmulHeuristicResult_t = hipblasLtMatmulHeuristicResult_t;
using cublasOperation_t            = hipblasOperation_t;
using cublasComputeType_t          = hipblasComputeType_t;
using cudaDataType_t               = hipDataType;

inline constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = HIPBLAS_STATUS_SUCCESS;
inline constexpr cublasOperation_t CUBLAS_OP_N        = HIPBLAS_OP_N;
inline constexpr cublasOperation_t CUBLAS_OP_T        = HIPBLAS_OP_T;
inline constexpr cublasComputeType_t CUBLAS_COMPUTE_32F = HIPBLAS_COMPUTE_32F;
inline constexpr cudaDataType_t CUDA_R_16F            = HIP_R_16F;
inline constexpr cudaDataType_t CUDA_R_16BF           = HIP_R_16BF;
inline constexpr cudaDataType_t CUDA_R_32F            = HIP_R_32F;
inline constexpr cudaDataType_t CUDA_R_8F_E4M3        = HIP_R_8F_E4M3;

inline constexpr hipblasLtMatmulDescAttributes_t CUBLASLT_MATMUL_DESC_TRANSA = HIPBLASLT_MATMUL_DESC_TRANSA;
inline constexpr hipblasLtMatmulDescAttributes_t CUBLASLT_MATMUL_DESC_TRANSB = HIPBLASLT_MATMUL_DESC_TRANSB;
inline constexpr hipblasLtMatmulPreferenceAttributes_t CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES =
    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES;

inline cublasStatus_t cublasLtCreate(cublasLtHandle_t* h)  { return hipblasLtCreate(h); }
inline cublasStatus_t cublasLtDestroy(cublasLtHandle_t h)  { return hipblasLtDestroy(h); }
#define cublasLtMatmulDescCreate          hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy         hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute    hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayoutCreate        hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy       hipblasLtMatrixLayoutDestroy
#define cublasLtMatmulPreferenceCreate    hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy   hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic    hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul                    hipblasLtMatmul
#endif  // BASALT_GPU_RUNTIME_BLAS_HPP
