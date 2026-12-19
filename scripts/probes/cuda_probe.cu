// CUDA toolchain/runtime probe: device properties, memory, and a trivial kernel round trip.
// Build: nvcc -arch=sm_89 -o cuda_probe cuda_probe.cu
#include <cstdio>
#include <cuda_runtime.h>

#define CHECK(call)                                                                    \
    do {                                                                               \
        cudaError_t err_ = (call);                                                     \
        if (err_ != cudaSuccess) {                                                     \
            std::printf("error: %s -> %s\n", #call, cudaGetErrorString(err_));         \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

__global__ void fill(float* a) { a[threadIdx.x] = threadIdx.x * 2.0f; }

int main() {
    int count = 0, driver = 0, runtime = 0;
    CHECK(cudaGetDeviceCount(&count));
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    std::printf("cuda.device_count=%d\ncuda.driver_api=%d\ncuda.runtime=%d\n", count, driver, runtime);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p;
        CHECK(cudaGetDeviceProperties(&p, i));
        std::printf("cuda.device[%d].name=%s\ncuda.device[%d].cc=%d.%d\ncuda.device[%d].sm_count=%d\n"
                    "cuda.device[%d].global_mem_mib=%.0f\ncuda.device[%d].l2_kib=%d\n",
                    i, p.name, i, p.major, p.minor, i, p.multiProcessorCount, i,
                    p.totalGlobalMem / 1048576.0, i, p.l2CacheSize / 1024);
    }
    size_t free_b = 0, total_b = 0;
    CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("cuda.mem_free_mib=%.0f\n", free_b / 1048576.0);

    float* d = nullptr;
    float h[32] = {};
    CHECK(cudaMalloc(&d, sizeof h));
    fill<<<1, 32>>>(d);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d));
    std::printf("cuda.kernel_roundtrip=%s\n", h[31] == 62.0f ? "ok" : "MISMATCH");
    return h[31] == 62.0f ? 0 : 1;
}
