// OptiX runtime probe: loads the driver's OptiX implementation through the official stubs,
// creates a device context, builds a one-triangle GAS, and cleans up. No device programs.
// Build (VS developer environment, CUDA toolkit installed):
//   cl /nologo /EHsc /O1 /I<optix>/include /I%CUDA_PATH%/include optix_probe.cpp
//      /link /LIBPATH:%CUDA_PATH%/lib/x64 cudart.lib cfgmgr32.lib advapi32.lib
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <cstdio>

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err_ = (call);                                                        \
        if (err_ != cudaSuccess) {                                                        \
            std::printf("optix.error=%s -> %s\n", #call, cudaGetErrorString(err_));       \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

#define OPTIX_CHECK(call)                                                                 \
    do {                                                                                  \
        OptixResult res_ = (call);                                                        \
        if (res_ != OPTIX_SUCCESS) {                                                      \
            std::printf("optix.error=%s -> %d (%s)\n", #call, static_cast<int>(res_),     \
                        optixGetErrorName(res_));                                         \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

static void log_cb(unsigned int level, const char* tag, const char* msg, void*) {
    if (level <= 2) std::printf("optix.log=[%u][%s] %s\n", level, tag, msg);
}

int main() {
    std::printf("optix.header_version=%d\noptix.abi_version=%d\n", OPTIX_VERSION, OPTIX_ABI_VERSION);
    CUDA_CHECK(cudaFree(nullptr));  // create the primary CUDA context
    const OptixResult init = optixInit();
    std::printf("optix.init=%s\n", init == OPTIX_SUCCESS ? "ok" : optixGetErrorName(init));
    if (init != OPTIX_SUCCESS) return 1;

    OptixDeviceContextOptions ctx_opts = {};
    ctx_opts.logCallbackFunction = log_cb;
    ctx_opts.logCallbackLevel = 2;
    OptixDeviceContext ctx = nullptr;
    OPTIX_CHECK(optixDeviceContextCreate(nullptr, &ctx_opts, &ctx));  // nullptr: current CUcontext
    unsigned int rtcore = 0;
    OPTIX_CHECK(optixDeviceContextGetProperty(ctx, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION, &rtcore,
                                              sizeof rtcore));
    std::printf("optix.rtcore_version=%u\n", rtcore);

    const float verts[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    CUdeviceptr d_verts = 0;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_verts), sizeof verts));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_verts), verts, sizeof verts, cudaMemcpyHostToDevice));

    const unsigned int flags[1] = {OPTIX_GEOMETRY_FLAG_NONE};
    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
    input.triangleArray.numVertices = 3;
    input.triangleArray.vertexBuffers = &d_verts;
    input.triangleArray.flags = flags;
    input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions build_opts = {};
    build_opts.buildFlags = OPTIX_BUILD_FLAG_NONE;
    build_opts.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(ctx, &build_opts, &input, 1, &sizes));

    CUdeviceptr d_temp = 0, d_out = 0;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_temp), sizes.tempSizeInBytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), sizes.outputSizeInBytes));
    OptixTraversableHandle gas = 0;
    OPTIX_CHECK(optixAccelBuild(ctx, nullptr, &build_opts, &input, 1, d_temp, sizes.tempSizeInBytes, d_out,
                                sizes.outputSizeInBytes, &gas, nullptr, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("optix.gas_output_bytes=%zu\noptix.gas_temp_bytes=%zu\noptix.gas_handle_nonzero=%s\n",
                sizes.outputSizeInBytes, sizes.tempSizeInBytes, gas != 0 ? "true" : "false");

    CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_out)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_temp)));
    CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_verts)));
    OPTIX_CHECK(optixDeviceContextDestroy(ctx));
    std::printf("optix.result=%s\n", gas != 0 ? "ok" : "FAILED");
    return gas != 0 ? 0 : 1;
}
