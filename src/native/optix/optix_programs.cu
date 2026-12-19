#include <optix.h>
#include <optix_device.h>

#include "optix/params.hpp"

extern "C" {
__constant__ rftrace_optix::LaunchParams params;
}

#if defined(RFTRACE_OPTIX_CLOSEST)

extern "C" __global__ void __raygen__closest() {
    const unsigned int idx = optixGetLaunchIndex().x;
    if (idx >= params.num_rays) return;

    const unsigned int p = idx * 3u;
    const float3 origin = make_float3(params.origins[p], params.origins[p + 1u], params.origins[p + 2u]);
    const float3 dir =
        make_float3(params.directions[p], params.directions[p + 1u], params.directions[p + 2u]);
    const float tmin = params.tmin[idx];
    const float tmax = params.tmax[idx];

    // Pre-initialize payload to miss sentinel values so __miss__closest needs no writes.
    unsigned int p0 = 0x7f800000u;  // +inf
    unsigned int p1 = 0xffffffffu;  // -1 (prim_id)
    unsigned int p2 = 0xffffffffu;  // -1 (geom_id)
    unsigned int p3 = 0x7fc00000u;  // qNaN (u)
    unsigned int p4 = 0x7fc00000u;  // qNaN (v)

    optixTrace(
        params.traversable,
        origin,
        dir,
        tmin,
        tmax,
        0.0f,
        OptixVisibilityMask(0xFFu),
        OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        0u,  // SBT offset
        1u,  // SBT stride
        0u,  // miss SBT index
        p0, p1, p2, p3, p4);

    params.out_t[idx] = __uint_as_float(p0);
    params.out_prim_id[idx] = static_cast<int32_t>(p1);
    params.out_geom_id[idx] = static_cast<int32_t>(p2);
    params.out_u[idx] = __uint_as_float(p3);
    params.out_v[idx] = __uint_as_float(p4);
}

extern "C" __global__ void __closesthit__closest() {
    const unsigned int prim = optixGetPrimitiveIndex();
    const float2 uv = optixGetTriangleBarycentrics();
    const float t = optixGetRayTmax();
    const int32_t gid = params.geom_ids[prim];

    optixSetPayload_0(__float_as_uint(t));
    optixSetPayload_1(prim);
    optixSetPayload_2(static_cast<unsigned int>(gid));
    optixSetPayload_3(__float_as_uint(uv.x));
    optixSetPayload_4(__float_as_uint(uv.y));
}

extern "C" __global__ void __miss__closest() {
    // Miss sentinels already initialized in raygen payload.
}

#elif defined(RFTRACE_OPTIX_ANY)

extern "C" __global__ void __raygen__any() {
    const unsigned int idx = optixGetLaunchIndex().x;
    if (idx >= params.num_rays) return;

    const unsigned int p = idx * 3u;
    const float3 origin = make_float3(params.origins[p], params.origins[p + 1u], params.origins[p + 2u]);
    const float3 dir =
        make_float3(params.directions[p], params.directions[p + 1u], params.directions[p + 2u]);

    // Initialize hit = 1; terminate on first hit without invoking CH/AH; __miss__any clears to 0.
    unsigned int hit = 1u;
    optixTrace(
        params.traversable,
        origin,
        dir,
        params.tmin[idx],
        params.tmax[idx],
        0.0f,
        OptixVisibilityMask(0xFFu),
        OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
            OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
        0u,  // SBT offset
        1u,  // SBT stride
        0u,  // miss SBT index
        hit);

    params.out_hit[idx] = static_cast<uint8_t>(hit);
}

extern "C" __global__ void __miss__any() {
    optixSetPayload_0(0u);
}

#else
#error "Define RFTRACE_OPTIX_CLOSEST or RFTRACE_OPTIX_ANY when compiling optix_programs.cu"
#endif
