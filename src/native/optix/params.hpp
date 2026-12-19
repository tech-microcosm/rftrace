#pragma once

#include <optix_types.h>
#include <cstdint>

namespace rftrace_optix {

// Device-visible launch parameters uploaded once per sub-batch launch.
struct LaunchParams {
    OptixTraversableHandle traversable;

    // FP32 SoA ray buffers (device pointers, length = num_rays).
    const float* origins;     // (num_rays * 3)
    const float* directions;  // (num_rays * 3)
    const float* tmin;        // (num_rays)
    const float* tmax;        // (num_rays)

    // Closest-hit outputs (device pointers, length = num_rays).
    float* out_t;             // +inf on miss
    int32_t* out_prim_id;     // -1 on miss
    int32_t* out_geom_id;     // -1 on miss
    float* out_u;             // qNaN on miss
    float* out_v;             // qNaN on miss

    // Per-triangle geometry ID lookup table (device pointer, length = num_triangles).
    const int32_t* geom_ids;

    // Any-hit output (device pointer, length = num_rays, values 0 or 1).
    uint8_t* out_hit;

    unsigned int num_rays;
};

}  // namespace rftrace_optix
