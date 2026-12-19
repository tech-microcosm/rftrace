#pragma once

#include <cstdint>

namespace rftrace_cuda {

// 32-byte linear BVH node (two float4-friendly halves), AoS for coalesced loads.
// Leaf disambiguation by sign of `left`: internal nodes have left >= 0; leaves encode
// first_tri = -left - 1.
struct alignas(32) BVHNode {
    float bmin_x, bmin_y, bmin_z;
    int32_t left;            // >= 0: left child index; < 0: leaf, first_tri = -left - 1
    float bmax_x, bmax_y, bmax_z;
    int32_t count_or_right;  // internal: right child index; leaf: triangle count (>= 1)
};

// Device-resident scene passed to traversal kernels.
struct DeviceScene {
    BVHNode* nodes;
    uint32_t node_count;
    uint32_t root;        // root node index (0 for LBVH; Embree export root index)
    float3* vertices;     // num_vertices
    uint3* indices;       // num_triangles
    int32_t* geom_ids;    // num_triangles
    int32_t* leaf_prims;  // per-leaf triangle-index lists (leaf reads leaf_prims[off..off+count))
    uint32_t num_triangles;
};

// Launch parameters uploaded once per traversal sub-batch.
struct LaunchParams {
    DeviceScene scene;
    const float* origins;     // (R,3)
    const float* directions;  // (R,3)
    const float* tmin;        // (R,)
    const float* tmax;        // (R,)
    float* out_t;             // (R,)
    int32_t* out_prim;        // (R,)
    int32_t* out_geom;        // (R,)
    float* out_u;             // (R,)
    float* out_v;             // (R,)
    uint8_t* out_hit;         // (R,)
    uint32_t num_rays;
};

struct WorkItem {
    uint32_t ray;
    uint32_t node;
};

// GPU-side grid barrier for persistent wavefront kernels.
struct Barrier {
    unsigned int count;
    unsigned int generation;
};

constexpr int kMaxStackDepth = 64;
constexpr float kParallelRelTol = 1e-6f;

}  // namespace rftrace_cuda