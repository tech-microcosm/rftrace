#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cstdint>

#include "cuda/device/bvh.h"

namespace rfc = rftrace_cuda;

// IEEE bit patterns (avoid literal arithmetic on inf/nan under /fp:precise).
__device__ __forceinline__ float rfc_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float rfc_nan() { return __int_as_float(0x7fc00000); }

__device__ __forceinline__ float3 rfc_sub(const float3 a, const float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float3 rfc_cross(const float3 a, const float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float rfc_dot(const float3 a, const float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Ray vs node AABB (closed slab, boundary-inclusive for axis-parallel rays).
__device__ __forceinline__ bool rfc_aabb_hit(const float3 o, const float3 d, float tnear, float tfar,
                                             const rfc::BVHNode n, float& t0, float& t1) {
    t0 = tnear;
    t1 = tfar;
    const float bmin[3] = {n.bmin_x, n.bmin_y, n.bmin_z};
    const float bmax[3] = {n.bmax_x, n.bmax_y, n.bmax_z};
    const float* oo = &o.x;
    const float* dd = &d.x;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        const float da = dd[a];
        if (da == 0.0f) {
            if (oo[a] < bmin[a] || oo[a] > bmax[a]) return false;
            continue;
        }
        const float inv = 1.0f / da;
        float ta = (bmin[a] - oo[a]) * inv;
        float tb = (bmax[a] - oo[a]) * inv;
        if (ta > tb) {
            const float t = ta;
            ta = tb;
            tb = t;
        }
        t0 = fmaxf(t0, ta);
        t1 = fminf(t1, tb);
        if (t0 > t1) return false;
    }
    return true;
}

// Two-sided Möller-Trumbore; u along e1=v1-v0, v along e2=v2-v0 (matches FP64 reference).
__device__ __forceinline__ bool rfc_tri_hit(const float3 o, const float3 d, float tnear, float tfar,
                                            const float3 v0, const float3 v1, const float3 v2,
                                            float& t, float& u, float& v) {
    const float3 e1 = rfc_sub(v1, v0);
    const float3 e2 = rfc_sub(v2, v0);
    const float3 p = rfc_cross(d, e2);
    const float det = rfc_dot(e1, p);
    const float len = sqrtf(rfc_dot(e1, e1)) * sqrtf(rfc_dot(e2, e2));
    if (fabsf(det) <= rfc::kParallelRelTol * len) return false;
    const float inv = 1.0f / det;
    const float3 s = rfc_sub(o, v0);
    const float uu = rfc_dot(s, p) * inv;
    if (uu < 0.0f || uu > 1.0f) return false;
    const float3 q = rfc_cross(s, e1);
    const float vv = rfc_dot(d, q) * inv;
    if (vv < 0.0f || uu + vv > 1.0f) return false;
    const float tt = rfc_dot(e2, q) * inv;
    if (tt < tnear || tt > tfar) return false;
    t = tt;
    u = uu;
    v = vv;
    return true;
}

__device__ __forceinline__ void rfc_test_leaf(const rfc::LaunchParams& p, const int32_t first,
                                              const int32_t count, const float3 o, const float3 d,
                                              float tnear, float& best, int32_t& prim, float& hu,
                                              float& hv) {
    for (int32_t s = first; s < first + count; ++s) {
        const int32_t t = p.scene.leaf_prims[s];
        const uint3 idx = p.scene.indices[t];
        float tt, uu, vv;
        if (rfc_tri_hit(o, d, tnear, best, p.scene.vertices[idx.x], p.scene.vertices[idx.y],
                        p.scene.vertices[idx.z], tt, uu, vv)) {
            best = tt;
            prim = t;
            hu = uu;
            hv = vv;
        }
    }
}

__device__ __forceinline__ void rfc_write_miss(rfc::LaunchParams& p, uint32_t ray) {
    p.out_t[ray] = rfc_inf();
    p.out_prim[ray] = -1;
    p.out_geom[ray] = -1;
    p.out_u[ray] = rfc_nan();
    p.out_v[ray] = rfc_nan();
}

// ------------------------------------------------------------- per-ray kernels

__global__ void rfc_per_ray_closest(rfc::LaunchParams p) {
    const uint32_t ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= p.num_rays) return;
    const float3 o = make_float3(p.origins[ray * 3], p.origins[ray * 3 + 1], p.origins[ray * 3 + 2]);
    const float3 d =
        make_float3(p.directions[ray * 3], p.directions[ray * 3 + 1], p.directions[ray * 3 + 2]);
    const float tnear = p.tmin[ray];
    float best = p.tmax[ray];
    int32_t prim = -1;
    float hu = 0.0f, hv = 0.0f;

    int32_t stack[rfc::kMaxStackDepth];
    int sp = 0;
    stack[sp++] = static_cast<int32_t>(p.scene.root);
    while (sp > 0) {
        const int32_t ni = stack[--sp];
        const rfc::BVHNode n = p.scene.nodes[ni];
        float t0, t1;
        if (!rfc_aabb_hit(o, d, tnear, best, n, t0, t1)) continue;
        if (n.left >= 0) {
            stack[sp++] = n.left;
            stack[sp++] = n.count_or_right;
        } else {
            rfc_test_leaf(p, -n.left - 1, n.count_or_right, o, d, tnear, best, prim, hu, hv);
        }
    }
    if (prim >= 0) {
        p.out_t[ray] = best;
        p.out_prim[ray] = prim;
        p.out_geom[ray] = p.scene.geom_ids[prim];
        p.out_u[ray] = hu;
        p.out_v[ray] = hv;
    } else {
        rfc_write_miss(p, ray);
    }
}

__global__ void rfc_per_ray_any(rfc::LaunchParams p) {
    const uint32_t ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= p.num_rays) return;
    const float3 o = make_float3(p.origins[ray * 3], p.origins[ray * 3 + 1], p.origins[ray * 3 + 2]);
    const float3 d =
        make_float3(p.directions[ray * 3], p.directions[ray * 3 + 1], p.directions[ray * 3 + 2]);
    const float tnear = p.tmin[ray];
    const float tfar = p.tmax[ray];

    int32_t stack[rfc::kMaxStackDepth];
    int sp = 0;
    stack[sp++] = static_cast<int32_t>(p.scene.root);
    uint8_t hit = 0;
    while (sp > 0 && !hit) {
        const int32_t ni = stack[--sp];
        const rfc::BVHNode n = p.scene.nodes[ni];
        float t0, t1;
        if (!rfc_aabb_hit(o, d, tnear, tfar, n, t0, t1)) continue;
        if (n.left >= 0) {
            stack[sp++] = n.left;
            stack[sp++] = n.count_or_right;
        } else {
            const int32_t first = -n.left - 1;
            for (int32_t s = first; s < first + n.count_or_right; ++s) {
                const int32_t t = p.scene.leaf_prims[s];
                const uint3 idx = p.scene.indices[t];
                float tt, uu, vv;
                if (rfc_tri_hit(o, d, tnear, tfar, p.scene.vertices[idx.x],
                                p.scene.vertices[idx.y], p.scene.vertices[idx.z], tt, uu, vv)) {
                    hit = 1;
                    break;
                }
            }
        }
    }
    p.out_hit[ray] = hit;
}

// ------------------------------------------------ wavefront (global atomic work queue)

__global__ void rfc_wavefront_init(rfc::LaunchParams p, rfc::WorkItem* queue, uint32_t* head,
                                   uint32_t* tail, int32_t* pending, float* best_t,
                                   int32_t* best_prim, uint32_t* locks) {
    const uint32_t R = p.num_rays;
    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < R; r += gridDim.x * blockDim.x) {
        best_t[r] = p.tmax[r];
        best_prim[r] = -1;
        locks[r] = 0;
        queue[r].ray = r;
        queue[r].node = p.scene.root;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *head = 0;
        *tail = R;
        *pending = static_cast<int32_t>(R);
    }
}

__global__ void rfc_wavefront_closest(rfc::LaunchParams p, rfc::WorkItem* queue, uint32_t qmask,
                                      uint32_t* head, uint32_t* tail, int32_t* pending,
                                      float* best_t_in, int32_t* best_prim_in, float* best_u_in,
                                      float* best_v_in, uint32_t* locks) {
    volatile float* best_t = best_t_in;
    volatile int32_t* best_prim = best_prim_in;
    volatile float* best_u = best_u_in;
    volatile float* best_v = best_v_in;
    const uint32_t R = p.num_rays;
    __threadfence();
    __syncthreads();

    while (true) {
        if (atomicAdd(pending, -1) <= 0) {
            atomicAdd(pending, 1);
            break;
        }
        const uint32_t h = atomicAdd(head, 1u);
        const rfc::WorkItem w = queue[h & qmask];
        const uint32_t ray = w.ray;
        const float3 o = make_float3(p.origins[ray * 3], p.origins[ray * 3 + 1], p.origins[ray * 3 + 2]);
        const float3 d = make_float3(p.directions[ray * 3], p.directions[ray * 3 + 1],
                                     p.directions[ray * 3 + 2]);
        const float tnear = p.tmin[ray];
        float best = best_t[ray];
        int32_t prim = best_prim[ray];
        float hu = best_u[ray];
        float hv = best_v[ray];

        const rfc::BVHNode node = p.scene.nodes[w.node];
        float t0, t1;
        if (rfc_aabb_hit(o, d, tnear, best, node, t0, t1)) {
            if (node.left >= 0) {
                uint32_t slot = atomicAdd(tail, 1u);
                queue[slot & qmask] = rfc::WorkItem{ray, static_cast<uint32_t>(node.left)};
                atomicAdd(pending, 1);
                slot = atomicAdd(tail, 1u);
                queue[slot & qmask] = rfc::WorkItem{ray, static_cast<uint32_t>(node.count_or_right)};
                atomicAdd(pending, 1);
            } else {
                rfc_test_leaf(p, -node.left - 1, node.count_or_right, o, d, tnear, best, prim, hu, hv);
            }
        }
        if (prim >= 0) {
            while (atomicCAS(&locks[ray], 0u, 1u) != 0u) {
            }
            if (best < best_t[ray]) {
                best_t[ray] = best;
                best_prim[ray] = prim;
                best_u[ray] = hu;
                best_v[ray] = hv;
            }
            __threadfence();
            atomicExch(&locks[ray], 0u);
        }
    }

    for (uint32_t ray = blockIdx.x * blockDim.x + threadIdx.x; ray < R; ray += gridDim.x * blockDim.x) {
        const int32_t prim = best_prim[ray];
        if (prim >= 0) {
            p.out_t[ray] = best_t[ray];
            p.out_prim[ray] = prim;
            p.out_geom[ray] = p.scene.geom_ids[prim];
            p.out_u[ray] = best_u[ray];
            p.out_v[ray] = best_v[ray];
        } else {
            rfc_write_miss(p, ray);
        }
    }
}

// --------------------------------------------------------------------- LBVH

__device__ __forceinline__ uint32_t rfc_morton3(float x, float y, float z) {
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    y = fminf(fmaxf(y, 0.0f), 1.0f);
    z = fminf(fmaxf(z, 0.0f), 1.0f);
    auto spread = [](uint32_t u) {
        u = (u * 0x00010001u) & 0xFF0000FFu;
        u = (u * 0x00000101u) & 0x0F00F00Fu;
        u = (u * 0x00000011u) & 0xC30C30C3u;
        u = (u * 0x00000005u) & 0x49249249u;
        return u;
    };
    return spread(static_cast<uint32_t>(x * 1023.0f)) |
           (spread(static_cast<uint32_t>(y * 1023.0f)) << 1) |
           (spread(static_cast<uint32_t>(z * 1023.0f)) << 2);
}

__global__ void rfc_lbvh_morton(const float3* vertices, const uint3* indices, uint32_t n,
                                float3 scene_min, float3 scene_max, uint32_t* codes,
                                uint32_t* order) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const uint3 idx = indices[t];
    const float3 c =
        make_float3((vertices[idx.x].x + vertices[idx.y].x + vertices[idx.z].x) / 3.0f,
                    (vertices[idx.x].y + vertices[idx.y].y + vertices[idx.z].y) / 3.0f,
                    (vertices[idx.x].z + vertices[idx.y].z + vertices[idx.z].z) / 3.0f);
    const float3 ext =
        make_float3(fmaxf(scene_max.x - scene_min.x, 1e-30f), fmaxf(scene_max.y - scene_min.y, 1e-30f),
                    fmaxf(scene_max.z - scene_min.z, 1e-30f));
    codes[t] =
        rfc_morton3((c.x - scene_min.x) / ext.x, (c.y - scene_min.y) / ext.y, (c.z - scene_min.z) / ext.z);
    order[t] = t;
}

__global__ void rfc_radix_count(const uint32_t* codes, uint32_t n, uint32_t* hist, int shift) {
    __shared__ uint32_t shist[1024];
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) shist[i] = 0;
    __syncthreads();
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        atomicAdd(&shist[(codes[i] >> shift) & 1023u], 1u);
    }
    __syncthreads();
    // Accumulate raw per-block counts into the global histogram (host computes exclusive scan).
    for (int i = tid; i < 1024; i += blockDim.x) {
        if (shist[i]) atomicAdd(&hist[i], shist[i]);
    }
}

__global__ void rfc_radix_scatter(const uint32_t* codes_in, const uint32_t* order_in, uint32_t n,
                                  const uint32_t* hist, uint32_t* codes_out, uint32_t* order_out,
                                  uint32_t* offset, int shift) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint32_t bucket = (codes_in[i] >> shift) & 1023u;
        const uint32_t slot = hist[bucket] + atomicAdd(&offset[bucket], 1u);
        codes_out[slot] = codes_in[i];
        order_out[slot] = order_in[i];
    }
}

// Build a complete binary tree over m2 = next_pow2(ceil(n/leaf_size)) leaf runs via median split.
// Leaf node j (0-based, m2-1 <= j < 2*m2-1) covers sorted[k*leaf_size .. min(n,(k+1)*leaf_size)).
__global__ void rfc_lbvh_build(const uint32_t* order, const uint3* indices, const float3* vertices,
                               uint32_t n, uint32_t m2, uint32_t leaf_size, rfc::BVHNode* nodes) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Internal nodes [0, m2-1): union children AABBs; leaves [m2-1, 2*m2-1): triangle AABBs.
    if (idx < m2 - 1) {
        // median split range for complete tree
        const uint32_t level = 31u - __clz(idx + 1u);
        const uint32_t subtree = m2 >> level;
        const uint32_t offset = (idx + 1u - (1u << level)) * subtree;
        rfc::BVHNode node{};
        node.left = static_cast<int32_t>(2 * idx + 1);
        node.count_or_right = static_cast<int32_t>(2 * idx + 2);
        // bounds filled by refit pass (decreasing order)
        node.bmin_x = node.bmin_y = node.bmin_z = rfc_inf();
        node.bmax_x = node.bmax_y = node.bmax_z = -rfc_inf();
        nodes[idx] = node;
        (void)offset;
        return;
    }
    const uint32_t k = idx - (m2 - 1u);  // leaf-run index
    rfc::BVHNode leaf{};
    leaf.bmin_x = leaf.bmin_y = leaf.bmin_z = rfc_inf();
    leaf.bmax_x = leaf.bmax_y = leaf.bmax_z = -rfc_inf();
    const uint32_t first = k * leaf_size;
    if (first < n) {
        const uint32_t last = min(n, first + leaf_size);
        for (uint32_t s = first; s < last; ++s) {
            const uint32_t tri = order[s];
            const uint3 fi = indices[tri];
            const float3 a = vertices[fi.x], b = vertices[fi.y], c = vertices[fi.z];
            leaf.bmin_x = fminf(leaf.bmin_x, fminf(fminf(a.x, b.x), c.x));
            leaf.bmin_y = fminf(leaf.bmin_y, fminf(fminf(a.y, b.y), c.y));
            leaf.bmin_z = fminf(leaf.bmin_z, fminf(fminf(a.z, b.z), c.z));
            leaf.bmax_x = fmaxf(leaf.bmax_x, fmaxf(fmaxf(a.x, b.x), c.x));
            leaf.bmax_y = fmaxf(leaf.bmax_y, fmaxf(fmaxf(a.y, b.y), c.y));
            leaf.bmax_z = fmaxf(leaf.bmax_z, fmaxf(fmaxf(a.z, b.z), c.z));
        }
        leaf.left = -1 - static_cast<int32_t>(first);
        leaf.count_or_right = static_cast<int32_t>(last - first);
    } else {
        leaf.left = -1;           // empty leaf: first = 0, but count = 0 so no triangles tested
        leaf.count_or_right = 0;  // count = 0 -> skip
    }
    nodes[idx] = leaf;
}

// Refit internal node AABBs bottom-up (children at 2i+1, 2i+2 always > i).
__global__ void rfc_lbvh_refit(uint32_t m2, rfc::BVHNode* nodes) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m2 - 1) return;
    const uint32_t rev = (m2 - 2) - i;  // process in decreasing index order
    const rfc::BVHNode L = nodes[2 * rev + 1];
    const rfc::BVHNode R = nodes[2 * rev + 2];
    rfc::BVHNode node = nodes[rev];
    node.bmin_x = fminf(L.bmin_x, R.bmin_x);
    node.bmin_y = fminf(L.bmin_y, R.bmin_y);
    node.bmin_z = fminf(L.bmin_z, R.bmin_z);
    node.bmax_x = fmaxf(L.bmax_x, R.bmax_x);
    node.bmax_y = fmaxf(L.bmax_y, R.bmax_y);
    node.bmax_z = fmaxf(L.bmax_z, R.bmax_z);
    nodes[rev] = node;
}

// ------------------------------------------------------------------- host wrappers

extern "C" {

void rfc_launch_per_ray_closest(rfc::LaunchParams p, uint32_t num_rays, cudaStream_t stream) {
    const int block = 128;
    const int grid = static_cast<int>((num_rays + block - 1) / block);
    rfc_per_ray_closest<<<grid, block, 0, stream>>>(p);
}

void rfc_launch_per_ray_any(rfc::LaunchParams p, uint32_t num_rays, cudaStream_t stream) {
    const int block = 128;
    const int grid = static_cast<int>((num_rays + block - 1) / block);
    rfc_per_ray_any<<<grid, block, 0, stream>>>(p);
}

void rfc_launch_wavefront_init(rfc::LaunchParams p, rfc::WorkItem* queue, uint32_t* head,
                                 uint32_t* tail, int32_t* pending, float* best_t, int32_t* best_prim,
                                 uint32_t* locks, int nblocks, cudaStream_t stream) {
    rfc_wavefront_init<<<nblocks, 256, 0, stream>>>(p, queue, head, tail, pending, best_t, best_prim,
                                                     locks);
}

void rfc_launch_wavefront_closest(rfc::LaunchParams p, rfc::WorkItem* queue, uint32_t qmask,
                                  uint32_t* head, uint32_t* tail, int32_t* pending, float* best_t,
                                  int32_t* best_prim, float* best_u, float* best_v, uint32_t* locks,
                                  int nblocks, cudaStream_t stream) {
    rfc_wavefront_closest<<<nblocks, 256, 0, stream>>>(p, queue, qmask, head, tail, pending, best_t,
                                                        best_prim, best_u, best_v, locks);
}

void rfc_launch_lbvh_morton(const float3* vertices, const uint3* indices, uint32_t n,
                            float3 scene_min, float3 scene_max, uint32_t* codes, uint32_t* order,
                            cudaStream_t stream) {
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block);
    rfc_lbvh_morton<<<grid, block, 0, stream>>>(vertices, indices, n, scene_min, scene_max, codes,
                                                order);
}

void rfc_launch_radix_count(const uint32_t* codes, uint32_t n, uint32_t* hist, int shift,
                            cudaStream_t stream) {
    const int block = 256;
    const int grid = static_cast<int>((n + block * 4 - 1) / (block * 4));
    rfc_radix_count<<<grid, block, 0, stream>>>(codes, n, hist, shift);
}

void rfc_launch_radix_scatter(const uint32_t* codes_in, const uint32_t* order_in, uint32_t n,
                              const uint32_t* hist, uint32_t* codes_out, uint32_t* order_out,
                              uint32_t* offset, int shift, cudaStream_t stream) {
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block);
    rfc_radix_scatter<<<grid, block, 0, stream>>>(codes_in, order_in, n, hist, codes_out, order_out,
                                                  offset, shift);
}

void rfc_launch_lbvh_build(const uint32_t* order, const uint3* indices, const float3* vertices,
                           uint32_t n, uint32_t m2, uint32_t leaf_size, rfc::BVHNode* nodes,
                           cudaStream_t stream) {
    const int block = 256;
    const int grid = static_cast<int>((2 * m2 - 1 + block - 1) / block);
    rfc_lbvh_build<<<grid, block, 0, stream>>>(order, indices, vertices, n, m2, leaf_size, nodes);
}

void rfc_launch_lbvh_refit(uint32_t m2, rfc::BVHNode* nodes, cudaStream_t stream) {
    const int block = 256;
    const int grid = static_cast<int>((m2 - 1 + block - 1) / block);
    rfc_lbvh_refit<<<grid, block, 0, stream>>>(m2, nodes);
}

}  // extern "C"