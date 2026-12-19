#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "core/types.hpp"
#include "cuda/device/bvh.h"

namespace rftrace {

struct CudaConfig {
    std::string bvh_source = "embree";     // "embree" (rtcBuildBVH export) or "lbvh" (GPU builder)
    std::string scheduler = "per_ray";     // "per_ray" (megakernel) or "wavefront" (queue/compaction)
    uint32_t leaf_size = 4;                // LBVH triangles per leaf
    std::size_t max_rays_per_launch = 500000;
    std::size_t ray_budget_bytes = 512ull * 1024ull * 1024ull;
    std::size_t max_vram_bytes = 0;        // 0 = auto (bounded by free VRAM)
};

class CudaBackend {
public:
    explicit CudaBackend(const CudaConfig& config = {});
    ~CudaBackend();

    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    BuildStats build(const float* vertices, std::size_t num_vertices, const uint32_t* indices,
                     std::size_t num_triangles, const uint32_t* geom_ids);

    void clear();
    void release_ray_buffers();

    QueryStats closest_hit(const RayBatchView& rays, ClosestHitView& out) const;
    QueryStats any_hit(const RayBatchView& rays, AnyHitView& out) const;

    Capabilities capabilities() const;
    const BuildStats& last_build_stats() const noexcept { return last_build_stats_; }
    bool has_scene() const noexcept { return d_nodes_ != 0; }
    std::size_t resident_device_bytes() const noexcept;

private:
    struct Impl;
    CudaConfig config_;
    cudaStream_t stream_ = nullptr;
    int device_id_ = 0;
    std::string device_name_;
    int cc_major_ = 0, cc_minor_ = 0;
    double device_init_time_s_ = 0.0;

    // Resident scene.
    rftrace_cuda::DeviceScene scene_{};
    void* d_vertices_ = nullptr;
    void* d_indices_ = nullptr;
    void* d_geom_ids_ = nullptr;
    void* d_nodes_ = nullptr;
    void* d_leaf_prims_ = nullptr;
    std::size_t node_count_ = 0;
    std::size_t leaf_prims_count_ = 0;
    BuildStats last_build_stats_{};

    // Reusable ray staging buffers.
    mutable void* d_origins_ = nullptr;
    mutable void* d_directions_ = nullptr;
    mutable void* d_tmin_ = nullptr;
    mutable void* d_tmax_ = nullptr;
    mutable void* d_out_t_ = nullptr;
    mutable void* d_out_prim_ = nullptr;
    mutable void* d_out_geom_ = nullptr;
    mutable void* d_out_u_ = nullptr;
    mutable void* d_out_v_ = nullptr;
    mutable void* d_out_hit_ = nullptr;
    mutable void* d_params_ = nullptr;
    mutable std::size_t cap_rays_ = 0;
    mutable std::size_t cap_closest_rays_ = 0;
    mutable std::size_t cap_any_rays_ = 0;

    void ensure_ray_buffers(std::size_t n, bool need_closest) const;
    BuildStats build_embree(const float* vertices, std::size_t nv, const uint32_t* indices,
                            std::size_t nt, const uint32_t* geom_ids);
    BuildStats build_lbvh(const float* vertices, std::size_t nv, const uint32_t* indices,
                          std::size_t nt, const uint32_t* geom_ids);
};

}  // namespace rftrace