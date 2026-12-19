#pragma once

#include <cuda_runtime.h>
#include <optix_types.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "core/types.hpp"

namespace rftrace {

struct OptiXConfig {
    std::string build_preference = "fast_trace";  // "fast_trace", "fast_build", "none"
    bool compact = true;                          // OPTIX_BUILD_FLAG_ALLOW_COMPACTION + compact
    std::size_t max_rays_per_launch = 500000;     // keeps single WDDM launches well below 2s TDR
    std::size_t ray_budget_bytes = 512ull * 1024ull * 1024ull;  // device ray+hit staging budget
    std::size_t max_vram_bytes = 0;               // 0 = auto (bounded by free VRAM)
    bool validation_mode = false;                 // enable OptiX API validation (debug only)
};

class OptiXBackend {
public:
    explicit OptiXBackend(const OptiXConfig& config = {});
    ~OptiXBackend();

    OptiXBackend(const OptiXBackend&) = delete;
    OptiXBackend& operator=(const OptiXBackend&) = delete;

    // Upload FP32 mesh to GPU, build (and optionally compact) GAS, and free temporary build buffers.
    BuildStats build(const float* vertices,
                     std::size_t num_vertices,
                     const uint32_t* indices,
                     std::size_t num_triangles,
                     const uint32_t* geom_ids);

    void clear();
    void release_ray_buffers();

    QueryStats closest_hit(const RayBatchView& rays, ClosestHitView& out) const;
    QueryStats any_hit(const RayBatchView& rays, AnyHitView& out) const;

    Capabilities capabilities() const;
    const BuildStats& last_build_stats() const noexcept { return last_build_stats_; }
    bool has_scene() const noexcept { return gas_handle_ != 0; }
    std::size_t resident_device_bytes() const noexcept;

private:
    struct PipelineBundle {
        OptixModule module = nullptr;
        OptixProgramGroup pg_raygen = nullptr;
        OptixProgramGroup pg_miss = nullptr;
        OptixProgramGroup pg_hitgroup = nullptr;
        OptixPipeline pipeline = nullptr;
        OptixShaderBindingTable sbt{};
        CUdeviceptr d_raygen_rec = 0;
        CUdeviceptr d_miss_rec = 0;
        CUdeviceptr d_hitgroup_rec = 0;
    };

    void init_pipelines();
    void destroy_pipeline(PipelineBundle& pb);
    void ensure_ray_buffers(std::size_t batch_rays, bool need_closest) const;

    OptiXConfig config_;
    OptixDeviceContext context_ = nullptr;
    cudaStream_t stream_ = nullptr;
    int device_id_ = 0;
    std::string device_name_;
    int cc_major_ = 0;
    int cc_minor_ = 0;
    unsigned int rtcore_version_ = 0;
    double device_init_time_s_ = 0.0;

    PipelineBundle closest_pb_{};
    PipelineBundle any_pb_{};

    // Resident GAS + geom_id lookup table.
    OptixTraversableHandle gas_handle_ = 0;
    CUdeviceptr d_gas_ = 0;
    std::size_t gas_bytes_ = 0;
    CUdeviceptr d_geom_ids_ = 0;
    std::size_t geom_ids_bytes_ = 0;
    BuildStats last_build_stats_{};

    // Reusable device staging buffers (allocated lazily up to batch_rays, freed on clear).
    mutable CUdeviceptr d_origins_ = 0;
    mutable CUdeviceptr d_directions_ = 0;
    mutable CUdeviceptr d_tmin_ = 0;
    mutable CUdeviceptr d_tmax_ = 0;
    mutable CUdeviceptr d_out_t_ = 0;
    mutable CUdeviceptr d_out_prim_ = 0;
    mutable CUdeviceptr d_out_geom_ = 0;
    mutable CUdeviceptr d_out_u_ = 0;
    mutable CUdeviceptr d_out_v_ = 0;
    mutable CUdeviceptr d_out_hit_ = 0;
    mutable CUdeviceptr d_params_ = 0;
    mutable std::size_t cap_rays_ = 0;
    mutable std::size_t cap_closest_rays_ = 0;
    mutable std::size_t cap_any_rays_ = 0;
};

}  // namespace rftrace
