#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "core/types.hpp"

namespace rftrace {

struct VulkanConfig {
    std::string mode = "ray_query";       // "ray_query" (compute) or "ray_tracing_pipeline"
    std::size_t max_rays_per_launch = 500000;
    bool validation = false;              // enable validation layers if discoverable
};

class VulkanBackend {
public:
    struct Impl;  // public nested type so the .cpp can define it at file scope

    explicit VulkanBackend(const VulkanConfig& config = {});
    ~VulkanBackend();

    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    BuildStats build(const float* vertices, std::size_t num_vertices, const uint32_t* indices,
                     std::size_t num_triangles, const uint32_t* geom_ids);

    void clear();

    QueryStats closest_hit(const RayBatchView& rays, ClosestHitView& out) const;
    QueryStats any_hit(const RayBatchView& rays, AnyHitView& out) const;

    Capabilities capabilities() const;
    const BuildStats& last_build_stats() const noexcept { return last_build_stats_; }
    bool has_scene() const noexcept { return blas_ != 0; }
    std::size_t resident_device_bytes() const noexcept { return resident_bytes_; }

private:
    Impl* impl_ = nullptr;
    VulkanConfig config_;
    std::string device_name_;
    std::string driver_version_;
    double device_init_time_s_ = 0.0;
    uint64_t blas_ = 0;  // VkAccelerationStructureKHR (opaque handle stored as uint64)
    std::size_t resident_bytes_ = 0;
    BuildStats last_build_stats_{};
};

}  // namespace rftrace