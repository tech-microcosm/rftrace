#pragma once

#include <embree4/rtcore.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/thread_pool.hpp"
#include "core/types.hpp"

namespace rftrace {

struct EmbreeConfig {
    std::string build_quality = "medium";  // "low", "medium", "high"
    bool robust = true;                    // RTC_SCENE_FLAG_ROBUST (watertight)
    bool compact = false;                  // RTC_SCENE_FLAG_COMPACT
    int num_threads = 0;                   // 0 = hardware_concurrency()
    int packet_size = 1;                   // 1 (rtcIntersect1) or 8 (rtcIntersect8, AVX2)
    bool coherent_hint = false;            // RTC_RAY_QUERY_FLAG_COHERENT vs INCOHERENT
    std::size_t max_memory_bytes = 0;      // 0 = unlimited; enforced via memory monitor
};

class EmbreeBackend {
public:
    explicit EmbreeBackend(const EmbreeConfig& config = {});
    ~EmbreeBackend();

    EmbreeBackend(const EmbreeBackend&) = delete;
    EmbreeBackend& operator=(const EmbreeBackend&) = delete;

    // Build BVH over a single merged FP32 triangle mesh. Copies vertices/indices into
    // Embree-managed buffers (avoiding Embree's 16-byte vertex-buffer padding hazard on
    // caller arrays) and stores per-face geom_ids for hit reporting.
    BuildStats build(const float* vertices,
                     std::size_t num_vertices,
                     const uint32_t* indices,
                     std::size_t num_triangles,
                     const uint32_t* geom_ids);

    void clear();

    QueryStats closest_hit(const RayBatchView& rays,
                           ClosestHitView& out,
                           int packet_size = 0,
                           int coherent_override = -1) const;

    QueryStats any_hit(const RayBatchView& rays,
                       AnyHitView& out,
                       int packet_size = 0,
                       int coherent_override = -1) const;

    Capabilities capabilities() const;
    const BuildStats& last_build_stats() const noexcept { return last_build_stats_; }
    bool has_scene() const noexcept { return scene_ != nullptr; }

private:
    static void error_callback(void* user_ptr, RTCError code, const char* msg);
    static bool memory_monitor(void* user_ptr, ssize_t bytes, bool post);
    void check_device_error(const char* context);

    EmbreeConfig config_;
    RTCDevice device_ = nullptr;
    RTCScene scene_ = nullptr;
    double device_init_time_s_ = 0.0;
    std::unique_ptr<ThreadPool> pool_;

    std::vector<int32_t> geom_ids_;
    BuildStats last_build_stats_{};

    std::atomic<int64_t> current_bytes_{0};
    std::atomic<int64_t> peak_bytes_{0};

    std::mutex error_mu_;
    std::string last_error_;
};

}  // namespace rftrace
