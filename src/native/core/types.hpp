#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace rftrace {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_seconds(SteadyClock::time_point start, SteadyClock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

// Explicit capability descriptor exposed by every acceleration backend (ADR-004).
struct Capabilities {
    std::string backend_name;
    std::string backend_version;
    std::string device_type;  // "cpu" or "gpu"
    std::string precision;    // "fp32"
    bool two_sided = true;
    bool watertight = false;
    bool supports_closest_hit = true;
    bool supports_any_hit = true;
    bool supports_packet_rays = false;
    bool supports_analytic_spheres = false;
    int max_threads = 1;
    std::string detail;
};

// Timing and memory stats for one acceleration-structure build (benchmarks/README.md).
struct BuildStats {
    double build_time_s = 0.0;        // acceleration-structure construction only
    double upload_time_s = 0.0;       // geometry buffer allocation + copy / H2D transfer
    double device_init_time_s = 0.0;  // one-off device/context creation (reported separately)
    std::size_t accel_bytes = 0;      // steady-state backend memory after build
    std::size_t peak_build_bytes = 0; // peak backend memory observed during build
    std::size_t num_vertices = 0;
    std::size_t num_triangles = 0;
    std::string timing_method = "std::chrono::steady_clock";
};

// Timing and count stats for one intersection batch query.
struct QueryStats {
    double traversal_time_s = 0.0;   // trace loop / GPU kernel launch only (native timer)
    double end_to_end_time_s = 0.0;  // full native call including transfers/setup/sync
    double h2d_time_s = 0.0;         // host-to-device ray copy time (0 for CPU)
    double d2h_time_s = 0.0;         // device-to-host hit copy time (0 for CPU)
    std::size_t num_rays = 0;
    std::size_t num_hits = 0;
    std::size_t device_peak_bytes = 0;  // peak GPU device bytes resident during query (0 for CPU)
    int num_threads = 1;
    int packet_size = 1;
    bool coherent_hint = false;
    std::string query_type;  // "closest" or "any"
    std::string timing_method = "std::chrono::steady_clock";
};

// Non-owning views over FP32 C-contiguous SoA ray/hit buffers (zero-copy from NumPy).
struct RayBatchView {
    const float* origins = nullptr;     // (count, 3)
    const float* directions = nullptr;  // (count, 3)
    const float* tmin = nullptr;        // (count,)
    const float* tmax = nullptr;        // (count,)
    std::size_t count = 0;
};

struct ClosestHitView {
    float* t = nullptr;        // (count,), +inf on miss
    int32_t* prim_id = nullptr;  // (count,), -1 on miss
    int32_t* geom_id = nullptr;  // (count,), -1 on miss
    float* u = nullptr;        // (count,), NaN on miss
    float* v = nullptr;        // (count,), NaN on miss
};

struct AnyHitView {
    uint8_t* hit = nullptr;  // (count,), 0 or 1
};

}  // namespace rftrace
