#include "embree/embree_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace rftrace {

namespace {

RTCBuildQuality parse_build_quality(const std::string& name) {
    if (name == "low") return RTC_BUILD_QUALITY_LOW;
    if (name == "medium") return RTC_BUILD_QUALITY_MEDIUM;
    if (name == "high") return RTC_BUILD_QUALITY_HIGH;
    throw std::invalid_argument("Embree build_quality must be 'low', 'medium', or 'high', got: " +
                                name);
}

void validate_packet_size(int packet_size) {
    if (packet_size != 1 && packet_size != 8) {
        throw std::invalid_argument("Embree packet_size must be 1 or 8, got: " +
                                    std::to_string(packet_size));
    }
}

std::size_t choose_chunk_size(std::size_t total, int num_threads, int packet_size) {
    if (num_threads <= 1) return total;
    const std::size_t target = std::max<std::size_t>(
        64, std::min<std::size_t>(4096, total / (static_cast<std::size_t>(num_threads) * 16)));
    const std::size_t align = static_cast<std::size_t>(packet_size);
    return ((target + align - 1) / align) * align;
}

}  // namespace

void EmbreeBackend::error_callback(void* user_ptr, RTCError code, const char* msg) {
    auto* self = static_cast<EmbreeBackend*>(user_ptr);
    if (!self) return;
    std::lock_guard<std::mutex> lk(self->error_mu_);
    std::ostringstream oss;
    oss << rtcGetErrorString(code) << " (" << static_cast<int>(code) << ")";
    if (msg && *msg) oss << ": " << msg;
    self->last_error_ = oss.str();
}

bool EmbreeBackend::memory_monitor(void* user_ptr, ssize_t bytes, bool post) {
    auto* self = static_cast<EmbreeBackend*>(user_ptr);
    if (!self) return true;

    const int64_t delta = static_cast<int64_t>(bytes);
    if (delta > 0 && !post && self->config_.max_memory_bytes > 0) {
        const int64_t limit = static_cast<int64_t>(self->config_.max_memory_bytes);
        int64_t cur = self->current_bytes_.load(std::memory_order_relaxed);
        while (true) {
            if (cur + delta > limit) return false;
            if (self->current_bytes_.compare_exchange_weak(cur, cur + delta,
                                                           std::memory_order_relaxed)) {
                cur += delta;
                break;
            }
        }
        int64_t peak = self->peak_bytes_.load(std::memory_order_relaxed);
        while (cur > peak &&
               !self->peak_bytes_.compare_exchange_weak(peak, cur, std::memory_order_relaxed)) {
        }
        return true;
    }

    const int64_t cur = self->current_bytes_.fetch_add(delta, std::memory_order_relaxed) + delta;
    if (cur > 0) {
        int64_t peak = self->peak_bytes_.load(std::memory_order_relaxed);
        while (cur > peak &&
               !self->peak_bytes_.compare_exchange_weak(peak, cur, std::memory_order_relaxed)) {
        }
    }
    return true;
}

void EmbreeBackend::check_device_error(const char* context) {
    const RTCError err = rtcGetDeviceError(device_);
    if (err != RTC_ERROR_NONE) {
        std::string detail;
        {
            std::lock_guard<std::mutex> lk(error_mu_);
            detail = last_error_;
            last_error_.clear();
        }
        if (detail.empty()) {
            const char* msg = rtcGetDeviceLastErrorMessage(device_);
            detail = msg ? msg : rtcGetErrorString(err);
        }
        throw std::runtime_error(std::string("Embree error in ") + context + ": " + detail);
    }
}

EmbreeBackend::EmbreeBackend(const EmbreeConfig& config) : config_(config) {
    (void)parse_build_quality(config_.build_quality);
    validate_packet_size(config_.packet_size);
    if (config_.num_threads < 0) {
        throw std::invalid_argument("num_threads must be >= 0");
    }

    pool_ = std::make_unique<ThreadPool>(config_.num_threads);

    std::string device_cfg;
    if (config_.num_threads > 0) {
        device_cfg = "threads=" + std::to_string(config_.num_threads);
    }

    const auto t0 = SteadyClock::now();
    device_ = rtcNewDevice(device_cfg.empty() ? nullptr : device_cfg.c_str());
    const auto t1 = SteadyClock::now();
    device_init_time_s_ = elapsed_seconds(t0, t1);

    if (!device_) {
        const RTCError err = rtcGetDeviceError(nullptr);
        throw std::runtime_error(std::string("rtcNewDevice failed: ") + rtcGetErrorString(err));
    }

    rtcSetDeviceErrorFunction(device_, error_callback, this);
    rtcSetDeviceMemoryMonitorFunction(device_, memory_monitor, this);

    if (rtcGetDeviceProperty(device_, RTC_DEVICE_PROPERTY_BACKFACE_CULLING_ENABLED) != 0) {
        rtcReleaseDevice(device_);
        device_ = nullptr;
        throw std::runtime_error(
            "Embree binary has backface culling enabled; RFTrace requires two-sided intersection");
    }
}

EmbreeBackend::~EmbreeBackend() {
    clear();
    if (device_) {
        rtcReleaseDevice(device_);
        device_ = nullptr;
    }
}

void EmbreeBackend::clear() {
    if (scene_) {
        rtcReleaseScene(scene_);
        scene_ = nullptr;
    }
    geom_ids_.clear();
    geom_ids_.shrink_to_fit();
}

BuildStats EmbreeBackend::build(const float* vertices,
                                std::size_t num_vertices,
                                const uint32_t* indices,
                                std::size_t num_triangles,
                                const uint32_t* geom_ids) {
    if (!vertices || !indices || !geom_ids) {
        throw std::invalid_argument("null pointer passed to EmbreeBackend::build");
    }
    if (num_vertices == 0 || num_triangles == 0) {
        throw std::invalid_argument("EmbreeBackend::build requires non-empty vertices and triangles");
    }
    if (num_triangles > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("num_triangles exceeds int32 prim_id range");
    }
    for (std::size_t i = 0; i < num_triangles * 3; ++i) {
        if (indices[i] >= num_vertices) {
            throw std::invalid_argument("triangle vertex index out of bounds");
        }
    }

    clear();
    peak_bytes_.store(current_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);

    const RTCBuildQuality quality = parse_build_quality(config_.build_quality);
    int flags = RTC_SCENE_FLAG_NONE;
    if (config_.robust) flags |= RTC_SCENE_FLAG_ROBUST;
    if (config_.compact) flags |= RTC_SCENE_FLAG_COMPACT;

    geom_ids_.resize(num_triangles);
    for (std::size_t i = 0; i < num_triangles; ++i) {
        geom_ids_[i] = static_cast<int32_t>(geom_ids[i]);
    }

    const auto t_up0 = SteadyClock::now();
    RTCScene new_scene = rtcNewScene(device_);
    if (!new_scene) check_device_error("rtcNewScene");
    rtcSetSceneBuildQuality(new_scene, quality);
    rtcSetSceneFlags(new_scene, static_cast<RTCSceneFlags>(flags));

    RTCGeometry geom = rtcNewGeometry(device_, RTC_GEOMETRY_TYPE_TRIANGLE);
    if (!geom) {
        rtcReleaseScene(new_scene);
        check_device_error("rtcNewGeometry");
    }
    rtcSetGeometryBuildQuality(geom, quality);

    auto* dst_v = static_cast<float*>(rtcSetNewGeometryBuffer(
        geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 3 * sizeof(float), num_vertices));
    auto* dst_i = static_cast<uint32_t*>(rtcSetNewGeometryBuffer(
        geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3 * sizeof(uint32_t), num_triangles));
    if (!dst_v || !dst_i) {
        rtcReleaseGeometry(geom);
        rtcReleaseScene(new_scene);
        check_device_error("rtcSetNewGeometryBuffer");
    }

    std::memcpy(dst_v, vertices, num_vertices * 3 * sizeof(float));
    std::memcpy(dst_i, indices, num_triangles * 3 * sizeof(uint32_t));
    rtcCommitGeometry(geom);
    rtcAttachGeometry(new_scene, geom);
    rtcReleaseGeometry(geom);
    const auto t_up1 = SteadyClock::now();

    const auto t_bld0 = SteadyClock::now();
    rtcCommitScene(new_scene);
    const auto t_bld1 = SteadyClock::now();

    const RTCError err = rtcGetDeviceError(device_);
    if (err != RTC_ERROR_NONE) {
        rtcReleaseScene(new_scene);
        std::string detail;
        {
            std::lock_guard<std::mutex> lk(error_mu_);
            detail = last_error_;
            last_error_.clear();
        }
        if (detail.empty()) detail = rtcGetErrorString(err);
        throw std::runtime_error("Embree error in rtcCommitScene: " + detail);
    }

    scene_ = new_scene;

    const int64_t cur_b = std::max<int64_t>(0, current_bytes_.load(std::memory_order_relaxed));
    const int64_t peak_b = std::max<int64_t>(cur_b, peak_bytes_.load(std::memory_order_relaxed));

    last_build_stats_ = BuildStats{};
    last_build_stats_.build_time_s = elapsed_seconds(t_bld0, t_bld1);
    last_build_stats_.upload_time_s = elapsed_seconds(t_up0, t_up1);
    last_build_stats_.device_init_time_s = device_init_time_s_;
    last_build_stats_.accel_bytes = static_cast<std::size_t>(cur_b);
    last_build_stats_.peak_build_bytes = static_cast<std::size_t>(peak_b);
    last_build_stats_.num_vertices = num_vertices;
    last_build_stats_.num_triangles = num_triangles;
    last_build_stats_.timing_method = "std::chrono::steady_clock";
    return last_build_stats_;
}

QueryStats EmbreeBackend::closest_hit(const RayBatchView& rays,
                                      ClosestHitView& out,
                                      int packet_size,
                                      int coherent_override) const {
    if (!scene_) {
        throw std::runtime_error("EmbreeBackend::closest_hit called before build()");
    }
    const int pkt = packet_size == 0 ? config_.packet_size : packet_size;
    validate_packet_size(pkt);
    const bool coherent = coherent_override < 0 ? config_.coherent_hint : (coherent_override != 0);

    const auto t_e2e0 = SteadyClock::now();

    QueryStats stats{};
    stats.num_rays = rays.count;
    stats.num_threads = pool_->num_threads();
    stats.packet_size = pkt;
    stats.coherent_hint = coherent;
    stats.query_type = "closest";
    stats.timing_method = "std::chrono::steady_clock";

    if (rays.count == 0) {
        stats.end_to_end_time_s = elapsed_seconds(t_e2e0, SteadyClock::now());
        return stats;
    }

    RTCIntersectArguments args;
    rtcInitIntersectArguments(&args);
    args.flags = coherent ? RTC_RAY_QUERY_FLAG_COHERENT : RTC_RAY_QUERY_FLAG_INCOHERENT;
    args.feature_mask = RTC_FEATURE_FLAG_TRIANGLE;

    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const int32_t* gids = geom_ids_.data();
    const std::size_t chunk = choose_chunk_size(rays.count, pool_->num_threads(), pkt);
    std::atomic<std::size_t> total_hits{0};

    const auto t_tr0 = SteadyClock::now();
    if (pkt == 1) {
        pool_->parallel_for(rays.count, chunk, [&](std::size_t begin, std::size_t end) {
            std::size_t local_hits = 0;
            for (std::size_t i = begin; i < end; ++i) {
                RTCRayHit rh{};
                const std::size_t p = i * 3;
                rh.ray.org_x = rays.origins[p];
                rh.ray.org_y = rays.origins[p + 1];
                rh.ray.org_z = rays.origins[p + 2];
                rh.ray.dir_x = rays.directions[p];
                rh.ray.dir_y = rays.directions[p + 1];
                rh.ray.dir_z = rays.directions[p + 2];
                rh.ray.tnear = rays.tmin[i];
                rh.ray.tfar = rays.tmax[i];
                rh.ray.time = 0.0f;
                rh.ray.mask = 0xFFFFFFFFu;
                rh.ray.id = static_cast<unsigned int>(i);
                rh.ray.flags = 0;
                rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
                rh.hit.primID = RTC_INVALID_GEOMETRY_ID;

                rtcIntersect1(scene_, &rh, &args);

                if (rh.hit.geomID != RTC_INVALID_GEOMETRY_ID) {
                    out.t[i] = rh.ray.tfar;
                    out.prim_id[i] = static_cast<int32_t>(rh.hit.primID);
                    out.geom_id[i] = gids[rh.hit.primID];
                    out.u[i] = rh.hit.u;
                    out.v[i] = rh.hit.v;
                    ++local_hits;
                } else {
                    out.t[i] = inf;
                    out.prim_id[i] = -1;
                    out.geom_id[i] = -1;
                    out.u[i] = qnan;
                    out.v[i] = qnan;
                }
            }
            total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        });
    } else {
        pool_->parallel_for(rays.count, chunk, [&](std::size_t begin, std::size_t end) {
            std::size_t local_hits = 0;
            for (std::size_t base = begin; base < end; base += 8) {
                alignas(32) RTCRayHit8 rh{};
                alignas(32) int valid[8];
                const std::size_t lanes = std::min<std::size_t>(8, end - base);
                for (std::size_t k = 0; k < lanes; ++k) {
                    const std::size_t i = base + k;
                    const std::size_t p = i * 3;
                    rh.ray.org_x[k] = rays.origins[p];
                    rh.ray.org_y[k] = rays.origins[p + 1];
                    rh.ray.org_z[k] = rays.origins[p + 2];
                    rh.ray.dir_x[k] = rays.directions[p];
                    rh.ray.dir_y[k] = rays.directions[p + 1];
                    rh.ray.dir_z[k] = rays.directions[p + 2];
                    rh.ray.tnear[k] = rays.tmin[i];
                    rh.ray.tfar[k] = rays.tmax[i];
                    rh.ray.time[k] = 0.0f;
                    rh.ray.mask[k] = 0xFFFFFFFFu;
                    rh.ray.id[k] = static_cast<unsigned int>(i);
                    rh.ray.flags[k] = 0;
                    rh.hit.geomID[k] = RTC_INVALID_GEOMETRY_ID;
                    rh.hit.primID[k] = RTC_INVALID_GEOMETRY_ID;
                    valid[k] = -1;
                }
                for (std::size_t k = lanes; k < 8; ++k) {
                    valid[k] = 0;
                }

                rtcIntersect8(valid, scene_, &rh, &args);

                for (std::size_t k = 0; k < lanes; ++k) {
                    const std::size_t i = base + k;
                    if (rh.hit.geomID[k] != RTC_INVALID_GEOMETRY_ID) {
                        out.t[i] = rh.ray.tfar[k];
                        out.prim_id[i] = static_cast<int32_t>(rh.hit.primID[k]);
                        out.geom_id[i] = gids[rh.hit.primID[k]];
                        out.u[i] = rh.hit.u[k];
                        out.v[i] = rh.hit.v[k];
                        ++local_hits;
                    } else {
                        out.t[i] = inf;
                        out.prim_id[i] = -1;
                        out.geom_id[i] = -1;
                        out.u[i] = qnan;
                        out.v[i] = qnan;
                    }
                }
            }
            total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        });
    }
    const auto t_tr1 = SteadyClock::now();

    stats.traversal_time_s = elapsed_seconds(t_tr0, t_tr1);
    stats.end_to_end_time_s = elapsed_seconds(t_e2e0, t_tr1);
    stats.num_hits = total_hits.load(std::memory_order_relaxed);
    return stats;
}

QueryStats EmbreeBackend::any_hit(const RayBatchView& rays,
                                  AnyHitView& out,
                                  int packet_size,
                                  int coherent_override) const {
    if (!scene_) {
        throw std::runtime_error("EmbreeBackend::any_hit called before build()");
    }
    const int pkt = packet_size == 0 ? config_.packet_size : packet_size;
    validate_packet_size(pkt);
    const bool coherent = coherent_override < 0 ? config_.coherent_hint : (coherent_override != 0);

    const auto t_e2e0 = SteadyClock::now();

    QueryStats stats{};
    stats.num_rays = rays.count;
    stats.num_threads = pool_->num_threads();
    stats.packet_size = pkt;
    stats.coherent_hint = coherent;
    stats.query_type = "any";
    stats.timing_method = "std::chrono::steady_clock";

    if (rays.count == 0) {
        stats.end_to_end_time_s = elapsed_seconds(t_e2e0, SteadyClock::now());
        return stats;
    }

    RTCOccludedArguments args;
    rtcInitOccludedArguments(&args);
    args.flags = coherent ? RTC_RAY_QUERY_FLAG_COHERENT : RTC_RAY_QUERY_FLAG_INCOHERENT;
    args.feature_mask = RTC_FEATURE_FLAG_TRIANGLE;

    const std::size_t chunk = choose_chunk_size(rays.count, pool_->num_threads(), pkt);
    std::atomic<std::size_t> total_hits{0};

    const auto t_tr0 = SteadyClock::now();
    if (pkt == 1) {
        pool_->parallel_for(rays.count, chunk, [&](std::size_t begin, std::size_t end) {
            std::size_t local_hits = 0;
            for (std::size_t i = begin; i < end; ++i) {
                RTCRay ray{};
                const std::size_t p = i * 3;
                ray.org_x = rays.origins[p];
                ray.org_y = rays.origins[p + 1];
                ray.org_z = rays.origins[p + 2];
                ray.dir_x = rays.directions[p];
                ray.dir_y = rays.directions[p + 1];
                ray.dir_z = rays.directions[p + 2];
                ray.tnear = rays.tmin[i];
                ray.tfar = rays.tmax[i];
                ray.time = 0.0f;
                ray.mask = 0xFFFFFFFFu;
                ray.id = static_cast<unsigned int>(i);
                ray.flags = 0;

                rtcOccluded1(scene_, &ray, &args);

                // Embree sets tfar = -inf on occlusion (all valid rays have tmax >= 0).
                const uint8_t occluded = (ray.tfar < 0.0f) ? 1u : 0u;
                out.hit[i] = occluded;
                local_hits += occluded;
            }
            total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        });
    } else {
        pool_->parallel_for(rays.count, chunk, [&](std::size_t begin, std::size_t end) {
            std::size_t local_hits = 0;
            for (std::size_t base = begin; base < end; base += 8) {
                alignas(32) RTCRay8 ray{};
                alignas(32) int valid[8];
                const std::size_t lanes = std::min<std::size_t>(8, end - base);
                for (std::size_t k = 0; k < lanes; ++k) {
                    const std::size_t i = base + k;
                    const std::size_t p = i * 3;
                    ray.org_x[k] = rays.origins[p];
                    ray.org_y[k] = rays.origins[p + 1];
                    ray.org_z[k] = rays.origins[p + 2];
                    ray.dir_x[k] = rays.directions[p];
                    ray.dir_y[k] = rays.directions[p + 1];
                    ray.dir_z[k] = rays.directions[p + 2];
                    ray.tnear[k] = rays.tmin[i];
                    ray.tfar[k] = rays.tmax[i];
                    ray.time[k] = 0.0f;
                    ray.mask[k] = 0xFFFFFFFFu;
                    ray.id[k] = static_cast<unsigned int>(i);
                    ray.flags[k] = 0;
                    valid[k] = -1;
                }
                for (std::size_t k = lanes; k < 8; ++k) {
                    valid[k] = 0;
                }

                rtcOccluded8(valid, scene_, &ray, &args);

                for (std::size_t k = 0; k < lanes; ++k) {
                    const uint8_t occluded = (ray.tfar[k] < 0.0f) ? 1u : 0u;
                    out.hit[base + k] = occluded;
                    local_hits += occluded;
                }
            }
            total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        });
    }
    const auto t_tr1 = SteadyClock::now();

    stats.traversal_time_s = elapsed_seconds(t_tr0, t_tr1);
    stats.end_to_end_time_s = elapsed_seconds(t_e2e0, t_tr1);
    stats.num_hits = total_hits.load(std::memory_order_relaxed);
    return stats;
}

Capabilities EmbreeBackend::capabilities() const {
    const auto major = rtcGetDeviceProperty(device_, RTC_DEVICE_PROPERTY_VERSION_MAJOR);
    const auto minor = rtcGetDeviceProperty(device_, RTC_DEVICE_PROPERTY_VERSION_MINOR);
    const auto patch = rtcGetDeviceProperty(device_, RTC_DEVICE_PROPERTY_VERSION_PATCH);
    const bool ray8 =
        rtcGetDeviceProperty(device_, RTC_DEVICE_PROPERTY_NATIVE_RAY8_SUPPORTED) != 0;

    Capabilities cap{};
    cap.backend_name = "embree";
    cap.backend_version =
        std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
    cap.device_type = "cpu";
    cap.precision = "fp32";
    cap.two_sided = true;
    cap.watertight = config_.robust;
    cap.supports_closest_hit = true;
    cap.supports_any_hit = true;
    cap.supports_packet_rays = ray8;
    cap.supports_analytic_spheres = false;
    cap.max_threads = pool_->num_threads();

    std::ostringstream oss;
    oss << "build_quality=" << config_.build_quality << ", robust=" << (config_.robust ? 1 : 0)
        << ", compact=" << (config_.compact ? 1 : 0) << ", packet_size=" << config_.packet_size
        << ", coherent_hint=" << (config_.coherent_hint ? 1 : 0)
        << ", native_ray8=" << (ray8 ? 1 : 0);
    cap.detail = oss.str();
    return cap;
}

}  // namespace rftrace
