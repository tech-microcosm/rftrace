#include "cuda/cuda_backend.hpp"

#include <embree4/rtcore.h>
#include <embree4/rtcore_builder.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace rftrace {

#define CUDA_CHK(call)                                                                       \
    do {                                                                                     \
        const cudaError_t e_ = (call);                                                       \
        if (e_ != cudaSuccess)                                                               \
            throw std::runtime_error(std::string("CUDA: ") + #call + ": " +                  \
                                     cudaGetErrorString(e_));                                \
    } while (0)

namespace rfc = rftrace_cuda;

// Host-callable kernel launchers (declared in kernels.cu).
extern "C" {
void rfc_launch_per_ray_closest(rfc::LaunchParams, uint32_t, cudaStream_t);
void rfc_launch_per_ray_any(rfc::LaunchParams, uint32_t, cudaStream_t);
void rfc_launch_wavefront_init(rfc::LaunchParams, rfc::WorkItem*, uint32_t*, uint32_t*,
                                  int32_t*, float*, int32_t*, uint32_t*, int, cudaStream_t);
void rfc_launch_wavefront_closest(rfc::LaunchParams, rfc::WorkItem*, uint32_t, uint32_t*,
                                  uint32_t*, int32_t*, float*, int32_t*, float*, float*,
                                  uint32_t*, int, cudaStream_t);
void rfc_launch_lbvh_morton(const float3*, const uint3*, uint32_t, float3, float3, uint32_t*,
                            uint32_t*, cudaStream_t);
void rfc_launch_radix_count(const uint32_t*, uint32_t, uint32_t*, int, cudaStream_t);
void rfc_launch_radix_scatter(const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, uint32_t*,
                              uint32_t*, uint32_t*, int, cudaStream_t);
void rfc_launch_lbvh_build(const uint32_t*, const uint3*, const float3*, uint32_t, uint32_t,
                           uint32_t, rfc::BVHNode*, cudaStream_t);
void rfc_launch_lbvh_refit(uint32_t, rfc::BVHNode*, cudaStream_t);
}

namespace {
struct ScopedEvent {
    cudaEvent_t ev = nullptr;
    ScopedEvent() { CUDA_CHK(cudaEventCreate(&ev)); }
    ~ScopedEvent() { cudaEventDestroy(ev); }
};

template <typename T>
void* alloc_dev(std::size_t count, const char* label) {
    if (count == 0) return nullptr;
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, count * sizeof(T));
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("cudaMalloc ") + label + ": " + cudaGetErrorString(e));
    return p;
}

std::size_t free_bytes() {
    std::size_t f = 0, t = 0;
    CUDA_CHK(cudaMemGetInfo(&f, &t));
    return f;
}

struct EmbreeCollector {
    std::vector<rfc::BVHNode> nodes;
    std::vector<int32_t> leaf_prims;
    std::atomic<uint32_t> node_count{0};
    std::atomic<uint32_t> leaf_off{0};
    uint32_t root = 0;
    explicit EmbreeCollector(std::size_t nt)
        : nodes(2 * nt, rfc::BVHNode{}), leaf_prims(nt, -1) {}
};

// Node identity is encoded in the opaque pointer as (index + 1) so it survives rtcBuildBVH
// without relying on rtcThreadLocalAlloc scratch (which is freed when the build returns).
void* embree_create_node(RTCThreadLocalAllocator, unsigned int, void* u) {
    auto* c = static_cast<EmbreeCollector*>(u);
    const uint32_t idx = c->node_count.fetch_add(1);
    return reinterpret_cast<void*>(static_cast<uintptr_t>(idx) + 1);
}
void embree_set_children(void* np, void** children, unsigned int count, void* u) {
    auto* c = static_cast<EmbreeCollector*>(u);
    const uint32_t idx = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(np) - 1);
    if (count >= 2) {
        c->nodes[idx].left = static_cast<int32_t>(reinterpret_cast<uintptr_t>(children[0]) - 1);
        c->nodes[idx].count_or_right =
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(children[1]) - 1);
    }
}
void embree_set_bounds(void* np, const RTCBounds** bounds, unsigned int count, void* u) {
    auto* c = static_cast<EmbreeCollector*>(u);
    const uint32_t idx = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(np) - 1);
    float bmin[3] = {1e30f, 1e30f, 1e30f}, bmax[3] = {-1e30f, -1e30f, -1e30f};
    for (unsigned int i = 0; i < count; ++i) {
        bmin[0] = std::min(bmin[0], bounds[i]->lower_x);
        bmin[1] = std::min(bmin[1], bounds[i]->lower_y);
        bmin[2] = std::min(bmin[2], bounds[i]->lower_z);
        bmax[0] = std::max(bmax[0], bounds[i]->upper_x);
        bmax[1] = std::max(bmax[1], bounds[i]->upper_y);
        bmax[2] = std::max(bmax[2], bounds[i]->upper_z);
    }
    c->nodes[idx].bmin_x = bmin[0];
    c->nodes[idx].bmin_y = bmin[1];
    c->nodes[idx].bmin_z = bmin[2];
    c->nodes[idx].bmax_x = bmax[0];
    c->nodes[idx].bmax_y = bmax[1];
    c->nodes[idx].bmax_z = bmax[2];
}
void* embree_create_leaf(RTCThreadLocalAllocator, const RTCBuildPrimitive* prims, size_t count,
                         void* u) {
    auto* c = static_cast<EmbreeCollector*>(u);
    const uint32_t idx = c->node_count.fetch_add(1);
    const uint32_t off = c->leaf_off.fetch_add(static_cast<uint32_t>(count));
    float bmin[3] = {1e30f, 1e30f, 1e30f}, bmax[3] = {-1e30f, -1e30f, -1e30f};
    for (size_t i = 0; i < count; ++i) {
        c->leaf_prims[off + i] = static_cast<int32_t>(prims[i].primID);
        bmin[0] = std::min(bmin[0], prims[i].lower_x);
        bmin[1] = std::min(bmin[1], prims[i].lower_y);
        bmin[2] = std::min(bmin[2], prims[i].lower_z);
        bmax[0] = std::max(bmax[0], prims[i].upper_x);
        bmax[1] = std::max(bmax[1], prims[i].upper_y);
        bmax[2] = std::max(bmax[2], prims[i].upper_z);
    }
    c->nodes[idx].bmin_x = bmin[0];
    c->nodes[idx].bmin_y = bmin[1];
    c->nodes[idx].bmin_z = bmin[2];
    c->nodes[idx].bmax_x = bmax[0];
    c->nodes[idx].bmax_y = bmax[1];
    c->nodes[idx].bmax_z = bmax[2];
    c->nodes[idx].left = -1 - static_cast<int32_t>(off);
    c->nodes[idx].count_or_right = static_cast<int32_t>(count);
    return reinterpret_cast<void*>(static_cast<uintptr_t>(idx) + 1);
}

uint32_t next_pow2(uint32_t v) {
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1;
}
}  // namespace

CudaBackend::CudaBackend(const CudaConfig& config) : config_(config) {
    if (config_.bvh_source != "embree" && config_.bvh_source != "lbvh")
        throw std::invalid_argument("bvh_source must be 'embree' or 'lbvh'");
    if (config_.scheduler != "per_ray" && config_.scheduler != "wavefront")
        throw std::invalid_argument("scheduler must be 'per_ray' or 'wavefront'");
    if (config_.leaf_size < 1) throw std::invalid_argument("leaf_size must be >= 1");
    if (config_.max_rays_per_launch < 1) throw std::invalid_argument("max_rays_per_launch must be >= 1");

    const auto t0 = SteadyClock::now();
    int count = 0;
    CUDA_CHK(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("no CUDA devices");
    CUDA_CHK(cudaGetDevice(&device_id_));
    cudaDeviceProp prop{};
    CUDA_CHK(cudaGetDeviceProperties(&prop, device_id_));
    device_name_ = prop.name;
    cc_major_ = prop.major;
    cc_minor_ = prop.minor;
    CUDA_CHK(cudaFree(nullptr));
    CUDA_CHK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    device_init_time_s_ = elapsed_seconds(t0, SteadyClock::now());
}

CudaBackend::~CudaBackend() {
    clear();
    if (stream_) cudaStreamDestroy(stream_);
}

void CudaBackend::clear() {
    if (stream_) cudaStreamSynchronize(stream_);
    release_ray_buffers();
    if (d_vertices_) cudaFree(d_vertices_);
    if (d_indices_) cudaFree(d_indices_);
    if (d_geom_ids_) cudaFree(d_geom_ids_);
    if (d_nodes_) cudaFree(d_nodes_);
    if (d_leaf_prims_) cudaFree(d_leaf_prims_);
    d_vertices_ = d_indices_ = d_geom_ids_ = d_nodes_ = d_leaf_prims_ = nullptr;
    scene_ = {};
    node_count_ = leaf_prims_count_ = 0;
}

void CudaBackend::release_ray_buffers() {
    if (d_origins_) cudaFree(d_origins_);
    if (d_directions_) cudaFree(d_directions_);
    if (d_tmin_) cudaFree(d_tmin_);
    if (d_tmax_) cudaFree(d_tmax_);
    if (d_out_t_) cudaFree(d_out_t_);
    if (d_out_prim_) cudaFree(d_out_prim_);
    if (d_out_geom_) cudaFree(d_out_geom_);
    if (d_out_u_) cudaFree(d_out_u_);
    if (d_out_v_) cudaFree(d_out_v_);
    if (d_out_hit_) cudaFree(d_out_hit_);
    if (d_params_) cudaFree(d_params_);
    d_origins_ = d_directions_ = d_tmin_ = d_tmax_ = nullptr;
    d_out_t_ = d_out_prim_ = d_out_geom_ = d_out_u_ = d_out_v_ = d_out_hit_ = d_params_ = nullptr;
    cap_rays_ = cap_closest_rays_ = cap_any_rays_ = 0;
}

std::size_t CudaBackend::resident_device_bytes() const noexcept {
    return node_count_ * sizeof(rfc::BVHNode) + leaf_prims_count_ * sizeof(int32_t) +
           cap_rays_ * (8u * sizeof(float)) +
           cap_closest_rays_ * (3u * sizeof(float) + 2u * sizeof(int32_t)) +
           cap_any_rays_ * sizeof(uint8_t);
}

BuildStats CudaBackend::build(const float* vertices, std::size_t nv, const uint32_t* indices,
                              std::size_t nt, const uint32_t* geom_ids) {
    if (nt == 0 || nv == 0) throw std::invalid_argument("empty mesh");
    clear();

    // Upload shared triangle data.
    d_vertices_ = alloc_dev<float3>(nv, "vertices");
    d_indices_ = alloc_dev<uint3>(nt, "indices");
    d_geom_ids_ = alloc_dev<int32_t>(nt, "geom_ids");
    // Pack float3/uint3 copies (tight 12-byte elements).
    {
        std::vector<float3> v(nv);
        std::vector<uint3> ix(nt);
        std::vector<int32_t> g(nt);
        for (std::size_t i = 0; i < nv; ++i)
            v[i] = make_float3(vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2]);
        for (std::size_t i = 0; i < nt; ++i) {
            ix[i] = make_uint3(indices[i * 3], indices[i * 3 + 1], indices[i * 3 + 2]);
            g[i] = static_cast<int32_t>(geom_ids[i]);
        }
        CUDA_CHK(cudaMemcpy(d_vertices_, v.data(), nv * sizeof(float3), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_indices_, ix.data(), nt * sizeof(uint3), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_geom_ids_, g.data(), nt * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    const auto t0 = SteadyClock::now();
    BuildStats s = (config_.bvh_source == "embree")
                       ? build_embree(vertices, nv, indices, nt, geom_ids)
                       : build_lbvh(vertices, nv, indices, nt, geom_ids);
    const auto t1 = SteadyClock::now();
    s.device_init_time_s = device_init_time_s_;
    (void)t0;
    (void)t1;
    return s;
}

BuildStats CudaBackend::build_embree(const float* vertices, std::size_t nv,
                                     const uint32_t* indices, std::size_t nt,
                                     const uint32_t* geom_ids) {
    RTCDevice dev = rtcNewDevice(nullptr);
    if (!dev) throw std::runtime_error("rtcNewDevice failed for BVH export");

    EmbreeCollector collector(nt);
    // RTCBuildPrimitive is 32-byte aligned; std::vector only guarantees 16-byte alignment.
    auto* prims = static_cast<RTCBuildPrimitive*>(
        _aligned_malloc(nt * sizeof(RTCBuildPrimitive), 32));
    if (!prims) throw std::runtime_error("aligned malloc failed for BVH primitives");
    for (std::size_t i = 0; i < nt; ++i) {
        const uint32_t a = indices[i * 3], b = indices[i * 3 + 1], c = indices[i * 3 + 2];
        prims[i].lower_x = std::min({vertices[a * 3], vertices[b * 3], vertices[c * 3]});
        prims[i].lower_y = std::min({vertices[a * 3 + 1], vertices[b * 3 + 1], vertices[c * 3 + 1]});
        prims[i].lower_z = std::min({vertices[a * 3 + 2], vertices[b * 3 + 2], vertices[c * 3 + 2]});
        prims[i].upper_x = std::max({vertices[a * 3], vertices[b * 3], vertices[c * 3]});
        prims[i].upper_y = std::max({vertices[a * 3 + 1], vertices[b * 3 + 1], vertices[c * 3 + 1]});
        prims[i].upper_z = std::max({vertices[a * 3 + 2], vertices[b * 3 + 2], vertices[c * 3 + 2]});
        prims[i].geomID = geom_ids[i];
        prims[i].primID = static_cast<unsigned int>(i);
    }

    auto args = rtcDefaultBuildArguments();
    args.byteSize = sizeof(args);
    args.buildQuality = RTC_BUILD_QUALITY_MEDIUM;
    args.maxLeafSize = 32;
    args.bvh = rtcNewBVH(dev);
    args.primitives = prims;
    args.primitiveCount = nt;
    args.primitiveArrayCapacity = nt;
    args.createNode = embree_create_node;
    args.setNodeChildren = embree_set_children;
    args.setNodeBounds = embree_set_bounds;
    args.createLeaf = embree_create_leaf;
    args.userPtr = &collector;

    void* root_ptr = rtcBuildBVH(&args);
    if (!root_ptr) {
        rtcReleaseBVH(args.bvh);
        rtcReleaseDevice(dev);
        throw std::runtime_error("rtcBuildBVH failed");
    }
    collector.root = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(root_ptr) - 1);

    const uint32_t nodes_n = collector.node_count.load();
    const uint32_t leaves_n = collector.leaf_off.load();
    node_count_ = nodes_n;
    leaf_prims_count_ = leaves_n;
    d_nodes_ = alloc_dev<rfc::BVHNode>(nodes_n, "bvh nodes");
    d_leaf_prims_ = alloc_dev<int32_t>(leaves_n ? leaves_n : 1, "leaf prims");
    CUDA_CHK(cudaMemcpy(d_nodes_, collector.nodes.data(), nodes_n * sizeof(rfc::BVHNode),
                        cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_leaf_prims_, collector.leaf_prims.data(), leaves_n * sizeof(int32_t),
                        cudaMemcpyHostToDevice));

    scene_.nodes = static_cast<rfc::BVHNode*>(d_nodes_);
    scene_.node_count = nodes_n;
    scene_.root = collector.root;
    scene_.vertices = static_cast<float3*>(d_vertices_);
    scene_.indices = static_cast<uint3*>(d_indices_);
    scene_.geom_ids = static_cast<int32_t*>(d_geom_ids_);
    scene_.leaf_prims = static_cast<int32_t*>(d_leaf_prims_);
    scene_.num_triangles = static_cast<uint32_t>(nt);

    rtcReleaseBVH(args.bvh);
    rtcReleaseDevice(dev);
    _aligned_free(prims);

    last_build_stats_ = BuildStats{};
    last_build_stats_.num_vertices = nv;
    last_build_stats_.num_triangles = nt;
    last_build_stats_.accel_bytes = node_count_ * sizeof(rfc::BVHNode) + leaf_prims_count_ * 4;
    last_build_stats_.timing_method = "std::chrono::steady_clock";
    return last_build_stats_;
}

BuildStats CudaBackend::build_lbvh(const float* vertices, std::size_t nv, const uint32_t*,
                                   std::size_t nt, const uint32_t*) {
    const uint32_t n = static_cast<uint32_t>(nt);
    const uint32_t m = (n + config_.leaf_size - 1) / config_.leaf_size;
    const uint32_t m2 = next_pow2(m);

    // Device scratch.
    void* d_codes_a = alloc_dev<uint32_t>(n, "codes a");
    void* d_codes_b = alloc_dev<uint32_t>(n, "codes b");
    void* d_order_a = alloc_dev<uint32_t>(n, "order a");
    void* d_order_b = alloc_dev<uint32_t>(n, "order b");
    void* d_hist = alloc_dev<uint32_t>(1024, "hist");
    void* d_offset = alloc_dev<uint32_t>(1024, "offset");
    const uint32_t nodes_n = 2 * m2 - 1;
    d_nodes_ = alloc_dev<rfc::BVHNode>(nodes_n, "lbvh nodes");
    d_leaf_prims_ = d_order_a;  // reuse sorted order as leaf_prims

    // scene AABB (host).
    float3 mn = make_float3(1e30f, 1e30f, 1e30f), mx = make_float3(-1e30f, -1e30f, -1e30f);
    for (std::size_t i = 0; i < nv; ++i) {
        mn.x = std::min(mn.x, vertices[i * 3]);
        mn.y = std::min(mn.y, vertices[i * 3 + 1]);
        mn.z = std::min(mn.z, vertices[i * 3 + 2]);
        mx.x = std::max(mx.x, vertices[i * 3]);
        mx.y = std::max(mx.y, vertices[i * 3 + 1]);
        mx.z = std::max(mx.z, vertices[i * 3 + 2]);
    }

    ScopedEvent e0, e1;
    CUDA_CHK(cudaEventRecord(e0.ev, stream_));
    rfc_launch_lbvh_morton(static_cast<float3*>(d_vertices_), static_cast<uint3*>(d_indices_), n,
                           mn, mx, static_cast<uint32_t*>(d_codes_a), static_cast<uint32_t*>(d_order_a),
                           stream_);
    for (int pass = 0; pass < 3; ++pass) {
        CUDA_CHK(cudaMemset(d_hist, 0, 1024 * sizeof(uint32_t)));
        rfc_launch_radix_count(static_cast<uint32_t*>(d_codes_a), n, static_cast<uint32_t*>(d_hist),
                               pass * 10, stream_);
        // exclusive scan of hist (host, small)
        std::vector<uint32_t> hist(1024);
        CUDA_CHK(cudaMemcpy(hist.data(), d_hist, 1024 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t sum = 0;
        for (auto& h : hist) {
            const uint32_t c = h;
            h = sum;
            sum += c;
        }
        CUDA_CHK(cudaMemcpy(d_hist, hist.data(), 1024 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemset(d_offset, 0, 1024 * sizeof(uint32_t)));
        rfc_launch_radix_scatter(static_cast<uint32_t*>(d_codes_a), static_cast<uint32_t*>(d_order_a),
                                 n, static_cast<uint32_t*>(d_hist), static_cast<uint32_t*>(d_codes_b),
                                 static_cast<uint32_t*>(d_order_b), static_cast<uint32_t*>(d_offset),
                                 pass * 10, stream_);
        std::swap(d_codes_a, d_codes_b);
        std::swap(d_order_a, d_order_b);
    }
    // after 3 passes, sorted order in d_order_a, codes in d_codes_a.
    d_leaf_prims_ = d_order_a;
    rfc_launch_lbvh_build(static_cast<uint32_t*>(d_order_a), static_cast<uint3*>(d_indices_),
                          static_cast<float3*>(d_vertices_), n, m2, config_.leaf_size,
                          static_cast<rfc::BVHNode*>(d_nodes_), stream_);
    rfc_launch_lbvh_refit(m2, static_cast<rfc::BVHNode*>(d_nodes_), stream_);
    CUDA_CHK(cudaEventRecord(e1.ev, stream_));
    CUDA_CHK(cudaEventSynchronize(e1.ev));
    float ms = 0;
    CUDA_CHK(cudaEventElapsedTime(&ms, e0.ev, e1.ev));

    cudaFree(d_codes_b);
    cudaFree(d_order_b);
    cudaFree(d_hist);
    cudaFree(d_offset);

    node_count_ = nodes_n;
    leaf_prims_count_ = n;
    scene_.nodes = static_cast<rfc::BVHNode*>(d_nodes_);
    scene_.node_count = nodes_n;
    scene_.root = 0;
    scene_.vertices = static_cast<float3*>(d_vertices_);
    scene_.indices = static_cast<uint3*>(d_indices_);
    scene_.geom_ids = static_cast<int32_t*>(d_geom_ids_);
    scene_.leaf_prims = static_cast<int32_t*>(d_leaf_prims_);
    scene_.num_triangles = n;

    last_build_stats_ = BuildStats{};
    last_build_stats_.build_time_s = static_cast<double>(ms) * 1e-3;
    last_build_stats_.num_vertices = nv;
    last_build_stats_.num_triangles = nt;
    last_build_stats_.accel_bytes = node_count_ * sizeof(rfc::BVHNode) + leaf_prims_count_ * 4;
    last_build_stats_.timing_method = "cudaEventElapsedTime";
    return last_build_stats_;
}

void CudaBackend::ensure_ray_buffers(std::size_t n, bool closest) const {
    if (n == 0) return;
    if (n > cap_rays_) {
        if (d_origins_) cudaFree(d_origins_);
        if (d_directions_) cudaFree(d_directions_);
        if (d_tmin_) cudaFree(d_tmin_);
        if (d_tmax_) cudaFree(d_tmax_);
        cap_rays_ = 0;
        d_origins_ = alloc_dev<float>(n * 3, "origins");
        d_directions_ = alloc_dev<float>(n * 3, "directions");
        d_tmin_ = alloc_dev<float>(n, "tmin");
        d_tmax_ = alloc_dev<float>(n, "tmax");
        cap_rays_ = n;
    }
    if (closest && n > cap_closest_rays_) {
        if (d_out_t_) cudaFree(d_out_t_);
        if (d_out_prim_) cudaFree(d_out_prim_);
        if (d_out_geom_) cudaFree(d_out_geom_);
        if (d_out_u_) cudaFree(d_out_u_);
        if (d_out_v_) cudaFree(d_out_v_);
        cap_closest_rays_ = 0;
        d_out_t_ = alloc_dev<float>(n, "out_t");
        d_out_prim_ = alloc_dev<int32_t>(n, "out_prim");
        d_out_geom_ = alloc_dev<int32_t>(n, "out_geom");
        d_out_u_ = alloc_dev<float>(n, "out_u");
        d_out_v_ = alloc_dev<float>(n, "out_v");
        cap_closest_rays_ = n;
    }
    if (!closest && n > cap_any_rays_) {
        if (d_out_hit_) cudaFree(d_out_hit_);
        cap_any_rays_ = 0;
        d_out_hit_ = alloc_dev<uint8_t>(n, "out_hit");
        cap_any_rays_ = n;
    }
    if (!d_params_) d_params_ = alloc_dev<rfc::LaunchParams>(1, "params");
}

QueryStats CudaBackend::closest_hit(const RayBatchView& rays, ClosestHitView& out) const {
    if (!has_scene()) throw std::runtime_error("closest_hit before build");
    QueryStats st{};
    st.num_rays = rays.count;
    st.num_threads = 1;
    st.packet_size = (config_.scheduler == "wavefront") ? 2 : 1;
    st.query_type = "closest";
    st.timing_method = "cudaEventElapsedTime";
    if (rays.count == 0) { st.device_peak_bytes = resident_device_bytes(); return st; }

    const std::size_t max_chunk = std::min<std::size_t>(rays.count, config_.max_rays_per_launch);
    ensure_ray_buffers(max_chunk, true);

    ScopedEvent h2d0, h2d1, tr0, tr1, d2h0, d2h1;
    double trav_ms = 0, h2d_ms = 0, d2h_ms = 0;
    const auto t0 = SteadyClock::now();

    // wavefront scratch
    void* wf_scratch = nullptr;
    uint32_t wf_qmask = 0;
    if (config_.scheduler == "wavefront") {
        uint32_t cap = 1;
        while (cap < max_chunk * (scene_.node_count + 1u)) cap <<= 1;  // power-of-2 work queue, bounded per-ray by node_count
        wf_qmask = cap - 1;
        const std::size_t wf_bytes =
            cap * sizeof(rfc::WorkItem) + 2 * sizeof(uint32_t) + sizeof(int32_t) +
            max_chunk * (2 * sizeof(float) + 2 * sizeof(int32_t) + sizeof(uint32_t)) + 16;
        wf_scratch = alloc_dev<uint8_t>(wf_bytes, "wavefront scratch");
    }

    for (std::size_t off = 0; off < rays.count; off += max_chunk) {
        const std::size_t n = std::min(max_chunk, rays.count - off);
        rfc::LaunchParams h{};
        h.scene = scene_;
        h.origins = static_cast<const float*>(d_origins_);
        h.directions = static_cast<const float*>(d_directions_);
        h.tmin = static_cast<const float*>(d_tmin_);
        h.tmax = static_cast<const float*>(d_tmax_);
        h.out_t = static_cast<float*>(d_out_t_);
        h.out_prim = static_cast<int32_t*>(d_out_prim_);
        h.out_geom = static_cast<int32_t*>(d_out_geom_);
        h.out_u = static_cast<float*>(d_out_u_);
        h.out_v = static_cast<float*>(d_out_v_);
        h.num_rays = static_cast<uint32_t>(n);

        CUDA_CHK(cudaEventRecord(h2d0.ev, stream_));
        CUDA_CHK(cudaMemcpyAsync(d_origins_, rays.origins + off * 3, n * 3 * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
        CUDA_CHK(cudaMemcpyAsync(d_directions_, rays.directions + off * 3, n * 3 * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
        CUDA_CHK(cudaMemcpyAsync(d_tmin_, rays.tmin + off, n * sizeof(float), cudaMemcpyHostToDevice,
                                 stream_));
        CUDA_CHK(cudaMemcpyAsync(d_tmax_, rays.tmax + off, n * sizeof(float), cudaMemcpyHostToDevice,
                                 stream_));
        CUDA_CHK(cudaEventRecord(h2d1.ev, stream_));

        CUDA_CHK(cudaEventRecord(tr0.ev, stream_));
        if (config_.scheduler == "per_ray") {
            rfc_launch_per_ray_closest(h,
                                       static_cast<uint32_t>(n), stream_);
        } else {
            const int nblocks = 64;
            auto* wf = static_cast<uint8_t*>(wf_scratch);
            auto* queue = reinterpret_cast<rfc::WorkItem*>(wf);
            uint32_t* head = reinterpret_cast<uint32_t*>(wf + (wf_qmask + 1) * sizeof(rfc::WorkItem));
            uint32_t* tail = head + 1;
            int32_t* pending = reinterpret_cast<int32_t*>(tail + 1);
            float* best_t = reinterpret_cast<float*>(pending + 1);
            int32_t* best_prim = reinterpret_cast<int32_t*>(best_t + max_chunk);
            float* best_u = reinterpret_cast<float*>(best_prim + max_chunk);
            float* best_v = best_u + max_chunk;
            uint32_t* locks = reinterpret_cast<uint32_t*>(best_v + max_chunk);
            rfc_launch_wavefront_init(h, queue, head, tail, pending, best_t, best_prim, locks, nblocks,
                                      stream_);
            rfc_launch_wavefront_closest(h, queue, wf_qmask, head, tail, pending, best_t,
                                         best_prim, best_u, best_v, locks, nblocks, stream_);
        }
        CUDA_CHK(cudaEventRecord(tr1.ev, stream_));

        CUDA_CHK(cudaEventRecord(d2h0.ev, stream_));
        CUDA_CHK(cudaMemcpyAsync(out.t + off, d_out_t_, n * sizeof(float), cudaMemcpyDeviceToHost,
                                 stream_));
        CUDA_CHK(cudaMemcpyAsync(out.prim_id + off, d_out_prim_, n * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream_));
        CUDA_CHK(cudaMemcpyAsync(out.geom_id + off, d_out_geom_, n * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream_));
        CUDA_CHK(cudaMemcpyAsync(out.u + off, d_out_u_, n * sizeof(float), cudaMemcpyDeviceToHost,
                                 stream_));
        CUDA_CHK(cudaMemcpyAsync(out.v + off, d_out_v_, n * sizeof(float), cudaMemcpyDeviceToHost,
                                 stream_));
        CUDA_CHK(cudaEventRecord(d2h1.ev, stream_));
        CUDA_CHK(cudaStreamSynchronize(stream_));

        float a = 0, b = 0, c = 0;
        CUDA_CHK(cudaEventElapsedTime(&a, h2d0.ev, h2d1.ev));
        CUDA_CHK(cudaEventElapsedTime(&b, tr0.ev, tr1.ev));
        CUDA_CHK(cudaEventElapsedTime(&c, d2h0.ev, d2h1.ev));
        h2d_ms += a;
        trav_ms += b;
        d2h_ms += c;
    }
    st.traversal_time_s = trav_ms * 1e-3;
    st.h2d_time_s = h2d_ms * 1e-3;
    st.d2h_time_s = d2h_ms * 1e-3;
    st.end_to_end_time_s = elapsed_seconds(t0, SteadyClock::now());
    std::size_t hits = 0;
    for (std::size_t i = 0; i < rays.count; ++i) hits += (out.prim_id[i] >= 0);
    st.num_hits = hits;
    st.device_peak_bytes = resident_device_bytes();

    if (wf_scratch) cudaFree(wf_scratch);
    return st;
}

QueryStats CudaBackend::any_hit(const RayBatchView& rays, AnyHitView& out) const {
    if (!has_scene()) throw std::runtime_error("any_hit before build");
    QueryStats st{};
    st.num_rays = rays.count;
    st.num_threads = 1;
    st.packet_size = 1;
    st.query_type = "any";
    st.timing_method = "cudaEventElapsedTime";
    if (rays.count == 0) { st.device_peak_bytes = resident_device_bytes(); return st; }

    const std::size_t max_chunk = std::min<std::size_t>(rays.count, config_.max_rays_per_launch);
    ensure_ray_buffers(max_chunk, false);

    ScopedEvent h2d0, h2d1, tr0, tr1, d2h0, d2h1;
    double trav_ms = 0, h2d_ms = 0, d2h_ms = 0;
    const auto t0 = SteadyClock::now();

    for (std::size_t off = 0; off < rays.count; off += max_chunk) {
        const std::size_t n = std::min(max_chunk, rays.count - off);
        rfc::LaunchParams h{};
        h.scene = scene_;
        h.origins = static_cast<const float*>(d_origins_);
        h.directions = static_cast<const float*>(d_directions_);
        h.tmin = static_cast<const float*>(d_tmin_);
        h.tmax = static_cast<const float*>(d_tmax_);
        h.out_hit = static_cast<uint8_t*>(d_out_hit_);
        h.num_rays = static_cast<uint32_t>(n);

        CUDA_CHK(cudaEventRecord(h2d0.ev, stream_));
        CUDA_CHK(cudaMemcpyAsync(d_origins_, rays.origins + off * 3, n * 3 * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
        CUDA_CHK(cudaMemcpyAsync(d_directions_, rays.directions + off * 3, n * 3 * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
        CUDA_CHK(cudaMemcpyAsync(d_tmin_, rays.tmin + off, n * sizeof(float), cudaMemcpyHostToDevice,
                                 stream_));
        CUDA_CHK(cudaMemcpyAsync(d_tmax_, rays.tmax + off, n * sizeof(float), cudaMemcpyHostToDevice,
                                 stream_));
        CUDA_CHK(cudaEventRecord(h2d1.ev, stream_));
        CUDA_CHK(cudaEventRecord(tr0.ev, stream_));
        rfc_launch_per_ray_any(h, static_cast<uint32_t>(n),
                               stream_);
        CUDA_CHK(cudaEventRecord(tr1.ev, stream_));
        CUDA_CHK(cudaEventRecord(d2h0.ev, stream_));
        CUDA_CHK(cudaMemcpyAsync(out.hit + off, d_out_hit_, n, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHK(cudaEventRecord(d2h1.ev, stream_));
        CUDA_CHK(cudaStreamSynchronize(stream_));

        float a = 0, b = 0, c = 0;
        CUDA_CHK(cudaEventElapsedTime(&a, h2d0.ev, h2d1.ev));
        CUDA_CHK(cudaEventElapsedTime(&b, tr0.ev, tr1.ev));
        CUDA_CHK(cudaEventElapsedTime(&c, d2h0.ev, d2h1.ev));
        h2d_ms += a;
        trav_ms += b;
        d2h_ms += c;
    }
    st.traversal_time_s = trav_ms * 1e-3;
    st.h2d_time_s = h2d_ms * 1e-3;
    st.d2h_time_s = d2h_ms * 1e-3;
    st.end_to_end_time_s = elapsed_seconds(t0, SteadyClock::now());
    std::size_t hits = 0;
    for (std::size_t i = 0; i < rays.count; ++i) hits += (out.hit[i] != 0);
    st.num_hits = hits;
    st.device_peak_bytes = resident_device_bytes();
    return st;
}

Capabilities CudaBackend::capabilities() const {
    Capabilities c{};
    c.backend_name = "cuda";
    c.backend_version = "custom";
    c.device_type = "gpu";
    c.precision = "fp32";
    c.two_sided = true;
    c.watertight = false;  // Möller-Trumbore on shared edges is not watertight (V-G-07 reported)
    c.supports_closest_hit = true;
    c.supports_any_hit = true;
    c.supports_packet_rays = false;
    c.supports_analytic_spheres = false;
    c.max_threads = 1;
    std::ostringstream o;
    o << "device=" << device_name_ << ", cc=" << cc_major_ << "." << cc_minor_
      << ", bvh=" << config_.bvh_source << ", scheduler=" << config_.scheduler
      << ", leaf_size=" << config_.leaf_size;
    c.detail = o.str();
    return c;
}

}  // namespace rftrace