#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "optix/optix_backend.hpp"

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "optix/params.hpp"
#include "optix_any_ir.hpp"
#include "optix_closest_ir.hpp"

namespace rftrace {

namespace {

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        const cudaError_t err_ = (call);                                                     \
        if (err_ != cudaSuccess) {                                                           \
            throw std::runtime_error(std::string("CUDA error in ") + #call + ": " +          \
                                     cudaGetErrorString(err_));                              \
        }                                                                                    \
    } while (0)

#define OPTIX_CHECK(call)                                                                    \
    do {                                                                                     \
        const OptixResult res_ = (call);                                                     \
        if (res_ != OPTIX_SUCCESS) {                                                         \
            throw std::runtime_error(std::string("OptiX error in ") + #call + ": " +         \
                                     optixGetErrorName(res_) + " (" +                        \
                                     optixGetErrorString(res_) + ")");                       \
        }                                                                                    \
    } while (0)

#define OPTIX_CHECK_LOG(call, log_buf)                                                       \
    do {                                                                                     \
        const OptixResult res_ = (call);                                                     \
        if (res_ != OPTIX_SUCCESS) {                                                         \
            std::ostringstream oss_;                                                         \
            oss_ << "OptiX error in " << #call << ": " << optixGetErrorName(res_) << " ("    \
                 << optixGetErrorString(res_) << ")";                                        \
            if (!(log_buf).empty()) oss_ << "\nLog:\n" << (log_buf);                         \
            throw std::runtime_error(oss_.str());                                            \
        }                                                                                    \
    } while (0)

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) EmptySbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

void optix_log_callback(unsigned int level, const char* tag, const char* msg, void*) {
    if (level <= 1) {
        std::fprintf(stderr, "[optix][%u][%s] %s\n", level, tag ? tag : "", msg ? msg : "");
    }
}

unsigned int parse_build_flags(const std::string& pref, bool compact) {
    unsigned int flags = OPTIX_BUILD_FLAG_NONE;
    if (pref == "fast_trace") {
        flags |= OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    } else if (pref == "fast_build") {
        flags |= OPTIX_BUILD_FLAG_PREFER_FAST_BUILD;
    } else if (pref != "none") {
        throw std::invalid_argument(
            "OptiX build_preference must be 'fast_trace', 'fast_build', or 'none', got: " + pref);
    }
    if (compact) flags |= OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    return flags;
}

void cuda_free_ptr(CUdeviceptr& ptr) noexcept {
    if (ptr != 0) {
        cudaFree(reinterpret_cast<void*>(ptr));
        ptr = 0;
    }
}

std::size_t cuda_free_bytes() {
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    return free_b;
}

template <typename T>
CUdeviceptr alloc_device_array(std::size_t count, const char* label) {
    if (count == 0) return 0;
    const std::size_t bytes = count * sizeof(T);
    void* p = nullptr;
    const cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMalloc failed for ") + label + " (" +
                                 std::to_string(bytes) + " B): " + cudaGetErrorString(err));
    }
    return reinterpret_cast<CUdeviceptr>(p);
}

struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;
    ScopedCudaEvent() { CUDA_CHECK(cudaEventCreate(&ev)); }
    ~ScopedCudaEvent() {
        if (ev) cudaEventDestroy(ev);
    }
    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

}  // namespace

OptiXBackend::OptiXBackend(const OptiXConfig& config) : config_(config) {
    (void)parse_build_flags(config_.build_preference, config_.compact);
    if (config_.max_rays_per_launch == 0) {
        throw std::invalid_argument("max_rays_per_launch must be >= 1");
    }
    if (config_.ray_budget_bytes < 1024) {
        throw std::invalid_argument("ray_budget_bytes must be >= 1024");
    }

    const auto t0 = SteadyClock::now();

    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) {
        throw std::runtime_error("no CUDA devices available for OptiXBackend");
    }
    CUDA_CHECK(cudaGetDevice(&device_id_));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id_));
    device_name_ = prop.name;
    cc_major_ = prop.major;
    cc_minor_ = prop.minor;

    CUDA_CHECK(cudaFree(nullptr));  // initialize primary CUDA context
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

    OPTIX_CHECK(optixInit());

    OptixDeviceContextOptions ctx_opts{};
    ctx_opts.logCallbackFunction = optix_log_callback;
    ctx_opts.logCallbackLevel = config_.validation_mode ? 3 : 1;
    ctx_opts.validationMode = config_.validation_mode
                                  ? OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL
                                  : OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF;
    OPTIX_CHECK(optixDeviceContextCreate(nullptr, &ctx_opts, &context_));
    OPTIX_CHECK(optixDeviceContextGetProperty(context_, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION,
                                              &rtcore_version_, sizeof(rtcore_version_)));

    try {
        init_pipelines();
    } catch (...) {
        destroy_pipeline(any_pb_);
        destroy_pipeline(closest_pb_);
        if (context_) {
            optixDeviceContextDestroy(context_);
            context_ = nullptr;
        }
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        throw;
    }

    const auto t1 = SteadyClock::now();
    device_init_time_s_ = elapsed_seconds(t0, t1);
}

OptiXBackend::~OptiXBackend() {
    clear();
    destroy_pipeline(any_pb_);
    destroy_pipeline(closest_pb_);
    if (context_) {
        optixDeviceContextDestroy(context_);
        context_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void OptiXBackend::init_pipelines() {
    OptixModuleCompileOptions mod_opts{};
    mod_opts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mod_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mod_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineLinkOptions link_opts{};
    link_opts.maxTraceDepth = 1;

    // 1. Closest-hit pipeline (5 payload registers: t, prim_id, geom_id, u, v).
    {
        OptixPipelineCompileOptions pipe_opts{};
        pipe_opts.usesMotionBlur = 0;
        pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipe_opts.numPayloadValues = 5;
        pipe_opts.numAttributeValues = 2;
        pipe_opts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipe_opts.pipelineLaunchParamsVariableName = "params";
        pipe_opts.pipelineLaunchParamsSizeInBytes = sizeof(rftrace_optix::LaunchParams);
        pipe_opts.usesPrimitiveTypeFlags =
            static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);

        std::string log(4096, '\0');
        std::size_t log_sz = log.size();
        OPTIX_CHECK_LOG(optixModuleCreate(
                            context_, &mod_opts, &pipe_opts,
                            reinterpret_cast<const char*>(rftrace_optix::OPTIX_CLOSEST_IR),
                            rftrace_optix::OPTIX_CLOSEST_IR_size, log.data(), &log_sz,
                            &closest_pb_.module),
                        log);

        const OptixProgramGroupOptions pg_opts{};
        OptixProgramGroupDesc rg_desc{};
        rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        rg_desc.raygen.module = closest_pb_.module;
        rg_desc.raygen.entryFunctionName = "__raygen__closest";
        log_sz = log.size();
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &rg_desc, 1, &pg_opts, log.data(),
                                                &log_sz, &closest_pb_.pg_raygen),
                        log);

        OptixProgramGroupDesc ms_desc{};
        ms_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        ms_desc.miss.module = closest_pb_.module;
        ms_desc.miss.entryFunctionName = "__miss__closest";
        log_sz = log.size();
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &ms_desc, 1, &pg_opts, log.data(),
                                                &log_sz, &closest_pb_.pg_miss),
                        log);

        OptixProgramGroupDesc hg_desc{};
        hg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        hg_desc.hitgroup.moduleCH = closest_pb_.module;
        hg_desc.hitgroup.entryFunctionNameCH = "__closesthit__closest";
        log_sz = log.size();
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &hg_desc, 1, &pg_opts, log.data(),
                                                &log_sz, &closest_pb_.pg_hitgroup),
                        log);

        OptixProgramGroup pgs[3] = {closest_pb_.pg_raygen, closest_pb_.pg_miss,
                                    closest_pb_.pg_hitgroup};
        log_sz = log.size();
        OPTIX_CHECK_LOG(optixPipelineCreate(context_, &pipe_opts, &link_opts, pgs, 3, log.data(),
                                            &log_sz, &closest_pb_.pipeline),
                        log);
        OPTIX_CHECK(optixPipelineSetStackSizeFromCallDepths(closest_pb_.pipeline, 1, 0, 0, 0, 1));

        EmptySbtRecord rg_rec{}, ms_rec{}, hg_rec{};
        OPTIX_CHECK(optixSbtRecordPackHeader(closest_pb_.pg_raygen, &rg_rec));
        OPTIX_CHECK(optixSbtRecordPackHeader(closest_pb_.pg_miss, &ms_rec));
        OPTIX_CHECK(optixSbtRecordPackHeader(closest_pb_.pg_hitgroup, &hg_rec));
        closest_pb_.d_raygen_rec = alloc_device_array<EmptySbtRecord>(1, "closest sbt raygen");
        closest_pb_.d_miss_rec = alloc_device_array<EmptySbtRecord>(1, "closest sbt miss");
        closest_pb_.d_hitgroup_rec = alloc_device_array<EmptySbtRecord>(1, "closest sbt hitgroup");
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(closest_pb_.d_raygen_rec), &rg_rec,
                              sizeof(rg_rec), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(closest_pb_.d_miss_rec), &ms_rec,
                              sizeof(ms_rec), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(closest_pb_.d_hitgroup_rec), &hg_rec,
                              sizeof(hg_rec), cudaMemcpyHostToDevice));
        closest_pb_.sbt.raygenRecord = closest_pb_.d_raygen_rec;
        closest_pb_.sbt.missRecordBase = closest_pb_.d_miss_rec;
        closest_pb_.sbt.missRecordStrideInBytes = sizeof(EmptySbtRecord);
        closest_pb_.sbt.missRecordCount = 1;
        closest_pb_.sbt.hitgroupRecordBase = closest_pb_.d_hitgroup_rec;
        closest_pb_.sbt.hitgroupRecordStrideInBytes = sizeof(EmptySbtRecord);
        closest_pb_.sbt.hitgroupRecordCount = 1;
    }

    // 2. Any-hit / occlusion pipeline (1 payload register: hit flag).
    {
        OptixPipelineCompileOptions pipe_opts{};
        pipe_opts.usesMotionBlur = 0;
        pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipe_opts.numPayloadValues = 1;
        pipe_opts.numAttributeValues = 2;
        pipe_opts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipe_opts.pipelineLaunchParamsVariableName = "params";
        pipe_opts.pipelineLaunchParamsSizeInBytes = sizeof(rftrace_optix::LaunchParams);
        pipe_opts.usesPrimitiveTypeFlags =
            static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);

        std::string log(4096, '\0');
        std::size_t log_sz = log.size();
        OPTIX_CHECK_LOG(optixModuleCreate(
                            context_, &mod_opts, &pipe_opts,
                            reinterpret_cast<const char*>(rftrace_optix::OPTIX_ANY_IR),
                            rftrace_optix::OPTIX_ANY_IR_size, log.data(), &log_sz,
                            &any_pb_.module),
                        log);

        const OptixProgramGroupOptions pg_opts{};
        OptixProgramGroupDesc rg_desc{};
        rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        rg_desc.raygen.module = any_pb_.module;
        rg_desc.raygen.entryFunctionName = "__raygen__any";
        log_sz = log.size();
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &rg_desc, 1, &pg_opts, log.data(),
                                                &log_sz, &any_pb_.pg_raygen),
                        log);

        OptixProgramGroupDesc ms_desc{};
        ms_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        ms_desc.miss.module = any_pb_.module;
        ms_desc.miss.entryFunctionName = "__miss__any";
        log_sz = log.size();
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &ms_desc, 1, &pg_opts, log.data(),
                                                &log_sz, &any_pb_.pg_miss),
                        log);

        OptixProgramGroupDesc hg_desc{};
        hg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;  // empty hitgroup (CH/AH disabled)
        log_sz = log.size();
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &hg_desc, 1, &pg_opts, log.data(),
                                                &log_sz, &any_pb_.pg_hitgroup),
                        log);

        OptixProgramGroup pgs[3] = {any_pb_.pg_raygen, any_pb_.pg_miss, any_pb_.pg_hitgroup};
        log_sz = log.size();
        OPTIX_CHECK_LOG(optixPipelineCreate(context_, &pipe_opts, &link_opts, pgs, 3, log.data(),
                                            &log_sz, &any_pb_.pipeline),
                        log);
        OPTIX_CHECK(optixPipelineSetStackSizeFromCallDepths(any_pb_.pipeline, 1, 0, 0, 0, 1));

        EmptySbtRecord rg_rec{}, ms_rec{}, hg_rec{};
        OPTIX_CHECK(optixSbtRecordPackHeader(any_pb_.pg_raygen, &rg_rec));
        OPTIX_CHECK(optixSbtRecordPackHeader(any_pb_.pg_miss, &ms_rec));
        OPTIX_CHECK(optixSbtRecordPackHeader(any_pb_.pg_hitgroup, &hg_rec));
        any_pb_.d_raygen_rec = alloc_device_array<EmptySbtRecord>(1, "any sbt raygen");
        any_pb_.d_miss_rec = alloc_device_array<EmptySbtRecord>(1, "any sbt miss");
        any_pb_.d_hitgroup_rec = alloc_device_array<EmptySbtRecord>(1, "any sbt hitgroup");
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(any_pb_.d_raygen_rec), &rg_rec,
                              sizeof(rg_rec), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(any_pb_.d_miss_rec), &ms_rec, sizeof(ms_rec),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(any_pb_.d_hitgroup_rec), &hg_rec,
                              sizeof(hg_rec), cudaMemcpyHostToDevice));
        any_pb_.sbt.raygenRecord = any_pb_.d_raygen_rec;
        any_pb_.sbt.missRecordBase = any_pb_.d_miss_rec;
        any_pb_.sbt.missRecordStrideInBytes = sizeof(EmptySbtRecord);
        any_pb_.sbt.missRecordCount = 1;
        any_pb_.sbt.hitgroupRecordBase = any_pb_.d_hitgroup_rec;
        any_pb_.sbt.hitgroupRecordStrideInBytes = sizeof(EmptySbtRecord);
        any_pb_.sbt.hitgroupRecordCount = 1;
    }
}

void OptiXBackend::destroy_pipeline(PipelineBundle& pb) {
    cuda_free_ptr(pb.d_hitgroup_rec);
    cuda_free_ptr(pb.d_miss_rec);
    cuda_free_ptr(pb.d_raygen_rec);
    pb.sbt = {};
    if (pb.pipeline) {
        optixPipelineDestroy(pb.pipeline);
        pb.pipeline = nullptr;
    }
    if (pb.pg_hitgroup) {
        optixProgramGroupDestroy(pb.pg_hitgroup);
        pb.pg_hitgroup = nullptr;
    }
    if (pb.pg_miss) {
        optixProgramGroupDestroy(pb.pg_miss);
        pb.pg_miss = nullptr;
    }
    if (pb.pg_raygen) {
        optixProgramGroupDestroy(pb.pg_raygen);
        pb.pg_raygen = nullptr;
    }
    if (pb.module) {
        optixModuleDestroy(pb.module);
        pb.module = nullptr;
    }
}

void OptiXBackend::release_ray_buffers() {
    cuda_free_ptr(d_origins_);
    cuda_free_ptr(d_directions_);
    cuda_free_ptr(d_tmin_);
    cuda_free_ptr(d_tmax_);
    cuda_free_ptr(d_out_t_);
    cuda_free_ptr(d_out_prim_);
    cuda_free_ptr(d_out_geom_);
    cuda_free_ptr(d_out_u_);
    cuda_free_ptr(d_out_v_);
    cuda_free_ptr(d_out_hit_);
    cuda_free_ptr(d_params_);
    cap_rays_ = 0;
    cap_closest_rays_ = 0;
    cap_any_rays_ = 0;
}

void OptiXBackend::clear() {
    if (stream_) cudaStreamSynchronize(stream_);
    release_ray_buffers();
    cuda_free_ptr(d_gas_);
    cuda_free_ptr(d_geom_ids_);
    gas_handle_ = 0;
    gas_bytes_ = 0;
    geom_ids_bytes_ = 0;
}

std::size_t OptiXBackend::resident_device_bytes() const noexcept {
    std::size_t total = gas_bytes_ + geom_ids_bytes_;
    if (cap_rays_ > 0) total += cap_rays_ * (8u * sizeof(float));
    if (cap_closest_rays_ > 0) {
        total += cap_closest_rays_ * (3u * sizeof(float) + 2u * sizeof(int32_t));
    }
    if (cap_any_rays_ > 0) total += cap_any_rays_ * sizeof(uint8_t);
    if (d_params_ != 0) total += sizeof(rftrace_optix::LaunchParams);
    return total;
}

BuildStats OptiXBackend::build(const float* vertices,
                               std::size_t num_vertices,
                               const uint32_t* indices,
                               std::size_t num_triangles,
                               const uint32_t* geom_ids) {
    if (!vertices || !indices || !geom_ids) {
        throw std::invalid_argument("null pointer passed to OptiXBackend::build");
    }
    if (num_vertices == 0 || num_triangles == 0) {
        throw std::invalid_argument("OptiXBackend::build requires non-empty vertices and triangles");
    }
    if (num_triangles > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()) ||
        num_vertices > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument("mesh size exceeds 32-bit index range");
    }
    for (std::size_t i = 0; i < num_triangles * 3; ++i) {
        if (indices[i] >= num_vertices) {
            throw std::invalid_argument("triangle vertex index out of bounds");
        }
    }

    clear();

    const std::size_t vert_bytes = num_vertices * 3 * sizeof(float);
    const std::size_t idx_bytes = num_triangles * 3 * sizeof(uint32_t);
    const std::size_t gid_bytes = num_triangles * sizeof(int32_t);
    const std::size_t free_before = cuda_free_bytes();
    const std::size_t vram_cap =
        config_.max_vram_bytes > 0 ? std::min(config_.max_vram_bytes, free_before) : free_before;

    if (vert_bytes + idx_bytes + gid_bytes > vram_cap) {
        throw std::runtime_error("geometry buffers exceed available/budgeted VRAM");
    }

    CUdeviceptr d_verts = 0;
    CUdeviceptr d_indices = 0;
    CUdeviceptr d_temp = 0;
    CUdeviceptr d_compacted_size = 0;
    CUdeviceptr d_uncompacted = 0;

    auto cleanup_build_temps = [&]() noexcept {
        cuda_free_ptr(d_temp);
        cuda_free_ptr(d_compacted_size);
        cuda_free_ptr(d_uncompacted);
        cuda_free_ptr(d_indices);
        cuda_free_ptr(d_verts);
    };

    try {
        // 1. Upload geometry buffers (H2D).
        const auto t_up0 = SteadyClock::now();
        d_verts = alloc_device_array<float>(num_vertices * 3, "gas vertices");
        d_indices = alloc_device_array<uint32_t>(num_triangles * 3, "gas indices");
        d_geom_ids_ = alloc_device_array<int32_t>(num_triangles, "geom_ids");
        geom_ids_bytes_ = gid_bytes;

        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_verts), vertices, vert_bytes,
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_indices), indices, idx_bytes,
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_geom_ids_), geom_ids, gid_bytes,
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        const auto t_up1 = SteadyClock::now();

        // 2. Describe single two-sided triangle build input (any-hit & face culling disabled).
        const unsigned int tri_flags[1] = {
            OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING
        };
        OptixBuildInput build_input{};
        build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        build_input.triangleArray.vertexBuffers = &d_verts;
        build_input.triangleArray.numVertices = static_cast<unsigned int>(num_vertices);
        build_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        build_input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
        build_input.triangleArray.indexBuffer = d_indices;
        build_input.triangleArray.numIndexTriplets = static_cast<unsigned int>(num_triangles);
        build_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        build_input.triangleArray.indexStrideInBytes = 3 * sizeof(uint32_t);
        build_input.triangleArray.flags = tri_flags;
        build_input.triangleArray.numSbtRecords = 1;

        OptixAccelBuildOptions accel_opts{};
        accel_opts.buildFlags = parse_build_flags(config_.build_preference, config_.compact);
        accel_opts.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes sizes{};
        OPTIX_CHECK(optixAccelComputeMemoryUsage(context_, &accel_opts, &build_input, 1, &sizes));

        const std::size_t build_needed =
            vert_bytes + idx_bytes + gid_bytes + sizes.tempSizeInBytes + sizes.outputSizeInBytes;
        const std::size_t cur_free = cuda_free_bytes();
        const std::size_t limit =
            config_.max_vram_bytes > 0
                ? std::min(cur_free, config_.max_vram_bytes > (vert_bytes + idx_bytes + gid_bytes)
                                         ? config_.max_vram_bytes - (vert_bytes + idx_bytes + gid_bytes)
                                         : 0)
                : cur_free;
        if (sizes.tempSizeInBytes + sizes.outputSizeInBytes > limit) {
            throw std::runtime_error(
                "OptiX GAS build memory (" +
                std::to_string((build_needed) / (1024 * 1024)) +
                " MiB) exceeds available/budgeted VRAM");
        }

        d_temp = alloc_device_array<uint8_t>(sizes.tempSizeInBytes, "gas temp");
        d_uncompacted = alloc_device_array<uint8_t>(sizes.outputSizeInBytes, "gas output");

        std::size_t peak_bytes =
            vert_bytes + idx_bytes + gid_bytes + sizes.tempSizeInBytes + sizes.outputSizeInBytes;

        ScopedCudaEvent ev_start, ev_stop;
        CUDA_CHECK(cudaEventRecord(ev_start.ev, stream_));

        if (config_.compact) {
            d_compacted_size = alloc_device_array<uint64_t>(1, "compacted size");
            OptixAccelEmitDesc emit_desc{};
            emit_desc.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
            emit_desc.result = d_compacted_size;
            OPTIX_CHECK(optixAccelBuild(context_, stream_, &accel_opts, &build_input, 1, d_temp,
                                        sizes.tempSizeInBytes, d_uncompacted,
                                        sizes.outputSizeInBytes, &gas_handle_, &emit_desc, 1));
            uint64_t compacted_bytes = 0;
            CUDA_CHECK(cudaMemcpyAsync(&compacted_bytes,
                                       reinterpret_cast<void*>(d_compacted_size),
                                       sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cuda_free_ptr(d_compacted_size);
            cuda_free_ptr(d_temp);
            // Vertex & index buffers are no longer needed once optixAccelBuild completes.
            cuda_free_ptr(d_indices);
            cuda_free_ptr(d_verts);

            if (compacted_bytes > 0 && compacted_bytes < sizes.outputSizeInBytes) {
                const std::size_t during_compact =
                    gid_bytes + sizes.outputSizeInBytes + compacted_bytes;
                peak_bytes = std::max(peak_bytes, during_compact);
                d_gas_ = alloc_device_array<uint8_t>(compacted_bytes, "compacted gas");
                OptixTraversableHandle compacted_handle = 0;
                OPTIX_CHECK(optixAccelCompact(context_, stream_, gas_handle_, d_gas_,
                                              compacted_bytes, &compacted_handle));
                gas_handle_ = compacted_handle;
                gas_bytes_ = static_cast<std::size_t>(compacted_bytes);
                cuda_free_ptr(d_uncompacted);
            } else {
                d_gas_ = d_uncompacted;
                d_uncompacted = 0;
                gas_bytes_ = sizes.outputSizeInBytes;
            }
        } else {
            OPTIX_CHECK(optixAccelBuild(context_, stream_, &accel_opts, &build_input, 1, d_temp,
                                        sizes.tempSizeInBytes, d_uncompacted,
                                        sizes.outputSizeInBytes, &gas_handle_, nullptr, 0));
            d_gas_ = d_uncompacted;
            d_uncompacted = 0;
            gas_bytes_ = sizes.outputSizeInBytes;
        }

        CUDA_CHECK(cudaEventRecord(ev_stop.ev, stream_));
        CUDA_CHECK(cudaEventSynchronize(ev_stop.ev));
        float build_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&build_ms, ev_start.ev, ev_stop.ev));

        cleanup_build_temps();

        last_build_stats_ = BuildStats{};
        last_build_stats_.build_time_s = static_cast<double>(build_ms) * 1e-3;
        last_build_stats_.upload_time_s = elapsed_seconds(t_up0, t_up1);
        last_build_stats_.device_init_time_s = device_init_time_s_;
        last_build_stats_.accel_bytes = gas_bytes_;
        last_build_stats_.peak_build_bytes = peak_bytes;
        last_build_stats_.num_vertices = num_vertices;
        last_build_stats_.num_triangles = num_triangles;
        last_build_stats_.timing_method = "cudaEventElapsedTime";
        return last_build_stats_;
    } catch (...) {
        cleanup_build_temps();
        clear();
        throw;
    }
}

void OptiXBackend::ensure_ray_buffers(std::size_t batch_rays, bool need_closest) const {
    if (batch_rays == 0) return;

    const std::size_t bytes_per_ray =
        need_closest ? (11u * sizeof(float) + 2u * sizeof(int32_t)) : (8u * sizeof(float) + 1u);
    const std::size_t need_bytes = batch_rays * bytes_per_ray + sizeof(rftrace_optix::LaunchParams);
    if (config_.max_vram_bytes > 0 &&
        gas_bytes_ + geom_ids_bytes_ + need_bytes > config_.max_vram_bytes) {
        throw std::runtime_error("ray staging buffers exceed max_vram_bytes");
    }

    if (d_params_ == 0) {
        d_params_ = alloc_device_array<rftrace_optix::LaunchParams>(1, "launch params");
    }
    if (batch_rays > cap_rays_) {
        cuda_free_ptr(d_origins_);
        cuda_free_ptr(d_directions_);
        cuda_free_ptr(d_tmin_);
        cuda_free_ptr(d_tmax_);
        cap_rays_ = 0;
        d_origins_ = alloc_device_array<float>(batch_rays * 3, "ray origins");
        d_directions_ = alloc_device_array<float>(batch_rays * 3, "ray directions");
        d_tmin_ = alloc_device_array<float>(batch_rays, "ray tmin");
        d_tmax_ = alloc_device_array<float>(batch_rays, "ray tmax");
        cap_rays_ = batch_rays;
    }
    if (need_closest && batch_rays > cap_closest_rays_) {
        cuda_free_ptr(d_out_t_);
        cuda_free_ptr(d_out_prim_);
        cuda_free_ptr(d_out_geom_);
        cuda_free_ptr(d_out_u_);
        cuda_free_ptr(d_out_v_);
        cap_closest_rays_ = 0;
        d_out_t_ = alloc_device_array<float>(batch_rays, "hit t");
        d_out_prim_ = alloc_device_array<int32_t>(batch_rays, "hit prim_id");
        d_out_geom_ = alloc_device_array<int32_t>(batch_rays, "hit geom_id");
        d_out_u_ = alloc_device_array<float>(batch_rays, "hit u");
        d_out_v_ = alloc_device_array<float>(batch_rays, "hit v");
        cap_closest_rays_ = batch_rays;
    }
    if (!need_closest && batch_rays > cap_any_rays_) {
        cuda_free_ptr(d_out_hit_);
        cap_any_rays_ = 0;
        d_out_hit_ = alloc_device_array<uint8_t>(batch_rays, "any hit mask");
        cap_any_rays_ = batch_rays;
    }
}

QueryStats OptiXBackend::closest_hit(const RayBatchView& rays, ClosestHitView& out) const {
    if (gas_handle_ == 0) {
        throw std::runtime_error("OptiXBackend::closest_hit called before build()");
    }

    QueryStats stats{};
    stats.num_rays = rays.count;
    stats.num_threads = 1;
    stats.packet_size = 1;
    stats.query_type = "closest";
    stats.timing_method = "cudaEventElapsedTime";

    if (rays.count == 0) {
        stats.device_peak_bytes = resident_device_bytes();
        return stats;
    }

    constexpr std::size_t kBytesPerRay = 32u + 20u;
    const std::size_t budget_rays = std::max<std::size_t>(1, config_.ray_budget_bytes / kBytesPerRay);
    const std::size_t max_chunk =
        std::min({rays.count, config_.max_rays_per_launch, budget_rays});

    ensure_ray_buffers(max_chunk, true);

    ScopedCudaEvent ev_h2d0, ev_h2d1, ev_tr0, ev_tr1, ev_d2h0, ev_d2h1;
    double trav_ms_sum = 0.0;
    double h2d_ms_sum = 0.0;
    double d2h_ms_sum = 0.0;

    const auto t_e2e0 = SteadyClock::now();
    for (std::size_t offset = 0; offset < rays.count; offset += max_chunk) {
        const std::size_t n = std::min(max_chunk, rays.count - offset);

        rftrace_optix::LaunchParams h_params{};
        h_params.traversable = gas_handle_;
        h_params.origins = reinterpret_cast<const float*>(d_origins_);
        h_params.directions = reinterpret_cast<const float*>(d_directions_);
        h_params.tmin = reinterpret_cast<const float*>(d_tmin_);
        h_params.tmax = reinterpret_cast<const float*>(d_tmax_);
        h_params.out_t = reinterpret_cast<float*>(d_out_t_);
        h_params.out_prim_id = reinterpret_cast<int32_t*>(d_out_prim_);
        h_params.out_geom_id = reinterpret_cast<int32_t*>(d_out_geom_);
        h_params.out_u = reinterpret_cast<float*>(d_out_u_);
        h_params.out_v = reinterpret_cast<float*>(d_out_v_);
        h_params.geom_ids = reinterpret_cast<const int32_t*>(d_geom_ids_);
        h_params.out_hit = nullptr;
        h_params.num_rays = static_cast<unsigned int>(n);

        CUDA_CHECK(cudaEventRecord(ev_h2d0.ev, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_origins_),
                                   rays.origins + offset * 3, n * 3 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_directions_),
                                   rays.directions + offset * 3, n * 3 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_tmin_), rays.tmin + offset,
                                   n * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_tmax_), rays.tmax + offset,
                                   n * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_params_), &h_params,
                                   sizeof(h_params), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(ev_h2d1.ev, stream_));

        CUDA_CHECK(cudaEventRecord(ev_tr0.ev, stream_));
        OPTIX_CHECK(optixLaunch(closest_pb_.pipeline, stream_, d_params_, sizeof(h_params),
                                &closest_pb_.sbt, static_cast<unsigned int>(n), 1u, 1u));
        CUDA_CHECK(cudaEventRecord(ev_tr1.ev, stream_));

        CUDA_CHECK(cudaEventRecord(ev_d2h0.ev, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out.t + offset, reinterpret_cast<void*>(d_out_t_),
                                   n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out.prim_id + offset, reinterpret_cast<void*>(d_out_prim_),
                                   n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out.geom_id + offset, reinterpret_cast<void*>(d_out_geom_),
                                   n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out.u + offset, reinterpret_cast<void*>(d_out_u_),
                                   n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out.v + offset, reinterpret_cast<void*>(d_out_v_),
                                   n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaEventRecord(ev_d2h1.ev, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        float h2d_ms = 0.0f, tr_ms = 0.0f, d2h_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_h2d0.ev, ev_h2d1.ev));
        CUDA_CHECK(cudaEventElapsedTime(&tr_ms, ev_tr0.ev, ev_tr1.ev));
        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, ev_d2h0.ev, ev_d2h1.ev));
        h2d_ms_sum += h2d_ms;
        trav_ms_sum += tr_ms;
        d2h_ms_sum += d2h_ms;
    }
    const auto t_e2e1 = SteadyClock::now();

    // Count hits outside timed GPU/transfer window to avoid atomic contention or CPU poll skew.
    std::size_t hits = 0;
    for (std::size_t i = 0; i < rays.count; ++i) {
        if (out.prim_id[i] >= 0) ++hits;
    }

    stats.traversal_time_s = trav_ms_sum * 1e-3;
    stats.h2d_time_s = h2d_ms_sum * 1e-3;
    stats.d2h_time_s = d2h_ms_sum * 1e-3;
    stats.end_to_end_time_s = elapsed_seconds(t_e2e0, t_e2e1);
    stats.num_hits = hits;
    stats.device_peak_bytes = resident_device_bytes();
    return stats;
}

QueryStats OptiXBackend::any_hit(const RayBatchView& rays, AnyHitView& out) const {
    if (gas_handle_ == 0) {
        throw std::runtime_error("OptiXBackend::any_hit called before build()");
    }

    QueryStats stats{};
    stats.num_rays = rays.count;
    stats.num_threads = 1;
    stats.packet_size = 1;
    stats.query_type = "any";
    stats.timing_method = "cudaEventElapsedTime";

    if (rays.count == 0) {
        stats.device_peak_bytes = resident_device_bytes();
        return stats;
    }

    constexpr std::size_t kBytesPerRay = 32u + 1u;
    const std::size_t budget_rays = std::max<std::size_t>(1, config_.ray_budget_bytes / kBytesPerRay);
    const std::size_t max_chunk =
        std::min({rays.count, config_.max_rays_per_launch, budget_rays});

    ensure_ray_buffers(max_chunk, false);

    ScopedCudaEvent ev_h2d0, ev_h2d1, ev_tr0, ev_tr1, ev_d2h0, ev_d2h1;
    double trav_ms_sum = 0.0;
    double h2d_ms_sum = 0.0;
    double d2h_ms_sum = 0.0;

    const auto t_e2e0 = SteadyClock::now();
    for (std::size_t offset = 0; offset < rays.count; offset += max_chunk) {
        const std::size_t n = std::min(max_chunk, rays.count - offset);

        rftrace_optix::LaunchParams h_params{};
        h_params.traversable = gas_handle_;
        h_params.origins = reinterpret_cast<const float*>(d_origins_);
        h_params.directions = reinterpret_cast<const float*>(d_directions_);
        h_params.tmin = reinterpret_cast<const float*>(d_tmin_);
        h_params.tmax = reinterpret_cast<const float*>(d_tmax_);
        h_params.geom_ids = reinterpret_cast<const int32_t*>(d_geom_ids_);
        h_params.out_hit = reinterpret_cast<uint8_t*>(d_out_hit_);
        h_params.num_rays = static_cast<unsigned int>(n);

        CUDA_CHECK(cudaEventRecord(ev_h2d0.ev, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_origins_),
                                   rays.origins + offset * 3, n * 3 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_directions_),
                                   rays.directions + offset * 3, n * 3 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_tmin_), rays.tmin + offset,
                                   n * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_tmax_), rays.tmax + offset,
                                   n * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(d_params_), &h_params,
                                   sizeof(h_params), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(ev_h2d1.ev, stream_));

        CUDA_CHECK(cudaEventRecord(ev_tr0.ev, stream_));
        OPTIX_CHECK(optixLaunch(any_pb_.pipeline, stream_, d_params_, sizeof(h_params),
                                &any_pb_.sbt, static_cast<unsigned int>(n), 1u, 1u));
        CUDA_CHECK(cudaEventRecord(ev_tr1.ev, stream_));

        CUDA_CHECK(cudaEventRecord(ev_d2h0.ev, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out.hit + offset, reinterpret_cast<void*>(d_out_hit_),
                                   n * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaEventRecord(ev_d2h1.ev, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        float h2d_ms = 0.0f, tr_ms = 0.0f, d2h_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_h2d0.ev, ev_h2d1.ev));
        CUDA_CHECK(cudaEventElapsedTime(&tr_ms, ev_tr0.ev, ev_tr1.ev));
        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, ev_d2h0.ev, ev_d2h1.ev));
        h2d_ms_sum += h2d_ms;
        trav_ms_sum += tr_ms;
        d2h_ms_sum += d2h_ms;
    }
    const auto t_e2e1 = SteadyClock::now();

    std::size_t hits = 0;
    for (std::size_t i = 0; i < rays.count; ++i) {
        if (out.hit[i] != 0) ++hits;
    }

    stats.traversal_time_s = trav_ms_sum * 1e-3;
    stats.h2d_time_s = h2d_ms_sum * 1e-3;
    stats.d2h_time_s = d2h_ms_sum * 1e-3;
    stats.end_to_end_time_s = elapsed_seconds(t_e2e0, t_e2e1);
    stats.num_hits = hits;
    stats.device_peak_bytes = resident_device_bytes();
    return stats;
}

Capabilities OptiXBackend::capabilities() const {
    Capabilities cap{};
    cap.backend_name = "optix";
    cap.backend_version = std::to_string(OPTIX_VERSION / 10000) + "." +
                          std::to_string((OPTIX_VERSION / 100) % 100) + "." +
                          std::to_string(OPTIX_VERSION % 100);
    cap.device_type = "gpu";
    cap.precision = "fp32";
    cap.two_sided = true;
    // OptiX triangle intersection uses hardware ray-triangle intersection which is watertight on
    // shared edges of indexed meshes unless numerical precision edge cases occur (tested in V-G-07).
    cap.watertight = true;
    cap.supports_closest_hit = true;
    cap.supports_any_hit = true;
    cap.supports_packet_rays = false;
    cap.supports_analytic_spheres = false;
    cap.max_threads = 1;

    std::ostringstream oss;
    oss << "device=" << device_name_ << ", cc=" << cc_major_ << "." << cc_minor_
        << ", rtcore_v=" << rtcore_version_ << ", abi=" << OPTIX_ABI_VERSION
        << ", build_pref=" << config_.build_preference << ", compact=" << (config_.compact ? 1 : 0)
        << ", max_rays_per_launch=" << config_.max_rays_per_launch;
    cap.detail = oss.str();
    return cap;
}

}  // namespace rftrace
