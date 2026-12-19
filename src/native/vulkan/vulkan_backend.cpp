#define VK_NO_PROTOTYPES
#define VK_ENABLE_BETA_EXTENSIONS
#include <vulkan/vulkan.h>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "vulkan/vulkan_backend.hpp"

#include "rayquery_spv.hpp"
#include "raytrace_rgen_spv.hpp"
#include "raytrace_rchit_spv.hpp"
#include "raytrace_rmiss_spv.hpp"

namespace rftrace {

#define VK_CHK(call)                                                                         \
    do {                                                                                     \
        const VkResult r_ = (call);                                                          \
        if (r_ != VK_SUCCESS)                                                                \
            throw std::runtime_error(std::string("Vulkan: ") + #call + " -> " +              \
                                     std::to_string(static_cast<int>(r_)));                  \
    } while (0)

// ------------------------------------------------------------------ dispatch table

static PFN_vkCreateInstance pCreateInstance;
static PFN_vkDestroyInstance pDestroyInstance;
static PFN_vkEnumeratePhysicalDevices pEnumeratePhysicalDevices;
static PFN_vkGetPhysicalDeviceProperties pGetPhysicalDeviceProperties;
static PFN_vkGetPhysicalDeviceMemoryProperties pGetPhysicalDeviceMemoryProperties;
static PFN_vkGetPhysicalDeviceProperties2 pGetPhysicalDeviceProperties2;
static PFN_vkGetPhysicalDeviceQueueFamilyProperties pGetPhysicalDeviceQueueFamilyProperties;
static PFN_vkEnumerateDeviceExtensionProperties pEnumerateDeviceExtensionProperties;
static PFN_vkCreateDevice pCreateDevice;
static PFN_vkDestroyDevice pDestroyDevice;
static PFN_vkGetDeviceProcAddr pGetDeviceProcAddr;

static PFN_vkGetDeviceQueue pGetDeviceQueue;
static PFN_vkAllocateMemory pAllocateMemory;
static PFN_vkFreeMemory pFreeMemory;
static PFN_vkMapMemory pMapMemory;
static PFN_vkUnmapMemory pUnmapMemory;
static PFN_vkCreateBuffer pCreateBuffer;
static PFN_vkDestroyBuffer pDestroyBuffer;
static PFN_vkGetBufferMemoryRequirements pGetBufferMemoryRequirements;
static PFN_vkBindBufferMemory pBindBufferMemory;
static PFN_vkGetBufferDeviceAddress pGetBufferDeviceAddress;
static PFN_vkCreateCommandPool pCreateCommandPool;
static PFN_vkDestroyCommandPool pDestroyCommandPool;
static PFN_vkAllocateCommandBuffers pAllocateCommandBuffers;
static PFN_vkFreeCommandBuffers pFreeCommandBuffers;
static PFN_vkBeginCommandBuffer pBeginCommandBuffer;
static PFN_vkEndCommandBuffer pEndCommandBuffer;
static PFN_vkCmdPipelineBarrier pCmdPipelineBarrier;
static PFN_vkCmdCopyBuffer pCmdCopyBuffer;
static PFN_vkQueueSubmit pQueueSubmit;
static PFN_vkQueueWaitIdle pQueueWaitIdle;
static PFN_vkDeviceWaitIdle pDeviceWaitIdle;
static PFN_vkCreateFence pCreateFence;
static PFN_vkDestroyFence pDestroyFence;
static PFN_vkWaitForFences pWaitForFences;
static PFN_vkResetFences pResetFences;
static PFN_vkCreateAccelerationStructureKHR pCreateAccelerationStructureKHR;
static PFN_vkDestroyAccelerationStructureKHR pDestroyAccelerationStructureKHR;
static PFN_vkGetAccelerationStructureBuildSizesKHR pGetAccelerationStructureBuildSizesKHR;
static PFN_vkCmdBuildAccelerationStructuresKHR pCmdBuildAccelerationStructuresKHR;
static PFN_vkGetAccelerationStructureDeviceAddressKHR pGetAccelerationStructureDeviceAddressKHR;
static PFN_vkCreateDescriptorSetLayout pCreateDescriptorSetLayout;
static PFN_vkDestroyDescriptorSetLayout pDestroyDescriptorSetLayout;
static PFN_vkCreateDescriptorPool pCreateDescriptorPool;
static PFN_vkDestroyDescriptorPool pDestroyDescriptorPool;
static PFN_vkAllocateDescriptorSets pAllocateDescriptorSets;
static PFN_vkUpdateDescriptorSets pUpdateDescriptorSets;
static PFN_vkCreatePipelineLayout pCreatePipelineLayout;
static PFN_vkDestroyPipelineLayout pDestroyPipelineLayout;
static PFN_vkCreateComputePipelines pCreateComputePipelines;
static PFN_vkDestroyPipeline pDestroyPipeline;
static PFN_vkCreateShaderModule pCreateShaderModule;
static PFN_vkDestroyShaderModule pDestroyShaderModule;
static PFN_vkCmdBindPipeline pCmdBindPipeline;
static PFN_vkCmdBindDescriptorSets pCmdBindDescriptorSets;
static PFN_vkCmdPushConstants pCmdPushConstants;
static PFN_vkCmdDispatch pCmdDispatch;
static PFN_vkCreateRayTracingPipelinesKHR pCreateRayTracingPipelinesKHR;
static PFN_vkGetRayTracingShaderGroupHandlesKHR pGetRayTracingShaderGroupHandlesKHR;
static PFN_vkCmdTraceRaysKHR pCmdTraceRaysKHR;
static PFN_vkCreateQueryPool pCreateQueryPool;
static PFN_vkDestroyQueryPool pDestroyQueryPool;
static PFN_vkCmdResetQueryPool pCmdResetQueryPool;
static PFN_vkCmdWriteTimestamp pCmdWriteTimestamp;
static PFN_vkGetQueryPoolResults pGetQueryPoolResults;
static PFN_vkResetCommandPool pResetCommandPool;

static PFN_vkGetInstanceProcAddr pGetInstanceProcAddr = nullptr;

static void load_instance_functions(VkInstance inst) {
#define L(fn) p##fn = (PFN_vk##fn)pGetInstanceProcAddr(inst, "vk" #fn)
    L(CreateInstance);
    L(DestroyInstance);
    L(EnumeratePhysicalDevices);
    L(GetPhysicalDeviceProperties);
    L(GetPhysicalDeviceMemoryProperties);
    L(GetPhysicalDeviceProperties2);
    L(GetPhysicalDeviceQueueFamilyProperties);
    L(EnumerateDeviceExtensionProperties);
    L(CreateDevice);
    L(DestroyDevice);
    L(GetDeviceProcAddr);
#undef L
}

static void load_device_functions(VkDevice dev) {
#define L(fn) p##fn = (PFN_vk##fn)pGetDeviceProcAddr(dev, "vk" #fn)
    L(GetDeviceQueue);
    L(AllocateMemory);
    L(FreeMemory);
    L(MapMemory);
    L(UnmapMemory);
    L(CreateBuffer);
    L(DestroyBuffer);
    L(GetBufferMemoryRequirements);
    L(BindBufferMemory);
    L(GetBufferDeviceAddress);
    L(CreateCommandPool);
    L(DestroyCommandPool);
    L(AllocateCommandBuffers);
    L(FreeCommandBuffers);
    L(BeginCommandBuffer);
    L(EndCommandBuffer);
    L(CmdPipelineBarrier);
    L(CmdCopyBuffer);
    L(QueueSubmit);
    L(QueueWaitIdle);
    L(DeviceWaitIdle);
    L(CreateFence);
    L(DestroyFence);
    L(WaitForFences);
    L(ResetFences);
    L(CreateAccelerationStructureKHR);
    L(DestroyAccelerationStructureKHR);
    L(GetAccelerationStructureBuildSizesKHR);
    L(CmdBuildAccelerationStructuresKHR);
    L(GetAccelerationStructureDeviceAddressKHR);
    L(CreateDescriptorSetLayout);
    L(DestroyDescriptorSetLayout);
    L(CreateDescriptorPool);
    L(DestroyDescriptorPool);
    L(AllocateDescriptorSets);
    L(UpdateDescriptorSets);
    L(CreatePipelineLayout);
    L(DestroyPipelineLayout);
    L(CreateComputePipelines);
    L(DestroyPipeline);
    L(CreateShaderModule);
    L(DestroyShaderModule);
    L(CmdBindPipeline);
    L(CmdBindDescriptorSets);
    L(CmdPushConstants);
    L(CmdDispatch);
    L(CreateRayTracingPipelinesKHR);
    L(GetRayTracingShaderGroupHandlesKHR);
    L(CmdTraceRaysKHR);
    L(CreateQueryPool);
    L(DestroyQueryPool);
    L(CmdResetQueryPool);
    L(CmdWriteTimestamp);
    L(GetQueryPoolResults);
    L(ResetCommandPool);
    L(AllocateCommandBuffers);
#undef L
}

// ------------------------------------------------------------------ small helpers

namespace {
struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
};

// Matches the Hit struct layout in rayquery.hlsl (20 bytes, no padding).
struct VkHit {
    float t;
    int32_t prim;
    int32_t geom;
    float u;
    float v;
};

}  // anonymous namespace (helpers need the complete Impl type)

struct VulkanBackend::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    // scene
    Buffer vertex_buf, index_buf, geomid_buf, blas_buf, scratch_buf, tlas_buf, instance_buf;
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    uint32_t num_triangles = 0;

    // ray staging (device-local ray/hit buffers + host-visible staging for H2D/D2H)
    Buffer origin_buf, dir_buf, tmin_buf, tmax_buf, out_buf;
    Buffer upload_stage, download_stage;
    uint32_t cap_rays = 0;

    // descriptor
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;

    // pipelines
    VkPipelineLayout rayquery_layout = VK_NULL_HANDLE;
    VkPipeline rayquery_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout rt_layout = VK_NULL_HANDLE;
    VkPipeline rt_pipeline = VK_NULL_HANDLE;
    Buffer sbt_buf;
    VkDeviceAddress sbt_raygen = 0, sbt_miss = 0, sbt_hit = 0;
    uint32_t sbt_stride = 0;
    VkDeviceSize timestamp_period = 1;
    VkDeviceSize scratch_align = 128;
};

Buffer create_buffer(VulkanBackend::Impl* s, VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible = false) {
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer b = VK_NULL_HANDLE;
    VK_CHK(pCreateBuffer(s->device, &ci, nullptr, &b));

    VkMemoryRequirements mr;
    pGetBufferMemoryRequirements(s->device, b, &mr);

    VkPhysicalDeviceMemoryProperties mp;
    pGetPhysicalDeviceMemoryProperties(s->physical, &mp);
    const VkMemoryPropertyFlags want =
        host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                     : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint32_t mem_type = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
            mem_type = i;
            break;
        }
    }
    if (mem_type == ~0u) throw std::runtime_error("no suitable memory type");

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mem_type;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHK(pAllocateMemory(s->device, &ai, nullptr, &mem));
    VK_CHK(pBindBufferMemory(s->device, b, mem, 0));

    VkBufferDeviceAddressInfo ai2{};
    ai2.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    ai2.buffer = b;
    VkDeviceAddress addr = pGetBufferDeviceAddress(s->device, &ai2);
    return Buffer{b, mem, size, addr};
}

void destroy_buffer(VulkanBackend::Impl* s, Buffer& b) {
    if (b.buffer) pDestroyBuffer(s->device, b.buffer, nullptr);
    if (b.memory) pFreeMemory(s->device, b.memory, nullptr);
    b = Buffer{};
}

VkShaderModule make_shader(VulkanBackend::Impl* s, const unsigned char* data, std::size_t size) {
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = size;
    ci.pCode = reinterpret_cast<const uint32_t*>(data);
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHK(pCreateShaderModule(s->device, &ci, nullptr, &m));
    return m;
}

void submit(VulkanBackend::Impl* s, VkCommandBuffer cmd) {
    VK_CHK(pEndCommandBuffer(cmd));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_CHK(pQueueSubmit(s->queue, 1, &si, s->fence));
    VK_CHK(pWaitForFences(s->device, 1, &s->fence, VK_TRUE, UINT64_MAX));
    VK_CHK(pResetFences(s->device, 1, &s->fence));
    VK_CHK(pResetCommandPool(s->device, s->cmd_pool, 0));
}

// ------------------------------------------------------------------- backend

VulkanBackend::VulkanBackend(const VulkanConfig& config) : config_(config) {
    if (config_.mode != "ray_query" && config_.mode != "ray_tracing_pipeline")
        throw std::invalid_argument("mode must be 'ray_query' or 'ray_tracing_pipeline'");
    if (config_.max_rays_per_launch < 1) throw std::invalid_argument("max_rays_per_launch must be >= 1");

    impl_ = new VulkanBackend::Impl();
    const auto t0 = SteadyClock::now();

    // Load the core entry points from the system loader.
    HMODULE dll = LoadLibraryA("vulkan-1.dll");
    if (!dll) throw std::runtime_error("vulkan-1.dll not found");
    pGetInstanceProcAddr =
        reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
    if (!pGetInstanceProcAddr) throw std::runtime_error("vkGetInstanceProcAddr not found");
    pCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(pGetInstanceProcAddr(nullptr, "vkCreateInstance"));
    if (!pCreateInstance) throw std::runtime_error("vkCreateInstance not found");

    // Create instance.
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "rftrace";
    app.apiVersion = VK_API_VERSION_1_3;
    const char* inst_exts[] = {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME};
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 1;
    ici.ppEnabledExtensionNames = inst_exts;
    VK_CHK(pCreateInstance(&ici, nullptr, &impl_->instance));
    load_instance_functions(impl_->instance);

    // Pick the NVIDIA discrete GPU (vendor 0x10de) with all three KHR RT extensions.
    uint32_t count = 0;
    VK_CHK(pEnumeratePhysicalDevices(impl_->instance, &count, nullptr));
    std::vector<VkPhysicalDevice> devs(count);
    VK_CHK(pEnumeratePhysicalDevices(impl_->instance, &count, devs.data()));
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (auto pd : devs) {
        VkPhysicalDeviceProperties props;
        pGetPhysicalDeviceProperties(pd, &props);
        uint32_t ec = 0;
        pEnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> exts(ec);
        pEnumerateDeviceExtensionProperties(pd, nullptr, &ec, exts.data());
        bool has = false, hq = false, hp = false;
        for (auto& e : exts) {
            if (!strcmp(e.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)) has = true;
            if (!strcmp(e.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME)) hq = true;
            if (!strcmp(e.extensionName, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)) hp = true;
        }
        if (has && hq && hp && props.vendorID == 0x10de) {
            chosen = pd;
            device_name_ = props.deviceName;
            driver_version_ = std::to_string(VK_VERSION_MAJOR(props.driverVersion)) + "." +
                              std::to_string(VK_VERSION_MINOR(props.driverVersion));
            break;
        }
    }
    if (chosen == VK_NULL_HANDLE) throw std::runtime_error("no NVIDIA device with KHR ray tracing found");
    impl_->physical = chosen;
    VkPhysicalDeviceProperties tprops;
    pGetPhysicalDeviceProperties(chosen, &tprops);
    impl_->timestamp_period = tprops.limits.timestampPeriod;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asp{};
    asp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 asp2{};
    asp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    asp2.pNext = &asp;
    pGetPhysicalDeviceProperties2(chosen, &asp2);
    if (asp.minAccelerationStructureScratchOffsetAlignment)
        impl_->scratch_align = asp.minAccelerationStructureScratchOffsetAlignment;

    // Find a queue family with compute + transfer.
    uint32_t qc = 0;
    pGetPhysicalDeviceQueueFamilyProperties(chosen, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qc);
    pGetPhysicalDeviceQueueFamilyProperties(chosen, &qc, qf.data());
    uint32_t qfam = ~0u;
    for (uint32_t i = 0; i < qc; ++i) {
        if ((qf[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) ==
            (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
            qfam = i;
            break;
        }
    }
    if (qfam == ~0u) {
        for (uint32_t i = 0; i < qc; ++i)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    }
    if (qfam == ~0u) throw std::runtime_error("no compute queue family");
    impl_->queue_family = qfam;

    const char* dev_exts[] = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo dq{};
    dq.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dq.queueFamilyIndex = qfam;
    dq.queueCount = 1;
    dq.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures feats{};
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat{};
    bda_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bda_feat.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat{};
    as_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    as_feat.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR rq_feat{};
    rq_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rq_feat.rayQuery = VK_TRUE;
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtp_feat{};
    rtp_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    rtp_feat.rayTracingPipeline = VK_TRUE;
    bda_feat.pNext = &as_feat;
    as_feat.pNext = &rq_feat;
    rq_feat.pNext = &rtp_feat;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &bda_feat;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dq;
    dci.enabledExtensionCount = 5;
    dci.ppEnabledExtensionNames = dev_exts;
    dci.pEnabledFeatures = &feats;
    VK_CHK(pCreateDevice(chosen, &dci, nullptr, &impl_->device));
    load_device_functions(impl_->device);
    pGetDeviceQueue(impl_->device, qfam, 0, &impl_->queue);

    // Command pool, command buffer, query pool, fence.
    VkCommandPoolCreateInfo cpc{};
    cpc.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpc.queueFamilyIndex = qfam;
    VK_CHK(pCreateCommandPool(impl_->device, &cpc, nullptr, &impl_->cmd_pool));
    VkCommandBufferAllocateInfo cba{};
    cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cba.commandPool = impl_->cmd_pool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;
    VK_CHK(pAllocateCommandBuffers(impl_->device, &cba, &impl_->cmd));

    VkQueryPoolCreateInfo qpc{};
    qpc.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpc.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpc.queryCount = 4;
    VK_CHK(pCreateQueryPool(impl_->device, &qpc, nullptr, &impl_->query_pool));

    VkFenceCreateInfo fc{};
    fc.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VK_CHK(pCreateFence(impl_->device, &fc, nullptr, &impl_->fence));

    device_init_time_s_ = elapsed_seconds(t0, SteadyClock::now());
}

VulkanBackend::~VulkanBackend() {
    clear();
    if (impl_->device) pDeviceWaitIdle(impl_->device);
    if (impl_->rayquery_pipeline) pDestroyPipeline(impl_->device, impl_->rayquery_pipeline, nullptr);
    if (impl_->rayquery_layout) pDestroyPipelineLayout(impl_->device, impl_->rayquery_layout, nullptr);
    if (impl_->rt_pipeline) pDestroyPipeline(impl_->device, impl_->rt_pipeline, nullptr);
    if (impl_->rt_layout) pDestroyPipelineLayout(impl_->device, impl_->rt_layout, nullptr);
    if (impl_->set_layout) pDestroyDescriptorSetLayout(impl_->device, impl_->set_layout, nullptr);
    if (impl_->pool) pDestroyDescriptorPool(impl_->device, impl_->pool, nullptr);
    if (impl_->query_pool) pDestroyQueryPool(impl_->device, impl_->query_pool, nullptr);
    if (impl_->fence) pDestroyFence(impl_->device, impl_->fence, nullptr);
    if (impl_->cmd_pool) pDestroyCommandPool(impl_->device, impl_->cmd_pool, nullptr);
    if (impl_->device) pDestroyDevice(impl_->device, nullptr);
    if (impl_->instance) pDestroyInstance(impl_->instance, nullptr);
    delete impl_;
    impl_ = nullptr;
}

void VulkanBackend::clear() {
    VulkanBackend::Impl* s = impl_;
    if (!s || !s->device) return;
    pDeviceWaitIdle(s->device);
    if (s->blas) pDestroyAccelerationStructureKHR(s->device, s->blas, nullptr);
    if (s->tlas) pDestroyAccelerationStructureKHR(s->device, s->tlas, nullptr);
    destroy_buffer(s, s->vertex_buf);
    destroy_buffer(s, s->index_buf);
    destroy_buffer(s, s->geomid_buf);
    destroy_buffer(s, s->blas_buf);
    destroy_buffer(s, s->scratch_buf);
    destroy_buffer(s, s->tlas_buf);
    destroy_buffer(s, s->instance_buf);
    destroy_buffer(s, s->origin_buf);
    destroy_buffer(s, s->dir_buf);
    destroy_buffer(s, s->tmin_buf);
    destroy_buffer(s, s->tmax_buf);
    destroy_buffer(s, s->out_buf);
    destroy_buffer(s, s->upload_stage);
    destroy_buffer(s, s->download_stage);
    if (s->sbt_buf.buffer) destroy_buffer(s, s->sbt_buf);
    s->blas = VK_NULL_HANDLE;
    s->tlas = VK_NULL_HANDLE;
    s->cap_rays = 0;
    s->num_triangles = 0;
    blas_ = 0;
    resident_bytes_ = 0;
}

BuildStats VulkanBackend::build(const float* vertices, std::size_t nv, const uint32_t* indices,
                                std::size_t nt, const uint32_t* geom_ids) {
    if (!nt || !nv) throw std::invalid_argument("empty mesh");
    clear();
    VulkanBackend::Impl* s = impl_;

    // Upload geometry (float3 packed, uint32 indices, int32 geom ids) via a staging buffer
    // into DEVICE_LOCAL buffers (NVIDIA BLAS build requires device-local input).
    std::vector<float> v(nv * 3);
    std::memcpy(v.data(), vertices, nv * 3 * sizeof(float));
    std::vector<uint32_t> idx(nt * 3);
    std::memcpy(idx.data(), indices, nt * 3 * sizeof(uint32_t));
    std::vector<int32_t> gids(nt);
    for (std::size_t i = 0; i < nt; ++i) gids[i] = static_cast<int32_t>(geom_ids[i]);

    const VkDeviceSize v_bytes = v.size() * sizeof(float);
    const VkDeviceSize i_bytes = idx.size() * sizeof(uint32_t);
    const VkDeviceSize g_bytes = gids.size() * sizeof(int32_t);
    s->vertex_buf = create_buffer(s, v_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    s->index_buf = create_buffer(s, i_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    s->geomid_buf = create_buffer(s, g_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // Single staging buffer holding [vertices | indices | geom_ids].
    const VkDeviceSize stage_sz = v_bytes + i_bytes + g_bytes;
    Buffer stage = create_buffer(s, stage_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    void* p = nullptr;
    VK_CHK(pMapMemory(s->device, stage.memory, 0, VK_WHOLE_SIZE, 0, &p));
    uint8_t* dst = static_cast<uint8_t*>(p);
    std::memcpy(dst, v.data(), v_bytes);
    std::memcpy(dst + v_bytes, idx.data(), i_bytes);
    std::memcpy(dst + v_bytes + i_bytes, gids.data(), g_bytes);
    pUnmapMemory(s->device, stage.memory);

    // BLAS build.
    VkAccelerationStructureGeometryTrianglesDataKHR tri{};
    tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri.vertexData.deviceAddress = s->vertex_buf.address;
    tri.vertexStride = 12;
    tri.maxVertex = static_cast<uint32_t>(nv - 1);
    tri.indexType = VK_INDEX_TYPE_UINT32;
    tri.indexData.deviceAddress = s->index_buf.address;

    VkAccelerationStructureGeometryKHR geo{};
    geo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geo.geometry.triangles = tri;
    geo.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geo;

    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    const uint32_t max_prim = static_cast<uint32_t>(nt);
    pGetAccelerationStructureBuildSizesKHR(s->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                           &bgi, &max_prim, &sizes);

    s->blas_buf = create_buffer(s, sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);

    VkAccelerationStructureCreateInfoKHR aci{};
    aci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    aci.buffer = s->blas_buf.buffer;
    aci.size = sizes.accelerationStructureSize;
    aci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    VK_CHK(pCreateAccelerationStructureKHR(s->device, &aci, nullptr, &s->blas));
    bgi.dstAccelerationStructure = s->blas;

    // TLAS with one identity instance.
    VkAccelerationStructureGeometryKHR tgeo{};
    tgeo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tgeo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tgeo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tgeo.geometry.instances.arrayOfPointers = VK_FALSE;
    tgeo.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR tbgi{};
    tbgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    tbgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tbgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tbgi.geometryCount = 1;
    tbgi.pGeometries = &tgeo;

    VkAccelerationStructureBuildSizesInfoKHR tsz{};
    tsz.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    const uint32_t max_inst = 1;
    pGetAccelerationStructureBuildSizesKHR(s->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                           &tbgi, &max_inst, &tsz);
    s->tlas_buf = create_buffer(s, tsz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
    s->instance_buf = create_buffer(s, sizeof(VkAccelerationStructureInstanceKHR), VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    VkAccelerationStructureCreateInfoKHR tci{};
    tci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    tci.buffer = s->tlas_buf.buffer;
    tci.size = tsz.accelerationStructureSize;
    tci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    VK_CHK(pCreateAccelerationStructureKHR(s->device, &tci, nullptr, &s->tlas));

    VkAccelerationStructureDeviceAddressInfoKHR dai{};
    dai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    dai.accelerationStructure = s->blas;
    const VkDeviceAddress blas_addr = pGetAccelerationStructureDeviceAddressKHR(s->device, &dai);

    VkAccelerationStructureInstanceKHR inst{};
    const float identity[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    std::memcpy(inst.transform.matrix, identity, sizeof(identity));
    inst.instanceCustomIndex = 0;
    inst.mask = 0xff;
    inst.instanceShaderBindingTableRecordOffset = 0;
    inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    inst.accelerationStructureReference = blas_addr;
    Buffer inst_stage = create_buffer(s, sizeof(inst), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    VK_CHK(pMapMemory(s->device, inst_stage.memory, 0, VK_WHOLE_SIZE, 0, &p));
    std::memcpy(p, &inst, sizeof(inst));
    pUnmapMemory(s->device, inst_stage.memory);
    tgeo.geometry.instances.data.deviceAddress = s->instance_buf.address;

    const VkDeviceSize max_scratch = std::max(sizes.buildScratchSize, tsz.buildScratchSize);
    s->scratch_buf = create_buffer(s, max_scratch + s->scratch_align, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    const VkDeviceAddress scratch_aligned =
        (s->scratch_buf.address + s->scratch_align - 1) / s->scratch_align * s->scratch_align;
    bgi.scratchData.deviceAddress = scratch_aligned;
    tbgi.scratchData.deviceAddress = scratch_aligned;

    tbgi.dstAccelerationStructure = s->tlas;

    // Record BLAS + TLAS build.
    VkCommandBufferBeginInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHK(pBeginCommandBuffer(s->cmd, &cb));

    VkBufferCopy copy_v{0, 0, v_bytes};
    pCmdCopyBuffer(s->cmd, stage.buffer, s->vertex_buf.buffer, 1, &copy_v);
    VkBufferCopy copy_i{v_bytes, 0, i_bytes};
    pCmdCopyBuffer(s->cmd, stage.buffer, s->index_buf.buffer, 1, &copy_i);
    VkBufferCopy copy_g{v_bytes + i_bytes, 0, g_bytes};
    pCmdCopyBuffer(s->cmd, stage.buffer, s->geomid_buf.buffer, 1, &copy_g);
    VkMemoryBarrier copy_barrier{};
    copy_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    copy_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    copy_barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                 VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    pCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &copy_barrier,
                        0, nullptr, 0, nullptr);

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = static_cast<uint32_t>(nt);
    range.primitiveOffset = 0;
    range.firstVertex = 0;
    range.transformOffset = 0;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges[] = {&range};
    pCmdBuildAccelerationStructuresKHR(s->cmd, 1, &bgi, ranges);

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    pCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &barrier, 0,
                        nullptr, 0, nullptr);

    VkAccelerationStructureBuildRangeInfoKHR trange{};
    trange.primitiveCount = 1;
    const VkAccelerationStructureBuildRangeInfoKHR* tranges[] = {&trange};
    VkBufferCopy copy_inst{0, 0, sizeof(inst)};
    pCmdCopyBuffer(s->cmd, inst_stage.buffer, s->instance_buf.buffer, 1, &copy_inst);
    VkMemoryBarrier inst_barrier{};
    inst_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    inst_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    inst_barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                 VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    pCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &inst_barrier,
                        0, nullptr, 0, nullptr);
    pCmdBuildAccelerationStructuresKHR(s->cmd, 1, &tbgi, tranges);
    submit(s, s->cmd);
    destroy_buffer(s, stage);
    destroy_buffer(s, inst_stage);

    s->num_triangles = static_cast<uint32_t>(nt);

    // Descriptor set layout (acceleration structure + 6 storage buffers).
    VkDescriptorSetLayoutBinding binds[7];
    std::memset(binds, 0, sizeof(binds));
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    for (uint32_t i = 1; i < 7; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR |
                              VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
    }
    VkDescriptorSetLayoutCreateInfo dlc{};
    dlc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlc.bindingCount = 7;
    dlc.pBindings = binds;
    VK_CHK(pCreateDescriptorSetLayout(s->device, &dlc, nullptr, &s->set_layout));

    VkDescriptorPoolSize ps[2];
    ps[0].type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    ps[0].descriptorCount = 1;
    ps[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps[1].descriptorCount = 6;
    VkDescriptorPoolCreateInfo dpc{};
    dpc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpc.maxSets = 1;
    dpc.poolSizeCount = 2;
    dpc.pPoolSizes = ps;
    VK_CHK(pCreateDescriptorPool(s->device, &dpc, nullptr, &s->pool));
    VkDescriptorSetAllocateInfo dsa{};
    dsa.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsa.descriptorPool = s->pool;
    dsa.descriptorSetCount = 1;
    dsa.pSetLayouts = &s->set_layout;
    VK_CHK(pAllocateDescriptorSets(s->device, &dsa, &s->set));

    // Ray query compute pipeline.
    {
        VkPushConstantRange pc{};
        pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.offset = 0;
        pc.size = 8;
        VkPipelineLayoutCreateInfo plc{};
        plc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plc.setLayoutCount = 1;
        plc.pSetLayouts = &s->set_layout;
        plc.pushConstantRangeCount = 1;
        plc.pPushConstantRanges = &pc;
        VK_CHK(pCreatePipelineLayout(s->device, &plc, nullptr, &s->rayquery_layout));

        VkShaderModule sm = make_shader(s, rftrace_vulkan::rayquery_spv, rftrace_vulkan::rayquery_spv_size);
        VkPipelineShaderStageCreateInfo sc{};
        sc.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        sc.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        sc.module = sm;
        sc.pName = "main";
        VkComputePipelineCreateInfo cpc{};
        cpc.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpc.stage = sc;
        cpc.layout = s->rayquery_layout;
        VK_CHK(pCreateComputePipelines(s->device, VK_NULL_HANDLE, 1, &cpc, nullptr, &s->rayquery_pipeline));
        pDestroyShaderModule(s->device, sm, nullptr);
    }

    // Ray tracing pipeline (closest-hit).
    if (config_.mode == "ray_tracing_pipeline") {
        VkPipelineLayoutCreateInfo plc{};
        plc.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plc.setLayoutCount = 1;
        plc.pSetLayouts = &s->set_layout;
        VK_CHK(pCreatePipelineLayout(s->device, &plc, nullptr, &s->rt_layout));

        VkShaderModule rgen = make_shader(s, rftrace_vulkan::raytrace_rgen_spv, rftrace_vulkan::raytrace_rgen_spv_size);
        VkShaderModule rmiss = make_shader(s, rftrace_vulkan::raytrace_rmiss_spv, rftrace_vulkan::raytrace_rmiss_spv_size);
        VkShaderModule rchit = make_shader(s, rftrace_vulkan::raytrace_rchit_spv, rftrace_vulkan::raytrace_rchit_spv_size);

        VkPipelineShaderStageCreateInfo stages[3] = {};
        stages[0].sType = stages[1].sType = stages[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR; stages[0].module = rgen; stages[0].pName = "rgen";
        stages[1].stage = VK_SHADER_STAGE_MISS_BIT_KHR; stages[1].module = rmiss; stages[1].pName = "miss";
        stages[2].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR; stages[2].module = rchit; stages[2].pName = "chs";

        VkRayTracingShaderGroupCreateInfoKHR groups[3] = {};
        groups[0].sType = groups[1].sType = groups[2].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        groups[0].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        groups[0].generalShader = 0;
        groups[0].closestHitShader = VK_SHADER_UNUSED_KHR;
        groups[0].anyHitShader = VK_SHADER_UNUSED_KHR;
        groups[0].intersectionShader = VK_SHADER_UNUSED_KHR;
        groups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        groups[1].generalShader = 1;
        groups[1].closestHitShader = VK_SHADER_UNUSED_KHR;
        groups[1].anyHitShader = VK_SHADER_UNUSED_KHR;
        groups[1].intersectionShader = VK_SHADER_UNUSED_KHR;
        groups[2].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
        groups[2].closestHitShader = 2;
        groups[2].generalShader = VK_SHADER_UNUSED_KHR;
        groups[2].anyHitShader = VK_SHADER_UNUSED_KHR;
        groups[2].intersectionShader = VK_SHADER_UNUSED_KHR;

        VkRayTracingPipelineCreateInfoKHR rpc{};
        rpc.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
        rpc.stageCount = 3;
        rpc.pStages = stages;
        rpc.groupCount = 3;
        rpc.pGroups = groups;
        rpc.maxPipelineRayRecursionDepth = 1;
        rpc.layout = s->rt_layout;
        VK_CHK(pCreateRayTracingPipelinesKHR(s->device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &rpc,
                                             nullptr, &s->rt_pipeline));
        pDestroyShaderModule(s->device, rgen, nullptr);
        pDestroyShaderModule(s->device, rmiss, nullptr);
        pDestroyShaderModule(s->device, rchit, nullptr);

        // SBT.
        VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtp{};
        rtp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &rtp;
        pGetPhysicalDeviceProperties2(s->physical, &p2);
        const uint32_t handle_size = rtp.shaderGroupHandleSize;
        const uint32_t handle_align = rtp.shaderGroupHandleAlignment;
        const uint32_t stride = (handle_size + handle_align - 1) / handle_align * handle_align;
        s->sbt_stride = stride;
        const uint32_t sbt_size = stride * 3;
        std::vector<uint8_t> handles(handle_size * 3);
        VK_CHK(pGetRayTracingShaderGroupHandlesKHR(s->device, s->rt_pipeline, 0, 3,
                                                   handle_size * 3, handles.data()));
        s->sbt_buf = create_buffer(s, sbt_size, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, true);
        void* sp = nullptr;
        VK_CHK(pMapMemory(s->device, s->sbt_buf.memory, 0, VK_WHOLE_SIZE, 0, &sp));
        uint8_t* dst = static_cast<uint8_t*>(sp);
        for (uint32_t g = 0; g < 3; ++g) std::memcpy(dst + g * stride, handles.data() + g * handle_size, handle_size);
        pUnmapMemory(s->device, s->sbt_buf.memory);
        const VkDeviceAddress sbt_addr = s->sbt_buf.address;
        s->sbt_raygen = sbt_addr + 0 * stride;
        s->sbt_miss = sbt_addr + 1 * stride;
        s->sbt_hit = sbt_addr + 2 * stride;
    }

    resident_bytes_ = s->vertex_buf.size + s->index_buf.size + s->geomid_buf.size + s->blas_buf.size +
                      s->tlas_buf.size + s->scratch_buf.size + s->instance_buf.size;
    blas_ = reinterpret_cast<uint64_t>(s->blas);
    last_build_stats_ = BuildStats{};
    last_build_stats_.num_vertices = nv;
    last_build_stats_.num_triangles = nt;
    last_build_stats_.accel_bytes = s->blas_buf.size + s->tlas_buf.size;
    last_build_stats_.timing_method = "vk timestamp query";
    return last_build_stats_;
}

void ensure_ray_buffers(VulkanBackend::Impl* s, uint32_t n) {
    if (n <= s->cap_rays) return;
    destroy_buffer(s, s->origin_buf);
    destroy_buffer(s, s->dir_buf);
    destroy_buffer(s, s->tmin_buf);
    destroy_buffer(s, s->tmax_buf);
    destroy_buffer(s, s->out_buf);
    destroy_buffer(s, s->upload_stage);
    destroy_buffer(s, s->download_stage);
    const VkDeviceSize r3 = (VkDeviceSize)n * 3 * sizeof(float);
    const VkDeviceSize r1 = (VkDeviceSize)n * sizeof(float);
    const VkDeviceSize out_bytes = (VkDeviceSize)n * sizeof(VkHit);
    s->origin_buf = create_buffer(s, r3, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    s->dir_buf = create_buffer(s, r3, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    s->tmin_buf = create_buffer(s, r1, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    s->tmax_buf = create_buffer(s, r1, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    s->out_buf = create_buffer(s, out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    s->upload_stage = create_buffer(s, r3 + r3 + r1 + r1, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    s->download_stage = create_buffer(s, out_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    s->cap_rays = n;
}

void update_descriptors(VulkanBackend::Impl* s) {
    VkWriteDescriptorSet w[7];
    std::memset(w, 0, sizeof(w));
    VkWriteDescriptorSetAccelerationStructureKHR was{};
    was.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    was.accelerationStructureCount = 1;
    was.pAccelerationStructures = &s->tlas;
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = s->set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    w[0].pNext = &was;

    VkDescriptorBufferInfo bi[6];
    VkBuffer bufs[6] = {s->origin_buf.buffer, s->dir_buf.buffer, s->tmin_buf.buffer,
                        s->tmax_buf.buffer, s->geomid_buf.buffer, s->out_buf.buffer};
    for (int i = 0; i < 6; ++i) {
        bi[i].buffer = bufs[i];
        bi[i].offset = 0;
        bi[i].range = VK_WHOLE_SIZE;
        w[i + 1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i + 1].dstSet = s->set;
        w[i + 1].dstBinding = i + 1;
        w[i + 1].descriptorCount = 1;
        w[i + 1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i + 1].pBufferInfo = &bi[i];
    }
    pUpdateDescriptorSets(s->device, 7, w, 0, nullptr);
}

QueryStats VulkanBackend::closest_hit(const RayBatchView& rays, ClosestHitView& out) const {
    if (!has_scene()) throw std::runtime_error("closest_hit before build");
    VulkanBackend::Impl* s = impl_;
    QueryStats st{};
    st.num_rays = rays.count;
    st.query_type = "closest";
    st.timing_method = "vk timestamp query";
    if (!rays.count) return st;

    const uint32_t max_chunk = static_cast<uint32_t>(std::min<std::size_t>(rays.count, config_.max_rays_per_launch));
    ensure_ray_buffers(s, max_chunk);
    update_descriptors(s);

    double trav_ms = 0;
    std::size_t hits = 0;
    const auto t0 = SteadyClock::now();

    for (std::size_t off = 0; off < rays.count; off += max_chunk) {
        const uint32_t n = static_cast<uint32_t>(std::min(max_chunk, static_cast<uint32_t>(rays.count - off)));
        // upload rays into the host-visible staging buffer
        const VkDeviceSize r3 = (VkDeviceSize)n * 3 * sizeof(float);
        const VkDeviceSize r1 = (VkDeviceSize)n * sizeof(float);
        const VkDeviceSize out_bytes = (VkDeviceSize)n * sizeof(VkHit);
        void* p = nullptr;
        VK_CHK(pMapMemory(s->device, s->upload_stage.memory, 0, VK_WHOLE_SIZE, 0, &p));
        uint8_t* dst = static_cast<uint8_t*>(p);
        std::memcpy(dst, rays.origins + off * 3, r3);
        std::memcpy(dst + r3, rays.directions + off * 3, r3);
        std::memcpy(dst + r3 + r3, rays.tmin + off, r1);
        std::memcpy(dst + r3 + r3 + r1, rays.tmax + off, r1);
        pUnmapMemory(s->device, s->upload_stage.memory);

        VkCommandBufferBeginInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHK(pBeginCommandBuffer(s->cmd, &cb));

        // H2D: staging -> device-local ray buffers.
        VkBufferCopy cu0{0, 0, r3};
        pCmdCopyBuffer(s->cmd, s->upload_stage.buffer, s->origin_buf.buffer, 1, &cu0);
        VkBufferCopy cu1{r3, 0, r3};
        pCmdCopyBuffer(s->cmd, s->upload_stage.buffer, s->dir_buf.buffer, 1, &cu1);
        VkBufferCopy cu2{r3 + r3, 0, r1};
        pCmdCopyBuffer(s->cmd, s->upload_stage.buffer, s->tmin_buf.buffer, 1, &cu2);
        VkBufferCopy cu3{r3 + r3 + r1, 0, r1};
        pCmdCopyBuffer(s->cmd, s->upload_stage.buffer, s->tmax_buf.buffer, 1, &cu3);
        VkMemoryBarrier h2d{};
        h2d.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        h2d.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        h2d.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        pCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            0, 1, &h2d, 0, nullptr, 0, nullptr);

        if (config_.mode == "ray_tracing_pipeline") {
            pCmdResetQueryPool(s->cmd, s->query_pool, 0, 4);
            pCmdWriteTimestamp(s->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s->query_pool, 0);
            pCmdBindPipeline(s->cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, s->rt_pipeline);
            pCmdBindDescriptorSets(s->cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, s->rt_layout, 0, 1,
                                   &s->set, 0, nullptr);
            VkStridedDeviceAddressRegionKHR rgen{ s->sbt_raygen, s->sbt_stride, s->sbt_stride };
            VkStridedDeviceAddressRegionKHR rmiss{ s->sbt_miss, s->sbt_stride, s->sbt_stride };
            VkStridedDeviceAddressRegionKHR rhit{ s->sbt_hit, s->sbt_stride, s->sbt_stride };
            VkStridedDeviceAddressRegionKHR rcall{};
            pCmdTraceRaysKHR(s->cmd, &rgen, &rmiss, &rhit, &rcall, n, 1, 1);
            pCmdWriteTimestamp(s->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s->query_pool, 1);
        } else {
            pCmdResetQueryPool(s->cmd, s->query_pool, 0, 4);
            pCmdWriteTimestamp(s->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s->query_pool, 0);
            pCmdBindPipeline(s->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s->rayquery_pipeline);
            pCmdBindDescriptorSets(s->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s->rayquery_layout, 0, 1,
                                   &s->set, 0, nullptr);
            const uint32_t pc[2] = {n, 0};
            pCmdPushConstants(s->cmd, s->rayquery_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
            pCmdDispatch(s->cmd, (n + 63) / 64, 1, 1);
            pCmdWriteTimestamp(s->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s->query_pool, 1);
        }

        // D2H: device-local out -> host-visible download staging.
        VkMemoryBarrier d2h{};
        d2h.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        d2h.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        d2h.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &d2h, 0, nullptr, 0, nullptr);
        VkBufferCopy cd{0, 0, out_bytes};
        pCmdCopyBuffer(s->cmd, s->out_buf.buffer, s->download_stage.buffer, 1, &cd);

        VK_CHK(pEndCommandBuffer(s->cmd));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &s->cmd;
        VK_CHK(pQueueSubmit(s->queue, 1, &si, s->fence));
        VK_CHK(pWaitForFences(s->device, 1, &s->fence, VK_TRUE, UINT64_MAX));
        VK_CHK(pResetFences(s->device, 1, &s->fence));
        uint64_t ts[2] = {0, 0};
        pGetQueryPoolResults(s->device, s->query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                             VK_QUERY_RESULT_64_BIT);
        trav_ms += static_cast<double>(ts[1] - ts[0]) * static_cast<double>(s->timestamp_period) / 1e6;

        // read back results from the download staging buffer
        VkHit* o = static_cast<VkHit*>(malloc((size_t)n * sizeof(VkHit)));
        VK_CHK(pMapMemory(s->device, s->download_stage.memory, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(o, p, out_bytes);
        pUnmapMemory(s->device, s->download_stage.memory);
        for (uint32_t i = 0; i < n; ++i) {
            out.t[off + i] = o[i].t;
            out.prim_id[off + i] = o[i].prim;
            out.geom_id[off + i] = o[i].geom;
            out.u[off + i] = o[i].u;
            out.v[off + i] = o[i].v;
            if (o[i].prim >= 0) ++hits;
        }
        free(o);
        VK_CHK(pResetCommandPool(s->device, s->cmd_pool, 0));
    }
    st.traversal_time_s = trav_ms / 1e3;
    st.end_to_end_time_s = elapsed_seconds(t0, SteadyClock::now());
    st.num_hits = hits;
    return st;
}

QueryStats VulkanBackend::any_hit(const RayBatchView& rays, AnyHitView& out) const {
    if (!has_scene()) throw std::runtime_error("any_hit before build");
    VulkanBackend::Impl* s = impl_;
    QueryStats st{};
    st.num_rays = rays.count;
    st.query_type = "any";
    st.timing_method = "vk timestamp query";
    if (!rays.count) return st;

    const uint32_t max_chunk = static_cast<uint32_t>(std::min<std::size_t>(rays.count, config_.max_rays_per_launch));
    ensure_ray_buffers(s, max_chunk);
    update_descriptors(s);

    const auto t0 = SteadyClock::now();
    for (std::size_t off = 0; off < rays.count; off += max_chunk) {
        const uint32_t n = static_cast<uint32_t>(std::min(max_chunk, static_cast<uint32_t>(rays.count - off)));
        void* p = nullptr;
        const VkDeviceSize r3 = (VkDeviceSize)n * 3 * sizeof(float);
        const VkDeviceSize r1 = (VkDeviceSize)n * sizeof(float);
        const VkDeviceSize out_bytes = (VkDeviceSize)n * sizeof(VkHit);
        VK_CHK(pMapMemory(s->device, s->upload_stage.memory, 0, VK_WHOLE_SIZE, 0, &p));
        uint8_t* dst = static_cast<uint8_t*>(p);
        std::memcpy(dst, rays.origins + off * 3, r3);
        std::memcpy(dst + r3, rays.directions + off * 3, r3);
        std::memcpy(dst + r3 + r3, rays.tmin + off, r1);
        std::memcpy(dst + r3 + r3 + r1, rays.tmax + off, r1);
        pUnmapMemory(s->device, s->upload_stage.memory);

        VkCommandBufferBeginInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHK(pBeginCommandBuffer(s->cmd, &cb));

        // H2D: staging -> device-local ray buffers.
        VkBufferCopy cu0{0, 0, r3};
        pCmdCopyBuffer(s->cmd, s->upload_stage.buffer, s->origin_buf.buffer, 1, &cu0);
        VkBufferCopy cu1{r3, 0, r3};
        pCmdCopyBuffer(s->cmd, s->upload_stage.buffer, s->dir_buf.buffer, 1, &cu1);
        VkBufferCopy cu2{r3 + r3, 0, r1};
        pCmdCopyBuffer(s->cmd, s->upload_stage.buffer, s->tmin_buf.buffer, 1, &cu2);
        VkBufferCopy cu3{r3 + r3 + r1, 0, r1};
        pCmdCopyBuffer(s->cmd, s->upload_stage.buffer, s->tmax_buf.buffer, 1, &cu3);
        VkMemoryBarrier h2d{};
        h2d.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        h2d.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        h2d.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        pCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            0, 1, &h2d, 0, nullptr, 0, nullptr);

        pCmdResetQueryPool(s->cmd, s->query_pool, 0, 4);
        pCmdWriteTimestamp(s->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s->query_pool, 0);
        pCmdBindPipeline(s->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s->rayquery_pipeline);
        pCmdBindDescriptorSets(s->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s->rayquery_layout, 0, 1, &s->set, 0, nullptr);
        const uint32_t pc[2] = {n, 1};
        pCmdPushConstants(s->cmd, s->rayquery_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
        pCmdDispatch(s->cmd, (n + 63) / 64, 1, 1);
        pCmdWriteTimestamp(s->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s->query_pool, 1);

        // D2H: device-local out -> host-visible download staging.
        VkMemoryBarrier d2h{};
        d2h.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        d2h.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        d2h.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &d2h, 0, nullptr, 0, nullptr);
        VkBufferCopy cd{0, 0, out_bytes};
        pCmdCopyBuffer(s->cmd, s->out_buf.buffer, s->download_stage.buffer, 1, &cd);

        VK_CHK(pEndCommandBuffer(s->cmd));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &s->cmd;
        VK_CHK(pQueueSubmit(s->queue, 1, &si, s->fence));
        VK_CHK(pWaitForFences(s->device, 1, &s->fence, VK_TRUE, UINT64_MAX));
        VK_CHK(pResetFences(s->device, 1, &s->fence));
        uint64_t ts[2] = {0, 0};
        pGetQueryPoolResults(s->device, s->query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                             VK_QUERY_RESULT_64_BIT);
        st.traversal_time_s += static_cast<double>(ts[1] - ts[0]) *
                               static_cast<double>(s->timestamp_period) / 1e9;

        float* o = static_cast<float*>(malloc((size_t)n * 5 * sizeof(float)));
        VK_CHK(pMapMemory(s->device, s->download_stage.memory, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(o, p, out_bytes);
        pUnmapMemory(s->device, s->download_stage.memory);
        for (uint32_t i = 0; i < n; ++i) {
            const bool hit = reinterpret_cast<VkHit*>(o)[i].prim >= 0;
            out.hit[off + i] = hit ? 1 : 0;
            if (hit) ++st.num_hits;
        }
        free(o);
        VK_CHK(pResetCommandPool(s->device, s->cmd_pool, 0));
    }
    st.end_to_end_time_s = elapsed_seconds(t0, SteadyClock::now());
    return st;
}

Capabilities VulkanBackend::capabilities() const {
    Capabilities c{};
    c.backend_name = "vulkan";
    c.backend_version = "KHR_ray_query + KHR_ray_tracing_pipeline";
    c.device_type = "gpu";
    c.precision = "fp32";
    c.two_sided = true;
    c.watertight = true;  // hardware triangle intersection on indexed geometry
    c.supports_closest_hit = true;
    c.supports_any_hit = true;
    c.supports_packet_rays = false;
    c.supports_analytic_spheres = false;
    c.max_threads = 1;
    c.detail = "device=" + device_name_ + ", driver=" + driver_version_ + ", mode=" + config_.mode;
    return c;
}

}  // namespace rftrace
