/* Headerless Vulkan probe: lists physical devices visible to the Vulkan loader and their
 * ray-tracing-related device extensions. Avoids a dependency on Vulkan SDK headers by
 * declaring only the few ABI-stable structs it needs.
 * Build (Windows, VS developer environment): cl /nologo /O1 vk_probe.c
 * Build (Linux):                             gcc -O1 -o vk_probe vk_probe.c -ldl
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VK_LOADER_NAME "vulkan-1.dll"
#define VKAPI __stdcall /* VKAPI_CALL; ignored on x64 */
static void* open_loader(void) { return (void*)LoadLibraryA(VK_LOADER_NAME); }
static void* load_symbol(void* lib, const char* name) {
    return (void*)GetProcAddress((HMODULE)lib, name);
}
static void print_loader_error(void) { printf("win32 error %lu", GetLastError()); }
#else
#include <dlfcn.h>
#define VK_LOADER_NAME "libvulkan.so.1"
#define VKAPI
static void* open_loader(void) { return dlopen(VK_LOADER_NAME, RTLD_NOW); }
static void* load_symbol(void* lib, const char* name) { return dlsym(lib, name); }
static void print_loader_error(void) { printf("%s", dlerror()); }
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int sType; const void* pNext; const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName; uint32_t engineVersion; uint32_t apiVersion;
} AppInfo; /* VkApplicationInfo */
typedef struct {
    int sType; const void* pNext; uint32_t flags; const AppInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
} InstanceInfo; /* VkInstanceCreateInfo */
typedef struct { char extensionName[256]; uint32_t specVersion; } ExtensionProperties;

typedef void* (VKAPI* PFN_GetInstanceProcAddr)(void*, const char*);
typedef int (VKAPI* PFN_CreateInstance)(const InstanceInfo*, const void*, void**);
typedef int (VKAPI* PFN_EnumeratePhysicalDevices)(void*, uint32_t*, void**);
typedef void (VKAPI* PFN_GetPhysicalDeviceProperties)(void*, void*);
typedef int (VKAPI* PFN_EnumerateDeviceExtensionProperties)(void*, const char*, uint32_t*,
                                                            ExtensionProperties*);
typedef void (VKAPI* PFN_DestroyInstance)(void*, const void*);

int main(void) {
    void* lib = open_loader();
    if (!lib) { printf("vulkan.loader=missing ("); print_loader_error(); printf(")\n"); return 1; }
    printf("vulkan.loader=%s\n", VK_LOADER_NAME);
    PFN_GetInstanceProcAddr gipa = (PFN_GetInstanceProcAddr)load_symbol(lib, "vkGetInstanceProcAddr");
    if (!gipa) { printf("vulkan.loader=missing vkGetInstanceProcAddr\n"); return 1; }
    PFN_CreateInstance create_instance = (PFN_CreateInstance)gipa(NULL, "vkCreateInstance");

    AppInfo app = {0 /* APPLICATION_INFO */, NULL, "rftrace-probe", 1, "rftrace", 1, (1u << 22) | (3u << 12)};
    InstanceInfo ci = {1 /* INSTANCE_CREATE_INFO */, NULL, 0, &app, 0, NULL, 0, NULL};
    void* instance = NULL;
    int r = create_instance(&ci, NULL, &instance);
    printf("vulkan.create_instance=%d\n", r);
    if (r != 0) return 1;

    PFN_EnumeratePhysicalDevices enum_pd =
        (PFN_EnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
    PFN_GetPhysicalDeviceProperties get_props =
        (PFN_GetPhysicalDeviceProperties)gipa(instance, "vkGetPhysicalDeviceProperties");
    PFN_EnumerateDeviceExtensionProperties enum_ext =
        (PFN_EnumerateDeviceExtensionProperties)gipa(instance, "vkEnumerateDeviceExtensionProperties");
    PFN_DestroyInstance destroy_instance = (PFN_DestroyInstance)gipa(instance, "vkDestroyInstance");

    uint32_t n = 0;
    enum_pd(instance, &n, NULL);
    void* devices[16];
    if (n > 16) n = 16;
    enum_pd(instance, &n, devices);
    printf("vulkan.device_count=%u\n", n);
    for (uint32_t i = 0; i < n; ++i) {
        unsigned char props[2048]; /* >= sizeof(VkPhysicalDeviceProperties) */
        get_props(devices[i], props);
        const uint32_t* u = (const uint32_t*)props;
        /* Layout: apiVersion, driverVersion, vendorID, deviceID, deviceType, deviceName[256] @ offset 20 */
        printf("vulkan.device[%u].name=%s\nvulkan.device[%u].vendor=0x%x\nvulkan.device[%u].type=%u\n"
               "vulkan.device[%u].api=%u.%u.%u\n",
               i, (const char*)(props + 20), i, u[2], i, u[4], i, u[0] >> 22, (u[0] >> 12) & 0x3ffu,
               u[0] & 0xfffu);
        uint32_t m = 0;
        enum_ext(devices[i], NULL, &m, NULL);
        ExtensionProperties* ext = calloc(m, sizeof *ext);
        enum_ext(devices[i], NULL, &m, ext);
        for (uint32_t j = 0; j < m; ++j)
            if (strstr(ext[j].extensionName, "ray_") || strstr(ext[j].extensionName, "acceleration_structure"))
                printf("vulkan.device[%u].ext=%s\n", i, ext[j].extensionName);
        free(ext);
    }
    destroy_instance(instance, NULL);
    return 0;
}
