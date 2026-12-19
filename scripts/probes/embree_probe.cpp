// Embree 4 runtime probe: device creation, a one-triangle scene, and two rays with known
// results (one hit with analytic t/u/v/primID, one miss).
// Build (VS developer environment):
//   cl /nologo /EHsc /O1 /I<embree>/include embree_probe.cpp /link <embree>/lib/embree4.lib
// Run with <embree>/bin on the child PATH (embree4.dll, tbb12.dll).
#include <embree4/rtcore.h>

#include <cmath>
#include <cstdio>
#include <limits>

static void on_error(void*, RTCError code, const char* msg) {
    std::printf("embree.error=%d %s\n", static_cast<int>(code), msg ? msg : "");
}

static RTCRayHit make_ray(float ox, float oy, float oz, float dx, float dy, float dz) {
    RTCRayHit rh{};
    rh.ray.org_x = ox; rh.ray.org_y = oy; rh.ray.org_z = oz;
    rh.ray.dir_x = dx; rh.ray.dir_y = dy; rh.ray.dir_z = dz;
    rh.ray.tnear = 0.0f;
    rh.ray.tfar = std::numeric_limits<float>::infinity();
    rh.ray.mask = 0xFFFFFFFFu;
    rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    rh.hit.primID = RTC_INVALID_GEOMETRY_ID;
    return rh;
}

int main() {
    RTCDevice device = rtcNewDevice(nullptr);
    if (!device) {
        std::printf("embree.device=failed error=%d\n", static_cast<int>(rtcGetDeviceError(nullptr)));
        return 1;
    }
    rtcSetDeviceErrorFunction(device, on_error, nullptr);
    std::printf("embree.version=%lld\n",
                static_cast<long long>(rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_VERSION)));
    std::printf("embree.native_ray8_supported=%lld\n",
                static_cast<long long>(rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_NATIVE_RAY8_SUPPORTED)));
    std::printf("embree.backface_culling_enabled=%lld\n",
                static_cast<long long>(rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_BACKFACE_CULLING_ENABLED)));
    std::printf("embree.tasking_system=%lld\n",
                static_cast<long long>(rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_TASKING_SYSTEM)));

    RTCScene scene = rtcNewScene(device);
    RTCGeometry geom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
    auto* v = static_cast<float*>(rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_VERTEX, 0,
                                                          RTC_FORMAT_FLOAT3, 3 * sizeof(float), 3));
    auto* idx = static_cast<unsigned*>(rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_INDEX, 0,
                                                               RTC_FORMAT_UINT3, 3 * sizeof(unsigned), 1));
    if (!v || !idx) { std::printf("embree.buffers=failed\n"); return 1; }
    const float verts[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};  // triangle in z = 0
    for (int i = 0; i < 9; ++i) v[i] = verts[i];
    idx[0] = 0; idx[1] = 1; idx[2] = 2;
    rtcCommitGeometry(geom);
    rtcAttachGeometry(scene, geom);
    rtcReleaseGeometry(geom);
    rtcCommitScene(scene);

    // Expected hit: origin (0.25, 0.25, -1), direction +z -> t = 1, u = 0.25, v = 0.25, primID 0.
    RTCRayHit hit = make_ray(0.25f, 0.25f, -1.0f, 0.0f, 0.0f, 1.0f);
    rtcIntersect1(scene, &hit);
    RTCRayHit miss = make_ray(2.0f, 2.0f, -1.0f, 0.0f, 0.0f, 1.0f);
    rtcIntersect1(scene, &miss);

    const float tol = 1e-6f;
    const bool hit_ok = hit.hit.geomID == 0 && hit.hit.primID == 0 && std::fabs(hit.ray.tfar - 1.0f) <= tol &&
                        std::fabs(hit.hit.u - 0.25f) <= tol && std::fabs(hit.hit.v - 0.25f) <= tol;
    const bool miss_ok = miss.hit.geomID == RTC_INVALID_GEOMETRY_ID;
    std::printf("embree.hit_t=%.9g\nembree.hit_prim_id=%u\nembree.hit_uv=%.9g,%.9g\n", hit.ray.tfar,
                hit.hit.primID, hit.hit.u, hit.hit.v);
    std::printf("embree.miss_ok=%s\n", miss_ok ? "true" : "false");

    rtcReleaseScene(scene);
    const RTCError err = rtcGetDeviceError(device);
    rtcReleaseDevice(device);
    const bool ok = hit_ok && miss_ok && err == RTC_ERROR_NONE;
    std::printf("embree.result=%s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
