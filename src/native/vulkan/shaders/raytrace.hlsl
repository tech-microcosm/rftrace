// VK_KHR_ray_tracing_pipeline shaders (two-sided opaque triangles, closest-hit).

struct HitInfo {
    float t;
    int prim;
    int geom;
    float u;
    float v;
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure Scene;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> Origins;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> Directions;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> Tmin;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> Tmax;
[[vk::binding(5, 0)]] StructuredBuffer<int> GeomIds;
[[vk::binding(6, 0)]] RWStructuredBuffer<HitInfo> Out;

[shader("raygeneration")]
void rgen() {
    uint i = DispatchRaysIndex().x;
    RayDesc r;
    r.Origin = float3(Origins[i * 3], Origins[i * 3 + 1], Origins[i * 3 + 2]);
    r.Direction = float3(Directions[i * 3], Directions[i * 3 + 1], Directions[i * 3 + 2]);
    r.TMin = Tmin[i];
    r.TMax = Tmax[i];
    HitInfo payload = { 1.0 / 0.0, -1, -1, 0.0 / 0.0, 0.0 / 0.0 };
    TraceRay(Scene, RAY_FLAG_NONE, 0xff, 0, 0, 0, r, payload);
    Out[i] = payload;
}

[shader("miss")]
void miss(inout HitInfo payload) {
    // payload already holds miss sentinels
}

[shader("closesthit")]
void chs(inout HitInfo payload, BuiltInTriangleIntersectionAttributes attribs) {
    payload.t = RayTCurrent();
    payload.prim = PrimitiveIndex();
    payload.geom = GeomIds[payload.prim];
    payload.u = attribs.barycentrics.x;
    payload.v = attribs.barycentrics.y;
}