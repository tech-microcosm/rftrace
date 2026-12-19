// VK_KHR_ray_query inline closest/any-hit compute shader (two-sided opaque triangles).
// Matches the NVIDIA ray-query pattern: TraceRayInline, then read Committed* results.

struct Hit {
    float t;   // +inf on miss
    int prim;  // -1 on miss
    int geom;  // -1 on miss
    float u;   // NaN on miss
    float v;   // NaN on miss
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure Scene;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> Origins;     // (3R)
[[vk::binding(2, 0)]] RWStructuredBuffer<float> Directions;  // (3R)
[[vk::binding(3, 0)]] RWStructuredBuffer<float> Tmin;        // (R)
[[vk::binding(4, 0)]] RWStructuredBuffer<float> Tmax;        // (R)
[[vk::binding(5, 0)]] StructuredBuffer<int> GeomIds;         // (M)
[[vk::binding(6, 0)]] RWStructuredBuffer<Hit> Out;

[[vk::push_constant]] struct PC {
    uint numRays;
    uint anyHit;
} pc;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.numRays) return;

    RayDesc r;
    r.Origin = float3(Origins[i * 3], Origins[i * 3 + 1], Origins[i * 3 + 2]);
    r.Direction = float3(Directions[i * 3], Directions[i * 3 + 1], Directions[i * 3 + 2]);
    r.TMin = Tmin[i];
    r.TMax = Tmax[i];

    const uint flags = pc.anyHit ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(Scene, flags, 0xff, r);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            q.CommitNonOpaqueTriangleHit();
        }
        // opaque candidates auto-commit; the closest committed hit is tracked.
    }

    Hit hit = { 1.0 / 0.0, -1, -1, 0.0 / 0.0, 0.0 / 0.0 };
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        hit.t = q.CommittedRayT();
        hit.prim = q.CommittedPrimitiveIndex();
        hit.geom = GeomIds[hit.prim];
        const float2 uv = q.CommittedTriangleBarycentrics();
        hit.u = uv.x;
        hit.v = uv.y;
    }
    Out[i] = hit;
}