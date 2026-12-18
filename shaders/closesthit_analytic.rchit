#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_scalar_block_layout : require

#define ANALYTIC_PRIM_BINDING 9
#include "common.glsl"
#include "analytic.glsl"

// Closest hit on a curved solid. The intersection shader has found the exact surface point;
// the normal there is worked out here. All the solids are in one instance, so the material
// is the primitive's rather than the instance's.

layout(location = 0) rayPayloadInEXT HitPayload payload;

layout(set = 0, binding = 4, std430) readonly buffer MeshInfoBuffer {
    MeshInfo meshInfos[];
};

void main() {
    uint instIdx = uint(gl_InstanceCustomIndexEXT);
    mat3 w2o3 = mat3(gl_WorldToObjectEXT);
    payload.hitPos = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    payload.hitT = gl_HitTEXT;
    MeshInfo info = meshInfos[instIdx];
    uint prim = info.vertexOffset + uint(gl_PrimitiveID);
    vec3 objNormal = analyticNormal(prim, gl_HitKindEXT,
                                    gl_ObjectRayOriginEXT + gl_ObjectRayDirectionEXT * gl_HitTEXT);
    payload.outwardNormal = normalize(transpose(w2o3) * objNormal);
    payload.instIdx = instIdx;
    payload.localDir = normalize(w2o3 * gl_WorldRayDirectionEXT);
    payload.flags = info.flags | (analyticPrims[prim].info.z << 8);
}
