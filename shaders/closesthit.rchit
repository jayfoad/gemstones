#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_scalar_block_layout : require

#include "common.glsl"

struct HitPayload {
    vec3 hitPos;
    float hitT;
    vec3 outwardNormal;
    uint instIdx;
    vec3 localDir;
    uint flags;
};

layout(location = 0) rayPayloadInEXT HitPayload payload;
hitAttributeEXT vec2 attribs;

layout(set = 0, binding = 2, std430) readonly buffer VertexBuffer {
    Vertex vertices[];
};
layout(set = 0, binding = 3, std430) readonly buffer IndexBuffer {
    uint indices[];
};
layout(set = 0, binding = 4, std430) readonly buffer MeshInfoBuffer {
    MeshInfo meshInfos[];
};

void main() {
    uint instIdx = uint(gl_InstanceCustomIndexEXT);
    uint primIdx = uint(gl_PrimitiveID);
    MeshInfo info = meshInfos[instIdx];

    uint i0 = indices[info.indexOffset + primIdx * 3u + 0u];
    uint i1 = indices[info.indexOffset + primIdx * 3u + 1u];
    uint i2 = indices[info.indexOffset + primIdx * 3u + 2u];

    Vertex v0 = vertices[info.vertexOffset + i0];
    Vertex v1 = vertices[info.vertexOffset + i1];
    Vertex v2 = vertices[info.vertexOffset + i2];

    vec3 objNormal;
    if ((info.flags & 2u) != 0u) {
        // Gemstones: exact flat crystallographic facet normal
        objNormal = normalize(cross(v1.pos.xyz - v0.pos.xyz, v2.pos.xyz - v0.pos.xyz));
    } else {
        // Smooth architectural & gold jewelry surfaces: interpolated vertex normals
        vec3 bary = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);
        objNormal = normalize(v0.normal.xyz * bary.x + v1.normal.xyz * bary.y + v2.normal.xyz * bary.z);
    }

    mat3 w2o3 = mat3(gl_WorldToObjectEXT);
    payload.hitPos = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    payload.hitT = gl_HitTEXT;
    payload.outwardNormal = normalize(transpose(w2o3) * objNormal);
    payload.instIdx = instIdx;
    payload.localDir = normalize(w2o3 * gl_WorldRayDirectionEXT);
    payload.flags = info.flags;
}
