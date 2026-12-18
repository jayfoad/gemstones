#version 460
#extension GL_EXT_ray_tracing : require

#include "common.glsl"

layout(location = 0) rayPayloadInEXT HitPayload payload;

void main() {
    payload.hitT = -1.0;
    payload.instIdx = 0xFFFFFFFFu;
    payload.flags = 0u;
}
