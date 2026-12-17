#version 460
#extension GL_EXT_ray_tracing : require

struct HitPayload {
    vec3 hitPos;
    float hitT;
    vec3 outwardNormal;
    uint instIdx;
    vec3 localDir;
    uint flags;
};

layout(location = 0) rayPayloadInEXT HitPayload payload;

void main() {
    payload.hitT = -1.0;
    payload.instIdx = 0xFFFFFFFFu;
    payload.flags = 0u;
}
