#pragma once

#include "geometry.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

static constexpr uint32_t kMaxLights = 4;
static constexpr uint32_t kMaxGemTargets = 12;
static constexpr uint32_t kMaxInstances = 16;

struct alignas(16) GpuMaterial {
    glm::vec4 albedoAndType;     // xyz = base color / F0, w = type (0=table, 1=gold, 2=gem)
    glm::vec4 absorptionAndIor;  // xyz = Beer-Lambert sigma_a RGB, w = base IOR (at 589nm)
    glm::vec4 altAbsorpAndDisp;  // xyz = pleochroism alt sigma_a RGB, w = Cauchy B (um^2)
    glm::vec4 opticAxisAndRough; // xyz = local crystal optic axis, w = roughness / pleo strength
};

struct alignas(16) GpuMeshInfo {
    uint32_t vertexOffset; // analytic solids: index of their first primitive instead
    uint32_t indexOffset;
    uint32_t materialId;
    uint32_t flags; // bit 0 = dynamic, bit 1 = gemstone
};

struct alignas(16) GpuLight {
    glm::vec4 posAndRadius;  // xyz = world position, w = sphere radius
    glm::vec4 colorAndPower; // xyz = linear HDR intensity, w = share of caustic photons
};

struct alignas(16) GpuGemTarget {
    glm::vec4 centerAndRadius; // xyz = world center, w = world bounding radius
};

struct alignas(16) SceneUBO {
    glm::mat4 invView;
    glm::mat4 invProj;
    glm::mat4 viewProj;
    glm::mat4 prevViewProj;
    glm::vec4 cameraPosAndFov;    // xyz = pos, w = vertical fov radians
    glm::vec4 dofParams;          // x = focusDist, y = apertureRadius, z = time, w = frameIndex
    glm::vec4 studioMood;         // x = mood phase, y/z = cos/sin of studio azimuth, w = tableRadius
    glm::uvec4 counts;            // x = numLights, y = numGems, z = width, w = height
    glm::vec4 beamOriginAndRadius; // xyz = centre of the beam's source disc, w = beam radius
    glm::vec4 beamDirAndPower;     // xyz = direction of travel, w = irradiance inside the beam
    GpuLight lights[kMaxLights];
    GpuGemTarget gems[kMaxGemTargets];
    glm::mat4 prevFromCurr[kMaxInstances]; // per instance: current world position -> previous frame's
};

struct SceneInstance {
    uint32_t meshIndex = 0;
    uint32_t materialId = 0;
    uint32_t flags = 0;
    glm::mat4 transform{1.0f};
    glm::vec3 worldCenter{0.0f};
    float worldRadius = 0.0f;
};

class Scene {
public:
    Scene();

    void update(float timeSec, uint32_t frameIndex, uint32_t width, uint32_t height);

    const std::vector<MeshData>& meshes() const { return meshes_; }
    const std::vector<GpuMaterial>& materials() const { return materials_; }
    const std::vector<SceneInstance>& instances() const { return instances_; }
    const SceneUBO& ubo() const { return ubo_; }

    float tableRadius() const { return 5.5f; }

private:
    std::vector<MeshData> meshes_;
    std::vector<GpuMaterial> materials_;
    std::vector<SceneInstance> instances_;
    SceneUBO ubo_{};
    glm::mat4 prevViewProj_{1.0f};
    std::vector<glm::mat4> prevTransforms_;
    bool hasPrevFrame_ = false;
};
