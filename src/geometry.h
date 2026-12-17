#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

struct Vertex {
    glm::vec4 pos;    // xyz = position, w = u
    glm::vec4 normal; // xyz = normal,   w = v
};

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    glm::vec3 boundsMin{0.0f};
    glm::vec3 boundsMax{0.0f};
    float boundingRadius = 1.0f;
};

namespace Geometry {

// Precision watertight lapidary cuts constructed via 3D half-space intersection
MeshData createRoundBrilliant();
MeshData createEmeraldCut();
MeshData createAsscherCut();
MeshData createCushionBrilliant();
MeshData createTrillionCut();
MeshData createMarquiseCut();
MeshData createRadiantCut();

// Showcase pedestal & metallic jewelry accents
MeshData createTable(float radius = 5.5f, float thickness = 0.35f, int segments = 128);
MeshData createChamferedRing(float innerR, float outerR, float height, int segments = 96);
MeshData createCrownPedestal(float ringR = 0.72f, float ringThickness = 0.045f, int segments = 96);

} // namespace Geometry
