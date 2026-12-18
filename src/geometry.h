#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <vector>

struct Vertex {
    glm::vec4 pos;    // xyz = position, w = u
    glm::vec4 normal; // xyz = normal,   w = v
};

// A piece of an exactly defined curved solid: a bounding box for the acceleration structure and
// the parameters of the surface inside it, which the intersection shader solves for. The layout
// matches AnalyticPrim in shaders/analytic.glsl.
struct AnalyticPrim {
    glm::vec4 boxMin;           // xyz = box
    glm::vec4 boxMax;           // xyz = box
    uint32_t type = 0;          // kPrim*
    uint32_t profilePoints = 0; // number of points in the profile (surfaces of revolution)
    uint32_t materialId = 0;    // filled in by the scene
    uint32_t pad = 0;
    glm::vec4 data[4];          // see shaders/analytic.glsl
};

enum : uint32_t {
    kPrimRevolved = 0, // profile of straight lines turned about the y axis: planes, cylinders, cones
    kPrimRing = 1,     // torus, or piece of a Dupin cyclide: a round bar that bends and tapers
};

// Either a triangle mesh (the faceted gems, the flat of the table) or a list of analytic
// primitives (everything curved)
struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<AnalyticPrim> prims;
    bool analytic() const { return !prims.empty(); }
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

// Showcase pedestal & metallic jewelry accents, as exact curved solids
// The table comes in two parts: `slab`, its flat top and bottom, which a few triangles describe
// exactly, and `rim`, the analytic solid that carries its round edge.
void createTable(float radius, float thickness, MeshData& slab, MeshData& rim);
MeshData createChamferedRing(float innerR, float outerR, float height);
MeshData createCrownPedestal(float ringR = 0.72f, float ringThickness = 0.045f);

} // namespace Geometry
