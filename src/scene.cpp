#include "scene.h"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace {

enum MeshId : uint32_t {
    kMeshTable = 0, // the flat top and bottom of the table
    kMeshSolids,    // everything curved: the table's rim, the gold rings and the pedestal
    kMeshRoundBrilliant,
    kMeshEmeraldCut,
    kMeshAsscherCut,
    kMeshCushionCut,
    kMeshTrillionCut,
    kMeshMarquiseCut,
    kMeshRadiantCut,
};

// Instance of the centre diamond; the other gems follow it
constexpr size_t kInstCentreDiamond = 2;

enum MaterialId : uint32_t {
    kMatTable = 0,
    kMatGold,
    kMatDiamond,
    kMatEmerald,
    kMatRuby,
    kMatSapphire,
    kMatAmethyst,
    kMatAlexandrite,
    kMatGoldenSphene,
};

constexpr uint32_t kFlagDynamic = 1u << 0;
constexpr uint32_t kFlagGemstone = 1u << 1;

} // namespace

Scene::Scene() {
    // 1. Build the geometry: exact curved solids for the gold and the rim of the table,
    //    triangle meshes for what is flat: the gems' facets and the tabletop
    MeshData tableSlab, tableRim;
    Geometry::createTable(tableRadius(), 0.36f, tableSlab, tableRim);
    meshes_.push_back(std::move(tableSlab));

    // All the curved solids share one mesh, hence one acceleration structure and one instance,
    // so that a ray has a single extra structure to search however many solids there are.
    // Each primitive carries its own material.
    MeshData solids;
    solids.boundsMin = glm::vec3(1e9f);
    solids.boundsMax = glm::vec3(-1e9f);
    auto addSolid = [&solids](const MeshData& part, uint32_t materialId) {
        for (AnalyticPrim prim : part.prims) {
            prim.materialId = materialId;
            solids.prims.push_back(prim);
        }
        solids.boundsMin = glm::min(solids.boundsMin, part.boundsMin);
        solids.boundsMax = glm::max(solids.boundsMax, part.boundsMax);
        solids.boundingRadius = std::max(solids.boundingRadius, part.boundingRadius);
    };
    addSolid(tableRim, kMatTable);
    addSolid(Geometry::createChamferedRing(1.06f, 1.11f, 0.014f), kMatGold);
    addSolid(Geometry::createChamferedRing(2.74f, 2.80f, 0.014f), kMatGold);
    addSolid(Geometry::createCrownPedestal(0.70f, 0.042f), kMatGold);
    meshes_.push_back(std::move(solids));
    meshes_.push_back(Geometry::createRoundBrilliant());
    meshes_.push_back(Geometry::createEmeraldCut());
    meshes_.push_back(Geometry::createAsscherCut());
    meshes_.push_back(Geometry::createCushionBrilliant());
    meshes_.push_back(Geometry::createTrillionCut());
    meshes_.push_back(Geometry::createMarquiseCut());
    meshes_.push_back(Geometry::createRadiantCut());

    // 2. Materials. The last component of the third vector is the Cauchy dispersion coefficient
    //    B (um^2). The values are somewhat above the real stones' (diamond ~0.013, corundum,
    //    beryl and quartz ~0.004) to bring out the fire, but the coloured stones are kept modest:
    //    their body colour hides most fire anyway and strong dispersion costs spectral noise.
    materials_.resize(9);

    // Polished dark slate tabletop (type = 0; shaded procedurally in the shaders)
    materials_[kMatTable] = {
        glm::vec4(0.15f, 0.155f, 0.168f, 0.0f),
        glm::vec4(0.0f, 0.0f, 0.0f, 1.52f),
        glm::vec4(0.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.075f),
    };

    // Brushed champagne gold jewelry metal (type = 1)
    materials_[kMatGold] = {
        glm::vec4(0.96f, 0.78f, 0.44f, 1.0f),
        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f),
        glm::vec4(0.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.14f),
    };

    // Type IIa Sovereign Diamond: n_d = 2.417, strong Cauchy fire B = 0.022 um^2
    materials_[kMatDiamond] = {
        glm::vec4(1.0f, 1.0f, 1.0f, 2.0f),
        glm::vec4(0.014f, 0.010f, 0.008f, 2.417f),
        glm::vec4(0.014f, 0.010f, 0.008f, 0.019f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
    };

    // Colombian Emerald: n_d = 1.585, lush emerald Beer-Lambert absorption
    materials_[kMatEmerald] = {
        glm::vec4(1.0f, 1.0f, 1.0f, 2.0f),
        glm::vec4(2.90f, 0.14f, 2.10f, 1.585f),
        glm::vec4(2.90f, 0.14f, 2.10f, 0.006f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
    };

    // Burmese Pigeon-Blood Ruby: n_d = 1.770, deep crimson Beer-Lambert absorption
    materials_[kMatRuby] = {
        glm::vec4(1.0f, 1.0f, 1.0f, 2.0f),
        glm::vec4(0.11f, 3.30f, 2.45f, 1.770f),
        glm::vec4(0.11f, 3.30f, 2.45f, 0.007f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
    };

    // Kashmir Royal Sapphire: n_d = 1.770, velvety royal cobalt-blue absorption
    materials_[kMatSapphire] = {
        glm::vec4(1.0f, 1.0f, 1.0f, 2.0f),
        glm::vec4(3.10f, 1.25f, 0.10f, 1.770f),
        glm::vec4(3.10f, 1.25f, 0.10f, 0.007f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
    };

    // Siberian Imperial Amethyst: n_d = 1.550, vivid violet-purple with subtle magenta dichroism
    materials_[kMatAmethyst] = {
        glm::vec4(1.0f, 1.0f, 1.0f, 2.0f),
        glm::vec4(0.55f, 2.60f, 0.25f, 1.550f),
        glm::vec4(0.28f, 2.75f, 0.65f, 0.007f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.45f),
    };

    // Pleochroic Alexandrite / Tanzanite-like: shifts teal-emerald <-> royal plum-crimson by crystal axis!
    materials_[kMatAlexandrite] = {
        glm::vec4(1.0f, 1.0f, 1.0f, 2.0f),
        glm::vec4(2.60f, 0.18f, 0.55f, 1.746f), // emerald-teal along ordinary rays
        glm::vec4(0.26f, 2.85f, 0.48f, 0.008f), // royal plum-magenta along optic axis
        glm::vec4(0.0f, 0.35f, 0.937f, 1.0f),   // optic axis along elongated marquise length
    };

    // Imperial Golden Sphene: n_d = 1.96, EXTREME dispersion (higher than diamond!) + fiery honey-gold absorption
    materials_[kMatGoldenSphene] = {
        glm::vec4(1.0f, 1.0f, 1.0f, 2.0f),
        glm::vec4(0.10f, 0.48f, 3.10f, 1.960f),
        glm::vec4(0.10f, 0.48f, 3.10f, 0.024f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
    };

    // 3. Allocate instance slots (12 instances total: 2 static architecture + 10 gemstones).
    //    The material given for the solids is not used: their primitives have their own.
    instances_.resize(12);
    instances_[0] = {kMeshTable, kMatTable, 0, glm::mat4(1.0f)};
    instances_[1] = {kMeshSolids, kMatGold, 0, glm::mat4(1.0f)};

    // Hero & accent gemstones
    instances_[2] = {kMeshRoundBrilliant, kMatDiamond,      kFlagDynamic | kFlagGemstone};
    instances_[3] = {kMeshEmeraldCut,     kMatEmerald,      kFlagDynamic | kFlagGemstone};
    instances_[4] = {kMeshCushionCut,     kMatRuby,         kFlagDynamic | kFlagGemstone};
    instances_[5] = {kMeshAsscherCut,     kMatSapphire,     kFlagDynamic | kFlagGemstone};
    instances_[6] = {kMeshTrillionCut,    kMatAmethyst,     kFlagDynamic | kFlagGemstone};
    instances_[7] = {kMeshMarquiseCut,    kMatAlexandrite,  kFlagDynamic | kFlagGemstone};
    instances_[8] = {kMeshRadiantCut,     kMatGoldenSphene, kFlagDynamic | kFlagGemstone};

    // 3 accent loose round brilliant diamonds resting directly on the table
    instances_[9]  = {kMeshRoundBrilliant, kMatDiamond, kFlagDynamic | kFlagGemstone};
    instances_[10] = {kMeshRoundBrilliant, kMatDiamond, kFlagDynamic | kFlagGemstone};
    instances_[11] = {kMeshRoundBrilliant, kMatDiamond, kFlagDynamic | kFlagGemstone};

    if (instances_.size() > kMaxInstances) {
        throw std::runtime_error("Scene has more instances than kMaxInstances.");
    }
    update(0.0f, 0, 1600, 900);
}

void Scene::update(float t, uint32_t frameIndex, uint32_t width, uint32_t height) {
    // --- Autonomous Gemstone Choreography ---
    auto setGemTransform = [&](size_t idx, const glm::vec3& pos, float scale,
                               float yaw, float tiltX, float tiltZ) {
        glm::mat4 m(1.0f);
        m = glm::translate(m, pos);
        m = glm::rotate(m, yaw, glm::vec3(0.0f, 1.0f, 0.0f));
        m = glm::rotate(m, tiltX, glm::vec3(1.0f, 0.0f, 0.0f));
        m = glm::rotate(m, tiltZ, glm::vec3(0.0f, 0.0f, 1.0f));
        m = glm::scale(m, glm::vec3(scale));
        instances_[idx].transform = m;
        instances_[idx].worldCenter = pos;
        instances_[idx].worldRadius = meshes_[instances_[idx].meshIndex].boundingRadius * scale;
    };

    // 2: Sovereign Diamond centerpiece — levitating & slowly precessing above the sculpted gold crown
    {
        float hoverY = 0.88f + 0.045f * std::sin(t * 0.55f);
        float yaw = t * 0.24f + 0.4f;
        float tiltX = 0.22f + 0.07f * std::sin(t * 0.37f);
        float tiltZ = 0.09f * std::cos(t * 0.43f);
        setGemTransform(kInstCentreDiamond, glm::vec3(0.0f, hoverY, 0.0f), 0.76f, yaw, tiltX, tiltZ);
    }

    // 3..8: Six royal colored gemstones arranged in an organic showcase gallery ring
    struct RingGemSpec {
        size_t idx;
        float baseAngle;
        float radius;
        float scale;
        float baseY;
        float spinSpeed;
        float tiltBase;
        float phase;
    };
    const RingGemSpec ringGems[6] = {
        {3, 0.32f, 1.92f, 0.58f, 0.43f,  0.19f, 0.26f, 0.0f}, // Colombian Emerald
        {4, 1.38f, 1.96f, 0.55f, 0.44f, -0.21f, 0.22f, 1.1f}, // Burmese Ruby
        {5, 2.42f, 1.88f, 0.56f, 0.47f,  0.17f, 0.20f, 2.3f}, // Kashmir Sapphire (Asscher)
        {6, 3.48f, 1.98f, 0.57f, 0.42f, -0.23f, 0.28f, 3.5f}, // Siberian Amethyst (Trillion)
        {7, 4.52f, 1.94f, 0.64f, 0.42f,  0.25f, 0.24f, 4.7f}, // Pleochroic Alexandrite (Marquise)
        {8, 5.56f, 1.90f, 0.56f, 0.44f, -0.18f, 0.25f, 5.6f}, // Imperial Golden Sphene (Radiant)
    };

    for (const auto& g : ringGems) {
        // Gentle orbital drift around the pedestal (+ slow harmonic vertical float)
        float ang = g.baseAngle + 0.045f * std::sin(t * 0.12f + g.phase);
        float y = g.baseY + 0.032f * std::sin(t * 0.62f + g.phase);
        glm::vec3 pos(g.radius * std::cos(ang), y, g.radius * std::sin(ang));
        float yaw = t * g.spinSpeed + g.phase;
        float tiltX = g.tiltBase + 0.08f * std::sin(t * 0.41f + g.phase);
        float tiltZ = 0.08f * std::cos(t * 0.35f + g.phase * 1.3f);
        setGemTransform(g.idx, pos, g.scale, yaw, tiltX, tiltZ);
    }

    // 9..11: Three loose accent round brilliant diamonds resting naturally tilted on their pavilions
    // (Round brilliant pavilion angle = 40.75 deg = 0.711 rad -> tilted ~0.72 rad rests cleanly on pavilion!)
    struct AccentSpec {
        size_t idx;
        float angle;
        float radius;
        float scale;
        float spin;
    };
    const AccentSpec accents[3] = {
        {9,  0.88f, 1.36f, 0.27f,  0.14f},
        {10, 2.95f, 1.40f, 0.24f, -0.16f},
        {11, 5.02f, 1.34f, 0.26f,  0.12f},
    };
    for (const auto& a : accents) {
        glm::vec3 pos(a.radius * std::cos(a.angle), a.scale * 0.66f, a.radius * std::sin(a.angle));
        // Slight slow turntable rotation in place on the table
        setGemTransform(a.idx, pos, a.scale, t * a.spin + a.angle, 0.71f, 0.0f);
    }

    // --- Autonomous Cinematic Camera Choreography ---
    // Smooth multi-harmonic sweep: orbits steadily, gently swooping between dramatic low macro hero views
    // and elevated showcase views that show the caustics spread over the table.
    const float camAzimuth = t * 0.115f + 0.55f;
    const float elevWave = 0.5f - 0.5f * std::cos(t * 0.16f); // smooth 0..1 cycle (~39s period)
    const float camDist = glm::mix(4.65f, 5.55f, elevWave) + 0.22f * std::sin(t * 0.23f);
    const float camHeight = glm::mix(1.38f, 3.10f, elevWave) + 0.14f * std::sin(t * 0.31f);

    glm::vec3 camPos(camDist * std::cos(camAzimuth), camHeight, camDist * std::sin(camAzimuth));
    glm::vec3 camTarget(
        0.18f * std::cos(t * 0.19f),
        glm::mix(0.62f, 0.44f, elevWave),
        0.18f * std::sin(t * 0.17f));

    const float fovY = glm::radians(38.0f);
    const float aspect = static_cast<float>(width) / static_cast<float>(std::max(height, 1u));
    glm::mat4 view = glm::lookAt(camPos, camTarget, glm::vec3(0.0f, 1.0f, 0.0f));
    glm::mat4 proj = glm::perspective(fovY, aspect, 0.05f, 100.0f);
    proj[1][1] *= -1.0f; // Vulkan NDC Y-down

    glm::mat4 viewProj = proj * view;
    if (!hasPrevFrame_) {
        prevViewProj_ = viewProj;
        prevTransforms_.resize(instances_.size());
        for (size_t i = 0; i < instances_.size(); ++i) {
            prevTransforms_[i] = instances_[i].transform;
        }
        hasPrevFrame_ = true;
    }

    ubo_.invView = glm::inverse(view);
    ubo_.invProj = glm::inverse(proj);
    ubo_.viewProj = viewProj;
    ubo_.prevViewProj = prevViewProj_;
    prevViewProj_ = viewProj;

    // Motion of each instance since the previous frame, for temporal reprojection of moving gems
    for (size_t i = 0; i < instances_.size(); ++i) {
        ubo_.prevFromCurr[i] = prevTransforms_[i] * glm::inverse(instances_[i].transform);
        prevTransforms_[i] = instances_[i].transform;
    }

    // Subtle cinematic Depth-of-Field focused smoothly on the Sovereign Diamond centerpiece
    float focusDist = glm::length(instances_[kInstCentreDiamond].worldCenter - camPos);
    ubo_.cameraPosAndFov = glm::vec4(camPos, fovY);
    ubo_.dofParams = glm::vec4(focusDist, 0.005f, t, static_cast<float>(frameIndex));

    // Slowly evolving studio mood (0..1 phase drives the warm/cool balance). The softboxes keep
    // to the camera's side of the set and sway slowly around it.
    float moodPhase = 0.5f + 0.5f * std::sin(t * 0.085f);
    float studioAngle = camAzimuth + 0.30f * std::sin(t * 0.21f);
    ubo_.studioMood = glm::vec4(moodPhase, std::cos(studioAngle), std::sin(studioAngle), tableRadius());

    // --- Spotlights ---
    // One dominant key light, so its gem shadows stay dark enough for the caustics inside them
    // to read, plus a rim light and two weak fills. The last component of each light's second
    // vector is its share of the caustic photons, roughly proportional to its intensity.
    float l1Ang = t * 0.18f + 0.8f;
    float l2Ang = l1Ang + glm::pi<float>() * 0.82f + 0.25f * std::sin(t * 0.11f);
    float l3Ang = -t * 0.13f + 2.4f;

    glm::vec3 keyWarm = glm::mix(glm::vec3(1.06f, 0.99f, 0.92f), glm::vec3(1.00f, 1.00f, 1.03f), moodPhase);
    glm::vec3 keyCool = glm::mix(glm::vec3(0.86f, 0.95f, 1.12f), glm::vec3(1.08f, 0.94f, 0.84f), moodPhase);

    // Light 0: key spotlight, small so that shadows and caustics are crisp
    ubo_.lights[0] = {
        glm::vec4(4.6f * std::cos(l1Ang), 4.7f + 0.45f * std::sin(t * 0.21f), 4.6f * std::sin(l1Ang), 0.11f),
        glm::vec4(keyWarm * 80.0f, 0.62f),
    };
    // Light 1: rim spotlight, roughly opposite the key
    ubo_.lights[1] = {
        glm::vec4(4.9f * std::cos(l2Ang), 3.9f + 0.35f * std::cos(t * 0.17f), 4.9f * std::sin(l2Ang), 0.16f),
        glm::vec4(keyCool * 26.0f, 0.22f),
    };
    // Light 2: soft overhead fill
    ubo_.lights[2] = {
        glm::vec4(1.4f * std::cos(l3Ang), 6.2f, 1.4f * std::sin(l3Ang), 0.55f),
        glm::vec4(glm::vec3(0.98f, 0.99f, 1.02f) * 12.0f, 0.10f),
    };
    // Light 3: low grazing fill, skims the table and the lower pavilion facets
    ubo_.lights[3] = {
        glm::vec4(5.8f * std::cos(l3Ang + 1.8f), 1.85f, 5.8f * std::sin(l3Ang + 1.8f), 0.40f),
        glm::vec4(glm::mix(glm::vec3(1.0f, 0.85f, 0.68f), glm::vec3(0.75f, 0.90f, 1.08f), moodPhase) * 7.0f, 0.06f),
    };

    // --- Beam ---
    // A pencil of white light that plays slowly over the crown of the centre diamond. It comes
    // in from the side of the frame, where a beam shows its full length, and fades out for a
    // while every minute or so.
    {
        const float az = camAzimuth + glm::half_pi<float>() + 0.45f * std::sin(t * 0.13f);
        const float el = glm::radians(52.0f + 10.0f * std::sin(t * 0.09f + 1.0f));
        const glm::vec3 toSource(std::cos(el) * std::cos(az), std::sin(el), std::cos(el) * std::sin(az));
        const glm::vec3 target = instances_[kInstCentreDiamond].worldCenter +
            glm::vec3(0.26f * std::sin(t * 0.31f), 0.10f, 0.26f * std::cos(t * 0.23f));
        const float envelope = glm::smoothstep(-0.35f, 0.15f, std::sin(t * 0.11f + 1.0f));
        ubo_.beamOriginAndRadius = glm::vec4(target + toSource * 5.0f, 0.016f);
        ubo_.beamDirAndPower = glm::vec4(-toSource, 6000.0f * envelope);
    }

    // Pack gemstone bounding spheres for targeted spectral caustic photon emission
    uint32_t gemCount = 0;
    for (const auto& inst : instances_) {
        if ((inst.flags & kFlagGemstone) && gemCount < kMaxGemTargets) {
            ubo_.gems[gemCount++] = {glm::vec4(inst.worldCenter, inst.worldRadius)};
        }
    }

    ubo_.counts = glm::uvec4(kMaxLights, gemCount, width, height);
}
