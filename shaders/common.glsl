#ifndef COMMON_GLSL
#define COMMON_GLSL

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;
const uint MAX_LIGHTS = 4u;
const uint MAX_GEM_TARGETS = 12u;

const uint MAX_INSTANCES = 16u;

// Spotlight falloff is 1 / (d^2 + LIGHT_SOFTENING), shared by direct lighting and photon emission
const float LIGHT_SOFTENING = 1.5;

// Caustic irradiance map on the tabletop. Keep in sync with Renderer::kCausticRes / kCausticPhotons.
const uint CAUSTIC_RES = 1536u;
const float CAUSTIC_PHOTONS = 786432.0;
const float CAUSTIC_EXTENT = 3.9;      // maps [-3.9, +3.9] on XZ to [0, 1]
const float CAUSTIC_FP_SCALE = 64.0;   // fixed-point scale of the atomic accumulation buffer
const float CAUSTIC_GAIN = 2.2;        // artistic boost of caustic irradiance over the physical value

// The beam: a narrow collimated pencil of white light aimed at the centre diamond. It gets its
// own photons, on top of CAUSTIC_PHOTONS. Keep in sync with Renderer::kBeamPhotons.
const float BEAM_PHOTONS = 98304.0;

// Haze: a 3D grid over the set that records the light travelling through the air, so that a
// thin haze can make it visible. Keep in sync with Renderer::kHazeRes*.
const uvec3 HAZE_RES = uvec3(224u, 112u, 224u);
const vec3 HAZE_MIN = vec3(-2.8, 0.0, -2.8);
const vec3 HAZE_MAX = vec3(2.8, 2.8, 2.8);
const float HAZE_VOXEL = 5.6 / 224.0;  // cubic voxels, 2.5 cm
const float HAZE_FP_SCALE = 256.0;     // fixed-point scale of the atomic accumulation buffer
const float HAZE_SCATTER = 0.006;      // radiance scattered towards the eye per unit fluence and length

// The haze has two parts: a thin haze over the middle of the set, and a much denser layer of fog
// lying on the table, like the smoke from dry ice. How strongly each one shows the two kinds of
// light is an artistic choice: the beam is shown mostly by the thin haze, and the studio light
// that the gems redirect mostly by the fog, where it pools around the outer stones.
const float HAZE_FOG_HEIGHT = 0.30;     // height over which the fog thins out by a factor e
const float HAZE_BEAM_IN_FOG = 1.0;     // weight of the beam in the fog (1 = as in the thin haze)
const float HAZE_STUDIO_IN_HAZE = 0.4;  // weight of redirected studio light in the thin haze
const float HAZE_STUDIO_IN_FOG = 30.0;  // and in the fog
const float HAZE_BEAM_ENTRY_GAIN = 0.4; // dims the beam on its way in, so it does not drown the fans
const float HAZE_STUDIO_STRIDE = 8.0;      // one studio photon in this many is recorded in the haze
const float HAZE_BEAM_ENTRY_STRIDE = 16.0; // likewise for the beam's way in to the first facet

struct Vertex {
    vec4 pos;    // xyz = position, w = u
    vec4 normal; // xyz = normal,   w = v
};

struct Material {
    vec4 albedoAndType;     // xyz = base color / metal F0, w = type (0=table, 1=gold, 2=gem)
    vec4 absorptionAndIor;  // xyz = Beer-Lambert sigma_a RGB, w = base IOR (at 589.3nm)
    vec4 altAbsorpAndDisp;  // xyz = pleochroism alt sigma_a RGB, w = Cauchy B (um^2)
    vec4 opticAxisAndRough; // xyz = local optic axis, w = roughness / pleochroism strength
};

struct MeshInfo {
    uint vertexOffset; // analytic solids: index of their first primitive instead
    uint indexOffset;
    uint materialId;
    uint flags; // bit 0 = dynamic, bit 1 = gemstone
};

// Instance masks: the gems and the tabletop are triangles, the curved solids are boxes with
// an intersection shader. A ray inside a gem can only meet triangles, and says so, which
// spares it the solids. Mirror kMaskTriangles / kMaskSolids in src/renderer.h.
const uint MASK_TRIANGLES = 0x01u;
const uint MASK_SOLIDS = 0x02u;
const uint MASK_ALL = 0xFFu;

// What a closest-hit or miss shader tells the path tracer about the end of a ray
struct HitPayload {
    vec3 hitPos;
    float hitT;         // negative: the ray missed everything
    vec3 outwardNormal;
    uint instIdx;
    vec3 localDir;      // ray direction in the object space of what was hit
    uint flags;         // bits 0-7 = the instance's MeshInfo flags, bits 8 and up = material index
};

struct Light {
    vec4 posAndRadius;
    vec4 colorAndPower;
};

struct GemTarget {
    vec4 centerAndRadius;
};

struct SceneData {
    mat4 invView;
    mat4 invProj;
    mat4 viewProj;
    mat4 prevViewProj;
    vec4 cameraPosAndFov;
    vec4 dofParams;   // x = focusDist, y = apertureRadius, z = time, w = frameIndex
    vec4 studioMood;  // x = moodPhase, y = cos(studioAngle), z = sin(studioAngle), w = tableRadius
    uvec4 counts;     // x = numLights, y = numGems, z = width, w = height
    vec4 beamOriginAndRadius; // xyz = centre of the beam's source disc, w = beam radius
    vec4 beamDirAndPower;     // xyz = direction of travel, w = irradiance inside the beam
    Light lights[MAX_LIGHTS];
    GemTarget gems[MAX_GEM_TARGETS];
    mat4 prevFromCurr[MAX_INSTANCES]; // per instance: current world position -> previous frame's
};

// --- Fast PCG Random Number Generator ---
uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint seed) {
    seed = pcgHash(seed);
    return float(seed) * (1.0 / 4294967296.0);
}

vec2 rand2(inout uint seed) {
    return vec2(rand01(seed), rand01(seed));
}

// --- Orthonormal Basis (Duff et al. 2017) ---
void buildONB(vec3 n, out vec3 b1, out vec3 b2) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float b = n.x * n.y * a;
    b1 = vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    b2 = vec3(b, s + n.y * n.y * a, -n.y);
}

// --- CIE 1931 Spectral Wavelength (390..690 nm) -> White-Balanced Linear sRGB ---
vec3 wavelengthToRGB(float lambdaNm) {
    float t1 = (lambdaNm - 599.8) * (lambdaNm < 599.8 ? 0.0264 : 0.0323);
    float t2 = (lambdaNm - 442.0) * (lambdaNm < 442.0 ? 0.0624 : 0.0374);
    float t3 = (lambdaNm - 501.1) * (lambdaNm < 501.1 ? 0.0490 : 0.0382);
    float x = 1.056 * exp(-0.5 * t1 * t1) + 0.362 * exp(-0.5 * t2 * t2) - 0.065 * exp(-0.5 * t3 * t3);

    t1 = (lambdaNm - 568.8) * (lambdaNm < 568.8 ? 0.0213 : 0.0247);
    t2 = (lambdaNm - 530.9) * (lambdaNm < 530.9 ? 0.0613 : 0.0322);
    float y = 0.821 * exp(-0.5 * t1 * t1) + 0.286 * exp(-0.5 * t2 * t2);

    t1 = (lambdaNm - 437.0) * (lambdaNm < 437.0 ? 0.0845 : 0.0278);
    t2 = (lambdaNm - 459.0) * (lambdaNm < 459.0 ? 0.0385 : 0.0725);
    float z = 1.217 * exp(-0.5 * t1 * t1) + 0.681 * exp(-0.5 * t2 * t2);

    vec3 rgb = vec3(
         3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
         0.0557 * x - 0.2040 * y + 1.0570 * z
    );
    return max(rgb, vec3(0.0)) * vec3(1.70707, 2.60027, 2.74858);
}

// --- Cauchy Dispersion Formula anchored at Sodium D-line (589.3 nm) ---
float evalCauchyIOR(float nD, float cauchyB, float lambdaNm) {
    float lamUm = lambdaNm * 0.001;
    const float invD2 = 1.0 / (0.5893 * 0.5893);
    return nD + cauchyB * (1.0 / (lamUm * lamUm) - invD2);
}

// --- Beer-Lambert absorption with crystal pleochroism ---
// RGB absorption coefficients for a ray travelling along localRayDir (gem object space).
// Pleochroic stones absorb differently along their optic axis.
vec3 evalAbsorptionRGB(Material mat, vec3 localRayDir) {
    vec3 sigma = mat.absorptionAndIor.xyz;
    float pleoStrength = mat.opticAxisAndRough.w;
    if (pleoStrength > 0.001) {
        vec3 opticAxis = normalize(mat.opticAxisAndRough.xyz);
        float c = abs(dot(normalize(localRayDir), opticAxis));
        float blend = clamp(c * c * pleoStrength, 0.0, 1.0);
        sigma = mix(sigma, mat.altAbsorpAndDisp.xyz, blend);
    }
    return sigma;
}

// Absorption coefficient at one wavelength, interpolated between the blue (455 nm),
// green (535 nm) and red (625 nm) coefficients.
float evalSpectralAbsorption(Material mat, float lambdaNm, vec3 localRayDir) {
    vec3 sigma = evalAbsorptionRGB(mat, localRayDir);
    if (lambdaNm < 535.0) {
        return mix(sigma.b, sigma.g, smoothstep(445.0, 535.0, lambdaNm));
    }
    return mix(sigma.g, sigma.r, smoothstep(535.0, 625.0, lambdaNm));
}

// --- Exact Unpolarized Dielectric Fresnel ---
float fresnelDielectric(float cosThetaI, float etaI, float etaT) {
    cosThetaI = clamp(abs(cosThetaI), 0.0, 1.0);
    float sinThetaI = sqrt(max(0.0, 1.0 - cosThetaI * cosThetaI));
    float sinThetaT = (etaI / etaT) * sinThetaI;
    if (sinThetaT >= 1.0) return 1.0; // Total Internal Reflection
    float cosThetaT = sqrt(max(0.0, 1.0 - sinThetaT * sinThetaT));

    float rParl = ((etaT * cosThetaI) - (etaI * cosThetaT)) /
                  max((etaT * cosThetaI) + (etaI * cosThetaT), 1e-6);
    float rPerp = ((etaI * cosThetaI) - (etaT * cosThetaT)) /
                  max((etaI * cosThetaI) + (etaT * cosThetaT), 1e-6);
    return 0.5 * (rParl * rParl + rPerp * rPerp);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// --- GGX Microfacet Utilities ---
float distributionGGX(float NdotH, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometrySmith(float NdotV, float NdotL, float rough) {
    float r = rough + 1.0;
    float k = (r * r) * 0.125;
    float gV = NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
    float gL = NdotL / max(NdotL * (1.0 - k) + k, 1e-5);
    return gV * gL;
}

vec3 sampleGGXHalfVector(vec2 u, vec3 N, float rough) {
    float a = max(rough * rough, 0.002);
    float phi = TWO_PI * u.x;
    float cosTheta = sqrt((1.0 - u.y) / max(1.0 + (a * a - 1.0) * u.y, 1e-6));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));

    vec3 Hlocal = vec3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    vec3 b1, b2;
    buildONB(N, b1, b2);
    return normalize(b1 * Hlocal.x + b2 * Hlocal.y + N * Hlocal.z);
}

// --- Procedural satin slate tabletop ---
// Integer hash of the float bit patterns: unlike the usual fract()-based float hashes it does not
// amplify rounding differences, so every driver produces the same pattern.
float hash21(vec2 p) {
    uvec2 u = floatBitsToUint(p);
    uint h = (u.x * 0x9E3779B9u) ^ (u.y * 0x85EBCA6Bu + 0x165667B1u);
    h ^= h >> 16; h *= 0x7FEB352Du;
    h ^= h >> 15; h *= 0x846CA68Bu;
    h ^= h >> 16;
    return float(h >> 8) * (1.0 / 16777216.0);
}

float valueNoise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm2D(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 3; ++i) {
        v += amp * valueNoise2D(p);
        p = rot * p * 2.03 + vec2(13.7, 7.3);
        amp *= 0.5;
    }
    return v;
}

// A matte, neutral dark stone under a thin polish: the diffuse base is what makes the
// caustics visible, the polish gives faint mirror images of the gems.
void evalTableSurface(vec3 worldPos, out vec3 albedo, out float roughness, out vec3 F0) {
    float mottle = fbm2D(worldPos.xz * 0.9 + vec2(2.3, -1.7));
    albedo = vec3(0.092, 0.096, 0.106) * (0.86 + 0.28 * mottle);
    roughness = 0.045;
    F0 = vec3(0.04);
}

// --- World XZ <-> caustic texture UV mapping ---
vec2 worldToCausticUV(vec2 xz) {
    return xz / (2.0 * CAUSTIC_EXTENT) + 0.5;
}

// --- Jeweller's dark-field studio environment ---
// The studio frame turns with the camera (azimuth 0 = towards the camera), so the low softboxes
// always stand on the camera's side of the set, as a photographer would place them: they light
// the gems for the viewer and never mirror in the tabletop.
//   specularChain: the path arrives here straight from a gem facet. Only such paths see the
//   small sources (scene lights and pin spots); opaque surfaces get those through next-event
//   estimation, so including them again would double count.
vec3 evalStudioEnvironment(vec3 dir, SceneData scene, bool specularChain) {
    vec3 d = normalize(dir);
    float mood = scene.studioMood.x;
    float c = scene.studioMood.y;
    float s = scene.studioMood.z;
    vec3 rd = vec3(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
    float az = atan(rd.z, rd.x);

    // Dark backdrop with a faint glow at the horizon behind the set
    float elev = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 env = mix(vec3(0.004, 0.005, 0.008), vec3(0.014, 0.017, 0.026), pow(elev, 1.5));
    float horizon = exp(-abs(d.y - 0.03) * 6.0);
    float farSide = smoothstep(0.2, -0.9, rd.x);
    env += mix(vec3(0.030, 0.040, 0.062), vec3(0.055, 0.040, 0.030), mood) * horizon * (0.35 + 0.65 * farSide);

    // Overhead ring softbox, broken into four segments
    float ringBand = exp(-pow((d.y - 0.87) / 0.050, 2.0));
    float ringBreak = smoothstep(-0.2, 0.3, sin(az * 4.0 + 0.6));
    env += vec3(3.8, 3.9, 4.1) * ringBand * (0.25 + 0.75 * ringBreak);

    // Key strip, warm, to the right of the camera
    float key = smoothstep(0.17, 0.05, abs(az - 0.80)) *
                smoothstep(0.08, 0.16, d.y) * smoothstep(0.74, 0.62, d.y);
    env += mix(vec3(8.2, 7.6, 6.9), vec3(7.2, 7.6, 8.2), mood) * key;

    // Fill strip, cool, to the left
    float fill = smoothstep(0.15, 0.04, abs(az + 1.05)) *
                 smoothstep(0.10, 0.20, d.y) * smoothstep(0.70, 0.58, d.y);
    env += mix(vec3(5.0, 6.2, 8.0), vec3(7.4, 5.9, 4.8), mood) * fill;

    // Narrow accent strip just off the camera axis
    float accent = smoothstep(0.060, 0.012, abs(az + 0.22)) *
                   smoothstep(0.22, 0.30, d.y) * smoothstep(0.68, 0.58, d.y);
    env += vec3(9.5, 9.3, 9.0) * accent;

    if (specularChain) {
        // The scene's spotlights, seen as small discs
        for (uint i = 0u; i < scene.counts.x; ++i) {
            vec3 lDir = normalize(scene.lights[i].posAndRadius.xyz);
            float spot = pow(max(dot(d, lDir), 0.0), (i < 2u) ? 9000.0 : 700.0);
            env += scene.lights[i].colorAndPower.xyz * spot * ((i < 2u) ? 1.5 : 0.45);
        }

        // A canopy of pin spots: tiny, very bright sources are what a dispersive stone
        // splits into separate spectral flashes ("fire").
        if (d.y > 0.20) {
            vec2 g = vec2(az * 5.5, asin(clamp(d.y, -1.0, 1.0)) * 9.0);
            vec2 cell = floor(g);
            vec2 f = fract(g) - 0.5;
            float h = hash21(cell + vec2(17.0, 31.0));
            vec2 jit = (vec2(hash21(cell + 3.7), hash21(cell + 9.1)) - 0.5) * 0.55;
            float r = length((f - jit) * vec2(max(cos(asin(clamp(d.y, -1.0, 1.0))), 0.15), 1.0));
            float pin = smoothstep(0.070, 0.040, r) * step(0.50, h);
            vec3 tint = mix(vec3(1.0, 0.93, 0.84), vec3(0.86, 0.94, 1.0), hash21(cell + 5.3));
            env += tint * pin * 55.0 * smoothstep(0.20, 0.32, d.y);
        }
    }

    return env;
}

// --- Catmull-Rom (bicubic) texture fetch built from 9 bilinear taps ---
vec3 sampleCatmullRom(sampler2D tex, vec2 uv, vec2 texSize) {
    vec2 samplePos = uv * texSize;
    vec2 texPos1 = floor(samplePos - 0.5) + 0.5;
    vec2 f = samplePos - texPos1;

    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (-0.5 + 0.5 * f);

    vec2 w12 = w1 + w2;
    vec2 offset12 = w2 / w12;

    vec2 texPos0 = (texPos1 - 1.0) / texSize;
    vec2 texPos3 = (texPos1 + 2.0) / texSize;
    vec2 texPos12 = (texPos1 + offset12) / texSize;

    vec3 result = vec3(0.0);
    result += textureLod(tex, vec2(texPos0.x, texPos0.y), 0.0).rgb * (w0.x * w0.y);
    result += textureLod(tex, vec2(texPos12.x, texPos0.y), 0.0).rgb * (w12.x * w0.y);
    result += textureLod(tex, vec2(texPos3.x, texPos0.y), 0.0).rgb * (w3.x * w0.y);

    result += textureLod(tex, vec2(texPos0.x, texPos12.y), 0.0).rgb * (w0.x * w12.y);
    result += textureLod(tex, vec2(texPos12.x, texPos12.y), 0.0).rgb * (w12.x * w12.y);
    result += textureLod(tex, vec2(texPos3.x, texPos12.y), 0.0).rgb * (w3.x * w12.y);

    result += textureLod(tex, vec2(texPos0.x, texPos3.y), 0.0).rgb * (w0.x * w3.y);
    result += textureLod(tex, vec2(texPos12.x, texPos3.y), 0.0).rgb * (w12.x * w3.y);
    result += textureLod(tex, vec2(texPos3.x, texPos3.y), 0.0).rgb * (w3.x * w3.y);

    return max(result, vec3(0.0));
}

#endif // COMMON_GLSL
