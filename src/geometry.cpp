#include "geometry.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace Geometry {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Circle {
    glm::dvec2 centre;
    double radius;
};

// The circle that touches circle `s` at the point s.centre + s.radius * e and touches circle
// `k` as well: either with both outside it, or with both inside
Circle circleTouching(const Circle& s, glm::dvec2 e, const Circle& k, bool outside) {
    const glm::dvec2 q = s.centre + s.radius * e;
    const glm::dvec2 w = q - k.centre;
    const double sign = outside ? 1.0 : -1.0;
    const double radius = sign * (k.radius * k.radius - glm::dot(w, w)) / (2.0 * (glm::dot(e, w) - k.radius));
    return {q + sign * radius * e, radius};
}
constexpr double kEps = 1e-7;

struct HalfSpace {
    glm::dvec3 n; // unit outward normal
    double d;     // dot(n, p) <= d
};

struct ConvexFace {
    glm::dvec3 n;
    double d;
    std::vector<glm::dvec3> verts; // CCW when viewed from outside
};

class ConvexPolyhedron {
public:
    ConvexPolyhedron(double extent = 4.0) {
        // Initialize with axis-aligned cube [-extent, extent]^3
        const glm::dvec3 normals[6] = {
            { 1,  0,  0}, {-1,  0,  0},
            { 0,  1,  0}, { 0, -1,  0},
            { 0,  0,  1}, { 0,  0, -1},
        };
        const glm::dvec3 uAxis[6] = {
            { 0,  0, -1}, { 0,  0,  1},
            { 1,  0,  0}, { 1,  0,  0},
            { 1,  0,  0}, {-1,  0,  0},
        };
        const glm::dvec3 vAxis[6] = {
            { 0,  1,  0}, { 0,  1,  0},
            { 0,  0, -1}, { 0,  0,  1},
            { 0,  1,  0}, { 0,  1,  0},
        };
        for (int i = 0; i < 6; ++i) {
            ConvexFace f;
            f.n = normals[i];
            f.d = extent;
            glm::dvec3 c = f.n * extent;
            glm::dvec3 u = uAxis[i] * extent;
            glm::dvec3 v = vAxis[i] * extent;
            f.verts = {c - u - v, c + u - v, c + u + v, c - u + v};
            faces_.push_back(std::move(f));
        }
    }

    void clip(const glm::dvec3& normal, double d) {
        glm::dvec3 n = glm::normalize(normal);
        std::vector<glm::dvec3> capPoints;
        std::vector<ConvexFace> nextFaces;
        nextFaces.reserve(faces_.size() + 1);

        for (auto& face : faces_) {
            if (face.verts.size() < 3) continue;

            std::vector<glm::dvec3> clipped;
            clipped.reserve(face.verts.size() + 2);

            const size_t count = face.verts.size();
            for (size_t i = 0; i < count; ++i) {
                const glm::dvec3& a = face.verts[i];
                const glm::dvec3& b = face.verts[(i + 1) % count];
                const double da = glm::dot(n, a) - d;
                const double db = glm::dot(n, b) - d;
                const bool inA = (da <= kEps);
                const bool inB = (db <= kEps);

                if (inA) {
                    clipped.push_back(a);
                    if (std::abs(da) <= kEps * 10.0) {
                        capPoints.push_back(a);
                    }
                }
                if (inA != inB) {
                    double denom = da - db;
                    if (std::abs(denom) > 1e-12) {
                        double t = std::clamp(da / denom, 0.0, 1.0);
                        glm::dvec3 p = a + t * (b - a);
                        clipped.push_back(p);
                        capPoints.push_back(p);
                    }
                }
            }

            // Deduplicate consecutive near-identical vertices
            std::vector<glm::dvec3> clean;
            for (const auto& p : clipped) {
                if (clean.empty() || glm::length(p - clean.back()) > 1e-6) {
                    clean.push_back(p);
                }
            }
            if (clean.size() >= 2 && glm::length(clean.front() - clean.back()) <= 1e-6) {
                clean.pop_back();
            }

            if (clean.size() >= 3) {
                face.verts = std::move(clean);
                nextFaces.push_back(std::move(face));
            }
        }

        // Deduplicate cap vertices and build new convex face on plane dot(n, p) == d
        std::vector<glm::dvec3> uniqueCap;
        for (const auto& p : capPoints) {
            bool dup = false;
            for (const auto& q : uniqueCap) {
                if (glm::length(p - q) < 1e-5) {
                    dup = true;
                    break;
                }
            }
            if (!dup) uniqueCap.push_back(p);
        }

        if (uniqueCap.size() >= 3) {
            glm::dvec3 center(0.0);
            for (const auto& p : uniqueCap) center += p;
            center /= static_cast<double>(uniqueCap.size());

            // Orthonormal basis (u, v, n) with cross(u, v) == n
            glm::dvec3 ref = (std::abs(n.y) < 0.9) ? glm::dvec3(0, 1, 0) : glm::dvec3(1, 0, 0);
            glm::dvec3 u = glm::normalize(glm::cross(ref, n));
            glm::dvec3 v = glm::cross(n, u);

            std::sort(uniqueCap.begin(), uniqueCap.end(), [&](const glm::dvec3& a, const glm::dvec3& b) {
                double angA = std::atan2(glm::dot(a - center, v), glm::dot(a - center, u));
                double angB = std::atan2(glm::dot(b - center, v), glm::dot(b - center, u));
                return angA < angB;
            });

            // Verify non-zero area
            double area2 = 0.0;
            for (size_t i = 1; i + 1 < uniqueCap.size(); ++i) {
                area2 += glm::dot(glm::cross(uniqueCap[i] - uniqueCap[0],
                                             uniqueCap[i + 1] - uniqueCap[0]),
                                  n);
            }
            if (area2 > 1e-7) {
                ConvexFace cap;
                cap.n = n;
                cap.d = d;
                cap.verts = std::move(uniqueCap);
                nextFaces.push_back(std::move(cap));
            }
        }

        faces_ = std::move(nextFaces);
    }

    // Convenience: plane passing through point p with outward normal n
    void clipPointNormal(const glm::dvec3& p, const glm::dvec3& n) {
        glm::dvec3 nn = glm::normalize(n);
        clip(nn, glm::dot(nn, p));
    }

    // Build MeshData centered on XZ with optional Y shift, normalized so max radius in XZ == targetRadius
    MeshData buildMesh(double targetRadius = 1.0, bool centerY = true) const {
        MeshData mesh;
        glm::dvec3 bmin(1e9), bmax(-1e9);
        for (const auto& f : faces_) {
            for (const auto& v : f.verts) {
                bmin = glm::min(bmin, v);
                bmax = glm::max(bmax, v);
            }
        }
        glm::dvec3 offset(0.5 * (bmin.x + bmax.x),
                          centerY ? 0.5 * (bmin.y + bmax.y) : 0.0,
                          0.5 * (bmin.z + bmax.z));

        double maxHoriz = 1e-6;
        for (const auto& f : faces_) {
            for (const auto& v : f.verts) {
                glm::dvec3 p = v - offset;
                maxHoriz = std::max(maxHoriz, std::hypot(p.x, p.z));
            }
        }
        double scale = targetRadius / maxHoriz;

        double signedVol = 0.0;
        glm::vec3 fmin(1e9f), fmax(-1e9f);
        float maxRad = 0.0f;

        for (const auto& f : faces_) {
            if (f.verts.size() < 3) continue;
            glm::vec3 fn = glm::normalize(glm::vec3(f.n));

            uint32_t baseIdx = static_cast<uint32_t>(mesh.vertices.size());
            for (const auto& dv : f.verts) {
                glm::vec3 p = glm::vec3((dv - offset) * scale);
                fmin = glm::min(fmin, p);
                fmax = glm::max(fmax, p);
                maxRad = std::max(maxRad, glm::length(p));
                mesh.vertices.push_back({glm::vec4(p, 0.0f), glm::vec4(fn, 0.0f)});
            }

            for (size_t i = 1; i + 1 < f.verts.size(); ++i) {
                glm::dvec3 p0 = (f.verts[0] - offset) * scale;
                glm::dvec3 p1 = (f.verts[i] - offset) * scale;
                glm::dvec3 p2 = (f.verts[i + 1] - offset) * scale;
                double triDot = glm::dot(glm::cross(p1 - p0, p2 - p0), f.n);
                if (triDot >= 0.0) {
                    mesh.indices.push_back(baseIdx);
                    mesh.indices.push_back(baseIdx + static_cast<uint32_t>(i));
                    mesh.indices.push_back(baseIdx + static_cast<uint32_t>(i + 1));
                    signedVol += glm::dot(p0, glm::cross(p1, p2)) / 6.0;
                } else {
                    mesh.indices.push_back(baseIdx);
                    mesh.indices.push_back(baseIdx + static_cast<uint32_t>(i + 1));
                    mesh.indices.push_back(baseIdx + static_cast<uint32_t>(i));
                    signedVol += glm::dot(p0, glm::cross(p2, p1)) / 6.0;
                }
            }
        }

        if (signedVol <= 0.0 || mesh.indices.empty()) {
            throw std::runtime_error("Generated degenerate gemstone polyhedron!");
        }

        mesh.boundsMin = fmin;
        mesh.boundsMax = fmax;
        mesh.boundingRadius = maxRad;
        return mesh;
    }

private:
    std::vector<ConvexFace> faces_;
};

// Bounds of an analytic mesh: the union of its primitives' boxes
void finalizeAnalyticBounds(MeshData& mesh) {
    glm::vec3 bmin(1e9f), bmax(-1e9f);
    for (const auto& prim : mesh.prims) {
        bmin = glm::min(bmin, glm::vec3(prim.boxMin));
        bmax = glm::max(bmax, glm::vec3(prim.boxMax));
    }
    mesh.boundsMin = bmin;
    mesh.boundsMax = bmax;
    mesh.boundingRadius = glm::length(glm::max(glm::abs(bmin), glm::abs(bmax)));
}

// Margin by which every box is grown, so that rounding can never leave the surface outside it
constexpr float kBoxPad = 1e-4f;

// Adds a solid of revolution about the y axis, whose section lies within [rMin, rMax] x
// [yMin, yMax], as `sectors` copies of `proto`, each boxing one slice of the full turn. Thin
// rings are cut into many slices: one box around a whole ring would be entered by every ray
// that reaches the table inside it. `sectors` is 1 or a multiple of 4, so that no slice
// straddles an axis and a slice's extremes are at its corners.
void pushRevolved(MeshData& m, AnalyticPrim proto, float rMin, float rMax, float yMin, float yMax,
                  int sectors) {
    for (int i = 0; i < sectors; ++i) {
        glm::vec2 lo(-rMax), hi(rMax);
        if (sectors > 1) {
            lo = glm::vec2(1e9f);
            hi = glm::vec2(-1e9f);
            for (int end = 0; end < 2; ++end) {
                const double a = (i + end) * (2.0 * kPi / sectors);
                for (float r : {rMin, rMax}) {
                    const glm::vec2 p(static_cast<float>(r * std::cos(a)),
                                      static_cast<float>(r * std::sin(a)));
                    lo = glm::min(lo, p);
                    hi = glm::max(hi, p);
                }
            }
        }
        proto.boxMin = glm::vec4(lo.x - kBoxPad, yMin - kBoxPad, lo.y - kBoxPad, 0.0f);
        proto.boxMax = glm::vec4(hi.x + kBoxPad, yMax + kBoxPad, hi.y + kBoxPad, 0.0f);
        m.prims.push_back(proto);
    }
}

// Number of slices that makes them about one and a half times as long as the ring is wide
int ringSectors(float rMin, float rMax) {
    const double slices = kPi * (rMin + rMax) / (1.5 * (rMax - rMin));
    return 4 * std::max(1, static_cast<int>(std::ceil(slices / 4.0)));
}

// A surface of revolution about the y axis whose profile is the given chain of straight lines
// in the (radius, height) half-plane, with the outside on the right when walking along it (so
// a closed section is listed anticlockwise, with its first point repeated at the end). Each
// line sweeps out an exact flat annulus, cylinder or cone.
void pushRevolvedProfile(MeshData& m, const std::vector<glm::vec2>& profile, int sectors) {
    if (profile.size() > 8) throw std::runtime_error("Revolved profile has more than 8 points.");
    AnalyticPrim prim{};
    prim.type = kPrimRevolved;
    prim.profilePoints = static_cast<uint32_t>(profile.size());
    glm::vec2 lo(1e9f), hi(-1e9f);
    for (size_t i = 0; i < profile.size(); ++i) {
        const int component = static_cast<int>(i % 2) * 2;
        prim.data[i / 2][component + 0] = profile[i].x;
        prim.data[i / 2][component + 1] = profile[i].y;
        lo = glm::min(lo, profile[i]);
        hi = glm::max(hi, profile[i]);
    }
    pushRevolved(m, prim, lo.x, hi.x, lo.y, hi.y, sectors);
}

} // namespace


// 1. Tolkowsky 57-Facet Round Brilliant Diamond Cut
MeshData createRoundBrilliant() {
    ConvexPolyhedron poly(3.0);

    const double R = 1.0;
    const double g = 0.028;             // half-girdle thickness
    const double tableR = 0.56 * R;     // classic 56% table
    const double crownAng = 34.5 * kPi / 180.0;
    const double starAng = 20.5 * kPi / 180.0;
    const double ugAng = 41.5 * kPi / 180.0;
    const double pavAng = 40.75 * kPi / 180.0;
    const double lgAng = 42.3 * kPi / 180.0;

    const double crownH = (R - tableR) * std::tan(crownAng);
    const double pavH = R * std::tan(pavAng);

    // Table & subtle culet
    poly.clip({0, 1, 0}, g + crownH);
    poly.clip({0, -1, 0}, g + pavH * 0.985);

    // 16 Girdle + 16 Upper Girdle + 16 Lower Girdle facets
    for (int k = 0; k < 16; ++k) {
        double a = (k + 0.5) * (2.0 * kPi / 16.0);
        double ca = std::cos(a), sa = std::sin(a);

        // Girdle
        poly.clip({ca, 0.0, sa}, R);

        // Upper girdle passing through girdle top at (R*ca, g, R*sa)
        glm::dvec3 ugN(std::sin(ugAng) * ca, std::cos(ugAng), std::sin(ugAng) * sa);
        poly.clipPointNormal({R * ca, g, R * sa}, ugN);

        // Lower girdle passing through girdle bottom at (R*ca, -g, R*sa)
        glm::dvec3 lgN(std::sin(lgAng) * ca, -std::cos(lgAng), std::sin(lgAng) * sa);
        poly.clipPointNormal({R * ca, -g, R * sa}, lgN);
    }

    // 8 Crown Bezel Mains + 8 Star Facets + 8 Pavilion Mains
    const double starTableR = tableR * std::cos(kPi / 8.0);
    for (int j = 0; j < 8; ++j) {
        double a = j * (2.0 * kPi / 8.0);
        double ca = std::cos(a), sa = std::sin(a);

        // Bezel main
        glm::dvec3 bezelN(std::sin(crownAng) * ca, std::cos(crownAng), std::sin(crownAng) * sa);
        poly.clipPointNormal({R * ca, g, R * sa}, bezelN);

        // Pavilion main
        glm::dvec3 pavN(std::sin(pavAng) * ca, -std::cos(pavAng), std::sin(pavAng) * sa);
        poly.clipPointNormal({R * ca, -g, R * sa}, pavN);

        // Star facet at half-angle
        double b = (j + 0.5) * (2.0 * kPi / 8.0);
        double cb = std::cos(b), sb = std::sin(b);
        glm::dvec3 starN(std::sin(starAng) * cb, std::cos(starAng), std::sin(starAng) * sb);
        poly.clipPointNormal({starTableR * cb, g + crownH, starTableR * sb}, starN);
    }

    return poly.buildMesh(1.0, true);
}

// 2. Classic Octagonal Rectangular Step-Cut (Emerald Cut)
MeshData createEmeraldCut() {
    ConvexPolyhedron poly(3.0);

    const double rx = 0.72;   // half-width
    const double rz = 1.00;   // half-length (aspect ~1.39:1)
    const double cornerCut = 0.24; // chamfer depth
    const double g = 0.032;

    struct Side {
        glm::dvec2 dir;
        double dist;
    };
    const double invSqrt2 = 1.0 / std::sqrt(2.0);
    const double diagDist = (rx + rz - cornerCut) * invSqrt2;

    const std::vector<Side> sides = {
        {{ 1,  0}, rx}, {{-1,  0}, rx},
        {{ 0,  1}, rz}, {{ 0, -1}, rz},
        {{ invSqrt2,  invSqrt2}, diagDist},
        {{-invSqrt2,  invSqrt2}, diagDist},
        {{ invSqrt2, -invSqrt2}, diagDist},
        {{-invSqrt2, -invSqrt2}, diagDist},
    };

    // Girdle
    for (const auto& s : sides) {
        poly.clip({s.dir.x, 0.0, s.dir.y}, s.dist);
    }

    // 3 Crown Step Tiers (getting shallower toward table)
    const double crownAngles[3] = {50.0, 37.0, 25.0};
    const double crownInsets[3] = {0.0, 0.09, 0.19};
    const double crownY[3]      = {g, g + 0.105, g + 0.18};
    for (int t = 0; t < 3; ++t) {
        double ang = crownAngles[t] * kPi / 180.0;
        for (const auto& s : sides) {
            double r = s.dist - crownInsets[t];
            glm::dvec3 n(std::sin(ang) * s.dir.x, std::cos(ang), std::sin(ang) * s.dir.y);
            poly.clipPointNormal({r * s.dir.x, crownY[t], r * s.dir.y}, n);
        }
    }
    // Broad Emerald Table
    poly.clip({0, 1, 0}, g + 0.26);

    // 3 Pavilion Step Tiers converging to a crisp keel line
    const double pavAngles[3] = {60.0, 48.0, 38.0};
    const double pavInsets[3] = {0.0, 0.14, 0.30};
    const double pavY[3]      = {-g, -g - 0.24, -g - 0.42};
    for (int t = 0; t < 3; ++t) {
        double ang = pavAngles[t] * kPi / 180.0;
        for (const auto& s : sides) {
            double r = s.dist - pavInsets[t];
            glm::dvec3 n(std::sin(ang) * s.dir.x, -std::cos(ang), std::sin(ang) * s.dir.y);
            poly.clipPointNormal({r * s.dir.x, pavY[t], r * s.dir.y}, n);
        }
    }
    poly.clip({0, -1, 0}, g + 0.78);

    return poly.buildMesh(1.0, true);
}

// 3. Royal Asscher Cut (Square Octagonal Deep-Pavilion "Hall of Mirrors")
MeshData createAsscherCut() {
    ConvexPolyhedron poly(3.0);

    const double rx = 0.88;
    const double cornerDist = 1.00; // broad chamfered corners
    const double g = 0.032;
    const double invSqrt2 = 1.0 / std::sqrt(2.0);

    struct Side {
        glm::dvec2 dir;
        double dist;
    };
    const std::vector<Side> sides = {
        {{ 1,  0}, rx}, {{-1,  0}, rx},
        {{ 0,  1}, rx}, {{ 0, -1}, rx},
        {{ invSqrt2,  invSqrt2}, cornerDist},
        {{-invSqrt2,  invSqrt2}, cornerDist},
        {{ invSqrt2, -invSqrt2}, cornerDist},
        {{-invSqrt2, -invSqrt2}, cornerDist},
    };

    for (const auto& s : sides) {
        poly.clip({s.dir.x, 0.0, s.dir.y}, s.dist);
    }

    // High regal crown with 3 crisp step tiers
    const double crownAngles[3] = {54.0, 41.0, 29.0};
    const double crownInsets[3] = {0.0, 0.11, 0.23};
    const double crownY[3]      = {g, g + 0.15, g + 0.255};
    for (int t = 0; t < 3; ++t) {
        double ang = crownAngles[t] * kPi / 180.0;
        for (const auto& s : sides) {
            double r = s.dist - crownInsets[t];
            glm::dvec3 n(std::sin(ang) * s.dir.x, std::cos(ang), std::sin(ang) * s.dir.y);
            poly.clipPointNormal({r * s.dir.x, crownY[t], r * s.dir.y}, n);
        }
    }
    poly.clip({0, 1, 0}, g + 0.34);

    // Deep 4-tier pavilion for hypnotic concentric square internal reflections
    const double pavAngles[4] = {64.0, 54.0, 45.0, 36.0};
    const double pavInsets[4] = {0.0, 0.14, 0.30, 0.48};
    const double pavY[4]      = {-g, -g - 0.28, -g - 0.50, -g - 0.68};
    for (int t = 0; t < 4; ++t) {
        double ang = pavAngles[t] * kPi / 180.0;
        for (const auto& s : sides) {
            double r = s.dist - pavInsets[t];
            glm::dvec3 n(std::sin(ang) * s.dir.x, -std::cos(ang), std::sin(ang) * s.dir.y);
            poly.clipPointNormal({r * s.dir.x, pavY[t], r * s.dir.y}, n);
        }
    }
    poly.clip({0, -1, 0}, g + 0.96);

    return poly.buildMesh(1.0, true);
}

// 4. Plump Cushion Brilliant Cut (Pillow-shaped Ruby/Sapphire)
MeshData createCushionBrilliant() {
    ConvexPolyhedron poly(3.0);

    const double g = 0.032;
    const double crownH = 0.34;
    const double pavDepth = 0.86;

    // 16-segment superellipse cushion outline
    auto cushionSupport = [](double a) {
        // Superellipse n=3.2 support function approximation: |cos|^p + |sin|^p
        double c = std::abs(std::cos(a));
        double s = std::abs(std::sin(a));
        double p = 3.2;
        double q = p / (p - 1.0);
        return 0.88 * std::pow(std::pow(c, q) + std::pow(s, q), 1.0 / q);
    };

    for (int k = 0; k < 16; ++k) {
        double a = (k + 0.5) * (2.0 * kPi / 16.0);
        double ca = std::cos(a), sa = std::sin(a);
        double r = cushionSupport(a);

        // Girdle
        poly.clip({ca, 0.0, sa}, r);

        // Steep upper & lower girdle facets
        double ugAng = 44.0 * kPi / 180.0;
        glm::dvec3 ugN(std::sin(ugAng) * ca, std::cos(ugAng), std::sin(ugAng) * sa);
        poly.clipPointNormal({r * ca, g, r * sa}, ugN);

        double lgAng = 48.0 * kPi / 180.0;
        glm::dvec3 lgN(std::sin(lgAng) * ca, -std::cos(lgAng), std::sin(lgAng) * sa);
        poly.clipPointNormal({r * ca, -g, r * sa}, lgN);
    }

    // 8 Crown main + 8 Pavilion main + 8 Star facets
    for (int j = 0; j < 8; ++j) {
        double a = j * (2.0 * kPi / 8.0);
        double ca = std::cos(a), sa = std::sin(a);
        double r = cushionSupport(a);

        double cAng = 35.5 * kPi / 180.0;
        glm::dvec3 cN(std::sin(cAng) * ca, std::cos(cAng), std::sin(cAng) * sa);
        poly.clipPointNormal({r * ca, g, r * sa}, cN);

        double pAng = 43.0 * kPi / 180.0;
        glm::dvec3 pN(std::sin(pAng) * ca, -std::cos(pAng), std::sin(pAng) * sa);
        poly.clipPointNormal({r * ca, -g, r * sa}, pN);

        double b = (j + 0.5) * (2.0 * kPi / 8.0);
        double cb = std::cos(b), sb = std::sin(b);
        double tr = 0.54 * cushionSupport(b);
        double sAng = 22.0 * kPi / 180.0;
        glm::dvec3 sN(std::sin(sAng) * cb, std::cos(sAng), std::sin(sAng) * sb);
        poly.clipPointNormal({tr * cb, g + crownH, tr * sb}, sN);
    }

    poly.clip({0, 1, 0}, g + crownH);
    poly.clip({0, -1, 0}, g + pavDepth);

    return poly.buildMesh(1.0, true);
}

// 5. Trillion / Trilliant Cut (Curved-Side Triangular Brilliant)
MeshData createTrillionCut() {
    ConvexPolyhedron poly(3.0);

    const double g = 0.030;
    const double crownH = 0.30;

    // 3-fold curved triangle support function
    auto triSupport = [](double a) {
        // Gentle rounded equilateral triangle (cos(3a) modulation)
        return 0.78 + 0.14 * std::cos(3.0 * a);
    };

    // 12 girdle segments (4 per curved side + chamfered tips)
    for (int k = 0; k < 12; ++k) {
        double a = k * (2.0 * kPi / 12.0);
        double ca = std::cos(a), sa = std::sin(a);
        double r = triSupport(a);

        poly.clip({ca, 0.0, sa}, r);

        double ugAng = 42.0 * kPi / 180.0;
        glm::dvec3 ugN(std::sin(ugAng) * ca, std::cos(ugAng), std::sin(ugAng) * sa);
        poly.clipPointNormal({r * ca, g, r * sa}, ugN);

        double lgAng = 46.0 * kPi / 180.0;
        glm::dvec3 lgN(std::sin(lgAng) * ca, -std::cos(lgAng), std::sin(lgAng) * sa);
        poly.clipPointNormal({r * ca, -g, r * sa}, lgN);
    }

    // 6 main crown + 6 pavilion main facets + 3 star facets
    for (int j = 0; j < 6; ++j) {
        double a = (j + 0.5) * (2.0 * kPi / 6.0);
        double ca = std::cos(a), sa = std::sin(a);
        double r = triSupport(a);

        double cAng = 33.0 * kPi / 180.0;
        glm::dvec3 cN(std::sin(cAng) * ca, std::cos(cAng), std::sin(cAng) * sa);
        poly.clipPointNormal({r * ca, g, r * sa}, cN);

        double pAng = 41.0 * kPi / 180.0;
        glm::dvec3 pN(std::sin(pAng) * ca, -std::cos(pAng), std::sin(pAng) * sa);
        poly.clipPointNormal({r * ca, -g, r * sa}, pN);
    }

    for (int j = 0; j < 3; ++j) {
        double a = j * (2.0 * kPi / 3.0) + kPi / 3.0;
        double ca = std::cos(a), sa = std::sin(a);
        double r = 0.44 * triSupport(a);
        double sAng = 20.0 * kPi / 180.0;
        glm::dvec3 sN(std::sin(sAng) * ca, std::cos(sAng), std::sin(sAng) * sa);
        poly.clipPointNormal({r * ca, g + crownH, r * sa}, sN);
    }

    poly.clip({0, 1, 0}, g + crownH);
    poly.clip({0, -1, 0}, g + 0.72);

    return poly.buildMesh(1.0, true);
}

// 6. Marquise / Navette Cut (Elongated Pointed Boat Cut for Pleochroic Alexandrite)
MeshData createMarquiseCut() {
    ConvexPolyhedron poly(3.0);

    const double g = 0.028;
    const double crownH = 0.28;

    // Elongated almond/boat support function (wide along Z, sleek along X)
    auto marquiseSupport = [](double a) {
        double ca = std::cos(a);
        double sa = std::sin(a);
        // Pointed almond: sharp along Z (sa), curved belly along X (ca)
        double rEllip = std::hypot(0.54 * ca, 1.0 * sa);
        double pinch = 1.0 - 0.10 * std::pow(std::abs(sa), 3.0);
        return rEllip * pinch;
    };

    for (int k = 0; k < 16; ++k) {
        double a = (k + 0.5) * (2.0 * kPi / 16.0);
        double ca = std::cos(a), sa = std::sin(a);
        double r = marquiseSupport(a);

        poly.clip({ca, 0.0, sa}, r);

        double ugAng = 44.0 * kPi / 180.0;
        glm::dvec3 ugN(std::sin(ugAng) * ca, std::cos(ugAng), std::sin(ugAng) * sa);
        poly.clipPointNormal({r * ca, g, r * sa}, ugN);

        double lgAng = 47.0 * kPi / 180.0;
        glm::dvec3 lgN(std::sin(lgAng) * ca, -std::cos(lgAng), std::sin(lgAng) * sa);
        poly.clipPointNormal({r * ca, -g, r * sa}, lgN);
    }

    for (int j = 0; j < 8; ++j) {
        double a = j * (2.0 * kPi / 8.0);
        double ca = std::cos(a), sa = std::sin(a);
        double r = marquiseSupport(a);

        double cAng = 35.0 * kPi / 180.0;
        glm::dvec3 cN(std::sin(cAng) * ca, std::cos(cAng), std::sin(cAng) * sa);
        poly.clipPointNormal({r * ca, g, r * sa}, cN);

        double pAng = 42.0 * kPi / 180.0;
        glm::dvec3 pN(std::sin(pAng) * ca, -std::cos(pAng), std::sin(pAng) * sa);
        poly.clipPointNormal({r * ca, -g, r * sa}, pN);
    }

    poly.clip({0, 1, 0}, g + crownH);
    poly.clip({0, -1, 0}, g + 0.66);

    return poly.buildMesh(1.0, true);
}

// 7. Radiant Cut (Elongated Octagonal High-Fire Mixed Brilliant for Imperial Sphene)
MeshData createRadiantCut() {
    ConvexPolyhedron poly(3.0);

    const double rx = 0.78;
    const double rz = 0.96;
    const double cornerCut = 0.30;
    const double g = 0.030;
    const double invSqrt2 = 1.0 / std::sqrt(2.0);
    const double diagDist = (rx + rz - cornerCut) * invSqrt2;

    struct Side {
        glm::dvec2 dir;
        double dist;
    };
    const std::vector<Side> sides = {
        {{ 1,  0}, rx}, {{-1,  0}, rx},
        {{ 0,  1}, rz}, {{ 0, -1}, rz},
        {{ invSqrt2,  invSqrt2}, diagDist},
        {{-invSqrt2,  invSqrt2}, diagDist},
        {{ invSqrt2, -invSqrt2}, diagDist},
        {{-invSqrt2, -invSqrt2}, diagDist},
    };

    for (const auto& s : sides) {
        poly.clip({s.dir.x, 0.0, s.dir.y}, s.dist);

        double cAng = 37.0 * kPi / 180.0;
        glm::dvec3 cN(std::sin(cAng) * s.dir.x, std::cos(cAng), std::sin(cAng) * s.dir.y);
        poly.clipPointNormal({s.dist * s.dir.x, g, s.dist * s.dir.y}, cN);

        double pAng = 44.0 * kPi / 180.0;
        glm::dvec3 pN(std::sin(pAng) * s.dir.x, -std::cos(pAng), std::sin(pAng) * s.dir.y);
        poly.clipPointNormal({s.dist * s.dir.x, -g, s.dist * s.dir.y}, pN);
    }

    // Crushed-ice radiant brilliant extra intermediate facets (16 half-angles)
    for (int k = 0; k < 16; ++k) {
        double a = (k + 0.5) * (2.0 * kPi / 16.0);
        double ca = std::cos(a), sa = std::sin(a);
        // Distance to octagonal boundary in direction (ca, sa)
        double r = 1e9;
        for (const auto& s : sides) {
            double proj = ca * s.dir.x + sa * s.dir.y;
            if (proj > 0.1) r = std::min(r, s.dist / proj);
        }

        double starAng = 24.0 * kPi / 180.0;
        glm::dvec3 sN(std::sin(starAng) * ca, std::cos(starAng), std::sin(starAng) * sa);
        poly.clipPointNormal({0.58 * r * ca, g + 0.30, 0.58 * r * sa}, sN);

        double pavSubAng = 40.0 * kPi / 180.0;
        glm::dvec3 psN(std::sin(pavSubAng) * ca, -std::cos(pavSubAng), std::sin(pavSubAng) * sa);
        poly.clipPointNormal({0.95 * r * ca, -g, 0.95 * r * sa}, psN);
    }

    poly.clip({0, 1, 0}, g + 0.31);
    poly.clip({0, -1, 0}, g + 0.84);

    return poly.buildMesh(1.0, true);
}

// Bevelled circular showcase table (top surface at y = 0.0): a disc with its top edge cut
// away at 45 degrees. Nearly every ray in the scene ends on its flat top, so that part is
// left to the hardware as triangles, which describe a plane exactly: a regular polygon just
// inside the edge, and its mirror image for the underside. Everything round is in the rim,
// which starts a little inside the polygon so that the two overlap, in the same plane.
void createTable(float radius, float thickness, MeshData& slab, MeshData& rim) {
    const float bevel = 0.06f;
    const float topRadius = radius - bevel;
    const int sides = 48;
    const float polygonRadius = topRadius - 0.005f;
    const float seamRadius =
        polygonRadius * static_cast<float>(std::cos(kPi / sides)) - 0.01f;

    slab = MeshData{};
    for (int face = 0; face < 2; ++face) {
        const float y = (face == 0) ? 0.0f : -thickness;
        const glm::vec4 normal(0.0f, (face == 0) ? 1.0f : -1.0f, 0.0f, 0.0f);
        const uint32_t centre = static_cast<uint32_t>(slab.vertices.size());
        slab.vertices.push_back({glm::vec4(0.0f, y, 0.0f, 0.0f), normal});
        for (int i = 0; i < sides; ++i) {
            const double a = i * (2.0 * kPi / sides);
            slab.vertices.push_back({glm::vec4(polygonRadius * std::cos(a), y,
                                               polygonRadius * std::sin(a), 0.0f), normal});
        }
        for (int i = 0; i < sides; ++i) {
            const uint32_t a = centre + 1 + i;
            const uint32_t b = centre + 1 + (i + 1) % sides;
            // Anticlockwise seen from outside the table, like the gems' facets
            slab.indices.insert(slab.indices.end(),
                                {centre, (face == 0) ? b : a, (face == 0) ? a : b});
        }
    }
    slab.boundsMin = glm::vec3(-polygonRadius, -thickness, -polygonRadius);
    slab.boundsMax = glm::vec3(polygonRadius, 0.0f, polygonRadius);
    slab.boundingRadius = glm::length(slab.boundsMin);

    rim = MeshData{};
    pushRevolvedProfile(rim, {
        {seamRadius, -thickness},
        {radius, -thickness},
        {radius, -bevel},
        {topRadius, 0.0f},
        {seamRadius, 0.0f},
    }, ringSectors(seamRadius, radius));
    finalizeAnalyticBounds(rim);
}

// Chamfered brushed-gold inlay ring sitting cleanly on y = 0..height
MeshData createChamferedRing(float innerR, float outerR, float height) {
    MeshData m;
    const float ch = std::min(height * 0.35f, (outerR - innerR) * 0.25f);
    pushRevolvedProfile(m, {
        {innerR, 0.0f},
        {outerR, 0.0f},
        {outerR, height - ch},
        {outerR - ch, height},
        {innerR + ch, height},
        {innerR, height - ch},
        {innerR, 0.0f},
    }, ringSectors(innerR, outerR));
    finalizeAnalyticBounds(m);
    return m;
}

// Sculpted central gold crown halo pedestal: a raised ring of elliptical section on four legs
MeshData createCrownPedestal(float ringR, float ringThickness) {
    MeshData m;
    const float ringY = 0.24f;
    const float ringHalfHeight = 0.72f * ringThickness;

    // The halo: a torus about the y axis, flattened to an elliptical section. (For what goes
    // in `data`, here and for the legs, see PRIM_RING in shaders/analytic.glsl.)
    {
        AnalyticPrim prim{};
        const float stretch = ringThickness / ringHalfHeight;
        prim.type = kPrimRing;
        prim.data[0] = glm::vec4(1.0f, 0.0f, 0.0f, ringY);
        prim.data[1] = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
        prim.data[2] = glm::vec4(-(ringR * ringR + ringThickness * ringThickness), stretch * stretch,
                                 -stretch * stretch * ringR * ringR,
                                 ringR * ringR * ringThickness * ringThickness);
        prim.data[3] = glm::vec4(0.0f, 0.0f, -1.0f, 0.0f);
        pushRevolved(m, prim, ringR - ringThickness, ringR + ringThickness,
                     ringY - ringHalfHeight, ringY + ringHalfHeight,
                     ringSectors(ringR - ringThickness, ringR + ringThickness));
    }

    // Four legs. Each is a round bar in a vertical plane through the axis: it leaves the table
    // vertically at the foot, swings inwards in an S, and meets the halo vertically from below,
    // tapering all the way. Both ends are buried, one in the table and one in the halo.
    //
    // A bar that bends and tapers and can still be intersected exactly is a piece of a Dupin
    // cyclide: the surface swept out by the spheres that touch two circles in a plane, one
    // inside the other (see shaders/analytic.glsl). A leg is two such pieces, the second
    // bending the opposite way to the first. They are found from three spheres the leg is to
    // wrap, in the plane of the leg, with (distance from the axis, y) as coordinates:
    const double footOffset = 0.16; // how far outside the halo's centreline the foot stands
    const Circle foot{{ringR + footOffset, 0.0}, 0.036};
    const Circle top{{ringR, ringY}, 0.022};
    const Circle join{0.5 * (foot.centre + top.centre), 0.5 * (foot.radius + top.radius)};

    // The sphere at the join touches the leg along a circle, seen edge-on in this plane as a
    // chord with its ends on the two sides of the leg. On each side, the profile of the lower
    // piece is the circle that touches the join sphere at that end of the chord and touches
    // the foot sphere too, and the profile of the upper piece the one that touches it there
    // and the top sphere. Both pieces touch the same sphere along the same circle, so they
    // meet without a crease. On the side towards the axis the lower profile bulges away from
    // the leg and the upper one wraps round it; on the far side it is the other way about.
    struct LegDesign {
        glm::dvec2 chord[2];         // ends of the chord: towards the axis, away from it
        Circle lower[2], upper[2];   // profiles of the two pieces on those two sides
        glm::dvec2 misfit;           // see below
    };
    // The chord is fixed by the direction of the leg at the join (at `heading` from the u axis)
    // and by how far the chord sits ahead of the centre of the sphere (at `lead` from square
    // to that direction), which is what makes the leg taper.
    auto design = [&](double heading, double lead) {
        LegDesign d;
        const glm::dvec2 along(std::cos(heading), std::sin(heading));
        const glm::dvec2 inward = (along.y > 0.0) ? glm::dvec2(-along.y, along.x)
                                                  : glm::dvec2(along.y, -along.x);
        const glm::dvec2 e[2] = {std::sin(lead) * along + std::cos(lead) * inward,
                                 std::sin(lead) * along - std::cos(lead) * inward};
        for (int side = 0; side < 2; ++side) {
            d.chord[side] = join.centre + join.radius * e[side];
            d.lower[side] = circleTouching(join, e[side], foot, side == 0);
            d.upper[side] = circleTouching(join, e[side], top, side == 1);
        }
        // Where the foot and top spheres touch the profiles. The leg stands upright on the
        // table and under the halo if each pair of points is level.
        auto touch = [](const Circle& sphere, const Circle& profile, bool outside) {
            const glm::dvec2 towards = glm::normalize(profile.centre - sphere.centre);
            return sphere.centre + (outside ? sphere.radius : -sphere.radius) * towards;
        };
        d.misfit = glm::dvec2(touch(foot, d.lower[0], true).y - touch(foot, d.lower[1], false).y,
                              touch(top, d.upper[0], false).y - touch(top, d.upper[1], true).y);
        return d;
    };

    // The lead is that of a bar tapering evenly along an S made of two equal arcs. Each arc
    // turns through twice the angle that the line from foot to top makes with upright, and
    // that is also where the search for the heading starts.
    const glm::dvec2 span = top.centre - foot.centre;
    const double turn = 2.0 * std::atan2(std::abs(span.x), span.y);
    const double length = span.y * turn / std::sin(turn);
    const double lead = std::asin((foot.radius - top.radius) / length);

    // The heading is whatever stands the leg upright on the table: found by the secant method.
    // (It then stands upright under the halo as well. That holds whatever the lead, as far as
    // trying it shows; it is checked rather than relied on.)
    double heading = 2.0 * std::atan2(span.y, span.x) - 0.5 * kPi;
    double previous = heading + 1e-3;
    double misfitPrevious = design(previous, lead).misfit.x;
    for (int iter = 0; iter < 50; ++iter) {
        const double misfit = design(heading, lead).misfit.x;
        if (misfit == misfitPrevious) break;
        const double next = heading - misfit * (heading - previous) / (misfit - misfitPrevious);
        previous = heading;
        misfitPrevious = misfit;
        heading = next;
        if (std::abs(heading - previous) < 1e-14) break;
    }
    const LegDesign shape = design(heading, lead);
    if (!(glm::length(shape.misfit) < 1e-9)) {
        throw std::runtime_error("The legs of the pedestal do not stand upright");
    }

    for (int piece = 0; piece < 2; ++piece) {
        // The cyclide between the outer and the inner of this piece's two profiles
        const Circle outer = (piece == 0) ? shape.lower[1] : shape.upper[0];
        const Circle inner = (piece == 0) ? shape.lower[0] : shape.upper[1];
        const double a = 0.5 * (outer.radius + inner.radius);
        const double mu = 0.5 * (outer.radius - inner.radius);
        const double c = 0.5 * glm::length(inner.centre - outer.centre);
        if (!(c < mu && mu < a)) throw std::runtime_error("The pedestal legs are not ring cyclides");
        const double b = std::sqrt(a * a - c * c);
        const glm::dvec2 origin = 0.5 * (outer.centre + inner.centre);
        const glm::dvec2 ex = (c > 1e-12) ? (inner.centre - outer.centre) / (2.0 * c) : glm::dvec2(1.0, 0.0);
        const glm::dvec2 ey(-ex.y, ex.x);

        // The spheres it wraps have their centres on an ellipse about the origin, at
        // a cos(w) along ex and b sin(w) along ey, and radius mu - c cos(w)
        auto angleOf = [&](glm::dvec2 centre) {
            const glm::dvec2 q = centre - origin;
            return std::atan2(glm::dot(q, ey) / b, glm::dot(q, ex) / a);
        };
        const double w0 = angleOf((piece == 0) ? foot.centre : join.centre);
        double sweep = angleOf((piece == 0) ? join.centre : top.centre) - w0;
        sweep -= 2.0 * kPi * std::round(sweep / (2.0 * kPi));

        // This piece's side of the join: the plane of the circle the join sphere touches along
        glm::dvec2 n = shape.chord[1] - shape.chord[0];
        n = glm::normalize(glm::dvec2(-n.y, n.x));
        const glm::dvec2 ownEnd = (piece == 0) ? foot.centre : top.centre;
        if (glm::dot(n, ownEnd - shape.chord[0]) < 0.0) n = -n;
        const double h = glm::dot(n, shape.chord[0]);

        const int boxesPerPiece = 2;
        const int samplesPerBox = 16;
        for (int leg = 0; leg < 4; ++leg) {
            const double ang = leg * (0.5 * kPi) + 0.25 * kPi;
            const glm::dvec2 dir(std::cos(ang), std::sin(ang));

            AnalyticPrim prim{};
            prim.type = kPrimRing;
            prim.data[0] = glm::vec4(dir.x, dir.y, origin.x, origin.y);
            prim.data[1] = glm::vec4(ex.x, ex.y, a, c * mu);
            prim.data[2] = glm::vec4(b * b - mu * mu, 1.0, b * b, 0.0);
            prim.data[3] = glm::vec4(n.x, n.y, h - glm::dot(n, origin), 0.0);

            // Box the piece in parts: it runs diagonally, so one box around all of it would be
            // mostly empty. Each part is bounded by the spheres it wraps.
            for (int box = 0; box < boxesPerPiece; ++box) {
                glm::vec3 lo(1e9f), hi(-1e9f);
                for (int i = 0; i <= samplesPerBox; ++i) {
                    const double w = w0 + sweep * (box + static_cast<double>(i) / samplesPerBox) / boxesPerPiece;
                    const glm::dvec2 p = origin + a * std::cos(w) * ex + b * std::sin(w) * ey;
                    const glm::vec3 centre(p.x * dir.x, p.y, p.x * dir.y);
                    const float radius = static_cast<float>(mu - c * std::cos(w));
                    lo = glm::min(lo, centre - radius);
                    hi = glm::max(hi, centre + radius);
                }
                // The surface bulges a little between spheres. The leg ends at the tabletop
                // and at the middle of the halo, which is all the boxes need to say: beyond
                // them the cyclide carries on round its ring.
                const float pad = 5e-4f;
                lo.y = std::max(lo.y, 0.0f);
                hi.y = std::min(hi.y, ringY);
                prim.boxMin = glm::vec4(lo - pad, 0.0f);
                prim.boxMax = glm::vec4(hi + pad, 0.0f);
                m.prims.push_back(prim);
            }
        }
    }

    finalizeAnalyticBounds(m);
    return m;
}

} // namespace Geometry
