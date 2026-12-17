#include "geometry.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace Geometry {

namespace {

constexpr double kPi = 3.14159265358979323846;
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

void finalizeBounds(MeshData& mesh) {
    glm::vec3 bmin(1e9f), bmax(-1e9f);
    float maxR = 0.0f;
    for (const auto& v : mesh.vertices) {
        glm::vec3 p(v.pos);
        bmin = glm::min(bmin, p);
        bmax = glm::max(bmax, p);
        maxR = std::max(maxR, glm::length(p));
    }
    mesh.boundsMin = bmin;
    mesh.boundsMax = bmax;
    mesh.boundingRadius = maxR;
}

void pushFlatTri(MeshData& m, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    glm::vec3 n = glm::normalize(glm::cross(b - a, c - a));
    uint32_t idx = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back({glm::vec4(a, 0.0f), glm::vec4(n, 0.0f)});
    m.vertices.push_back({glm::vec4(b, 0.0f), glm::vec4(n, 0.0f)});
    m.vertices.push_back({glm::vec4(c, 0.0f), glm::vec4(n, 0.0f)});
    m.indices.push_back(idx);
    m.indices.push_back(idx + 1);
    m.indices.push_back(idx + 2);
}

void pushQuadSmooth(MeshData& m,
                    const glm::vec3& p0, const glm::vec3& n0,
                    const glm::vec3& p1, const glm::vec3& n1,
                    const glm::vec3& p2, const glm::vec3& n2,
                    const glm::vec3& p3, const glm::vec3& n3) {
    uint32_t idx = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back({glm::vec4(p0, 0.0f), glm::vec4(glm::normalize(n0), 0.0f)});
    m.vertices.push_back({glm::vec4(p1, 0.0f), glm::vec4(glm::normalize(n1), 0.0f)});
    m.vertices.push_back({glm::vec4(p2, 0.0f), glm::vec4(glm::normalize(n2), 0.0f)});
    m.vertices.push_back({glm::vec4(p3, 0.0f), glm::vec4(glm::normalize(n3), 0.0f)});
    m.indices.push_back(idx);
    m.indices.push_back(idx + 1);
    m.indices.push_back(idx + 2);
    m.indices.push_back(idx);
    m.indices.push_back(idx + 2);
    m.indices.push_back(idx + 3);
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

// Bevelled circular showcase table (top surface at y = 0.0)
MeshData createTable(float radius, float thickness, int segments) {
    MeshData m;
    const float bevel = 0.06f;
    const float rTop = radius - bevel;

    // Top flat disc (y = 0)
    uint32_t centerIdx = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back({glm::vec4(0.0f, 0.0f, 0.0f, 0.5f), glm::vec4(0.0f, 1.0f, 0.0f, 0.5f)});
    for (int i = 0; i <= segments; ++i) {
        float a = static_cast<float>(i) * (2.0f * glm::pi<float>() / static_cast<float>(segments));
        float ca = std::cos(a), sa = std::sin(a);
        m.vertices.push_back({glm::vec4(rTop * ca, 0.0f, rTop * sa, 0.5f + 0.5f * ca),
                              glm::vec4(0.0f, 1.0f, 0.0f, 0.5f + 0.5f * sa)});
    }
    for (int i = 0; i < segments; ++i) {
        m.indices.push_back(centerIdx);
        m.indices.push_back(centerIdx + 1 + i + 1);
        m.indices.push_back(centerIdx + 1 + i);
    }

    // Bevel rim + outer cylinder + bottom cap
    for (int i = 0; i < segments; ++i) {
        float a0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / static_cast<float>(segments));
        float a1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / static_cast<float>(segments));
        float c0 = std::cos(a0), s0 = std::sin(a0);
        float c1 = std::cos(a1), s1 = std::sin(a1);

        glm::vec3 t0(rTop * c0, 0.0f, rTop * s0);
        glm::vec3 t1(rTop * c1, 0.0f, rTop * s1);
        glm::vec3 b0(radius * c0, -bevel, radius * s0);
        glm::vec3 b1(radius * c1, -bevel, radius * s1);
        glm::vec3 d0(radius * c0, -thickness, radius * s0);
        glm::vec3 d1(radius * c1, -thickness, radius * s1);

        glm::vec3 bn0 = glm::normalize(glm::vec3(c0, 1.0f, s0));
        glm::vec3 bn1 = glm::normalize(glm::vec3(c1, 1.0f, s1));
        pushQuadSmooth(m, t0, bn0, t1, bn1, b1, bn1, b0, bn0);

        glm::vec3 sn0(c0, 0.0f, s0);
        glm::vec3 sn1(c1, 0.0f, s1);
        pushQuadSmooth(m, b0, sn0, b1, sn1, d1, sn1, d0, sn0);

        pushFlatTri(m, glm::vec3(0.0f, -thickness, 0.0f), d0, d1);
    }

    finalizeBounds(m);
    return m;
}

// Chamfered brushed-gold inlay ring sitting cleanly on y = 0..height
MeshData createChamferedRing(float innerR, float outerR, float height, int segments) {
    MeshData m;
    const float ch = std::min(height * 0.35f, (outerR - innerR) * 0.25f);

    // 2D cross-section profile (r, y) in CCW order
    const std::vector<glm::vec2> profile = {
        {innerR, 0.0f},
        {outerR, 0.0f},
        {outerR, height - ch},
        {outerR - ch, height},
        {innerR + ch, height},
        {innerR, height - ch},
    };
    const size_t P = profile.size();

    for (int i = 0; i < segments; ++i) {
        float a0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / static_cast<float>(segments));
        float a1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / static_cast<float>(segments));
        float c0 = std::cos(a0), s0 = std::sin(a0);
        float c1 = std::cos(a1), s1 = std::sin(a1);

        for (size_t j = 0; j < P; ++j) {
            const glm::vec2& pA = profile[j];
            const glm::vec2& pB = profile[(j + 1) % P];
            glm::vec2 edge = pB - pA;
            // Outward 2D normal (dr, dy) for CCW profile: (edge.y, -edge.x)
            glm::vec2 n2 = glm::normalize(glm::vec2(edge.y, -edge.x));

            glm::vec3 v0(pA.x * c0, pA.y, pA.x * s0);
            glm::vec3 v1(pA.x * c1, pA.y, pA.x * s1);
            glm::vec3 v2(pB.x * c1, pB.y, pB.x * s1);
            glm::vec3 v3(pB.x * c0, pB.y, pB.x * s0);

            glm::vec3 n0(n2.x * c0, n2.y, n2.x * s0);
            glm::vec3 n1(n2.x * c1, n2.y, n2.x * s1);
            // Reverse quad order so cross product points outward along (n0, n1)
            pushQuadSmooth(m, v0, n0, v3, n0, v2, n1, v1, n1);
        }
    }

    finalizeBounds(m);
    return m;
}

// Sculpted central gold crown halo pedestal (elevated bevelled torus ring + 4 sleek arched legs)
MeshData createCrownPedestal(float ringR, float ringThickness, int segments) {
    MeshData m;
    const float ringY = 0.24f;
    const int tubeSegs = 20;

    // Smooth elevated gold halo ring
    for (int i = 0; i < segments; ++i) {
        float a0 = static_cast<float>(i) * (2.0f * glm::pi<float>() / static_cast<float>(segments));
        float a1 = static_cast<float>(i + 1) * (2.0f * glm::pi<float>() / static_cast<float>(segments));
        float c0 = std::cos(a0), s0 = std::sin(a0);
        float c1 = std::cos(a1), s1 = std::sin(a1);

        for (int j = 0; j < tubeSegs; ++j) {
            float b0 = static_cast<float>(j) * (2.0f * glm::pi<float>() / static_cast<float>(tubeSegs));
            float b1 = static_cast<float>(j + 1) * (2.0f * glm::pi<float>() / static_cast<float>(tubeSegs));
            float cb0 = std::cos(b0), sb0 = std::sin(b0);
            float cb1 = std::cos(b1), sb1 = std::sin(b1);

            float r0 = ringR + ringThickness * cb0;
            float y0 = ringY + ringThickness * 0.72f * sb0;
            float r1 = ringR + ringThickness * cb1;
            float y1 = ringY + ringThickness * 0.72f * sb1;

            glm::vec3 p00(r0 * c0, y0, r0 * s0);
            glm::vec3 p10(r0 * c1, y0, r0 * s1);
            glm::vec3 p11(r1 * c1, y1, r1 * s1);
            glm::vec3 p01(r1 * c0, y1, r1 * s0);

            glm::vec3 n00 = glm::normalize(glm::vec3(cb0 * c0, sb0 / 0.72f, cb0 * s0));
            glm::vec3 n10 = glm::normalize(glm::vec3(cb0 * c1, sb0 / 0.72f, cb0 * s1));
            glm::vec3 n11 = glm::normalize(glm::vec3(cb1 * c1, sb1 / 0.72f, cb1 * s1));
            glm::vec3 n01 = glm::normalize(glm::vec3(cb1 * c0, sb1 / 0.72f, cb1 * s0));

            pushQuadSmooth(m, p00, n00, p01, n01, p11, n11, p10, n10);
        }
    }

    // 4 delicate curved gold gallery legs connecting the elevated halo ring to the table
    const int legSteps = 10;
    const int legRadial = 10;
    for (int leg = 0; leg < 4; ++leg) {
        float ang = leg * (0.5f * glm::pi<float>()) + 0.25f * glm::pi<float>();
        glm::vec3 dir(std::cos(ang), 0.0f, std::sin(ang));
        glm::vec3 tan(-std::sin(ang), 0.0f, std::cos(ang));

        auto legCenter = [&](float t) {
            // Smooth S-curve from outer foot on y=0 up to ringR at y=ringY
            float r = glm::mix(ringR + 0.16f, ringR, t * t * (3.0f - 2.0f * t));
            float y = glm::mix(0.0f, ringY, t);
            return dir * r + glm::vec3(0.0f, y, 0.0f);
        };

        for (int s = 0; s < legSteps; ++s) {
            float t0 = static_cast<float>(s) / static_cast<float>(legSteps);
            float t1 = static_cast<float>(s + 1) / static_cast<float>(legSteps);
            glm::vec3 cA = legCenter(t0);
            glm::vec3 cB = legCenter(t1);
            glm::vec3 axis = glm::normalize(cB - cA);
            glm::vec3 binorm = glm::normalize(glm::cross(axis, tan));

            float rad0 = glm::mix(0.036f, 0.022f, t0);
            float rad1 = glm::mix(0.036f, 0.022f, t1);

            for (int r = 0; r < legRadial; ++r) {
                float u0 = static_cast<float>(r) * (2.0f * glm::pi<float>() / static_cast<float>(legRadial));
                float u1 = static_cast<float>(r + 1) * (2.0f * glm::pi<float>() / static_cast<float>(legRadial));
                glm::vec3 n0 = std::cos(u0) * binorm + std::sin(u0) * tan;
                glm::vec3 n1 = std::cos(u1) * binorm + std::sin(u1) * tan;

                glm::vec3 v0 = cA + n0 * rad0;
                glm::vec3 v1 = cA + n1 * rad0;
                glm::vec3 v2 = cB + n1 * rad1;
                glm::vec3 v3 = cB + n0 * rad1;

                pushQuadSmooth(m, v0, n0, v1, n1, v2, n1, v3, n0);
            }
        }
    }

    finalizeBounds(m);
    return m;
}

} // namespace Geometry
