#ifndef ANALYTIC_GLSL
#define ANALYTIC_GLSL

// Exact ray intersection with the curved solids of the scene: the rim of the table, the gold
// inlay rings and the pedestal. None of them is tessellated. The acceleration structure holds
// only boxes around pieces of them; when a ray enters a box, intersectAnalytic finds where it
// meets the true surface. The path tracer runs it in an intersection shader, the photon
// tracer inline in its ray query loop.
//
// intersectAnalytic is kept as lean as it can be, because of where it runs: inside the
// traversal loop, in the middle of everything the ray tracer has in flight. Every value it
// holds adds to the registers the whole pipeline needs, and on some drivers the pipeline slows
// down in proportion. So it finds the distance to the hit and nothing else; the normal is
// worked out afterwards, by analyticNormal, once the nearest hit is known.

// Mirrors AnalyticPrim in src/geometry.h
struct AnalyticPrim {
    vec4 boxMin; // xyz = box
    vec4 boxMax; // xyz = box
    uvec4 info;  // x = primitive type, y = number of profile points (PRIM_REVOLVED), z = material
    vec4 d[4];   // parameters; their meaning depends on the type, see below
};

// The including shader chooses the binding
layout(set = 0, binding = ANALYTIC_PRIM_BINDING, std430) readonly buffer AnalyticPrimBuffer {
    AnalyticPrim analyticPrims[];
};

// Surface of revolution about the y axis. Its profile is a chain of straight lines through up
// to eight points (radius, height) in d[0].xy, d[0].zw, d[1].xy, ..., with the outside on the
// right when walking along it. Solved in closed form (quadratics).
const uint PRIM_REVOLVED = 0u;
// Ring: a torus, or a piece of a Dupin cyclide, which is a ring like a torus but with a tube
// that is thicker on one side than on the other. A cyclide is what the spheres that touch two
// circles in a plane, one inside the other, sweep out; move the inner circle off centre and
// the tube tapers. Two pieces of cyclide make one leg of the pedestal, a round bar that both
// bends and tapers.
// A ring has its own axes. They are reached in two steps: first (u, v) = (distance along a
// horizontal direction `dir` through the y axis, height), measured from a point O in that
// vertical plane, and w across the plane; then x and y along a direction e in the plane and
// square to it, and z = w. In those axes the surface is
//     (x^2 + k y^2 + z^2 + g)^2 = 4 ((A x - m)^2 + B y^2 + E).
// For a torus of radius R about the y axis, with a section a wide and a / sqrt(k) high (both
// halved), at height h: dir = e = (1, 0), O = (0, h), g = -(R^2 + a^2), A = 0, m = 0,
// B = -k R^2, E = R^2 a^2. (That is the usual equation of a torus with 2 R^2 taken off what
// is squared on the left. It leaves small numbers on both sides near the surface, where the
// usual one has the difference of large ones.) For a cyclide between circles of radii a + mu
// and a - mu, with centres c either side of O along e and b^2 = a^2 - c^2: k = 1,
// g = b^2 - mu^2, A = a, m = c mu, B = b^2, E = 0.
// Only the part of the surface where n . (u, v) >= h counts: for a piece of a leg, the side of
// the join with the other piece (for a whole torus, n = 0 and h = -1).
// d[0] = (dir, O), d[1] = (e, A, m), d[2] = (g, k, B, E), d[3] = (n, h).
// Solved in closed form (a quartic).
const uint PRIM_RING = 1u;

// One line of a revolved profile, from pa to pb: a flat annulus, a cylinder or a cone.
// Returns the nearest crossing with t in [tLo, tBest), or tBest if there is none.
float intersectRevolvedLine(vec3 o, vec3 d, vec2 pa, vec2 pb, float tLo, float tBest) {
    // The profile is exact, so a ray is tested against each line independently. This margin
    // makes neighbouring lines overlap by a hair, so that rounding cannot open a gap.
    const float slop = 1e-6;
    vec2 e = pb - pa;

    if (abs(e.y) < 1e-9) {
        // Flat annulus in the plane y = pa.y
        if (abs(d.y) < 1e-12) return tBest;
        float t = (pa.y - o.y) / d.y;
        vec2 q = o.xz + t * d.xz;
        float r2 = dot(q, q);
        float rLo = max(min(pa.x, pb.x) - slop, 0.0);
        float rHi = max(pa.x, pb.x) + slop;
        return (t >= tLo && t < tBest && r2 >= rLo * rLo && r2 <= rHi * rHi) ? t : tBest;
    }

    // Cone (or cylinder, when k = 0): radius = pa.x + k * (y - pa.y). Along the ray that
    // radius is alpha + beta * t, and the ray is on the surface where its distance from the
    // axis equals it: a quadratic A t^2 + 2 B t + C = 0.
    float k = e.x / e.y;
    float alpha = pa.x + k * (o.y - pa.y);
    float beta = k * d.y;
    float A = dot(d.xz, d.xz) - beta * beta;
    float B = dot(o.xz, d.xz) - alpha * beta;
    float C = dot(o.xz, o.xz) - alpha * alpha;
    float disc = B * B - A * C;
    if (disc < 0.0) return tBest;

    // Numerically stable pair of roots, q / A and C / q. A ray parallel to the cone's slope
    // has A = 0 and only the second. Within the line's range of heights the radius is
    // positive, which rules out the mirror image of the cone beyond its apex.
    float q = -(B + (B < 0.0 ? -1.0 : 1.0) * sqrt(disc));
    float yLo = min(pa.y, pb.y) - slop;
    float yHi = max(pa.y, pb.y) + slop;
    if (abs(A) >= 1e-12) {
        float t = q / A;
        float y = o.y + t * d.y;
        if (t >= tLo && t < tBest && y >= yLo && y <= yHi) tBest = t;
    }
    if (abs(q) >= 1e-12) {
        float t = C / q;
        float y = o.y + t * d.y;
        if (t >= tLo && t < tBest && y >= yLo && y <= yHi) tBest = t;
    }
    return tBest;
}

// The nearest root in [tLo, tHi] of t^4 + 4 bn t^3 + B t^2 + C t + D = 0 at which
// s0 + s1 t is not negative; false if there is none. Solved in closed form (Ferrari's method)
// and then polished with Newton's method, which takes out what little error the closed form
// leaves in single precision. For that the roots wanted must be small: t is measured from the
// point where the ray enters the box.
bool solveQuartic(float bn, float B, float C, float D, float s0, float s1,
                  float tLo, float tHi, out float tHit) {
    // With x = t + bn: x^4 + e x^2 + f x + g = 0
    float bn2 = bn * bn;
    float e = B - 6.0 * bn2;
    float f = C - 2.0 * bn * B + 8.0 * bn2 * bn;
    float g = D - bn * C + bn2 * B - 3.0 * bn2 * bn2;

    // That is (x^2 + s x + m)(x^2 - s x + n), where z = s^2 is the largest root (which is
    // never negative) of the cubic z^3 + 2 e z^2 + (e^2 - 4 g) z - f^2 = 0
    float P = -e * e * (1.0 / 3.0) - 4.0 * g;
    float Q = e * (-e * e * (2.0 / 27.0) + g * (8.0 / 3.0)) - f * f;
    float disc = 0.25 * Q * Q + P * P * P * (1.0 / 27.0);
    float w;
    if (disc >= 0.0) {
        float root = sqrt(disc);
        float u = -0.5 * Q + (Q < 0.0 ? root : -root);
        u = sign(u) * pow(abs(u), 1.0 / 3.0);
        w = (abs(u) > 1e-18) ? u - P / (3.0 * u) : 0.0;
    } else {
        float m3 = sqrt(-P * (1.0 / 3.0));
        w = 2.0 * m3 * cos(acos(clamp(-0.5 * Q / (m3 * m3 * m3), -1.0, 1.0)) * (1.0 / 3.0));
    }
    float z = max(w - e * (2.0 / 3.0), 0.0);
    float c1 = e * e - 4.0 * g;
    float slopeZ = (3.0 * z + 4.0 * e) * z + c1;
    if (slopeZ > 1e-12) z = max(z - (((z + 2.0 * e) * z + c1) * z - f * f) / slopeZ, 0.0);

    // m + n = e + z, n - m = f / s, m n = g. When s is all but zero, the last gives the
    // difference without the division.
    float s = sqrt(z);
    float sum = e + z;
    float diff = (z > 1e-7) ? f / s : (f < 0.0 ? -1.0 : 1.0) * sqrt(max(sum * sum - 4.0 * g, 0.0));
    float disc1 = z - 2.0 * (sum - diff); // of x^2 + s x + m
    float disc2 = z - 2.0 * (sum + diff); // of x^2 - s x + n

    // The smallest of the (up to four) roots that is in range, give or take what polishing may
    // move it, and on the right side of the join (which is given a hair more, so that the two
    // sides overlap)
    const float margin = 1e-4;
    float lo = tLo - margin;
    float t = tHi + margin;
    if (disc1 >= 0.0) {
        float r = sqrt(disc1);
        float ta = 0.5 * (-s - r) - bn;
        float tb = 0.5 * (-s + r) - bn;
        if (ta >= lo && ta < t && s0 + s1 * ta >= -1e-5) t = ta;
        if (tb >= lo && tb < t && s0 + s1 * tb >= -1e-5) t = tb;
    }
    if (disc2 >= 0.0) {
        float r = sqrt(disc2);
        float ta = 0.5 * (s - r) - bn;
        float tb = 0.5 * (s + r) - bn;
        if (ta >= lo && ta < t && s0 + s1 * ta >= -1e-5) t = ta;
        if (tb >= lo && tb < t && s0 + s1 * tb >= -1e-5) t = tb;
    }
    if (t >= tHi + margin) return false;

    for (int i = 0; i < 2; ++i) {
        float value = (((t + 4.0 * bn) * t + B) * t + C) * t + D;
        float slope = ((4.0 * t + 12.0 * bn) * t + 2.0 * B) * t + C;
        if (abs(slope) > 1e-9) t -= clamp(value / slope, -margin, margin);
    }
    tHit = t;
    return t >= tLo && t <= tHi;
}

// Point number i of a revolved profile
vec2 profilePoint(uint index, int i) {
    vec4 pair = analyticPrims[index].d[i >> 1];
    return ((i & 1) != 0) ? pair.zw : pair.xy;
}

vec3 ringNormal(uint index, vec3 p) {
    vec4 d0 = analyticPrims[index].d[0];
    vec4 d1 = analyticPrims[index].d[1];
    vec4 d2 = analyticPrims[index].d[2];
    // Into the ring's axes
    vec2 uv = vec2(dot(p.xz, d0.xy), p.y) - d0.zw;
    vec3 q = vec3(dot(uv, d1.xy), dot(uv, vec2(-d1.y, d1.x)), dot(p.xz, vec2(-d0.y, d0.x)));
    // A quarter of the gradient of the difference of the two sides of its equation
    vec3 kq = vec3(q.x, d2.y * q.y, q.z);
    vec3 g = (dot(q, kq) + d2.x) * kq - 2.0 * vec3(d1.z * (d1.z * q.x - d1.w), d2.z * q.y, 0.0);
    // And back out
    uv = g.x * d1.xy + g.y * vec2(-d1.y, d1.x);
    return normalize(vec3(uv.x * d0.x - g.z * d0.y, uv.y, uv.x * d0.y + g.z * d0.x));
}

// Nearest intersection of a ray with primitive number `index`, for t in [tMin, tMax]. The ray
// is given in the primitive's object space, with a unit direction (the solids are never
// scaled). `kind` identifies the part of the primitive that was hit, for analyticNormal.
bool intersectAnalytic(uint index, vec3 o, vec3 d, float tMin, float tMax,
                       out float tHit, out uint kind) {
    // Where the ray is inside the primitive's box
    vec3 safeD = mix(d, vec3(1e-12), lessThan(abs(d), vec3(1e-12)));
    vec3 tA = (analyticPrims[index].boxMin.xyz - o) / safeD;
    vec3 tB = (analyticPrims[index].boxMax.xyz - o) / safeD;
    vec3 tNear = min(tA, tB);
    vec3 tFar = max(tA, tB);
    float t0 = max(max(tNear.x, tNear.y), max(tNear.z, tMin));
    float t1 = min(min(tFar.x, tFar.y), min(tFar.z, tMax));

    // A primitive answers only for the part of its surface inside its box. The boxes of
    // neighbouring pieces overlap a little, so nothing falls between them.
    if (t0 > t1) return false;

    uint type = analyticPrims[index].info.x;
    kind = 0u;
    if (type == PRIM_REVOLVED) {
        // Solve from the point where the ray enters the box rather than from its origin: the
        // quadratics lose precision with the distance to the surface
        o += t0 * d;
        float tLimit = t1 - t0 + 1e-5;
        float tBest = tLimit;
        int count = int(analyticPrims[index].info.y);
        for (int i = 0; i + 1 < count; ++i) {
            float t = intersectRevolvedLine(o, d, profilePoint(index, i), profilePoint(index, i + 1),
                                            max(tMin - t0, -1e-5), tBest);
            if (t < tBest) {
                tBest = t;
                kind = uint(i);
            }
        }
        tHit = t0 + tBest;
        return tBest < tLimit;
    }

    // Ring: the ray meets the surface where a quartic in t is zero. Its coefficients are
    // worked out from the point where the ray enters the box, to keep the roots small.
    vec4 d0 = analyticPrims[index].d[0];
    vec4 d1 = analyticPrims[index].d[1];
    vec4 d2 = analyticPrims[index].d[2];
    vec4 d3 = analyticPrims[index].d[3];
    o += t0 * d;
    // The ray in the plane of the ring, from O
    vec2 uvo = vec2(dot(o.xz, d0.xy), o.y) - d0.zw;
    vec2 uvd = vec2(dot(d.xz, d0.xy), d.y);
    // Which side of the join it is on
    float s0 = dot(d3.xy, uvo) - d3.z;
    float s1 = dot(d3.xy, uvd);
    // The ray in the ring's axes
    vec2 across = vec2(-d0.y, d0.x);
    vec2 ey = vec2(-d1.y, d1.x);
    o = vec3(dot(uvo, d1.xy), dot(uvo, ey), dot(o.xz, across));
    d = vec3(dot(uvd, d1.xy), dot(uvd, ey), dot(d.xz, across));
    // Left side: (alpha t^2 + 2 beta t + gamma)^2
    vec3 ko = vec3(o.x, d2.y * o.y, o.z);
    float alpha = 1.0 + (d2.y - 1.0) * d.y * d.y; // never less than min(1, k)
    float beta = dot(ko, d);
    float gamma = dot(ko, o) + d2.x;
    // Right side: 4 (q2 t^2 + 2 q1 t + q0)
    float h1 = d1.z * d.x;
    float h0 = d1.z * o.x - d1.w;
    float q2 = h1 * h1 + d2.z * d.y * d.y;
    float q1 = h1 * h0 + d2.z * o.y * d.y;
    float q0 = h0 * h0 + d2.z * o.y * o.y + d2.w;
    float inv = 1.0 / alpha;
    float inv2 = inv * inv;
    float t;
    bool found = solveQuartic(beta * inv, (4.0 * beta * beta + 2.0 * alpha * gamma - 4.0 * q2) * inv2,
                              (4.0 * beta * gamma - 8.0 * q1) * inv2, (gamma * gamma - 4.0 * q0) * inv2,
                              s0, s1, max(tMin - t0, -1e-5), t1 - t0 + 1e-5, t);
    tHit = t0 + t;
    return found;
}

// Outward normal, in object space, at a point p on the surface of primitive number `index`,
// given the `kind` that intersectAnalytic returned for it
vec3 analyticNormal(uint index, uint kind, vec3 p) {
    uint type = analyticPrims[index].info.x;
    if (type == PRIM_RING) return ringNormal(index, p);

    // Line number `kind` of the profile. With the outside on its right, its normal in the
    // (radius, height) plane is (e.y, -e.x).
    vec2 e = profilePoint(index, int(kind) + 1) - profilePoint(index, int(kind));
    vec2 n2 = normalize(vec2(e.y, -e.x));
    vec2 radial = p.xz / max(length(p.xz), 1e-12);
    return vec3(n2.x * radial.x, n2.y, n2.x * radial.y);
}

#endif
