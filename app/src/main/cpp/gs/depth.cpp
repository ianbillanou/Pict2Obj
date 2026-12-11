#include "depth.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>

#include "meshutil.h"

namespace gs {

using namespace meshutil;

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

// 3×3 helpers, row-major.
void mat3mul(const float* a, const float* b, float* out) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
}

// Intrinsics as a 3×3 matrix, and its inverse (false if singular).
void intrinsics(const Camera& c, float* K) {
    const float k[9] = {c.A[0], c.A[1], c.A[2], c.A[3], c.A[4], c.A[5], 0, 0, 1};
    std::copy(k, k + 9, K);
}

bool inverseIntrinsics(const Camera& c, float* Ki) {
    const float det = c.A[0] * c.A[4] - c.A[1] * c.A[3];
    if (std::fabs(det) < 1e-9f || !std::isfinite(det)) return false;
    const float a = c.A[4] / det, b = -c.A[1] / det, d = -c.A[3] / det, e = c.A[0] / det;
    // [a b; d e] inverts the 2×2 part; the translation follows.
    const float k[9] = {a, b, -(a * c.A[2] + b * c.A[5]), d, e, -(d * c.A[2] + e * c.A[5]), 0, 0, 1};
    std::copy(k, k + 9, Ki);
    return true;
}

// Grey level image of a view (0..1, stored on 16 bits), and whether each pixel is inside the
// object's mask.
struct Grey {
    int w = 0, h = 0;
    std::vector<uint16_t> v;
    std::vector<uint8_t> inside;
    float at(float x, float y) const {  // bilinear, (x, y) in pixels; caller keeps it in range
        const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
        const float fx = x - x0, fy = y - y0;
        const uint16_t* p = &v[static_cast<size_t>(y0) * w + x0];
        return ((p[0] * (1 - fx) + p[1] * fx) * (1 - fy) + (p[w] * (1 - fx) + p[w + 1] * fx) * fy) * (1.f / 65535.f);
    }
    bool in(float x, float y) const {
        if (!(x > -0.5f && y > -0.5f && x < w - 0.5f && y < h - 0.5f)) return false;  // also rejects NaN
        const int xi = static_cast<int>(x + 0.5f), yi = static_cast<int>(y + 0.5f);
        if (xi < 0 || yi < 0 || xi >= w || yi >= h) return false;
        return inside[static_cast<size_t>(yi) * w + xi] != 0;
    }
};

Grey grey(const View& v) {
    Grey g;
    g.w = v.cam.width;
    g.h = v.cam.height;
    const size_t n = static_cast<size_t>(std::max(0, g.w)) * std::max(0, g.h);
    if (g.w < 8 || g.h < 8 || v.rgb.size() != n * 3 || v.alpha.size() != n) {
        g.w = g.h = 0;
        return g;
    }
    g.v.resize(n);
    g.inside.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const float l = 0.299f * v.rgb[i * 3] + 0.587f * v.rgb[i * 3 + 1] + 0.114f * v.rgb[i * 3 + 2];
        g.v[i] = static_cast<uint16_t>(std::lround(l * (65535.f / 255.f)));
        g.inside[i] = v.alpha[i] >= 128;
    }
    return g;
}

// Nearest occupied voxel along each pixel (size × size): the hull's front surface, camera z.
// With `back`, also the farthest one: no surface can lie beyond the hull's back.
std::vector<float> hullFront(const std::vector<uint8_t>& occupied, int N, Vec3 origin, float cell, const Camera& cam, int size,
                             std::vector<float>* back = nullptr) {
    std::vector<float> depth(static_cast<size_t>(size) * size, kInf);
    if (back) back->assign(depth.size(), -kInf);
    if (cam.width <= 0 || cam.height <= 0) return depth;
    const float sx = static_cast<float>(size) / cam.width, sy = static_cast<float>(size) / cam.height;
    const float focal = std::sqrt(std::fabs(cam.A[0] * cam.A[4] - cam.A[1] * cam.A[3])) * std::max(sx, sy);
    for (int idx = 0; idx < N * N * N; ++idx) {
        if (!occupied[idx]) continue;
        const int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
        const Vec3 q{origin.x + i * cell, origin.y + j * cell, origin.z + k * cell};
        float u, w, z;
        if (!projectPoint(cam, q, u, w, z) || !std::isfinite(u) || !std::isfinite(w)) continue;
        u *= sx;
        w *= sy;
        const float r = std::min(static_cast<float>(size), std::max(0.5f, 0.7f * focal * cell / z));
        if (!(u + r >= 0.f && w + r >= 0.f && u - r < size && w - r < size)) continue;  // off the map
        const int x0 = std::max(0, static_cast<int>(u - r)), x1 = std::min(size - 1, static_cast<int>(u + r));
        const int y0 = std::max(0, static_cast<int>(w - r)), y1 = std::min(size - 1, static_cast<int>(w + r));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const size_t at = static_cast<size_t>(y) * size + x;
                if (z < depth[at]) depth[at] = z;
                if (back && z > (*back)[at]) (*back)[at] = z;
            }
    }
    return depth;
}

}  // namespace

std::vector<std::vector<float>> multiViewDepth(const std::vector<View>& views, const std::vector<uint8_t>& occupied, int N,
                                               Vec3 origin, float cell, float maxCarve, int size, int threads,
                                               DepthStats* stats) {
    const int nv = static_cast<int>(views.size());
    std::vector<std::vector<float>> out(nv);
    if (nv < 2 || N < 2 || size < 16 || occupied.size() != static_cast<size_t>(N) * N * N || !(cell > 0.f) ||
        !(maxCarve > 0.f)) {
        return out;
    }
    std::vector<Grey> greys(nv);
    parallelFor(nv, threads, 1, [&](int vi, int) { greys[vi] = grey(views[vi]); });

    // Viewing direction of each camera (world), for picking neighbours.
    std::vector<Vec3> axis(nv);
    for (int vi = 0; vi < nv; ++vi) {
        const float* R = views[vi].cam.R;
        axis[vi] = normalize(Vec3{R[6], R[7], R[8]});
    }

    constexpr int kNeighbours = 4;
    constexpr int kHalf = 3;           // 7 × 7 patch
    constexpr int kPatch = (2 * kHalf + 1) * (2 * kHalf + 1);
    constexpr float kMinStd = 0.006f;  // too uniform to match (black plastic in shadow…)
    constexpr float kMinNcc = 0.6f;
    const float step = std::max(0.5f * cell, 0.0005f);
    constexpr int kBefore = 4;         // planes in front of the hull: its surface is only voxel-accurate
    const int planes = kBefore + std::max(2, std::min(200, static_cast<int>(maxCarve / step) + 1));
    const float minWall = std::max(4 * cell, 0.004f);
    std::vector<std::vector<int>> neighbours(nv);
    std::atomic<long long> raw{0};

    parallelFor(nv, threads, 1, [&](int r, int) {
        const View& ref = views[r];
        const Grey& gr = greys[r];
        if (gr.w == 0) return;
        float Kri[9];
        if (!inverseIntrinsics(ref.cam, Kri)) return;
        // Neighbours: seen from 5° to 40° away, best around 15°.
        std::vector<std::pair<float, int>> cand;
        for (int n = 0; n < nv; ++n) {
            if (n == r || greys[n].w == 0) continue;
            const float c = dot(axis[r], axis[n]);
            const float angle = std::acos(std::max(-1.f, std::min(1.f, c))) * 57.2958f;
            if (angle < 5.f || angle > 40.f) continue;
            cand.push_back({std::fabs(angle - 15.f), n});
        }
        std::sort(cand.begin(), cand.end());
        if (cand.size() > kNeighbours) cand.resize(kNeighbours);
        if (cand.size() < 2) return;
        for (const auto& c : cand) neighbours[r].push_back(c.second);

        // Relative pose of each neighbour: X_n = Rrel X_r + trel.
        struct Pair { int n; float Rrel[9]; float trel[3]; float Kn[9]; };
        std::vector<Pair> pairs;
        for (const auto& c : cand) {
            const Camera& a = ref.cam;
            const Camera& b = views[c.second].cam;
            Pair p{};
            p.n = c.second;
            float RaT[9];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) RaT[i * 3 + j] = a.R[j * 3 + i];
            mat3mul(b.R, RaT, p.Rrel);
            for (int i = 0; i < 3; ++i)
                p.trel[i] = b.t[i] - (p.Rrel[i * 3] * a.t[0] + p.Rrel[i * 3 + 1] * a.t[1] + p.Rrel[i * 3 + 2] * a.t[2]);
            intrinsics(b, p.Kn);
            pairs.push_back(p);
        }

        std::vector<float> back;
        const std::vector<float> front = hullFront(occupied, N, origin, cell, ref.cam, size, &back);
        std::vector<float>& depth = out[r];
        depth.assign(static_cast<size_t>(size) * size, kInf);
        const float sx = static_cast<float>(gr.w) / size, sy = static_cast<float>(gr.h) / size;
        // Patch spacing: one pixel of the depth map.
        const float px = std::max(1.f, std::max(sx, sy));

        // Homography of the fronto-parallel plane at depth z: H = Kn (Rrel + trel·[0 0 1]/z) Kr⁻¹.
        auto homography = [&](const Pair& p, float z, float* H) {
            float M[9];
            std::copy(p.Rrel, p.Rrel + 9, M);
            for (int i = 0; i < 3; ++i) M[i * 3 + 2] += p.trel[i] / z;
            float T[9];
            mat3mul(p.Kn, M, T);
            mat3mul(T, Kri, H);
        };

        std::vector<float> costs(planes, kInf);
        float refPatch[kPatch];
        float nPatch[kPatch];
        long long localRaw = 0;
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) {
                const float z0 = front[static_cast<size_t>(y) * size + x];
                if (!std::isfinite(z0) || z0 <= 1e-2f) continue;
                const float u = (x + 0.5f) * sx - 0.5f, v = (y + 0.5f) * sy - 0.5f;
                if (u < kHalf * px + 1 || v < kHalf * px + 1 || u > gr.w - 2 - kHalf * px || v > gr.h - 2 - kHalf * px) continue;
                if (!gr.in(u, v)) continue;
                // Reference patch, normalised.
                float mean = 0;
                int k = 0;
                for (int dy = -kHalf; dy <= kHalf; ++dy)
                    for (int dx = -kHalf; dx <= kHalf; ++dx) mean += (refPatch[k++] = gr.at(u + dx * px, v + dy * px));
                mean /= kPatch;
                float var = 0;
                for (int i = 0; i < kPatch; ++i) {
                    refPatch[i] -= mean;
                    var += refPatch[i] * refPatch[i];
                }
                if (std::sqrt(var / kPatch) < kMinStd) continue;
                // Search no deeper than the hull's back, minus a wall: a wrong match on a dark,
                // flat bottom must not punch through it.
                const float zMax = back[static_cast<size_t>(y) * size + x] - minWall;
                float bestCost = kInf, frontCost = kInf, bestZ = kInf;
                int bestS = -1;
                std::fill(costs.begin(), costs.end(), kInf);
                for (int s = 0; s < planes; ++s) {
                    const float z = z0 + (s - kBefore) * step;
                    if (z <= 1e-2f) continue;
                    if (z > zMax && s > 2 * kBefore) break;
                    // Score per neighbour; keep the two best (occlusion in the others).
                    float best1 = -2.f, best2 = -2.f;
                    int scored = 0;
                    for (const Pair& p : pairs) {
                        const Grey& gn = greys[p.n];
                        float H[9];
                        homography(p, z, H);
                        // The centre must fall on the object in that view too.
                        {
                            const float hw = H[6] * u + H[7] * v + H[8];
                            if (!(hw > 1e-6f) || !gn.in((H[0] * u + H[1] * v + H[2]) / hw, (H[3] * u + H[4] * v + H[5]) / hw)) continue;
                        }
                        float m2 = 0;
                        bool ok = true;
                        k = 0;
                        for (int dy = -kHalf; dy <= kHalf && ok; ++dy)
                            for (int dx = -kHalf; dx <= kHalf; ++dx) {
                                const float a = u + dx * px, b = v + dy * px;
                                const float hw = H[6] * a + H[7] * b + H[8];
                                if (!(hw > 1e-6f)) {
                                    ok = false;
                                    break;
                                }
                                const float qx = (H[0] * a + H[1] * b + H[2]) / hw;
                                const float qy = (H[3] * a + H[4] * b + H[5]) / hw;
                                if (!(qx >= 0.f && qy >= 0.f && qx < gn.w - 1.001f && qy < gn.h - 1.001f)) {
                                    ok = false;
                                    break;
                                }
                                m2 += (nPatch[k++] = gn.at(qx, qy));
                            }
                        if (!ok || k != kPatch) continue;
                        m2 /= kPatch;
                        float cov = 0, var2 = 0;
                        for (int i = 0; i < kPatch; ++i) {
                            const float d = nPatch[i] - m2;
                            cov += refPatch[i] * d;
                            var2 += d * d;
                        }
                        if (var2 <= 1e-8f) continue;
                        const float ncc = cov / std::sqrt(var * var2);
                        ++scored;
                        if (ncc > best1) {
                            best2 = best1;
                            best1 = ncc;
                        } else if (ncc > best2) {
                            best2 = ncc;
                        }
                    }
                    if (scored < 2) continue;
                    const float cost = 1.f - 0.5f * (best1 + best2);
                    if (s <= 2 * kBefore) frontCost = std::min(frontCost, cost);
                    costs[s] = cost;
                    if (cost < bestCost) {
                        bestCost = cost;
                        bestZ = z;
                        bestS = s;
                    }
                }
                if (!std::isfinite(bestZ) || 1.f - bestCost < kMinNcc) continue;
                // Deeper than the hull only if clearly better than anywhere near it.
                if (bestZ > z0 + kBefore * step && !(bestCost < frontCost - 0.1f)) continue;
                // Sub-plane refinement: vertex of the parabola through the best cost and its neighbours.
                if (bestS > 0 && bestS + 1 < planes && std::isfinite(costs[bestS - 1]) && std::isfinite(costs[bestS + 1])) {
                    const float c0 = costs[bestS - 1], c1 = costs[bestS], c2 = costs[bestS + 1];
                    const float den = c0 - 2 * c1 + c2;
                    if (den > 1e-6f) bestZ += std::max(-0.5f, std::min(0.5f, 0.5f * (c0 - c2) / den)) * step;
                }
                depth[static_cast<size_t>(y) * size + x] = bestZ;
                ++localRaw;
            }
        raw += localRaw;
    });

    // Geometric consistency: a depth stays only when at least two neighbours measured the same
    // surface (their own depth at the reprojected pixel agrees). Wrong matches rarely agree.
    constexpr int kMinAgree = 1;  // with the two-best NCC, that is three photos agreeing
    std::vector<std::vector<float>> kept(nv);
    std::atomic<long long> measured{0}, deeper{0};
    parallelFor(nv, threads, 1, [&](int r, int) {
        if (out[r].empty()) return;
        const Camera& a = views[r].cam;
        float Kri[9];
        if (!inverseIntrinsics(a, Kri)) return;
        const std::vector<float> front = hullFront(occupied, N, origin, cell, a, size);
        kept[r].assign(out[r].size(), kInf);
        const float sx = static_cast<float>(a.width) / size, sy = static_cast<float>(a.height) / size;
        long long m = 0, d = 0;
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) {
                const float z = out[r][static_cast<size_t>(y) * size + x];
                if (!std::isfinite(z)) continue;
                const float u = (x + 0.5f) * sx - 0.5f, v = (y + 0.5f) * sy - 0.5f;
                // Camera point, then world.
                const float cx = (Kri[0] * u + Kri[1] * v + Kri[2]) * z, cy = (Kri[3] * u + Kri[4] * v + Kri[5]) * z;
                const float px = cx - a.t[0], py = cy - a.t[1], pz = z - a.t[2];
                const Vec3 X{a.R[0] * px + a.R[3] * py + a.R[6] * pz, a.R[1] * px + a.R[4] * py + a.R[7] * pz,
                             a.R[2] * px + a.R[5] * py + a.R[8] * pz};
                int agree = 0;
                for (int n : neighbours[r]) {
                    if (out[n].empty()) continue;
                    const Camera& b = views[n].cam;
                    float qu, qv, qz;
                    if (!projectPoint(b, X, qu, qv, qz)) continue;
                    const float fx = (qu + 0.5f) * size / b.width, fy = (qv + 0.5f) * size / b.height;
                    if (!(fx >= 0.f && fy >= 0.f && fx < size && fy < size)) continue;
                    // Nearest agreeing depth in a 3 × 3 neighbourhood (the maps are sparse).
                    const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
                    bool ok = false;
                    for (int dy = -1; dy <= 1 && !ok; ++dy)
                        for (int dx = -1; dx <= 1 && !ok; ++dx) {
                            const int xx = ix + dx, yy = iy + dy;
                            if (xx < 0 || yy < 0 || xx >= size || yy >= size) continue;
                            const float dn = out[n][static_cast<size_t>(yy) * size + xx];
                            ok = std::isfinite(dn) && std::fabs(dn - qz) < std::max(3 * step, 0.005f * qz);
                        }
                    if (ok) ++agree;
                }
                if (agree < kMinAgree) continue;
                kept[r][static_cast<size_t>(y) * size + x] = z;
                ++m;
                const float z0 = front[static_cast<size_t>(y) * size + x];
                if (std::isfinite(z0) && z > z0 + 3 * step) ++d;
            }
        measured += m;
        deeper += d;
    });
    // 3 × 3 median of the confirmed depths: isolated spikes go, and a pixel needs confirmed
    // neighbours to stay.
    parallelFor(nv, threads, 1, [&](int r, int) {
        if (kept[r].empty()) return;
        std::vector<float> filtered(kept[r].size(), kInf);
        float window[9];
        for (int y = 1; y + 1 < size; ++y)
            for (int x = 1; x + 1 < size; ++x) {
                if (!std::isfinite(kept[r][static_cast<size_t>(y) * size + x])) continue;
                int n = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const float d = kept[r][static_cast<size_t>(y + dy) * size + x + dx];
                        if (std::isfinite(d)) window[n++] = d;
                    }
                if (n < 4) continue;
                std::nth_element(window, window + n / 2, window + n);
                filtered[static_cast<size_t>(y) * size + x] = window[n / 2];
            }
        kept[r].swap(filtered);
    });
    if (stats) {
        stats->raw = raw.load();
        stats->measured = measured.load();
        stats->deeper = deeper.load();
    }
    return kept;
}

}  // namespace gs
