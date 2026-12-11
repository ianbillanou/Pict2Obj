#include "mesh.h"
#include "meshutil.h"
#include "depth.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>

namespace gs {

using namespace meshutil;

namespace {

void taubinSmooth(Mesh& m, int iterations) {
    const size_t n = m.position.size();
    std::vector<std::vector<uint32_t>> nbr(n);
    for (size_t t = 0; t + 2 < m.index.size(); t += 3)
        for (int k = 0; k < 3; ++k) {
            uint32_t a = m.index[t + k], b = m.index[t + (k + 1) % 3];
            nbr[a].push_back(b);
            nbr[b].push_back(a);
        }
    for (auto& l : nbr) {
        std::sort(l.begin(), l.end());
        l.erase(std::unique(l.begin(), l.end()), l.end());
    }
    std::vector<Vec3> tmp(n);
    for (int it = 0; it < iterations; ++it) {
        for (float factor : {0.5f, -0.53f}) {
            for (size_t i = 0; i < n; ++i) {
                if (nbr[i].empty()) {
                    tmp[i] = m.position[i];
                    continue;
                }
                Vec3 avg{0, 0, 0};
                for (uint32_t j : nbr[i]) avg = add(avg, m.position[j]);
                avg = mul(avg, 1.0f / nbr[i].size());
                tmp[i] = add(m.position[i], mul(sub(avg, m.position[i]), factor));
            }
            m.position.swap(tmp);
        }
    }
}

void computeNormals(Mesh& m) {
    m.normal.assign(m.position.size(), Vec3{0, 0, 0});
    for (size_t t = 0; t + 2 < m.index.size(); t += 3) {
        uint32_t a = m.index[t], b = m.index[t + 1], c = m.index[t + 2];
        Vec3 n = cross(sub(m.position[b], m.position[a]), sub(m.position[c], m.position[a]));
        m.normal[a] = add(m.normal[a], n);
        m.normal[b] = add(m.normal[b], n);
        m.normal[c] = add(m.normal[c], n);
    }
    for (auto& n : m.normal) n = normalize(n);
}

// Depth of the nearest splat surface per pixel (discs around each Gaussian centre); +inf = no data.
std::vector<float> surfaceDepth(const SurfacePoints& sp, const Camera& cam, int size) {
    std::vector<float> depth(static_cast<size_t>(size) * size, std::numeric_limits<float>::infinity());
    if (cam.width <= 0) return depth;
    if (cam.height <= 0) return depth;
    const float s = static_cast<float>(size) / cam.width, sy = static_cast<float>(size) / cam.height;
    const float focal = std::sqrt(std::fabs(cam.A[0] * cam.A[4] - cam.A[1] * cam.A[3])) * std::max(s, sy);
    for (size_t g = 0; g < sp.center.size(); ++g) {
        float u, v, z;
        if (!projectPoint(cam, sp.center[g], u, v, z) || !std::isfinite(u) || !std::isfinite(v)) continue;
        u *= s;
        v *= sy;
        const float r = std::min(4.f, std::max(0.75f, focal * sp.radius[g] / z));
        const int x0 = std::max(0, static_cast<int>(std::floor(u - r))), x1 = std::min(size - 1, static_cast<int>(std::ceil(u + r)));
        const int y0 = std::max(0, static_cast<int>(std::floor(v - r))), y1 = std::min(size - 1, static_cast<int>(std::ceil(v + r)));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const float dx = x + 0.5f - u, dy = y + 0.5f - v;
                if (dx * dx + dy * dy > r * r) continue;
                float& d = depth[static_cast<size_t>(y) * size + x];
                if (z < d) d = z;
            }
    }
    return depth;
}

// Carves the hull with per-view depth maps (size × size, camera z, +inf = unknown): a voxel is
// free space when enough views see a surface clearly behind it. With `occludedAbstain`, a view
// whose surface lies in front of the voxel says nothing (multi-view depth, which only measures
// what is visible); otherwise it counts against carving (splat surface, conservative).
void carveByDepth(std::vector<float>& field, int N, Vec3 origin, float cell, const std::vector<View>& views,
                  const std::vector<std::vector<float>>& depths, int size, bool occludedAbstain, int minFree, int threads) {
    if (depths.size() != views.size() || size <= 0 || field.size() != static_cast<size_t>(N) * N * N) return;
    const float margin = 2.5f * cell + 0.002f;
    std::vector<uint8_t> candidate(field.size(), 0);
    parallelFor(N * N * N, threads, 512, [&](int idx, int) {
        if (field[idx] <= 0.5f) return;
        const int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
        const Vec3 q{origin.x + i * cell, origin.y + j * cell, origin.z + k * cell};
        int free = 0, observed = 0;
        for (size_t vi = 0; vi < views.size(); ++vi) {
            const Camera& cam = views[vi].cam;
            if (depths[vi].size() != static_cast<size_t>(size) * size || cam.width <= 0 || cam.height <= 0) continue;
            float u, w, z;
            if (!projectPoint(cam, q, u, w, z) || !std::isfinite(u) || !std::isfinite(w)) continue;
            const float fx = (u + 0.5f) * size / cam.width, fy = (w + 0.5f) * size / cam.height;
            if (!(fx >= 0.f && fy >= 0.f && fx < size && fy < size)) continue;
            const float d = depths[vi][static_cast<size_t>(fy) * size + static_cast<size_t>(fx)];
            if (!std::isfinite(d)) continue;
            if (occludedAbstain && z > d + margin) continue;
            ++observed;
            if (z < d - margin) ++free;
        }
        // Several views agree that the surface is behind this point: it is empty space.
        if (free >= minFree && (occludedAbstain ? free * 2 > observed : free * 2 >= observed)) candidate[idx] = 1;
    });
    if (!occludedAbstain) {
        long long removed = 0;
        for (size_t i = 0; i < field.size(); ++i)
            if (candidate[i]) {
                field[i] = 0.f;
                ++removed;
            }
        std::fprintf(stderr, "carve by depth: %lld voxels removed\n", removed);
        return;
    }
    // Only open space reachable from outside is carved: a wrong depth deep inside the object
    // cannot punch a bubble or a tunnel, the carving has to grow in from the hull's surface.
    std::vector<int> queue;
    auto empty = [&](int i, int j, int k) {
        if (i < 0 || j < 0 || k < 0 || i >= N || j >= N || k >= N) return true;
        return field[i + j * N + k * N * N] <= 0.5f;
    };
    for (int idx = 0; idx < N * N * N; ++idx) {
        if (!candidate[idx]) continue;
        const int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
        if (empty(i - 1, j, k) || empty(i + 1, j, k) || empty(i, j - 1, k) || empty(i, j + 1, k) || empty(i, j, k - 1) ||
            empty(i, j, k + 1)) {
            candidate[idx] = 2;
            queue.push_back(idx);
        }
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        const int idx = queue[head];
        const int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
        const int nb[6][3] = {{i - 1, j, k}, {i + 1, j, k}, {i, j - 1, k}, {i, j + 1, k}, {i, j, k - 1}, {i, j, k + 1}};
        for (const auto& c : nb) {
            if (c[0] < 0 || c[1] < 0 || c[2] < 0 || c[0] >= N || c[1] >= N || c[2] >= N) continue;
            const int n = c[0] + c[1] * N + c[2] * N * N;
            if (candidate[n] == 1) {
                candidate[n] = 2;
                queue.push_back(n);
            }
        }
    }
    for (int idx : queue) field[idx] = 0.f;
    std::fprintf(stderr, "carve by depth: %zu voxels removed\n", queue.size());
}

void carveBySurface(std::vector<float>& field, int N, Vec3 origin, float cell, const std::vector<View>& views,
                    const SurfacePoints& sp, int threads) {
    const int size = 256;
    std::vector<std::vector<float>> depths(views.size());
    parallelFor(static_cast<int>(views.size()), threads, 1, [&](int vi, int) {
        depths[vi] = surfaceDepth(sp, views[vi].cam, size);
    });
    carveByDepth(field, N, origin, cell, views, depths, size, false, 3, threads);
}

// Hollows the hull where the photos show a surface behind it (multi-view plane sweep).
// Memory: a few bytes per voxel on top of the field (the grid can be 320³ on a phone).
void carveByMultiView(std::vector<float>& field, int N, Vec3 origin, float cell, float radius,
                      const std::vector<View>& views, int threads) {
    const int size = 256;
    const int total = N * N * N;
    if (N < 3 || field.size() != static_cast<size_t>(total)) return;
    // The hull before carving, quantised: enough to restore a voxel's level for surface nets.
    std::vector<uint8_t> hull(total);
    for (int i = 0; i < total; ++i) hull[i] = static_cast<uint8_t>(std::lround(std::clamp(field[i], 0.f, 1.f) * 255.f));
    auto inHull = [&](int idx) { return hull[idx] > 127; };
    auto restore = [&](int idx) { field[idx] = hull[idx] / 255.f; };
    for (int pass = 0; pass < 2; ++pass) {
        DepthStats stats;
        std::vector<std::vector<float>> depths;
        {
            std::vector<uint8_t> occupied(total);
            for (int i = 0; i < total; ++i) occupied[i] = field[i] > 0.5f;
            depths = multiViewDepth(views, occupied, N, origin, cell, 0.6f * radius, size, threads, &stats);
        }
        std::fprintf(stderr, "multi-view depth pass %d: %lld matched, %lld confirmed, %lld behind the hull\n", pass,
                     stats.raw, stats.measured, stats.deeper);
        if (stats.deeper == 0) break;
        // Six photos at least: on solid objects, a few wrong depths agree by chance.
        carveByDepth(field, N, origin, cell, views, depths, size, true, 6, threads);
    }
    // Fill pits: a carved voxel with most of its neighbours solid was a speck of depth noise.
    for (int iter = 0; iter < 2; ++iter) {
        std::vector<int> fill;
        for (int idx = 0; idx < total; ++idx) {
            if (!inHull(idx) || field[idx] > 0.5f) continue;
            const int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
            if (i == 0 || j == 0 || k == 0 || i == N - 1 || j == N - 1 || k == N - 1) continue;
            const int solid = (field[idx - 1] > 0.5f) + (field[idx + 1] > 0.5f) + (field[idx - N] > 0.5f) +
                              (field[idx + N] > 0.5f) + (field[idx - N * N] > 0.5f) + (field[idx + N * N] > 0.5f);
            if (solid >= 4) fill.push_back(idx);
        }
        for (int idx : fill) restore(idx);
        if (fill.empty()) break;
    }
    // Keep only real hollows: a carved region must reach some depth below the hull's surface
    // somewhere. Shallow pits are depth noise (pose error, plain surfaces) on a solid object.
    const int minDepth = std::min(250, std::max(5, static_cast<int>(std::ceil(0.012f / cell))));
    auto neighbours = [N](int idx, int* out) {
        const int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
        int n = 0;
        if (i > 0) out[n++] = idx - 1;
        if (i < N - 1) out[n++] = idx + 1;
        if (j > 0) out[n++] = idx - N;
        if (j < N - 1) out[n++] = idx + N;
        if (k > 0) out[n++] = idx - N * N;
        if (k < N - 1) out[n++] = idx + N * N;
        return n;
    };
    int nb[6];
    // Voxel steps into the hull from its outside, saturated at minDepth (255 = not reached).
    std::vector<uint8_t> dist(total, 255);
    std::vector<int> queue;
    for (int idx = 0; idx < total; ++idx) {
        if (inHull(idx)) continue;
        dist[idx] = 0;
        const int n = neighbours(idx, nb);
        for (int c = 0; c < n; ++c)
            if (inHull(nb[c])) {
                queue.push_back(idx);
                break;
            }
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        const int idx = queue[head];
        if (dist[idx] >= minDepth) continue;
        const int n = neighbours(idx, nb);
        for (int c = 0; c < n; ++c)
            if (dist[nb[c]] == 255) {
                dist[nb[c]] = static_cast<uint8_t>(dist[idx] + 1);
                queue.push_back(nb[c]);
            }
    }
    std::vector<uint8_t> seen(total, 0);
    long long kept = 0, restored = 0;
    for (int start = 0; start < total; ++start) {
        if (seen[start] || !inHull(start) || field[start] > 0.5f) continue;
        // One carved region: its voxels, and how deep it goes.
        queue.clear();
        queue.push_back(start);
        seen[start] = 1;
        bool deep = false;
        for (size_t head = 0; head < queue.size(); ++head) {
            const int idx = queue[head];
            if (dist[idx] >= minDepth) deep = true;
            const int n = neighbours(idx, nb);
            for (int c = 0; c < n; ++c) {
                const int q = nb[c];
                if (!seen[q] && inHull(q) && field[q] <= 0.5f) {
                    seen[q] = 1;
                    queue.push_back(q);
                }
            }
        }
        if (deep) {
            kept += static_cast<long long>(queue.size());
        } else {
            for (int idx : queue) restore(idx);
            restored += static_cast<long long>(queue.size());
        }
    }
    std::fprintf(stderr, "hollows: %lld voxels kept, %lld shallow ones restored\n", kept, restored);
}

// Coverage of each view by an occupancy grid, at size × size pixels: every occupied voxel marks
// its projected footprint.
std::vector<uint8_t> coverage(const std::vector<uint8_t>& occupied, int N, Vec3 origin, float cell, const Camera& cam, int size) {
    std::vector<uint8_t> covered(static_cast<size_t>(size) * size, 0);
    if (cam.width <= 1 || cam.height <= 1) return covered;
    const float sx = static_cast<float>(size) / cam.width, sy = static_cast<float>(size) / cam.height;
    const float focal = std::sqrt(std::fabs(cam.A[0] * cam.A[4] - cam.A[1] * cam.A[3])) * std::max(sx, sy);
    for (int idx = 0; idx < N * N * N; ++idx) {
        if (!occupied[idx]) continue;
        const int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
        const Vec3 q{origin.x + i * cell, origin.y + j * cell, origin.z + k * cell};
        float u, w, z;
        if (!projectPoint(cam, q, u, w, z) || !std::isfinite(u) || !std::isfinite(w) || !(z > 1e-4f)) continue;
        u *= sx;
        w *= sy;
        const float r = std::min(8.f, 0.6f * focal * cell / z) + 0.5f;
        const int x0 = std::max(0, static_cast<int>(std::floor(u - r))), x1 = std::min(size - 1, static_cast<int>(std::floor(u + r)));
        const int y0 = std::max(0, static_cast<int>(std::floor(w - r))), y1 = std::min(size - 1, static_cast<int>(std::floor(w + r)));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) covered[static_cast<size_t>(y) * size + x] = 1;
    }
    return covered;
}

// Drops the loose bits of a mesh: connected parts with fewer than `minFraction` of the largest
// part's triangles (specks of support or background left by a few cut-outs, hollow bubbles).
void removeSmallParts(Mesh& m, float minFraction) {
    const size_t nv = m.position.size(), nt = m.index.size() / 3;
    if (nv == 0 || nt == 0) return;
    std::vector<uint32_t> parent(nv);
    for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
    auto find = [&](uint32_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    for (size_t t = 0; t < nt; ++t)
        for (int k = 1; k < 3; ++k) {
            const uint32_t a = find(m.index[t * 3]), b = find(m.index[t * 3 + k]);
            if (a != b) parent[b] = a;
        }
    std::vector<uint32_t> triangles(nv, 0);
    for (size_t t = 0; t < nt; ++t) ++triangles[find(m.index[t * 3])];
    const uint32_t largest = *std::max_element(triangles.begin(), triangles.end());
    const double minTriangles = static_cast<double>(minFraction) * largest;
    std::vector<int64_t> remap(nv, -1);
    std::vector<Vec3> position;
    std::vector<uint32_t> index;
    index.reserve(m.index.size());
    for (size_t t = 0; t < nt; ++t) {
        if (triangles[find(m.index[t * 3])] < minTriangles) continue;
        for (int k = 0; k < 3; ++k) {
            const uint32_t v = m.index[t * 3 + k];
            if (remap[v] < 0) {
                remap[v] = static_cast<int64_t>(position.size());
                position.push_back(m.position[v]);
            }
            index.push_back(static_cast<uint32_t>(remap[v]));
        }
    }
    m.position.swap(position);
    m.index.swap(index);
}

// Grows a binary width × height map by `steps` pixels (4-neighbour).
void grow(std::vector<uint8_t>& map, int width, int height, int steps) {
    std::vector<uint8_t> next(map.size());
    for (int s = 0; s < steps; ++s) {
        next = map;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const size_t p = static_cast<size_t>(y) * width + x;
                if (map[p]) continue;
                if ((x > 0 && map[p - 1]) || (x + 1 < width && map[p + 1]) || (y > 0 && map[p - width]) || (y + 1 < height && map[p + width]))
                    next[p] = 1;
            }
        map.swap(next);
    }
}

// Copy of a view for the hull vote (no colours), its mask closed by about 1.2 % of its width:
// thin cracks and notches that the cut-out left in the object are filled, while real gaps
// (handles, spaces between parts) are much wider and stay.
View votingView(const View& v) {
    View out;
    out.cam = v.cam;
    out.partial = v.partial;
    out.alpha = v.alpha;
    const int w = v.cam.width, h = v.cam.height;
    if (w <= 1 || h <= 1 || v.alpha.size() != static_cast<size_t>(w) * h) return out;
    const int radius = std::max(1, static_cast<int>(std::lround(0.012 * w)));
    std::vector<uint8_t> closed(v.alpha.size());
    for (size_t i = 0; i < closed.size(); ++i) closed[i] = v.alpha[i] > 127;
    grow(closed, w, h, radius);
    for (auto& c : closed) c = !c;
    grow(closed, w, h, radius);  // shrinks the mask back by growing its complement
    for (size_t i = 0; i < closed.size(); ++i)
        if (!closed[i]) out.alpha[i] = 255;
    return out;
}

// Tolerant visual hull, after Tabb (CVPR 2013): silhouette errors are counted both ways.
// A strict vote cuts through thin or low-contrast objects as soon as a few masks have holes;
// a loose vote fattens objects that only a few views can carve (flat ones). For each candidate
// agreement, a coarse hull is projected back into every view and two errors are summed: mask
// pixels the hull leaves unexplained, and hull pixels outside the mask (both counted only past
// a small edge margin, so pose error along the outline does not count). The agreement with the
// fewest errors wins.
float chooseAgreement(const std::vector<View>& views, const MeshParams& p, const float* candidates, int nc, int threads) {
    const int N = 112, size = 160, margin = 3;
    const float half = p.radius * 1.6f;
    const float cell = 2 * half / (N - 1);
    const Vec3 origin{p.center.x - half, p.center.y - half, p.center.z - half};
    const float floorY = p.floorY + 0.5f * cell;
    std::vector<uint8_t> level(static_cast<size_t>(N) * N * N, 0);  // bit c set = inside at candidate c
    parallelFor(N * N * N, threads, 512, [&](int idx, int) {
        const int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
        const Vec3 q{origin.x + i * cell, origin.y + j * cell, origin.z + k * cell};
        if (q.y < floorY || dot(sub(q, p.center), sub(q, p.center)) > half * half) return;
        float values[256];
        int count = 0;
        for (const View& v : views) {
            float u, w, z;
            bool inFront = projectPoint(v.cam, q, u, w, z);
            if (v.partial && (!inFront || u < 0 || w < 0 || u > v.cam.width - 1 || w > v.cam.height - 1)) continue;
            if (count < 256) values[count++] = inFront ? sampleAlpha(v, u, w) : 0.0f;
        }
        if (count == 0) return;
        std::sort(values, values + count);
        uint8_t bits = 0;
        for (int c = 0; c < nc; ++c) {
            const int kth = std::clamp(static_cast<int>((1 - candidates[c]) * count), 0, count - 1);
            if (values[kth] > 0.5f) bits |= static_cast<uint8_t>(1u << c);
        }
        level[idx] = bits;
    });
    // Mask of each view at the coverage size, and its grown copy (for the outside error).
    const size_t nv = views.size();
    std::vector<std::vector<uint8_t>> mask(nv), maskGrown(nv);
    parallelFor(static_cast<int>(nv), threads, 1, [&](int vi, int) {
        const View& v = views[vi];
        mask[vi].assign(static_cast<size_t>(size) * size, 0);
        if (v.cam.width <= 1 || v.cam.height <= 1) return;
        const float sx = static_cast<float>(size) / v.cam.width, sy = static_cast<float>(size) / v.cam.height;
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                mask[vi][static_cast<size_t>(y) * size + x] = sampleAlpha(v, (x + 0.5f) / sx - 0.5f, (y + 0.5f) / sy - 0.5f) > 0.5f;
        maskGrown[vi] = mask[vi];
        grow(maskGrown[vi], size, size, margin);
    });
    float best = candidates[0];
    double bestError = std::numeric_limits<double>::infinity();
    for (int c = 0; c < nc; ++c) {
        std::vector<uint8_t> occupied(level.size());
        long n = 0;
        for (size_t idx = 0; idx < level.size(); ++idx) n += occupied[idx] = (level[idx] >> c) & 1;
        if (n == 0) continue;
        std::vector<long> perView(nv, 0), unexplainedView(nv, 0), outsideView(nv, 0);
        parallelFor(static_cast<int>(nv), threads, 1, [&](int vi, int) {
            std::vector<uint8_t> covered = coverage(occupied, N, origin, cell, views[vi].cam, size);
            std::vector<uint8_t> coveredGrown = covered;
            grow(coveredGrown, size, size, margin);
            long a = 0, b = 0;
            for (size_t px = 0; px < covered.size(); ++px) {
                if (mask[vi][px] && !coveredGrown[px]) ++a;
                if (covered[px] && !maskGrown[vi][px]) ++b;
            }
            unexplainedView[vi] = a;
            outsideView[vi] = b;
            perView[vi] = a + b;
        });
        // Robust total: the views with the most errors are left out (their masks are the likely
        // culprits, whatever the hull), so a few bad cut-outs cannot decide.
        std::sort(perView.begin(), perView.end());
        const size_t kept = std::max<size_t>(1, nv - nv / 5);
        double error = 0;
        for (size_t i = 0; i < kept; ++i) error += static_cast<double>(perView[i]);
        long ua = 0, ob = 0;
        for (size_t i = 0; i < nv; ++i) {
            ua += unexplainedView[i];
            ob += outsideView[i];
        }
        std::fprintf(stderr, "agreement %.2f: unexplained %ld, outside %ld, robust error %.0f\n", candidates[c], ua, ob, error);
        if (error < bestError) {
            bestError = error;
            best = candidates[c];
        }
    }
    return best;
}

}  // namespace

SurfacePoints readSplatSurface(const std::string& path, float minOpacity) {
    SurfacePoints out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    char line[512];
    long count = -1;
    std::vector<std::string> props;
    bool binary = false, ok = false;
    while (std::fgets(line, sizeof(line), f)) {
        std::string l(line);
        while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
        if (l.rfind("format binary_little_endian", 0) == 0) binary = true;
        else if (l.rfind("element vertex ", 0) == 0) count = std::atol(l.c_str() + 15);
        else if (l.rfind("element ", 0) == 0) break;  // only a file holding just the vertex element is read
        else if (l.rfind("property float ", 0) == 0) props.push_back(l.substr(15));
        else if (l.rfind("property ", 0) == 0) break;  // unexpected type: give up
        else if (l == "end_header") { ok = true; break; }
    }
    auto find = [&](const char* name) {
        for (size_t i = 0; i < props.size(); ++i)
            if (props[i] == name) return static_cast<int>(i);
        return -1;
    };
    const int ix = find("x"), iy = find("y"), iz = find("z"), io = find("opacity");
    const int is0 = find("scale_0"), is1 = find("scale_1"), is2 = find("scale_2");
    if (!ok || !binary || count <= 0 || count > 20000000 || ix < 0 || iy < 0 || iz < 0 || io < 0 || is0 < 0 || is1 < 0 || is2 < 0) {
        std::fclose(f);
        return out;
    }
    std::vector<float> row(props.size());
    for (long n = 0; n < count; ++n) {
        if (std::fread(row.data(), sizeof(float), row.size(), f) != row.size()) break;
        const float opacity = 1.f / (1.f + std::exp(-row[io]));
        if (!(opacity >= minOpacity)) continue;  // also drops NaN
        const float r = 2.f * std::exp(std::max({row[is0], row[is1], row[is2]}));
        const Vec3 c{row[ix], row[iy], row[iz]};
        if (!std::isfinite(r) || !std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z)) continue;
        out.center.push_back(c);
        out.radius.push_back(std::min(r, 0.01f));
    }
    std::fclose(f);
    return out;
}


Mesh buildMesh(const std::vector<View>& inputViews, const MeshParams& params, int threads) {
    MeshParams p = params;
    // Tolerant hull: vote on masks with their thin cracks closed, at an agreement chosen per scan.
    std::vector<View> closedViews;
    if (p.autoAgreement) {
        closedViews.resize(inputViews.size());
        parallelFor(static_cast<int>(inputViews.size()), threads, 1, [&](int i, int) { closedViews[i] = votingView(inputViews[i]); });
    }
    const std::vector<View>& views = p.autoAgreement ? closedViews : inputViews;
    if (p.autoAgreement && !views.empty()) {
        static const float kCandidates[] = {0.85f, 0.8f, 0.75f, 0.7f, 0.65f};
        p.agreement = chooseAgreement(views, p, kCandidates, 5, threads);
        std::fprintf(stderr, "tolerant hull: agreement %.2f\n", p.agreement);
    }
    const int N = p.resolution;
    const float half = p.radius * 1.6f;
    const float cell = 2 * half / (N - 1);
    const Vec3 origin{p.center.x - half, p.center.y - half, p.center.z - half};
    auto gridPoint = [&](int i, int j, int k) { return Vec3{origin.x + i * cell, origin.y + j * cell, origin.z + k * cell}; };

    // 1. Robust visual hull: a point is inside when nearly all views see it inside the silhouette.
    // Out-of-frame counts as outside, as views are framed around the whole object; close-ups only
    // show part of it, so they abstain there (and behind the camera).
    std::vector<float> field(N * N * N, 0.0f);
    const float floorY = p.floorY + 0.5f * cell;
    parallelFor(N * N * N, threads, 512, [&](int idx, int) {
        int i = idx % N, j = (idx / N) % N, k = idx / (N * N);
        if (i == 0 || j == 0 || k == 0 || i == N - 1 || j == N - 1 || k == N - 1) return;
        Vec3 q = gridPoint(i, j, k);
        if (q.y < floorY) return;
        if (dot(sub(q, p.center), sub(q, p.center)) > half * half) return;
        float values[256];
        int count = 0;
        for (const View& v : views) {
            float u, w, z;
            bool inFront = projectPoint(v.cam, q, u, w, z);
            if (v.partial && (!inFront || u < 0 || w < 0 || u > v.cam.width - 1 || w > v.cam.height - 1)) continue;
            float a = inFront ? sampleAlpha(v, u, w) : 0.0f;
            if (count < 256) values[count++] = a;
        }
        if (count == 0) return;
        int kth = std::clamp(static_cast<int>((1 - p.agreement) * count), 0, count - 1);
        std::nth_element(values, values + kth, values + count);
        field[idx] = values[kth];
    });

    // 1b. Optional carving by the splat surface: a voxel is free space when, in enough views,
    // the splat's nearest surface along the pixel's ray lies clearly behind it.
    if (p.surface && !p.surface->center.empty() && !views.empty()) carveBySurface(field, N, origin, cell, views, *p.surface, threads);
    // 1c. Optional hollows from multi-view depth, on the original photos and masks.
    if (p.multiView && inputViews.size() >= 3) carveByMultiView(field, N, origin, cell, p.radius, inputViews, threads);
    closedViews.clear();
    closedViews.shrink_to_fit();  // the colour pass below uses the original views

    // 2. Surface nets: one vertex per cell crossing the 0.5 level, one quad per crossing edge.
    Mesh m;
    const int C = N - 1;
    std::vector<int> cellVertex(C * C * C, -1);
    auto f = [&](int i, int j, int k) { return field[i + j * N + k * N * N]; };
    const float iso = 0.5f;
    for (int k = 0; k < C; ++k)
        for (int j = 0; j < C; ++j)
            for (int i = 0; i < C; ++i) {
                float vals[8];
                int mask = 0;
                for (int c = 0; c < 8; ++c) {
                    vals[c] = f(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1));
                    if (vals[c] > iso) mask |= 1 << c;
                }
                if (mask == 0 || mask == 255) continue;
                Vec3 sum{0, 0, 0};
                int crossings = 0;
                for (int a = 0; a < 8; ++a)
                    for (int axis = 0; axis < 3; ++axis) {
                        int b = a | (1 << axis);
                        if (b == a) continue;
                        bool ia = (mask >> a) & 1, ib = (mask >> b) & 1;
                        if (ia == ib) continue;
                        float t = (iso - vals[a]) / (vals[b] - vals[a]);
                        Vec3 pa{static_cast<float>(a & 1), static_cast<float>((a >> 1) & 1), static_cast<float>((a >> 2) & 1)};
                        Vec3 pb{static_cast<float>(b & 1), static_cast<float>((b >> 1) & 1), static_cast<float>((b >> 2) & 1)};
                        sum = add(sum, add(pa, mul(sub(pb, pa), t)));
                        crossings++;
                    }
                Vec3 local = mul(sum, 1.0f / crossings);
                cellVertex[i + j * C + k * C * C] = static_cast<int>(m.position.size());
                m.position.push_back(add(gridPoint(i, j, k), mul(local, cell)));
            }
    auto cellAt = [&](int i, int j, int k) -> int {
        if (i < 0 || j < 0 || k < 0 || i >= C || j >= C || k >= C) return -1;
        return cellVertex[i + j * C + k * C * C];
    };
    for (int k = 1; k < N - 1; ++k)
        for (int j = 1; j < N - 1; ++j)
            for (int i = 1; i < N - 1; ++i) {
                bool inside0 = f(i, j, k) > iso;
                for (int axis = 0; axis < 3; ++axis) {
                    int i1 = i + (axis == 0), j1 = j + (axis == 1), k1 = k + (axis == 2);
                    if (i1 >= N || j1 >= N || k1 >= N) continue;
                    bool inside1 = f(i1, j1, k1) > iso;
                    if (inside0 == inside1) continue;
                    // The four cells around this edge.
                    int q[4];
                    if (axis == 0) {
                        q[0] = cellAt(i, j - 1, k - 1); q[1] = cellAt(i, j, k - 1); q[2] = cellAt(i, j, k); q[3] = cellAt(i, j - 1, k);
                    } else if (axis == 1) {
                        q[0] = cellAt(i - 1, j, k - 1); q[1] = cellAt(i - 1, j, k); q[2] = cellAt(i, j, k); q[3] = cellAt(i, j, k - 1);
                    } else {
                        q[0] = cellAt(i - 1, j - 1, k); q[1] = cellAt(i, j - 1, k); q[2] = cellAt(i, j, k); q[3] = cellAt(i - 1, j, k);
                    }
                    if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[3] < 0) continue;
                    Vec3 outward{0, 0, 0};
                    float s = inside0 ? 1.0f : -1.0f;  // field decreases outward
                    if (axis == 0) outward.x = s; else if (axis == 1) outward.y = s; else outward.z = s;
                    uint32_t a = q[0], b = q[1], c = q[2], d = q[3];
                    Vec3 n = cross(sub(m.position[b], m.position[a]), sub(m.position[c], m.position[a]));
                    if (dot(n, outward) < 0) std::swap(b, d);
                    m.index.insert(m.index.end(), {a, b, c, a, c, d});
                }
            }

    // 3. Drop loose specks, then smooth away the voxel steps, keeping the volume (Taubin).
    removeSmallParts(m, 0.02f);
    taubinSmooth(m, 8);
    computeNormals(m);

    // 4. Colour: each vertex takes the photos that face it best and actually see it.
    const int depthSize = 256;
    std::vector<std::vector<float>> depths(inputViews.size());
    parallelFor(static_cast<int>(inputViews.size()), threads, 1, [&](int vi, int) {
        depths[vi] = depthMap(m, inputViews[vi].cam, depthSize);
    });
    std::vector<Vec3> centers(inputViews.size());
    for (size_t vi = 0; vi < inputViews.size(); ++vi) centers[vi] = cameraCenter(inputViews[vi].cam);
    m.color.assign(m.position.size() * 4, 255);
    const float depthTolerance = 2.5f * cell;
    parallelFor(static_cast<int>(m.position.size()), threads, 256, [&](int vtx, int) {
        const Vec3 q = m.position[vtx];
        const Vec3 n = m.normal[vtx];
        struct Sample { float w, rgb[3]; };
        Sample best[3] = {{0, {0, 0, 0}}, {0, {0, 0, 0}}, {0, {0, 0, 0}}};
        for (size_t vi = 0; vi < inputViews.size(); ++vi) {
            const View& v = inputViews[vi];
            float facing = dot(n, normalize(sub(centers[vi], q)));
            if (facing <= 0.2f) continue;
            float u, w, z;
            if (!projectPoint(v.cam, q, u, w, z)) continue;
            if (u < 1 || w < 1 || u > v.cam.width - 2 || w > v.cam.height - 2) continue;
            const float s = static_cast<float>(depthSize) / v.cam.width;
            int dx = std::min(depthSize - 1, static_cast<int>(u * s)), dy = std::min(depthSize - 1, static_cast<int>(w * s));
            if (z > depths[vi][dy * depthSize + dx] + depthTolerance) continue;
            if (sampleAlpha(v, u, w) < 0.6f) continue;  // edge pixels mix in the white background
            float weight = facing * facing * facing * facing;
            if (weight <= best[2].w) continue;
            Sample smp{weight, {0, 0, 0}};
            sampleColor(v, u, w, smp.rgb);
            int pos = 2;
            while (pos > 0 && best[pos - 1].w < weight) {
                best[pos] = best[pos - 1];
                pos--;
            }
            best[pos] = smp;
        }
        float total = best[0].w + best[1].w + best[2].w;
        if (total <= 0) {
            m.color[vtx * 4] = m.color[vtx * 4 + 1] = m.color[vtx * 4 + 2] = 128;
            return;
        }
        for (int ch = 0; ch < 3; ++ch) {
            float c = (best[0].w * best[0].rgb[ch] + best[1].w * best[1].rgb[ch] + best[2].w * best[2].rgb[ch]) / total;
            m.color[vtx * 4 + ch] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, c + 0.5f)));
        }
    });
    // Vertices nobody saw (underside): borrow the colour of seen neighbours.
    std::vector<uint8_t> seen(m.position.size(), 0);
    for (size_t i = 0; i < m.position.size(); ++i)
        seen[i] = !(m.color[i * 4] == 128 && m.color[i * 4 + 1] == 128 && m.color[i * 4 + 2] == 128);
    for (int pass = 0; pass < 30; ++pass) {
        bool changed = false;
        for (size_t t = 0; t + 2 < m.index.size(); t += 3)
            for (int e = 0; e < 3; ++e) {
                uint32_t a = m.index[t + e], b = m.index[t + (e + 1) % 3];
                if (seen[a] && !seen[b]) {
                    std::memcpy(&m.color[b * 4], &m.color[a * 4], 3);
                    seen[b] = 2;
                    changed = true;
                }
            }
        if (!changed) break;
    }
    return m;
}

bool writeGlb(const Mesh& m, float floorY, const std::string& path) {
    const size_t nv = m.position.size(), ni = m.index.size();
    if (nv == 0 || ni == 0) return false;
    float cx = 0, cz = 0;
    for (const auto& p : m.position) {
        cx += p.x;
        cz += p.z;
    }
    cx /= nv;
    cz /= nv;
    std::vector<float> pos(nv * 3);
    float mn[3] = {1e9f, 1e9f, 1e9f}, mx[3] = {-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i < nv; ++i) {
        float v[3] = {m.position[i].x - cx, m.position[i].y - floorY, m.position[i].z - cz};
        for (int k = 0; k < 3; ++k) {
            pos[i * 3 + k] = v[k];
            mn[k] = std::min(mn[k], v[k]);
            mx[k] = std::max(mx[k], v[k]);
        }
    }
    const size_t posBytes = nv * 12, nrmBytes = nv * 12, colBytes = nv * 4, idxBytes = ni * 4;
    const size_t binSize = posBytes + nrmBytes + colBytes + idxBytes;
    char json[4096];
    std::snprintf(json, sizeof(json),
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Pict2Obj\"},"
        "\"extensionsUsed\":[\"KHR_materials_unlit\"],"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0,\"name\":\"objet\"}],"
        "\"materials\":[{\"name\":\"photo\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,1],"
        "\"metallicFactor\":0,\"roughnessFactor\":0.9},\"extensions\":{\"KHR_materials_unlit\":{}}}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2},"
        "\"indices\":3,\"material\":0}]}],"
        "\"buffers\":[{\"byteLength\":%zu}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34963}],"
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\","
        "\"min\":[%g,%g,%g],\"max\":[%g,%g,%g]},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5121,\"normalized\":true,\"count\":%zu,\"type\":\"VEC4\"},"
        "{\"bufferView\":3,\"componentType\":5125,\"count\":%zu,\"type\":\"SCALAR\"}]}",
        binSize, posBytes, posBytes, nrmBytes, posBytes + nrmBytes, colBytes, posBytes + nrmBytes + colBytes,
        idxBytes, nv, mn[0], mn[1], mn[2], mx[0], mx[1], mx[2], nv, nv, ni);
    std::string js(json);
    while (js.size() % 4) js.push_back(' ');
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, fp); };
    u32(0x46546C67);  // "glTF"
    u32(2);
    u32(static_cast<uint32_t>(12 + 8 + js.size() + 8 + binSize));
    u32(static_cast<uint32_t>(js.size()));
    u32(0x4E4F534A);  // "JSON"
    std::fwrite(js.data(), 1, js.size(), fp);
    u32(static_cast<uint32_t>(binSize));
    u32(0x004E4942);  // "BIN\0"
    std::fwrite(pos.data(), 4, nv * 3, fp);
    std::fwrite(m.normal.data(), 12, nv, fp);
    std::fwrite(m.color.data(), 1, nv * 4, fp);
    std::fwrite(m.index.data(), 4, ni, fp);
    bool ok = std::ferror(fp) == 0;
    std::fclose(fp);
    return ok;
}

}  // namespace gs
