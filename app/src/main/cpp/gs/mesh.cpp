#include "mesh.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace gs {

namespace {

template <typename F>
void parallelFor(int n, int threads, int chunk, F fn) {
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = std::max(1, std::min(threads, (n + chunk - 1) / chunk));
    std::atomic<int> next{0};
    auto work = [&](int worker) {
        for (;;) {
            int start = next.fetch_add(chunk);
            if (start >= n) break;
            int end = std::min(n, start + chunk);
            for (int i = start; i < end; ++i) fn(i, worker);
        }
    };
    std::vector<std::thread> pool;
    for (int w = 1; w < threads; ++w) pool.emplace_back(work, w);
    work(0);
    for (auto& t : pool) t.join();
}

inline Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 mul(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline Vec3 normalize(Vec3 a) {
    float n = std::sqrt(dot(a, a));
    return n > 0 ? mul(a, 1 / n) : Vec3{0, 1, 0};
}

// Camera-space point and pixel of a world point. Returns false behind the camera.
inline bool projectPoint(const Camera& c, Vec3 p, float& u, float& v, float& z) {
    float x = c.R[0] * p.x + c.R[1] * p.y + c.R[2] * p.z + c.t[0];
    float y = c.R[3] * p.x + c.R[4] * p.y + c.R[5] * p.z + c.t[1];
    z = c.R[6] * p.x + c.R[7] * p.y + c.R[8] * p.z + c.t[2];
    if (z < 1e-3f) return false;
    u = c.A[0] * x / z + c.A[1] * y / z + c.A[2];
    v = c.A[3] * x / z + c.A[4] * y / z + c.A[5];
    return true;
}

inline Vec3 cameraCenter(const Camera& c) {
    return {-(c.R[0] * c.t[0] + c.R[3] * c.t[1] + c.R[6] * c.t[2]),
            -(c.R[1] * c.t[0] + c.R[4] * c.t[1] + c.R[7] * c.t[2]),
            -(c.R[2] * c.t[0] + c.R[5] * c.t[1] + c.R[8] * c.t[2])};
}

float sampleAlpha(const View& v, float u, float w) {
    const int W = v.cam.width, H = v.cam.height;
    if (u < 0 || w < 0 || u > W - 1 || w > H - 1) return 0;
    int x0 = static_cast<int>(u), y0 = static_cast<int>(w);
    int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    float fx = u - x0, fy = w - y0;
    float a = v.alpha[y0 * W + x0] * (1 - fx) + v.alpha[y0 * W + x1] * fx;
    float b = v.alpha[y1 * W + x0] * (1 - fx) + v.alpha[y1 * W + x1] * fx;
    return (a * (1 - fy) + b * fy) / 255.0f;
}

void sampleColor(const View& v, float u, float w, float* rgb) {
    const int W = v.cam.width, H = v.cam.height;
    u = std::min(std::max(u, 0.0f), W - 1.001f);
    w = std::min(std::max(w, 0.0f), H - 1.001f);
    int x0 = static_cast<int>(u), y0 = static_cast<int>(w);
    float fx = u - x0, fy = w - y0;
    for (int ch = 0; ch < 3; ++ch) {
        float a = v.rgb[(y0 * W + x0) * 3 + ch] * (1 - fx) + v.rgb[(y0 * W + x0 + 1) * 3 + ch] * fx;
        float b = v.rgb[((y0 + 1) * W + x0) * 3 + ch] * (1 - fx) + v.rgb[((y0 + 1) * W + x0 + 1) * 3 + ch] * fx;
        rgb[ch] = a * (1 - fy) + b * fy;
    }
}

// Per-view depth of the mesh, for visibility tests when colouring.
std::vector<float> depthMap(const Mesh& m, const Camera& cam, int size) {
    std::vector<float> depth(size * size, 1e9f);
    const float s = static_cast<float>(size) / cam.width;
    const size_t tris = m.index.size() / 3;
    for (size_t t = 0; t < tris; ++t) {
        float u[3], v[3], z[3];
        bool ok = true;
        for (int k = 0; k < 3; ++k) {
            ok &= projectPoint(cam, m.position[m.index[t * 3 + k]], u[k], v[k], z[k]);
            u[k] *= s;
            v[k] *= s;
        }
        if (!ok) continue;
        float area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]);
        if (std::fabs(area) < 1e-9f) continue;
        int x0 = std::max(0, static_cast<int>(std::floor(std::min({u[0], u[1], u[2]}))));
        int x1 = std::min(size - 1, static_cast<int>(std::ceil(std::max({u[0], u[1], u[2]}))));
        int y0 = std::max(0, static_cast<int>(std::floor(std::min({v[0], v[1], v[2]}))));
        int y1 = std::min(size - 1, static_cast<int>(std::ceil(std::max({v[0], v[1], v[2]}))));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                float px = x + 0.5f, py = y + 0.5f;
                float w0 = ((u[1] - px) * (v[2] - py) - (u[2] - px) * (v[1] - py)) / area;
                float w1 = ((u[2] - px) * (v[0] - py) - (u[0] - px) * (v[2] - py)) / area;
                float w2 = 1 - w0 - w1;
                if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                float d = w0 * z[0] + w1 * z[1] + w2 * z[2];
                float& cur = depth[y * size + x];
                if (d < cur) cur = d;
            }
    }
    return depth;
}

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

}  // namespace

Mesh buildMesh(const std::vector<View>& views, const MeshParams& p, int threads) {
    const int N = p.resolution;
    const float half = p.radius * 1.6f;
    const float cell = 2 * half / (N - 1);
    const Vec3 origin{p.center.x - half, p.center.y - half, p.center.z - half};
    auto gridPoint = [&](int i, int j, int k) { return Vec3{origin.x + i * cell, origin.y + j * cell, origin.z + k * cell}; };

    // 1. Robust visual hull: a point is inside when nearly all views see it inside the silhouette.
    // Out-of-frame counts as outside: views are framed around the whole object.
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
            float a = projectPoint(v.cam, q, u, w, z) ? sampleAlpha(v, u, w) : 0.0f;
            if (count < 256) values[count++] = a;
        }
        if (count == 0) return;
        int kth = static_cast<int>((1 - p.agreement) * count);
        std::nth_element(values, values + kth, values + count);
        field[idx] = values[kth];
    });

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

    // 3. Smooth away the voxel steps, keep the volume (Taubin).
    taubinSmooth(m, 8);
    computeNormals(m);

    // 4. Colour: each vertex takes the photos that face it best and actually see it.
    const int depthSize = 256;
    std::vector<std::vector<float>> depths(views.size());
    parallelFor(static_cast<int>(views.size()), threads, 1, [&](int vi, int) {
        depths[vi] = depthMap(m, views[vi].cam, depthSize);
    });
    std::vector<Vec3> centers(views.size());
    for (size_t vi = 0; vi < views.size(); ++vi) centers[vi] = cameraCenter(views[vi].cam);
    m.color.assign(m.position.size() * 4, 255);
    const float depthTolerance = 2.5f * cell;
    parallelFor(static_cast<int>(m.position.size()), threads, 256, [&](int vtx, int) {
        const Vec3 q = m.position[vtx];
        const Vec3 n = m.normal[vtx];
        struct Sample { float w, rgb[3]; };
        Sample best[3] = {{0, {0, 0, 0}}, {0, {0, 0, 0}}, {0, {0, 0, 0}}};
        for (size_t vi = 0; vi < views.size(); ++vi) {
            const View& v = views[vi];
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
