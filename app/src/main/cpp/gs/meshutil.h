// Small geometry helpers shared by the mesh builder and the texturer.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

#include "mesh.h"

namespace gs {
namespace meshutil {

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

inline float sampleAlpha(const View& v, float u, float w) {
    const int W = v.cam.width, H = v.cam.height;
    if (W <= 0 || H <= 0 || v.alpha.size() < static_cast<size_t>(W) * H) return 0;  // no or broken mask
    if (u < 0 || w < 0 || u > W - 1 || w > H - 1) return 0;
    int x0 = static_cast<int>(u), y0 = static_cast<int>(w);
    int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    float fx = u - x0, fy = w - y0;
    float a = v.alpha[y0 * W + x0] * (1 - fx) + v.alpha[y0 * W + x1] * fx;
    float b = v.alpha[y1 * W + x0] * (1 - fx) + v.alpha[y1 * W + x1] * fx;
    return (a * (1 - fy) + b * fy) / 255.0f;
}

inline void sampleColor(const View& v, float u, float w, float* rgb) {
    const int W = v.cam.width, H = v.cam.height;
    if (W <= 0 || H <= 0 || v.rgb.size() < static_cast<size_t>(W) * H * 3) {
        rgb[0] = rgb[1] = rgb[2] = 255.f;
        return;
    }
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
inline std::vector<float> depthMap(const Mesh& m, const Camera& cam, int size) {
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

}  // namespace meshutil
}  // namespace gs
