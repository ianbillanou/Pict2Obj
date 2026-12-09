#include "gs.h"
#include "mesh.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace gs {

namespace {

constexpr int TILE = 16;
constexpr float SH_C1 = 0.4886025119029199f;
#ifdef GS_EXACT_FOR_TESTS
// Removes the cut-offs so finite differences match the analytic gradient.
constexpr float ALPHA_MIN = 1e-9f;
constexpr float RADIUS_SIGMAS = 7.0f;
#else
constexpr float ALPHA_MIN = 1.0f / 255.0f;
constexpr float RADIUS_SIGMAS = 3.0f;
#endif
constexpr float ALPHA_MAX = 0.99f;
constexpr float T_MIN = 1e-4f;
constexpr float COV_BLUR = 0.3f;

int threadCount(int requested) {
    if (requested > 0) return requested;
    unsigned n = std::thread::hardware_concurrency();
    return n == 0 ? 4 : static_cast<int>(n);
}

// Runs fn(i, worker) for i in [0, n) on `threads` workers with dynamic scheduling.
template <typename F>
void parallelFor(int n, int threads, int chunk, F fn) {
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
    if (threads == 1) {
        work(0);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (int w = 1; w < threads; ++w) pool.emplace_back(work, w);
    work(0);
    for (auto& t : pool) t.join();
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float logit(float p) { return std::log(p / (1.0f - p)); }

void quatToRot(const float* r, float* R) {
    float n = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
    float w = r[0] / n, x = r[1] / n, y = r[2] / n, z = r[3] / n;
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z);     R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y);     R[7] = 2 * (y * z + w * x);     R[8] = 1 - 2 * (x * x + y * y);
}

// C = A · B (3×3 row-major)
void mul33(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
}
// C = A · Bᵀ
void mul33T(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            C[i * 3 + j] = A[i * 3] * B[j * 3] + A[i * 3 + 1] * B[j * 3 + 1] + A[i * 3 + 2] * B[j * 3 + 2];
}
// C = Aᵀ · B
void mulT33(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            C[i * 3 + j] = A[i] * B[j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j];
}

// Σ = R S Sᵀ Rᵀ, returned with M = R S.
void covariance(const Gaussians& g, size_t i, float* Rq, float* M, float* cov) {
    quatToRot(&g.rot[4 * i], Rq);
    float s[3] = {std::exp(g.logScale[i].x), std::exp(g.logScale[i].y), std::exp(g.logScale[i].z)};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) M[r * 3 + c] = Rq[r * 3 + c] * s[c];
    mul33T(M, M, cov);
}

void cameraCenter(const Camera& cam, float* c) {
    for (int i = 0; i < 3; ++i) c[i] = -(cam.R[i] * cam.t[0] + cam.R[3 + i] * cam.t[1] + cam.R[6 + i] * cam.t[2]);
}

struct Projected {
    float u, v;
    float conic[3];
    float depth;
    float opacity;
    float color[3];
    float pre[3];  // colour before the sigmoid, for the backward pass
    float dir[3];  // viewing direction used for SH
    int tx0, ty0, tx1, ty1;
    bool valid;
};

void project(const Gaussians& g, size_t i, const Camera& cam, const float* camCenter, Projected& p) {
    p.valid = false;
    const Vec3& m = g.mean[i];
    float x = cam.R[0] * m.x + cam.R[1] * m.y + cam.R[2] * m.z + cam.t[0];
    float y = cam.R[3] * m.x + cam.R[4] * m.y + cam.R[5] * m.z + cam.t[1];
    float z = cam.R[6] * m.x + cam.R[7] * m.y + cam.R[8] * m.z + cam.t[2];
    if (z < 0.01f) return;
    const float* A = cam.A;
    float xn = x / z, yn = y / z;
    p.u = A[0] * xn + A[1] * yn + A[2];
    p.v = A[3] * xn + A[4] * yn + A[5];

    float Rq[9], M[9], cov[9];
    covariance(g, i, Rq, M, cov);
    float Jn[6] = {1 / z, 0, -x / (z * z), 0, 1 / z, -y / (z * z)};
    float J[6];  // A2 · Jn
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) J[r * 3 + c] = A[r * 3] * Jn[c] + A[r * 3 + 1] * Jn[3 + c];
    float T[6];  // J · W
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c)
            T[r * 3 + c] = J[r * 3] * cam.R[c] + J[r * 3 + 1] * cam.R[3 + c] + J[r * 3 + 2] * cam.R[6 + c];
    float TC[6];
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c)
            TC[r * 3 + c] = T[r * 3] * cov[c] + T[r * 3 + 1] * cov[3 + c] + T[r * 3 + 2] * cov[6 + c];
    float a = TC[0] * T[0] + TC[1] * T[1] + TC[2] * T[2] + COV_BLUR;
    float b = TC[0] * T[3] + TC[1] * T[4] + TC[2] * T[5];
    float c = TC[3] * T[3] + TC[4] * T[4] + TC[5] * T[5] + COV_BLUR;
    float det = a * c - b * b;
    if (det <= 0) return;
    p.conic[0] = c / det;
    p.conic[1] = -b / det;
    p.conic[2] = a / det;
    float mid = 0.5f * (a + c);
    float lambda = mid + std::sqrt(std::max(0.1f, mid * mid - det));
    float radius = std::ceil(RADIUS_SIGMAS * std::sqrt(lambda));
    p.tx0 = std::max(0, static_cast<int>((p.u - radius) / TILE));
    p.ty0 = std::max(0, static_cast<int>((p.v - radius) / TILE));
    p.tx1 = std::min((cam.width + TILE - 1) / TILE, static_cast<int>((p.u + radius) / TILE) + 1);
    p.ty1 = std::min((cam.height + TILE - 1) / TILE, static_cast<int>((p.v + radius) / TILE) + 1);
    if (p.tx0 >= p.tx1 || p.ty0 >= p.ty1) return;

    p.depth = z;
    p.opacity = sigmoid(g.opacityRaw[i]);
    float d[3] = {m.x - camCenter[0], m.y - camCenter[1], m.z - camCenter[2]};
    float dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for (int k = 0; k < 3; ++k) p.dir[k] = d[k] / dn;
    // Degree-1 SH basis: C1·(-y, z, -x)
    float basis[3] = {-SH_C1 * p.dir[1], SH_C1 * p.dir[2], -SH_C1 * p.dir[0]};
    const float* sh = &g.sh1[9 * i];
    float dc[3] = {g.colorRaw[i].x, g.colorRaw[i].y, g.colorRaw[i].z};
    for (int ch = 0; ch < 3; ++ch) {
        p.pre[ch] = dc[ch] + basis[0] * sh[ch] + basis[1] * sh[3 + ch] + basis[2] * sh[6 + ch];
        p.color[ch] = sigmoid(p.pre[ch]);
    }
    p.valid = true;
}

struct Frame {
    int width, height, tilesX, tilesY;
    std::vector<Projected> proj;
    std::vector<int> tileStart;   // tilesX*tilesY + 1
    std::vector<int> tileList;    // gaussian ids, sorted by depth inside each tile
    std::vector<float> finalT;
    std::vector<int> lastCount;   // number of list entries processed per pixel
};

void rasterizeForward(const Gaussians& g, const Camera& cam, const float bg[3], int threads, Frame& f,
                      RenderOutput& out) {
    const int n = static_cast<int>(g.size());
    f.width = cam.width;
    f.height = cam.height;
    f.tilesX = (cam.width + TILE - 1) / TILE;
    f.tilesY = (cam.height + TILE - 1) / TILE;
    const int tiles = f.tilesX * f.tilesY;
    f.proj.resize(n);
    float camCenter[3];
    cameraCenter(cam, camCenter);
    parallelFor(n, threads, 1024, [&](int i, int) { project(g, i, cam, camCenter, f.proj[i]); });

    std::vector<int> counts(tiles + 1, 0);
    for (int i = 0; i < n; ++i) {
        const Projected& p = f.proj[i];
        if (!p.valid) continue;
        for (int ty = p.ty0; ty < p.ty1; ++ty)
            for (int tx = p.tx0; tx < p.tx1; ++tx) counts[ty * f.tilesX + tx]++;
    }
    f.tileStart.assign(tiles + 1, 0);
    for (int t = 0; t < tiles; ++t) f.tileStart[t + 1] = f.tileStart[t] + counts[t];
    f.tileList.resize(f.tileStart[tiles]);
    std::vector<int> fill(f.tileStart.begin(), f.tileStart.end() - 1);
    for (int i = 0; i < n; ++i) {
        const Projected& p = f.proj[i];
        if (!p.valid) continue;
        for (int ty = p.ty0; ty < p.ty1; ++ty)
            for (int tx = p.tx0; tx < p.tx1; ++tx) f.tileList[fill[ty * f.tilesX + tx]++] = i;
    }
    parallelFor(tiles, threads, 4, [&](int t, int) {
        std::sort(f.tileList.begin() + f.tileStart[t], f.tileList.begin() + f.tileStart[t + 1],
                  [&](int a, int b) { return f.proj[a].depth < f.proj[b].depth; });
    });

    const int pixels = cam.width * cam.height;
    out.rgb.assign(pixels * 3, 0.0f);
    out.alpha.assign(pixels, 0.0f);
    f.finalT.assign(pixels, 1.0f);
    f.lastCount.assign(pixels, 0);
    parallelFor(tiles, threads, 1, [&](int t, int) {
        int tx = t % f.tilesX, ty = t / f.tilesX;
        int x0 = tx * TILE, y0 = ty * TILE;
        int x1 = std::min(cam.width, x0 + TILE), y1 = std::min(cam.height, y0 + TILE);
        int begin = f.tileStart[t], end = f.tileStart[t + 1];
        for (int py = y0; py < y1; ++py) {
            for (int px = x0; px < x1; ++px) {
                float T = 1.0f, C[3] = {0, 0, 0};
                int last = 0;
                for (int k = begin; k < end; ++k) {
                    const Projected& p = f.proj[f.tileList[k]];
                    float dx = p.u - px, dy = p.v - py;
                    float power = -0.5f * (p.conic[0] * dx * dx + p.conic[2] * dy * dy) - p.conic[1] * dx * dy;
                    if (power > 0) continue;
                    float alpha = std::min(ALPHA_MAX, p.opacity * std::exp(power));
                    if (alpha < ALPHA_MIN) continue;
                    float nextT = T * (1 - alpha);
                    if (nextT < T_MIN) break;
                    for (int ch = 0; ch < 3; ++ch) C[ch] += p.color[ch] * alpha * T;
                    T = nextT;
                    last = k - begin + 1;
                }
                int pi = py * cam.width + px;
                f.finalT[pi] = T;
                f.lastCount[pi] = last;
                out.alpha[pi] = 1 - T;
                for (int ch = 0; ch < 3; ++ch) out.rgb[pi * 3 + ch] = C[ch] + T * bg[ch];
            }
        }
    });
}

// Per-gaussian gradients of 2D quantities, accumulated per worker.
struct Grad2D {
    float u, v, conic[3], opacity, color[3];
};

void rasterizeBackward(const Frame& f, const float bg[3], const std::vector<float>& dRgb,
                       const std::vector<float>& dAlpha, int threads, std::vector<std::vector<Grad2D>>& perWorker) {
    const int tiles = f.tilesX * f.tilesY;
    const int n = static_cast<int>(f.proj.size());
    const int workers = threadCount(threads);
    perWorker.resize(workers);
    for (auto& w : perWorker) w.assign(n, Grad2D{});
    parallelFor(tiles, workers, 1, [&](int t, int worker) {
        std::vector<Grad2D>& G = perWorker[worker];
        int tx = t % f.tilesX, ty = t / f.tilesX;
        int x0 = tx * TILE, y0 = ty * TILE;
        int x1 = std::min(f.width, x0 + TILE), y1 = std::min(f.height, y0 + TILE);
        int begin = f.tileStart[t];
        for (int py = y0; py < y1; ++py) {
            for (int px = x0; px < x1; ++px) {
                int pi = py * f.width + px;
                const float Tfinal = f.finalT[pi];
                const float dPix[3] = {dRgb[pi * 3], dRgb[pi * 3 + 1], dRgb[pi * 3 + 2]};
                const float dA = dAlpha[pi];
                const float bgDot = bg[0] * dPix[0] + bg[1] * dPix[1] + bg[2] * dPix[2];
                float T = Tfinal;
                float accum[3] = {0, 0, 0};
                float lastAlpha = 0, lastColor[3] = {0, 0, 0};
                for (int k = begin + f.lastCount[pi] - 1; k >= begin; --k) {
                    int id = f.tileList[k];
                    const Projected& p = f.proj[id];
                    float dx = p.u - px, dy = p.v - py;
                    float power = -0.5f * (p.conic[0] * dx * dx + p.conic[2] * dy * dy) - p.conic[1] * dx * dy;
                    if (power > 0) continue;
                    float Gv = std::exp(power);
                    float alpha = std::min(ALPHA_MAX, p.opacity * Gv);
                    if (alpha < ALPHA_MIN) continue;
                    T = T / (1 - alpha);
                    float weight = alpha * T;
                    float dLdAlpha = 0;
                    Grad2D& g = G[id];
                    for (int ch = 0; ch < 3; ++ch) {
                        accum[ch] = lastAlpha * lastColor[ch] + (1 - lastAlpha) * accum[ch];
                        lastColor[ch] = p.color[ch];
                        dLdAlpha += (p.color[ch] - accum[ch]) * dPix[ch];
                        g.color[ch] += weight * dPix[ch];
                    }
                    dLdAlpha *= T;
                    lastAlpha = alpha;
                    float oneMinus = 1 - alpha;
                    dLdAlpha += (-Tfinal / oneMinus) * bgDot;
                    dLdAlpha += (Tfinal / oneMinus) * dA;
                    if (p.opacity * Gv >= ALPHA_MAX) continue;  // clamped: no gradient flows
                    float dLdG = p.opacity * dLdAlpha;
                    float gdx = Gv * dx, gdy = Gv * dy;
                    g.u += dLdG * (-gdx * p.conic[0] - gdy * p.conic[1]);
                    g.v += dLdG * (-gdy * p.conic[2] - gdx * p.conic[1]);
                    // Full symmetric-matrix gradient of the conic: -0.5·G·d·dᵀ
                    g.conic[0] += -0.5f * gdx * dx * dLdG;
                    g.conic[1] += -0.5f * gdx * dy * dLdG;
                    g.conic[2] += -0.5f * gdy * dy * dLdG;
                    g.opacity += Gv * dLdAlpha;
                }
            }
        }
    });
}

// Chain rule from 2D gradients to the gaussian parameters.
void backward3D(const Gaussians& g, const Camera& cam, const Frame& f, const Grad2D* g2, Gaussians& grad, int i) {
    const Projected& p = f.proj[i];
    if (!p.valid) return;
    const Vec3& m = g.mean[i];
    float x = cam.R[0] * m.x + cam.R[1] * m.y + cam.R[2] * m.z + cam.t[0];
    float y = cam.R[3] * m.x + cam.R[4] * m.y + cam.R[5] * m.z + cam.t[1];
    float z = cam.R[6] * m.x + cam.R[7] * m.y + cam.R[8] * m.z + cam.t[2];
    const float* A = cam.A;
    const Grad2D& d = *g2;

    // Colour (sigmoid of DC + SH1)
    float basis[3] = {-SH_C1 * p.dir[1], SH_C1 * p.dir[2], -SH_C1 * p.dir[0]};
    float dPre[3];
    for (int ch = 0; ch < 3; ++ch) dPre[ch] = d.color[ch] * p.color[ch] * (1 - p.color[ch]);
    grad.colorRaw[i].x += dPre[0];
    grad.colorRaw[i].y += dPre[1];
    grad.colorRaw[i].z += dPre[2];
    float* gsh = &grad.sh1[9 * i];
    for (int b = 0; b < 3; ++b)
        for (int ch = 0; ch < 3; ++ch) gsh[b * 3 + ch] += basis[b] * dPre[ch];

    grad.opacityRaw[i] += d.opacity * p.opacity * (1 - p.opacity);

    // Viewing direction (mean − camera centre, normalised) feeds the SH term.
    const float* sh = &g.sh1[9 * i];
    float dBasis[3] = {0, 0, 0};
    for (int b = 0; b < 3; ++b)
        for (int ch = 0; ch < 3; ++ch) dBasis[b] += dPre[ch] * sh[b * 3 + ch];
    float dDir[3] = {-SH_C1 * dBasis[2], -SH_C1 * dBasis[0], SH_C1 * dBasis[1]};
    float camC[3];
    cameraCenter(cam, camC);
    float dv[3] = {m.x - camC[0], m.y - camC[1], m.z - camC[2]};
    float dlen = std::sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
    float dirDot = p.dir[0] * dDir[0] + p.dir[1] * dDir[1] + p.dir[2] * dDir[2];
    grad.mean[i].x += (dDir[0] - p.dir[0] * dirDot) / dlen;
    grad.mean[i].y += (dDir[1] - p.dir[1] * dirDot) / dlen;
    grad.mean[i].z += (dDir[2] - p.dir[2] * dirDot) / dlen;

    // Mean through the projection of the centre.
    float dpc[3];
    dpc[0] = (d.u * A[0] + d.v * A[3]) / z;
    dpc[1] = (d.u * A[1] + d.v * A[4]) / z;
    dpc[2] = -(d.u * (A[0] * x + A[1] * y) + d.v * (A[3] * x + A[4] * y)) / (z * z);

    // Covariance path.
    float Rq[9], M[9], cov[9];
    covariance(g, i, Rq, M, cov);
    float Jn[6] = {1 / z, 0, -x / (z * z), 0, 1 / z, -y / (z * z)};
    float J[6];
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) J[r * 3 + c] = A[r * 3] * Jn[c] + A[r * 3 + 1] * Jn[3 + c];
    float V[9], WC[9];
    mul33(cam.R, cov, WC);
    mul33T(WC, cam.R, V);  // V = W Σ Wᵀ
    float JV[6];
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) JV[r * 3 + c] = J[r * 3] * V[c] + J[r * 3 + 1] * V[3 + c] + J[r * 3 + 2] * V[6 + c];
    float s00 = JV[0] * J[0] + JV[1] * J[1] + JV[2] * J[2] + COV_BLUR;
    float s01 = JV[0] * J[3] + JV[1] * J[4] + JV[2] * J[5];
    float s11 = JV[3] * J[3] + JV[4] * J[4] + JV[5] * J[5] + COV_BLUR;
    float det = s00 * s11 - s01 * s01;
    float C00 = s11 / det, C01 = -s01 / det, C11 = s00 / det;
    // dL/dΣ2D = -C · Gc · C, with Gc the full symmetric conic gradient.
    float G00 = d.conic[0], G01 = d.conic[1], G11 = d.conic[2];
    float CG00 = C00 * G00 + C01 * G01, CG01 = C00 * G01 + C01 * G11;
    float CG10 = C01 * G00 + C11 * G01, CG11 = C01 * G01 + C11 * G11;
    float S00 = -(CG00 * C00 + CG01 * C01);
    float S01 = -(CG00 * C01 + CG01 * C11);
    float S10 = -(CG10 * C00 + CG11 * C01);
    float S11 = -(CG10 * C01 + CG11 * C11);
    float Ss[4] = {S00, 0.5f * (S01 + S10), 0.5f * (S01 + S10), S11};
    // dL/dV = Jᵀ S J
    float dV[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            dV[r * 3 + c] = J[r] * (Ss[0] * J[c] + Ss[1] * J[3 + c]) + J[3 + r] * (Ss[2] * J[c] + Ss[3] * J[3 + c]);
    // dL/dJ = 2 S J V
    float dJ[6];
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) dJ[r * 3 + c] = 2 * (Ss[r * 2] * JV[c] + Ss[r * 2 + 1] * JV[3 + c]);
    // dL/dJn = A2ᵀ dJ
    float dJn[6];
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) dJn[r * 3 + c] = A[r] * dJ[c] + A[3 + r] * dJ[3 + c];
    float z2 = z * z, z3 = z2 * z;
    dpc[0] += dJn[2] * (-1 / z2);
    dpc[1] += dJn[5] * (-1 / z2);
    dpc[2] += dJn[0] * (-1 / z2) + dJn[2] * (2 * x / z3) + dJn[4] * (-1 / z2) + dJn[5] * (2 * y / z3);
    // Mean in world = Wᵀ dpc
    grad.mean[i].x += cam.R[0] * dpc[0] + cam.R[3] * dpc[1] + cam.R[6] * dpc[2];
    grad.mean[i].y += cam.R[1] * dpc[0] + cam.R[4] * dpc[1] + cam.R[7] * dpc[2];
    grad.mean[i].z += cam.R[2] * dpc[0] + cam.R[5] * dpc[1] + cam.R[8] * dpc[2];

    // dL/dΣ = Wᵀ dV W
    float tmp[9], dCov[9];
    mulT33(cam.R, dV, tmp);
    mul33(tmp, cam.R, dCov);
    // Σ = M Mᵀ → dL/dM = (dΣ + dΣᵀ) M
    float dM[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            float acc = 0;
            for (int k = 0; k < 3; ++k) acc += (dCov[r * 3 + k] + dCov[k * 3 + r]) * M[k * 3 + c];
            dM[r * 3 + c] = acc;
        }
    float s[3] = {std::exp(g.logScale[i].x), std::exp(g.logScale[i].y), std::exp(g.logScale[i].z)};
    float ds[3] = {0, 0, 0};
    float dR[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            ds[c] += dM[r * 3 + c] * Rq[r * 3 + c];
            dR[r * 3 + c] = dM[r * 3 + c] * s[c];
        }
    grad.logScale[i].x += ds[0] * s[0];
    grad.logScale[i].y += ds[1] * s[1];
    grad.logScale[i].z += ds[2] * s[2];

    const float* rq = &g.rot[4 * i];
    float nrm = std::sqrt(rq[0] * rq[0] + rq[1] * rq[1] + rq[2] * rq[2] + rq[3] * rq[3]);
    float w = rq[0] / nrm, qx = rq[1] / nrm, qy = rq[2] / nrm, qz = rq[3] / nrm;
    float gq[4];
    gq[0] = 2 * (-qz * dR[1] + qy * dR[2] + qz * dR[3] - qx * dR[5] - qy * dR[6] + qx * dR[7]);
    gq[1] = 2 * (qy * dR[1] + qz * dR[2] + qy * dR[3] - 2 * qx * dR[4] - w * dR[5] + qz * dR[6] + w * dR[7] - 2 * qx * dR[8]);
    gq[2] = 2 * (-2 * qy * dR[0] + qx * dR[1] + w * dR[2] + qx * dR[3] + qz * dR[5] - w * dR[6] + qz * dR[7] - 2 * qy * dR[8]);
    gq[3] = 2 * (-2 * qz * dR[0] - w * dR[1] + qx * dR[2] + w * dR[3] - 2 * qz * dR[4] + qy * dR[5] + qx * dR[6] + qy * dR[7]);
    float q[4] = {w, qx, qy, qz};
    float dot = q[0] * gq[0] + q[1] * gq[1] + q[2] * gq[2] + q[3] * gq[3];
    float* gr = &grad.rot[4 * i];
    for (int k = 0; k < 4; ++k) gr[k] += (gq[k] - q[k] * dot) / nrm;
}

const float WHITE[3] = {1, 1, 1};

}  // namespace

void Gaussians::resize(size_t n) {
    mean.resize(n);
    logScale.resize(n);
    rot.resize(4 * n);
    opacityRaw.resize(n);
    colorRaw.resize(n);
    sh1.resize(9 * n);
}

void render(const Gaussians& g, const Camera& cam, RenderOutput& out, const float bg[3], int threads) {
    Frame f;
    rasterizeForward(g, cam, bg, threadCount(threads), f, out);
}

Trainer::Trainer(Vec3 boxCenter, Vec3 boxHalf, float boxYawRad, TrainConfig config)
    : boxCenter_(boxCenter), boxHalf_(boxHalf), boxYaw_(boxYawRad), cfg_(config), rng_(config.seed) {
    extent_ = std::sqrt(boxHalf.x * boxHalf.x + boxHalf.y * boxHalf.y + boxHalf.z * boxHalf.z);
    cfg_.threads = threadCount(cfg_.threads);
}

void Trainer::addView(View view) { views_.push_back(std::move(view)); }

bool Trainer::insideBox(const Vec3& p, float margin) const {
    float dx = p.x - boxCenter_.x, dy = p.y - boxCenter_.y, dz = p.z - boxCenter_.z;
    float c = std::cos(boxYaw_), s = std::sin(boxYaw_);
    // Inverse of the box rotation used by CaptureBox.corners (x' = x c - z s, z' = x s + z c).
    float lx = dx * c + dz * s;
    float lz = -dx * s + dz * c;
    return std::fabs(lx) <= boxHalf_.x + margin && std::fabs(dy) <= boxHalf_.y + margin &&
           std::fabs(lz) <= boxHalf_.z + margin;
}

int Trainer::initFromMasks(int res) {
    // Carve a voxel grid with the masks, keep the shell of what remains. Poses from ARCore are a
    // few pixels off, so masks are dilated and the vote tolerates disagreeing views.
    const int n = res * res * res;
    std::vector<std::vector<uint8_t>>& dilated = dilated_;
    dilated.assign(views_.size(), {});
    offsets_.assign(2 * views_.size(), 0.0f);
    offM1_.assign(2 * views_.size(), 0.0f);
    offM2_.assign(2 * views_.size(), 0.0f);
    offSteps_.assign(views_.size(), 0);
    exposure_.assign(6 * views_.size(), 0.0f);
    for (size_t v = 0; v < views_.size(); ++v) exposure_[6 * v] = exposure_[6 * v + 1] = exposure_[6 * v + 2] = 1.0f;
    expM1_.assign(6 * views_.size(), 0.0f);
    expM2_.assign(6 * views_.size(), 0.0f);
    parallelFor(static_cast<int>(views_.size()), cfg_.threads, 1, [&](int vi, int) {
        const View& v = views_[vi];
        const int w = v.cam.width, h = v.cam.height;
        const int r = std::max(1, w / 80);
        std::vector<uint8_t> rows(w * h, 0), out(w * h, 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                uint8_t m = 0;
                for (int k = std::max(0, x - r); k <= std::min(w - 1, x + r) && !m; ++k) m = v.alpha[y * w + k] > 127;
                rows[y * w + x] = m;
            }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                uint8_t m = 0;
                for (int k = std::max(0, y - r); k <= std::min(h - 1, y + r) && !m; ++k) m = rows[k * w + x];
                out[y * w + x] = m;
            }
        dilated[vi] = std::move(out);
    });
    std::vector<float> score(n, 0.0f);
    std::vector<Vec3> color(n, Vec3{0, 0, 0});
    float c = std::cos(boxYaw_), s = std::sin(boxYaw_);
    auto voxelCenter = [&](int ix, int iy, int iz) {
        float lx = ((ix + 0.5f) / res * 2 - 1) * boxHalf_.x;
        float ly = ((iy + 0.5f) / res * 2 - 1) * boxHalf_.y;
        float lz = ((iz + 0.5f) / res * 2 - 1) * boxHalf_.z;
        return Vec3{boxCenter_.x + lx * c - lz * s, boxCenter_.y + ly, boxCenter_.z + lx * s + lz * c};
    };
    parallelFor(n, cfg_.threads, 256, [&](int idx, int) {
        int ix = idx % res, iy = (idx / res) % res, iz = idx / (res * res);
        Vec3 p = voxelCenter(ix, iy, iz);
        int seen = 0, inside = 0;
        float col[3] = {0, 0, 0};
        float colW = 0;
        for (size_t vi = 0; vi < views_.size(); ++vi) {
            const View& v = views_[vi];
            const Camera& cam = v.cam;
            float x = cam.R[0] * p.x + cam.R[1] * p.y + cam.R[2] * p.z + cam.t[0];
            float y = cam.R[3] * p.x + cam.R[4] * p.y + cam.R[5] * p.z + cam.t[1];
            float z = cam.R[6] * p.x + cam.R[7] * p.y + cam.R[8] * p.z + cam.t[2];
            if (z < 0.01f) continue;
            float u = cam.A[0] * x / z + cam.A[1] * y / z + cam.A[2];
            float w = cam.A[3] * x / z + cam.A[4] * y / z + cam.A[5];
            int iu = static_cast<int>(std::lround(u)), iw = static_cast<int>(std::lround(w));
            if (iu < 0 || iw < 0 || iu >= cam.width || iw >= cam.height) continue;
            seen++;
            int pi = iw * cam.width + iu;
            if (dilated[vi][pi]) inside++;
            if (v.alpha[pi] > 127) {
                for (int ch = 0; ch < 3; ++ch) col[ch] += v.rgb[pi * 3 + ch] / 255.0f;
                colW += 1;
            }
        }
        if (seen >= 3) score[idx] = static_cast<float>(inside) / seen;
        color[idx] = colW > 0 ? Vec3{col[0] / colW, col[1] / colW, col[2] / colW} : Vec3{0.5f, 0.5f, 0.5f};
    });
    std::vector<uint8_t> occupied(n, 0);
    for (float threshold : {0.9f, 0.8f, 0.7f, 0.6f, 0.5f}) {
        int count = 0;
        for (int idx = 0; idx < n; ++idx) {
            occupied[idx] = score[idx] >= threshold;
            count += occupied[idx];
        }
        if (count >= n / 2000) break;
    }
    std::vector<int> shell;
    for (int idx = 0; idx < n; ++idx) {
        if (!occupied[idx]) continue;
        int ix = idx % res, iy = (idx / res) % res, iz = idx / (res * res);
        bool surface = false;
        const int off[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
        for (auto& o : off) {
            int jx = ix + o[0], jy = iy + o[1], jz = iz + o[2];
            if (jx < 0 || jy < 0 || jz < 0 || jx >= res || jy >= res || jz >= res ||
                !occupied[jx + jy * res + jz * res * res]) {
                surface = true;
                break;
            }
        }
        if (surface) shell.push_back(idx);
    }
    float voxel = 2 * std::max(boxHalf_.x, std::max(boxHalf_.y, boxHalf_.z)) / res;
    std::uniform_real_distribution<float> jitter(-0.5f, 0.5f);
    g_.resize(shell.size());
    for (size_t k = 0; k < shell.size(); ++k) {
        int idx = shell[k];
        Vec3 p = voxelCenter(idx % res, (idx / res) % res, idx / (res * res));
        g_.mean[k] = Vec3{p.x + jitter(rng_) * voxel, p.y + jitter(rng_) * voxel, p.z + jitter(rng_) * voxel};
        float ls = std::log(voxel * 0.7f);
        g_.logScale[k] = Vec3{ls, ls, ls};
        g_.rot[4 * k] = 1;
        g_.rot[4 * k + 1] = g_.rot[4 * k + 2] = g_.rot[4 * k + 3] = 0;
        g_.opacityRaw[k] = logit(0.3f);
        Vec3 col = color[idx];
        auto lg = [](float v) { return logit(std::min(0.98f, std::max(0.02f, v))); };
        g_.colorRaw[k] = Vec3{lg(col.x), lg(col.y), lg(col.z)};
        for (int j = 0; j < 9; ++j) g_.sh1[9 * k + j] = 0;
    }
    resetAdam();
    return static_cast<int>(g_.size());
}

int Trainer::initFromSurface(Vec3 objectCenter, float objectRadius, float floorY) {
    initFromMasks(64);  // also prepares the dilated masks used for pruning
    MeshParams params;
    params.center = objectCenter;
    params.radius = objectRadius;
    params.floorY = floorY;
    params.resolution = 96;
    Mesh mesh = buildMesh(views_, params, cfg_.threads);
    if (mesh.position.size() < 100) return static_cast<int>(g_.size());
    // Typical spacing between vertices sets the splat size.
    double edge = 0;
    for (size_t t = 0; t + 2 < mesh.index.size(); t += 3) {
        Vec3 a = mesh.position[mesh.index[t]], b = mesh.position[mesh.index[t + 1]];
        edge += std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
    }
    edge /= std::max<size_t>(1, mesh.index.size() / 3);
    maxLogScale_ = std::log(static_cast<float>(edge) * 2.5f);
    cfg_.densifyGradThreshold *= 2;  // already dense: only add where clearly needed
    const size_t n = mesh.position.size();
    g_.resize(n);
    auto lg = [](float v) { return logit(std::min(0.98f, std::max(0.02f, v))); };
    for (size_t k = 0; k < n; ++k) {
        g_.mean[k] = mesh.position[k];
        float ls = std::log(static_cast<float>(edge) * 0.8f);
        g_.logScale[k] = Vec3{ls, ls, ls + std::log(0.25f)};  // flat along the normal (local z)
        // Quaternion turning +z onto the normal.
        Vec3 nrm = mesh.normal[k];
        float w = 1 + nrm.z;
        float q[4];
        if (w < 1e-4f) {
            q[0] = 0; q[1] = 1; q[2] = 0; q[3] = 0;
        } else {
            q[0] = w; q[1] = -nrm.y; q[2] = nrm.x; q[3] = 0;
        }
        for (int j = 0; j < 4; ++j) g_.rot[4 * k + j] = q[j];
        g_.opacityRaw[k] = logit(0.7f);
        g_.colorRaw[k] = Vec3{lg(mesh.color[k * 4] / 255.0f), lg(mesh.color[k * 4 + 1] / 255.0f), lg(mesh.color[k * 4 + 2] / 255.0f)};
        for (int j = 0; j < 9; ++j) g_.sh1[9 * k + j] = 0;
    }
    resetAdam();
    return static_cast<int>(n);
}

void Trainer::resetAdam() {
    m1_ = Gaussians();
    m2_ = Gaussians();
    m1_.resize(g_.size());
    m2_.resize(g_.size());
    auto zero = [](Gaussians& x) {
        std::fill(x.mean.begin(), x.mean.end(), Vec3{0, 0, 0});
        std::fill(x.logScale.begin(), x.logScale.end(), Vec3{0, 0, 0});
        std::fill(x.rot.begin(), x.rot.end(), 0.0f);
        std::fill(x.opacityRaw.begin(), x.opacityRaw.end(), 0.0f);
        std::fill(x.colorRaw.begin(), x.colorRaw.end(), Vec3{0, 0, 0});
        std::fill(x.sh1.begin(), x.sh1.end(), 0.0f);
    };
    zero(m1_);
    zero(m2_);
    gradAccum_.assign(g_.size(), 0.0f);
    gradCount_.assign(g_.size(), 0);
}

float Trainer::lossAndGrad(const Camera& cam, const View& view, Gaussians& grad, std::vector<float>* grad2DNorm,
                           float* dOffset, const float* exposure, float* dExposure) {
    Frame f;
    RenderOutput out;
    rasterizeForward(g_, cam, WHITE, cfg_.threads, f, out);
    const int pixels = cam.width * cam.height;
    std::vector<float> dRgb(pixels * 3), dAlpha(pixels);
    double loss = 0;
    const float normRgb = 1.0f / (pixels * 3);
    const float normA = cfg_.alphaLossWeight / pixels;
    for (int i = 0; i < pixels; ++i) {
        float diff = out.alpha[i] - view.alpha[i] * (1.0f / 255);
        dAlpha[i] = (diff > 0 ? 1.0f : diff < 0 ? -1.0f : 0.0f) * normA;
    }
    if (dExposure) std::fill(dExposure, dExposure + 6, 0.0f);
    for (int i = 0; i < pixels * 3; ++i) {
        const int ch = i % 3;
        const float T = 1 - out.alpha[i / 3];
        // shown = g·(C) + b·(1−T) + T, with C = rendered − T the object's premultiplied colour.
        float g = exposure ? exposure[ch] : 1.0f, b = exposure ? exposure[3 + ch] : 0.0f;
        float shown = g * (out.rgb[i] - T) + b * (1 - T) + T;
        float diff = shown - view.rgb[i] * (1.0f / 255);
        loss += std::fabs(diff);
        float d = (diff > 0 ? 1.0f : diff < 0 ? -1.0f : 0.0f) * normRgb;
        dRgb[i] = g * d;
        // shown depends on T through (1 − g − b); alpha = 1 − T.
        dAlpha[i / 3] -= (1 - g - b) * d;
        if (dExposure) {
            dExposure[ch] += d * (out.rgb[i] - T);
            dExposure[3 + ch] += d * (1 - T);
        }
    }
    std::vector<std::vector<Grad2D>> perWorker;
    rasterizeBackward(f, WHITE, dRgb, dAlpha, cfg_.threads, perWorker);
    const int n = static_cast<int>(g_.size());
    if (grad2DNorm) grad2DNorm->assign(n, 0.0f);
    std::vector<double> offU(cfg_.threads, 0.0), offV(cfg_.threads, 0.0);
    parallelFor(n, cfg_.threads, 512, [&](int i, int worker) {
        Grad2D sum{};
        for (const auto& w : perWorker) {
            const Grad2D& x = w[i];
            sum.u += x.u; sum.v += x.v;
            sum.conic[0] += x.conic[0]; sum.conic[1] += x.conic[1]; sum.conic[2] += x.conic[2];
            sum.opacity += x.opacity;
            sum.color[0] += x.color[0]; sum.color[1] += x.color[1]; sum.color[2] += x.color[2];
        }
        backward3D(g_, cam, f, &sum, grad, i);
        offU[worker] += sum.u;
        offV[worker] += sum.v;
        if (grad2DNorm && f.proj[i].valid) {
            // NDC-equivalent screen gradient, as used by the reference densification heuristic.
            float gu = sum.u * 0.5f * cam.width, gv = sum.v * 0.5f * cam.height;
            (*grad2DNorm)[i] = std::sqrt(gu * gu + gv * gv);
        }
    });
    if (dOffset) {
        dOffset[0] = dOffset[1] = 0;
        for (int w = 0; w < cfg_.threads; ++w) {
            dOffset[0] += static_cast<float>(offU[w]);
            dOffset[1] += static_cast<float>(offV[w]);
        }
    }
    return static_cast<float>(loss * normRgb);
}

float Trainer::step() {
    if (views_.empty() || g_.size() == 0) return 0;
    std::uniform_int_distribution<int> pick(0, static_cast<int>(views_.size()) - 1);
    const int vi = pick(rng_);
    const View& view = views_[vi];
    Camera cam = view.cam;
    cam.A[2] += offsets_[2 * vi];
    cam.A[5] += offsets_[2 * vi + 1];
    Gaussians grad;
    grad.resize(g_.size());
    std::fill(grad.mean.begin(), grad.mean.end(), Vec3{0, 0, 0});
    std::fill(grad.logScale.begin(), grad.logScale.end(), Vec3{0, 0, 0});
    std::fill(grad.rot.begin(), grad.rot.end(), 0.0f);
    std::fill(grad.opacityRaw.begin(), grad.opacityRaw.end(), 0.0f);
    std::fill(grad.colorRaw.begin(), grad.colorRaw.end(), Vec3{0, 0, 0});
    std::fill(grad.sh1.begin(), grad.sh1.end(), 0.0f);
    std::vector<float> norm2D;
    float dOff[2], dExp[6];
    float loss = lossAndGrad(cam, view, grad, &norm2D, &dOff[0], &exposure_[6 * vi], dExp);
    {
        const float lr = iter_ > cfg_.iterations / 10 ? 2e-3f : 0.0f;
        int t = offSteps_[vi] + 1;
        for (int k = 0; k < 6; ++k) {
            float& m = expM1_[6 * vi + k];
            float& v = expM2_[6 * vi + k];
            m = 0.9f * m + 0.1f * dExp[k];
            v = 0.999f * v + 0.001f * dExp[k] * dExp[k];
            float mh = m / (1 - std::pow(0.9f, t)), vh = v / (1 - std::pow(0.999f, t));
            exposure_[6 * vi + k] -= lr * mh / (std::sqrt(vh) + 1e-12f);
        }
    }
    {
        // Adam on the view shift; starts after the coarse shape has formed.
        const float lr = iter_ > cfg_.iterations / 10 ? 0.05f * cam.width / 256.0f : 0.0f;
        int t = ++offSteps_[vi];
        for (int k = 0; k < 2; ++k) {
            float& m = offM1_[2 * vi + k];
            float& v = offM2_[2 * vi + k];
            m = 0.9f * m + 0.1f * dOff[k];
            v = 0.999f * v + 0.001f * dOff[k] * dOff[k];
            float mh = m / (1 - std::pow(0.9f, t)), vh = v / (1 - std::pow(0.999f, t));
            offsets_[2 * vi + k] -= lr * mh / (std::sqrt(vh) + 1e-12f);
        }
    }
    for (size_t i = 0; i < g_.size(); ++i) {
        if (norm2D[i] > 0) {
            gradAccum_[i] += norm2D[i];
            gradCount_[i]++;
        }
    }
    iter_++;
    adamStep(grad);
    if (iter_ >= cfg_.densifyFrom && iter_ <= cfg_.densifyUntil && iter_ % cfg_.densifyEvery == 0) {
        densifyAndPrune();
    }
    return loss;
}

void Trainer::adamStep(const Gaussians& grad) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
    const float t = static_cast<float>(iter_);
    const float c1 = 1 - std::pow(b1, t), c2 = 1 - std::pow(b2, t);
    float progress = std::min(1.0f, t / cfg_.iterations);
    // Position learning rate decays exponentially (×0.01 over the run), scaled to the object size.
    float lrMean = 1.6e-4f * extent_ * 5.0f * std::pow(0.01f, progress);
    const float lrScale = 5e-3f, lrRot = 1e-3f, lrOpacity = 2.5e-2f, lrColor = 1e-2f, lrSh = lrColor / 20;
    auto upd = [&](float& p, float g, float& m, float& v, float lr) {
        m = b1 * m + (1 - b1) * g;
        v = b2 * v + (1 - b2) * g * g;
        p -= lr * (m / c1) / (std::sqrt(v / c2) + eps);
    };
    const int n = static_cast<int>(g_.size());
    parallelFor(n, cfg_.threads, 2048, [&](int i, int) {
        upd(g_.mean[i].x, grad.mean[i].x, m1_.mean[i].x, m2_.mean[i].x, lrMean);
        upd(g_.mean[i].y, grad.mean[i].y, m1_.mean[i].y, m2_.mean[i].y, lrMean);
        upd(g_.mean[i].z, grad.mean[i].z, m1_.mean[i].z, m2_.mean[i].z, lrMean);
        upd(g_.logScale[i].x, grad.logScale[i].x, m1_.logScale[i].x, m2_.logScale[i].x, lrScale);
        upd(g_.logScale[i].y, grad.logScale[i].y, m1_.logScale[i].y, m2_.logScale[i].y, lrScale);
        upd(g_.logScale[i].z, grad.logScale[i].z, m1_.logScale[i].z, m2_.logScale[i].z, lrScale);
        g_.logScale[i].x = std::min(g_.logScale[i].x, maxLogScale_);
        g_.logScale[i].y = std::min(g_.logScale[i].y, maxLogScale_);
        g_.logScale[i].z = std::min(g_.logScale[i].z, maxLogScale_);
        for (int k = 0; k < 4; ++k) upd(g_.rot[4 * i + k], grad.rot[4 * i + k], m1_.rot[4 * i + k], m2_.rot[4 * i + k], lrRot);
        upd(g_.opacityRaw[i], grad.opacityRaw[i], m1_.opacityRaw[i], m2_.opacityRaw[i], lrOpacity);
        upd(g_.colorRaw[i].x, grad.colorRaw[i].x, m1_.colorRaw[i].x, m2_.colorRaw[i].x, lrColor);
        upd(g_.colorRaw[i].y, grad.colorRaw[i].y, m1_.colorRaw[i].y, m2_.colorRaw[i].y, lrColor);
        upd(g_.colorRaw[i].z, grad.colorRaw[i].z, m1_.colorRaw[i].z, m2_.colorRaw[i].z, lrColor);
        for (int k = 0; k < 9; ++k) upd(g_.sh1[9 * i + k], grad.sh1[9 * i + k], m1_.sh1[9 * i + k], m2_.sh1[9 * i + k], lrSh);
    });
}

bool Trainer::outsideHull(const Vec3& p) const {
    int seen = 0, outside = 0;
    for (size_t vi = 0; vi < views_.size() && vi < dilated_.size(); ++vi) {
        const Camera& cam = views_[vi].cam;
        float x = cam.R[0] * p.x + cam.R[1] * p.y + cam.R[2] * p.z + cam.t[0];
        float y = cam.R[3] * p.x + cam.R[4] * p.y + cam.R[5] * p.z + cam.t[1];
        float z = cam.R[6] * p.x + cam.R[7] * p.y + cam.R[8] * p.z + cam.t[2];
        if (z < 0.01f) continue;
        int u = static_cast<int>(std::lround(cam.A[0] * x / z + cam.A[1] * y / z + cam.A[2] + offsets_[2 * vi]));
        int v = static_cast<int>(std::lround(cam.A[3] * x / z + cam.A[4] * y / z + cam.A[5] + offsets_[2 * vi + 1]));
        seen++;
        // Views are framed around the whole object: out of frame means off the object.
        if (u < 0 || v < 0 || u >= cam.width || v >= cam.height || !dilated_[vi][v * cam.width + u]) outside++;
    }
    return seen >= 3 && outside > 0.3f * seen;
}

void Trainer::pruneForExport() {
    Gaussians kept;
    for (size_t i = 0; i < g_.size(); ++i) {
        if (sigmoid(g_.opacityRaw[i]) < 0.02f || outsideHull(g_.mean[i])) continue;
        kept.mean.push_back(g_.mean[i]);
        kept.logScale.push_back(g_.logScale[i]);
        kept.rot.insert(kept.rot.end(), g_.rot.begin() + 4 * i, g_.rot.begin() + 4 * i + 4);
        kept.opacityRaw.push_back(g_.opacityRaw[i]);
        kept.colorRaw.push_back(g_.colorRaw[i]);
        kept.sh1.insert(kept.sh1.end(), g_.sh1.begin() + 9 * i, g_.sh1.begin() + 9 * i + 9);
    }
    g_ = std::move(kept);
    resetAdam();
}

void Trainer::densifyAndPrune() {
    const size_t n = g_.size();
    std::vector<int> action(n, 0);  // 0 keep, 1 clone, 2 split, -1 remove
    size_t added = 0;
    const float smallScale = 0.01f * extent_ * 5.0f;
    for (size_t i = 0; i < n; ++i) {
        float op = sigmoid(g_.opacityRaw[i]);
        float maxScale = std::exp(std::max(g_.logScale[i].x, std::max(g_.logScale[i].y, g_.logScale[i].z)));
        if (op < 0.005f || maxScale > extent_ || !insideBox(g_.mean[i], 0.1f * extent_) || outsideHull(g_.mean[i])) {
            action[i] = -1;
            continue;
        }
        float avg = gradCount_[i] > 0 ? gradAccum_[i] / gradCount_[i] : 0;
        if (avg >= cfg_.densifyGradThreshold && n + added < static_cast<size_t>(cfg_.maxGaussians)) {
            action[i] = maxScale <= smallScale ? 1 : 2;
            added++;
        }
    }
    Gaussians next, nm1, nm2;
    next.resize(0);
    std::normal_distribution<float> normal(0, 1);
    auto copy = [](const Gaussians& from, size_t i, Gaussians& to) {
        to.mean.push_back(from.mean[i]);
        to.logScale.push_back(from.logScale[i]);
        to.rot.insert(to.rot.end(), from.rot.begin() + 4 * i, from.rot.begin() + 4 * i + 4);
        to.opacityRaw.push_back(from.opacityRaw[i]);
        to.colorRaw.push_back(from.colorRaw[i]);
        to.sh1.insert(to.sh1.end(), from.sh1.begin() + 9 * i, from.sh1.begin() + 9 * i + 9);
    };
    for (size_t i = 0; i < n; ++i) {
        if (action[i] < 0) continue;
        if (action[i] == 2) {
            float R[9];
            quatToRot(&g_.rot[4 * i], R);
            float s[3] = {std::exp(g_.logScale[i].x), std::exp(g_.logScale[i].y), std::exp(g_.logScale[i].z)};
            for (int copyIdx = 0; copyIdx < 2; ++copyIdx) {
                float local[3] = {normal(rng_) * s[0], normal(rng_) * s[1], normal(rng_) * s[2]};
                copy(g_, i, next);
                copy(m1_, i, nm1);
                copy(m2_, i, nm2);
                Vec3& m = next.mean.back();
                m.x += R[0] * local[0] + R[1] * local[1] + R[2] * local[2];
                m.y += R[3] * local[0] + R[4] * local[1] + R[5] * local[2];
                m.z += R[6] * local[0] + R[7] * local[1] + R[8] * local[2];
                const float shrink = std::log(1.6f);
                next.logScale.back().x -= shrink;
                next.logScale.back().y -= shrink;
                next.logScale.back().z -= shrink;
            }
        } else {
            copy(g_, i, next);
            copy(m1_, i, nm1);
            copy(m2_, i, nm2);
            if (action[i] == 1) {
                copy(g_, i, next);
                copy(m1_, i, nm1);
                copy(m2_, i, nm2);
            }
        }
    }
    g_ = std::move(next);
    m1_ = std::move(nm1);
    m2_ = std::move(nm2);
    gradAccum_.assign(g_.size(), 0.0f);
    gradCount_.assign(g_.size(), 0);
}

void Trainer::render(const Camera& cam, RenderOutput& out, const float bg[3]) const {
    gs::render(g_, cam, out, bg, cfg_.threads);
}

bool Trainer::savePly(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t n = g_.size();
    std::fprintf(f, "ply\nformat binary_little_endian 1.0\nelement vertex %zu\n", n);
    const char* props[] = {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"};
    for (const char* p : props) std::fprintf(f, "property float %s\n", p);
    for (int k = 0; k < 9; ++k) std::fprintf(f, "property float f_rest_%d\n", k);
    std::fprintf(f, "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                    "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n");
    // Standard viewers expect colour = 0.5 + C0·f_dc (+ SH), clamped. Our colour is a sigmoid, so we
    // store the base colour as the equivalent f_dc and approximate SH1 through the sigmoid slope.
    const float C0 = 0.28209479177387814f;
    for (size_t i = 0; i < n; ++i) {
        float rgb[3] = {sigmoid(g_.colorRaw[i].x), sigmoid(g_.colorRaw[i].y), sigmoid(g_.colorRaw[i].z)};
        float row[27];
        row[0] = g_.mean[i].x; row[1] = g_.mean[i].y; row[2] = g_.mean[i].z;
        row[3] = row[4] = row[5] = 0;
        for (int ch = 0; ch < 3; ++ch) row[6 + ch] = (rgb[ch] - 0.5f) / C0;
        // f_rest is channel-major: [R b0 b1 b2, G ..., B ...]
        for (int ch = 0; ch < 3; ++ch)
            for (int b = 0; b < 3; ++b) row[9 + ch * 3 + b] = g_.sh1[9 * i + b * 3 + ch] * rgb[ch] * (1 - rgb[ch]);
        row[18] = g_.opacityRaw[i];
        row[19] = g_.logScale[i].x; row[20] = g_.logScale[i].y; row[21] = g_.logScale[i].z;
        const float* r = &g_.rot[4 * i];
        float nr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
        for (int k = 0; k < 4; ++k) row[22 + k] = r[k] / nr;
        std::fwrite(row, sizeof(float), 26, f);
    }
    std::fclose(f);
    return true;
}

// .splat format (as used by common web viewers): per gaussian 32 bytes =
// position 3×float32, scale 3×float32 (linear), RGBA 4×uint8, rotation 4×uint8 ((q·128)+128, w first).
bool Trainer::saveSplat(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t n = g_.size();
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    // Largest, most opaque first: lets viewers drop the tail cheaply.
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        auto key = [&](size_t i) {
            return std::exp(g_.logScale[i].x + g_.logScale[i].y + g_.logScale[i].z) * sigmoid(g_.opacityRaw[i]);
        };
        return key(a) > key(b);
    });
    for (size_t i : order) {
        float pos[3] = {g_.mean[i].x, g_.mean[i].y, g_.mean[i].z};
        float sc[3] = {std::exp(g_.logScale[i].x), std::exp(g_.logScale[i].y), std::exp(g_.logScale[i].z)};
        uint8_t rgba[4] = {
            static_cast<uint8_t>(std::lround(255 * sigmoid(g_.colorRaw[i].x))),
            static_cast<uint8_t>(std::lround(255 * sigmoid(g_.colorRaw[i].y))),
            static_cast<uint8_t>(std::lround(255 * sigmoid(g_.colorRaw[i].z))),
            static_cast<uint8_t>(std::lround(255 * sigmoid(g_.opacityRaw[i]))),
        };
        const float* r = &g_.rot[4 * i];
        float nr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
        uint8_t rq[4];
        for (int k = 0; k < 4; ++k)
            rq[k] = static_cast<uint8_t>(std::min(255L, std::max(0L, std::lround(r[k] / nr * 128 + 128))));
        std::fwrite(pos, 4, 3, f);
        std::fwrite(sc, 4, 3, f);
        std::fwrite(rgba, 1, 4, f);
        std::fwrite(rq, 1, 4, f);
    }
    std::fclose(f);
    return true;
}

namespace {
constexpr uint32_t MODEL_MAGIC = 0x31534750;  // "PGS1"
}

bool Trainer::saveModel(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    uint32_t header[2] = {MODEL_MAGIC, static_cast<uint32_t>(g_.size())};
    std::fwrite(header, 4, 2, f);
    const size_t n = g_.size();
    std::fwrite(g_.mean.data(), sizeof(Vec3), n, f);
    std::fwrite(g_.logScale.data(), sizeof(Vec3), n, f);
    std::fwrite(g_.rot.data(), 4, 4 * n, f);
    std::fwrite(g_.opacityRaw.data(), 4, n, f);
    std::fwrite(g_.colorRaw.data(), sizeof(Vec3), n, f);
    std::fwrite(g_.sh1.data(), 4, 9 * n, f);
    bool ok = std::ferror(f) == 0;
    std::fclose(f);
    return ok;
}

bool loadModel(const std::string& path, Gaussians& g) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t header[2];
    bool ok = std::fread(header, 4, 2, f) == 2 && header[0] == MODEL_MAGIC;
    if (ok) {
        const size_t n = header[1];
        g.resize(n);
        ok = std::fread(g.mean.data(), sizeof(Vec3), n, f) == n &&
             std::fread(g.logScale.data(), sizeof(Vec3), n, f) == n &&
             std::fread(g.rot.data(), 4, 4 * n, f) == 4 * n &&
             std::fread(g.opacityRaw.data(), 4, n, f) == n &&
             std::fread(g.colorRaw.data(), sizeof(Vec3), n, f) == n &&
             std::fread(g.sh1.data(), 4, 9 * n, f) == 9 * n;
    }
    std::fclose(f);
    return ok;
}

bool loadPly(const std::string& path, Gaussians& g) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char line[256];
    size_t n = 0;
    std::vector<std::string> props;
    bool binary = false, ok = false;
    while (std::fgets(line, sizeof(line), f)) {
        std::string l(line);
        while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
        if (l.rfind("format binary_little_endian", 0) == 0) binary = true;
        else if (l.rfind("element vertex ", 0) == 0) n = std::strtoull(l.c_str() + 15, nullptr, 10);
        else if (l.rfind("element ", 0) == 0 && n > 0) break;  // only the vertex element is read
        else if (l.rfind("property float ", 0) == 0) props.push_back(l.substr(15));
        else if (l.rfind("property ", 0) == 0) { std::fclose(f); return false; }  // non-float: unsupported
        else if (l == "end_header") { ok = true; break; }
    }
    if (!ok || !binary || n == 0) {
        std::fclose(f);
        return false;
    }
    auto index = [&](const std::string& name) {
        for (size_t i = 0; i < props.size(); ++i)
            if (props[i] == name) return static_cast<int>(i);
        return -1;
    };
    const int ix = index("x"), iy = index("y"), iz = index("z"), iop = index("opacity");
    const int idc = index("f_dc_0"), isc = index("scale_0"), irot = index("rot_0"), irest = index("f_rest_0");
    if (ix < 0 || iy < 0 || iz < 0 || iop < 0 || idc < 0 || isc < 0 || irot < 0) {
        std::fclose(f);
        return false;
    }
    int restCount = 0;
    while (index("f_rest_" + std::to_string(restCount)) >= 0) ++restCount;
    const int perChannel = restCount / 3;
    const float C0 = 0.28209479177387814f;
    const size_t stride = props.size();
    std::vector<float> row(stride);
    g.resize(n);
    size_t read = 0;
    for (; read < n; ++read) {
        if (std::fread(row.data(), 4, stride, f) != stride) break;
        g.mean[read] = {row[ix], row[iy], row[iz]};
        g.logScale[read] = {row[isc], row[isc + 1], row[isc + 2]};
        for (int k = 0; k < 4; ++k) g.rot[4 * read + k] = row[irot + k];
        g.opacityRaw[read] = row[iop];
        float rgb[3];
        for (int ch = 0; ch < 3; ++ch) rgb[ch] = std::min(0.995f, std::max(0.005f, 0.5f + C0 * row[idc + ch]));
        g.colorRaw[read] = {std::log(rgb[0] / (1 - rgb[0])), std::log(rgb[1] / (1 - rgb[1])), std::log(rgb[2] / (1 - rgb[2]))};
        // f_rest is channel-major; our degree-1 SH acts through the sigmoid slope (see savePly).
        for (int ch = 0; ch < 3; ++ch)
            for (int b = 0; b < 3; ++b)
                g.sh1[9 * read + b * 3 + ch] =
                    (irest >= 0 && perChannel >= 3) ? row[irest + ch * perChannel + b] / (rgb[ch] * (1 - rgb[ch])) : 0.f;
    }
    std::fclose(f);
    if (read == 0) return false;
    g.resize(read);
    return true;
}

}  // namespace gs
