#include "texture.h"

#include <cstdio>
#include <cstring>
#include <limits>

#include "meshutil.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO_WARNINGS
#include "third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image_write.h"

namespace gs {

using namespace meshutil;

namespace {
constexpr float kMargin = 1.0f;   // texels kept between a patch and its cell border
constexpr float kGap = 1.0f;      // texels between the two patches sharing a cell
constexpr float kMinFacing = 0.15f;
constexpr float kMinAlpha = 0.6f; // edge pixels mix in the white background
}  // namespace

View reduceView(const View& v, int maxSide) {
    const int W = v.cam.width, H = v.cam.height;
    int f = 1;
    while (maxSide > 0 && std::max(W, H) / f > maxSide && f < 16) f *= 2;
    if (f == 1 || W < f || H < f) return v;
    View out;
    out.cam = v.cam;
    const int w = W / f, h = H / f;
    out.cam.width = w;
    out.cam.height = h;
    // Pixel centres: new = (old + 0.5) / f - 0.5.
    const float s = 1.f / f;
    for (int k = 0; k < 6; ++k) out.cam.A[k] = v.cam.A[k] * s;
    out.cam.A[2] += 0.5f * s - 0.5f;
    out.cam.A[5] += 0.5f * s - 0.5f;
    out.rgb.assign(static_cast<size_t>(w) * h * 3, 0);
    out.alpha.assign(static_cast<size_t>(w) * h, 0);
    const float norm = 1.f / (f * f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float acc[4] = {0, 0, 0, 0};
            for (int dy = 0; dy < f; ++dy)
                for (int dx = 0; dx < f; ++dx) {
                    const size_t i = static_cast<size_t>(y * f + dy) * W + (x * f + dx);
                    for (int c = 0; c < 3; ++c) acc[c] += v.rgb[i * 3 + c];
                    acc[3] += v.alpha[i];
                }
            const size_t o = static_cast<size_t>(y) * w + x;
            for (int c = 0; c < 3; ++c) out.rgb[o * 3 + c] = static_cast<uint8_t>(acc[c] * norm + 0.5f);
            out.alpha[o] = static_cast<uint8_t>(acc[3] * norm + 0.5f);
        }
    return out;
}

namespace {
// A mesh surface sample seen by one view: where (view pixels) and how well (frontal = 1).
struct Seen { int point; float u, v, weight; };

// Surface samples (one per triangle centroid, strided to at most ~60k) and, for every view, the
// samples it sees: in front, facing it, not hidden, inside its mask. Returns the sample count.
int seenSamples(const Mesh& mesh, const std::vector<View>& views, int threads, std::vector<std::vector<Seen>>& seen) {
    const int nv = static_cast<int>(views.size());
    seen.assign(nv, {});
    const size_t tris = mesh.index.size() / 3;
    if (tris == 0) return 0;
    const size_t stride = std::max<size_t>(1, tris / 60000);
    std::vector<Vec3> point, normal;
    for (size_t t = 0; t < tris; t += stride) {
        const Vec3& a = mesh.position[mesh.index[t * 3]];
        const Vec3& b = mesh.position[mesh.index[t * 3 + 1]];
        const Vec3& c = mesh.position[mesh.index[t * 3 + 2]];
        const Vec3 n = cross(sub(b, a), sub(c, a));
        if (dot(n, n) <= 0.f) continue;
        point.push_back(mul(add(add(a, b), c), 1.f / 3));
        normal.push_back(normalize(n));
    }
    const int np = static_cast<int>(point.size());
    if (np == 0) return 0;
    parallelFor(nv, threads, 1, [&](int vi, int) {
        const View& v = views[vi];
        if (v.cam.width < 8 || v.cam.height < 8 || v.rgb.empty()) return;
        const int depthSize = std::max(64, std::min(512, v.cam.width / 2));
        const std::vector<float> depth = depthMap(mesh, v.cam, depthSize);
        const float ds = static_cast<float>(depthSize) / v.cam.width;
        const Vec3 eye = cameraCenter(v.cam);
        for (int p = 0; p < np; ++p) {
            const float facing = dot(normal[p], normalize(sub(eye, point[p])));
            if (facing < 0.3f) continue;
            float u, w, z;
            if (!projectPoint(v.cam, point[p], u, w, z) || !std::isfinite(u) || !std::isfinite(w)) continue;
            if (u < 2 || w < 2 || u > v.cam.width - 3 || w > v.cam.height - 3) continue;
            const int dx = std::min(depthSize - 1, static_cast<int>(u * ds));
            const int dy = std::min(depthSize - 1, static_cast<int>(w * ds));
            if (z > depth[dy * depthSize + dx] + 0.004f + 0.01f * z) continue;
            if (sampleAlpha(v, u, w) < 0.9f) continue;
            const float f2 = facing * facing;
            seen[vi].push_back({p, u, w, f2 * f2});
        }
    });
    return np;
}
}  // namespace

std::vector<std::pair<float, float>> alignViews(const Mesh& mesh, const std::vector<View>& views, int iterations, int threads) {
    const int nv = static_cast<int>(views.size());
    std::vector<std::pair<float, float>> shift(nv, {0.f, 0.f});
    if (nv < 2 || mesh.index.empty() || iterations <= 0) return shift;
    std::vector<std::vector<Seen>> seen;
    const int np = seenSamples(mesh, views, threads, seen);
    if (np == 0) return shift;

    std::vector<float> sum(static_cast<size_t>(np) * 3), weight(np);
    for (int it = 0; it < iterations; ++it) {
        // Consensus colour of every sample with the current shifts.
        std::fill(sum.begin(), sum.end(), 0.f);
        std::fill(weight.begin(), weight.end(), 0.f);
        for (int vi = 0; vi < nv; ++vi)
            for (const Seen& s : seen[vi]) {
                float rgb[3];
                sampleColor(views[vi], s.u + shift[vi].first, s.v + shift[vi].second, rgb);
                for (int c = 0; c < 3; ++c) sum[s.point * 3 + c] += s.weight * rgb[c];
                weight[s.point] += s.weight;
            }
        // Each view: the shift that best matches the others (its own colour left out of the consensus).
        const float range = it == 0 ? 12.f : 3.f;
        const float step = it == 0 ? 1.f : 0.5f;
        std::vector<std::pair<float, float>> next = shift;
        parallelFor(nv, threads, 1, [&](int vi, int) {
            const View& v = views[vi];
            struct Target { float u, v, rgb[3], w; };
            std::vector<Target> targets;
            targets.reserve(seen[vi].size());
            const float sx = shift[vi].first, sy = shift[vi].second;
            for (const Seen& s : seen[vi]) {
                const float others = weight[s.point] - s.weight;
                if (others <= 1e-6f) continue;
                float own[3];
                sampleColor(v, s.u + sx, s.v + sy, own);
                Target t{s.u, s.v, {0, 0, 0}, s.weight};
                for (int c = 0; c < 3; ++c) t.rgb[c] = (sum[s.point * 3 + c] - s.weight * own[c]) / others;
                targets.push_back(t);
            }
            if (targets.size() < 200) return;  // too little overlap to trust a shift
            auto cost = [&](float dx, float dy) {
                double e = 0, w = 0;
                for (const Target& t : targets) {
                    const float u = t.u + dx, y = t.v + dy;
                    if (u < 0 || y < 0 || u > v.cam.width - 1.001f || y > v.cam.height - 1.001f) continue;
                    float rgb[3];
                    sampleColor(v, u, y, rgb);
                    e += t.w * (std::fabs(rgb[0] - t.rgb[0]) + std::fabs(rgb[1] - t.rgb[1]) + std::fabs(rgb[2] - t.rgb[2]));
                    w += t.w;
                }
                if (w <= 0) return 1e30;
                return e / w + 0.02 * (dx * dx + dy * dy);  // small pull towards no shift
            };
            float bx = sx, by = sy;
            double best = cost(bx, by);
            for (float dy = -range; dy <= range + 1e-3f; dy += step)
                for (float dx = -range; dx <= range + 1e-3f; dx += step) {
                    const double c = cost(sx + dx, sy + dy);
                    if (c < best) {
                        best = c;
                        bx = sx + dx;
                        by = sy + dy;
                    }
                }
            next[vi] = {bx, by};
        });
        shift.swap(next);
    }
    return shift;
}

std::vector<std::array<float, 3>> colorGains(const Mesh& mesh, const std::vector<View>& views, int threads) {
    const int nv = static_cast<int>(views.size());
    std::vector<std::array<float, 3>> gain(nv, {1.f, 1.f, 1.f});
    if (nv < 2 || mesh.index.empty()) return gain;
    std::vector<std::vector<Seen>> seen;
    const int np = seenSamples(mesh, views, threads, seen);
    if (np == 0) return gain;

    // Each view's own colour at its samples, read once.
    struct Own { int point; float weight; float rgb[3]; };
    std::vector<std::vector<Own>> own(nv);
    for (int vi = 0; vi < nv; ++vi) {
        own[vi].reserve(seen[vi].size());
        for (const Seen& s : seen[vi]) {
            Own o{s.point, s.weight, {0, 0, 0}};
            sampleColor(views[vi], s.u, s.v, o.rgb);
            own[vi].push_back(o);
        }
        std::vector<Seen>().swap(seen[vi]);
    }

    // Robust fit: every view's gain is the weighted median, per channel, of (consensus of the
    // other views / own colour) over the samples it shares with them. Dark and clipped values
    // are left out (no reliable ratio), and the median shrugs off highlights and misalignment.
    constexpr float kLow = 12.f, kHigh = 245.f;
    constexpr int kBins = 400;          // log ratio histogram over [-1, 1]
    constexpr float kLogRange = 1.f;
    constexpr size_t kMinSamples = 200;
    std::vector<char> valid(nv, 0);
    std::vector<float> sum(static_cast<size_t>(np) * 3), weight(static_cast<size_t>(np) * 3);
    for (int it = 0; it < 5; ++it) {
        std::fill(sum.begin(), sum.end(), 0.f);
        std::fill(weight.begin(), weight.end(), 0.f);
        for (int vi = 0; vi < nv; ++vi)
            for (const Own& o : own[vi])
                for (int c = 0; c < 3; ++c) {
                    if (o.rgb[c] < kLow || o.rgb[c] > kHigh) continue;
                    sum[o.point * 3 + c] += o.weight * gain[vi][c] * o.rgb[c];
                    weight[o.point * 3 + c] += o.weight;
                }
        std::vector<std::array<float, 3>> next = gain;
        parallelFor(nv, threads, 1, [&](int vi, int) {
            valid[vi] = 0;
            float fitted[3];
            for (int c = 0; c < 3; ++c) {
                std::vector<float> hist(kBins, 0.f);
                double total = 0;
                size_t count = 0;
                for (const Own& o : own[vi]) {
                    const float x = o.rgb[c];
                    if (x < kLow || x > kHigh) continue;
                    const size_t k = static_cast<size_t>(o.point) * 3 + c;
                    const float others = weight[k] - o.weight;
                    if (others <= 1e-6f) continue;
                    const float target = (sum[k] - o.weight * gain[vi][c] * x) / others;
                    if (!(target > 1.f)) continue;
                    const float r = std::log(target / x);
                    if (!std::isfinite(r)) continue;
                    const int bin = static_cast<int>((r + kLogRange) / (2 * kLogRange) * kBins);
                    if (bin < 0 || bin >= kBins) continue;
                    hist[bin] += o.weight;
                    total += o.weight;
                    ++count;
                }
                if (count < kMinSamples || total <= 0) return;  // too little overlap: view kept as it is
                double acc = 0;
                int bin = 0;
                while (bin < kBins - 1 && acc + hist[bin] < 0.5 * total) acc += hist[bin++];
                const float r = (bin + 0.5f) / kBins * 2 * kLogRange - kLogRange;
                fitted[c] = std::max(0.5f, std::min(2.f, std::exp(r)));
            }
            for (int c = 0; c < 3; ++c) next[vi][c] = fitted[c];
            valid[vi] = 1;
        });
        // Overall level and white balance: the geometric mean of the views that could be fitted.
        for (int c = 0; c < 3; ++c) {
            double logSum = 0;
            int n = 0;
            for (int vi = 0; vi < nv; ++vi)
                if (valid[vi]) {
                    logSum += std::log(next[vi][c]);
                    ++n;
                }
            const float norm = n > 0 ? static_cast<float>(std::exp(-logSum / n)) : 1.f;
            for (int vi = 0; vi < nv; ++vi)
                gain[vi][c] = valid[vi] ? std::max(0.5f, std::min(2.f, next[vi][c] * norm)) : 1.f;
        }
    }
    return gain;
}

void applyGains(View& view, const std::array<float, 3>& gain) {
    uint8_t lut[3][256];
    for (int c = 0; c < 3; ++c) {
        const float g = std::isfinite(gain[c]) ? gain[c] : 1.f;
        for (int x = 0; x < 256; ++x) lut[c][x] = static_cast<uint8_t>(std::min(255.f, std::max(0.f, x * g + 0.5f)));
    }
    for (size_t i = 0; i + 2 < view.rgb.size(); i += 3)
        for (int c = 0; c < 3; ++c) view.rgb[i + c] = lut[c][view.rgb[i + c]];
}

Texturer::Texturer(const Mesh& mesh, int maxAtlas, int threads, float sharpness)
    : mesh_(mesh), threads_(threads), sharpness_(sharpness) {
    const size_t tris = mesh.index.size() / 3;
    const int cells = static_cast<int>((tris + 1) / 2);
    cellsPerRow_ = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(cells)))));
    cell_ = std::max(4, std::min(64, maxAtlas / cellsPerRow_));
    atlas_ = cellsPerRow_ * cell_;
    sum_.assign(static_cast<size_t>(atlas_) * atlas_ * 4, 0.f);
    bestScore_.assign(tris, -std::numeric_limits<float>::infinity());
    faceNormal_.resize(tris);
    for (size_t t = 0; t < tris; ++t) {
        const Vec3& a = mesh.position[mesh.index[t * 3]];
        const Vec3& b = mesh.position[mesh.index[t * 3 + 1]];
        const Vec3& c = mesh.position[mesh.index[t * 3 + 2]];
        faceNormal_[t] = normalize(cross(sub(b, a), sub(c, a)));
    }
}

void Texturer::corner(size_t t, int i, float& x, float& y) const {
    const int c = static_cast<int>(t / 2);
    const float x0 = static_cast<float>((c % cellsPerRow_) * cell_);
    const float y0 = static_cast<float>((c / cellsPerRow_) * cell_);
    const float k = static_cast<float>(cell_);
    static const float lower[3][2] = {{0, 0}, {1, 0}, {0, 1}};
    static const float upper[3][2] = {{1, 1}, {0, 1}, {1, 0}};
    const float(*shape)[2] = (t % 2 == 0) ? lower : upper;
    // Lower patch hugs the top-left corner, upper patch the bottom-right one.
    const float lo = kMargin, hi = k - kMargin - kGap;
    if (t % 2 == 0) {
        x = x0 + (shape[i][0] > 0 ? hi : lo);
        y = y0 + (shape[i][1] > 0 ? hi : lo);
    } else {
        x = x0 + (shape[i][0] > 0 ? k - kMargin : kMargin + kGap);
        y = y0 + (shape[i][1] > 0 ? k - kMargin : kMargin + kGap);
    }
}

void Texturer::addView(const View& v) {
    if (v.cam.width < 4 || v.cam.height < 4 || v.rgb.empty()) return;
    const int depthSize = std::max(64, v.cam.width / 2);
    const std::vector<float> depth = depthMap(mesh_, v.cam, depthSize);
    const float depthScale = static_cast<float>(depthSize) / v.cam.width;
    const Vec3 eye = cameraCenter(v.cam);
    const size_t tris = mesh_.index.size() / 3;
    const int cells = static_cast<int>((tris + 1) / 2);
    parallelFor(cells, threads_, 64, [&](int c, int) {
        const int x0 = (c % cellsPerRow_) * cell_, y0 = (c / cellsPerRow_) * cell_;
        for (int half = 0; half < 2; ++half) {
            const size_t t = static_cast<size_t>(c) * 2 + half;
            if (t >= tris) break;
            const uint32_t* idx = &mesh_.index[t * 3];
            const Vec3 centroid = mul(add(add(mesh_.position[idx[0]], mesh_.position[idx[1]]), mesh_.position[idx[2]]), 1.f / 3);
            const float centreFacing = dot(faceNormal_[t], normalize(sub(eye, centroid)));
            if (centreFacing < kMinFacing) continue;
            float ax[3], ay[3];
            for (int i = 0; i < 3; ++i) corner(t, i, ax[i], ay[i]);
            // Best-photo mode: every texel of the triangle gets the same weight, a soft max of
            // how frontal the photo is, so photos are not blended into a blur. (Favouring the
            // closest photos too was tried: worse, their small pose errors show more.)
            float triangleWeight = 1.f;
            if (sharpness_ > 0.f) {
                // Only a photo that really shows the triangle's centre may become its best one.
                float cu, cw, cz;
                if (!projectPoint(v.cam, centroid, cu, cw, cz) || !std::isfinite(cu) || !std::isfinite(cw)) continue;
                if (cu < 1 || cw < 1 || cu > v.cam.width - 2 || cw > v.cam.height - 2) continue;
                const int cdx = std::min(depthSize - 1, static_cast<int>(cu * depthScale));
                const int cdy = std::min(depthSize - 1, static_cast<int>(cw * depthScale));
                if (cz > depth[cdy * depthSize + cdx] + 0.004f + 0.01f * cz) continue;
                if (sampleAlpha(v, cu, cw) < kMinAlpha) continue;
                float score = 6.f * std::log(centreFacing);  // centreFacing >= kMinFacing > 0
                if (detail_ > 0.f && cz > 1e-4f) {
                    // Also favour the photo that shows this spot with the most pixels.
                    const float f = std::sqrt(std::fabs(v.cam.A[0] * v.cam.A[4] - v.cam.A[1] * v.cam.A[3]));
                    if (f > 0.f) score += detail_ * std::log(f / cz);
                }
                if (!std::isfinite(score)) continue;
                float& best = bestScore_[t];
                if (score > best) {
                    const float rescale = std::isfinite(best) ? std::exp(sharpness_ * (best - score)) : 0.f;
                    for (int y = 0; y < cell_; ++y)
                        for (int x = 0; x < cell_; ++x) {
                            const bool lowerSide = x + y + 1 < cell_;
                            if (lowerSide != (half == 0) && !(half == 0 && t + 1 >= tris)) continue;
                            float* s = &sum_[(static_cast<size_t>(y0 + y) * atlas_ + x0 + x) * 4];
                            for (int k = 0; k < 4; ++k) s[k] *= rescale;
                        }
                    best = score;
                }
                triangleWeight = std::exp(sharpness_ * (score - best));
                if (triangleWeight < 1e-4f) continue;
            }
            const float area = (ax[1] - ax[0]) * (ay[2] - ay[0]) - (ax[2] - ax[0]) * (ay[1] - ay[0]);
            for (int y = 0; y < cell_; ++y)
                for (int x = 0; x < cell_; ++x) {
                    // Texels on this side of the cell's diagonal belong to this triangle.
                    const bool lowerSide = x + y + 1 < cell_;
                    if (lowerSide != (half == 0) && !(half == 0 && t + 1 >= tris)) continue;
                    const float px = x0 + x + 0.5f, py = y0 + y + 0.5f;
                    const float b0 = ((ax[1] - px) * (ay[2] - py) - (ax[2] - px) * (ay[1] - py)) / area;
                    const float b1 = ((ax[2] - px) * (ay[0] - py) - (ax[0] - px) * (ay[2] - py)) / area;
                    const float b2 = 1 - b0 - b1;
                    const Vec3 p = add(add(mul(mesh_.position[idx[0]], b0), mul(mesh_.position[idx[1]], b1)),
                                       mul(mesh_.position[idx[2]], b2));
                    const Vec3 n = normalize(add(add(mul(mesh_.normal[idx[0]], b0), mul(mesh_.normal[idx[1]], b1)),
                                                 mul(mesh_.normal[idx[2]], b2)));
                    const float facing = dot(n, normalize(sub(eye, p)));
                    if (facing < kMinFacing) continue;
                    float u, w, z;
                    if (!projectPoint(v.cam, p, u, w, z) || !std::isfinite(u) || !std::isfinite(w)) continue;
                    if (u < 1 || w < 1 || u > v.cam.width - 2 || w > v.cam.height - 2) continue;
                    const int dx = std::min(depthSize - 1, static_cast<int>(u * depthScale));
                    const int dy = std::min(depthSize - 1, static_cast<int>(w * depthScale));
                    if (z > depth[dy * depthSize + dx] + 0.004f + 0.01f * z) continue;
                    if (sampleAlpha(v, u, w) < kMinAlpha) continue;
                    float rgb[3];
                    sampleColor(v, u, w, rgb);
                    float weight = triangleWeight;
                    if (sharpness_ <= 0.f) {
                        weight = facing * facing;
                        weight *= weight;
                        weight *= facing * facing;  // facing^6: favour the most frontal photos
                    }
                    float* s = &sum_[(static_cast<size_t>(y0 + y) * atlas_ + x0 + x) * 4];
                    s[0] += weight * rgb[0];
                    s[1] += weight * rgb[1];
                    s[2] += weight * rgb[2];
                    s[3] += weight;
                }
        }
    });
}

TexturedMesh Texturer::finish() {
    const size_t tris = mesh_.index.size() / 3;
    TexturedMesh out;
    out.atlasSize = atlas_;
    out.atlas.assign(static_cast<size_t>(atlas_) * atlas_ * 3, 128);

    // Mean colour per triangle, to fill texels and triangles no photo saw.
    std::vector<float> mean(tris * 3, 0.f);
    std::vector<uint8_t> seen(tris, 0);
    for (size_t t = 0; t < tris; ++t) {
        const int c = static_cast<int>(t / 2);
        const int x0 = (c % cellsPerRow_) * cell_, y0 = (c / cellsPerRow_) * cell_;
        float acc[4] = {0, 0, 0, 0};
        for (int y = 0; y < cell_; ++y)
            for (int x = 0; x < cell_; ++x) {
                const bool lowerSide = x + y + 1 < cell_;
                if (lowerSide != (t % 2 == 0) && !(t % 2 == 0 && t + 1 >= tris)) continue;
                const float* s = &sum_[(static_cast<size_t>(y0 + y) * atlas_ + x0 + x) * 4];
                if (s[3] <= 0) continue;
                for (int k = 0; k < 3; ++k) acc[k] += s[k] / s[3];
                acc[3] += 1;
            }
        if (acc[3] > 0) {
            for (int k = 0; k < 3; ++k) mean[t * 3 + k] = acc[k] / acc[3];
            seen[t] = 1;
        }
    }
    // Unseen triangles (underside, deep folds) borrow from their neighbours.
    std::vector<std::vector<uint32_t>> byVertex(mesh_.position.size());
    for (size_t t = 0; t < tris; ++t)
        for (int k = 0; k < 3; ++k) byVertex[mesh_.index[t * 3 + k]].push_back(static_cast<uint32_t>(t));
    for (int pass = 0; pass < 40; ++pass) {
        bool changed = false;
        for (size_t t = 0; t < tris; ++t) {
            if (seen[t]) continue;
            float acc[3] = {0, 0, 0};
            int n = 0;
            for (int k = 0; k < 3; ++k)
                for (uint32_t o : byVertex[mesh_.index[t * 3 + k]])
                    if (seen[o] == 1) {
                        for (int ch = 0; ch < 3; ++ch) acc[ch] += mean[o * 3 + ch];
                        ++n;
                    }
            if (n == 0) continue;
            for (int ch = 0; ch < 3; ++ch) mean[t * 3 + ch] = acc[ch] / n;
            seen[t] = 2;
            changed = true;
        }
        for (auto& s : seen)
            if (s == 2) s = 1;
        if (!changed) break;
    }

    for (size_t t = 0; t < tris; ++t) {
        const int c = static_cast<int>(t / 2);
        const int x0 = (c % cellsPerRow_) * cell_, y0 = (c / cellsPerRow_) * cell_;
        for (int y = 0; y < cell_; ++y)
            for (int x = 0; x < cell_; ++x) {
                const bool lowerSide = x + y + 1 < cell_;
                if (lowerSide != (t % 2 == 0) && !(t % 2 == 0 && t + 1 >= tris)) continue;
                const size_t px = static_cast<size_t>(y0 + y) * atlas_ + x0 + x;
                const float* s = &sum_[px * 4];
                for (int k = 0; k < 3; ++k) {
                    float value = s[3] > 0 ? s[k] / s[3] : mean[t * 3 + k];
                    out.atlas[px * 3 + k] = static_cast<uint8_t>(std::min(255.f, std::max(0.f, value + 0.5f)));
                }
            }
        for (int k = 0; k < 3; ++k) {
            const uint32_t vi = mesh_.index[t * 3 + k];
            out.position.push_back(mesh_.position[vi]);
            out.normal.push_back(mesh_.normal[vi]);
            float x, y;
            corner(t, k, x, y);
            out.uv.push_back(x / atlas_);
            out.uv.push_back(y / atlas_);
        }
    }
    sum_.clear();
    sum_.shrink_to_fit();
    return out;
}

std::vector<uint8_t> encodeJpeg(const std::vector<uint8_t>& rgb, int width, int height, int quality) {
    std::vector<uint8_t> out;
    stbi_write_jpg_to_func(
        [](void* ctx, void* data, int size) {
            auto* v = static_cast<std::vector<uint8_t>*>(ctx);
            const auto* bytes = static_cast<const uint8_t*>(data);
            v->insert(v->end(), bytes, bytes + size);
        },
        &out, width, height, 3, rgb.data(), quality);
    return out;
}

bool loadView(const std::string& imagePath, const std::string& maskPath, View& view) {
    int w, h, n, mw, mh, mn;
    unsigned char* rgb = stbi_load(imagePath.c_str(), &w, &h, &n, 3);
    if (!rgb) return false;
    unsigned char* mask = stbi_load(maskPath.c_str(), &mw, &mh, &mn, 4);
    if (!mask || mw != w || mh != h) {
        stbi_image_free(rgb);
        if (mask) stbi_image_free(mask);
        return false;
    }
    view.cam.width = w;
    view.cam.height = h;
    view.rgb.assign(rgb, rgb + static_cast<size_t>(w) * h * 3);
    view.alpha.resize(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < view.alpha.size(); ++i) view.alpha[i] = mask[i * 4 + 3];
    stbi_image_free(rgb);
    stbi_image_free(mask);
    return true;
}

void glbOrigin(const TexturedMesh& m, float& cx, float& cz) {
    cx = cz = 0.f;
    const size_t nv = m.position.size();
    if (nv == 0) return;
    double sx = 0, sz = 0;
    for (const auto& p : m.position) {
        sx += p.x;
        sz += p.z;
    }
    cx = static_cast<float>(sx / nv);
    cz = static_cast<float>(sz / nv);
}

bool writeTexturedGlb(const TexturedMesh& m, float floorY, const std::vector<uint8_t>& jpeg, const std::string& path) {
    const size_t nv = m.position.size();
    if (nv == 0 || jpeg.empty()) return false;
    float cx, cz;
    glbOrigin(m, cx, cz);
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
    const size_t posBytes = nv * 12, nrmBytes = nv * 12, uvBytes = nv * 8;
    const size_t imgOffset = posBytes + nrmBytes + uvBytes;
    size_t imgPadded = jpeg.size();
    while (imgPadded % 4) ++imgPadded;
    const size_t binSize = imgOffset + imgPadded;
    char json[4096];
    std::snprintf(json, sizeof(json),
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Pict2Obj\"},"
        "\"extensionsUsed\":[\"KHR_materials_unlit\"],"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0,\"name\":\"objet\"}],"
        "\"materials\":[{\"name\":\"photo\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},"
        "\"metallicFactor\":0,\"roughnessFactor\":0.9},\"extensions\":{\"KHR_materials_unlit\":{}}}],"
        "\"samplers\":[{\"magFilter\":9729,\"minFilter\":9729,\"wrapS\":33071,\"wrapT\":33071}],"
        "\"images\":[{\"bufferView\":3,\"mimeType\":\"image/jpeg\"}],"
        "\"textures\":[{\"sampler\":0,\"source\":0}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},"
        "\"material\":0}]}],"
        "\"buffers\":[{\"byteLength\":%zu}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}],"
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\","
        "\"min\":[%g,%g,%g],\"max\":[%g,%g,%g]},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC2\"}]}",
        binSize, posBytes, posBytes, nrmBytes, posBytes + nrmBytes, uvBytes, imgOffset, jpeg.size(),
        nv, mn[0], mn[1], mn[2], mx[0], mx[1], mx[2], nv, nv);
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
    std::fwrite(m.uv.data(), 4, nv * 2, fp);
    std::fwrite(jpeg.data(), 1, jpeg.size(), fp);
    const uint8_t zeros[4] = {0, 0, 0, 0};
    std::fwrite(zeros, 1, imgPadded - jpeg.size(), fp);
    bool ok = std::ferror(fp) == 0;
    std::fclose(fp);
    return ok;
}

}  // namespace gs
