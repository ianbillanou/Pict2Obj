// Desktop test for the on-device Gaussian Splatting trainer.
//   g++ -O2 -std=c++17 -pthread -I app/src/main/cpp tools/gs_test/main.cpp app/src/main/cpp/gs/gs.cpp -o /tmp/gs_test
//   /tmp/gs_test gradcheck | train [resolution] [iterations] [outdir]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "gs/gs.h"
#include "gs/mesh.h"

using namespace gs;

namespace {

struct Scene {
    Vec3 sphereC{0.0f, 0.07f, 0.0f};
    float sphereR = 0.07f;
    Vec3 cubeC{0.065f, 0.035f, 0.04f};
    float cubeH = 0.035f;

    // Returns hit and colour.
    bool trace(const float* o, const float* d, float* rgb) const {
        float best = 1e9f;
        int what = 0;
        float hitN[3] = {0, 0, 0};
        // sphere
        float oc[3] = {o[0] - sphereC.x, o[1] - sphereC.y, o[2] - sphereC.z};
        float b = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
        float c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - sphereR * sphereR;
        float disc = b * b - c;
        if (disc > 0) {
            float t = -b - std::sqrt(disc);
            if (t > 0 && t < best) { best = t; what = 1; }
        }
        // cube (slab test)
        float c3[3] = {cubeC.x, cubeC.y, cubeC.z};
        float tmin = -1e9f, tmax = 1e9f;
        int axis = 0;
        for (int k = 0; k < 3; ++k) {
            float inv = 1.0f / d[k];
            float t0 = (c3[k] - cubeH - o[k]) * inv, t1 = (c3[k] + cubeH - o[k]) * inv;
            if (t0 > t1) std::swap(t0, t1);
            if (t0 > tmin) { tmin = t0; axis = k; }
            tmax = std::min(tmax, t1);
        }
        if (tmin < tmax && tmin > 0 && tmin < best) { best = tmin; what = 2; hitN[axis] = d[axis] > 0 ? -1 : 1; }
        if (!what) return false;
        float p[3] = {o[0] + best * d[0], o[1] + best * d[1], o[2] + best * d[2]};
        float light[3] = {0.4f, 0.8f, 0.3f};
        float ln = std::sqrt(light[0] * light[0] + light[1] * light[1] + light[2] * light[2]);
        if (what == 1) {
            float n[3] = {(p[0] - sphereC.x) / sphereR, (p[1] - sphereC.y) / sphereR, (p[2] - sphereC.z) / sphereR};
            float lat = std::asin(std::max(-1.0f, std::min(1.0f, n[1])));
            float lon = std::atan2(n[2], n[0]);
            int check = (static_cast<int>(std::floor(lat * 4)) + static_cast<int>(std::floor(lon * 4))) & 1;
            float shade = 0.4f + 0.6f * std::max(0.0f, (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]) / ln);
            rgb[0] = (check ? 0.9f : 0.2f) * shade;
            rgb[1] = (check ? 0.3f : 0.5f) * shade;
            rgb[2] = (check ? 0.1f : 0.8f) * shade;
        } else {
            float shade = 0.4f + 0.6f * std::max(0.0f, (hitN[0] * light[0] + hitN[1] * light[1] + hitN[2] * light[2]) / ln);
            int stripe = static_cast<int>(std::floor((p[0] + p[1] + p[2]) * 120)) & 1;
            rgb[0] = (stripe ? 0.1f : 0.95f) * shade;
            rgb[1] = (stripe ? 0.7f : 0.9f) * shade;
            rgb[2] = (stripe ? 0.2f : 0.3f) * shade;
        }
        return true;
    }
};

Camera lookAt(float azDeg, float elDeg, float dist, Vec3 target, int res, float rollDeg) {
    float az = azDeg * M_PI / 180, el = elDeg * M_PI / 180;
    float eye[3] = {target.x + dist * std::cos(el) * std::sin(az), target.y + dist * std::sin(el),
                    target.z + dist * std::cos(el) * std::cos(az)};
    float f[3] = {target.x - eye[0], target.y - eye[1], target.z - eye[2]};
    float fn = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    for (float& v : f) v /= fn;
    float up[3] = {0, 1, 0};
    float r[3] = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
    float rn = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    for (float& v : r) v /= rn;
    float dn[3] = {f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]};
    Camera cam{};
    for (int k = 0; k < 3; ++k) {
        cam.R[k] = r[k];
        cam.R[3 + k] = dn[k];
        cam.R[6 + k] = f[k];
    }
    for (int i = 0; i < 3; ++i) cam.t[i] = -(cam.R[i * 3] * eye[0] + cam.R[i * 3 + 1] * eye[1] + cam.R[i * 3 + 2] * eye[2]);
    float focal = res * 1.1f;
    float roll = rollDeg * M_PI / 180, c = std::cos(roll), s = std::sin(roll);
    cam.A[0] = focal * c; cam.A[1] = -focal * s; cam.A[2] = res / 2.0f;
    cam.A[3] = focal * s; cam.A[4] = focal * c;  cam.A[5] = res / 2.0f;
    cam.width = cam.height = res;
    return cam;
}

View rayTrace(const Scene& scene, const Camera& cam, int ss) {
    View v;
    v.cam = cam;
    const int w = cam.width, h = cam.height;
    v.rgb.assign(w * h * 3, 0);
    v.alpha.assign(w * h, 0);
    auto q = [](float x) { return static_cast<uint8_t>(std::lround(std::min(1.0f, std::max(0.0f, x)) * 255)); };
    float o[3];
    for (int i = 0; i < 3; ++i) o[i] = -(cam.R[i] * cam.t[0] + cam.R[3 + i] * cam.t[1] + cam.R[6 + i] * cam.t[2]);
    float det = cam.A[0] * cam.A[4] - cam.A[1] * cam.A[3];
    for (int py = 0; py < h; ++py)
        for (int px = 0; px < w; ++px) {
            float acc[3] = {0, 0, 0}, accA = 0;
            for (int sy = 0; sy < ss; ++sy)
                for (int sx = 0; sx < ss; ++sx) {
                    float u = px + (sx + 0.5f) / ss - cam.A[2], vv = py + (sy + 0.5f) / ss - cam.A[5];
                    // Pixel centres sit at integer coordinates in the rasterizer.
                    u -= 0.5f; vv -= 0.5f;
                    float xn = (cam.A[4] * u - cam.A[1] * vv) / det;
                    float yn = (-cam.A[3] * u + cam.A[0] * vv) / det;
                    float dc[3] = {xn, yn, 1};
                    float d[3];
                    for (int k = 0; k < 3; ++k) d[k] = cam.R[k] * dc[0] + cam.R[3 + k] * dc[1] + cam.R[6 + k] * dc[2];
                    float dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    for (float& x : d) x /= dn;
                    float rgb[3];
                    if (scene.trace(o, d, rgb)) {
                        for (int k = 0; k < 3; ++k) acc[k] += rgb[k];
                        accA += 1;
                    } else {
                        for (int k = 0; k < 3; ++k) acc[k] += 1;
                    }
                }
            int pi = py * w + px;
            for (int k = 0; k < 3; ++k) v.rgb[pi * 3 + k] = q(acc[k] / (ss * ss));
            v.alpha[pi] = q(accA / (ss * ss));
        }
    return v;
}

void savePpm(const std::string& path, const std::vector<float>& rgb, int w, int h) {
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (float v : rgb) {
        int c = static_cast<int>(std::lround(std::min(1.0f, std::max(0.0f, v)) * 255));
        std::fputc(c, f);
    }
    std::fclose(f);
}

float psnr(const std::vector<float>& a, const std::vector<float>& b) {
    double mse = 0;
    for (size_t i = 0; i < a.size(); ++i) mse += (a[i] - b[i]) * (a[i] - b[i]);
    mse /= a.size();
    return static_cast<float>(10 * std::log10(1.0 / mse));
}

int gradCheck(int argc_n, float epsArg) {
    TrainConfig cfg;
    cfg.threads = 4;
    Trainer trainer(Vec3{0, 0.07f, 0}, Vec3{0.1f, 0.08f, 0.1f}, 0, cfg);
    Camera cam = lookAt(30, 25, 0.4f, Vec3{0, 0.07f, 0}, 64, 17);
    View target;
    target.cam = cam;
    // Black, transparent target: renders over white stay above it, so L1 is smooth here.
    target.rgb.assign(64 * 64 * 3, 0);
    target.alpha.assign(64 * 64, 0);
    Gaussians& g = trainer.gaussiansMutable();
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> U(-1, 1);
    const int n = argc_n;
    g.resize(n);
    for (int i = 0; i < n; ++i) {
        g.mean[i] = Vec3{0.05f * U(rng), 0.07f + 0.05f * U(rng), 0.05f * U(rng)};
        g.logScale[i] = Vec3{std::log(0.01f + 0.01f * std::fabs(U(rng))), std::log(0.01f + 0.01f * std::fabs(U(rng))),
                             std::log(0.005f + 0.01f * std::fabs(U(rng)))};
        for (int k = 0; k < 4; ++k) g.rot[4 * i + k] = U(rng);
        g.opacityRaw[i] = U(rng);
        g.colorRaw[i] = Vec3{U(rng), U(rng), U(rng)};
        for (int k = 0; k < 9; ++k) g.sh1[9 * i + k] = U(rng);
    }
    Gaussians grad;
    grad.resize(n);
    std::fill(grad.mean.begin(), grad.mean.end(), Vec3{0, 0, 0});
    std::fill(grad.logScale.begin(), grad.logScale.end(), Vec3{0, 0, 0});
    std::fill(grad.rot.begin(), grad.rot.end(), 0.0f);
    std::fill(grad.opacityRaw.begin(), grad.opacityRaw.end(), 0.0f);
    std::fill(grad.colorRaw.begin(), grad.colorRaw.end(), Vec3{0, 0, 0});
    std::fill(grad.sh1.begin(), grad.sh1.end(), 0.0f);
    trainer.lossAndGrad(target.cam, target, grad, nullptr);

    auto lossOnly = [&]() {
        Gaussians dummy;
        dummy.resize(n);
        // total loss = rgb L1 + alpha term; lossAndGrad returns only rgb part, so recompute fully
        RenderOutput out;
        const float white[3] = {1, 1, 1};
        render(g, cam, out, white, 4);
        double l = 0;
        for (size_t i = 0; i < out.rgb.size(); ++i) l += out.rgb[i];
        l /= out.rgb.size();
        double la = 0;
        for (float a : out.alpha) la += a;
        la *= cfg.alphaLossWeight / out.alpha.size();
        return l + la;
    };
    int bad = 0, checked = 0;
    auto check = [&](const char* name, float& param, float analytic) {
        const float eps = epsArg;
        float saved = param;
        param = saved + eps;
        double lp = lossOnly();
        param = saved - eps;
        double lm = lossOnly();
        param = saved;
        double numeric = (lp - lm) / (2 * eps);
        double err = std::fabs(numeric - analytic) / std::max(1e-6, std::fabs(numeric) + std::fabs(analytic));
        checked++;
        if (err > 0.05 && std::fabs(numeric - analytic) > 1e-6) {
            bad++;
            std::printf("  %-10s numeric %.6g analytic %.6g (rel err %.3f)\n", name, numeric, analytic, err);
        }
    };
    for (int i = 0; i < n; ++i) {
        check("mean.x", g.mean[i].x, grad.mean[i].x);
        check("mean.y", g.mean[i].y, grad.mean[i].y);
        check("mean.z", g.mean[i].z, grad.mean[i].z);
        check("scale.x", g.logScale[i].x, grad.logScale[i].x);
        check("scale.z", g.logScale[i].z, grad.logScale[i].z);
        for (int k = 0; k < 4; ++k) check("rot", g.rot[4 * i + k], grad.rot[4 * i + k]);
        check("opacity", g.opacityRaw[i], grad.opacityRaw[i]);
        check("color.r", g.colorRaw[i].x, grad.colorRaw[i].x);
        check("sh1", g.sh1[9 * i + 4], grad.sh1[9 * i + 4]);
    }
    std::printf("gradcheck: %d / %d mismatches\n", bad, checked);
    return bad > checked / 20 ? 1 : 0;
}

int train(int res, int iterations, const std::string& outDir) {
    Scene scene;
    TrainConfig cfg;
    cfg.iterations = iterations;
    cfg.densifyUntil = iterations * 2 / 3;
    Vec3 center{0.02f, 0.07f, 0.0f};
    Trainer trainer(center, Vec3{0.1f, 0.075f, 0.1f}, 0.3f, cfg);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> roll(-20, 20);
    auto t0 = std::chrono::steady_clock::now();
    int count = 0;
    for (float el : {12.0f, 35.0f, 60.0f})
        for (int k = 0; k < 24; ++k) {
            trainer.addView(rayTrace(scene, lookAt(k * 15.0f + el, el, 0.42f, center, res, roll(rng)), 2));
            count++;
        }
    auto t1 = std::chrono::steady_clock::now();
    int init = trainer.initFromMasks(64);
    auto t2 = std::chrono::steady_clock::now();
    std::printf("%d views %dpx rendered in %.1fs; init %d gaussians in %.2fs\n", count, res,
                std::chrono::duration<float>(t1 - t0).count(), init, std::chrono::duration<float>(t2 - t1).count());
    float running = 0;
    for (int it = 1; it <= iterations; ++it) {
        float l = trainer.step();
        running = it == 1 ? l : 0.98f * running + 0.02f * l;
        if (it % 250 == 0 || it == iterations) {
            float el = std::chrono::duration<float>(std::chrono::steady_clock::now() - t2).count();
            std::printf("it %5d  loss %.4f  gaussians %6zu  %.1fs\n", it, running, trainer.gaussianCount(), el);
            std::fflush(stdout);
        }
    }
    // Held-out views between the training rings.
    float sum = 0;
    int k = 0;
    for (float az : {7.0f, 100.0f, 222.0f})
        for (float el : {22.0f, 48.0f}) {
            Camera cam = lookAt(az, el, 0.42f, center, res, 0);
            View gt = rayTrace(scene, cam, 2);
            RenderOutput out;
            const float white[3] = {1, 1, 1};
            trainer.render(cam, out, white);
            std::vector<float> truth(gt.rgb.begin(), gt.rgb.end());
            for (float& x : truth) x /= 255;
            float p = psnr(out.rgb, truth);
            sum += p;
            if (k == 0) {
                savePpm(outDir + "/render.ppm", out.rgb, res, res);
                savePpm(outDir + "/truth.ppm", truth, res, res);
            }
            k++;
        }
    std::printf("held-out PSNR %.2f dB\n", sum / k);
    trainer.savePly(outDir + "/model.ply");
    trainer.saveSplat(outDir + "/model.splat");
    trainer.saveModel(outDir + "/model.pgs");
    Gaussians back;
    if (!loadModel(outDir + "/model.pgs", back) || back.size() != trainer.gaussianCount()) {
        std::printf("model reload FAILED\n");
        return 1;
    }
    return 0;
}

int trainDataset(const std::string& dir, int iterations) {
    FILE* f = std::fopen((dir + "/cameras.txt").c_str(), "r");
    if (!f) return 2;
    int res;
    float box[7];
    std::fscanf(f, "%d", &res);
    for (float& b : box) std::fscanf(f, "%f", &b);
    TrainConfig cfg;
    cfg.iterations = iterations;
    cfg.densifyFrom = iterations / 10;
    cfg.densifyUntil = iterations * 2 / 3;
    Trainer trainer(Vec3{box[0], box[1], box[2]}, Vec3{box[3], box[4], box[5]}, box[6], cfg);
    FILE* raw = std::fopen((dir + "/views.raw").c_str(), "rb");
    std::vector<Camera> cams;
    std::vector<View> views;
    for (;;) {
        Camera cam{};
        bool ok = true;
        for (float& x : cam.R) ok &= std::fscanf(f, "%f", &x) == 1;
        for (float& x : cam.t) ok &= std::fscanf(f, "%f", &x) == 1;
        for (float& x : cam.A) ok &= std::fscanf(f, "%f", &x) == 1;
        if (!ok) break;
        cam.width = cam.height = res;
        View v;
        v.cam = cam;
        std::vector<uint8_t> px(res * res * 4);
        if (std::fread(px.data(), 1, px.size(), raw) != px.size()) break;
        v.rgb.resize(res * res * 3);
        v.alpha.resize(res * res);
        for (int i = 0; i < res * res; ++i) {
            for (int k = 0; k < 3; ++k) v.rgb[i * 3 + k] = px[i * 4 + k];
            v.alpha[i] = px[i * 4 + 3];
        }
        views.push_back(v);
    }
    std::fclose(f);
    std::fclose(raw);
    // Every 8th view is held out.
    for (size_t i = 0; i < views.size(); ++i)
        if (i % 8 != 3) trainer.addView(views[i]);
    auto t0 = std::chrono::steady_clock::now();
    int init;
    FILE* objFile = std::fopen((dir + "/object.txt").c_str(), "r");
    float obj[5];
    if (objFile && std::getenv("GS_SURFACE_INIT") && std::fscanf(objFile, "%f %f %f %f %f", &obj[0], &obj[1], &obj[2], &obj[3], &obj[4]) == 5) {
        init = trainer.initFromSurface(Vec3{obj[0], obj[1], obj[2]}, obj[3], obj[4]);
    } else {
        init = trainer.initFromMasks(64);
    }
    if (objFile) std::fclose(objFile);
    std::printf("%zu views, init %d gaussians\n", views.size(), init);
    float running = 0;
    for (int it = 1; it <= iterations; ++it) {
        float l = trainer.step();
        running = it == 1 ? l : 0.98f * running + 0.02f * l;
        if (it % 250 == 0 || it == iterations) {
            float el = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count();
            std::printf("it %5d  loss %.4f  gaussians %6zu  %.1fs\n", it, running, trainer.gaussianCount(), el);
            std::fflush(stdout);
        }
    }
    {
        const auto& off = trainer.viewOffsets();
        int ti = 0;
        for (size_t i = 0; i < views.size(); ++i) {
            if (i % 8 == 3) continue;
            Camera cam = views[i].cam;
            cam.A[2] += off[2 * ti];
            cam.A[5] += off[2 * ti + 1];
            RenderOutput out;
            const float white[3] = {1, 1, 1};
            trainer.render(cam, out, white);
            std::vector<float> truth(views[i].rgb.begin(), views[i].rgb.end());
            for (float& x : truth) x /= 255;
            std::printf("train view %2zu psnr %.1f offset %.1f %.1f\n", i, psnr(out.rgb, truth), off[2 * ti], off[2 * ti + 1]);
            if (i == 24 || i == 21) {
                savePpm(dir + "/train_render" + std::to_string(i) + ".ppm", out.rgb, cam.width, cam.height);
                savePpm(dir + "/train_truth" + std::to_string(i) + ".ppm", truth, cam.width, cam.height);
            }
            ti++;
        }
    }
    trainer.pruneForExport();
    {
        // Orbit views like the in-app viewer, to spot floaters and distortions.
        float c[3] = {0, 0, 0};
        int nc = 0;
        for (const auto& m : trainer.gaussians().mean) { c[0] += m.x; c[1] += m.y; c[2] += m.z; nc++; }
        Vec3 center{c[0] / nc, c[1] / nc, c[2] / nc};
        std::vector<float> strip(4 * 256 * 256 * 3);
        for (int k = 0; k < 4; ++k) {
            Camera cam = lookAt(k * 90.0f + 20, 30, 0.25f, center, 256, 0);
            RenderOutput out;
            const float white[3] = {1, 1, 1};
            trainer.render(cam, out, white);
            for (int y = 0; y < 256; ++y)
                for (int x = 0; x < 256; ++x)
                    for (int ch = 0; ch < 3; ++ch)
                        strip[(y * 1024 + k * 256 + x) * 3 + ch] = out.rgb[(y * 256 + x) * 3 + ch];
        }
        savePpm(dir + "/orbit.ppm", strip, 1024, 256);
    }
    std::printf("after export prune: %zu gaussians\n", trainer.gaussianCount());
    float sum = 0;
    int k = 0;
    for (size_t i = 3; i < views.size(); i += 8) {
        RenderOutput out;
        const float white[3] = {1, 1, 1};
        trainer.render(views[i].cam, out, white);
        std::vector<float> truth(views[i].rgb.begin(), views[i].rgb.end());
        for (float& x : truth) x /= 255;
        sum += psnr(out.rgb, truth);
        k++;
        if (k <= 3) {
            savePpm(dir + "/heldout_" + std::to_string(k) + "_render.ppm", out.rgb, res, res);
            savePpm(dir + "/heldout_" + std::to_string(k) + "_truth.ppm", truth, res, res);
        }
    }
    std::printf("held-out PSNR %.2f dB over %d views\n", sum / k, k);
    trainer.savePly(dir + "/model.ply");
    trainer.saveModel(dir + "/model.pgs");
    return 0;
}

int meshDataset(const std::string& dir, int resolution) {
    FILE* f = std::fopen((dir + "/cameras.txt").c_str(), "r");
    FILE* o = std::fopen((dir + "/object.txt").c_str(), "r");
    FILE* raw = std::fopen((dir + "/views.raw").c_str(), "rb");
    if (!f || !o || !raw) return 2;
    int res;
    float box[7], obj[5];
    if (std::fscanf(f, "%d", &res) != 1) return 2;
    for (float& b : box) if (std::fscanf(f, "%f", &b) != 1) return 2;
    for (float& b : obj) if (std::fscanf(o, "%f", &b) != 1) return 2;
    std::vector<View> views;
    for (;;) {
        Camera cam{};
        bool ok = true;
        for (float& x : cam.R) ok &= std::fscanf(f, "%f", &x) == 1;
        for (float& x : cam.t) ok &= std::fscanf(f, "%f", &x) == 1;
        for (float& x : cam.A) ok &= std::fscanf(f, "%f", &x) == 1;
        if (!ok) break;
        cam.width = cam.height = res;
        View v;
        v.cam = cam;
        std::vector<uint8_t> px(res * res * 4);
        if (std::fread(px.data(), 1, px.size(), raw) != px.size()) break;
        v.rgb.resize(res * res * 3);
        v.alpha.resize(res * res);
        for (int i = 0; i < res * res; ++i) {
            for (int k = 0; k < 3; ++k) v.rgb[i * 3 + k] = px[i * 4 + k];
            v.alpha[i] = px[i * 4 + 3];
        }
        views.push_back(v);
    }
    auto t0 = std::chrono::steady_clock::now();
    MeshParams p;
    p.center = Vec3{obj[0], obj[1], obj[2]};
    p.radius = obj[3];
    p.floorY = obj[4];
    p.resolution = resolution;
    Mesh m = buildMesh(views, p, 0);
    float el = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count();
    std::printf("mesh: %zu vertices, %zu triangles in %.2fs from %zu views\n", m.position.size(), m.index.size() / 3, el, views.size());
    return writeGlb(m, p.floorY, dir + "/model.glb") ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "gradcheck";
    if (mode == "mesh") return meshDataset(argv[2], argc > 3 ? std::atoi(argv[3]) : 128);
    if (mode == "dataset") return trainDataset(argv[2], argc > 3 ? std::atoi(argv[3]) : 2000);
    if (mode == "gradcheck") return gradCheck(argc > 2 ? std::atoi(argv[2]) : 40, argc > 3 ? std::atof(argv[3]) : 1e-3f);
    int res = argc > 2 ? std::atoi(argv[2]) : 256;
    int iters = argc > 3 ? std::atoi(argv[3]) : 2000;
    std::string out = argc > 4 ? argv[4] : "/tmp";
    return train(res, iters, out);
}
