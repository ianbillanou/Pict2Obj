#include <android/log.h>
#include <jni.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include <string>

#include "gs/gs.h"
#include "gs/mesh.h"
#include "gs/texture.h"

namespace {

constexpr int kJpegQuality = 90;

std::string str(JNIEnv* env, jstring s) {
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

// Loads texture view [v] (JPEG + PNG mask) with its camera from the packed [cams] (18 floats each).
bool loadTextureView(JNIEnv* env, jobjectArray images, jobjectArray masks, const std::vector<float>& cams, int v, gs::View& view) {
    auto image = static_cast<jstring>(env->GetObjectArrayElement(images, v));
    auto mask = static_cast<jstring>(env->GetObjectArrayElement(masks, v));
    const bool ok = image && mask && gs::loadView(str(env, image), str(env, mask), view);
    if (image) env->DeleteLocalRef(image);
    if (mask) env->DeleteLocalRef(mask);
    if (!ok || cams.size() < static_cast<size_t>(v + 1) * 18) return false;
    const int w = view.cam.width, h = view.cam.height;
    std::memcpy(view.cam.R, &cams[v * 18], 9 * sizeof(float));
    std::memcpy(view.cam.t, &cams[v * 18 + 9], 3 * sizeof(float));
    std::memcpy(view.cam.A, &cams[v * 18 + 12], 6 * sizeof(float));
    view.cam.width = w;
    view.cam.height = h;
    return true;
}

}  // namespace

extern "C" {

// views: ARGB int arrays (alpha = mask), all size×size. cameras: 18 floats per view (R, t, A).
// params: object centre xyz, radius, floor height, then one close-up flag per view.

JNIEXPORT jint JNICALL Java_com_pict2obj_mesh_NativeMesh_nativeBuild(
    JNIEnv* env, jclass, jobjectArray pixels, jfloatArray cameras, jint size, jfloatArray params,
    jobjectArray texImages, jobjectArray texMasks, jfloatArray texCameras, jint atlasSize, jfloatArray options,
    jstring glbPath, jstring photosPath) {
    // options: [voxels across the object, photo alignment passes, best-photo sharpness (0 = blend),
    // even out brightness and colour between photos (0/1), preference for the most detailed photo,
    // hollows from multi-view depth (0/1)].
    float opt[6] = {192.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (options) env->GetFloatArrayRegion(options, 0, std::min<jsize>(6, env->GetArrayLength(options)), opt);
    const int resolution = std::max(64, std::min(384, static_cast<int>(opt[0])));
    const int alignPasses = std::max(0, std::min(5, static_cast<int>(opt[1])));
    const float sharpness = std::max(0.f, std::min(50.f, opt[2]));
    const bool equalize = opt[3] > 0.5f;
    const int count = env->GetArrayLength(pixels);
    std::vector<float> cams(count * 18);
    env->GetFloatArrayRegion(cameras, 0, count * 18, cams.data());
    std::vector<float> p(env->GetArrayLength(params), 0.0f);
    env->GetFloatArrayRegion(params, 0, static_cast<jsize>(p.size()), p.data());
    if (p.size() < 5 || count < 1 || size < 8) return 0;
    std::vector<gs::View> views(count);
    for (int v = 0; v < count; ++v) {
        gs::View& view = views[v];
        view.partial = 5 + v < static_cast<int>(p.size()) && p[5 + v] > 0.5f;
        std::memcpy(view.cam.R, &cams[v * 18], 9 * sizeof(float));
        std::memcpy(view.cam.t, &cams[v * 18 + 9], 3 * sizeof(float));
        std::memcpy(view.cam.A, &cams[v * 18 + 12], 6 * sizeof(float));
        view.cam.width = view.cam.height = size;
        auto arr = static_cast<jintArray>(env->GetObjectArrayElement(pixels, v));
        const int n = size * size;
        view.rgb.resize(n * 3);
        view.alpha.resize(n);
        jint* px = env->GetIntArrayElements(arr, nullptr);
        for (int i = 0; i < n; ++i) {
            uint32_t c = static_cast<uint32_t>(px[i]);
            view.alpha[i] = static_cast<uint8_t>(c >> 24);
            view.rgb[i * 3] = static_cast<uint8_t>(c >> 16);
            view.rgb[i * 3 + 1] = static_cast<uint8_t>(c >> 8);
            view.rgb[i * 3 + 2] = static_cast<uint8_t>(c);
        }
        env->ReleaseIntArrayElements(arr, px, JNI_ABORT);
        env->DeleteLocalRef(arr);
    }
    gs::MeshParams mp;
    mp.center = gs::Vec3{p[0], p[1], p[2]};
    mp.radius = p[3];
    mp.floorY = p[4];
    mp.resolution = resolution;
    mp.autoAgreement = true;  // tolerant hull: agreement chosen per scan from the silhouette errors
    mp.multiView = opt[5] > 0.5f;
    gs::Mesh mesh = gs::buildMesh(views, mp, 0);
    views.clear();
    views.shrink_to_fit();
    if (mesh.index.empty()) return 0;

    // Photo texture from the full-size cut-out views, loaded one at a time.
    const int texCount = texImages ? env->GetArrayLength(texImages) : 0;
    if (texCount > 0) {
        std::vector<float> tc(texCount * 18);
        env->GetFloatArrayRegion(texCameras, 0, texCount * 18, tc.data());
        // Optional first passes on reduced copies (so all of them fit in memory at once): even
        // out brightness and colour between the photos (exposure and white balance drift during
        // the capture), then line up every photo with the others on the mesh (small 2D shift each).
        std::vector<std::pair<float, float>> shifts(texCount, {0.f, 0.f});
        std::vector<std::array<float, 3>> gains(texCount, {1.f, 1.f, 1.f});
        std::vector<int> reducedWidth(texCount, 0), fullWidth(texCount, 0);
        if (alignPasses > 0 || equalize) {
            std::vector<gs::View> reduced(texCount);
            for (int v = 0; v < texCount; ++v) {
                gs::View view;
                if (!loadTextureView(env, texImages, texMasks, tc, v, view)) continue;
                fullWidth[v] = view.cam.width;
                reduced[v] = gs::reduceView(view, 512);
                reducedWidth[v] = reduced[v].cam.width;
            }
            if (equalize) {
                gains = gs::colorGains(mesh, reduced, 0);
                for (int v = 0; v < texCount; ++v) gs::applyGains(reduced[v], gains[v]);
            }
            if (alignPasses > 0) shifts = gs::alignViews(mesh, reduced, alignPasses, 0);
        }
        gs::Texturer texturer(mesh, atlasSize, 0, sharpness);
        texturer.setDetailWeight(std::isfinite(opt[4]) ? opt[4] : 0.f);
        int used = 0;
        for (int v = 0; v < texCount; ++v) {
            gs::View view;
            if (!loadTextureView(env, texImages, texMasks, tc, v, view)) continue;
            if (equalize && v < static_cast<int>(gains.size())) gs::applyGains(view, gains[v]);
            if (reducedWidth[v] > 0 && v < static_cast<int>(shifts.size())) {
                const float k = static_cast<float>(view.cam.width) / reducedWidth[v];
                view.cam.A[2] += shifts[v].first * k;
                view.cam.A[5] += shifts[v].second * k;
            }
            texturer.addView(view);
            ++used;
        }
        if (used > 0) {
            gs::TexturedMesh textured = texturer.finish();
            std::vector<uint8_t> jpeg = gs::encodeJpeg(textured.atlas, textured.atlasSize, textured.atlasSize, kJpegQuality);
            if (gs::writeTexturedGlb(textured, mp.floorY, jpeg, str(env, glbPath))) {
                // For the viewer's photo mode: where the GLB origin sits in the scan, then per
                // texture view its alignment shift (its own pixels) and colour gains.
                if (photosPath) {
                    float cx, cz;
                    gs::glbOrigin(textured, cx, cz);
                    if (FILE* f = std::fopen(str(env, photosPath).c_str(), "w")) {
                        std::fprintf(f, "%g %g %g\n%d\n", cx, mp.floorY, cz, texCount);
                        for (int v = 0; v < texCount; ++v) {
                            float dx = 0.f, dy = 0.f;
                            if (reducedWidth[v] > 0 && v < static_cast<int>(shifts.size())) {
                                const float k = static_cast<float>(fullWidth[v]) / reducedWidth[v];
                                dx = shifts[v].first * k;
                                dy = shifts[v].second * k;
                            }
                            const std::array<float, 3>& g = gains[v];
                            std::fprintf(f, "%g %g %d %g %g %g\n", dx, dy, fullWidth[v], g[0], g[1], g[2]);
                        }
                        std::fclose(f);
                    }
                }
                return static_cast<jint>(textured.position.size());
            }
        }
    }
    if (!gs::writeGlb(mesh, mp.floorY, str(env, glbPath))) return 0;
    return static_cast<jint>(mesh.position.size());
}

}  // extern "C"
