#include <android/log.h>
#include <dlfcn.h>
#include <jni.h>

#include <cstring>
#include <memory>
#include <vector>
#include <string>

#include "gs/gs.h"
#include "gs/mesh.h"
#include "gs/texture.h"

namespace {

constexpr int kJpegQuality = 90;

struct Handle {
    std::unique_ptr<gs::Trainer> trainer;  // null when only viewing a saved model
    gs::Gaussians viewOnly;
    const gs::Gaussians& gaussians() const { return trainer ? trainer->gaussians() : viewOnly; }
};

Handle* get(jlong h) { return reinterpret_cast<Handle*>(h); }

gs::Camera toCamera(JNIEnv* env, jfloatArray r, jfloatArray t, jfloatArray a, jint w, jint h) {
    gs::Camera cam{};
    env->GetFloatArrayRegion(r, 0, 9, cam.R);
    env->GetFloatArrayRegion(t, 0, 3, cam.t);
    env->GetFloatArrayRegion(a, 0, 6, cam.A);
    cam.width = w;
    cam.height = h;
    return cam;
}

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

JNIEXPORT jlong JNICALL Java_com_pict2obj_recon_NativeSplat_nativeCreateTrainer(
    JNIEnv* env, jclass, jfloatArray box, jint iterations) {
    float b[7];
    env->GetFloatArrayRegion(box, 0, 7, b);
    gs::TrainConfig cfg;
    cfg.iterations = iterations;
    cfg.densifyFrom = iterations / 10;
    cfg.densifyUntil = iterations * 2 / 3;
    auto* h = new Handle();
    h->trainer = std::make_unique<gs::Trainer>(gs::Vec3{b[0], b[1], b[2]}, gs::Vec3{b[3], b[4], b[5]}, b[6], cfg);
    return reinterpret_cast<jlong>(h);
}

JNIEXPORT jlong JNICALL Java_com_pict2obj_recon_NativeSplat_nativeLoad(JNIEnv* env, jclass, jstring path) {
    auto* h = new Handle();
    const std::string file = str(env, path);
    const bool ply = file.size() > 4 && file.compare(file.size() - 4, 4, ".ply") == 0;
    if (!(ply ? gs::loadPly(file, h->viewOnly) : gs::loadModel(file, h->viewOnly))) {
        delete h;
        return 0;
    }
    return reinterpret_cast<jlong>(h);
}

JNIEXPORT void JNICALL Java_com_pict2obj_recon_NativeSplat_nativeAddView(
    JNIEnv* env, jclass, jlong handle, jintArray argb, jint w, jint h, jfloatArray r, jfloatArray t, jfloatArray a) {
    gs::View view;
    view.cam = toCamera(env, r, t, a, w, h);
    const int n = w * h;
    view.rgb.resize(n * 3);
    view.alpha.resize(n);
    jint* px = env->GetIntArrayElements(argb, nullptr);
    for (int i = 0; i < n; ++i) {
        uint32_t p = static_cast<uint32_t>(px[i]);
        view.alpha[i] = static_cast<uint8_t>(p >> 24);
        view.rgb[i * 3] = static_cast<uint8_t>(p >> 16);
        view.rgb[i * 3 + 1] = static_cast<uint8_t>(p >> 8);
        view.rgb[i * 3 + 2] = static_cast<uint8_t>(p);
    }
    env->ReleaseIntArrayElements(argb, px, JNI_ABORT);
    get(handle)->trainer->addView(std::move(view));
}

// object: centre xyz, radius, floor height.
JNIEXPORT jint JNICALL Java_com_pict2obj_recon_NativeSplat_nativeInit(JNIEnv* env, jclass, jlong handle, jfloatArray object) {
    float o[5];
    env->GetFloatArrayRegion(object, 0, 5, o);
    return get(handle)->trainer->initFromSurface(gs::Vec3{o[0], o[1], o[2]}, o[3], o[4]);
}

JNIEXPORT jfloat JNICALL Java_com_pict2obj_recon_NativeSplat_nativeStep(JNIEnv*, jclass, jlong handle, jint steps) {
    float loss = 0;
    for (int i = 0; i < steps; ++i) loss = get(handle)->trainer->step();
    return loss;
}

JNIEXPORT jint JNICALL Java_com_pict2obj_recon_NativeSplat_nativeCount(JNIEnv*, jclass, jlong handle) {
    return static_cast<jint>(get(handle)->gaussians().size());
}

JNIEXPORT void JNICALL Java_com_pict2obj_recon_NativeSplat_nativeRender(
    JNIEnv* env, jclass, jlong handle, jfloatArray r, jfloatArray t, jfloatArray a, jint w, jint h, jintArray out) {
    gs::Camera cam = toCamera(env, r, t, a, w, h);
    gs::RenderOutput result;
    const float white[3] = {1, 1, 1};
    gs::render(get(handle)->gaussians(), cam, result, white, 0);
    const int n = w * h;
    jint* px = env->GetIntArrayElements(out, nullptr);
    auto q = [](float v) { return static_cast<uint32_t>(v <= 0 ? 0 : v >= 1 ? 255 : v * 255 + 0.5f); };
    for (int i = 0; i < n; ++i) {
        px[i] = static_cast<jint>(0xFF000000u | q(result.rgb[i * 3]) << 16 | q(result.rgb[i * 3 + 1]) << 8 |
                                  q(result.rgb[i * 3 + 2]));
    }
    env->ReleaseIntArrayElements(out, px, 0);
}

JNIEXPORT jboolean JNICALL Java_com_pict2obj_recon_NativeSplat_nativeSave(
    JNIEnv* env, jclass, jlong handle, jstring model, jstring ply) {
    gs::Trainer& t = *get(handle)->trainer;
    t.pruneForExport();
    return t.saveModel(str(env, model)) && t.savePly(str(env, ply));
}

JNIEXPORT void JNICALL Java_com_pict2obj_recon_NativeSplat_nativeRelease(JNIEnv*, jclass, jlong handle) {
    delete get(handle);
}

// views: ARGB int arrays (alpha = mask), all size×size. cameras: 18 floats per view (R, t, A).
// params: object centre xyz, radius, floor height, then one close-up flag per view.

JNIEXPORT jint JNICALL Java_com_pict2obj_mesh_NativeMesh_nativeBuild(
    JNIEnv* env, jclass, jobjectArray pixels, jfloatArray cameras, jint size, jfloatArray params,
    jobjectArray texImages, jobjectArray texMasks, jfloatArray texCameras, jint atlasSize, jfloatArray options,
    jstring splatPath, jstring glbPath) {
    // options: [voxels across the object, photo alignment passes, best-photo sharpness (0 = blend)].
    float opt[3] = {192.f, 0.f, 0.f};
    if (options) env->GetFloatArrayRegion(options, 0, std::min<jsize>(3, env->GetArrayLength(options)), opt);
    const int resolution = std::max(64, std::min(384, static_cast<int>(opt[0])));
    const int alignPasses = std::max(0, std::min(5, static_cast<int>(opt[1])));
    const float sharpness = std::max(0.f, std::min(50.f, opt[2]));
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
    gs::SurfacePoints surface;
    if (splatPath) {
        surface = gs::readSplatSurface(str(env, splatPath), 0.3f);
        __android_log_print(ANDROID_LOG_INFO, "Pict2Obj", "Mesh: %zu splat surface points", surface.center.size());
        if (surface.center.size() >= 1000) mp.surface = &surface;
    }
    gs::Mesh mesh = gs::buildMesh(views, mp, 0);
    views.clear();
    views.shrink_to_fit();
    if (mesh.index.empty()) return 0;

    // Photo texture from the full-size cut-out views, loaded one at a time.
    const int texCount = texImages ? env->GetArrayLength(texImages) : 0;
    if (texCount > 0) {
        std::vector<float> tc(texCount * 18);
        env->GetFloatArrayRegion(texCameras, 0, texCount * 18, tc.data());
        // Optional first pass: line up every photo with the others on the mesh (small 2D shift
        // each), using reduced copies so all of them fit in memory at once.
        std::vector<std::pair<float, float>> shifts(texCount, {0.f, 0.f});
        std::vector<int> reducedWidth(texCount, 0);
        if (alignPasses > 0) {
            std::vector<gs::View> reduced(texCount);
            for (int v = 0; v < texCount; ++v) {
                gs::View view;
                if (!loadTextureView(env, texImages, texMasks, tc, v, view)) continue;
                reduced[v] = gs::reduceView(view, 512);
                reducedWidth[v] = reduced[v].cam.width;
            }
            shifts = gs::alignViews(mesh, reduced, alignPasses, 0);
        }
        gs::Texturer texturer(mesh, atlasSize, 0, sharpness);
        int used = 0;
        for (int v = 0; v < texCount; ++v) {
            gs::View view;
            if (!loadTextureView(env, texImages, texMasks, tc, v, view)) continue;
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
                return static_cast<jint>(textured.position.size());
            }
        }
    }
    if (!gs::writeGlb(mesh, mp.floorY, str(env, glbPath))) return 0;
    return static_cast<jint>(mesh.position.size());
}

// --- GPU Gaussian Splatting (Brush, libpict2obj_brush.so, loaded on demand) ---

struct BrushOptions {
    uint32_t steps, maxResolution, maxSplats, shDegree;
};
using BrushProgress = int32_t (*)(uint32_t iter, uint32_t splats, void* user);
using BrushTrainFn = int32_t (*)(const char*, const char*, const char*, BrushOptions, BrushProgress, void*);

static BrushTrainFn brushTrain() {
    static BrushTrainFn fn = []() -> BrushTrainFn {
        void* lib = dlopen("libpict2obj_brush.so", RTLD_NOW);
        if (!lib) {
            __android_log_print(ANDROID_LOG_ERROR, "Pict2Obj", "Brush unavailable: %s", dlerror());
            return nullptr;
        }
        return reinterpret_cast<BrushTrainFn>(dlsym(lib, "pict2obj_brush_train"));
    }();
    return fn;
}

struct BrushContext {
    JavaVM* vm;
    jobject listener;
    jmethodID method;
};

static int32_t brushProgress(uint32_t iter, uint32_t splats, void* user) {
    auto* ctx = static_cast<BrushContext*>(user);
    JNIEnv* env = nullptr;
    bool attached = false;
    if (ctx->vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
        if (ctx->vm->AttachCurrentThread(&env, nullptr) != JNI_OK) return 1;
        attached = true;
    }
    jboolean keepGoing = env->CallBooleanMethod(ctx->listener, ctx->method, static_cast<jint>(iter), static_cast<jint>(splats));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        keepGoing = JNI_FALSE;
    }
    if (attached) ctx->vm->DetachCurrentThread();
    return keepGoing ? 1 : 0;
}

JNIEXPORT jboolean JNICALL Java_com_pict2obj_recon_BrushTrainer_nativeAvailable(JNIEnv*, jclass) {
    return brushTrain() != nullptr;
}

// options = steps, max resolution, max splats, SH degree. Returns 0 ok, 1 error, 2 cancelled, 3 unavailable.
JNIEXPORT jint JNICALL Java_com_pict2obj_recon_BrushTrainer_nativeTrain(
    JNIEnv* env, jclass, jstring dataset, jstring exportDir, jstring exportName, jintArray options, jobject listener) {
    BrushTrainFn fn = brushTrain();
    if (!fn) return 3;
    jint o[4];
    env->GetIntArrayRegion(options, 0, 4, o);
    BrushContext ctx{};
    env->GetJavaVM(&ctx.vm);
    ctx.listener = listener;
    jclass cls = env->GetObjectClass(listener);
    ctx.method = env->GetMethodID(cls, "onProgress", "(II)Z");
    env->DeleteLocalRef(cls);
    if (!ctx.method) return 1;
    BrushOptions opts{static_cast<uint32_t>(o[0]), static_cast<uint32_t>(o[1]), static_cast<uint32_t>(o[2]), static_cast<uint32_t>(o[3])};
    const std::string d = str(env, dataset), e = str(env, exportDir), n = str(env, exportName);
    return fn(d.c_str(), e.c_str(), n.c_str(), opts, brushProgress, &ctx);
}

}  // extern "C"
