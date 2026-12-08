#include <android/log.h>
#include <jni.h>

#include <memory>
#include <string>

#include "gs/gs.h"

namespace {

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
    if (!gs::loadModel(str(env, path), h->viewOnly)) {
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

JNIEXPORT jint JNICALL Java_com_pict2obj_recon_NativeSplat_nativeInit(JNIEnv*, jclass, jlong handle) {
    return get(handle)->trainer->initFromMasks(64);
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

}  // extern "C"
