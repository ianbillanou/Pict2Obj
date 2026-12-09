// Gaussian Splatting trainer running on the phone's CPU.
// Object-centric: views come pre-masked (white background) with their alpha masks.
#pragma once

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace gs {

struct Vec3 { float x, y, z; };

// A training/rendering camera. World→camera follows the OpenCV convention (x right, y down,
// z forward). Pixel = A · (x/z, y/z, 1); A is any 2×3 affine (intrinsics and in-plane roll/crop).
struct Camera {
    float R[9];   // world→camera rotation, row-major
    float t[3];
    float A[6];   // row-major 2×3
    int width, height;
};

struct View {
    Camera cam;
    std::vector<uint8_t> rgb;    // width*height*3, already composited on white
    std::vector<uint8_t> alpha;  // width*height
    bool partial = false;        // close-up: the object may run past the frame
};

struct Gaussians {
    std::vector<Vec3> mean;
    std::vector<Vec3> logScale;
    std::vector<float> rot;        // 4 per gaussian (w, x, y, z), not normalised
    std::vector<float> opacityRaw; // logit
    std::vector<Vec3> colorRaw;    // logit of RGB in [0,1]
    std::vector<float> sh1;        // 9 per gaussian: view-dependent colour (degree-1 SH, RGB × 3)
    size_t size() const { return mean.size(); }
    void resize(size_t n);
};

struct RenderOutput {
    std::vector<float> rgb;    // w*h*3
    std::vector<float> alpha;  // w*h
};

struct TrainConfig {
    int iterations = 3000;
    int densifyFrom = 300;
    int densifyUntil = 2000;
    int densifyEvery = 100;
    float densifyGradThreshold = 0.0002f;  // in NDC units, as in the reference implementation
    int maxGaussians = 200000;
    float alphaLossWeight = 0.5f;
    int threads = 0;  // 0 = hardware concurrency
    unsigned seed = 1;
};

class Trainer {
public:
    // Box: object bounding box (camera world frame), given by centre and half extents along world
    // axes after rotating by yaw around +y... we only need a bounding sphere and an AABB-ish region.
    Trainer(Vec3 boxCenter, Vec3 boxHalf, float boxYawRad, TrainConfig config);

    void addView(View view);
    // Builds the initial gaussians by carving the box with the masks (visual hull).
    // Returns the number of gaussians created.
    int initFromMasks(int gridResolution = 64);
    // Seeds flat gaussians on the visual-hull surface, coloured from the photos: a far better start
    // than the voxel shell. Falls back to initFromMasks when the mesh is empty.
    int initFromSurface(Vec3 objectCenter, float objectRadius, float floorY);

    // One optimisation step on a random view. Returns the L1 colour loss of that view.
    float step();
    int iteration() const { return iter_; }
    size_t gaussianCount() const { return g_.size(); }

    void render(const Camera& cam, RenderOutput& out, const float bg[3]) const;
    // Drops floaters (outside the silhouettes or nearly transparent) before export.
    void pruneForExport();
    bool savePly(const std::string& path) const;
    // Compact format for the in-app viewer (see Splat file format in gs.cpp).
    bool saveSplat(const std::string& path) const;
    // Full-precision parameters, for reopening the model in the viewer.
    bool saveModel(const std::string& path) const;

    const Gaussians& gaussians() const { return g_; }
    Gaussians& gaussiansMutable() { return g_; }
    // Exposed for the gradient check in the desktop test.
    // dOffset (optional, 2 floats): gradient w.r.t. a pixel shift of the whole view.
    // exposure (optional, 6 floats: RGB gain, RGB bias) is applied to the object, not the white
    // background; dExposure receives its gradient.
    float lossAndGrad(const Camera& cam, const View& target, Gaussians& grad, std::vector<float>* viewGrad2DNorm,
                      float* dOffset = nullptr, const float* exposure = nullptr, float* dExposure = nullptr);
    // Per-view pixel shift learnt during training to absorb ARCore pose error.
    const std::vector<float>& viewOffsets() const { return offsets_; }

private:
    void densifyAndPrune();
    void adamStep(const Gaussians& grad);
    void resetAdam();
    bool insideBox(const Vec3& p, float margin) const;
    bool outsideHull(const Vec3& p) const;

    Vec3 boxCenter_, boxHalf_;
    float boxYaw_;
    float extent_;
    TrainConfig cfg_;
    std::vector<View> views_;
    std::vector<std::vector<uint8_t>> dilated_;  // dilated masks, for carving and pruning
    std::vector<float> offsets_, offM1_, offM2_;
    std::vector<int> offSteps_;
    // Per-view colour correction: phones change exposure and white balance between photos.
    std::vector<float> exposure_, expM1_, expM2_;
    Gaussians g_;
    Gaussians m1_, m2_;
    std::vector<float> gradAccum_;
    std::vector<int> gradCount_;
    int iter_ = 0;
    float maxLogScale_ = 1e9f;  // caps splat size: long streaks come from views that disagree
    std::mt19937 rng_;
};

bool loadModel(const std::string& path, Gaussians& g);
// Reads a standard 3D Gaussian Splatting .ply (binary little endian, any SH degree; degree > 1 is dropped).
bool loadPly(const std::string& path, Gaussians& g);
void render(const Gaussians& g, const Camera& cam, RenderOutput& out, const float bg[3], int threads);

}  // namespace gs
