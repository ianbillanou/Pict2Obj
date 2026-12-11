// Photo texture for the visual-hull mesh: every triangle gets its own small patch in one atlas
// image (no unwrapping needed), filled from the cut-out views that see it best.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "mesh.h"

namespace gs {

struct TexturedMesh {
    std::vector<Vec3> position;   // 3 per triangle (vertices are not shared)
    std::vector<Vec3> normal;
    std::vector<float> uv;        // 2 per vertex, glTF convention (origin top-left)
    int atlasSize = 0;
    std::vector<uint8_t> atlas;   // atlasSize² × 3 (RGB)
};

// Per-view 2D shift (view pixels) that best lines each view up with the others on the mesh
// surface. [views] can be reduced copies: shifts are in their pixels. Empty or degenerate input
// gives zero shifts.
std::vector<std::pair<float, float>> alignViews(const Mesh& mesh, const std::vector<View>& views, int iterations, int threads);

// Per-view RGB gains that even out brightness and colour between the photos on the mesh surface
// (exposure and white balance drifting during the capture). Per channel their geometric mean is 1
// and each stays within [0.5, 2]; a view sharing too little with the others gets 1.
std::vector<std::array<float, 3>> colorGains(const Mesh& mesh, const std::vector<View>& views, int threads);

// Multiplies a view's colours by [gain], clamped to 0..255.
void applyGains(View& view, const std::array<float, 3>& gain);

// Box-filtered copy of a view at most [maxSide] pixels wide, with its camera scaled to match.
View reduceView(const View& v, int maxSide);

class Texturer {
public:
    // [sharpness] 0: blend the photos facing each texel; > 0: soft choice of the single best photo
    // per triangle (frontal and detailed), larger = sharper choice.
    Texturer(const Mesh& mesh, int maxAtlas, int threads, float sharpness = 0.f);
    // Best-photo mode: how much a photo that shows a spot with more pixels is preferred
    // (0 = only how frontal it is).
    void setDetailWeight(float w) { detail_ = w > 0.f && w < 20.f ? w : 0.f; }
    // Accumulates one view (rgb + alpha at the camera's size).
    void addView(const View& view);
    TexturedMesh finish();

private:
    const Mesh& mesh_;
    int threads_;
    float sharpness_;
    float detail_ = 0.f;
    int cell_ = 8;
    int cellsPerRow_ = 1;
    int atlas_ = 8;
    std::vector<float> sum_;     // atlas² × 4 (r, g, b, weight)
    std::vector<Vec3> faceNormal_;
    std::vector<float> bestScore_;  // per triangle: best photo score so far (log scale)

    // Corner i (0..2) of triangle t in atlas pixels.
    void corner(size_t t, int i, float& x, float& y) const;
};

// Horizontal centre (x, z) that writeTexturedGlb moves to the origin.
void glbOrigin(const TexturedMesh& mesh, float& cx, float& cz);

// Binary glTF with one JPEG texture, recentred so the object stands on y = 0 at the origin.
bool writeTexturedGlb(const TexturedMesh& mesh, float floorY, const std::vector<uint8_t>& jpeg, const std::string& path);

// Encodes RGB pixels as JPEG.
std::vector<uint8_t> encodeJpeg(const std::vector<uint8_t>& rgb, int width, int height, int quality);

// Loads a cut-out view (JPEG image + PNG alpha mask) at its stored size. False on failure.
bool loadView(const std::string& imagePath, const std::string& maskPath, View& view);

}  // namespace gs
