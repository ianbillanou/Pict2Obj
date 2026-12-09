// Photo texture for the visual-hull mesh: every triangle gets its own small patch in one atlas
// image (no unwrapping needed), filled from the cut-out views that see it best.
#pragma once

#include <cstdint>
#include <string>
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

class Texturer {
public:
    Texturer(const Mesh& mesh, int maxAtlas, int threads);
    // Accumulates one view (rgb + alpha at the camera's size).
    void addView(const View& view);
    TexturedMesh finish();

private:
    const Mesh& mesh_;
    int threads_;
    int cell_ = 8;
    int cellsPerRow_ = 1;
    int atlas_ = 8;
    std::vector<float> sum_;     // atlas² × 4 (r, g, b, weight)
    std::vector<Vec3> faceNormal_;

    // Corner i (0..2) of triangle t in atlas pixels.
    void corner(size_t t, int i, float& x, float& y) const;
};

// Binary glTF with one JPEG texture, recentred so the object stands on y = 0 at the origin.
bool writeTexturedGlb(const TexturedMesh& mesh, float floorY, const std::vector<uint8_t>& jpeg, const std::string& path);

// Encodes RGB pixels as JPEG.
std::vector<uint8_t> encodeJpeg(const std::vector<uint8_t>& rgb, int width, int height, int quality);

// Loads a cut-out view (JPEG image + PNG alpha mask) at its stored size. False on failure.
bool loadView(const std::string& imagePath, const std::string& maskPath, View& view);

}  // namespace gs
