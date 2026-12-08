// Textured mesh from masked views: visual hull (robust to pose error) → surface nets →
// smoothing → per-vertex colour from the best-facing photos → GLB.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gs.h"

namespace gs {

struct Mesh {
    std::vector<Vec3> position;
    std::vector<Vec3> normal;
    std::vector<uint8_t> color;   // RGBA per vertex
    std::vector<uint32_t> index;  // triangles
};

struct MeshParams {
    Vec3 center;          // object centre (world)
    float radius;         // object radius (world)
    float floorY;         // support plane height: nothing below it
    int resolution = 128; // voxels along each axis
    float agreement = 0.85f;  // fraction of views that must see a point inside the silhouette
};

Mesh buildMesh(const std::vector<View>& views, const MeshParams& params, int threads);

// Writes a binary glTF, recentred so the object stands on y = 0 at the origin.
bool writeGlb(const Mesh& mesh, float floorY, const std::string& path);

}  // namespace gs
