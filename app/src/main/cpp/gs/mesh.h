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

// Surface points of a trained splat (opaque Gaussians): centre and footprint radius, world units.
struct SurfacePoints {
    std::vector<Vec3> center;
    std::vector<float> radius;
};

struct MeshParams {
    Vec3 center;          // object centre (world)
    float radius;         // object radius (world)
    float floorY;         // support plane height: nothing below it
    int resolution = 128; // voxels along each axis
    float agreement = 0.85f;  // fraction of views that must see a point inside the silhouette
    // Tolerant hull: pick the agreement per scan, from the silhouette errors (see chooseAgreement).
    bool autoAgreement = false;
    // Optional: carve the hull where the splat's surface shows free space in front of it
    // (hollows and concave parts a silhouette cannot see). Null = plain visual hull.
    const SurfacePoints* surface = nullptr;
    // Hollows: carve the hull where multi-view depth (photos a few degrees apart) shows a surface
    // behind it. Off = plain visual hull.
    bool multiView = false;
};

// Reads the opaque Gaussians of a splat .ply (Brush / 3DGS layout). Empty on failure.
SurfacePoints readSplatSurface(const std::string& path, float minOpacity);

Mesh buildMesh(const std::vector<View>& views, const MeshParams& params, int threads);

// Writes a binary glTF, recentred so the object stands on y = 0 at the origin.
bool writeGlb(const Mesh& mesh, float floorY, const std::string& path);

}  // namespace gs
