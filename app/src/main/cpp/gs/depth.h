// Multi-view depth (plane sweep) inside the visual hull: finds surfaces the silhouettes cannot
// see, such as the inside of a bowl, from photos taken a few degrees apart.
#pragma once

#include <cstdint>
#include <vector>

#include "gs.h"

namespace gs {

struct DepthStats {
    long long raw = 0;       // pixels matched before the consistency check
    long long measured = 0;  // pixels with a match confirmed by two neighbours
    long long deeper = 0;    // of which clearly behind the hull's surface
};

// One depth map (size × size, camera z, +inf = unknown) per view. `occupied` is the hull (N³,
// x fastest); depths are searched from the hull's front surface up to `maxCarve` behind it.
std::vector<std::vector<float>> multiViewDepth(const std::vector<View>& views, const std::vector<uint8_t>& occupied, int N,
                                               Vec3 origin, float cell, float maxCarve, int size, int threads,
                                               DepthStats* stats);

}  // namespace gs
