#include "texture.h"

#include <cstdio>
#include <cstring>

#include "meshutil.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO_WARNINGS
#include "third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image_write.h"

namespace gs {

using namespace meshutil;

namespace {
constexpr float kMargin = 1.0f;   // texels kept between a patch and its cell border
constexpr float kGap = 1.0f;      // texels between the two patches sharing a cell
constexpr float kMinFacing = 0.15f;
constexpr float kMinAlpha = 0.6f; // edge pixels mix in the white background
}  // namespace

Texturer::Texturer(const Mesh& mesh, int maxAtlas, int threads) : mesh_(mesh), threads_(threads) {
    const size_t tris = mesh.index.size() / 3;
    const int cells = static_cast<int>((tris + 1) / 2);
    cellsPerRow_ = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(cells)))));
    cell_ = std::max(4, std::min(64, maxAtlas / cellsPerRow_));
    atlas_ = cellsPerRow_ * cell_;
    sum_.assign(static_cast<size_t>(atlas_) * atlas_ * 4, 0.f);
    faceNormal_.resize(tris);
    for (size_t t = 0; t < tris; ++t) {
        const Vec3& a = mesh.position[mesh.index[t * 3]];
        const Vec3& b = mesh.position[mesh.index[t * 3 + 1]];
        const Vec3& c = mesh.position[mesh.index[t * 3 + 2]];
        faceNormal_[t] = normalize(cross(sub(b, a), sub(c, a)));
    }
}

void Texturer::corner(size_t t, int i, float& x, float& y) const {
    const int c = static_cast<int>(t / 2);
    const float x0 = static_cast<float>((c % cellsPerRow_) * cell_);
    const float y0 = static_cast<float>((c / cellsPerRow_) * cell_);
    const float k = static_cast<float>(cell_);
    static const float lower[3][2] = {{0, 0}, {1, 0}, {0, 1}};
    static const float upper[3][2] = {{1, 1}, {0, 1}, {1, 0}};
    const float(*shape)[2] = (t % 2 == 0) ? lower : upper;
    // Lower patch hugs the top-left corner, upper patch the bottom-right one.
    const float lo = kMargin, hi = k - kMargin - kGap;
    if (t % 2 == 0) {
        x = x0 + (shape[i][0] > 0 ? hi : lo);
        y = y0 + (shape[i][1] > 0 ? hi : lo);
    } else {
        x = x0 + (shape[i][0] > 0 ? k - kMargin : kMargin + kGap);
        y = y0 + (shape[i][1] > 0 ? k - kMargin : kMargin + kGap);
    }
}

void Texturer::addView(const View& v) {
    const int depthSize = std::max(64, v.cam.width / 2);
    const std::vector<float> depth = depthMap(mesh_, v.cam, depthSize);
    const float depthScale = static_cast<float>(depthSize) / v.cam.width;
    const Vec3 eye = cameraCenter(v.cam);
    const size_t tris = mesh_.index.size() / 3;
    const int cells = static_cast<int>((tris + 1) / 2);
    parallelFor(cells, threads_, 64, [&](int c, int) {
        const int x0 = (c % cellsPerRow_) * cell_, y0 = (c / cellsPerRow_) * cell_;
        for (int half = 0; half < 2; ++half) {
            const size_t t = static_cast<size_t>(c) * 2 + half;
            if (t >= tris) break;
            const uint32_t* idx = &mesh_.index[t * 3];
            const Vec3 centroid = mul(add(add(mesh_.position[idx[0]], mesh_.position[idx[1]]), mesh_.position[idx[2]]), 1.f / 3);
            if (dot(faceNormal_[t], normalize(sub(eye, centroid))) < kMinFacing) continue;
            float ax[3], ay[3];
            for (int i = 0; i < 3; ++i) corner(t, i, ax[i], ay[i]);
            const float area = (ax[1] - ax[0]) * (ay[2] - ay[0]) - (ax[2] - ax[0]) * (ay[1] - ay[0]);
            for (int y = 0; y < cell_; ++y)
                for (int x = 0; x < cell_; ++x) {
                    // Texels on this side of the cell's diagonal belong to this triangle.
                    const bool lowerSide = x + y + 1 < cell_;
                    if (lowerSide != (half == 0) && !(half == 0 && t + 1 >= tris)) continue;
                    const float px = x0 + x + 0.5f, py = y0 + y + 0.5f;
                    const float b0 = ((ax[1] - px) * (ay[2] - py) - (ax[2] - px) * (ay[1] - py)) / area;
                    const float b1 = ((ax[2] - px) * (ay[0] - py) - (ax[0] - px) * (ay[2] - py)) / area;
                    const float b2 = 1 - b0 - b1;
                    const Vec3 p = add(add(mul(mesh_.position[idx[0]], b0), mul(mesh_.position[idx[1]], b1)),
                                       mul(mesh_.position[idx[2]], b2));
                    const Vec3 n = normalize(add(add(mul(mesh_.normal[idx[0]], b0), mul(mesh_.normal[idx[1]], b1)),
                                                 mul(mesh_.normal[idx[2]], b2)));
                    const float facing = dot(n, normalize(sub(eye, p)));
                    if (facing < kMinFacing) continue;
                    float u, w, z;
                    if (!projectPoint(v.cam, p, u, w, z)) continue;
                    if (u < 1 || w < 1 || u > v.cam.width - 2 || w > v.cam.height - 2) continue;
                    const int dx = std::min(depthSize - 1, static_cast<int>(u * depthScale));
                    const int dy = std::min(depthSize - 1, static_cast<int>(w * depthScale));
                    if (z > depth[dy * depthSize + dx] + 0.004f + 0.01f * z) continue;
                    if (sampleAlpha(v, u, w) < kMinAlpha) continue;
                    float rgb[3];
                    sampleColor(v, u, w, rgb);
                    float weight = facing * facing;
                    weight *= weight;
                    weight *= facing * facing;  // facing^6: favour the most frontal photos
                    float* s = &sum_[(static_cast<size_t>(y0 + y) * atlas_ + x0 + x) * 4];
                    s[0] += weight * rgb[0];
                    s[1] += weight * rgb[1];
                    s[2] += weight * rgb[2];
                    s[3] += weight;
                }
        }
    });
}

TexturedMesh Texturer::finish() {
    const size_t tris = mesh_.index.size() / 3;
    TexturedMesh out;
    out.atlasSize = atlas_;
    out.atlas.assign(static_cast<size_t>(atlas_) * atlas_ * 3, 128);

    // Mean colour per triangle, to fill texels and triangles no photo saw.
    std::vector<float> mean(tris * 3, 0.f);
    std::vector<uint8_t> seen(tris, 0);
    for (size_t t = 0; t < tris; ++t) {
        const int c = static_cast<int>(t / 2);
        const int x0 = (c % cellsPerRow_) * cell_, y0 = (c / cellsPerRow_) * cell_;
        float acc[4] = {0, 0, 0, 0};
        for (int y = 0; y < cell_; ++y)
            for (int x = 0; x < cell_; ++x) {
                const bool lowerSide = x + y + 1 < cell_;
                if (lowerSide != (t % 2 == 0) && !(t % 2 == 0 && t + 1 >= tris)) continue;
                const float* s = &sum_[(static_cast<size_t>(y0 + y) * atlas_ + x0 + x) * 4];
                if (s[3] <= 0) continue;
                for (int k = 0; k < 3; ++k) acc[k] += s[k] / s[3];
                acc[3] += 1;
            }
        if (acc[3] > 0) {
            for (int k = 0; k < 3; ++k) mean[t * 3 + k] = acc[k] / acc[3];
            seen[t] = 1;
        }
    }
    // Unseen triangles (underside, deep folds) borrow from their neighbours.
    std::vector<std::vector<uint32_t>> byVertex(mesh_.position.size());
    for (size_t t = 0; t < tris; ++t)
        for (int k = 0; k < 3; ++k) byVertex[mesh_.index[t * 3 + k]].push_back(static_cast<uint32_t>(t));
    for (int pass = 0; pass < 40; ++pass) {
        bool changed = false;
        for (size_t t = 0; t < tris; ++t) {
            if (seen[t]) continue;
            float acc[3] = {0, 0, 0};
            int n = 0;
            for (int k = 0; k < 3; ++k)
                for (uint32_t o : byVertex[mesh_.index[t * 3 + k]])
                    if (seen[o] == 1) {
                        for (int ch = 0; ch < 3; ++ch) acc[ch] += mean[o * 3 + ch];
                        ++n;
                    }
            if (n == 0) continue;
            for (int ch = 0; ch < 3; ++ch) mean[t * 3 + ch] = acc[ch] / n;
            seen[t] = 2;
            changed = true;
        }
        for (auto& s : seen)
            if (s == 2) s = 1;
        if (!changed) break;
    }

    for (size_t t = 0; t < tris; ++t) {
        const int c = static_cast<int>(t / 2);
        const int x0 = (c % cellsPerRow_) * cell_, y0 = (c / cellsPerRow_) * cell_;
        for (int y = 0; y < cell_; ++y)
            for (int x = 0; x < cell_; ++x) {
                const bool lowerSide = x + y + 1 < cell_;
                if (lowerSide != (t % 2 == 0) && !(t % 2 == 0 && t + 1 >= tris)) continue;
                const size_t px = static_cast<size_t>(y0 + y) * atlas_ + x0 + x;
                const float* s = &sum_[px * 4];
                for (int k = 0; k < 3; ++k) {
                    float value = s[3] > 0 ? s[k] / s[3] : mean[t * 3 + k];
                    out.atlas[px * 3 + k] = static_cast<uint8_t>(std::min(255.f, std::max(0.f, value + 0.5f)));
                }
            }
        for (int k = 0; k < 3; ++k) {
            const uint32_t vi = mesh_.index[t * 3 + k];
            out.position.push_back(mesh_.position[vi]);
            out.normal.push_back(mesh_.normal[vi]);
            float x, y;
            corner(t, k, x, y);
            out.uv.push_back(x / atlas_);
            out.uv.push_back(y / atlas_);
        }
    }
    sum_.clear();
    sum_.shrink_to_fit();
    return out;
}

std::vector<uint8_t> encodeJpeg(const std::vector<uint8_t>& rgb, int width, int height, int quality) {
    std::vector<uint8_t> out;
    stbi_write_jpg_to_func(
        [](void* ctx, void* data, int size) {
            auto* v = static_cast<std::vector<uint8_t>*>(ctx);
            const auto* bytes = static_cast<const uint8_t*>(data);
            v->insert(v->end(), bytes, bytes + size);
        },
        &out, width, height, 3, rgb.data(), quality);
    return out;
}

bool loadView(const std::string& imagePath, const std::string& maskPath, View& view) {
    int w, h, n, mw, mh, mn;
    unsigned char* rgb = stbi_load(imagePath.c_str(), &w, &h, &n, 3);
    if (!rgb) return false;
    unsigned char* mask = stbi_load(maskPath.c_str(), &mw, &mh, &mn, 4);
    if (!mask || mw != w || mh != h) {
        stbi_image_free(rgb);
        if (mask) stbi_image_free(mask);
        return false;
    }
    view.cam.width = w;
    view.cam.height = h;
    view.rgb.assign(rgb, rgb + static_cast<size_t>(w) * h * 3);
    view.alpha.resize(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < view.alpha.size(); ++i) view.alpha[i] = mask[i * 4 + 3];
    stbi_image_free(rgb);
    stbi_image_free(mask);
    return true;
}

bool writeTexturedGlb(const TexturedMesh& m, float floorY, const std::vector<uint8_t>& jpeg, const std::string& path) {
    const size_t nv = m.position.size();
    if (nv == 0 || jpeg.empty()) return false;
    float cx = 0, cz = 0;
    for (const auto& p : m.position) {
        cx += p.x;
        cz += p.z;
    }
    cx /= nv;
    cz /= nv;
    std::vector<float> pos(nv * 3);
    float mn[3] = {1e9f, 1e9f, 1e9f}, mx[3] = {-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i < nv; ++i) {
        float v[3] = {m.position[i].x - cx, m.position[i].y - floorY, m.position[i].z - cz};
        for (int k = 0; k < 3; ++k) {
            pos[i * 3 + k] = v[k];
            mn[k] = std::min(mn[k], v[k]);
            mx[k] = std::max(mx[k], v[k]);
        }
    }
    const size_t posBytes = nv * 12, nrmBytes = nv * 12, uvBytes = nv * 8;
    const size_t imgOffset = posBytes + nrmBytes + uvBytes;
    size_t imgPadded = jpeg.size();
    while (imgPadded % 4) ++imgPadded;
    const size_t binSize = imgOffset + imgPadded;
    char json[4096];
    std::snprintf(json, sizeof(json),
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Pict2Obj\"},"
        "\"extensionsUsed\":[\"KHR_materials_unlit\"],"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0,\"name\":\"objet\"}],"
        "\"materials\":[{\"name\":\"photo\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},"
        "\"metallicFactor\":0,\"roughnessFactor\":0.9},\"extensions\":{\"KHR_materials_unlit\":{}}}],"
        "\"samplers\":[{\"magFilter\":9729,\"minFilter\":9729,\"wrapS\":33071,\"wrapT\":33071}],"
        "\"images\":[{\"bufferView\":3,\"mimeType\":\"image/jpeg\"}],"
        "\"textures\":[{\"sampler\":0,\"source\":0}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},"
        "\"material\":0}]}],"
        "\"buffers\":[{\"byteLength\":%zu}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}],"
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\","
        "\"min\":[%g,%g,%g],\"max\":[%g,%g,%g]},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC2\"}]}",
        binSize, posBytes, posBytes, nrmBytes, posBytes + nrmBytes, uvBytes, imgOffset, jpeg.size(),
        nv, mn[0], mn[1], mn[2], mx[0], mx[1], mx[2], nv, nv);
    std::string js(json);
    while (js.size() % 4) js.push_back(' ');
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, fp); };
    u32(0x46546C67);  // "glTF"
    u32(2);
    u32(static_cast<uint32_t>(12 + 8 + js.size() + 8 + binSize));
    u32(static_cast<uint32_t>(js.size()));
    u32(0x4E4F534A);  // "JSON"
    std::fwrite(js.data(), 1, js.size(), fp);
    u32(static_cast<uint32_t>(binSize));
    u32(0x004E4942);  // "BIN\0"
    std::fwrite(pos.data(), 4, nv * 3, fp);
    std::fwrite(m.normal.data(), 12, nv, fp);
    std::fwrite(m.uv.data(), 4, nv * 2, fp);
    std::fwrite(jpeg.data(), 1, jpeg.size(), fp);
    const uint8_t zeros[4] = {0, 0, 0, 0};
    std::fwrite(zeros, 1, imgPadded - jpeg.size(), fp);
    bool ok = std::ferror(fp) == 0;
    std::fclose(fp);
    return ok;
}

}  // namespace gs
