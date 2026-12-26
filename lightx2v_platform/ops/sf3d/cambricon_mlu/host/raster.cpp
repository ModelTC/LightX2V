#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <stdexcept>

// Reuse the upstream BVH builder and its barycentric arithmetic.
#include "bvh_build.inc"
}  // namespace texture_baker_cpp

namespace {
using namespace texture_baker_cpp;
constexpr int kSize = 1024;
constexpr int kRows = 32;

double pixel_coord(float uv) {
    return std::clamp(uv, -1.f, 2.f) * static_cast<double>(kSize);
}

// Traverse left first so the same triangle wins as in BVH::intersect.
void paint(const BVH& tree, int id, int x0, int x1, int y0, int y1, tb_float4* out) {
    const auto& node = tree.nodes[id];
    if (id != tree.root) {
        const auto& box = node.bbox;
        if (!(box.min.x <= box.max.x && box.min.y <= box.max.y)) {
            return;
        }
        x0 = std::max(x0, int(std::ceil(pixel_coord(box.min.x))));
        x1 = std::min(x1, 1 + int(std::floor(pixel_coord(box.max.x))));
        y0 = std::max(y0, kSize - int(std::floor(pixel_coord(box.max.y))));
        y1 = std::min(y1, kSize + 1 - int(std::ceil(pixel_coord(box.min.y))));
        if (x0 >= x1 || y0 >= y1) {
            return;
        }
    }
    if (!node.is_leaf()) {
        paint(tree, node.left, x0, x1, y0, y1, out);
        paint(tree, node.right, x0, x1, y0, y1, out);
        return;
    }
    for (int i = node.start; i < node.end; ++i) {
        const auto& triangle = tree.triangles[tree.triangle_indices[i]];
        for (int y = y0; y < y1; ++y) {
            auto* row = out + y * kSize;
            for (int x = x0; x < x1; ++x) {
                if (row[x].w >= 0) {
                    continue;
                }
                float u, v, w;
                const tb_float2 pixel{float(x) / kSize, 1.f - float(y) / kSize};
                if (barycentric_coordinates(pixel, triangle.v0, triangle.v1, triangle.v2, u, v, w)) {
                    row[x] = {u, v, w, float(triangle.index)};
                }
            }
        }
    }
}
}  // namespace

extern "C" int sf_raster(const tb_float2* uv, const tb_int3* indices, tb_float4* out, int faces, int points) {
    if (faces <= 0 || points <= 0) {
        return 1;
    }
    for (int face = 0; face < faces; ++face) {
        for (int corner = 0; corner < 3; ++corner) {
            const int vertex = indices[face].data[corner];
            if (vertex < 0 || vertex >= points) {
                return 2;
            }
        }
    }
    BVH tree;
    tree.build(uv, indices, faces);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(4)
    for (int row = 0; row < kSize; row += kRows) {
        std::fill(out + row * kSize, out + (row + kRows) * kSize, tb_float4{0.f, 0.f, 0.f, -1.f});
        paint(tree, tree.root, 0, kSize, row, row + kRows, out);
    }
    return 0;
}
