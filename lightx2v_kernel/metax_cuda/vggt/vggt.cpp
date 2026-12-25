// C500 inference. One native wave per normalized Q/K head, one lane per channel.
#include <mc_runtime.h>
#include <mc_common.h>
using u16 = unsigned short;

__device__ inline u16 to_bf16(float x) {
    union {
        unsigned u;
        float f;
    } v;

    v.f = x;
    if ((v.u & 0x7fffffffu) > 0x7f800000u)
        return 0x7fc0;
    return (v.u + 0x7fffu + ((v.u >> 16) & 1)) >> 16;
}

__global__ void rotate_grid(const float* q, const float* k, const float* c, const float* s, u16* out, int n,
                            int count) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63, token = row >> 5, head = row & 15, key = (row >> 4) & 1;
    int i = ((token / n * 16 + head) * n + token % n) * 64 + lane;
    float x = (key ? k : q)[i];
    float r = __shfl_xor_sync(~0ULL, x, 16, 64);
    int pos = token * 64 + lane;
    float y = x * c[pos] + ((lane & 16) ? r : -r) * s[pos];
    out[(key * count + token) * 1024 + head * 64 + lane] = to_bf16(y);
}

extern "kChannels" int rotate(const float* q, const float* k, const float* c, const float* s, u16* out, int n,
                              int count, mcStream_t stream) {
    rotate_grid<<<count * 8, 256, 0, stream>>>(q, k, c, s, out, n, count);
    return int(mcGetLastError());
}

constexpr int kOutputSize = 518, kInputSize = 296, kChannels = 128;

// Recover camera-space points from depth with the same fp64 -> fp32 cast as NumPy.
// Each wave maps 64 pixels to three consecutive runs of 64 doubles for packed xyz.
__global__ void rays(const float* depth, const double* params, double* xyz) {
    int lane = threadIdx.x & 63, frame = blockIdx.y;
    int offset = blockIdx.x * 256 + (threadIdx.x & ~63);
    int pixel = offset + lane;
    const double* p = params + frame * 16;
    int stride = kOutputSize * kOutputSize;
    int index = frame * stride + pixel;
    double z = pixel < stride ? depth[index] : 0;
    double x = float((double(pixel % kOutputSize) - p[0]) * z / p[2]);
    double y = float((double(pixel / kOutputSize) - p[1]) * z / p[3]);
    double v[3];
#pragma unroll
    for (int j = 0; j < 3; j++)
        v[j] = ((x * p[4 + 4 * j] + y * p[5 + 4 * j]) + z * p[6 + 4 * j]) + p[7 + 4 * j];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        int k = j * 64 + lane;
        int from = k / 3;
        double a = __shfl_sync(~0ULL, v[0], from, 64);
        double b = __shfl_sync(~0ULL, v[1], from, 64);
        double c = __shfl_sync(~0ULL, v[2], from, 64);
        if (offset * 3 + k < stride * 3)
            xyz[(frame * stride + offset) * 3 + k] = (k % 3 == 0 ? a : (k % 3 == 1 ? b : c));
    }
}

extern "kChannels" int project(const float* depth, const double* params, double* xyz, mcStream_t stream) {
    rays<<<dim3((kOutputSize * kOutputSize + 255) / 256, 5), 256, 0, stream>>>(depth, params, xyz);
    return int(mcGetLastError());
}

// One wave visits the same 64 channels for four consecutive tokens.
__global__ void scale_add(const float* x, const unsigned short* y, const float* gamma, float* out, int rows) {
    int channel = blockIdx.x * 256 + threadIdx.x;
    float g = gamma[channel];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int row = blockIdx.y * 4 + i;
        if (row < rows) {
            int k = row * 1024 + channel;

            union {
                unsigned u;
                float f;
            } v;

            v.u = unsigned(y[k]) << 16;
            out[k] = x[k] + g * v.f;
        }
    }
}

extern "kChannels" int residual(const float* x, const unsigned short* y, const float* gamma, float* out, int rows,
                                mcStream_t stream) {
    scale_add<<<dim3(4, (rows + 3) / 4), 256, 0, stream>>>(x, y, gamma, out, rows);
    return int(mcGetLastError());
}

// Read the DPT channels-last tensor directly, avoiding an NCHW copy.
// A wave covers exactly one 64-channel axis, reusing its coordinate and weights.
__global__ void channel_tile(const float* x, const float* axes, const float* coords, float* out) {
    int pixel = blockIdx.x * 2 + (threadIdx.x >> 7);
    if (pixel >= kOutputSize * kOutputSize)
        return;
    int a = threadIdx.x & 127, y = pixel / kOutputSize, col = pixel % kOutputSize;
    float u = coords[col], v = coords[y];
    int left = int(u), top = int(v);
    float dx = u - left, dy = v - top;
    int base = (blockIdx.y * kInputSize * kInputSize + top * kInputSize + left) * kChannels + a;
    int right = (left < kInputSize - 1) * kChannels, down = (top < kInputSize - 1) * kInputSize * kChannels;
    float p = (1 - dx) * x[base] + dx * x[base + right];
    float q = (1 - dx) * x[base + down] + dx * x[base + down + right];
    out[(blockIdx.y * kOutputSize * kOutputSize + pixel) * kChannels + a] =
        (1 - dy) * p + dy * q + axes[(a < 64 ? col : y) * kChannels + a];
}

extern "kChannels" int up_nhwc(const float* x, const float* axes, const float* coords, float* out, mcStream_t stream) {
    channel_tile<<<dim3((kOutputSize * kOutputSize + 1) / 2, 5), 256, 0, stream>>>(x, axes, coords, out);
    return int(mcGetLastError());
}
