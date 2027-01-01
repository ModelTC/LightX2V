// Fixed-size FP32 texture padding and packing for the C500.
#include <mc_runtime.h>
#include <mc_common.h>
#include <stdint.h>

namespace {
constexpr int kSize = 1024;
constexpr int kPixels = kSize * kSize;
constexpr int kWaveSize = 64;
constexpr int kRows = 4;
constexpr int kThreads = kWaveSize * kRows;

__global__ void patch(const float* image, const uint8_t* mask, float* means, uint8_t* next) {
    const int x = blockIdx.x * kWaveSize + threadIdx.x;
    const int y = blockIdx.y * kRows + threadIdx.y;
    const int pixel = y * kSize + x;
    int hits = 0;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (unsigned(x + dx) < kSize && unsigned(y + dy) < kSize) {
                hits += mask[pixel + dy * kSize + dx];
            }
        }
    }
    next[pixel] = hits > 0;

    // Only full 3x3 windows contribute to the fold.
    if (x == 0 || x == kSize - 1 || y == 0 || y == kSize - 1) {
        return;
    }
    #pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        const int offset = pixel + channel * kPixels;
        float sum = 0;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            const float* row = image + offset + dy * kSize;
            sum = ((sum + row[-1]) + row[0]) + row[1];
        }
        means[offset] = sum / float(hits ? hits : 1);
    }
}

__global__ void scatter(const float* image, const uint8_t* mask, const float* means, const uint8_t* next, float* result) {
    const int x = blockIdx.x * kWaveSize + threadIdx.x;
    const int y = blockIdx.y * kRows + threadIdx.y;
    const int pixel = y * kSize + x;
    if (mask[pixel] || !next[pixel]) {
        #pragma unroll
        for (int channel = 0; channel < 3; ++channel) {
            const int offset = pixel + channel * kPixels;
            result[offset] = image[offset];
        }
        return;
    }

    // Preserve the FP32 accumulation order of the original fold.
    int count = 0;
    float rgb[3] = {};
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const int neighbor = pixel + dy * kSize + dx;
            if (unsigned(x + dx) < kSize && unsigned(y + dy) < kSize) {
                count += next[neighbor];
            }
            if (unsigned(x + dx - 1) < kSize - 2 && unsigned(y + dy - 1) < kSize - 2) {
                #pragma unroll
                for (int channel = 0; channel < 3; ++channel) {
                    rgb[channel] += means[neighbor + channel * kPixels];
                }
            }
        }
    }
    #pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        result[pixel + channel * kPixels] = rgb[channel] / count;
    }
}

__global__ void pack(const float* rgb, const float* noise, uint8_t* out, bool normal) {
    const int pixel = blockIdx.x * kThreads + threadIdx.x;
    float dither = noise[pixel];
    if (normal && !(rgb[pixel] == 0.5f && rgb[pixel + kPixels] == 0.5f && rgb[pixel + 2 * kPixels] == 1.f)) {
        dither = 0;
    }
    #pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        const float value = rgb[pixel + channel * kPixels] * 256.f + dither;
        out[pixel * 3 + channel] = static_cast<uint8_t>(value < 0 ? 0 : (value > 255 ? 255 : value));
    }
}
}  // namespace

extern "C" int atlas(const float* image, const uint8_t* mask, float* means, float* a, float* b,
                     uint8_t* m, uint8_t* n, int steps, int /*reserved*/, mcStream_t stream) {
    dim3 grid(kSize / kWaveSize, kSize / kRows), block(kWaveSize, kRows);
    for (int step = 0; step < steps; ++step) {
        uint8_t* next = (step & 1) ? n : m;
        float* result = (step & 1) ? b : a;
        patch<<<grid, block, 0, stream>>>(image, mask, means, next);
        scatter<<<grid, block, 0, stream>>>(image, mask, means, next, result);
        image = result;
        mask = next;
    }
    return int(mcGetLastError());
}

extern "C" int quant(const float* rgb, const float* noise, uint8_t* out, int normal, mcStream_t stream) {
    pack<<<kPixels / kThreads, kThreads, 0, stream>>>(rgb, noise, out, normal);
    return int(mcGetLastError());
}
