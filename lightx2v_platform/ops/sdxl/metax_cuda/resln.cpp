#include "bf16.h"

namespace {
constexpr int kWave = 64;

struct alignas(8) B4 {
    BF16 values[4];
};
struct alignas(16) F4 {
    float values[4];
};
struct Stats {
    float mean, m2, count;
};

__device__ inline Stats combine(Stats a, Stats b) {
    const float count = a.count + b.count;
    const float inv = count ? 1.f / count : 0.f;
    const float diff = a.mean - b.mean;
    const float left = a.count * inv, right = b.count * inv;
    return {right * b.mean + left * a.mean, b.m2 + a.m2 + (diff * diff * b.count) * left, count};
}

// One block per row. Keep the FP32 Welford reduction order of the C500 kernel.
template <int Width>
__global__ void resln(const B4* x, const B4* delta, const F4* weight, const F4* bias,
                      B4* residual, B4* norm, float eps) {
    constexpr int waves = (Width + 4 * kWave - 1) / (4 * kWave);
    const int col = threadIdx.x;
    const int idx = blockIdx.x * (Width / 4) + col;
    const bool active = col < Width / 4;
    Stats stats = {};
    float values[4];
    if (active) {
        B4 a = x[idx], b = delta[idx], sum;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum.values[j] = round_bf16(expand(a.values[j]) + expand(b.values[j]));
            values[j] = expand(sum.values[j]);
            float offset = values[j] - stats.mean;
            stats.count += 1.f;
            stats.mean += offset * (1.f / stats.count);
            stats.m2 += offset * (values[j] - stats.mean);
        }
        residual[idx] = sum;
    }

    #pragma unroll
    for (int offset = kWave / 2; offset; offset >>= 1) {
        Stats other = {__shfl_down_sync(~0ULL, stats.mean, offset, kWave),
                       __shfl_down_sync(~0ULL, stats.m2, offset, kWave),
                       __shfl_down_sync(~0ULL, stats.count, offset, kWave)};
        stats = combine(stats, other);
    }
    __shared__ Stats scratch[8];
    __shared__ float inv_std;
    if (col >= waves && col < 8) {
        scratch[col] = {};
    }
    if (col % kWave == 0) {
        scratch[col / kWave] = stats;
    }
    __syncthreads();
    if (col == 0) {
        for (int half_size = 4; half_size; half_size /= 2) {
            for (int i = 0; i < half_size; ++i) {
                scratch[i] = combine(scratch[i], scratch[i + half_size]);
            }
        }
        inv_std = rsqrtf(fmaf(scratch[0].m2, 1.f / Width, eps));
    }
    __syncthreads();
    if (active) {
        F4 scale = weight[col], shift = bias[col];
        B4 output;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            output.values[j] = round_bf16(scale.values[j] * ((values[j] - scratch[0].mean) * inv_std) + shift.values[j]);
        }
        norm[idx] = output;
    }
}
}  // namespace

extern "C" int addnorm(const B4* x, const B4* delta, const F4* weight, const F4* bias,
                       B4* residual, B4* norm, int rows, int width, mcStream_t stream) {
    if (width == 1280 && rows == 2048) {
        resln<1280><<<rows, 5 * kWave, 0, stream>>>(x, delta, weight, bias, residual, norm, 1e-5f);
    } else if (width == 640 && rows == 8192) {
        resln<640><<<rows, 3 * kWave, 0, stream>>>(x, delta, weight, bias, residual, norm, 1e-5f);
    } else {
        return -1;
    }
    return int(mcGetLastError());
}
