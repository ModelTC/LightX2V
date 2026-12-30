#include "bf16.h"

namespace {
constexpr int kThreads = 256;
constexpr int kPack = 8;

struct alignas(16) Pack {
    BF16 values[kPack];
};

template <int Width>
__global__ void gated(const Pack* __restrict__ input, Pack* __restrict__ out) {
    constexpr int packs_per_row = Width / kPack;
    const int index = blockIdx.x * kThreads + threadIdx.x;
    const int src = index + (index / packs_per_row) * packs_per_row;
    Pack gate = input[src + packs_per_row], value = input[src], result;
    #pragma unroll
    for (int j = 0; j < kPack; ++j) {
        const float g = expand(gate.values[j]);
        // Keep the intermediate BF16 rounding between GELU and multiplication.
        const float activation = expand(round_bf16(0.5f * g * (1.f + erff(g * 0.7071067811865475244f))));
        result.values[j] = round_bf16(expand(value.values[j]) * activation);
    }
    out[index] = result;
}
}  // namespace

extern "C" int cfg_gate(const Pack* input, Pack* out, int rows, int width, mcStream_t stream) {
    if (rows == 8192 && width == 2560) {
        gated<2560><<<rows * width / (kPack * kThreads), kThreads, 0, stream>>>(input, out);
    } else if (rows == 2048 && width == 5120) {
        gated<5120><<<rows * width / (kPack * kThreads), kThreads, 0, stream>>>(input, out);
    } else {
        return -1;
    }
    return int(mcGetLastError());
}
