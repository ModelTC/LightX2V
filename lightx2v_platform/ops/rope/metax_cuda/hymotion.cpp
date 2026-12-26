#include <mc_runtime.h>
#include <mc_common.h>

using Bf16Bits = unsigned short;

constexpr int kHeadDim = 64;
constexpr int kWidth = 20 * kHeadDim;
constexpr int kThreads = 256;
static_assert(kWidth % kThreads == 0, "Each token must span whole thread blocks");

__device__ inline float expand_bf16(Bf16Bits value) {
    union { unsigned bits; float number; } x;
    x.bits = unsigned(value) << 16;
    return x.number;
}

__device__ inline Bf16Bits round_bf16(float value) {
    union { unsigned bits; float number; } x;
    x.number = value;
    if ((x.bits & 0x7fffffff) > 0x7f800000) {
        return 0x7fc0;
    }
    // Round to nearest, breaking ties toward an even low bit.
    return (x.bits + 0x7fff + ((x.bits >> 16) & 1u)) >> 16;
}

__global__ void rotate_heads(const Bf16Bits* q, const Bf16Bits* k, const float* cos, const float* sin,
                             Bf16Bits* out_q, Bf16Bits* out_k, int length) {
    // One C500 wave covers a head. Adjacent lanes form a rotary pair.
    const int i = blockIdx.x * kThreads + threadIdx.x;
    const int channel = i % kHeadDim;
    const int pos = ((i / kWidth) % length) * kHeadDim + channel;
    const float cosine = cos[pos];
    const float sine = (channel & 1) ? sin[pos] : -sin[pos];
    const float query = expand_bf16(q[i]);
    const float key = expand_bf16(k[i]);
    const float paired_q = __shfl_xor_sync(~0ULL, query, 1, kHeadDim);
    const float paired_k = __shfl_xor_sync(~0ULL, key, 1, kHeadDim);
    out_q[i] = round_bf16(query * cosine + paired_q * sine);
    out_k[i] = round_bf16(key * cosine + paired_k * sine);
}

extern "C" int hy_rotate(const Bf16Bits* q, const Bf16Bits* k, const float* cos, const float* sin,
                         Bf16Bits* out_q, Bf16Bits* out_k, int batch, int length, mcStream_t stream) {
    if (length < 1 || length > 5000 || batch < 1 || batch > 32) {
        return -1;
    }
    const int blocks = batch * length * (kWidth / kThreads);
    rotate_heads<<<blocks, kThreads, 0, stream>>>(q, k, cos, sin, out_q, out_k, length);
    return int(mcGetLastError());
}
