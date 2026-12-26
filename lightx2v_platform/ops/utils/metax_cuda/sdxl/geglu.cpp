// SDXL CFG GEGLU, MetaX C500. One wave covers 512 aligned BF16 channels.
// Keep the rounding between GELU and multiplication before computing the product.
#include <mc_runtime.h>
#include <mc_common.h>
using bf = unsigned short;
struct alignas(16) Pack { bf x[8]; };
__device__ inline float expand(bf x) {
    union { unsigned u; float f; } z;
    z.u = unsigned(x) << 16;
    return z.f;
}
__device__ inline bf round_bf(float x) {
    union { unsigned u; float f; } z;
    z.f = x;
    if ((z.u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    return (z.u + 0x7fff + ((z.u >> 16) & 1)) >> 16;
}
template<int D>
__global__ void gated(const Pack *__restrict__ y, Pack *__restrict__ out) {
    constexpr int W = D / 8;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int src = i + (i / W) * W;
    Pack gate = y[src + W], value = y[src], result;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = expand(gate.x[j]);
        const float act = expand(round_bf(0.5f * g * (1.0f + erff(g * 0.7071067811865475244f))));
        result.x[j] = round_bf(expand(value.x[j]) * act);
    }
    out[i] = result;
}
extern "C" int cfg_gate(const Pack *y, Pack *out, int rows, int d, mcStream_t stream) {
    if (rows == 8192 && d == 2560)
        gated<2560><<<10240,256,0,stream>>>(y,out);
    else if (rows == 2048 && d == 5120)
        gated<5120><<<5120,256,0,stream>>>(y,out);
    else return -1;
    return int(mcGetLastError());
}
