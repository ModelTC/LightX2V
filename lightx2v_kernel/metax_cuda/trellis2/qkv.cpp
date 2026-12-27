// TRELLIS.2 BF16 on C500. Four 16-lane subgroups per Wave, one head per subgroup.
#include <mc_runtime.h>
#include <mc_common.h>
using u32 = unsigned;

__device__ inline float unpack(u32 x) {
    union {
        u32 i;
        float f;
    } v;

    v.i = x << 16;
    return v.f;
}

__device__ inline u32 to_bf16(float x) {
    union {
        u32 i;
        float f;
    } v;

    v.f = x;
    if ((v.i & 0x7fffffffu) > 0x7f800000u)
        return 0x7fc0u;
    return (v.i + 0x7fffu + ((v.i >> 16) & 1u)) >> 16;
}

constexpr int heads = 12, pairs = 64, waves = 4;

template <bool self>
__global__ void prepare(const u32* in, const float2* gq, const float2* gk, const float2* phase, u32* out, int rows) {
    // 4 heads per wave. 16 lanes per head, 8 real channels per lane.
    // Each adjacent pair of lanes owns eight complex pairs at stride 16.
    // 12 heads per token always fill complete waves, even at the grid tail.
    const int row = blockIdx.x * 16 + threadIdx.x / 16;
    if (row >= rows)
        return;
    const int lane = threadIdx.x % 16, head = row % heads, token = row / heads;
    const int part = self ? blockIdx.y : 0;
    const int src = (self ? (token * 3 + part) * heads + head : row) * pairs + lane / 2;
    const int dst = (part * rows + row) * pairs + lane / 2;
    if (part == 2) {
#pragma unroll
        for (int i = 0; i < 4; i++)
            out[dst + 16 * i + 8 * (lane & 1)] = in[src + 16 * i + 8 * (lane & 1)];
        return;
    }
    float data[8];
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        u32 word = in[src + 8 * i];
        float v = unpack(word >> ((lane & 1) * 16));
        data[i] = v;
        sum += v * v;
    }
#pragma unroll
    for (int d = 1; d <= 8; d *= 2)
        sum += __shfl_xor_sync(~0ULL, sum, d, 16);
    float length = fmaxf(sqrtf(sum), 1.e-12f);
    auto gamma = reinterpret_cast<const float*>(part ? gk : gq);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float g = gamma[head * 128 + lane + 16 * i];
        float a = unpack(to_bf16((data[i] / length) * g * 11.31370849898476f));
        if (self) {
            float b = __shfl_xor_sync(~0ULL, a, 1, 16);
            float2 p = phase[token * pairs + lane / 2 + 8 * i];
            a = fmaf(a, p.x, (lane & 1 ? b : -b) * p.y);
        }
        reinterpret_cast<unsigned short*>(out)[(part * rows + row) * 128 + lane + 16 * i] = to_bf16(a);
    }
}

extern "C" int trellis_heads(const u32* in, const float2* gq, const float2* gk, const float2* phase,
                             const float* /* reserved for binary compatibility */, u32* out, int tokens,
                             mcStream_t stream) {
    if (tokens <= 0 || tokens > 65536)
        return -1;
    int rows = tokens * heads;
    dim3 grid((rows + 15) / 16, phase ? 3 : 1);
    if (phase) {
        prepare<true><<<grid, waves * pairs, 0, stream>>>(in, gq, gk, phase, out, rows);
    } else {
        prepare<false><<<grid, waves * pairs, 0, stream>>>(in, gq, gk, phase, out, rows);
    }
    return int(mcGetLastError());
}
