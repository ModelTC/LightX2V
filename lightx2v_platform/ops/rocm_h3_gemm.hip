// SPDX-License-Identifier: Apache-2.0
// H3 projections on gfx1151. One workgroup of four wave32s computes a
// 128x128 tile, or two 128x64 projections sharing an input for SwiGLU.
using Words = unsigned __attribute__((ext_vector_type(4)));
using Acc = float __attribute__((ext_vector_type(8)));
#if H3_HALF
using Scalar = _Float16;
#else
using Scalar = short;
#endif
using Fragment = Scalar __attribute__((ext_vector_type(16)));

__device__ __forceinline__ Acc dot16(Fragment w, Fragment x, Acc acc) {
#if H3_HALF
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(w, x, acc);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(w, x, acc);
#endif
}

__device__ __forceinline__ Scalar narrow(float x) {
#if H3_HALF
    return Scalar(x);
#else
    unsigned bits = __float_as_uint(x);
    return Scalar((bits + 0x7fffU + ((bits >> 16) & 1)) >> 16);
#endif
}

__device__ __forceinline__ float widen(Scalar x) {
#if H3_HALF
    return float(x);
#else
    return __uint_as_float(unsigned((unsigned short)x) << 16);
#endif
}

// Exchange the 16-byte halves in alternating LDS groups.
__device__ __forceinline__ int swizzle(int i) {
    return i ^ ((i >> 3) & 1);
}

union Panel {
    Words words[2];
    Fragment values;
};

union Output {
    Words words;
    Scalar values[8];
};

__device__ __forceinline__ Fragment read_fragment(const Words* buf, int row) {
    int pos = swizzle(row * 2);
    Panel panel;
    panel.words[0] = buf[pos];
    panel.words[1] = buf[pos ^ 1];
    return panel.values;
}

extern "C" __global__ __launch_bounds__(128) void h3_gemm(
    const Words* __restrict__ x, const Words* __restrict__ w, Words* __restrict__ out,
    const Scalar* __restrict__ bias, int m
#if H3_GATE
    , const Words* __restrict__ residual, const Words* __restrict__ gate,
    const int* __restrict__ indices, int gate_rows
#endif
) {
    constexpr int n = H3_N, steps = H3_K / 16;
    constexpr int width = H3_SWIGLU ? 64 : 128;
    constexpr int group_tiles = H3_GROUP * (n / width);
    const int tid = threadIdx.x, lane = tid & 15, hi = (tid >> 4) & 1;
    const int first = blockIdx.x / group_tiles * H3_GROUP;
    const int count = min(H3_GROUP, (m + 127) / 128 - first);
    const int tile_m = first + blockIdx.x % group_tiles % count;
    const int tile_n = blockIdx.x % group_tiles / count;
    const int wave_m = (tid >> 6) * 64;
    const int wave_n = ((tid >> 5) & 1) * (width / 2);
    __shared__ Words panels[2][512];
    Acc acc[4][4] = {};

    #pragma unroll 8
    for (int step = 0; step < steps; ++step) {
        Words a[2], b[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int index = tid + 128 * j;
            a[j] = x[(tile_m * steps + step) * 256 + index];
            b[j] = w[(tile_n * steps + step) * 256 + index];
        }
        Words* buf = panels[step & 1];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int pos = swizzle(tid + 128 * j);
            buf[pos] = a[j];
            buf[256 + pos] = b[j];
        }
#if H3_HALF
        __syncthreads();
#else
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#endif
        // Paired tiles store 64 value rows followed by 64 gate rows.
#if H3_HALF && H3_SWIGLU
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            Fragment input = read_fragment(buf, wave_m + 16 * i + lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                Fragment weight = read_fragment(buf + 256, wave_n + (j % 2) * 16 + (j / 2) * 64 + lane);
                acc[i][j] = dot16(weight, input, acc[i][j]);
            }
        }
#else
        Fragment inputs[4], weights[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = H3_SWIGLU ? (i % 2) * 16 + (i / 2) * 64 : i * 16;
            inputs[i] = read_fragment(buf, wave_m + i * 16 + lane);
            weights[i] = read_fragment(buf + 256, wave_n + col + lane);
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i][j] = dot16(weights[j], inputs[i], acc[i][j]);
        }
#endif
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = tile_m * 128 + wave_m + i * 16 + lane;
        #pragma unroll
        for (int j = 0; j < width / 32; ++j) {
            const int col = tile_n * width + wave_n + j * 16;
            Output part;
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                float value = acc[i][j][z];
#if H3_HALF
                value += widen(bias[col + z * 2 + hi]);
#endif
#if H3_SWIGLU
                float g = acc[i][j + 2][z];
#if H3_HALF
                g += widen(bias[col + z * 2 + hi + n]);
#endif
                // Round both projections before the FP32 pointwise operation.
                g = widen(narrow(g));
                float sigmoid = 1.0f / (1.0f + __builtin_exp2f(-g * 1.4426950408889634f));
                value = g * sigmoid * widen(narrow(value));
#endif
                part.values[z] = row < m ? narrow(value) : Scalar(0);
            }
            // The two half-waves own alternate columns of each 16-wide result.
            Output result;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                unsigned a = part.words[p], b = __shfl_xor(a, 16);
                if (p / 2 == hi) {
                    result.words[(p % 2) * 2] = __builtin_amdgcn_perm(b, a, hi ? 0x01000504 : 0x05040100);
                    result.words[(p % 2) * 2 + 1] = __builtin_amdgcn_perm(b, a, hi ? 0x03020706 : 0x07060302);
                }
            }
#if H3_SWIGLU
            out[(tile_m * (n / 16) + col / 16) * 256 + row % 128 * 2 + hi] = result.words;
#else
            if (row >= m) continue;
            const int at = (row * n + col) / 8 + hi;
#if H3_GATE
            const int index = indices[row];
            if (unsigned(index) >= unsigned(gate_rows)) continue;
            Output g, r;
            g.words = gate[(index * (6 * n) + col) / 8 + hi];
            r.words = residual[at];
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                float f = widen(result.values[z]), scale = widen(g.values[z]), add = widen(r.values[z]);
#if H3_K == 7168
                // Attention uses fused FP32 modulation. FFN rounds the product first.
                result.values[z] = narrow(__builtin_fmaf(f, scale, add));
#else
                result.values[z] = narrow(widen(narrow(f * scale)) + add);
#endif
            }
#endif
            out[at] = result.words;
#endif
        }
    }
}
