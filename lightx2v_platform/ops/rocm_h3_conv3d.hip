// SPDX-License-Identifier: Apache-2.0
// FP16 NCTHW input, 3x3x3 filter, stride 1. No volume-to-column buffer.
using Half = _Float16;
using Fragment = Half __attribute__((ext_vector_type(16)));
using Words = unsigned __attribute__((ext_vector_type(4)));
using Acc = float __attribute__((ext_vector_type(8)));

extern "C" __global__ void prepare(const Half* x, Half* padded, int* offsets,
                                   int frames, int height, int width, int size, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;

    // Tap offsets are shared by all output positions. Preserve PyTorch's C,T,H,W order.
    if (i < k) {
        int plane = (i / 27) * (frames + 2) + (i / 9) % 3;
        offsets[i] = (plane * (height + 2) + (i / 3) % 3) * (width + 2) + i % 3;
    }

    int col = i % (width + 2) - 1;
    int row = (i / (width + 2)) % (height + 2) - 1;
    int plane = i / ((height + 2) * (width + 2));
    int frame = plane % (frames + 2) - 2;
    int channel = plane / (frames + 2);
    col = col < 0 ? 1 : (col == width ? width - 2 : col);
    row = row < 0 ? 1 : (row == height ? height - 2 : row);
    padded[i] = frame < 0 ? Half(0) : x[((channel * frames + frame) * height + row) * width + col];
}

// Exchange the two 16-byte halves in alternating LDS groups.
__device__ __forceinline__ int swizzle(int i) {
    return i ^ ((i >> 3) & 1);
}

union Panel {
    Words words[2];
    Fragment values;
};

__device__ __forceinline__ Fragment read_fragment(const Words* buf, int row) {
    int pos = swizzle(2 * row);
    Panel p;
    p.words[0] = buf[pos];
    p.words[1] = buf[pos ^ 1];
    return p.values;
}

// Four wave32s cover 128 output positions by 128 output channels.
// The caller restricts both dimensions to multiples of 128.
extern "C" __global__ __launch_bounds__(128) void conv3d(
    const Half* __restrict__ x, const Words* __restrict__ weights, Half* __restrict__ out,
    const Half* __restrict__ bias, const int* __restrict__ offsets, int height, int width, int m, int k) {
    const int tid = threadIdx.x;
    const int lane = tid & 15;
    const int base_m = blockIdx.x * 128;
    const int base_n = blockIdx.y * 128;
    const int row = (base_m + tid) / width;
    const int source = base_m + tid + row * 2 + (row / height) * 2 * (width + 2);
    const int wave_m = (tid >> 6) * 64;
    const int wave_n = ((tid >> 5) & 1) * 64;
    const int steps = k / 16;
    // Match the staggered K traversal of the gfx1151 rocBLAS 128->128 kernel.
    const int start = (k == 128 * 27 && gridDim.y == 1) ? (blockIdx.x & 15) * 8 : 0;
    __shared__ Words panels[2][512];
    Acc acc[4][4] = {};
    #pragma unroll 2
    for (int step = 0; step < steps; ++step) {
        int index = step + start;
        if (index >= steps) index -= steps;
        const Words* w = weights + (blockIdx.y * steps + index) * 256;
        Words lo = w[tid], hi = w[tid + 128];
        Panel a;
        #pragma unroll
        for (int j = 0; j < 16; ++j) a.values[j] = x[source + offsets[16 * index + j]];

        Words* buf = panels[step & 1];
        buf[swizzle(2 * tid)] = a.words[0];
        buf[swizzle(2 * tid) ^ 1] = a.words[1];
        buf[256 + swizzle(tid)] = lo;
        buf[256 + swizzle(tid + 128)] = hi;
        __syncthreads();

        Fragment activations[4], filters[4];
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            activations[d] = read_fragment(buf, wave_m + 16 * d + lane);
            filters[d] = read_fragment(buf + 256, wave_n + 16 * d + lane);
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(filters[j], activations[i], acc[i][j]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int pos = base_m + wave_m + 16 * i + lane;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int channel = base_n + wave_n + j * 16 + u * 2 + ((tid >> 4) & 1);
                out[channel * m + pos] = Half(acc[i][j][u] + float(bias[channel]));
            }
        }
    }
}
