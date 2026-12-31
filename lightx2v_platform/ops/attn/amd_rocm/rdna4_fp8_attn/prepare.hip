// Inputs of the kernels in attention.hip: bf16 [N, H, 128] -> e4m3, one contiguous block per head.

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int v4i __attribute__((ext_vector_type(4)));

namespace {
constexpr int HD = 128;
constexpr int BK = 32;
constexpr int NC = 4;       // clusters of queries
constexpr int ROUNDS = 2;   // of k-means

__device__ __forceinline__ float lo16(int w) { return __uint_as_float((uint32_t)w << 16); }
__device__ __forceinline__ float hi16(int w) { return __uint_as_float((uint32_t)w & 0xFFFF0000u); }
__device__ __forceinline__ float clamp448(float x) { return fminf(fmaxf(x, -448.f), 448.f); }
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
    uint32_t w = 0;
    w = __builtin_amdgcn_cvt_pk_fp8_f32(clamp448(a), clamp448(b), w, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(clamp448(c), clamp448(d), w, true);
}
}  // namespace

// Per head and channel: sum and largest magnitude over one of `parts` equal row ranges. Fixed order, so reproducible.
__global__ __launch_bounds__(256) void stats_kernel(const uint16_t* __restrict__ x, float* __restrict__ sum, float* __restrict__ amax, int N, int parts, int stride_n, int stride_h) {
    __shared__ float ls[8][HD], lm[8][HD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, part = tid & 7, h = blockIdx.y;
    const int groups = (N + 31) / 32, g0 = (int)((long long)groups * blockIdx.x / parts), g1 = (int)((long long)groups * (blockIdx.x + 1) / parts);
    float s[16], m[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = m[i] = 0.f;
    for (int g = g0; g < g1; ++g) {
        const int row = g * 32 + (tid >> 3);
        if (row >= N) continue;
        const v4i* src = (const v4i*)(x + (size_t)row * stride_n + (size_t)h * stride_h + part * 16);
        const v4i a[2] = {src[0], src[1]};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int word = a[i >> 3][(i >> 1) & 3];
            const float y = (i & 1) ? hi16(word) : lo16(word);
            s[i] += y;
            m[i] = fmaxf(m[i], fabsf(y));
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        s[i] += __shfl_xor(s[i], 8);
        s[i] += __shfl_xor(s[i], 16);
        m[i] = fmaxf(m[i], __shfl_xor(m[i], 8));
        m[i] = fmaxf(m[i], __shfl_xor(m[i], 16));
        if (lane < 8) {
            ls[wave][part * 16 + i] = s[i];
            lm[wave][part * 16 + i] = m[i];
        }
    }
    __syncthreads();
    if (tid >= HD) return;
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        a += ls[w][tid];
        b = fmaxf(b, lm[w][tid]);
    }
    const size_t at = ((size_t)blockIdx.x * gridDim.y + h) * HD + tid;
    sum[at] = a;
    amax[at] = b;
}

// Rows of one kind, such as audio, share a large common component. One mean over all rows would be the mean of the video rows, and removing
// that from the few audio rows makes them larger. So the queries of every head get NC means, found by k-means over the sums of 32 rows each.
//   sums: [groups][H][128]  ->  centers: [H][NC][128], label: [H][stride] (cluster of every group), plus NC in clusters with less than 1/16
//   of all rows. Those take the exact softmax. Groups behind the sequence get label 0.
// One workgroup per head. Its 256 lanes hold 32 groups x 8 parts of 16 channels at a time.
__global__ __launch_bounds__(256) void cluster_kernel(const float* __restrict__ sums, float* __restrict__ centers, int* __restrict__ label, int N, int groups, int stride) {
    __shared__ float c[NC][HD];          // centers
    __shared__ float part_sum[8][NC][HD];  // per wave
    __shared__ float rows_in[NC][32];      // rows per cluster and group slot
    __shared__ float best[8];              // largest gain of a wave and where it was
    __shared__ int where[8];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, slot = tid >> 3, part = tid & 7, h = blockIdx.x, H = gridDim.x;
    const int steps = (groups + 31) / 32;
    auto size = [&](int g) { return g == groups - 1 ? (float)(N - 32 * g) : 32.f; };
    auto row8 = [](float x) {  // sum over the 8 lanes of one group
        x += __shfl_xor(x, 1);
        x += __shfl_xor(x, 2);
        return x + __shfl_xor(x, 4);
    };
    // Adds the sums of all groups to their cluster in `own(group, sums)`, then turns the totals into means.
    auto accumulate = [&](auto own, bool only_first) {
        float acc[NC][16], n[NC];
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            n[k] = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc[k][i] = 0.f;
        }
        for (int t = 0; t < steps; ++t) {
            const int g = t * 32 + slot;
            if (g >= groups) continue;
            const float* src = sums + ((size_t)g * H + h) * HD + part * 16;
            float x[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = src[i];
            const int k = own(g, x);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (j == k) {
                    n[j] += size(g);
#pragma unroll
                    for (int i = 0; i < 16; ++i) acc[j][i] += x[i];
                }
        }
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            if (part == 0) rows_in[k][slot] = n[k];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float a = acc[k][i];
                a += __shfl_xor(a, 8);
                a += __shfl_xor(a, 16);
                if (lane < 8) part_sum[wave][k][part * 16 + i] = a;
            }
        }
        __syncthreads();
        if (tid < HD)
#pragma unroll
            for (int k = 0; k < (NC); ++k) {
                if (only_first && k > 0) continue;
                float a = 0.f, m = 0.f;
                for (int w = 0; w < 8; ++w) a += part_sum[w][k][tid];
                for (int w = 0; w < 32; ++w) m += rows_in[k][w];
                if (m > 0.f) c[k][tid] = a / m;
            }
        __syncthreads();
    };
    // Squared distances of the mean of group g to the first `count` centers.
    auto nearest = [&](const float* x, int g, int count, float& least) {
        float d[NC];
#pragma unroll
        for (int k = 0; k < NC; ++k) d[k] = 0.f;
        const float inv = 1.f / size(g);
#pragma unroll
        for (int i = 0; i < 16; ++i)
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                const float e = x[i] * inv - c[k][part * 16 + i];
                d[k] += e * e;
            }
        int arg = 0;
        least = 1e38f;
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            d[k] = row8(d[k]);
            if (k < count && d[k] < least) {
                least = d[k];
                arg = k;
            }
        }
        return arg;
    };

    if (tid < HD)
#pragma unroll
        for (int k = 0; k < NC; ++k) c[k][tid] = 0.f;
    __syncthreads();
    accumulate([](int, const float*) { return 0; }, true);
    // The next seed is the group that profits most from a mean of its own.
    for (int k = 1; k < NC; ++k) {
        float top = -1.f;
        int at = 0;
        for (int t = 0; t < steps; ++t) {
            const int g = t * 32 + slot;
            float gain = -1.f;
            if (g < groups) {
                const float* src = sums + ((size_t)g * H + h) * HD + part * 16;
                float x[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) x[i] = src[i];
                nearest(x, g, k, gain);
                gain *= size(g);
            }
            if (gain > top) {
                top = gain;
                at = g;
            }
        }
        for (int m = 8; m < 32; m *= 2) {  // the lowest group wins a tie
            const float o = __shfl_xor(top, m);
            const int oa = __shfl_xor(at, m);
            if (o > top || (o == top && oa < at)) {
                top = o;
                at = oa;
            }
        }
        if (lane == 0) {
            best[wave] = top;
            where[wave] = at;
        }
        __syncthreads();
        top = best[0];
        at = where[0];
        for (int w = 1; w < 8; ++w)
            if (best[w] > top || (best[w] == top && where[w] < at)) {
                top = best[w];
                at = where[w];
            }
        __syncthreads();
        if (tid < HD) c[k][tid] = sums[((size_t)at * H + h) * HD + tid] / size(at);
        __syncthreads();
    }
    auto assign = [&](int g, const float* x) {
        float d;
        return nearest(x, g, NC, d);
    };
    for (int r = 0; r < ROUNDS; ++r) accumulate(assign, false);

    // Final labels, and the number of rows in every cluster.
    float n[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) n[k] = 0.f;
    for (int pass = 0; pass < 2; ++pass) {
        bool few[NC];
        if (pass)
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                float m = 0.f;
                for (int w = 0; w < 32; ++w) m += rows_in[k][w];
                few[k] = m * 16.f < (float)N;
            }
        for (int t = 0; t * 32 < stride; ++t) {
            const int g = t * 32 + slot;
            if (g >= stride) continue;
            int k = 0;
            if (g < groups) {
                const float* src = sums + ((size_t)g * H + h) * HD + part * 16;
                float x[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) x[i] = src[i];
                k = assign(g, x);
                if (!pass) n[k] += size(g);
                if (pass && few[k]) k += NC;
            }
            if (pass && part == 0) label[h * stride + g] = k;
        }
        if (!pass) {
            if (part == 0)
#pragma unroll
                for (int k = 0; k < NC; ++k) rows_in[k][slot] = n[k];
            __syncthreads();
        }
    }
    if (tid < HD)
#pragma unroll
        for (int k = 0; k < NC; ++k) centers[(h * NC + k) * HD + tid] = c[k][tid];
}

// Q or K of one head: (x - mean) * scale, rotated by a Walsh-Hadamard transform. Q has NC means, chosen by label[h][row / 32]. K has one, and also gets
// bias[h][c][row] = (x - mean) . dir[h][c], where dir[h][c] = 8 log2(e) * softmax_scale * (mean c of Q).
// Every lane converts 16 channels, so a wave holds 4 rows and a workgroup 32.
template <bool KEYS>
__global__ __launch_bounds__(256) void rows_kernel(const uint16_t* __restrict__ x, const float* __restrict__ mean, const int* __restrict__ label, const float* __restrict__ scale,
                                                   const float* __restrict__ dir, uint8_t* __restrict__ out, float* __restrict__ bias, int N, int pad, int stride_n, int stride_h) {
    const int tid = threadIdx.x, row = blockIdx.x * 32 + (tid >> 3), part = tid & 7, h = blockIdx.y;
    if (row >= pad) return;
    v4i w = {0, 0, 0, 0};
    float dot[NC] = {};
    if (row < N) {
        const v4i* src = (const v4i*)(x + (size_t)row * stride_n + (size_t)h * stride_h + part * 16);
        const v4i a[2] = {src[0], src[1]};
        const float* m = mean + (KEYS ? h : h * NC + label[h * (pad / 32) + row / 32] % NC) * HD + part * 16;
        float y[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int word = a[i >> 3][(i >> 1) & 3];
            y[i] = ((i & 1) ? hi16(word) : lo16(word)) - m[i];
            if (KEYS)
#pragma unroll
                for (int c = 0; c < NC; ++c) dot[c] += y[i] * dir[(h * NC + c) * HD + part * 16 + i];
        }
        // FP8 rounds every number by up to 6% of itself, so channels in which both q and k are large dominate the error of q.k. The Walsh-Hadamard
        // transform is orthogonal: it leaves q.k unchanged and spreads large channels over all of them. No value can grow by more than sqrt(128),
        // which the scale leaves room for.
#pragma unroll
        for (int d = 1; d < 16; d *= 2)
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (!(i & d)) {
                    const float u = y[i], t = y[i + d];
                    y[i] = u + t;
                    y[i + d] = u - t;
                }
#pragma unroll
        for (int d = 1; d < 8; d *= 2)
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float other = __shfl_xor(y[i], d);
                y[i] = (part & d) ? other - y[i] : y[i] + other;
            }
        const float s = scale[h] * 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = (int)fp8x4(y[4 * j] * s, y[4 * j + 1] * s, y[4 * j + 2] * s, y[4 * j + 3] * s);
    }
    *(v4i*)(out + ((size_t)h * pad + row) * HD + part * 16) = w;
    if (KEYS) {
        // Sum over the 8 lanes of a row. The order is fixed, so the result is reproducible.
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            dot[c] += __shfl_xor(dot[c], 1);
            dot[c] += __shfl_xor(dot[c], 2);
            dot[c] += __shfl_xor(dot[c], 4);
            if (part == 0) bias[((size_t)h * NC + c) * pad + row] = row < N ? dot[c] : -1e30f;
        }
    }
}

// V of one head in tiles of 32 keys: [pad / 32][128 channels][32 keys], v / scale[h][channel].
__global__ __launch_bounds__(256) void values_kernel(const uint16_t* __restrict__ x, const float* __restrict__ scale, uint8_t* __restrict__ out, int N, int pad, int stride_n, int stride_h) {
    __shared__ __attribute__((aligned(16))) uint8_t tile[BK][HD];
    const int tid = threadIdx.x, h = blockIdx.y, t = blockIdx.x;
    const int row = t * BK + (tid >> 3), part = tid & 7;
    v4i w = {0, 0, 0, 0};
    if (row < N) {
        const v4i* src = (const v4i*)(x + (size_t)row * stride_n + (size_t)h * stride_h + part * 16);
        const v4i a[2] = {src[0], src[1]};
        const float* s = scale + h * HD + part * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = j * 4 + e, word = a[i >> 3][(i >> 1) & 3];
                y[e] = ((i & 1) ? hi16(word) : lo16(word)) / s[i];
            }
            w[j] = (int)fp8x4(y[0], y[1], y[2], y[3]);
        }
    }
    *(v4i*)(tile[tid >> 3] + part * 16) = w;
    __syncthreads();
    const int ch = tid >> 1, k0 = (tid & 1) * 16;
    v4i r = {0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < 16; ++k) r[k >> 2] |= (int)tile[k0 + k][ch] << (8 * (k & 3));
    *(v4i*)(out + ((size_t)h * pad + t * BK) * HD + ch * BK + k0) = r;
}
