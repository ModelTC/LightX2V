// SPDX-License-Identifier: Apache-2.0
// MiniMax-H3 BF16 attention for RDNA 3.5 wave32.
#ifndef H3_ROWS
// 16 token rows by 128 channels. Repack directly from interleaved input.
// K output [head,subblock32,8,32,16], V output [head,subblock16,128,16].
typedef short B8 __attribute__((ext_vector_type(8)));
extern "C" __global__ __launch_bounds__(256) void kv16(const B8 *__restrict__ k, const B8 *__restrict__ v,
                                                       B8 *__restrict__ ko, B8 *__restrict__ vo, int n) {
    __shared__ __align__(16) short tile[16][136];
    int id = threadIdx.x, h = blockIdx.x % 56, b = blockIdx.x / 56;
    int r = id / 16, c = id % 16, row = b * 16 + r;
    int src = (row * 56 + h) * 16 + c;
    B8 x = row < n ? k[src] : B8{};
    B8 y = row < n ? v[src] : B8{};
    *(B8 *)(&tile[r][8 * c]) = y;
    int base = h * ((n + 63) / 64) * 1024;
    ko[base + b / 2 * 512 + (c / 2) * 64 + (row % 32) * 2 + (c % 2)] = x;
    __syncthreads();
    B8 t;
#pragma unroll
    for (int j = 0; j < 8; j++)
        t[j] = tile[8 * (id & 1) + j][id >> 1];
    vo[base + b * 256 + id] = t;
}

// Each 32-lane wave handles 32 consecutive bitmap words. Both topk sets have unique indices.
extern "C" __global__ __launch_bounds__(128) void sortset(const long long *__restrict__ a,
                                                          const long long *__restrict__ b, int *__restrict__ dest,
                                                          int main, int slots) {
    int t = threadIdx.x, row = blockIdx.x;
    __shared__ unsigned bits[128];
    __shared__ int totals[4];
    bits[t] = 0;
    __syncthreads();
    for (int i = t; i < slots; i += 128) {
        int index = i < main ? int(a[row * main + i]) : int(b[row * (slots - main) + i - main]);
        atomicOr(&bits[(i < main ? 0 : 64) + (index >> 5)], 1u << (index & 31));
    }
    __syncthreads();
    unsigned v = bits[t];
    int lane = t & 31, c = __popc(v), w = t / 32;
    int total = c;
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        int u = __shfl_up(total, j, 32);
        if (lane >= j)
            total += u;
    }
    if (lane == 31)
        totals[w] = total;
    __syncthreads();
    // The first two waves emit the primary set, then the other two emit the random tail.
    int pos = row * slots + (w >= 2 ? main : 0) + (w & 1 ? totals[w - 1] : 0) + total - c;
    while (v) {
        int idx = (t & 63) * 32 + __ffs(v) - 1;
        dest[pos++] = idx;
        v &= v - 1;
    }
}

#else
// Exchange partial maxima and sums between lanes 16 apart.
template <typename T> __device__ __forceinline__ T flip(T a) {
    union {
        T t;
        int i;
    } r;
    r.t = a;
    r.i = __builtin_amdgcn_permlanex16(r.i, r.i, 0x76543210, 0xfedcba98, false, false);
    return r.t;
}
typedef short b16;
typedef short B16 __attribute__((ext_vector_type(16)));
typedef float F8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ F8 dot16(B16 a, B16 b, F8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }
typedef short B8 __attribute__((ext_vector_type(8)));
typedef unsigned U4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float ex(float a) {
    float v;
    asm("v_exp_f32 %0, %1" : "=v"(v) : "v"(a));
    return v;
}
__device__ __forceinline__ b16 bf(float f) {
    // Round the FP32 accumulator to nearest-even BF16.
    unsigned v = __float_as_uint(f);
    return b16((v + 0x7fffu + ((v >> 16) & 1)) >> 16);
}
__device__ __forceinline__ B16 gather(F8 a, int hi) {
    B16 r;
#pragma unroll
    for (int t = 0; t < 8; t += 2) {
        unsigned x0 = __float_as_uint(a[t]), x1 = __float_as_uint(a[t + 1]);
        x0 += 0x7fffu + ((x0 >> 16) & 1);
        x1 += 0x7fffu + ((x1 >> 16) & 1);
        unsigned x = __builtin_amdgcn_perm(x1, x0, 0x07060302);
        unsigned y = flip(x);
        unsigned u = __builtin_amdgcn_perm(y, x, hi ? 0x01000504 : 0x05040100);
        unsigned v = __builtin_amdgcn_perm(y, x, hi ? 0x03020706 : 0x07060302);
        r[t * 2] = u;
        r[t * 2 + 1] = u >> 16;
        r[t * 2 + 2] = v;
        r[t * 2 + 3] = v >> 16;
    }
    return r;
}
// Input Q is [N,56,128], K and V are head-major. V is transposed within each 16-key block.
// Each wave computes 16 queries. Lane pairs represent even/odd key and output coordinates.
__device__ __forceinline__ B16 read16(const b16 *p, int pos) {
    int off = pos / 8;
    // Exchange 16-byte halves in alternating LDS groups to avoid bank conflicts.
    int idx = off ^ ((off >> 3) & 1);
    int ix2 = idx ^ 1;
    B8 a = ((const B8 *)p)[idx], b = ((const B8 *)p)[ix2];
    return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
#if SPARSE
#define H3_OCCUPANCY __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
#define H3_OCCUPANCY
#endif
extern "C" __global__ H3_OCCUPANCY __launch_bounds__(128) void attn(const b16 *__restrict__ Q,
                                                                    const b16 *__restrict__ K,
                                                                    const b16 *__restrict__ V, b16 *__restrict__ O,
                                                                    const int *__restrict__ order, int start, int slots,
                                                                    int mainCount, int bias_bits) {
    constexpr int N = H3_ROWS;
    const float bias = __int_as_float(bias_bits);
    const int id = threadIdx.x, lane = id % 16, hi = (id >> 4) & 1;
    const int row = start + blockIdx.x * (4 * 16) + (id >> 5) * 16 + lane;
    const int head = blockIdx.y, blocks = (N + 63) / 64;
    const int base = head * (blocks * 8192);
    B16 q[8];
    F8 acc[8] = {};
#pragma unroll
    for (int d = 0; d < 8; d++)
        q[d] = ((const B16 *)(Q + ((min(row, N - 1) * 56 + head) * 128)))[d];
    float top = -__builtin_inff(), z = 0;
    __shared__ __align__(32) b16 kv[8192];
#pragma unroll 1
    for (int pos = 0; pos < (SPARSE ? slots : blocks) * 2; pos++) {
        int j = pos >> 1;
        int bi = SPARSE ? order[(head * blocks + start / 64 + blockIdx.x) * slots + j] : j;
        int col = bi * 64 + (pos & 1) * 32;
        const b16 *kp = K + base + col * 128, *vp = V + base + col * 128;
        b16 *sh = kv;
        constexpr int nvec = 512 / (4 * 32);
        U4 ks[nvec], vs[nvec];
#pragma unroll
        for (int i = 0; i < nvec; i++) {
            int off = i * 4 * 32 + id;
            ks[i] = ((const U4 *)kp)[off];
            vs[i] = ((const U4 *)vp)[off];
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
        for (int i = 0; i < nvec; i++) {
            int off = i * 4 * 32 + id;
            int idx = off ^ ((off >> 3) & 1);
            ((U4 *)sh)[idx] = ks[i];
            ((U4 *)sh)[512 + idx] = vs[i];
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        kp = sh;
        vp = sh + 4096;
        F8 s[2] = {};
#pragma unroll
        for (int d = 0; d < 8; d++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int off = (d * 32 + r * 16 + lane) * 16;
                s[r] = dot16(read16(kp, off), q[d], s[r]);
            }
        }
        if (col + 32 > N) {
#if SPARSE
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int r = 0; r < 2; r++) {
#pragma unroll
                for (int t = 0; t < 8; t++)
                    if (col + r * 16 + t * 2 + hi >= N)
                        s[r][t] = -__builtin_inff();
            }
        }
        float m = -__builtin_inff();
#pragma unroll
        for (int r = 0; r < 2; r++) {
#pragma unroll
            for (int t = 0; t < 8; t++) {
                // log2(e) / sqrt(128), for base-two online softmax.
                float v = s[r][t] * 0.12751743082459868f;
                v += (SPARSE && j >= mainCount ? bias : 0.f);
                s[r][t] = v;
                m = __builtin_fmaxf(m, v);
            }
        }
        m = __builtin_fmaxf(top, __builtin_fmaxf(m, flip(m)));
        float scale = ex(top - m);
        top = m;
        float sum = 0.f;
        B16 p[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
#pragma unroll
            for (int t = 0; t < 8; t++) {
                s[r][t] = ex(s[r][t] - m);
                sum += s[r][t];
            }
            p[r] = gather(s[r], hi);
        }
        z = __builtin_fmaf(z, scale, sum + flip(sum));
#if !SPARSE
        __builtin_amdgcn_sched_barrier(0);
#endif
        if (__any(scale != 1.0f)) {
#if !SPARSE
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int j = 0; j < 8; j++)
                acc[j] *= scale;
#if !SPARSE
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
#pragma unroll
        for (int d = 0; d < 8; d++) {
            F8 tmp = acc[d];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int off = (r * 128 + d * 16 + lane) * 16;
                tmp = dot16(read16(vp, off), p[r], tmp);
            }
            acc[d] = tmp;
        }
    }
    if (row < N) {
#pragma unroll
        for (int d = 0; d < 8; d++) {
#pragma unroll
            for (int t = 0; t < 8; t++) {
                // The following projection reads 128-row x 16-channel BF16 panels.
                O[((row / 128) * 448 + head * 8 + d) * 2048 + (row % 128) * 16 + t * 2 + hi] = bf(acc[d][t] / z);
            }
        }
    }
}

#endif
