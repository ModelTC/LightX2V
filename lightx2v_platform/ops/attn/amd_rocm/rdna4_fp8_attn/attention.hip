// FP8 self-attention for RDNA4 (gfx1201): Q.K^T and P.V run on the FP8 WMMA units and accumulate in FP32.
//
// FP8 keeps its relative precision under any scale, so Q and K are scaled such that q.k is 8 * log2(p) up to a
// constant per row. That number plus the row constant, rounded to an integer in [0, 126] and read as an e4m3 byte,
// is the unnormalized probability: 2^(c/8 - 7) with a linear mantissa. No scale, exp or FP8 conversion is needed.
//
// One workgroup handles 256 queries of one head at a time and streams all keys through LDS in tiles of 32.
//
// A few heads have scores in the hundreds or thousands. Rounding Q and K to FP8 then changes the scores by whole units and picks other
// keys. Their scores are computed from the original bf16 Q and K instead, P.V stays FP8.
//
// Compiled at run time, see hiprtc.py. The host side is in kernel.py.

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));

namespace {
constexpr int HD = 128;
constexpr int NW = 8;  // waves per workgroup
template <bool BF16>
constexpr int FRAGMENTS = BF16 ? 1 : 2;  // 16-query fragments per wave, limited by the registers
template <bool BF16>
constexpr int QUERIES = NW * 16 * FRAGMENTS<BF16>;  // of a workgroup at a time
template <bool BF16>
constexpr int BATCHES = BF16 ? 4 : 1;  // Most calls have no head for the bf16 kernel. Fewer workgroups then return sooner.
constexpr int NT = NW * 32;
constexpr int BK = 32;
constexpr int NC = 4;  // clusters of queries, each with its own mean
constexpr int NB = 3;  // LDS tiles: being read, being read by waves that are ahead, being filled
constexpr float TOP = 126.f;  // code of a row maximum: 448, the largest e4m3 value

// Lane `col` of a wave needs keys col and col + 16 and channels col, col + 16, ... Keep them together, so that one address
// register with constant offsets serves all of its loads.
template <bool BF16>
struct Channels {  // 8 channels of one query or key
    using type = v2i;
};
template <>
struct Channels<true> {
    using type = v8bf;
};
template <bool BF16>
struct Tile {
    static constexpr int KEY = BF16 ? 2 * HD : HD;  // bytes per key
    static constexpr int V_AT = 2 * KEY;
    static constexpr int COLUMN = V_AT + 8 * BK + 16;  // the padding lets the 32 lanes of one load hit all LDS banks evenly
    uint8_t d[16][COLUMN];  // [col]: 2 keys x 128 channels, then 8 channels x 32 keys
    float bias[NC][BF16 ? 0 : BK];
};

__device__ __forceinline__ uint32_t bf16_bits(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
// The value of the lane that holds the other 8 keys of the same query.
__device__ __forceinline__ float other_half(float x) {
    const int i = __float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false));
}
__device__ __forceinline__ uint32_t code4(float a, float b, float c, float d) {
    uint32_t w = __builtin_amdgcn_cvt_pk_u8_f32(a, 0, 0u);
    w = __builtin_amdgcn_cvt_pk_u8_f32(b, 1, w);
    w = __builtin_amdgcn_cvt_pk_u8_f32(c, 2, w);
    return __builtin_amdgcn_cvt_pk_u8_f32(d, 3, w);
}
__device__ __forceinline__ v2i codes(const v8f& x) { return v2i{(int)code4(x[0], x[1], x[2], x[3]), (int)code4(x[4], x[5], x[6], x[7])}; }
// The same probabilities rounded correctly instead of with a linear mantissa. Costs an exp2 per value.
__device__ __forceinline__ uint32_t exact2(float a, float b, uint32_t w, bool high) {
    const float pa = __builtin_amdgcn_exp2f((a - TOP) * 0.125f) * 448.f, pb = __builtin_amdgcn_exp2f((b - TOP) * 0.125f) * 448.f;
    return high ? __builtin_amdgcn_cvt_pk_fp8_f32(pa, pb, w, true) : __builtin_amdgcn_cvt_pk_fp8_f32(pa, pb, w, false);
}
__device__ __forceinline__ v2i exact_codes(const v8f& x) {
    return v2i{(int)exact2(x[2], x[3], exact2(x[0], x[1], 0u, false), true), (int)exact2(x[6], x[7], exact2(x[4], x[5], 0u, false), true)};
}
// Bit 7 of a byte is set if the byte is above 126.
__device__ __forceinline__ uint32_t above126(v2i p) { return ((uint32_t)p[0] + 0x01010101u) | (uint32_t)p[0] | ((uint32_t)p[1] + 0x01010101u) | (uint32_t)p[1]; }

__device__ __forceinline__ void bar_signal() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier_signal(-1);
}
__device__ __forceinline__ void bar_wait() {
    __builtin_amdgcn_s_barrier_wait(-1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
}  // namespace

// Q8: [H][NqPad][128], K8: [H][NkPad][128], V8: [H][NkPad/32][128][32], all e4m3 bytes. bias: [H][NC][NkPad], very negative for padding.
// label: [H][NqPad/32], the cluster of every 32 queries, plus NC if they take the exact softmax. Q, K: the bf16 originals with their strides
// in elements. wide: [H], whether the scores need bf16. sv: [H][128] scale of V. out: [N][H][128] bf16.
//
// Both kernels are launched and leave the heads of the other one alone, so the host never has to wait for the statistics.
struct Input {
    const uint8_t *q8, *k8, *v8;
    const float* bias;
    const int* label;
    const uint16_t *q, *k;
    const int* wide;
    const float* sv;
    uint16_t* out;
    float unit;
    int n, nq, nk, h, q_n, q_h, k_n, k_h;
};

template <bool BF16>
__device__ __forceinline__ void attend(const Input& in, Tile<BF16>* lds, int h, int first) {
    using T = Tile<BF16>;
    constexpr int NQF = FRAGMENTS<BF16>;
    const int N = in.n, NkPad = in.nk;
    const int tid = threadIdx.x, lane = tid & 31, col = lane & 15, half = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int q0 = first + wave * 16 * NQF;
    const int tag = BF16 ? NC : __builtin_amdgcn_readfirstlane(in.label[h * (in.nq / 32) + q0 / 32]);
    const int cluster = tag % NC;
    const bool exact = BF16 || tag >= NC;  // few rows with concentrated attention, for example text and audio

    // --- streaming of K, V and bias: every thread moves 16-byte chunks -------------------------------------------
    const bool load_b = !BF16 && wave == NW / 2;
    const uint8_t* kt = BF16 ? (const uint8_t*)(in.k + (size_t)h * in.k_h + (size_t)(tid >> 3) * in.k_n + (tid & 7) * 16) : in.k8 + (size_t)h * NkPad * HD + tid * 16;
    const uint8_t* vt = in.v8 + (size_t)h * NkPad * HD;
    const float* bt = in.bias + (size_t)h * NC * NkPad;
    const int key = tid >> 3, ch = tid >> 1;
    const int k_to = (key & 15) * T::COLUMN + (key >> 4) * T::KEY + (tid & 7) * (T::KEY / 8), v_to = (ch & 15) * T::COLUMN + T::V_AT + (ch >> 4) * BK + (tid & 1) * 16;
    struct Stage {
        v4i k[BF16 ? 2 : 1], v, b;
    };
    auto fetch = [&](Stage& s, int t) {
        if constexpr (BF16) {
            s.k[0] = s.k[1] = v4i{};
            if (t * BK + key < N) {  // the original has no padding rows
                s.k[0] = ((const v4i*)kt)[0];
                s.k[1] = ((const v4i*)kt)[1];
            }
            kt += (size_t)BK * in.k_n * 2;
        } else {
            s.k[0] = *(const v4i*)kt;
            kt += BK * HD;
        }
        s.v = *(const v4i*)(vt + tid * 16);
        if (load_b) s.b = *(const v4i*)(bt + (lane >> 3) * NkPad + (lane & 7) * 4);
        vt += BK * HD;
        bt += BK;
    };
    auto publish = [&](int b, const Stage& s) {
        uint8_t* d = lds[b].d[0];
        *(v4i*)(d + k_to) = s.k[0];
        if constexpr (BF16) *(v4i*)(d + k_to + 16) = s.k[1];
        *(v4i*)(d + v_to) = s.v;
        if constexpr (!BF16)
            if (load_b) *(v4i*)(lds[b].bias[0] + lane * 4) = s.b;
    };

    // --- state per query fragment -----------------------------------------------------------------------------------
    using Part = typename Channels<BF16>::type;
    auto wmma_scores = [](Part k, Part q, v8f x) {
        if constexpr (BF16)
            return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k, q, x);
        else
            return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(k, q, x);
    };
    Part qf[NQF][8];
    v8f o[NQF][8];
    float c[NQF], l[NQF];  // row constant and sum of P
#pragma unroll
    for (int f = 0; f < NQF; ++f) {
        const int q = q0 + f * 16 + col;
        if constexpr (BF16) {
            const uint16_t* row = in.q + (size_t)h * in.q_h + (size_t)q * in.q_n + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) qf[f][i] = q < N ? *(const v8bf*)(row + i * 16) : v8bf{};
        } else {
            const uint8_t* row = in.q8 + ((size_t)h * in.nq + q) * HD + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) qf[f][i] = *(const v2i*)(row + i * 16);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) o[f][i] = v8f{};
        c[f] = 0.f;
        l[f] = 0.f;
    }

    auto compute = [&](int b, int t) {
        const uint8_t* mine = lds[b].d[0] + col * T::COLUMN;
#pragma unroll
        for (int kb = 0; kb < BK / 16; ++kb) {
            const uint8_t* keys = mine + kb * T::KEY + half * (T::KEY / 16);
            v8f x[NQF];
            v2i p[NQF];
#pragma unroll
            for (int f = 0; f < NQF; ++f) x[f] = BF16 ? v8f{} : *(const v8f*)(lds[b].bias[cluster] + kb * 16 + half * 8) + c[f];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const Part kf = *(const Part*)(keys + i * (T::KEY / 8));
#pragma unroll
                for (int f = 0; f < NQF; ++f) x[f] = wmma_scores(kf, qf[f][i], x[f]);
            }
            if constexpr (BF16) {
#pragma unroll
                for (int f = 0; f < NQF; ++f) x[f] = x[f] * in.unit + c[f];
                const int valid = N - (t * BK + kb * 16 + half * 8);
                if (__builtin_amdgcn_ballot_w32(valid < 8))
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (e >= valid)
#pragma unroll
                            for (int f = 0; f < NQF; ++f) x[f][e] = -1e30f;
            }
#pragma unroll
            for (int f = 0; f < NQF; ++f) p[f] = codes(x[f]);
            const bool start = t == 0 && kb == 0;
            uint32_t over = 0;
#pragma unroll
            for (int f = 0; f < NQF; ++f) over |= above126(p[f]) & 0x80808080u;
            if (start || exact || __builtin_amdgcn_ballot_w32(over != 0)) {
                // A new row maximum. Rescale what has been accumulated and lower the row constant.
#pragma unroll
                for (int f = 0; f < NQF; ++f) {
                    float m = x[f][0];
#pragma unroll
                    for (int e = 1; e < 8; ++e) m = fmaxf(m, x[f][e]);
                    m = fmaxf(m, other_half(m));
                    // A code may exceed TOP by the rounding, an exactly rounded probability may not exceed 448 at all.
                    if (!(start || m > (exact ? TOP : TOP + 0.5f))) m = TOP;  // this row keeps its constant
                    const float d = m - TOP;
                    if (!start) {
                        const float a = __builtin_amdgcn_exp2f(d * -0.125f);
#pragma unroll
                        for (int i = 0; i < 8; ++i) o[f][i] *= a;
                        l[f] *= a;
                    }
                    c[f] -= d;
                    x[f] = (x[f] - m) + TOP;  // exact for the maximum itself, however large the scores are
                    p[f] = codes(x[f]);
                }
            }
            if (exact)
#pragma unroll
                for (int f = 0; f < NQF; ++f) p[f] = exact_codes(x[f]);
            uint32_t used[NQF], any = 0;
#pragma unroll
            for (int f = 0; f < NQF; ++f) {
                l[f] = __builtin_amdgcn_dot4_f32_fp8_fp8(p[f][0], 0x38383838, l[f]);  // 0x38 is 1.0
                l[f] = __builtin_amdgcn_dot4_f32_fp8_fp8(p[f][1], 0x38383838, l[f]);
                used[f] = __builtin_amdgcn_ballot_w32((p[f][0] | p[f][1]) != 0);
                any |= used[f];
            }
            // Fragments whose probabilities all round to zero contribute nothing.
            if (any) {
                v2i vf[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) vf[i] = *(const v2i*)(mine + T::V_AT + half * 8 + i * BK + kb * 16);
#pragma unroll
                for (int f = 0; f < NQF; ++f)
                    if (used[f])
#pragma unroll
                        for (int i = 0; i < 8; ++i) o[f][i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vf[i], p[f], o[f][i]);
            }
        }
    };

    // --- main loop: tile t + 1 enters LDS and tile t + 2 is on its way from memory while tile t is computed --------
    const int nt = NkPad / BK;
    Stage s;
    fetch(s, 0);
    publish(0, s);
    if (nt > 1) fetch(s, 1);
    bar_signal();
    for (int t = 0, b = 0; t < nt; ++t) {
        const int next = b == NB - 1 ? 0 : b + 1;
        bar_wait();
        if (t + 1 < nt) publish(next, s);
        if (t + 2 < nt) fetch(s, t + 2);
        bar_signal();
        compute(b, t);
        b = next;
    }
    bar_wait();

#pragma unroll
    for (int f = 0; f < NQF; ++f) {
        const int q = q0 + f * 16 + col;
        const float total = l[f] + other_half(l[f]);
        if (q >= N) continue;
        const float inv = 1.f / total;
        uint16_t* row = in.out + ((size_t)q * in.h + h) * HD + half * 8;
        const float* scale = in.sv + (size_t)h * HD + half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const v8f s8 = *(const v8f*)(scale + i * 16);
            uint32_t r[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) r[e] = bf16_bits(o[f][i][2 * e] * inv * s8[2 * e]) | bf16_bits(o[f][i][2 * e + 1] * inv * s8[2 * e + 1]) << 16;
            *(v4i*)(row + i * 16) = v4i{(int)r[0], (int)r[1], (int)r[2], (int)r[3]};
        }
    }
}

template <bool BF16>
__global__ __launch_bounds__(NT) void fp8_attn_kernel(Input in) {
    __shared__ __attribute__((aligned(16))) Tile<BF16> lds[NB];
    const int h = blockIdx.y;
    if ((__builtin_amdgcn_readfirstlane(in.wide[h]) != 0) != BF16) return;
    for (int i = 0; i < BATCHES<BF16>; ++i) {
        const int first = (blockIdx.x * BATCHES<BF16> + i) * QUERIES<BF16>;
        if (first >= in.n) return;
        if (i > 0) __syncthreads();  // the slowest wave may still read the last tile
        attend<BF16>(in, lds, h, first);
    }
}
