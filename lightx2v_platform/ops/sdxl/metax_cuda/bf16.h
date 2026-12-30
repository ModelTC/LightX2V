#pragma once

#include <mc_runtime.h>
#include <mc_common.h>

using BF16 = unsigned short;

__device__ inline float expand(BF16 value) {
    union { unsigned bits; float number; } data;
    data.bits = unsigned(value) << 16;
    return data.number;
}

__device__ inline BF16 round_bf16(float value) {
    union { unsigned bits; float number; } data;
    data.number = value;
    if ((data.bits & 0x7fffffff) > 0x7f800000) {
        return 0x7fc0;
    }
    // Round to nearest, ties to even.
    return (data.bits + 0x7fff + ((data.bits >> 16) & 1)) >> 16;
}
