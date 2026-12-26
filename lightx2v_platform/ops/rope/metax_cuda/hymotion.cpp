// HYMotion C500. One 64-lane wave holds the 64 channels of one Q/K head.
// Q and K reuse both coefficients. Preserve the FP32 multiply/add boundary.
#include <mc_runtime.h>
#include <mc_common.h>
using halfword=unsigned short;
__device__ inline float expand_bf(halfword a){
    union { unsigned u; float f; } x;
    x.u=unsigned(a)<<16;
    return x.f;
}
__device__ inline halfword to_bf(float a){
    union {unsigned u;float f;} x;
    x.f=a;
    if((x.u&0x7fffffff)>0x7f800000)return 0x7fc0;
    return (x.u+0x7fff+((x.u>>16)&1u))>>16;
}
__global__ void rotate_heads(const halfword *q,const halfword *k,const float *c,const float *s,
                            halfword *qo,halfword *ko,int n) {
    const int i=blockIdx.x*256+threadIdx.x;
    int d=i%64, pos=((i/1280)%n)*64+d;
    float a=expand_bf(q[i]),b=expand_bf(k[i]),cos=c[pos],sin=(d&1)?s[pos]:-s[pos];
    float ap=__shfl_xor_sync(~0ULL,a,1,64),bp=__shfl_xor_sync(~0ULL,b,1,64);
    qo[i]=to_bf(a*cos+ap*sin);
    ko[i]=to_bf(b*cos+bp*sin);
}
extern "C" int hy_rotate(const halfword *q,const halfword *k,const float *c,const float *s,
                         halfword *oq,halfword *ok,int b,int n,mcStream_t stream){
    if(n<1||n>5000||b<1||b>32)return -1;
    rotate_heads<<<b*n*5,256,0,stream>>>(q,k,c,s,oq,ok,n);
    return int(mcGetLastError());
}
