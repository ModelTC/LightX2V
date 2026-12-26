// SDXL C500. Residual BF16 rounding + FP32 LayerNorm + BF16 output.
// One group of four converts in registers; use 3 or 5 waves per feature row.
// Welford merge order chosen to mirror the FP32 framework reduction.
#include <mc_runtime.h>
#include <mc_common.h>
using bf = unsigned short;
struct alignas(8) B4 {bf e[4];};
struct alignas(16) F4 {float e[4];};
struct Stats {float avg,ss,n;};
__device__ inline float fp(bf v) {
    union {float f;unsigned u;} a;
    a.u=unsigned(v)<<16;
    return a.f;
}
__device__ inline bf rn(float v) {
    union {float f;unsigned u;} a;
    a.f=v;
    if ((a.u&0x7fffffff)>0x7f800000)return 0x7fc0;
    return (a.u+0x7fff+((a.u>>16)&1))>>16;
}
__device__ inline Stats reduce_pair(Stats a, Stats b) {
    float n=a.n+b.n, inv=n?1.f/n:0.f;
    float d=a.avg-b.avg;
    float l=a.n*inv, r=b.n*inv;
    return {r*b.avg+l*a.avg, b.ss+a.ss+(d*d*b.n)*l, n};
}
template<int D>
__global__ void resln(const B4* x,const B4* delta,const F4* weight,const F4* bias,
                      B4* residual,B4* norm,float eps) {
    constexpr int waves=(D+255)/256;
    const int col=threadIdx.x, row=blockIdx.x, idx=row*(D/4)+col;
    const bool active=col<D/4;
    Stats s={0,0,0};
    float v[4];
    if(active){
        B4 a=x[idx],b=delta[idx],z;
        #pragma unroll
        for(int j=0;j<4;++j) {
            z.e[j]=rn(fp(a.e[j])+fp(b.e[j]));
            v[j]=fp(z.e[j]);
            float offset=v[j]-s.avg;
            s.n+=1.f;
            s.avg+=offset*(1.f/s.n);
            s.ss+=offset*(v[j]-s.avg);
        }
        residual[idx]=z;
    }
    #pragma unroll
    for(int k=32;k;k>>=1) {
        Stats r={__shfl_down_sync(~0ULL,s.avg,k,64),__shfl_down_sync(~0ULL,s.ss,k,64),__shfl_down_sync(~0ULL,s.n,k,64)};
        s=reduce_pair(s,r);
    }
    __shared__ Stats scratch[8];
    if (col>=waves && col<8) scratch[col]={0,0,0};
    if(col%64==0)scratch[col/64]=s;
    __syncthreads();
    if(col==0){
        for(int h=4;h;h/=2)
            for(int i=0;i<h;++i)scratch[i]=reduce_pair(scratch[i],scratch[i+h]);
        Stats top=scratch[0];
        float rstd=rsqrtf(fmaf(top.ss,1.f/D,eps));
        scratch[0]={top.avg,rstd,top.ss};

    }
    __syncthreads();
    if(active) {
        F4 w=weight[col],bias4=bias[col];
        B4 y;
        #pragma unroll
        for(int j=0;j<4;++j) y.e[j]=rn(w.e[j]*((v[j]-scratch[0].avg)*scratch[0].ss)+bias4.e[j]);
        norm[idx]=y;
    }
}
extern "C" int addnorm(const B4*x,const B4*b,const F4*w,const F4*c,
                       B4*z,B4*y,int rows,int d,mcStream_t stream) {
    if (d==1280 && rows==2048)
        resln<1280><<<rows,320,0,stream>>>(x,b,w,c,z,y,1e-5f);
    else if (d==640 && rows==8192)
        resln<640><<<rows,192,0,stream>>>(x,b,w,c,z,y,1e-5f);
    else return -1;
    return int(mcGetLastError());
}
