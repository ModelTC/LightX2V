// Specialized C500 atlas padding. Input is continuous CHW FP32, 1024^2, mask bool.
// Four 64-lane waves per block. Each row of the launch is one contiguous wave.
#include <mc_runtime.h>
#include <mc_common.h>
using U=unsigned char;
constexpr int W=1024, N=W*W;

template<bool Exchange> __device__ inline float line(float acc,const float* p,int l) {
    float x=p[0],a,b;
    if(Exchange){
        a=__shfl_up_sync(~0ULL,x,1,64);
        b=__shfl_down_sync(~0ULL,x,1,64);
        if(l==0) a=p[-1];
        if(l==63) b=p[1];
    }else{a=p[-1];b=p[1];}
    return ((acc+a)+x)+b;
}

template<bool Exchange> __global__ void patch(const float *src,const U *mask,float *avg,U *next) {
    int x=blockIdx.x*64+threadIdx.x,y=blockIdx.y*4+threadIdx.y,p=y*W+x;
    int hits=0;
    #pragma unroll
    for(int j=-1;j<=1;j++){
        #pragma unroll
        for(int i=-1;i<=1;i++)
            if(unsigned(x+i)<W && unsigned(y+j)<W) hits+=mask[p+j*W+i];
    }
    next[p]=hits>0;
    // Unfold has no padding. It has (W-2)^2 centers.
    // All lanes take part in shuffles for the interior rows; outer columns
    // can safely read the preceding or following row except at the corners.
    if(!y || y==W-1) return;
    int center=(!x || x==W-1) ? (p+(!x?1:-1)) : p;
    if(Exchange) center=p;
    #pragma unroll
    for(int c=0;c<3;c++){
        const float *q=src+center+c*N;
        float t=0;
        if(Exchange && (blockIdx.x==0 || blockIdx.x==15)){
            if(x && x!=W-1){
                t=line<false>(0,q-W,0);t=line<false>(t,q,0);t=line<false>(t,q+W,0);
            }
        }else{
            t=line<Exchange>(0,q-W,threadIdx.x);
            t=line<Exchange>(t,q,threadIdx.x);
            t=line<Exchange>(t,q+W,threadIdx.x);
        }
        if(x && x!=W-1) avg[p+c*N]=t/float(hits?hits:1);
    }
}
__global__ void scatter(const float* src,const U* mask,const float* avg,const U* next,float* dst){
    int x=blockIdx.x*64+threadIdx.x,y=blockIdx.y*4+threadIdx.y,p=y*W+x;
    if(mask[p] || !next[p]){
        #pragma unroll
        for(int c=0;c<3;c++) dst[p+c*N]=src[p+c*N];
        return;
    }
    int count=0;
    float a=0,b=0,c=0;
    // Fold visits contributing centers in ascending raster order.
    #pragma unroll
    for(int j=-1;j<=1;j++){
        #pragma unroll
        for(int i=-1;i<=1;i++){
            int h=p+j*W+i;
            if(unsigned(x+i)<W && unsigned(y+j)<W) count+=next[h];
            if(unsigned(x+i-1)<W-2 && unsigned(y+j-1)<W-2){
                a+=avg[h];b+=avg[h+N];c+=avg[h+2*N];
            }
        }
    }
    dst[p]=a/count;dst[p+N]=b/count;dst[p+2*N]=c/count;
}
__global__ void pack(const float* rgb,const float* noise,U* out,bool bump){
    int p=blockIdx.x*256+threadIdx.x;
    float d=noise[p];
    if(bump && !(rgb[p]==0.5f && rgb[p+N]==0.5f && rgb[p+2*N]==1.f))d=0;
    #pragma unroll
    for(int c=0;c<3;c++){
        float v=rgb[p+c*N]*256.f+d;
        out[p*3+c]=(U)(v<0?0:(v>=255?255:(int)v));
    }
}
extern "C" int atlas(const float* src,const U* mask,float* avg,float* a,float* b,U* m,U* n,int steps,int exchange,mcStream_t st){
    dim3 grid(16,256),block(64,4);
    for(int k=0;k<steps;k++){
        U *next=(k&1)?n:m;
        float *dst=(k&1)?b:a;
        if(exchange) patch<true><<<grid,block,0,st>>>(src,mask,avg,next);
        else patch<false><<<grid,block,0,st>>>(src,mask,avg,next);
        scatter<<<grid,block,0,st>>>(src,mask,avg,next,dst);
        src=dst;mask=next;
    }
    return int(mcGetLastError());
}
extern "C" int quant(const float* rgb,const float* noise,U* out,int bump,mcStream_t st){
    pack<<<4096,256,0,st>>>(rgb,noise,out,bump);
    return int(mcGetLastError());
}
