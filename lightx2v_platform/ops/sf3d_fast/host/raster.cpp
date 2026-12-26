// Include upstream BVH construction and exact barycentric arithmetic, with its enclosing namespace.
#include <queue>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include "bvh_build.inc"
} // texture_baker_cpp
using namespace texture_baker_cpp;

// Each thread owns complete rows. Visit original BVH leaves in left-first order.
// A pixel is assigned to the first triangle that covers it, exactly as in BVH::intersect.
static void paint(const BVH& tree,int id,int x0,int x1,int y0,int y1,tb_float4* out) {
    const auto& node=tree.nodes[id];
    if(id!=tree.root){
        const auto& box=node.bbox;
        if(!(box.min.x<=box.max.x&&box.min.y<=box.max.y))return;
        auto unit=[](float x){return std::max(-1.f,std::min(2.f,x));};
        x0=std::max(x0,(int)std::ceil(unit(box.min.x)*1024.0));
        x1=std::min(x1,1+(int)std::floor(unit(box.max.x)*1024.0));
        y0=std::max(y0,1024-(int)std::floor(unit(box.max.y)*1024.0));
        y1=std::min(y1,1025-(int)std::ceil(unit(box.min.y)*1024.0));
        if(x0>=x1||y0>=y1)return;
    }
    if(!node.is_leaf()){
        paint(tree,node.left,x0,x1,y0,y1,out);
        paint(tree,node.right,x0,x1,y0,y1,out);
        return;
    }
    for(int i=node.start;i<node.end;++i){
        const auto &tri=tree.triangles[tree.triangle_indices[i]];
        for(int y=y0;y<y1;++y){
            auto row=out+y*1024;
            for(int x=x0;x<x1;++x){
                if(row[x].w>=0)continue;
                float u,v,w;
                if(barycentric_coordinates({x/1024.f,1.f-y/1024.f},tri.v0,tri.v1,tri.v2,u,v,w)){
                    row[x]={u,v,w,(float)tri.index};
                }
            }
        }
    }
}
extern "C" int sf_raster(const tb_float2* uv,const tb_int3* idx,tb_float4* out,int faces,int points) {
    if(faces<=0||points<=0)return 1;
    for(int i=0;i<faces;++i)for(int j=0;j<3;++j)if(idx[i].data[j]<0||idx[i].data[j]>=points)return 2;
    BVH tree;
    tree.build(uv,idx,faces);
    #pragma omp parallel for schedule(dynamic,1) num_threads(4)
    for(int row=0;row<1024;row+=32){
        std::fill(out+row*1024,out+(row+32)*1024,tb_float4{0.f,0.f,0.f,-1.f});
        paint(tree,tree.root,0,1024,row,row+32,out);
    }
    return 0;
}
