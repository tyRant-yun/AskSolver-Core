// Decode in public-tree order using physical masks, independently of the CUDA offset maps.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
extern "C" __declspec(dllexport)
int decode(int n,int cut,int size,const unsigned* meta,const uint64_t* dead,
           const uint64_t* bb,const uint64_t* sb,const float* lut,
           const float* raw,float* dst,const float* ref,double* stats,uint64_t* hist){
    int pos=0;
    const auto* half=reinterpret_cast<const uint16_t*>(raw);
    for(int pass=1;pass>=0;pass--){
        for(int node=0;node<n;node++){
            auto p=meta+5*node;
            int s=p[0],ord=p[2],k=p[3],offset=p[4],width=s?451:671;
            if((ord!=0)!=pass) continue;
            auto hand=s?sb:bb;
            int pitch=0;
            for(int i=0;i<width;i++) pitch+=!(hand[i]&dead[ord]);
            if(pos+k*pitch>size)return 1;
            int j=0;
            for(int i=0;i<width;i++)if(!(hand[i]&dead[ord])){
                double a=0,b=0;
                for(int act=0;act<k;act++){
                    int z=pos+act*pitch+j;
                    float x=z<cut?lut[half[z]]:raw[z-cut/2];
                    if(!isfinite(x)||x<0)return 2;
                    dst[offset+act*width+i]=x;
                    if(ref && pass){a+=x;b+=ref[z];}
                }
                if(ref && pass)for(int act=0;act<k;act++){
                    double x=a?dst[offset+act*width+i]/a:1./k;
                    double y=b?ref[pos+act*pitch+j]/b:1./k;
                    double delta=abs(x-y);
                    int group=y==0?0:y<.001?1:y<.01?2:3;
                    auto r=stats+group*6;
                    r[0]++;r[1]+=delta;r[2]=max(r[2],delta);
                    r[3]+=x==0 && y>0;r[4]+=delta>.001;r[5]+=delta>.01;
                    hist[10001*group+min(10000,int(delta*1e6))]++;
                }
                j++;
            }
            pos+=pitch*k;
        }
        if(pass && cut && pos!=cut)return 3;
    }
    return pos==size?0:4;
}
