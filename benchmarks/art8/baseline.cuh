template<unsigned N>
__device__ void raked(float *dst, const float *wt, const unsigned *idx, const unsigned *segs,
 const unsigned *query, unsigned h, unsigned v, Row row, double *sums, const unsigned *hero){
 double win[N],loss[N],mass[N];
 scan<false,false>(win,sums,wt,idx,segs,query,h);
 #pragma unroll
 for(unsigned i=0;i<N;++i){
   unsigned hand=threadIdx.x+64*i;
   if(hand<h){
     const unsigned *f=hero+3*hand;
     unsigned a=2+2*f[0],b=2+2*f[1];
     double total=sums[segs[0]+segs[1]];
     total-=sums[segs[a]+segs[a+1]];
     total-=sums[segs[b]+segs[b+1]];
     if(f[2]<v)total+=wt[f[2]];
     mass[i]=query[6*hand+1] ? fmax(0.0,total) : 0;
   }
 }
 __syncthreads();
 scan<true,false>(loss,sums,wt,idx,segs,query,h);
 #pragma unroll
 for(unsigned i=0;i<N;++i){
  unsigned hand=threadIdx.x+64*i;
  if(hand<h)dst[hand]=(float)((win[i]-loss[i])*row.pay-mass[i]*row.half_fee);
 }
}
extern "C" __global__ void showdown(float *dst,const float *reach,const unsigned *idx,const unsigned *segs,
 const unsigned *query,unsigned h,unsigned v,const Row *rows,const unsigned *hero){
 __shared__ double sums[capacity];
 __shared__ float wt[cached_width];
 Row row=rows[blockIdx.y];
 idx+=row.board*(3*v+53);
 segs+=row.board*106;
 query+=row.board*h*6;
 dst+=row.slot*h;
 for(unsigned i=threadIdx.x;i<v;i+=64)wt[i]=reach[row.slot*v+i];
 __syncthreads();
 if(h<=192)raked<3>(dst,wt,idx,segs,query,h,v,row,sums,hero);
 else if(h<=320)raked<5>(dst,wt,idx,segs,query,h,v,row,sums,hero);
 else raked<13>(dst,wt,idx,segs,query,h,v,row,sums,hero);
}
