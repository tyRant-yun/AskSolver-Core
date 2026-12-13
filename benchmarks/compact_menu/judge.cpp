// FP64 traversal independent of CUDA descriptors, terminal gathers, updates and BR kernels.
// Raw values exclude hero reach. Each call handles all continuations for a single turn.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;
using Mask=uint64_t;
using Vec=vector<double>;
struct Hand { int index, a, b; uint32_t rank; };
struct Mass {
    double all=0;
    double card[52]={};
    void add(Hand x,double w){all+=w;card[x.a]+=w;card[x.b]+=w;}
    double legal(Hand h) const {return all-card[h.a]-card[h.b];}
};
struct Score {
    Vec ev, br;
    explicit Score(int h):ev(h),br(h){}
};
struct Board {
    vector<Hand> me,they;
};
static vector<Hand> live(const Mask *m,int n,Mask dead,const uint32_t *r) {
    vector<Hand> data;
    for(int i=0;i<n;i++) if(!(m[i]&dead))
        data.push_back({i,countr_zero(m[i]),63-countl_zero(m[i]),r?r[i]:0});
    sort(data.begin(),data.end(),[](Hand x,Hand y){return x.rank<y.rank;});
    return data;
}
struct Oracle {
    int h,v,seat;
    const int *nodes,*children;
    const float *avg;
    vector<Board> boards;
    vector<int> same;
    bool direct;
    bool ok=true;
    Score visit(int id,const Vec &reach) {
        auto r=nodes+id*6;
        int seatOrKind=r[0],base=r[1],k=r[2],card=r[3],pay=r[4],pos=r[5];
        Score out(h);
        if(seatOrKind<0 && seatOrKind!=-3){
            const auto &q=boards[card+1];
            bool fold=seatOrKind==-1;
            double scale=fold && base==seat ? -pay:pay;
            if(direct){
                for(auto a:q.me) for(auto b:q.they)
                    if(a.a!=b.a && a.a!=b.b && a.b!=b.a && a.b!=b.b)
                        out.ev[a.index]+=scale*reach[b.index]*(fold?1:(a.rank>b.rank)-(a.rank<b.rank));
            }else if(fold){
                Mass all;
                for(auto b:q.they) all.add(b,reach[b.index]);
                for(auto a:q.me){
                    int j=same[a.index];
                    out.ev[a.index]=scale*(all.legal(a)+(j>=0?reach[j]:0));
                }
            }else{
                // Strict comparisons in each direction exclude ties and identical hands.
                Mass below,above;
                auto it=q.they.begin();
                for(auto a:q.me){
                    while(it!=q.they.end() && it->rank<a.rank){below.add(*it,reach[it->index]);++it;}
                    out.ev[a.index]=scale*below.legal(a);
                }
                auto jt=q.they.rbegin();
                for(auto p=q.me.rbegin();p!=q.me.rend();++p){
                    while(jt!=q.they.rend() && jt->rank>p->rank){above.add(*jt,reach[jt->index]);++jt;}
                    out.ev[p->index]-=scale*above.legal(*p);
                }
            }
            out.br=out.ev;return out;
        }
        bool chance=seatOrKind==-3, own=seatOrKind==seat;
        if(own)fill(out.br.begin(),out.br.end(),-1e100);
        int width=own?h:v;
        Vec inv(width),child(v);
        if(!chance)for(int i=0;i<width;i++){
            double z=0;
            for(int j=0;j<k;j++){
                float x=avg[base+j*width+i];
                ok=ok && isfinite(x) && x>=0;z+=x;
            }
            inv[i]=z?1/z:0;
        }
        for(int j=0;j<k;j++){
            auto prob=[&](int i){return inv[i]?inv[i]*avg[base+j*width+i]:1./k;};
            if(!chance && !own) for(int i=0;i<v;i++)child[i]=reach[i]*prob(i);
            Score x=visit(children[pos+j],(chance||own)?reach:child);
            for(int i=0;i<h;i++){
                out.ev[i]+=own?prob(i)*x.ev[i]:x.ev[i];
                out.br[i]=own?max(out.br[i],x.br[i]):out.br[i]+x.br[i];
            }
        }
        if(chance)for(int i=0;i<h;i++){out.ev[i]/=44;out.br[i]/=44;}
        return out;
    }
};
extern "C" __declspec(dllexport)
int audit(int h,int v,int seat,int n,int count,int direct,const Mask* hero,const Mask* villain,
          const Mask* dead,const uint32_t* hr,const uint32_t* vr,const int* rankid,
          const int* nodes,const int* children,const float* avg,const int* roots,
          const double* weights,double* ev,double* br) {
    Oracle o{};
    o.h=h;o.v=v;o.seat=seat;o.nodes=nodes;o.children=children;o.avg=avg;o.direct=direct;
    for(int i=0;i<h;i++) {
        auto it=find(villain,villain+v,hero[i]);
        o.same.push_back(it==villain+v?-1:int(it-villain));
    }
    for(int i=0;i<=n;i++){
        int k=i?rankid[i-1]:0;
        o.boards.push_back({live(hero,h,dead[i],i?hr+k*h:nullptr),
                            live(villain,v,dead[i],i?vr+k*v:nullptr)});
    }
    for(int j=0;j<count;j++){
        Score x=o.visit(roots[j],Vec(weights+j*v,weights+(j+1)*v));
        copy(x.ev.begin(),x.ev.end(),ev+j*h);
        copy(x.br.begin(),x.br.end(),br+j*h);
    }
    return o.ok?0:1;
}
