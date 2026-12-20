// Optional, read-only joint reach audit. Reuse the authenticated bank layout and
// card collision rules from the FP64 response evaluator, without changing its DLL.
#include "response.cpp"

namespace {
struct Flow : Eval {
    double *mass;

    double walk(int id, const double* left, const double* right) const {
        const Node& n = nodes[id];
        if (n.kind == -1 || n.kind == -2) {
            const Board& board = boards[n.board];
            Mass m;
            for (const Hand& x:board.live[1]) m.add(x, right[x.i]);
            double total=0;
            for (const Hand& x:board.live[0]) {
                int i=same[0][x.i];
                auto opp=m.excluding(x) + (i<0 ? 0 : right[i]);
                total+=left[x.i]*std::max(0.,opp);
            }
            return total;
        }
        if (n.kind == -3) {
            require(!n.board && n.n==48);
            double value=0;
            for (int k=0;k<n.n;k++) value+=walk(edges[n.edge+k].child,left,right);
            return value/44.;
        }
        require(!n.kind && (n.actor==0 || n.actor==1));
        auto& live=boards[n.board].live[n.actor];
        int pitch=int(live.size());
        const float* raw=policy + offsets[id];
        const double* input=n.actor ? right : left;
        Vec scale(pitch), weights(size[n.actor]);
        for (auto& x:live) {
            double sum=0;
            for (int k=0;k<n.n;k++) {
                double z=raw[k*pitch+x.compact];
                require(z>=0 && std::isfinite(z));
                sum+=z;
            }
            scale[x.compact]=sum>0 ? input[x.i]/sum : -1;
        }
        double total=0;
        for (int k=0;k<n.n;k++) {
            for (auto& x:live) {
                auto p=scale[x.compact];
                weights[x.i]=p<0 ? input[x.i]/n.n : p*raw[k*pitch+x.compact];
            }
            double child=walk(edges[n.edge+k].child,n.actor ? left : weights.data(),
                              n.actor ? weights.data() : right);
            mass[n.edge+k]=child/(n.board ? 44. : 1.);
            total+=child;
        }
        return total;
    }
};
}

extern "C" __declspec(dllexport) int flow(
    int a,int b,int count,int length,int front,
    const Node* nodes,const Edge* edges,const int* starts,const Mask* h0,const Mask* h1,
    const Mask *dead,const unsigned* r0,const unsigned* r1,const int* pair,
    const float* policy,const double* w0,const double* w1,
    double *mass,double *totals) {
    try {
        Flow e{};
        e.size[0]=a; e.size[1]=b; e.nodes=nodes; e.edges=edges;
        e.policy=policy; e.mass=mass;
        const Mask* hands[]={h0,h1};
        const unsigned* ranks[]={r0,r1};
        e.prepare(hands,ranks,dead,pair,count,length);
        for (int j=0;j<front;j++)
            totals[j]=e.walk(starts[j],w0+j*a,w1+j*b);
        return 0;
    } catch (...) { return 1; }
}
