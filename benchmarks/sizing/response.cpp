// Independent FP64 evaluation of a compact turn bank, with a menu axis for
// the responding player's best response. No CUDA maps, update or reduction code.
// Board conditioning and the showdown sweeps follow compact_menu/judge.cpp.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
using std::vector;
using Vec = vector<double>;
using Mask = std::uint64_t;
struct Node { int kind, actor, board, pay2, edge, n; };
struct Edge { int child, legal; };
static_assert(sizeof(Node)==24 && sizeof(Edge)==8);
struct Hand { int i, compact, a, b; unsigned rank; };
struct Board { vector<Hand> live[2]; };
struct Mass {
    double sum = 0, card[52]{};
    void add(const Hand& x, double w) {
        sum += w; card[x.a] += w; card[x.b] += w;
    }
    double excluding(const Hand& x) const { return sum-card[x.a]-card[x.b]; }
};
void require(bool ok) {
    if (!ok) throw std::runtime_error("bank invariant");
}

struct Eval {
    int size[2], t, r, hero;
    const Node *nodes;
    const Edge *edges;
    const float *policy;
    Board boards[49];
    vector<int> offsets, same[2];
    // One scalar per street option (T, then R) on each pass. Each records the
    // reach-weighted single-decision cost with all descendants left unchanged.
    double* opportunity;
    bool direct;

    void prepare(const Mask *const hands[], const unsigned *const rank[], const Mask *dead,
                 const int *pairs, int count, int length) {
        for (int s=0;s<2;s++) {
            auto end=hands[1-s]+size[1-s];
            for (int i=0;i<size[s];i++) {
                auto p=std::find(hands[1-s],end,hands[s][i]);
                same[s].push_back(p==end ? -1 : int(p-hands[1-s]));
            }
            for (int c=0;c<=48;c++) {
                auto& live=boards[c].live[s];
                for (int i=0;i<size[s];i++) {
                    Mask m=hands[s][i];
                    if (m & dead[c]) continue;
                    unsigned score=c==0 ? 0 : rank[s][pairs[c-1]*size[s]+i];
                    live.push_back({i, int(live.size()), std::countr_zero(m),
                                    63-std::countl_zero(m), score});
                }
                if (c) std::sort(live.begin(),live.end(),[](const Hand& a, const Hand& b) {
                    return a.rank < b.rank;
                });
            }
        }
        offsets.resize(count);
        int64_t total=0;
        for (bool river: {true, false}) for (int i=0;i<count;i++) {
            const auto& n=nodes[i];
            require(n.board>=0 && n.board<=48);
            if (n.kind!=0 || bool(n.board)!=river) continue;
            require(n.n>0 && n.actor>=0 && n.actor<2);
            offsets[i]=int(total);
            total+=n.n*boards[n.board].live[n.actor].size();
            require(total<=length);
        }
        require(total==length);
    }

    // A terminal has a single vector shared by EV and every legal menu.
    Vec terminal(const Node& n, const double *opp) const {
        Vec result(size[hero]);
        const auto& board=boards[n.board];
        const auto& me=board.live[hero];
        const auto& them=board.live[1-hero];
        bool fold=n.kind==-1;
        double scale=(fold && n.actor==hero ? -0.5 : 0.5)*n.pay2;
        if (direct) {
            for (auto a:me) for (auto b:them)
                if (a.a!=b.a && a.a!=b.b && a.b!=b.a && a.b!=b.b)
                    result[a.i]+=scale*opp[b.i]*(fold?1:(a.rank>b.rank)-(a.rank<b.rank));
        } else if (fold) {
            Mass m;
            for (auto b:them) m.add(b,opp[b.i]);
            for (auto a:me) {
                int j=same[hero][a.i];
                result[a.i]=scale*(m.excluding(a)+(j<0 ? 0 : opp[j]));
            }
        } else {
            // Strict lower and upper ranks exclude ties and identical combos.
            Mass below, above;
            auto lo=them.begin();
            for (auto a:me) {
                while (lo!=them.end() && lo->rank<a.rank) {
                    below.add(*lo,opp[lo->i]); ++lo;
                }
                result[a.i]=scale*below.excluding(a);
            }
            auto hi=them.rbegin();
            for (auto a=me.rbegin();a!=me.rend();++a) {
                while (hi!=them.rend() && hi->rank>a->rank) {
                    above.add(*hi,opp[hi->i]); ++hi;
                }
                result[a->i]-=scale*above.excluding(*a);
            }
        }
        return result;
    }

    Vec visit(int id, const double *own, const double *opp) const {
        const Node& n=nodes[id];
        const int h=size[hero];
        if (n.kind==-1 || n.kind==-2) return terminal(n,opp);
        if (n.kind==-3) {
            require(!n.board && n.n==48);
            // Only river menus remain after this public chance node. The
            // turn menu must not be selected independently on each river.
            Vec out(h*(1+r));
            for (int k=0;k<n.n;k++) {
                Vec x=visit(edges[n.edge+k].child,own,opp);
                if (int(x.size())==h) {
                    for (int i=0;i<h;i++) out[i]+=x[i];
                } else {
                    require(x.size()==out.size());
                    for (size_t i=0;i<x.size();i++) out[i]+=x[i];
                }
            }
            // Full all-in runouts have identical EV and BR on all 48 cards.
            if (nodes[edges[n.edge].child].kind==-2)
                for (int j=1;j<=r;j++) std::copy_n(out.data(),h,out.data()+j*h);
            for (double& x:out) x/=44.;
            return out;
        }

        const int choices=n.board ? r : t;
        const int later=n.board ? 1 : r;
        const int columns=choices*later;
        const bool mine=n.actor==hero;
        const int width=size[n.actor];
        const auto& active=boards[n.board].live[n.actor];
        const auto *raw=policy+offsets[id];
        const int pitch=int(active.size());
        Vec inv(width), child(width), prob(width);
        for (const Hand& a:active) {
            double sum=0;
            for (int k=0;k<n.n;k++) {
                float z=raw[k*pitch+a.compact];
                require(z>=0 && std::isfinite(z));
                sum+=z;
            }
            inv[a.i]=sum ? 1/sum : 0;
        }
        Vec out(h*(1+columns));
        if (mine) std::fill(out.begin()+h,out.end(),-1e100);
        const bool diag=mine && choices>1;
        Vec best(diag ? h*choices : 0,-1e100);
        for (int k=0;k<n.n;k++) {
            Edge edge=edges[n.edge+k];
            for (const Hand& a:active) {
                int i=a.i;
                prob[i]=inv[i] ? raw[k*pitch+a.compact]*inv[i] : 1./n.n;
                child[i]=(mine?own[i]:opp[i])*prob[i];
            }
            auto x=visit(edge.child,mine?child.data():own,mine?opp:child.data());
            if (mine) {
                for (int i=0;i<h;i++) out[i]+=prob[i]*x[i];
            } else {
                for (int i=0;i<h;i++) out[i]+=x[i];
            }
            int nc=int(x.size())/h-1;
            require(nc==columns || nc==later || nc==0);
            for (int j=0;j<choices;j++) {
                if (mine && !(edge.legal & (1<<j))) continue;
                if (diag) {
                    auto q=best.data()+j*h;
                    for (int i=0;i<h;i++) q[i]=std::max(q[i],x[i]);
                }
                for (int u=0;u<later;u++) {
                    int col=j*later+u;
                    auto dst=out.data()+(col+1)*h;
                    const auto src=x.data()+(nc ? 1+col%nc : 0)*h;
                    if (mine) {
                        for (int i=0;i<h;i++) dst[i]=std::max(dst[i],src[i]);
                    } else {
                        for (int i=0;i<h;i++) dst[i]+=src[i];
                    }
                }
            }
        }
        if (diag) {
            // Full option is last. Hero's reach is used here only for the
            // descriptive loss, never inside a best response.
            for (int j=0;j<choices-1;j++) {
                double cost=0;
                for (int i=0;i<h;i++)
                    cost+=own[i]*(best[(choices-1)*h+i]-best[j*h+i]);
                opportunity[(n.board ? t : 0)+j]+=cost/(n.board ? 44. : 1.);
            }
        }
        return out;
    }
};
} // namespace

extern "C" __declspec(dllexport) int bank(
    int a,int b,int turn,int river,int node_count,int n,int front,int direct,
    const Node* nodes,const Edge* edges,const int* starts,const Mask* h0,const Mask* h1,
    const Mask *dead,const unsigned* r0,const unsigned* r1,const int* pair,
    const float* policy,const double* w0,const double* w1,
    double *out0,double *out1,double *stats) {
    try {
        Eval e{};
        e.size[0]=a; e.size[1]=b; e.t=turn; e.r=river;
        e.nodes=nodes; e.edges=edges; e.policy=policy; e.direct=direct;
        const Mask* hands[]={h0,h1};
        const unsigned* ranks[]={r0,r1};
        const double* w[]={w0,w1};
        double* out[]={out0,out1};
        e.prepare(hands,ranks,dead,pair,node_count,n);
        for (int s=0;s<2;s++) {
            e.hero=s;
            e.opportunity=stats+s*(turn+river);
            int width=e.size[s], stride=width*(1+turn*river);
            for (int j=0;j<front;j++) {
                auto x=e.visit(starts[j],w[s]+j*width,w[1-s]+j*e.size[1-s]);
                auto dst=out[s]+j*stride;
                if (int(x.size())==stride) std::copy(x.begin(),x.end(),dst);
                else {
                    require(int(x.size())==width*(1+river));
                    // All-in already on the flop, no turn decision.
                    std::copy_n(x.data(),width,dst);
                    for (int z=0;z<turn;z++)
                        std::copy_n(x.data()+width,river*width,dst+(1+z*river)*width);
                }
            }
        }
        return 0;
    } catch (...) {
        return 1;
    }
}
