// Independent seven-card hand ranking and policy storage validation.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
using Mask = uint64_t;

// Order-preserving 7-card score. Rank masks compare lexicographically
// after selecting the kickers. Category occupies bits 26 and above.
static unsigned top(unsigned mask, int n) {
    while (popcount(mask) > n) mask &= mask - 1;
    return mask;
}

static unsigned straight(unsigned m) {
    unsigned s = m & (m >> 1) & (m >> 2) & (m >> 3) & (m >> 4);
    return s ? 1 + bit_width(s) : ((m & 0x100f) == 0x100f);
}

extern "C" __declspec(dllexport) unsigned strength(Mask cards) {
    unsigned suits[4]{}, singles=0, pairs=0, triples=0, quads=0;
    for (; cards; cards &= cards-1) {
        int c = countr_zero(cards);
        unsigned bit = 1u << (c/4);
        suits[c%4] |= bit;
        quads |= triples & bit;
        triples |= pairs & bit;
        pairs |= singles & bit;
        singles |= bit;
    }
    unsigned flush = 0;
    for (auto m : suits) if (popcount(m) >= 5) flush = m;
    constexpr unsigned unit = 1u << 26;
    if (unsigned s = straight(flush)) return 8*unit + s;
    if (quads) return 7*unit + (quads<<13) + top(singles ^ quads,1);
    unsigned t = top(triples,1);
    if (t && (pairs ^ t)) return 6*unit + (t<<13) + top(pairs ^ t,1);
    if (flush) return 5*unit + top(flush,5);
    if (unsigned s = straight(singles)) return 4*unit + s;
    if (t) return 3*unit + (t<<13) + top(singles ^ t,2);
    if (popcount(pairs) >= 2) {
        unsigned p = top(pairs,2);
        return 2*unit + (p<<13) + top(singles ^ p,1);
    }
    if (pairs) return unit + (pairs<<13) + top(singles ^ pairs,3);
    return top(singles,5);
}

// Each board has a strength-sorted global list and 52 blocker lists.
// Prefix/suffix lookup excludes ties. The leading zero in each segment
// is the sentinel for either empty sum (tile.ptx).
extern "C" __declspec(dllexport)
void tables(int h,int v,const Mask *hero,const Mask *villain,const Mask *boards,
            unsigned *hr,unsigned *vr,unsigned *index,unsigned *segments,unsigned *query) {
    for (int k=0;k<1176;k++,hr+=h,vr+=v,index+=3*v+53,segments+=106,query+=6*h) {
        Mask dead = boards[k];
        vector<int> order;
        for (int i=0;i<h;i++) if (!(hero[i]&dead)) hr[i]=strength(dead|hero[i]);
        for (int i=0;i<v;i++) if (!(villain[i]&dead)) {
            vr[i]=strength(dead|villain[i]);
            order.push_back(i);
        }
        stable_sort(order.begin(),order.end(),[&](int i,int j){return vr[i]<vr[j];});
        array<vector<int>,53> lists;
        for (int i: order) {
            lists[0].push_back(i);
            lists[1+countr_zero(villain[i])].push_back(i);
            lists[64-countl_zero(villain[i])].push_back(i);
        }
        unsigned offset=0;
        for (int j=0;j<53;j++) {
            const auto &list=lists[j];
            segments[2*j]=offset++;
            segments[2*j+1]=list.size();
            for (int i:list) index[offset++]=i;
        }
        for (int i=0;i<h;i++) if (!(hero[i]&dead)) {
            int slot=6*i;
            for (int j:{0,1+countr_zero(hero[i]),64-countl_zero(hero[i])}) {
                const auto &list=lists[j];
                auto lo=lower_bound(list.begin(),list.end(),hr[i],[&](int a,unsigned b){return vr[a]<b;});
                auto hi=upper_bound(list.begin(),list.end(),hr[i],[&](unsigned a,int b){return a<vr[b];});
                query[slot]=segments[2*j]+(lo-list.begin());
                query[slot+3]=segments[2*j]+(hi==list.end()?0:1+(hi-list.begin()));
                slot++;
            }
        }
    }
}

// Reject corrupt or out-of-range FP32 accumulators before commit.
extern "C" __declspec(dllexport)
int valid_bank(const float *raw, int count, int rounds) {
    const float max_weight = rounds * (rounds+1) / 2.0f;
    for (int i=0; i<count; ++i) {
        if (!isfinite(raw[i]) || raw[i]<0 || raw[i]>max_weight) return 0;
    }
    return 1;
}

// Expand each E6M9 lane once. With no scatter runs the bank is physical.
// Runs are [destination, source, permutation start, physical pitch, action count, stored pitch].
extern "C" __declspec(dllexport)
int expand_average(float *out, const uint16_t *codes, const float *decode,
                   int size, int stored, const uint32_t *runs, int count,
                   const uint16_t *order, int available) {
    if (!count) {
        if (stored != size) return 0;
        for (int i=0; i<size; ++i) out[i] = decode[codes[i]];
        return 1;
    }
    size_t written = 0;
    for (int j=0; j<count; ++j, runs+=6) {
        size_t dst=runs[0], src=runs[1], start=runs[2], width=runs[3], n=runs[4], pitch=runs[5];
        if (dst+n*width > unsigned(size) || src+n*pitch > unsigned(stored)
            || start+width > unsigned(available)) return 0;
        for (size_t a=0; a<n; ++a) {
            for (size_t i=0; i<width; ++i) {
                unsigned pos=order[start+i];
                // Direct Full expands into a padded physical row.
                if (pos==65535u) {
                    out[dst+i]=0.f;
                    continue;
                }
                if (pos>=pitch) return 0;
                out[dst+i]=decode[codes[src+pos]];
            }
            dst+=width;
            src+=pitch;
        }
        written+=n*width;
    }
    return written==unsigned(size);
}
