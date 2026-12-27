// Fixed average policy. All counterfactual sums and conditional means are FP64.
// Linked to the worker's seven-card host scorer, independent of its CUDA tables.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

using Mask = std::uint64_t;
extern "C" unsigned strength(Mask cards);

namespace {
using std::vector;
using Vec = vector<double>;
using Reach = std::array<const double*, 2>;
using Base = std::array<double, 2>;
using Cancel = int (*)();
struct Cancelled {};
struct Node { int kind, actor, board, amount2, first, count, offset, output; };
struct Edge { int move, child; };
static_assert(sizeof(Node) == 32 && sizeof(Edge) == 8);

struct Hand {
    int i, compact, same, a, b;
    unsigned rank;
    Mask mask;
};
struct Board { vector<Hand> live[2]; };
struct Mass {
    double sum = 0, card[52]{};
    void add(const Hand& h, double w) {
        sum += w;
        card[h.a] += w;
        card[h.b] += w;
    }
    double excluding(const Hand& h) const { return sum - card[h.a] - card[h.b]; }
};

struct Stats {
    Vec mass, difference; // compatible mass, and checkdown wins minus losses
    double riverRoundoff = 0;
};

void require(bool ok) {
    if (!ok) throw std::runtime_error("template mismatch");
}

// Optional action-by-terminal projection for a selected turn/river decision.
// A terminal's unused offset carries first-action * 6 + bucket. Fold buckets
// are own, immediate opponent or later opponent. Showdown buckets are:
// checked, called or aggressive. Both planes are unconditional joint sums.
struct Attribution {
    int seat, actions, originalCards;
    double initial;
    double* buckets;
    double* parts;

    void accumulate(const Node& n, int rootCards, int w, const double* own,
                    const Stats& stats, const double* centred) const {
        int first = n.offset / 6, bucket = n.offset % 6;
        require(n.offset >= 0 && first < actions && ((bucket < 3) == (n.kind == 'f')));
        int outcome = bucket >= 3 ? 2 : (bucket ? 1 : 0);
        bool river = originalCards == 4 && (rootCards == 5 || n.board);
        for (int i = 0; i < w; ++i) {
            if (!own[i] || !stats.mass[i]) continue;
            double deal = river ? own[i] / 44. : own[i];
            double mass = deal * stats.mass[i];
            // Centred values omit own reach. Add back chips already in
            // the pot at the selected decision, not unmatched later chips.
            double ev = (deal * centred[i] + initial * mass) / 100.;
            int k = 6*i + bucket;
            int j = (i*actions+first)*3 + outcome;
            buckets[k] += mass;
            buckets[k+6*w] += ev;
            parts[j] += mass;
            parts[j+3*w*actions] += ev;
        }
    }
};

struct Evaluator {
    const int width[2], size;
    const bool trunk;
    const Node* nodes;
    const Edge* edges;
    const float* raw;
    double* frontier;
    float *values, *strategy, *actions;
    vector<Board> boards;
    vector<int> offsets;

    bool dense = false;
    bool best = false;
    bool full = false;
    bool responses = true;
    int rootCards = 3;
    // 0: all displays; 1: only river residuals; 2: root EV plus frontier sums.
    int projection = 0;
    Cancel cancel = nullptr;
    unsigned visited = 0;
    // Selected native display is a compact single-node output, not a
    // dense array indexed by the entire continuation's template.
    int target = -1;
    const Attribution* attribution = nullptr;
    void check_cancel() const { if (cancel && cancel()) throw Cancelled(); }
    void prepare(const Mask* hands, const Mask* dead, int count, int length, int boardCount = 0) {
        check_cancel();
        rootCards = std::popcount(dead[0]);
        boards.resize(boardCount ? boardCount : (trunk ? 1177 : 49));
        for (int s : {0, 1}) {
            auto me = hands + (s ? width[0] : 0);
            auto opp = hands + (s ? 0 : width[0]);
            int index[52][52]{};
            for (int i = 0; i < width[1-s]; ++i)
                index[std::countr_zero(opp[i])][63-std::countl_zero(opp[i])] = i+1;
            for (size_t c = 0; c < boards.size(); ++c) {
                if (!(c & 7)) check_cancel();
                auto& live = boards[c].live[s];
                live.reserve(width[s]);
                for (int i = 0; i < width[s]; ++i) {
                    Mask m = me[i];
                    if (m & dead[c]) continue;
                    int a = std::countr_zero(m), b = 63-std::countl_zero(m);
                    live.push_back({i, int(live.size()), index[a][b]-1, a, b,
                                    (c || rootCards == 5) ? strength(m | dead[c]) : 0, m});
                }
                if (c || rootCards == 5) std::sort(live.begin(), live.end(), [](const Hand& x, const Hand& y) {
                    return x.rank < y.rank;
                });
            }
        }
        if (dense) return;
        // RLP stores the flop postorder, but subsequent banks are compact
        // preorder, river decisions before turn decisions.
        offsets.resize(count);
        int used = 0;
        for (bool river : {true, false}) for (int i = 0; i < count; ++i) {
            const auto& n = nodes[i];
            if (n.kind != 'd' || bool(n.board) != river) continue;
            int pitch = int(boards[n.board].live[n.actor].size());
            offsets[i] = trunk ? n.offset : used;
            used += n.count * pitch;
            require(used <= length && offsets[i] + n.count * pitch <= length);
        }
        require(used == length);
    }

    // Two strict rank sweeps. Equal ranks (including identical physical
    // combos) participate in neither sum. Near-total blocker cancellation
    // needs a positive-sum recomputation for just that hand.
    void sweep(const Board& board, int seat, const double* opp, Stats& stats,
               double tiny) const {
        const auto& me = board.live[seat];
        const auto& them = board.live[1-seat];
        Mass below, above;
        auto low = them.begin();
        for (const auto& h : me) {
            while (low != them.end() && low->rank < h.rank) {
                below.add(*low, opp[low->i]);
                ++low;
            }
            if (stats.mass[h.i] > tiny) stats.difference[h.i] += below.excluding(h);
        }
        auto high = them.rbegin();
        for (auto p = me.rbegin(); p != me.rend(); ++p) {
            while (high != them.rend() && high->rank > p->rank) {
                above.add(*high, opp[high->i]);
                ++high;
            }
            if (stats.mass[p->i] > tiny) {
                stats.difference[p->i] -= above.excluding(*p);
            } else if (stats.mass[p->i] > 0) {
                for (const auto& v : them) if (!(p->mask & v.mask))
                    stats.difference[p->i] += opp[v.i] * ((p->rank > v.rank) - (p->rank < v.rank));
            }
        }
    }

    void measure(Stats& stats, int seat, const Node& n, const double* opp, bool difference = true) const {
        const auto& board = boards[n.board];
        const auto& them = board.live[1-seat];
        Mass total;
        for (const auto& v : them) total.add(v, opp[v.i]);
        stats.mass.resize(width[seat]);
        if (difference) stats.difference.resize(width[seat]);
        if (!total.sum) return;
        double tiny = total.sum * 1e-5;
        for (const auto& h : board.live[seat]) {
            double m = total.excluding(h) + (h.same >= 0 ? opp[h.same] : 0);
            if (m <= tiny) {
                m = 0;
                for (const auto& v : them) if (!(h.mask & v.mask)) m += opp[v.i];
            }
            stats.mass[h.i] = m;
        }
        if (!difference || n.kind == 'f') return;
        if (n.board || rootCards == 5) {
            // The mass and two strict sweeps each subtract two blocker sums.
            // Bound their accumulated FP64 roundoff by the pre-blocker scale.
            // This selects a direct sum, never a cutoff for positive equity.
            stats.riverRoundoff = 8 * std::numeric_limits<double>::epsilon() *
                                   (them.size() + 2) * total.sum;
            sweep(board, seat, opp, stats, tiny);
        } else {
            // Check down with current opponent reach. Each compatible private
            // deal has 44 legal rivers, or C(45,2) unordered flop runouts.
            for (size_t c = 1; c < boards.size(); ++c) {
                if (!(c & 7)) check_cancel();
                sweep(boards[c], seat, opp, stats, tiny);
            }
            for (double& x : stats.difference) x /= rootCards == 3 ? 990. : 44.;
        }
    }

    // On a completed board, m + (wins - losses) can cancel even when m
    // is large. Recover only uncertain display numerators from positive
    // terms. Keep the signed sums used by EV and best responses untouched.
    void refine_river_equity(float* output, const Stats& stats, const Node& n,
                             int seat, const double* opp) const {
        if (!stats.riverRoundoff) return;
        const auto& board = boards[n.board];
        const auto& them = board.live[1-seat];
        auto first = them.begin();
        for (const auto& h : board.live[seat]) {
            const double m = stats.mass[h.i];
            if (!m || m + stats.difference[h.i] > stats.riverRoundoff) continue;
            // Both lists are in ascending rank order. A zero-reach prefix
            // need only be skipped once, even if the entire range loses.
            while (first != them.end() && !opp[first->i]) ++first;
            double earned = 0;
            for (auto v = first; v != them.end() && v->rank <= h.rank; ++v) {
                if (!(h.mask & v->mask))
                    earned += v->rank == h.rank ? .5 * opp[v->i] : opp[v->i];
            }
            output[h.i] = earned / m;
        }
    }

    Vec policy(int id) const {
        const auto& n = nodes[id];
        int w = width[n.actor];
        const auto& live = boards[n.board].live[n.actor];
        int pitch = dense ? w : int(live.size());
        auto data = raw + (dense ? n.output : offsets[id]);
        Vec mix(n.count * w, 1. / n.count);
        // Preserve raw FP32 accumulators so the consumer can normalize once
        // in FP64 and reproduce the original worker policy exactly.
        auto dest = strategy ? strategy + n.output : nullptr;
        if (dest && dest != data) std::fill_n(dest, n.count * w, 0.f);
        for (const auto& h : live) {
            double sum = 0;
            for (int k = 0; k < n.count; ++k) {
                float val = data[k*pitch+(dense ? h.i : h.compact)];
                if (dest) dest[k*w+h.i] = val;
                sum += val;
            }
            if (sum) for (int k = 0; k < n.count; ++k)
                mix[k*w+h.i] = data[k*pitch+(dense ? h.i : h.compact)] / sum;
        }

        return mix;
    }

    // Return centred values in cbb, weighted by opponent reach only. Own
    // reach must never erase the continuation of an unused legal action.
    Vec visit(int id, Reach reach, Base base, int inherited = -1, const Stats* reuse = nullptr) {
        if (!(visited++ & 255)) check_cancel();
        const auto& n = nodes[id];
        const bool display = target >= 0 ? id == target :
            (projection == 0 || (projection == 1 ? n.board != 0 : trunk && id == 0));
        // On a discarded turn/root projection, checkdown equity is not used
        // by any decision recurrence. An early showdown still needs the
        // exact runout sweep. If an ancestor computed only compatible mass,
        // lazily upgrade the inherited statistics at that terminal.
        const bool carryResponses = full && responses;
        // Full stores turn displays, not river displays. For the value-only
        // writer the discarded river checkdown sweep is unnecessary except
        // at a showdown; the inherited Stats guard upgrades it there.
        const bool difference = target >= 0 ? (display || n.kind == 's') :
            ((projection == 0 && (!full || responses || !n.board)) || n.kind == 's' ||
             (display && projection == 1 && n.kind != 'f'));
        Stats fresh[2];
        const Stats* stats[2];
        for (int s : {0, 1}) {
            bool inheritedComplete = s == inherited && (!difference || !reuse->difference.empty());
            if (!inheritedComplete) measure(fresh[s], s, n, reach[1-s], difference);
            stats[s] = inheritedComplete ? reuse : &fresh[s];
        }
        Vec out(carryResponses ? 2*size : size);
        if (n.kind == 'f' || n.kind == 's') {
            base.fill(n.amount2 / 2.);
            for (int s : {0, 1}) {
                double scale = (s == n.actor ? -1 : 1) * base[s];
                const auto& v = n.kind == 'f' ? stats[s]->mass : stats[s]->difference;
                for (int i = 0; i < width[s]; ++i) out[(s ? width[0] : 0)+i] = v[i] * scale;
            }
            if (attribution) {
                int s = attribution->seat;
                attribution->accumulate(n, rootCards, width[s], reach[s], *stats[s],
                                        out.data() + (s ? width[0] : 0));
            }
            if (carryResponses) std::copy_n(out.data(), size, out.data()+size);
        } else if (n.kind == 'c') {
            if (trunk) {
                const auto src = frontier + n.offset * size;
                for (int i = 0; i < size; ++i) out[i] = src[i] / (rootCards == 3 ? 45. : 44.);
            } else {
                for (int k = 0; k < n.count; ++k) {
                    auto child = visit(edges[n.first+k].child, reach, base);
                    for (size_t i = 0; i < out.size(); ++i) out[i] += child[i];
                }
                for (double& x : out) x /= 44.;
            }
        } else {
            int s = n.actor, w = width[s], start = s ? width[0] : 0;
            auto mix = policy(id);
            Vec next(w);
            Reach child_reach = reach;
            child_reach[s] = next.data();
            for (int k = 0; k < n.count; ++k) {
                auto [move, dest] = edges[n.first+k];
                auto prob = mix.data() + k*w;
                for (int i = 0; i < w; ++i) next[i] = reach[s][i] * prob[i];
                auto paid = base;
                if (move > 0) paid[s] = n.amount2 / 4. + move;
                if (move == -1) paid[s] = base[1-s];
                // Actor sees the same board and opponent reach after any
                // action. Its compatible mass and checkdown are unchanged.
                auto child = visit(dest, child_reach, paid, s, stats[s]);
                auto ev = !actions || !display || (full && n.board) ? nullptr :
                    actions + (target >= 0 ? 0 : n.output) + k*w;
                for (int i = 0; i < w; ++i) {
                    auto x = child[start+i];
                    if (best) out[start+i] = k ? std::max(out[start+i], x) : x;
                    else out[start+i] += prob[i] * x;
                    if (carryResponses) {
                        auto& br = out[size+start+i];
                        double xbr = child[size+start+i];
                        br = k ? std::max(br, xbr) : xbr;
                    }
                    if (!ev) continue;
                    double m = stats[s]->mass[i];
                    ev[i] = m && move != -2 ? (x/m + base[s]) / 100. : 0;
                }
                int other = s ? 0 : w;
                for (int i = other; i < other + width[1-s]; ++i) {
                    out[i] += child[i];
                    if (carryResponses) out[size+i] += child[size+i];
                }
            }
        }
        if (!display || (full && n.board)) return out;
        auto output = values + size_t(target >= 0 ? 0 : (full ? n.offset : id)) * 2 * size;
        for (int s : {0, 1}) {
            for (int i = 0; i < width[s]; ++i) {
                int j = (s ? width[0] : 0) + i;
                double m = stats[s]->mass[i];
                output[j] = m && n.kind == 'f' ? (s == n.actor ? 0 : n.amount2 / 100.)
                          : m ? (out[j]/m + base[s]) / 100. : 0;
                output[size+j] = m && n.kind != 'f' && difference
                    ? std::clamp(.5 + .5 * stats[s]->difference[i]/m, 0., 1.) : 0;
            }
            if (difference && n.kind != 'f')
                refine_river_equity(output + size + (s ? width[0] : 0), *stats[s], n, s, reach[1-s]);
        }
        return out;
    }
};
} // namespace

static int evaluate_impl(
    int a, int b, int trunk, int count, int roots, int length,
    const Node* nodes, const Edge* edges, const int* starts, const Mask* hands,
    const Mask* boards, const double* weights, const float* raw, double* sums,
    float* values, float* strategy, float* actions, Cancel cancel) {
    try {
        Evaluator e{{a, b}, a+b, bool(trunk), nodes, edges, raw, sums, values,
                    strategy, actions, {}, {}};
        e.cancel = cancel;
        e.prepare(hands, boards, count, length);
        for (int j = 0; j < (trunk ? 1 : roots); ++j) {
            int id = trunk ? 0 : starts[j];
            double base = nodes[id].amount2 / 4.;
            auto reach = weights + j * e.size;
            auto out = e.visit(id, {reach, reach+a}, {base, base});
            if (!trunk) for (int i = 0; i < e.size; ++i) sums[j*e.size+i] += out[i];
        }
        return 0;
    } catch (const Cancelled&) { return 2; }
    catch (...) { return 1; }
}

extern "C" __declspec(dllexport) int evaluate_bank(
    int a, int b, int trunk, int count, int roots, int length,
    const Node* nodes, const Edge* edges, const int* starts, const Mask* hands,
    const Mask* boards, const double* weights, const float* raw, double* sums,
    float* values, float* strategy, float* actions) {
    return evaluate_impl(a,b,trunk,count,roots,length,nodes,edges,starts,hands,boards,
                         weights,raw,sums,values,strategy,actions,nullptr);
}

extern "C" __declspec(dllexport) int evaluate_cancel_bank(
    int a, int b, int trunk, int count, int roots, int length,
    const Node* nodes, const Edge* edges, const int* starts, const Mask* hands,
    const Mask* boards, const double* weights, const float* raw, double* sums,
    float* values, float* strategy, float* actions, Cancel cancel) {
    return evaluate_impl(a,b,trunk,count,roots,length,nodes,edges,starts,hands,boards,
                         weights,raw,sums,values,strategy,actions,cancel);
}

// Dense template order for offline replay. The caller supplies either a full
// bank, a single turn/river slice, or the trunk with FP64 frontier sums.
static int replay_impl(
    int a, int b, int trunk, int count, int roots, int length, int boardCount, int best, int projection,
    const Node* nodes, const Edge* edges, const int* starts, const Mask* hands,
    const Mask* boards, const double* weights, const float* raw, double* sums,
    float* values, float* strategy, float* actions, double* root, Cancel cancel, int target = -1) {
    try {
        Evaluator e{{a, b}, a+b, bool(trunk), nodes, edges, raw, sums, values,
                    strategy, actions, {}, {}, true, bool(best)};
        require(projection >= 0 && projection <= 2);
        require(target == -1 || (trunk && target >= 0 && target < count));
        e.projection = projection;
        e.target = target;
        e.cancel = cancel;
        for (int i = 0; i < count; ++i) {
            const auto& n = nodes[i];
            require(n.board >= 0 && n.board < boardCount);
            if (n.kind == 'd') require(n.output >= 0 &&
                n.output <= length - n.count * e.width[n.actor]);
        }
        e.prepare(hands, boards, count, length, boardCount);
        for (int j = 0; j < (trunk ? 1 : roots); ++j) {
            int id = trunk ? 0 : starts[j];
            double base = nodes[id].amount2 / 4.;
            auto reach = weights + j * e.size;
            auto out = e.visit(id, {reach, reach+a}, {base, base});
            if (trunk) std::copy(out.begin(), out.end(), root);
            if (!trunk) for (int i = 0; i < e.size; ++i) sums[j*e.size+i] += out[i];
        }
        return 0;
    } catch (const Cancelled&) { return 2; }
    catch (const std::bad_alloc&) { return 3; }
    catch (...) { return 1; }
}

extern "C" __declspec(dllexport) int replay_bank(
    int a, int b, int trunk, int count, int roots, int length, int boardCount, int best,
    const Node* nodes, const Edge* edges, const int* starts, const Mask* hands,
    const Mask* boards, const double* weights, const float* raw, double* sums,
    float* values, float* strategy, float* actions, double* root) {
    return replay_impl(a,b,trunk,count,roots,length,boardCount,best,0,nodes,edges,starts,
                       hands,boards,weights,raw,sums,values,strategy,actions,root,nullptr);
}

extern "C" __declspec(dllexport) int replay_projected_bank(
    int a, int b, int trunk, int count, int roots, int length, int boardCount, int best, int projection,
    const Node* nodes, const Edge* edges, const int* starts, const Mask* hands,
    const Mask* boards, const double* weights, const float* raw, double* sums,
    float* values, float* strategy, float* actions, double* root, Cancel cancel) {
    return replay_impl(a,b,trunk,count,roots,length,boardCount,best,projection,nodes,edges,starts,
                       hands,boards,weights,raw,sums,values,strategy,actions,root,cancel);
}


// Project a selected flop-trunk display while reusing verified frontier
// sums. Output capacity is exactly 2*width and selected action slots.
extern "C" __declspec(dllexport) int replay_selected_bank(
    int a, int b, int trunk, int count, int roots, int length, int boardCount, int best, int target,
    const Node* nodes, const Edge* edges, const int* starts, const Mask* hands,
    const Mask* boards, const double* weights, const float* raw, double* sums,
    float* values, float* strategy, float* actions, double* root, Cancel cancel) {
    return replay_impl(a,b,trunk,count,roots,length,boardCount,best,0,nodes,edges,starts,
                       hands,boards,weights,raw,sums,values,strategy,actions,root,cancel,target);
}

// Evaluate only a selected physical turn/river continuation. The caller
// supplies exact path reach and both previously committed amounts. Unlike a
// frontier start, a decision facing a wager need not have equal commitments.
static int replay_position_impl(
    int a, int b, int count, int length, int boardCount, int split,
    const Node* nodes, const Edge* edges, const Mask* hands,
    const Mask* boards, const double* weights, const double* base,
    const float* raw, float* values, float* strategy, float* actions,
    double* frontier, double* centred, bool selected, Cancel cancel,
    const Attribution* attribution = nullptr) {
    try {
        require(count > 0 && boardCount > 0);
        Evaluator e{{a, b}, a+b, bool(split), nodes, edges, raw, frontier, values,
                    strategy, actions, {}, {}, true};
        e.target = selected ? 0 : -1;
        e.attribution = attribution;
        e.cancel = cancel;
        for (int i = 0; i < count; ++i) {
            const auto& n = nodes[i];
            require(n.board >= 0 && n.board < boardCount);
            if (n.kind == 'd') require(n.output >= 0 &&
                n.output <= length - n.count * e.width[n.actor]);
        }
        e.prepare(hands, boards, count, length, boardCount);
        const auto out = e.visit(0, {weights, weights+a}, {base[0], base[1]});
        std::copy(out.begin(), out.end(), centred);
        return 0;
    } catch (const Cancelled&) { return 2; }
    catch (const std::bad_alloc&) { return 3; }
    catch (...) { return 1; }
}

extern "C" __declspec(dllexport) int replay_position(
    int a, int b, int count, int length, int boardCount, int split,
    const Node* nodes, const Edge* edges, const Mask* hands,
    const Mask* boards, const double* weights, const double* base,
    const float* raw, float* values, float* strategy, float* actions,
    double* frontier, double* centred) {
    return replay_position_impl(a,b,count,length,boardCount,split,nodes,edges,hands,boards,
        weights,base,raw,values,strategy,actions,frontier,centred,false,nullptr);
}
extern "C" __declspec(dllexport) int replay_selected_position(
    int a, int b, int count, int length, int boardCount, int split,
    const Node* nodes, const Edge* edges, const Mask* hands,
    const Mask* boards, const double* weights, const double* base,
    const float* raw, float* values, float* strategy, float* actions,
    double* frontier, double* centred, Cancel cancel) {
    return replay_position_impl(a,b,count,length,boardCount,split,nodes,edges,hands,boards,
        weights,base,raw,values,strategy,actions,frontier,centred,true,cancel);
}

// Same selected projection with bounded, caller-owned FP64 accumulators.
// The ordinary archive/evaluation ABI remains unchanged.
extern "C" __declspec(dllexport) int replay_attributed_position(
    int a, int b, int count, int length, int boardCount, int split,
    const Node* nodes, const Edge* edges, const Mask* hands,
    const Mask* boards, const double* weights, const double* base,
    const float* raw, float* values, float* strategy, float* actions,
    double* frontier, double* centred, Cancel cancel, int seat, int choices, int cards,
    double initial, double* buckets, double* parts) {
    if ((seat != 0 && seat != 1) || (cards != 4 && cards != 5) ||
        choices <= 0 || choices > 256 || a <= 0 || b <= 0 || a > 1326 || b > 1326 ||
        !buckets || !parts || !(initial > 0)) return 1;
    Attribution trace{seat, choices, cards, initial, buckets, parts};
    return replay_position_impl(a,b,count,length,boardCount,split,nodes,edges,hands,boards,
        weights,base,raw,values,strategy,actions,frontier,centred,true,cancel,&trace);
}

// Current reached-range showdown equity, no descendant strategy or EV
// allocation. The caller converts zero compatible mass to unavailable.
extern "C" __declspec(dllexport) int reached_equity(
    int a, int b, int boardCount, const Mask* hands, const Mask* boards,
    const double* weights, float* equity, double* mass, Cancel cancel) {
    try {
        require(a>0 && b>0 && boardCount>0);
        const int street=std::popcount(boards[0]);
        require((street==3 && boardCount==1177) || (street==4 && boardCount==49) ||
                (street==5 && boardCount==1));
        for (int c=1;c<boardCount;++c)
            require(std::popcount(boards[c])==5 && (boards[c]&boards[0])==boards[0]);
        Node n{int('d'),0,0,0,0,0,0,0};
        Evaluator e{{a,b},a+b,false,&n,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,{}, {},true};
        e.cancel=cancel;
        e.prepare(hands,boards,1,0,boardCount);
        for (int seat : {0,1}) {
            Stats stats;
            e.measure(stats,seat,n,weights+(seat?0:a),true);
            const int offset=seat?a:0;
            for (int i=0;i<e.width[seat];++i) {
                const double m=stats.mass[i];
                mass[offset+i]=m;
                equity[offset+i]=m?std::clamp(.5+.5*stats.difference[i]/m,0.,1.):0.;
            }
            e.refine_river_equity(equity+offset,stats,n,seat,weights+(seat?0:a));
        }
        return 0;
    } catch (const Cancelled&) { return 2; }
    catch (const std::bad_alloc&) { return 3; }
    catch (...) { return 1; }
}

// The S3 Full writer only stores turn displays and dense physical policies.
// Use the same FP64 traversal as the reference, carrying best responses
// alongside expected values. Each parallel turn owns its frontier sums.
static int full_bank_impl(
    int a, int b, int count, int roots, int length, int dense, int front, int turnRows,
    const Node* nodes, const Edge* edges, const int* starts, const Mask* hands,
    const Mask* boards, const double* weights, const float* raw, double* sums,
    float* values, float* strategy, float* actions, bool responses, Cancel cancel) {
    try {
        Evaluator e{{a, b}, a+b, false, nodes, edges, raw, sums, values,
                    strategy, actions, {}, {}, raw == strategy, false, true};
        e.responses=responses;
        e.cancel=cancel;
        // Direct Full supplies the physical accumulator rows already in
        // output order. Preserve their padding and normalize only into mix.
        require(!e.dense || length == dense);
        for (int i = 0; i < count; ++i) {
            const auto& n = nodes[i];
            require(n.board >= 0 && n.board <= 48);
            if (!n.board) require(n.offset >= 0 && n.offset < turnRows);
            if (n.kind == 'd') require(n.output >= 0 &&
                n.output <= (n.board ? dense : front) - n.count * e.width[n.actor]);
        }
        e.prepare(hands, boards, count, length);
        for (int j = 0; j < roots; ++j) {
            int id = starts[j];
            double base = nodes[id].amount2 / 4.;
            auto reach = weights + j * e.size;
            auto out = e.visit(id, {reach, reach+a}, {base, base});
            for (int pass = 0; pass < (responses ? 2 : 1); ++pass)
                std::copy_n(out.data()+pass*e.size, e.size, sums+(pass*roots+j)*e.size);
        }
        return 0;
    } catch (const Cancelled&) { return 2; }
    catch (...) { return 1; }
}

// Existing audited ABI remains unchanged. The value-only ABI emits exactly
// one frontier sum plane and preserves the same stored Full value layout.
extern "C" __declspec(dllexport) int full_bank(
    int a,int b,int count,int roots,int length,int dense,int front,int turnRows,
    const Node* nodes,const Edge* edges,const int* starts,const Mask* hands,
    const Mask* boards,const double* weights,const float* raw,double* sums,
    float* values,float* strategy,float* actions) {
    return full_bank_impl(a,b,count,roots,length,dense,front,turnRows,nodes,edges,starts,hands,
                         boards,weights,raw,sums,values,strategy,actions,true,nullptr);
}
extern "C" __declspec(dllexport) int full_policy_bank(
    int a,int b,int count,int roots,int length,int dense,int front,int turnRows,
    const Node* nodes,const Edge* edges,const int* starts,const Mask* hands,
    const Mask* boards,const double* weights,const float* raw,double* sums,
    float* values,float* strategy,float* actions) {
    return full_bank_impl(a,b,count,roots,length,dense,front,turnRows,nodes,edges,starts,hands,
                         boards,weights,raw,sums,values,strategy,actions,false,nullptr);
}
extern "C" __declspec(dllexport) int full_policy_cancel_bank(
    int a,int b,int count,int roots,int length,int dense,int front,int turnRows,
    const Node* nodes,const Edge* edges,const int* starts,const Mask* hands,
    const Mask* boards,const double* weights,const float* raw,double* sums,
    float* values,float* strategy,float* actions, Cancel cancel) {
    return full_bank_impl(a,b,count,roots,length,dense,front,turnRows,nodes,edges,starts,hands,
                         boards,weights,raw,sums,values,strategy,actions,false,cancel);
}

#include "policy_codec.hpp"
