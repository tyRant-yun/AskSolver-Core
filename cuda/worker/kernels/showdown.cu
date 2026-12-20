// NVRTC options are pinned by benchmarks/profiling/emit.py.
// One 64-thread block per row. Native tables reserve a zero sentinel for
// each list, and at most three entries per opponent (global + two cards).
struct Row {
    unsigned slot, board;
    float pay;
};
static_assert(sizeof(Row) == 12, "descriptor ABI");

constexpr unsigned threads = 64;
constexpr unsigned max_hands = 1176;
constexpr unsigned per_thread = (max_hands + threads - 1) / threads;

template<bool reverse>
__device__ __forceinline__ void scan_lists(
    double *sums, const float *weights, const unsigned *idx, const unsigned *segments)
{
    unsigned tid = threadIdx.x;
    if (tid < 32) {
        // Global list. Match tile.ptx's five shuffle steps, then add the
        // previous tile's lane 31. Even the padded lanes take every shuffle.
        unsigned base = segments[0], n = segments[1];
        if (tid == 0) sums[base] = 0.0;
        double carry = 0.0;
        for (unsigned k = 0; k < n; k += 32) {
            unsigned j = k + tid;
            unsigned pos = base + (reverse ? n - j : j + 1);
            double acc = j < n ? weights[idx[pos]] : 0.0;
            #pragma unroll
            for (unsigned step = 1; step < 32; step *= 2) {
                double other = __shfl_up_sync(0xffffffffu, acc, step);
                if (tid >= step) acc = __dadd_rn(acc, other);
            }
            acc = __dadd_rn(acc, carry);
            if (j < n) sums[pos] = acc;
            carry = __shfl_sync(0xffffffffu, acc, 31);
        }
    } else {
        // One lane owns each blocker list, in the original serial order.
        for (unsigned list = tid - 31; list <= 52; list += 32) {
            unsigned base = segments[2 * list], n = segments[2 * list + 1];
            double acc = 0.0;
            sums[base] = acc;
            for (unsigned j = 0; j < n; ++j) {
                unsigned pos = base + (reverse ? n - j : j + 1);
                acc = __dadd_rn(acc, weights[idx[pos]]);
                sums[pos] = acc;
            }
        }
    }
}

__device__ __forceinline__ double gather3(const double *sums, const unsigned *q)
{
    return __dsub_rn(__dsub_rn(sums[q[0]], sums[q[1]]), sums[q[2]]);
}

extern "C" __global__ void showdown(
    float *dst, const float *reach, const unsigned *idx, const unsigned *segments,
    const unsigned *query, unsigned h, unsigned v, const Row *rows)
{
    // Reuse 28,648 bytes across directions. Every thread reaches all barriers.
    __shared__ double sums[3 * max_hands + 53];
    Row row = rows[blockIdx.y];
    idx += row.board * (3 * v + 53);
    segments += row.board * 106;
    query += row.board * h * 6;
    reach += row.slot * v;
    dst += row.slot * h;

    // native.cpp excludes ties and board-blocked opponents. A blocked hero
    // has six zero queries. The identical hand ties, so needs no add-back.
    double wins[per_thread];
    scan_lists<false>(sums, reach, idx, segments);
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < per_thread; ++i) {
        unsigned hand = threadIdx.x + threads * i;
        if (hand < h) wins[i] = gather3(sums, query + 6 * hand);
    }
    __syncthreads();
    scan_lists<true>(sums, reach, idx, segments);
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < per_thread; ++i) {
        unsigned hand = threadIdx.x + threads * i;
        if (hand < h) {
            double losses = gather3(sums, query + 6 * hand + 3);
            float net = __double2float_rn(__dsub_rn(wins[i], losses));
            dst[hand] = __fmul_rn(net, row.pay);
        }
    }
}
