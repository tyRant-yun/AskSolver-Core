// NVRTC options are pinned by benchmarks/profiling/emit.py.
// One 64-thread block per row. Native tables reserve a zero sentinel for
// each list, and at most three entries per opponent (global + two cards).
struct Row {
    unsigned slot, board;
    float pay;
};
static_assert(sizeof(Row) == 12, "descriptor ABI");

constexpr unsigned threads = 64;
constexpr unsigned cached_width = 671;
constexpr unsigned capacity = 3 * cached_width + 53;

template<bool reverse>
__device__ __forceinline__ void blocker(
    double *sums, const float *weights, const unsigned *idx, const unsigned *segments,
    unsigned list, unsigned offset)
{
    unsigned base = segments[2 * list], n = segments[2 * list + 1];
    double acc = 0.0;
    sums[base - offset] = acc;
    for (unsigned j = 0; j < n; ++j) {
        unsigned pos = base + (reverse ? n - j : j + 1);
        acc = __dadd_rn(acc, weights[idx[pos]]);
        sums[pos - offset] = acc;
    }
}

// For v > 671, split at list 21. On a five-card board at most C(47,2)
// hands survive, and each blocker list has at most 46 live hands. Including
// sentinels, the two parts need <= 1082+20*47 and <= 32*47 doubles.
template<bool reverse, bool split, unsigned count>
__device__ __forceinline__ void scan(
    double (&result)[count], double *sums, const float *weights,
    const unsigned *idx, const unsigned *segments, const unsigned *query, unsigned h)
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
        for (unsigned list = tid - 31; list <= (split ? 20 : 52); list += 32)
            blocker<reverse>(sums, weights, idx, segments, list, 0);
    }
    __syncthreads();

    // Native queries are ordered global, lower card, higher card. A dead
    // hero has all zero indices. Preserve subtraction order across the split.
    unsigned cut = split ? segments[2 * 21] : capacity;
    #pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        unsigned hand = tid + threads * i;
        if (hand < h) {
            const unsigned *q = query + 6 * hand + (reverse ? 3 : 0);
            double x = sums[q[0]];
            if (!split || q[1] < cut) x = __dsub_rn(x, sums[q[1]]);
            if (!split || q[2] < cut) x = __dsub_rn(x, sums[q[2]]);
            result[i] = x;
        }
    }
    if (split) {
        __syncthreads();
        if (tid < 32)
            blocker<reverse>(sums, weights, idx, segments, 21 + tid, cut);
        __syncthreads();
        #pragma unroll
        for (unsigned i = 0; i < count; ++i) {
            unsigned hand = tid + threads * i;
            if (hand < h) {
                const unsigned *q = query + 6 * hand + (reverse ? 3 : 0);
                if (q[1] >= cut) result[i] = __dsub_rn(result[i], sums[q[1] - cut]);
                if (q[2] >= cut) result[i] = __dsub_rn(result[i], sums[q[2] - cut]);
            }
        }
    }
}

template<unsigned count, bool split>
__device__ __forceinline__ void evaluate(
    float *dst, const float *weights, const unsigned *idx, const unsigned *segments,
    const unsigned *query, unsigned h, float pay, double *sums)
{
    double wins[count], losses[count];
    scan<false, split>(wins, sums, weights, idx, segments, query, h);
    __syncthreads();
    scan<true, split>(losses, sums, weights, idx, segments, query, h);
    #pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        unsigned hand = threadIdx.x + threads * i;
        if (hand < h) {
            float net = __double2float_rn(__dsub_rn(wins[i], losses[i]));
            dst[hand] = __fmul_rn(net, pay);
        }
    }
}

extern "C" __global__ void showdown(
    float *dst, const float *reach, const unsigned *idx, const unsigned *segments,
    const unsigned *query, unsigned h, unsigned v, const Row *rows)
{
    __shared__ double sums[capacity];
    __shared__ float cached[cached_width];
    Row row = rows[blockIdx.y];
    idx += row.board * (3 * v + 53);
    segments += row.board * 106;
    query += row.board * h * 6;
    reach += row.slot * v;
    dst += row.slot * h;

    // Load contiguous reach values once for both directions and all lists.
    // All branches and barrier counts are uniform within the row.
    if (v <= cached_width) {
        for (unsigned i = threadIdx.x; i < v; i += threads) cached[i] = reach[i];
        __syncthreads();
        if (h == 671 && v == 451)
            return evaluate<11, false>(dst, cached, idx, segments, query, 671, row.pay, sums);
        if (h == 451 && v == 671)
            return evaluate<8, false>(dst, cached, idx, segments, query, 451, row.pay, sums);
    }

    // Bound live per-thread arrays in the general path. Rebuild the sums
    // for additional hero tiles rather than reserving V01's 19 entries.
    constexpr unsigned tile = 8 * threads;
    for (unsigned start = 0; start < h; start += tile) {
        if (start) __syncthreads();
        if (v <= cached_width)
            evaluate<8, false>(dst + start, cached, idx, segments, query + 6 * start,
                               h - start, row.pay, sums);
        else
            evaluate<8, true>(dst + start, reach, idx, segments, query + 6 * start,
                              h - start, row.pay, sums);
    }
}
