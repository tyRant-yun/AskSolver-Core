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
constexpr unsigned cached_width = 671;
constexpr unsigned cache_base = 3 * cached_width + 53;
// A complete five-card board leaves at most C(47,2) live combinations.
constexpr unsigned capacity = 3 * (47 * 46 / 2) + 53;
static_assert(cache_base * sizeof(double) + cached_width * sizeof(float)
              <= capacity * sizeof(double), "cache fits after the small scan");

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

template<unsigned width = 0>
__device__ __forceinline__ void evaluate(
    float *dst, const float *reach, const unsigned *idx, const unsigned *segments,
    const unsigned *query, unsigned runtime_width, float pay, double *sums)
{
    constexpr unsigned per_thread = ((width ? width : max_hands) + threads - 1) / threads;
    unsigned h = width ? width : runtime_width;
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
            dst[hand] = __fmul_rn(net, pay);
        }
    }
}

extern "C" __global__ void showdown(
    float *dst, const float *reach, const unsigned *idx, const unsigned *segments,
    const unsigned *query, unsigned h, unsigned v, const Row *rows)
{
    // Only one full scan in each direction, regardless of hero width. In
    // narrow rows the FP32 cache uses the unused tail of the shared arena.
    __shared__ __align__(8) unsigned char arena[capacity * sizeof(double)];
    double *sums = reinterpret_cast<double *>(arena);
    Row row = rows[blockIdx.y];
    idx += row.board * (3 * v + 53);
    segments += row.board * 106;
    query += row.board * h * 6;
    reach += row.slot * v;
    dst += row.slot * h;

    if (v <= cached_width) {
        float *cached = reinterpret_cast<float *>(arena + cache_base * sizeof(double));
        for (unsigned i = threadIdx.x; i < v; i += threads) cached[i] = reach[i];
        __syncthreads();
        if (h == 671 && v == 451)
            return evaluate<671>(dst, cached, idx, segments, query, h, row.pay, sums);
        if (h == 451 && v == 671)
            return evaluate<451>(dst, cached, idx, segments, query, h, row.pay, sums);
        reach = cached;
    }
    evaluate(dst, reach, idx, segments, query, h, row.pay, sums);
}
