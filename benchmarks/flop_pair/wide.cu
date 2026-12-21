// Research only. Unraked tile-compatible FP64 sums, unchanged FP32 payoffs.
// Preserve the original index order even when reading a blocker list backwards.
// One 64-thread block is responsible for all hands at one terminal history.
struct Row { unsigned slot, board; float pay; };
static_assert(sizeof(Row) == 12, "worker row ABI");
constexpr unsigned max_width = 1024;
constexpr unsigned tile = 64;

template <bool rev>
__device__ __forceinline__ void scan(
        double *s, const float *w, const unsigned short *ids,
        const uint2 *seg) {
    const unsigned t = threadIdx.x;
    if (t < 32) {
        const uint2 global = seg[0];
        const unsigned base = global.x, n = global.y;
        if (!t) s[base] = 0.0;
        double carry = 0.0;
        // Five inclusive shuffle steps per group of 32. Carry must be added
        // after the shuffle steps, as in the ordinary tile.ptx backend.
        #pragma unroll 2
        for (unsigned i = 0; i < n; i += 32) {
            unsigned k = i + t;
            unsigned pos = base + (rev ? n - k : k + 1);
            double x = k < n ? w[ids[pos]] : 0.0;
            #pragma unroll
            for (unsigned d = 1; d < 32; d *= 2) {
                double other = __shfl_up_sync(0xffffffff, x, d);
                if (t >= d) x = __dadd_rn(x, other);
            }
            x = __dadd_rn(x, carry);
            if (k < n) s[pos] = x;
            carry = __shfl_sync(0xffffffff, x, 31);
        }
    } else {
        // The second warp processes two series of independent blocker lists.
        for (unsigned card = t - 31; card <= 52; card += 32) {
            uint2 r = seg[card];
            double x = 0.0;
            s[r.x] = x;
            #pragma unroll 4
            for (unsigned j = 0; j < r.y; ++j) {
                unsigned pos = r.x + (rev ? r.y - j : j + 1);
                x = __dadd_rn(x, w[ids[pos]]);
                s[pos] = x;
            }
        }
    }
}

template <bool rev>
__device__ __forceinline__ double available(
        const double *s, const unsigned *q, unsigned h) {
    // Each of the three planes contains a 16-bit forward and reverse
    // coordinate. No packed floating point and no reordering of subtractions.
    constexpr unsigned shift = rev ? 16 : 0;
    unsigned g = (q[0] >> shift) & 65535u;
    unsigned a = (q[h] >> shift) & 65535u;
    unsigned b = (q[2*h] >> shift) & 65535u;
    return __dsub_rn(__dsub_rn(s[g], s[a]), s[b]);
}

extern "C" __global__ void showdown(
        float *__restrict__ out, const float *__restrict__ reach,
        const unsigned short *__restrict__ index,
        const uint2 *__restrict__ segments, const unsigned *__restrict__ query,
        unsigned h, unsigned v, const Row *rows) {
    __shared__ float w[max_width];
    __shared__ double sum[3 * max_width + 53];
    const unsigned t = threadIdx.x;
    const Row row = rows[blockIdx.y];
    reach += row.slot * v;
    out += row.slot * h;
    index += row.board * (3 * v + 53);
    segments += row.board * 53;
    query += row.board * h * 3;

    bool live = false;
    #pragma unroll
    for (unsigned j = t; j < max_width; j += tile) {
        if (j < v) {
            float weight = reach[j];
            w[j] = weight;
            live |= weight != 0.0f;
        }
    }
    if (!__syncthreads_or(live)) {
        for (unsigned j = t; j < h; j += tile) out[j] = 0.0f;
        return;
    }
    double wins[max_width/tile];
    scan<false>(sum, w, index, segments);
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < max_width/tile; ++i) {
        unsigned j = t + i*tile;
        if (j < h) wins[i] = available<false>(sum, query+j, h);
    }
    __syncthreads();
    scan<true>(sum, w, index, segments);
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < max_width/tile; ++i) {
        unsigned j = t + i*tile;
        if (j < h) {
            double losses = available<true>(sum, query+j, h);
            float diff = __double2float_rn(__dsub_rn(wins[i], losses));
            out[j] = __fmul_rn(diff, row.pay);
        }
    }
}
