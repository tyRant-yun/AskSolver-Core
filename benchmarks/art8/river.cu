// ART8 raked showdown. Compile with RIVER_WIDTH >= max(h, v) for this game.
// The default supports every ART8 case without specialization.
#ifndef RIVER_WIDTH
#define RIVER_WIDTH 800
#endif
static_assert(RIVER_WIDTH > 0 && RIVER_WIDTH <= 800, "invalid ART8 width");

struct Row {
    unsigned slot, board;
    float pay, half_fee;
};
static_assert(sizeof(Row) == 16, "descriptor ABI");

extern "C" __global__ void showdown(
    float *__restrict__ dst, const float *__restrict__ reach, const unsigned *__restrict__ idx,
    const unsigned *__restrict__ segments, const unsigned *__restrict__ query,
    unsigned h, unsigned v, const Row *rows, const unsigned *__restrict__ hero)
{
    __shared__ float wt[RIVER_WIDTH];
    __shared__ double sum[3 * RIVER_WIDTH + 53], total[53];
    __shared__ unsigned start[53], positive[53];
    const unsigned t = threadIdx.x;
    Row row = rows[blockIdx.y];
    const uint2 *seg = reinterpret_cast<const uint2 *>(segments) + 53 * row.board;
    idx += row.board * (3 * v + 53);
    query += row.board * h * 6;
    dst += row.slot * h;
    reach += row.slot * v;

    bool active = false;
    #pragma unroll
    for (unsigned i = 0; i < RIVER_WIDTH; i += 64) {
        unsigned k = t + i;
        if (k < v) {
            float w = reach[k];
            active |= w > 0;
            wt[k] = w;
        }
    }
    if (!__syncthreads_or(active)) {
        for (unsigned k = t; k < h; k += 64) dst[k] = 0;
        return;
    }

    // Each bit marks a hero that still needs a result in a subsequent pass.
    unsigned pending = ~0u;
    do {
        // Warp 0 scans the global order, warp 1 scans the 52 blocker lists.
        // Exact positive counts distinguish zero legal mass from cancellation.
        if (t < 32) {
            const unsigned n = seg[0].y;
            unsigned count = 0;
            double carry = 0;
            for (unsigned k = 0; k < n; k += 32) {
                unsigned p = k + t + 1;
                double x = p <= n ? wt[idx[p]] : 0;
                count += __popc(__ballot_sync(0xffffffff, x > 0));
                #pragma unroll
                for (unsigned d = 1; d < 32; d *= 2) {
                    double prev = __shfl_up_sync(0xffffffff, x, d);
                    if (t >= d) x += prev;
                }
                x += carry;
                if (p <= n) sum[p] = x;
                carry = __shfl_sync(0xffffffff, x, 31);
            }
            if (!t) {
                sum[0] = 0;
                total[0] = carry;
                positive[0] = count;
            }
        } else {
            for (unsigned list = t - 31; list <= 52; list += 32) {
                uint2 s = seg[list];
                start[list] = s.x;
                sum[s.x] = 0;
                unsigned count = 0;
                double x = 0;
                #pragma unroll 4
                for (unsigned k = 1; k <= s.y; ++k) {
                    double w = wt[idx[s.x + k]];
                    x += w;
                    count += w > 0;
                    sum[s.x + k] = x;
                }
                total[list] = x;
                positive[list] = count;
            }
        }
        __syncthreads();

        unsigned retry = 0;
        #pragma unroll 2
        for (unsigned hand = t, bit = 1; hand < h; hand += 64, bit <<= 1) {
            if (!(pending & bit)) continue;
            const uint2 *q = reinterpret_cast<const uint2 *>(query) + 3 * hand;
            uint2 lo = q[0], mid = q[1], hi = q[2];
            const unsigned *f = hero + 3 * hand;
            unsigned a = f[0] + 1, b = f[1] + 1;
            double same = f[2] < v ? wt[f[2]] : 0;
            double value = 0;
            if (lo.y && positive[0] + (same > 0) > positive[a] + positive[b]) {
                // q[3:6] point at the first stronger opponent or the list's
                // sentinel if none. Prefix before that opponent includes ties.
                double raw = total[0] - total[a] - total[b];
                double high = mid.y ? sum[mid.y - 1] : total[0];
                double high_a = hi.x != start[a] ? sum[hi.x - 1] : total[a];
                double high_b = hi.y != start[b] ? sum[hi.y - 1] : total[b];
                // For each list: weaker + (weaker or tied) - total = win - loss.
                double diff = (sum[lo.x] + high) - (sum[lo.y] + high_a)
                            - (sum[mid.x] + high_b) - raw;
                // The exact mirror ties. It cancels in diff but needs to be
                // added back once when calculating the legal fee mass.
                double legal = raw + same;
                if (legal < 3e-5 * total[0]) {
                    retry |= bit;
                    continue;
                }
                value = diff * row.pay - legal * row.half_fee;
            }
            dst[hand] = (float)value;
        }
        pending = retry;
        if (!__syncthreads_or(retry)) break;
        // A legal opponent cannot weigh more than the legal total. If nearly
        // all mass was blocked, remove only weights larger than a conservative
        // upper bound for *every* pending hand. At least the largest weight
        // (>= 1/800 of total) disappears. All threads rescan the remaining tail.
        for (unsigned k = t; k < v; k += 64)
            if (wt[k] > 6e-5 * total[0]) wt[k] = 0;
        __syncthreads();
    } while (true);
}
