// Unraked resident showdown, derived from ART8 G4/G6. Board occupies 11 bits.
// The default supports every ART8 case without specialization.
#ifndef RIVER_WIDTH
#define RIVER_WIDTH 800
#endif
static_assert(RIVER_WIDTH > 0 && RIVER_WIDTH <= 800, "invalid ART8 width");

struct Row {
    unsigned slot, board;
    float pay;
};
static_assert(sizeof(Row) == 12, "descriptor ABI");

extern "C" __global__ void showdown(
    float *__restrict__ dst, const float *__restrict__ reach, const unsigned *__restrict__ idx,
    const unsigned *__restrict__ segments, const unsigned *__restrict__ query,
    unsigned h, unsigned v, const Row *rows, const unsigned long long *__restrict__ masks,
    const unsigned *__restrict__ boards)
{
    __shared__ float wt[RIVER_WIDTH + 1];
    __shared__ double sum[3 * RIVER_WIDTH + 54], total[53];
    __shared__ unsigned positive[53];
    const unsigned t = threadIdx.x;
    Row row = rows[blockIdx.y];
    unsigned input = row.board >> 11;
    row.board = boards[row.board & 2047u];
    if (row.board == 0xffffffffu) return;
    const uint2 *seg = reinterpret_cast<const uint2 *>(segments) + 53 * row.board;
    idx += row.board * ((v + 2) / 3 + v + 26);
    query += row.board * h * 4;
    dst += row.slot * h;
    reach += input * v;

    if (!t) wt[v] = 0;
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
        // Three consecutive entries per lane. The odd stride spreads double
        // stores over all bank pairs, and only lane totals need a warp scan.
        if (t < 32) {
            const unsigned n = seg[0].y;
            unsigned count = 0;
            double carry = 0;
            for (unsigned k = 0; k < n; k += 96) {
                unsigned p = k + 3 * t + 1;
                unsigned ids = p <= n ? idx[k / 3 + t] : v * 0x100401u;
                float a = wt[ids & 1023u];
                float b = wt[(ids >> 10) & 1023u];
                float c = wt[ids >> 20];
                count += (a > 0) + (b > 0) + (c > 0);
                double ab = (double)a + b;
                double x = ab + c;
                #pragma unroll
                for (unsigned d = 1; d < 32; d *= 2) {
                    double prev = __shfl_up_sync(0xffffffff, x, d);
                    if (t >= d) x += prev;
                }
                x += carry;
                double base = __shfl_up_sync(0xffffffff, x, 1);
                if (!t) base = carry;
                if (p <= n) sum[p] = base + a;
                if (p + 1 <= n) sum[p + 1] = base + ab;
                if (p + 2 <= n) sum[p + 2] = x;
                carry = __shfl_sync(0xffffffff, x, 31);
            }
            #pragma unroll
            for (unsigned d = 16; d; d >>= 1)
                count += __shfl_down_sync(0xffffffff, count, d);
            if (!t) {
                sum[0] = 0;
                total[0] = carry;
                sum[3 * v + 53] = carry;
                positive[0] = count;
            }
        }
        // Lists 1..20 (deuces to sixes) tend to be shorter. Assign them
        // to the warp that also builds the global prefix. Writes are disjoint.
        if (t >= 12) {
            unsigned list = t - 11;
            uint2 s = seg[list];
            const unsigned short *list_ids =
                reinterpret_cast<const unsigned short *>(idx) + (s.y >> 16);
            s.y &= 65535u;
            sum[s.x] = 0;
            unsigned count = 0;
            double x = 0;
            #pragma unroll 4
            for (unsigned k = 1; k <= s.y; ++k) {
                float w = wt[list_ids[k]];
                x += w;
                count += w > 0;
                sum[s.x + k] = x;
            }
            total[list] = x;
            positive[list] = count;
        }
        __syncthreads();

        unsigned retry = 0;
        #pragma unroll 2
        for (unsigned hand = t, bit = 1; hand < h; hand += 64, bit <<= 1) {
            if (!(pending & bit)) continue;
            uint4 q = reinterpret_cast<const uint4 *>(query)[hand];
            unsigned a = q.w & 63u, b = (q.w >> 6) & 63u;
            double same = wt[q.w >> 12];
            double value = 0;
            if (q.y && positive[0] + (same > 0) > positive[a] + positive[b]) {
                // Both endpoints are inclusive prefix indices, resolved on the host.
                double raw = total[0] - total[a] - total[b];
                double high = sum[q.x >> 12];
                double high_a = sum[q.y >> 12];
                double high_b = sum[q.z >> 12];
                // For each list: weaker + (weaker or tied) - total = win - loss.
                double diff = (sum[q.x & 4095u] + high) - (sum[q.y & 4095u] + high_a)
                            - (sum[q.z & 4095u] + high_b) - raw;
                // The exact mirror ties. It cancels in diff but needs to be
                // added back once to count compatible mass.
                double legal = raw + same;
                if (legal < 3e-5 * total[0]) {
                    retry |= bit;
                    continue;
                }
                value = diff * row.pay;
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

extern "C" __global__ void showdown_train(
    float *__restrict__ dst, const float *__restrict__ reach, const unsigned *__restrict__ idx,
    const unsigned *__restrict__ segments, const unsigned *__restrict__ query,
    unsigned h, unsigned v, const Row *rows, const unsigned long long *__restrict__ masks,
    const unsigned *__restrict__ boards)
{
    __shared__ float wt[RIVER_WIDTH + 1];
    __shared__ float sum[3 * RIVER_WIDTH + 54], total[53];
    __shared__ unsigned positive[53], first_live, last_live;
    const unsigned t = threadIdx.x;
    Row row = rows[blockIdx.y];
    unsigned input = row.board >> 11;
    row.board = boards[row.board & 2047u];
    if (row.board == 0xffffffffu) return;
    const uint2 *seg = reinterpret_cast<const uint2 *>(segments) + 53 * row.board;
    idx += row.board * ((v + 2) / 3 + v + 26);
    query += row.board * h * 4;
    dst += row.slot * h;
    reach += input * v;

    if (!t) wt[v] = 0;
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

    {
        // Three consecutive entries per lane. The odd stride spreads float
        // stores over all bank pairs, and only lane totals need a warp scan.
        if (t < 32) {
            const unsigned n = seg[0].y;
            unsigned count = 0, first = n, last = 0;
            float carry = 0;
            for (unsigned k = 0; k < n; k += 96) {
                unsigned p = k + 3 * t + 1;
                unsigned ids = p <= n ? idx[k / 3 + t] : v * 0x100401u;
                float a = wt[ids & 1023u];
                float b = wt[(ids >> 10) & 1023u];
                float c = wt[ids >> 20];

                count += (a > 0) + (b > 0) + (c > 0);
                if (a > 0 || b > 0 || c > 0) {
                    first = min(first, p - 1 + (a > 0 ? 0u : b > 0 ? 1u : 2u));
                    last = p - 1 + (c > 0 ? 2u : b > 0 ? 1u : 0u);
                }
                float ab = a + b;
                float x = ab + c;
                #pragma unroll
                for (unsigned d = 1; d < 32; d *= 2) {
                    float prev = __shfl_up_sync(0xffffffff, x, d);
                    if (t >= d) x += prev;
                }
                x += carry;
                float base = __shfl_up_sync(0xffffffff, x, 1);
                if (!t) base = carry;
                if (p <= n) sum[p] = base + a;
                if (p + 1 <= n) sum[p + 1] = base + ab;
                if (p + 2 <= n) sum[p + 2] = x;
                carry = __shfl_sync(0xffffffff, x, 31);
            }
            #pragma unroll
            for (unsigned d = 16; d; d >>= 1)
                {
                    count += __shfl_down_sync(0xffffffff, count, d);
                    first = min(first, __shfl_down_sync(0xffffffff, first, d));
                    last = max(last, __shfl_down_sync(0xffffffff, last, d));
                }
            if (!t) {
                sum[0] = 0;
                total[0] = carry;
                sum[3 * v + 53] = carry;
                positive[0] = count; first_live = first; last_live = last;
            }
        }
        // Lists 1..20 (deuces to sixes) tend to be shorter. Assign them
        // to the warp that also builds the global prefix. Writes are disjoint.
        if (t >= 12) {
            unsigned list = t - 11;
            uint2 s = seg[list];
            const unsigned short *list_ids =
                reinterpret_cast<const unsigned short *>(idx) + (s.y >> 16);
            s.y &= 65535u;
            sum[s.x] = 0;
            unsigned count = 0;
            float x = 0;
            #pragma unroll 4
            for (unsigned k = 1; k <= s.y; ++k) {
                float w = wt[list_ids[k]];
                x += w;
                count += w > 0;
                sum[s.x + k] = x;
            }
            total[list] = x;
            positive[list] = count;
        }
        __syncthreads();

        unsigned retry = 0;
        #pragma unroll 2
        for (unsigned hand = t, bit = 1; hand < h; hand += 64, bit <<= 1) {
            uint4 q = reinterpret_cast<const uint4 *>(query)[hand];
            unsigned a = q.w & 63u, b = (q.w >> 6) & 63u;
            float same = wt[q.w >> 12];
            float value = 0;
            if (q.y && positive[0] + (same > 0) > positive[a] + positive[b]) {
                // Both endpoints are inclusive prefix indices, resolved on the host.
                float raw = total[0] - total[a] - total[b];
                float high = sum[q.x >> 12];
                float high_a = sum[q.y >> 12];
                float high_b = sum[q.z >> 12];
                // For each list: weaker + (weaker or tied) - total = win - loss.
                float diff = (sum[q.x & 4095u] + high) - (sum[q.y & 4095u] + high_a)
                            - (sum[q.z & 4095u] + high_b) - raw;
                // The exact mirror ties. It cancels in diff but needs to be
                // added back once to count compatible mass.
                float legal = raw + same;
                // A tie-only interval contributes exactly zero before and after blockers.
                bool ties = first_live >= (q.x & 4095u) && last_live < (q.x >> 12);
                value = ties ? 0.0f : diff * row.pay;
                if (!ties && (legal < 1e-3f * total[0] || total[0] < 1e-30f ||
                              fabsf(diff) < 8e-6f * total[0])) {
                    retry |= bit;
                    continue;
                }
            }
            dst[hand] = value;
        }

        // Compact exceptional hands within each warp. Each lane scans one
        // opponent per step. Unlike a subtractive rescan the direct sum never
        // includes a blocked hand, even when its mass dominates by 2^100.
        const unsigned lane = t & 31;
        while (unsigned pending = __ballot_sync(0xffffffff, retry != 0)) {
            unsigned owner = __ffs(pending) - 1;
            unsigned hand = __shfl_sync(0xffffffff, t + 64 * (__ffs(retry) - 1), owner);
            uint4 q = reinterpret_cast<const uint4 *>(query)[hand];
            unsigned long long banned = (1ull << ((q.w & 63u) - 1)) |
                                        (1ull << (((q.w >> 6) & 63u) - 1));
            // q.x has the number of strictly weaker hands and the inclusive
            // tie boundary. A carry sentinel exceeds all opponent positions.
            unsigned lo = q.x & 4095u, hi = q.x >> 12;
            double exact = 0;
            for (unsigned i = lane; i < seg[0].y; i += 32) {
                unsigned pos = (idx[i / 3] >> (10 * (i % 3))) & 1023u;
                if (!(masks[pos] & banned)) {
                    int sign = (i < lo) - (i >= hi);
                    exact += (double)wt[pos] * (sign * (double)row.pay);
                }
            }
            #pragma unroll
            for (unsigned d = 16; d; d >>= 1)
                exact += __shfl_down_sync(0xffffffff, exact, d);
            if (!lane) dst[hand] = (float)exact;
            if (lane == owner) retry &= retry - 1;
        }
    }
}
