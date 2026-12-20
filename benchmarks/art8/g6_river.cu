                // All positive opponents fall within the tie interval. Removing
                // blockers cannot change the outcome. Only the rake remains.
                bool ties = first_live >= (q.x & 4095u) && last_live < (q.x >> 12);
                value = ties ? -legal * row.half_fee : diff * row.pay - legal * row.half_fee;
                // A near-zero legal fraction amplifies prefix errors. Also
                // retry near-cancelling win/loss or raked payouts and tiny reaches.
                if (legal < 1e-3f * total[0] || total[0] < 1e-30f ||
                    (ties ? legal < 0.25f * total[0] : fabsf(diff) < 8e-6f * total[0]) ||
                    fabsf(value) < 8e-6f * row.pay * total[0]) {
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
                    exact += (double)wt[pos] * (sign * (double)row.pay - row.half_fee);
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
