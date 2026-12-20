        // Three consecutive entries per lane. The odd stride spreads double
        // stores over all bank pairs, and only lane totals need a warp scan.
        if (t < 32) {
            const unsigned n = seg[0].y;
            unsigned count = 0;
            double carry = 0;
            for (unsigned k = 0; k < n; k += 96) {
                unsigned p = k + 3 * t + 1;
                float a = p <= n ? wt[idx[p]] : 0;
                float b = p + 1 <= n ? wt[idx[p + 1]] : 0;
                float c = p + 2 <= n ? wt[idx[p + 2]] : 0;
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
                positive[0] = count;
            }
        }
        // Lists 1..20 (deuces to sixes) tend to be shorter. Assign them
        // to the warp that also builds the global prefix. Writes are disjoint.
        if (t >= 12) {
            unsigned list = t - 11;
            uint2 s = seg[list];
            start[list] = s.x;
            sum[s.x] = 0;
            unsigned count = 0;
            double x = 0;
            #pragma unroll 4
            for (unsigned k = 1; k <= s.y; ++k) {
                float w = wt[idx[s.x + k]];
                x += w;
                count += w > 0;
                sum[s.x + k] = x;
            }
            total[list] = x;
            positive[list] = count;
        }
