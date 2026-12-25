// River policy codec. Binary range coder with one model per physical board.
// A positive probability always has a positive code, including sub-grid mass.
#include <cmath>
#include <limits>

namespace {
using Byte = unsigned char;
struct Range {
    Byte* data;
    int limit, pos = 0;
    bool reading;
    unsigned range = ~0u, code = 0, pending = 1, saved = 0;
    std::uint64_t low = 0;
    // Probabilities of zero in units of 1/4096.
    vector<unsigned short> prob = vector<unsigned short>(65536, 2048);

    Byte get() {
        require(pos < limit);
        return data[pos++];
    }
    void shift() {
        unsigned carry = unsigned(low >> 32);
        if (carry || unsigned(low) < 0xff000000u) {
            do {
                require(pos < limit);
                data[pos++] = Byte(saved + carry);
                saved = 255;
            } while (--pending);
            saved = unsigned(low) >> 24;
        }
        ++pending;
        low = unsigned(low) << 8;
    }
    int bit(int ctx, int value) {
        auto& p = prob[ctx];
        unsigned split = (range >> 12) * p;
        if (reading) value = code >= split;
        if (value) {
            if (reading) code -= split;
            else low += split;
            range -= split;
            if (ctx) p -= p >> 5;
        } else {
            range = split;
            if (ctx) p += (4096 - p) >> 5;
        }
        if (range < (1u << 24)) {
            range <<= 8;
            if (reading) code = (code << 8) | get();
            else shift();
        }
        return value;
    }
    int number(int ctx, int bits, int x) {
        int prefix = 1;
        for (int j = bits-1; j >= 0; --j)
            prefix = 2 * prefix + bit(ctx ? ctx + prefix : 0, (x >> j) & 1);
        return prefix - (1 << bits);
    }
};
} // namespace

extern "C" __declspec(dllexport) int policy_codec(
    int a, int b, int count, int length, int standard, int reading, int limit,
    const Node* nodes, const Mask* masks, Mask dead, float* policy, Byte* data, double* errors) {
    try {
        // Values 0 and 1 are the original Compact and Standard streams.
        // The new Compact stream carries a deterministic tie-break suit order.
        const bool adaptive = standard >= 2;
        const int permutation = standard >> 2;
        standard &= 1;
        auto cardKey = [permutation](int c) {
            return (c & ~3) | ((permutation >> (2 * (c & 3))) & 3);
        };
        Range rc{data, limit, 0, bool(reading)};
        if (reading) for (int j = 0; j < 5; ++j) rc.code = (rc.code << 8) | rc.get();
        vector<int> live[2];
        for (int s : {0,1}) {
            const Mask* m = masks + (s ? a : 0);
            vector<std::pair<unsigned, int>> order;
            for (int i = 0; i < (s ? b : a); ++i)
                if (!(m[i] & dead)) {
                    int key = 0;
                    if (adaptive) {
                        int x = cardKey(std::countr_zero(m[i]));
                        int y = cardKey(63-std::countl_zero(m[i]));
                        key = std::min(x,y)*52 + std::max(x,y);
                    }
                    order.emplace_back(strength(dead | m[i]), key*2048+i);
                }
            std::sort(order.begin(), order.end());
            for (auto [rank, i] : order) live[s].push_back(i % 2048);
        }
        int used = 0;
        for (int j = 0; j < count; ++j) {
            const auto& n = nodes[j];
            if (n.kind != 'd') continue;
            const int k = n.count, w = n.actor ? b : a;
            require(k >= 1 && k <= 16 && used <= length-k*w);
            float* row = policy + used;
            used += w*k;
            // Scale wider menus so even the reconstructed maximum stays
            // within the absolute frequency budget.
            const double scale = (standard ? 22000. * 512 : 22000.) *
                                 (k <= 5 ? 1 : 2);
            const int lowBits = 7 + (standard ? 9 : 0) + (k > 5);
            int last[16]{}, prev = 0, status = 0;
            for (int i : live[n.actor]) {
                double p[16]{}, total = 0;
                int q[16]{}, main = 0;
                bool uniform = true;
                int nonzero = 0;
                if (!reading) {
                    for (int h = 0; h < k; ++h) {
                        p[h] = row[h*w+i];
                        total += p[h];
                        nonzero += int(p[h]!=0);
                        if (p[h] > p[main]) main = h;
                        if (p[h] != p[0]) uniform = false;
                    }
                    // Uniform rows are directly coded below; no q values are consumed.
                    // A finite positive pure row normalizes exactly to a unit vector.
                    if (!uniform) {
                        if (nonzero == 1 && std::isfinite(total) && total > 0) {
                            for (int h = 0; h < k; ++h) p[h] = h == main ? 1. : 0.;
                        } else for (int h = 0; h < k; ++h) {
                            p[h] = total ? p[h]/total : 1./k;
                            if (h != main && p[h]) q[h] = std::max(1, int(std::sqrt(p[h])*scale+.5));
                        }
                    }
                }
                int ctx = k * 64 + status * 16;
                if (rc.bit(ctx + 1, uniform)) {
                    for (int h = 0; h < k; ++h) row[h*w+i] = 1.f;
                    status = 1;
                    continue;
                }
                bool repeat = prev == main && std::equal(q, q+k, last);
                if (rc.bit(ctx + 2, repeat)) {
                    main = prev;
                    std::copy_n(last, k, q);
                    status = 2;
                } else {
                    main = rc.number(2048 + k*256 + prev*16, std::bit_width(unsigned(k-1)), main);
                    require(main < k);
                    for (int h = 0; h < k; ++h) if (h != main) {
                        int context = ((std::min(k,5)-2)*3 + std::min(h,2))*16 +
                                      std::min(last[h] >> (lowBits+3), 15);
                        if (adaptive && rc.bit(34000 + context*2 + (last[h] == 0), q[h] == 0)) {
                            q[h] = 0;
                            continue;
                        }
                        int high = rc.number(8192 + context*128, 7, q[h] >> lowBits);
                        int model = adaptive && high < 8 ? 35000 + high*256 : 0;
                        q[h] = (high << lowBits) | rc.number(model, lowBits, q[h]);
                    }
                    prev = main;
                    std::copy_n(q, k, last);
                    status = 0;
                }
                double remaining = 1;
                for (int h = 0; h < k; ++h) if (h != main) {
                    double x = q[h] / scale;
                    row[h*w+i] = float(x*x);
                    remaining -= row[h*w+i];
                }
                require(remaining > 0);
                row[main*w+i] = float(remaining);
                if (!reading) {
                    double sum = 0, norm = 0;
                    for (int h = 0; h < k; ++h) sum += row[h*w+i];
                    for (int h = 0; h < k; ++h) {
                        double x = row[h*w+i] / sum;
                        require((x > 0) == (p[h] > 0));
                        errors[0] = std::max(errors[0], std::abs(x - p[h]));
                        norm += x;
                    }
                    errors[1] = std::max(errors[1], std::abs(norm - 1));
                }
            }
        }
        require(used == length);
        if (!reading) for (int j = 0; j < 5; ++j) rc.shift();
        else require(rc.pos == limit);
        return rc.pos;
    } catch (...) {
        return -1;
    }
}
