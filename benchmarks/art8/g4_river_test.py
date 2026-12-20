"""CPU differential check of packed ART8 lookups against direct pair payouts."""
from array import array
from struct import iter_unpack
from unittest.mock import patch

from fixture import baseline, require
from g4_river import _tables
import river_probe


def check(h, v):
    # Capture the physical masks used for this synthetic score table. The
    # independent pair oracle and its legal-mass stress rows remain unchanged.
    with patch.object(river_probe, "tables", wraps=river_probe.tables) as tables:
        data, truth = river_probe.fixture(h, v, 12)
        hands, opp, _ = tables.call_args.args
    reach, *cols, rows, _ = data
    ids, meta, query = _tables(hands, opp, cols)
    words = (v + 2) // 3 + v + 26
    triples = memoryview(ids).cast("I")
    singles = memoryview(ids).cast("H")
    seg = memoryview(meta).cast("I")
    q = memoryview(query).cast("I")
    checked = retries = 0
    for slot, board, pay, fee in iter_unpack("<IIff", rows):
        pending = {i for i in range(h) if slot*h+i in truth}
        weights = list(reach[slot*v:(slot+1)*v]) + [0.]
        for _ in range(v+1):
            prefix = [0.] * (3*v + 54)
            total, positive = [], []
            for card in range(53):
                j = 2 * (53*board + card)
                base, info = seg[j:j+2]
                count = 0
                for i in range(info & 65535):
                    if card:
                        pos = singles[2*board*words + (info >> 16) + i + 1]
                    else:
                        pos = (triples[board*words + i//3] >> (10*(i%3))) & 1023
                    count += weights[pos] > 0
                    prefix[base+i+1] = prefix[base+i] + weights[pos]
                total.append(prefix[base + (info & 65535)])
                positive.append(count)
            prefix[-1] = total[0]
            for i in tuple(pending):
                j = 4 * (board*h + i)
                x, y, z, m = q[j:j+4]
                a, b, same = m & 63, (m >> 6) & 63, weights[m >> 12]
                value = 0.
                if y and positive[0] + (same > 0) > positive[a] + positive[b]:
                    raw = total[0] - total[a] - total[b]
                    if raw + same < 3e-5 * total[0]:
                        continue
                    win, left, right = [prefix[u & 4095] + prefix[u >> 12] for u in (x, y, z)]
                    value = (win - left - right - raw)*pay - (raw + same)*fee
                expected, norm = truth[slot*h+i]
                got = array("f", [value])[0]
                require(abs(got-expected) <= 1.5e-7*norm + 2**-149,
                        f"{h}/{v} row {slot} hand {i}: {got} vs {expected}")
                checked += 1
                pending.remove(i)
            if not pending:
                break
            retries += 1
            weights = [0 if w > 6e-5*total[0] else w for w in weights]
    require(checked == len(truth), "unfinished retry")
    return checked, retries


if __name__ == "__main__":
    cases = [(1, 1), (5, 8), (800, 800)]
    cases.extend((int(r["OOP"]), int(r["IP"])) for r in baseline().values())
    for h, v in cases:
        for x, y in dict.fromkeys(((h, v), (v, h))):
            print(x, y, *check(x, y))
