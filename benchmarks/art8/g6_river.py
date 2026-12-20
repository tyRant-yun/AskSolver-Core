"""G6: FP32 training prefixes with direct FP64 retries. Frozen jobs keep G4."""
from pathlib import Path

from fixture import replace_once, require


def adapt(src):
    # Keep the original job and its parameter array alive in the frozen list.
    # The G4 lookup embeds hero data. Reuse that last argument for the masks
    # of physical opponents, in the same order as their reach vector.
    return replace_once(src, ("seq.extend(f + t + o)", """train_terms = [
                    d.invocation(e.fused_train, 64, job[2], *job[3][:-1], e.hand[1 - s])
                    if job[0] is e.fused else job for job in t
                ]
                seq.extend(f + train_terms + o)"""))


def source(src, g):
    require(max(g.widths) <= 800, "G6 retry mask width")
    start = 'extern "C" __global__ void showdown('
    end = "                if (legal < 3e-5 * total[0])"
    require(src.count(start) == src.count(end) == 1, "unexpected G4 showdown")
    train = src[src.index(start):src.index(end)]
    train = replace_once(train,
        ("void showdown(", "void showdown_train("),
        ("const unsigned *__restrict__ hero)", "const unsigned long long *__restrict__ masks)"),
        ("""    // Each bit marks a hero that still needs a result in a subsequent pass.
    unsigned pending = ~0u;
    do {""", "    {"),
        ("            if (!(pending & bit)) continue;\n", ""),
        ("double ab = (double)a + b;", "double ab = a + b;"),
        ("unsigned positive[53];", "unsigned positive[53], first_live, last_live;"),
        ("unsigned count = 0;\n            double carry",
         "unsigned count = 0, first = n, last = 0;\n            double carry"),
        ("count += (a > 0) + (b > 0) + (c > 0);", """
                count += (a > 0) + (b > 0) + (c > 0);
                if (a > 0 || b > 0 || c > 0) {
                    first = min(first, p - 1 + (a > 0 ? 0u : b > 0 ? 1u : 2u));
                    last = p - 1 + (c > 0 ? 2u : b > 0 ? 1u : 0u);
                }"""),
        ("count += __shfl_down_sync(0xffffffff, count, d);", """{
                    count += __shfl_down_sync(0xffffffff, count, d);
                    first = min(first, __shfl_down_sync(0xffffffff, first, d));
                    last = max(last, __shfl_down_sync(0xffffffff, last, d));
                }"""),
        ("positive[0] = count;", "positive[0] = count; first_live = first; last_live = last;"))
    # The original kernel is emitted unchanged and remains the sole EV/BR path.
    return src + "\n" + train.replace("double", "float") + Path(__file__).with_suffix(".cu").read_text("ascii")
