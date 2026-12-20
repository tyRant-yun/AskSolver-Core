"""Full physical CPU best response. Keep at most one decoded bank in flight per thread."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import subprocess
import sys

import numpy as np

from fixture import HERE, ROOT, game, replace_once, require

sys.path.insert(0, str(HERE.parent / "sizing"))
import evaluate as ev
from compile import FLAGS
from menus import digest


def build():
    """Reuse the independent sizing evaluator with matched-pot rake."""
    source = (HERE.parent / "sizing/response.cpp").read_text("utf8")
    source = replace_once(source,
        ("if (direct) {", """const double fee=std::min(300.,n.pay2/20.);
        if (fold && n.actor!=hero) scale-=fee;
        if (direct) {"""),
        ("scale*opp[b.i]*(fold?1:(a.rank>b.rank)-(a.rank<b.rank))",
         "opp[b.i]*(fold?scale:(a.rank>b.rank?scale-fee:(a.rank<b.rank?-scale:-fee/2)))"),
        ("Mass below, above;", """Mass below, above, all;
            for(auto b:them) all.add(b,opp[b.i]);
            scale-=fee/2;"""),
        ("result[a.i]=scale*below.excluding(a);", """int j=same[hero][a.i];
                double legal=all.excluding(a)+(j<0 ? 0 : opp[j]);
                result[a.i]=scale*below.excluding(a)-fee*legal/2;"""))
    folder = ROOT / "target/art8" / sha256(source.encode()).hexdigest()[:16]
    folder.mkdir(exist_ok=True, parents=True)
    ev.SRC, ev.DLL, ev.STAMP = (folder / name for name in ("response.cpp", "response.dll", "response.sha256"))
    if not ev.STAMP.exists():
        ev.SRC.write_text(source, encoding="utf8")
        subprocess.run(["g++", *FLAGS, ev.SRC, "-o", ev.DLL], check=True)
        ev.STAMP.write_text(digest(ev.SRC) + " " + digest(ev.DLL))
    require(ev.SRC.read_text("utf8") == source, "unexpected CPU evaluator")


def fold(g, node, reach, seat):
    value = -node.amount if node.seat == seat else node.amount - min(.1 * node.amount, 300.)
    return np.array(game.compatible(g.masks[seat], g.masks[1-seat], reach[1-seat])) * value


def physical(g, t, solver, args, index):
    from driver import P, Q, Z, call
    k = t.iso.indices[index] if args.iso else index
    aligned = getattr(args, "g6_align", False)
    cells = (t.aligned_infos if aligned else t.infos)[k][0]
    encoded = np.empty(cells, dtype="<u2" if args.compact else "<f4")
    call("cuMemcpyDtoH_v2", [P, Q, Z], P(encoded.ctypes.data), solver.avg[k + 1], encoded.nbytes)
    if aligned:
        import g6_align
        encoded = g6_align.restore(t, k, encoded)
        cells = t.infos[k][0]
    if args.compact:
        from state import decode
        encoded = np.frombuffer(decode(memoryview(encoded).cast("B"), cells), dtype=np.float32)
    if args.iso:
        import iso
        return iso.expand(g, t, index, encoded)
    return encoded


def replay(g, t, solver, args, record):
    """Recompute both seats, independently traversing all 49 x 48 physical runouts."""
    build()
    policies = ev.top_policy(t, np.asarray(solver.e.pull(solver.avg[0], t.units[0])))
    reach = ev.flop_reach(t, g.weights, policies)
    flags = {i: [1] * len(n.edges) for i, n in enumerate(t.trunk + t.group) if n.kind == "d"}
    bank = ev.Bank(g, t, flags, reach, [1, 1, 1], False)
    total = None
    pending = []
    with ThreadPoolExecutor(4) as pool:
        for index in range(52):
            if index < 49:
                solver.e.monitor.check()
                raw = physical(g, t, solver, args, index)
                pending.append(pool.submit(bank, g.cards[index], raw))
                del raw
            if index >= 3:
                part, _ = pending.pop(0).result()
                if total is None:
                    total = part
                else:
                    for x, y in zip(total, part, strict=True):
                        x += y
    scale = 100 * game.joint(g.masks, g.weights)
    results = dict(ev=[], br=[])
    saved = ev.fold
    try:
        ev.fold = fold
        for s in range(2):
            value, best, *_ = ev.flop_response(s, g, t, policies, reach, flags, [1, 1, 1],
                                                bank.front, total[s] / 45., scale, False)
            results["ev"].append(value)
            results["br"].append(float(best[0]))
    finally:
        ev.fold = saved
    results["half"] = (sum(results["br"]) - sum(results["ev"])) * 5000 / g.pot
    results["max_error_bb"] = max(abs(x - y) for k in ("ev", "br")
                                  for x, y in zip(record[k], results[k], strict=True))
    return results
