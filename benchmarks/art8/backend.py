"""ART8-only GPU adapters. Worker protocol, worker artifacts and CLI stay frozen."""
import inspect
from hashlib import sha256

from fixture import HERE, WORKER, replace_once, require
from game import MIB


def layout(g, t, row, options):
    """Apply the physical turn mapping before selecting the packed representation."""
    if options.iso:
        import iso
        row.update(iso.plan(g, t))
    else:
        t.layouts(g.masks, g.cards)
    packed = sum(max(1, n) for n, *_ in t.infos)
    row.update(groups=len(t.infos), trunk_cells=t.units[0], packed_cells=packed)
    if options.compact:
        import state
        actual = 8 * (t.units[0] + sum(state.words(n) for n, *_ in t.infos))
        t.estimate += actual - t.state
        t.state = actual
        row["storage"] = state.ALGORITHM
        if getattr(options, "g5_conv", False):
            from g5_conv import ALGORITHM
            row["storage"] = ALGORITHM
        elif getattr(options, "g4_schedule", False):
            from g4_schedule import ALGORITHM
            row["storage"] = ALGORITHM
        elif getattr(options, "g3_convergence", False):
            from g3_convergence import ALGORITHM
            row["storage"] = ALGORITHM
        elif getattr(options, "g2_dcfr", False):
            from g2_dcfr import ALGORITHM
            row["storage"] = ALGORITHM
    else:
        row["storage"] = "fp32"
    if getattr(options, "g6_align", False):
        import g6_align
        g6_align.layout(g, t, row)
    if getattr(options, "g6_mem", False):
        import g6_mem
        g6_mem.layout(g, t, row)
    if getattr(options, "g3_terminal", False):
        import g3_terminal
        g3_terminal.layout(g, t, row)
    row.update(plan_bytes=t.estimate, state_bytes=t.state, plan_mib=t.estimate / MIB)
    require(0 < t.state <= t.estimate, "invalid storage plan")


def showdown_image(g, options):
    from emit import compile_source
    if options.river:
        source = (HERE / "river.cu").read_text("utf8")
        if options.g3_scan:
            import g3_scan
            source = g3_scan.source(source)
        if options.g3_terminal:
            import g3_terminal
            source = g3_terminal.source(source)
        if options.g4_river:
            import g4_river
            source = g4_river.source(source)
        if options.g5_river:
            import g5_river
            source = g5_river.source(source, g)
        if options.g6_river:
            import g6_river
            source = g6_river.source(source, g)
        source = f"#define RIVER_WIDTH {max(g.widths)}\n" + source
    else:
        # Preserve the W2 prefix scan and the measured pre-G1 payout math.
        w2 = (WORKER / "kernels/showdown_w2.cu").read_text("ascii")
        prefix = w2[:w2.index("template<unsigned count, bool split>")]
        source = replace_once(prefix, ("float pay;", "float pay, half_fee;"),
                              ("== 12", "== 16"), ("cached_width = 671", "cached_width = 800"))
        source += "\n" + (HERE / "baseline.cuh").read_text("ascii")
    return compile_source(source, options.nvrtc).encode("ascii")


def solver_class(options):
    import training
    # Fold winner pays rake on matched bets. At showdown use net * (P-R)/2
    # minus compatible mass * R/2, which also charges each tie half the fee.
    source = replace_once(inspect.getsource(training.Solver),
        ("z = n.amount / factor", "fee = min(300.0, n.amount * 0.1)\n            z = n.amount / factor"),
        ('"<IIf", i, ranks[n.card], z', '"<IIff", i, ranks[n.card], (n.amount-fee/2)/factor, fee/(2*factor)'),
        ("-z if n.seat == s else z, dead", "-z if n.seat == s else (n.amount-fee)/factor, dead"),
        ("len(shows) // 12", "len(shows) // 16"),
        ("abs(ev + ip) < 0.0005", "-3.0005 <= ev + ip < 0.0005"),
        ("half_pct=(br + ib) * 5000", "half_pct=(br - ev + ib - ip) * 5000"))
    names = vars(training).copy()
    if options.compact:
        from state import words
        names["bank_words"] = words
        for table in ("reg", "avg"):
            source = replace_once(source, (
                f"self.{table}.append(d.zeros(max(n, 1)))",
                f"self.{table}.append(d.zeros(bank_words(n)))"))
    if options.iso:
        import iso
        source = iso.adapt(source)
    if options.fusion:
        import g2_fusion
        g2_fusion.bind(names)
        source = g2_fusion.adapt(source)
        if options.prune:
            import g2_prune
            g2_prune.bind(names)
            source = g2_prune.adapt(source)
    if options.g3_terminal:
        import g3_terminal
        g3_terminal.bind(names)
        source = g3_terminal.adapt(source)
    if options.g4_update:
        import g4_update
        g4_update.bind(names)
        source = g4_update.adapt(source)
    if options.g5_reach:
        import g5_reach
        g5_reach.bind(names)
        source = g5_reach.adapt(source)
    if options.g6_align:
        import g6_align
        source = g6_align.adapt(source)
    if options.g6_mem:
        import g6_mem
        g6_mem.bind(names)
        source = g6_mem.adapt(source)
    if options.g6_river:
        import g6_river
        source = g6_river.adapt(source)
    exec(source, names)
    return names["Solver"]


def make_engine(g, ranks, monitor, driver, options, row):
    import discount
    import training
    import w3_discount
    from driver import U

    if options.g6_fp32:
        from g6_fp32 import image
    elif options.g5_conv:
        from g5_conv import image
    elif options.g4_schedule:
        from g4_schedule import image
    elif options.g3_convergence:
        from g3_convergence import image
    elif options.g2_dcfr:
        from g2_dcfr import image
    elif options.compact:
        from state import image
    else:
        image = w3_discount.image
    if options.g4_river:
        import g4_river
        ranks = g4_river.pack(g, ranks, row)
    if options.g5_river:
        import g5_river
        ranks = g5_river.pack(g, ranks, row)
    kernel = showdown_image(g, options)
    row["showdown_sha256"] = sha256(kernel).hexdigest()
    row["packed_sha256"] = sha256(image(WORKER / "kernels/packed.ptx")).hexdigest()
    row["trunk_sha256"] = sha256(image(WORKER / "kernels/resident-river-cfr-plus.ptx")).hexdigest()

    class ArtEngine(training.Engine):
        batch_rows = 1024

        def showdown_jobs(self, seat, val, reach, desc, count, **kwargs):
            h, v = self.widths[seat], self.widths[1-seat]
            return [self.d.invocation(
                self.fused, 64, min(count-lo, self.batch_rows), val, reach, *self.lookup[seat],
                U(h), U(v), training.ptr(desc, lo*16), self.fold_args[seat][0])
                for lo in range(0, count, self.batch_rows)]

    # The worker imports discount.image when building the engine only.
    original = discount.image
    try:
        discount.image = image
        engine = ArtEngine(g, ranks, monitor, driver, dcfr=True)
    finally:
        discount.image = original
    module = engine.d.module_data(kernel)
    engine.fused = engine.d.function(module, "showdown")
    if options.g6_river:
        engine.fused_train = engine.d.function(module, "showdown_train")
    if options.iso and row["groups"] < 49:
        import iso
        engine.iso_image = iso.image(options.nvrtc)
        row["iso_sha256"] = sha256(engine.iso_image).hexdigest()
    if options.graph:
        import g2_graph
        g2_graph.prepare(engine, options, row)
    if options.fusion:
        import g2_fusion
        g2_fusion.prepare(engine, options, row)
    if options.g3_terminal:
        import g3_terminal
        g3_terminal.prepare(engine, options, row)
    if options.g4_update:
        import g4_update
        g4_update.prepare(engine, options, row)
    return engine
