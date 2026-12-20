"""Fuse the packed training reduction and update. Keep frozen jobs untouched."""
from hashlib import sha256

from fixture import HERE, replace_once, require


def _train(solver, seat, group, back):
    # All terms have finished reading opponent reach. Own propagation has
    # now consumed the old policy for every depth. Each mapper slot has
    # disjoint cells and one owner. No shallower reduction reads them.
    e = solver.e
    for job in back:
        fn, _, count, args, _ = job
        if fn is e.packed_reduce_level:
            val, _, rows, edges, reg, width, _, _, inverse, mapper, _ = args
            yield e.d.invocation(e.reduce_update, e.widths[seat], count,
                                 val, rows, edges, reg, solver.avg[group], solver.own[seat],
                                 width, inverse, mapper, solver.ctr)
        else:
            yield job  # Chance reduction and turn-to-flop collection.


def bind(names):
    names["packed_train"] = _train


def adapt(src):
    return replace_once(src,
        ("# Opponent reach is dead after value reduction. Own reach may now reuse it.",
         "# All terminal jobs precede own propagation in each packed group."),
        ("seq.extend(f + t + b + o + u)",
         "seq.extend(f + t + o)\n                seq.extend(packed_train(self, s, k + 1, b))"),
        ("if mine:\n                    up.extend", "if mine and not g:\n                    up.extend"),
        ("if mine:\n                        kids.append", "if mine and not g:\n                        kids.append"))


def source(options):
    import state
    require(options.g2_dcfr and options.g3_terminal, "G4 update requires G3 engineering")
    prefix = [f"#define {name} {getattr(state, name)}u" for name in
              ("BIAS", "REGRET_STEP", "AVERAGE_STEP", "ARITY_STEP", "ACTION_STEP")]
    if getattr(options, "g5_conv", False):
        import g5_conv
        prefix.append(g5_conv.cuda())
    elif getattr(options, "g4_schedule", False):
        import g4_schedule
        prefix.append(g4_schedule.cuda())
    else:
        prefix.append("__device__ __forceinline__ float adjust_average(float, float r) { return r; }")
    src = "\n".join(prefix) + "\n" + (HERE / "g4_update.cu").read_text("ascii")
    if getattr(options, "g5_reach", False):
        import g5_reach
        src = g5_reach.update(src)
    if getattr(options, "g6_mem", False):
        import g6_mem
        src = g6_mem.update(src)
    if getattr(options, "g6_fp32", False):
        import g6_fp32
        src = g6_fp32.update(src)
    return src


def prepare(engine, options, row):
    from emit import compile_source
    image = compile_source(source(options), options.nvrtc).encode("ascii")
    row["update_sha256"] = sha256(image).hexdigest()
    engine.reduce_update = engine.d.function(engine.d.module_data(image), "reduce_update")
