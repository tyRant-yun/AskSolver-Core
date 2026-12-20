"""G2 packed reach. Keep the worker's bank substitution for frozen evaluation."""
from hashlib import sha256

from fixture import HERE, replace_once, require


def _parents(edges):
    """Collapse a depth's contiguous edge runs. Slot zero denotes pass-through."""
    out = []
    i = 0
    while i < len(edges):
        parent, _, action, _, packed = edges[i:i + 5]
        n = packed & 255
        require(2 <= n <= 4, "unsupported G2 action count")
        end = i + n * 5
        children = edges[i + 1:end:5]
        require(len(children) == n and edges[i:end:5] == [parent] * n
                and edges[i + 4:end:5] == [packed] * n
                and edges[i + 2:end:5] == ([0xffffffff] * n if action == 0xffffffff
                                           else list(range(n))), "unexpected edge run")
        slot = 0 if action == 0xffffffff else (packed >> 8) + 1
        out.extend([parent, slot << 8 | n, *children, *([0] * (4 - n))])
        i = end
    return out


def bind(names):
    names["fusion_parents"] = _parents


def adapt(src):
    edits = [
        ("block(f),", "block(fusion_parents(f) if g else f),"),
        ("block(o),", "block(fusion_parents(o) if g else o),"),
        ("len(f) // 5,", "len(r) // 4 if g else len(f) // 5,"),
    ]
    for desc in ("f", "o"):
        edits.append((f"ne, {desc}, 5, lambda", f"ne, {desc}, 6 if g else 5, lambda"))
    return replace_once(src, *edits)


def prepare(engine, options, row):
    from emit import compile_source

    source = (HERE / "g2_fusion.cu").read_text("ascii")
    if getattr(options, "g6_fp32", False):
        import g6_fp32
        source = g6_fp32.forward(source)
    else:
        require(options.compact, "G2 fusion requires E6M9")
    code = compile_source(source, options.nvrtc)
    image = code.encode("ascii")
    row["fusion_sha256"] = sha256(image).hexdigest()
    module = engine.d.module_data(image)
    engine.packed_propagate = engine.d.function(module, "reach_train")
    engine.packed_avg_propagate = engine.d.function(module, "reach_avg")
    if options.prune:
        engine.pruned_own = engine.d.function(module, "pruned_own")
