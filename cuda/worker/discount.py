"""Opt-in alternating DCFR(1.5, 0, 2). Same resident FP32 banks as CFR+.

Only derive from the bundled PTX. Generation is deterministic and guarded by
instruction counts. Accumulator at t equals sum_i (i/t)^2 reach_i * policy_i.
Regret signs are preserved and clipped only when forming the current policy.
"""
from game import check


def image(path):
    code = path.read_text(encoding="ascii")
    before = after = ""
    if path.stem == "packed":
        code, marker, tail = code.partition(".visible .entry avg_propagate(")
        check(marker, "missing average kernels")
        after = marker + tail
    elif path.stem == "resident-river-cfr-plus":
        head, marker, code = code.partition(".visible .entry update_cfr_plus_counter(")
        check(marker, "missing counter")
        before = head + marker
    elif path.stem != "resident-river-traverse":
        return path.read_bytes()

    def edit(old, new, count=1):
        nonlocal code
        check(code.count(old) == count, "DCFR instruction mismatch: " + old)
        code = code.replace(old, new)

    traversal = path.stem != "resident-river-cfr-plus"
    update = path.stem != "resident-river-traverse"
    add = "add.rn.f32 %sum,%sum,%one_action;"
    edit(add, "max.f32 %one_action,%one_action,0f00000000;\n " + add, 2*traversal + update)
    if traversal:
        for f, d in (("f1","d8"), ("f4","d13")):
            load = f"ld.global.f32 %{f}, [%{d}];"
            edit(load, load + f"\n max.f32 %{f},%{f},0f00000000;")
    if update:
        # f12 = t^1.5 / (t^1.5 + 1), f14 = ((t-1)/t)^2.
        edit("mul.rn.f32 %f3,%f2,%f0;", """
 mov.f32 %f3,%f2;
 sqrt.rn.f32 %f12,%f0;
 mul.rn.f32 %f12,%f12,%f0;
 add.rn.f32 %f13,%f12,0f3f800000;
 div.rn.f32 %f12,%f12,%f13;
 sub.rn.f32 %f14,%f0,0f3f800000;
 div.rn.f32 %f14,%f14,%f0;
 mul.rn.f32 %f14,%f14,%f14;
 .reg .pred %nonneg;
""")
        edit("@%positive div.rn.f32 %f7,%f5,%sum;", """
 max.f32 %f7,%f5,0f00000000;
 @%positive div.rn.f32 %f7,%f7,%sum;""")
        edit("max.f32 %f10,%f9,0f00000000;", """
 setp.ge.f32 %nonneg,%f9,0f00000000;
 selp.f32 %f15,%f12,0f3f000000,%nonneg;
 mul.rn.f32 %f10,%f9,%f15;
 mul.rn.f32 %f6,%f6,%f14;""")
    return (before + code + after).encode("ascii")
