"""Fixed research schedules. 'target' is in percent, e.g. .035 means .035%."""

from menus import check


def schedule(limit, checkpoints=(), target=None):
    args = ["--dcfr", "--rounds", str(limit)]
    check(all(0 < x < limit for x in checkpoints), "checkpoint outside schedule")
    if checkpoints:
        args += ["--checkpoints", ",".join(map(str, checkpoints))]
    if target is not None:
        args += ["--target-half-pct", str(target)]
    return args


SCOUT = schedule(256, [128, 192])
SOLVE = schedule(768, [256, 384, 512, 640], 0.035)
REFERENCE = schedule(1536, [128, 192, 256, 384, 512, 768, 1024, 1280])
# The same schedule is applied to all unilateral restrictions of a board.
DEEP = schedule(2048, [384, 512, 768, 1024, 1280, 1536, 1792], 0.006)
TRANSFER = schedule(1280, [384, 512, 768, 1024], 0.016)
