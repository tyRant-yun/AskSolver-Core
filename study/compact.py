"""Compact CPU frozen-policy bridge. No training, archive codec or product routing."""
from contextlib import contextmanager
from hashlib import file_digest, sha256
from itertools import chain
from time import perf_counter

import numpy as np

from cuda.worker import game
from . import blocks, rlp
from .model import Game, Node
from .public_tree import VERSION, DIRECT, study_game, study_tree
from .store import open_study
from .stream import _shapes
from .stream_eval import evaluate


def geometry(frame):
    if len(frame) > 256 * 1024 or not frame.endswith(b"\n"):
        raise ValueError("bad input length")
    header, board, pot, stack, minimum, left, right, *menus = frame.decode("ascii").splitlines()
    if header != "riverline-flop-capacity/1" or len(menus) != 3:
        raise ValueError("unexpected frame")
    ranges = []
    for side in (left, right):
        pairs = [entry.split(":") for entry in side.split(",")]
        weights = {k: float(v) for k, v in pairs}
        if len(weights) != len(pairs) or not all(x > 0 for x in weights.values()):
            raise ValueError("invalid range")
        ranges.append(weights)
    skip = len(board.split(",")) - 3
    if not 0 <= skip <= 2 or menus[:skip] != ["-"]*skip:
        raise ValueError("unexpected prior street")
    g = study_game(dict(format=DIRECT if skip else VERSION, board=board.split(","), ranges=ranges,
                        pot=int(pot), stack=int(stack), minBet=int(minimum),
                        streetMenus=dict(zip(game.STREETS[skip:], menus[skip:]))))
    return g, study_tree(g)


def witness(tree, path):
    digest = sha256()
    with path.open("rb") as fp:
        for i, n in enumerate(chain(tree.trunk, tree.group)):
            if n.kind == "d":
                fields = ["d", n.seat, n.amount, *(k for k, _ in n.edges)]
            elif n.kind == "f":
                fields = ["f", n.seat, int(2*n.amount)]
            elif n.kind == "c":
                fields = ["c", n.amount]
            else:
                fields = ["s", int(2*n.amount)]
            line = fp.readline(1024)
            if line != (" ".join(map(str, fields)) + "\n").encode():
                raise ValueError(f"public topology mismatch at template node {i}")
            digest.update(line)
        if fp.read(1):
            raise ValueError("trailing template nodes")
    return digest.hexdigest()


def metadata(g, tree, provenance):
    board = tuple(g.spec["board"])
    root = Node(board, (0., 0.))
    source = dict(provenance, backend="compact-cpu", algorithm="compact-dcfr/2",
                  prefix=[], absoluteReach=1., nodes=tree.nodes, sourceBoard=board,
                  contextId=rlp._digest({k: v for k, v in g.spec.items() if k != "board"}))
    source.pop("manifestSha256", None)
    source["manifestSha256"] = rlp._digest(source)
    identity = Game(root, g.pot / 100, g.hands, g.weights, source)
    return dict(gameId=identity.identity(), contextId=rlp._digest([source["contextId"], []]),
                provenance=source, currency="bb", spec=g.spec,
                game=dict(board=board, potBb=identity.pot, paidBb=root.paid,
                          hands=g.hands, weights=g.weights),
                scope="complete-tree", mode="fixed-policy", analysis="riverline-policy-evaluation/2",
                storage=blocks.FORMAT, strategyEncoding="raw-average-fp32",
                units=dict(amount="cbb", ev="display-bb", quality="centred-bb",
                           frequency="fraction", equity="fraction"),
                capabilities=["strategy", "eq", "ev", "actionEv", "reports"])


@contextmanager
def source(frame, folder, provenance):
    """Common (game, tree, identity, top, banks) producer, scoped to one frozen job."""
    g, tree = geometry(frame)
    digest = witness(tree, folder / "topology.tsv")
    if len(g.board) == 3:
        tree.layouts(g.masks, g.cards)
    path = folder / "policy.f32"
    if path.stat().st_size != 4 * (tree.turn_cells + tree.river_cells):
        raise ValueError("invalid policy length")
    with path.open("rb") as fp:
        frozen = file_digest(fp, "sha256").hexdigest()
        pins = dict(inputSha256=sha256(frame).hexdigest(), topologySha256=digest, policySha256=frozen)
        if any(provenance.get(key, val) != val for key, val in pins.items()):
            raise ValueError("frozen source identity mismatch")
        fp.seek(0)
        raw = np.fromfile(fp, "<f4", count=tree.units[0])
        top = np.concatenate([raw[n.offset:n.offset+len(n.edges)*tree.widths[n.seat]]
                              for n in tree.trunk if n.kind == "d"])
        meta = metadata(g, tree, dict(provenance, **pins))
        shapes = tuple(_shapes(tree))

        def banks():
            producer = evaluate
            if len(g.board) != 3:
                from .remaining import evaluate_current
                producer = evaluate_current
            for group, values, strategy, actions in producer(fp, g, tree):
                for data, shape in zip((values, strategy, actions), shapes[int(bool(group))]):
                    if data.shape != shape or not np.isfinite(data).all():
                        raise ValueError("invalid evaluation")
                if group == 0 and not np.array_equal(top, strategy):
                    raise ValueError("root order mismatch")
                yield group, values, strategy, actions
                del data, values, strategy, actions
            fp.seek(0)
            if file_digest(fp, "sha256").hexdigest() != frozen:
                raise ValueError("policy changed")
        yield g, tree, meta, top, banks()


def save_shared(frame, folder, output, provenance, *, mode, budget, cancel=None, progress=None,
                preview=False, validate=None):
    """Streaming S3 bridge. The common writer owns quotas, codec and atomic publication."""
    try:
        from .archive import save_banks
        from .capacity import FORMAT
    except ImportError as exc:
        raise ValueError("shared writer unavailable") from exc
    if FORMAT != "riverline-study/3" or mode not in ("compact", "standard", "full"):
        raise ValueError("unsupported shared storage version or mode")
    with source(frame, folder, provenance) as inputs:
        return save_banks(output, *inputs, mode=mode, budget=budget, cancel=cancel,
                          progress=progress, preview=preview, validate=validate)


def save_reference(frame, folder, output, provenance, progress=lambda **k: None):
    """Write S2 to a private staging path. Verify every plane before publication."""
    start = perf_counter()
    hashes = {}
    timing = dict(evaluateSeconds=0., hashSeconds=0.)
    with source(frame, folder, provenance) as (g, tree, meta, top, banks):
        ready = perf_counter()

        def checked():
            while True:
                before = perf_counter()
                item = next(banks, None)
                if item is None:
                    return
                evaluated = perf_counter()
                timing["evaluateSeconds"] += evaluated - before
                hashes[item[0]] = [sha256(memoryview(x)).hexdigest() for x in item[1:]]
                timing["hashSeconds"] += perf_counter() - evaluated
                progress(stage="write", bank=item[0])
                yield item
                del item

        digest = blocks.write(output, meta, checked(), workers=4)
    written = perf_counter()
    floats = 0
    with open_study(output, digest) as db:
        root = db.summary([])
        error = max(abs(100 * v - g.pot / 2 - ref)
                    for v, ref in zip(root["ev"], provenance["evCbb"], strict=True))
        if error > .005:
            raise ValueError(f"root EV mismatch {error} cbb")
        for group in blocks.GROUPS:
            progress(stage="verify", bank=group)
            for name, expected in zip(blocks.SECTIONS, hashes[group], strict=True):
                count = db._blocks.size(group, name)
                floats += count
                h = sha256()
                for j in range(0, count, blocks.FLOATS):
                    h.update(db._blocks.read(group, name, j, min(count-j, blocks.FLOATS)))
                if h.hexdigest() != expected:
                    raise ValueError(f"plane mismatch {group} {name}")
    return dict(**timing, setupSeconds=ready-start, writtenSeconds=written-start,
                writeSeconds=written-ready-sum(timing.values()), verifySeconds=perf_counter()-written,
                manifestSha256=digest, archiveBytes=output.stat().st_size, gameId=meta["gameId"],
                provenance=meta["provenance"], verifiedFloats=floats, planeHashes=hashes,
                root=root, maxRootErrorCbb=error)
