"""Build one offline study from every node in an authenticated worker archive."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
import json
from shutil import disk_usage
import sys

import numpy as np

from . import blocks, rlp
from .model import Game, Node


def _meta(game, tree, summary):
    rounds = summary["rounds"] if "rounds" in summary else summary["gpu"]["rounds"]
    provenance = dict(inputSha256=summary["inputSha256"], manifestSha256=summary["manifestSha256"],
                      algorithm=summary["algorithm"], rounds=rounds, prefix=[],
                      absoluteReach=1.0, nodes=tree.nodes, sourceBoard=game.spec["board"])
    if "trainingLayout" in summary:
        provenance["trainingLayout"] = summary["trainingLayout"]
    provenance["contextId"] = rlp._digest({k: v for k, v in game.spec.items() if k != "board"})
    board = tuple(game.spec["board"])
    root = Node(board, (0., 0.))
    identity = Game(root, game.pot / 100, game.hands, game.weights, provenance)
    meta = dict(gameId=identity.identity(), contextId=rlp._digest([provenance["contextId"], []]),
                provenance=provenance, currency="bb", spec=game.spec,
                game=dict(board=board, potBb=identity.pot, paidBb=root.paid,
                          hands=game.hands, weights=game.weights),
                scope="complete-tree", mode="fixed-policy", analysis="riverline-policy-evaluation/2",
                storage=blocks.FORMAT, strategyEncoding="raw-average-fp32",
                units=dict(amount="cbb", ev="display-bb", quality="centred-bb",
                                                 frequency="fraction", equity="fraction"),
                capabilities=["strategy", "eq", "ev", "actionEv", "reports"])
    if "nodeLock" in summary:
        meta["nodeLock"] = summary["nodeLock"]
    return meta


def _shapes(tree):
    widths = tree.widths
    for nodes in (tree.trunk, tree.group):
        cells = sum(len(n.edges) * widths[n.seat] for n in nodes if n.kind == "d")
        yield (len(nodes), 2, sum(widths)), (cells,), (cells,)


def _planes(fp, game, tree, identity, reader, shapes, progress):
    from .stream_eval import evaluate

    for group, values, strategy, action_ev in evaluate(fp, game, tree):
        planes = (values, strategy, action_ev)
        for plane, shape in zip(planes, shapes[int(bool(group))], strict=True):
            if plane.shape != shape or plane.dtype != np.dtype("<f4") or not np.isfinite(plane).all():
                raise ValueError("unexpected evaluation layout or nonfinite value")
        # The original FP32 accumulators must survive until the reader
        # normalizes them, or reference-frequency locks can drift.
        if strategy.size and strategy.min() < 0:
            raise ValueError("negative policy accumulator")
        yield group, *planes
        if progress is not None:
            progress(group)
        del planes, values, strategy, action_ev
    if reader.file_identity(fp) != identity:
        raise ValueError("source changed during evaluation")


def produce_s2(source, digest, output, *, algorithm=None, workers=4, progress=None):
    """No implicit algorithm substitution, partial street export or tree expansion."""
    source, output = Path(source), Path(output)
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("trusted source digest required")
    if output.exists():
        raise FileExistsError(output)
    reader = rlp._reader(algorithm)
    begin = perf_counter()
    with reader.open_session_archive(source) as fp:
        identity = reader.file_identity(fp)
        game, tree, summary = reader.metadata(fp, digest)
        if algorithm is not None and algorithm != summary["algorithm"]:
            raise ValueError("unexpected algorithm")
        checked = perf_counter()
        meta = _meta(game, tree, summary)
        shapes = tuple(_shapes(tree))
        sizes = [sum(int(np.prod(s)) for s in shape) * 4 for shape in shapes]
        raw = sizes[0] + 49 * sizes[1]
        # Leave room for block overhead, the manifest and the running OS.
        if disk_usage(output.parent).free < raw + raw // 100 + (128 << 20):
            raise ValueError(f"insufficient staging disk for {raw} uncompressed bytes")
        data = _planes(fp, game, tree, identity, reader, shapes, progress)
        manifest = blocks.write(output, meta, data, workers)
    end = perf_counter()
    return dict(manifestSha256=manifest, sourceManifestSha256=digest, gameId=meta["gameId"],
                nodes=tree.nodes, handCounts=game.widths, rawPlaneBytes=raw,
                largestBankBytes=max(sizes), archiveBytes=output.stat().st_size,
                validateSeconds=checked-begin, evaluateAndWriteSeconds=end-checked, totalSeconds=end-begin)


def produce(source, digest, output, *, algorithm=None, workers=4, progress=None,
            mode="standard", fast_full=False, **options):
    """S3 defaults to Standard. Keep the old one-argument bank callback."""
    from .archive import save_tree
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("invalid worker count")

    def done(current, total):
        progress(0 if current == total else current // 49)

    return save_tree(source, digest, output, mode=mode, algorithm=algorithm,
                     progress=done if progress else None, fast_full=fast_full,
                     workers=workers, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rlp", type=Path)
    parser.add_argument("digest")
    parser.add_argument("output", type=Path)
    parser.add_argument("--algorithm")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-quality", action="store_true",
                        help="independent physical FP64 EV and best responses during S3 write")
    parser.add_argument("--limit-mib", type=int, help="override this study's storage budget")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--fast-full", action="store_true",
                        help="parallel lossless RLP to Full with integrated physical EV and BR")
    parser.add_argument("--storage", choices=("standard", "compact", "full"), default="standard")
    args = parser.parse_args()

    def done(group):
        print(f"completed bank {group or 50}/50", file=sys.stderr, flush=True)

    try:
        from .capacity import Budget, MIB
        budget = Budget(study_bytes=None if args.limit_mib is None else args.limit_mib * MIB)
        receipt = produce(args.rlp, args.digest, args.output, algorithm=args.algorithm,
                          workers=args.workers, mode=args.storage, budget=budget, fast_full=args.fast_full,
                          verify_quality=args.verify_quality, progress=done if args.progress else None)
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(receipt, allow_nan=False))


if __name__ == "__main__":
    main()
