"""Unified offline Study product API and migration CLI."""
import argparse
import json
from pathlib import Path

from .capacity import Budget, FORMAT, LIMITS, MAGIC, publish, recover, directory
from .store import _check, _decode, _encode, _write_rows, open_study, Study


def save_rows(output, meta, reports, *, mode="standard", budget=Budget(), progress=None,
              cancel=None, estimate=None, preview=False):
    """Bounded explicit subtrees retain the original precision in every mode."""
    meta = _decode(_encode(dict(meta, storage=FORMAT, storageMode=mode)))
    count = meta.get("provenance", {}).get("nodes", 0)
    if estimate is None:
        hands = sum(map(len, meta.get("game", {}).get("hands", [])))
        estimate = len(_encode(meta)) + count * (800 + 65*hands) + 256
    if preview:
        return budget.plan(output, mode, estimate)

    def stream():
        for i, report in enumerate(reports, 1):
            yield report
            if progress:
                progress(i, count)

    with publish(output, mode, estimate, budget, cancel) as sink:
        manifest = _write_rows(sink, meta, stream())
        digest = sink.finish(dict(manifest, storageMode=mode, layout="rows"))
        size = sink.tell()
        with Study(sink.fp.name, digest, s3=True) as db:
            db.verify()
    return dict(manifestSha256=digest, storageMode=mode, archiveBytes=size,
                temporaryPeakBytes=size, totalBytes=size+budget.cache_bytes,
                checkpointBytes=budget.checkpoint_bytes)


def migrate(source, digest, output, **options):
    source = Path(source)
    _check(isinstance(digest, str) and len(digest) == 64, "trusted source digest required")
    with source.open("rb") as fp:
        magic = fp.read(8)
        fp.seek(-8, 2)
        footer = fp.read(8)
    if magic == MAGIC:
        raise ValueError("already S3; reuse the existing archive")
    if footer == b"RLSTUDY1":
        from .reports import _rows
        with open_study(source, digest) as db:
            def rows():
                for key in db._nodes:
                    yield dict(db.summary(key), rows=[list(_rows(db, key, s)) for s in (0, 1)])
            return save_rows(output, db.meta, rows(), estimate=source.stat().st_size+256, **options)
    from .archive import save_tree
    return save_tree(source, digest, output, **options)


def save_once(source, digest, output, *, mode="standard", budget=Budget(), **options):
    """Idempotent job save to a stable product-selected destination.

    Match a trusted original policy receipt, or refuse reuse. Legacy S1/S2
    migration remains exclusive-create because its digest names another file.
    """
    from .archive import save_tree
    path = Path(output)
    _check(isinstance(digest, str) and len(digest) == 64, "source receipt required")
    if not path.exists():
        return save_tree(source, digest, path, mode=mode, budget=budget, **options)
    with path.open("rb") as fp:
        _, _, saved = directory(fp)
    from .physical import Physical
    with open_study(path, saved) as db:
        _check(isinstance(db, Physical), "reuse requires complete physical S3")
        provenance = db.meta.get("provenance", {})
        _check(db.meta.get("storageMode") == mode and provenance.get("manifestSha256") == digest
               and db.meta.get("scope") == "complete-tree", "different saved study")
        algorithm = options.get("algorithm")
        _check(algorithm is None or provenance.get("algorithm") == algorithm,
               "unexpected algorithm")
        _check(not options.get("fast_full") or mode == "full", "--fast-full requires --storage full")
        cancel = options.get("cancel")

        def check():
            if cancel and cancel():
                raise InterruptedError("study verification cancelled")

        check()
        db.verify(check)
        extra = {}
        if options.get("verify_quality") or options.get("fast_full"):
            from .decoded import quality
            result = quality(db, cancel=cancel)
            extra["quality"] = dict(method="physical-fp64/1", evBb=result["ev"],
                                    brBb=result["br"], nashConvBb=result["nashConv"],
                                    halfPct=result["nashConv"]*5000/db._game.pot)
        check()
        size = path.stat().st_size
        plan = budget.plan(path, mode, 0)
        _check(not plan["reasons"] and size+budget.cache_bytes <= plan["limitBytes"],
               "existing study exceeds budget")
        return dict(manifestSha256=saved, sourceManifestSha256=digest, mode=mode,
                    archiveBytes=size, totalBytes=size+budget.cache_bytes,
                    checkpointBytes=budget.checkpoint_bytes, gameId=db.meta["gameId"],
                    nodes=provenance["nodes"], temporaryPeakBytes=0, reused=True, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "save", "verify", "recover"))
    parser.add_argument("source", type=Path)
    parser.add_argument("digest", nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--mode", choices=LIMITS, default="standard")
    parser.add_argument("--semantic", action="store_true", help="decode every physical block on verify")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--limit-mib", type=int)
    args = parser.parse_args()
    if args.semantic and args.operation != "verify":
        parser.error("--semantic requires verify")
    try:
        if args.operation == "recover":
            result = dict(recovered=recover(args.source))
        elif not args.digest:
            parser.error("trusted digest required")
        elif args.operation == "verify":
            with open_study(args.source, args.digest) as db:
                if args.semantic:
                    _check(hasattr(db, "verify_semantic"), "semantic readback requires physical S3")
                    result = dict(verified=db.verify_semantic(), storage=db.meta.get("storage"),
                                  verification="physical-decode")
                else:
                    result = dict(verified=db.verify(), storage=db.meta.get("storage"))
        else:
            if not args.output:
                parser.error("output required")
            cap = None if args.limit_mib is None else args.limit_mib << 20
            result = migrate(args.source, args.digest, args.output, mode=args.mode,
                             budget=Budget(library=args.library, study_bytes=cap),
                             preview=args.operation == "plan")
        print(json.dumps(result, allow_nan=False))
    except (ValueError, OSError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
