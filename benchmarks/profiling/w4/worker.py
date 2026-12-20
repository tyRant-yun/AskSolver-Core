"""Opt-in W4 process boundary. W2 supplies the common training and audit graph."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = spec_from_file_location("w2_worker", HERE.parent / "w2/worker.py")
backend = module_from_spec(spec)
spec.loader.exec_module(backend)


def main():
    mode = os.environ["W4_MODE"]
    if mode not in ("quartic", "reach", "reach-cubic"):
        raise ValueError("unknown experiment")
    if sys.argv[1] == "solve" and "--dcfr" not in sys.argv:
        raise ValueError("W4 requires DCFR")
    sources = [Path(__file__)]
    data = []
    if mode in ("quartic", "reach-cubic"):
        import discount
        import reader
        import w3_discount
        if mode == "quartic":
            import w4_discount as variant
            sources.append(Path(variant.__file__))
        else:
            variant = w3_discount
        sources.append(Path(w3_discount.__file__))
        reader.DCFR = backend.worker.DCFR = variant.ALGORITHM
        discount.image = variant.image
        for name in sorted(variant.UPDATES):
            data.append(variant.image(variant.WORKER / "kernels" / (name+".ptx")))
    if mode.startswith("reach") and sys.argv[1] == "solve":
        import json
        import training
        import w4_reach
        sources.extend([Path(w4_reach.__file__), HERE.parents[2]/"cuda/worker/kernels/propagate_w4.cu"])
        image_id = w4_reach.install(training)
        if image_id != os.environ["W4_REACH_SHA"]:
            raise ValueError("unverified W4 image")
        data.append(bytes.fromhex(image_id))
        init = training.Solver.__init__

        def checked(solver, *args, **kwargs):
            init(solver, *args, **kwargs)
            stats = solver.w4_reach
            if stats != dict(sha256=image_id, launches=1568, old_launches=1568,
                             parent_rows=1708336, edge_rows=3913728, descriptor_bytes=34864):
                raise ValueError("unexpected reach coverage")
            with Path(sys.argv[3]).with_name("reach.json").open("x") as f:
                json.dump(stats, f, indent=2)

        training.Solver.__init__ = checked

    original = backend.worker.build_hash

    def identity():
        h = sha256(original().encode() + mode.encode())
        for path in sources:
            h.update(sha256(path.read_bytes()).digest())
        for image in data:
            h.update(sha256(image).digest())
        return h.hexdigest()

    backend.worker.build_hash = identity
    return backend.main()


if __name__ == "__main__":
    sys.exit(main())
