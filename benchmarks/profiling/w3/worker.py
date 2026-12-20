"""Gamma-three only. Executed as a fresh process per benchmark operation."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import w3_discount
import discount
import reader

spec = spec_from_file_location("fused_worker", HERE.parent / "w2/worker.py")
fused = module_from_spec(spec)
spec.loader.exec_module(fused)


def main():
    if sys.argv[1] == "solve" and "--dcfr" not in sys.argv:
        raise ValueError("requires the DCFR schedule")
    reader.DCFR = fused.worker.DCFR = w3_discount.ALGORITHM
    discount.image = w3_discount.image
    original = fused.worker.build_hash

    def identity():
        h = sha256(original().encode())
        for source in (__file__, w3_discount.__file__):
            h.update(Path(source).read_bytes())
        for name in sorted(w3_discount.UPDATES):
            h.update(discount.image(w3_discount.WORKER / "kernels" / (name+".ptx")))
        return h.hexdigest()

    fused.worker.build_hash = identity
    return fused.main()


if __name__ == "__main__":
    sys.exit(main())
