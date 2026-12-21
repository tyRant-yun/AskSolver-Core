"""P1-W diagnostic. Exactly the measured wide module plus stock probe hooks."""

from hashlib import sha256
import os
from pathlib import Path
import sys

import device_worker
import wide_worker


def identity(base, ptx):
    h = sha256(wide_worker.identity(base, ptx).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def main():
    sys.path.insert(0, str(wide_worker.WORKER))
    if sys.argv[1] == "solve":
        import worker

        image = wide_worker.IMAGE.read_bytes()
        ptx = sha256(image).hexdigest()
        if ptx != os.environ["P1_WIDE_DIGEST"]:
            raise ValueError("diagnostic PTX mismatch")
        base = worker.build_hash()
        worker.build_hash = lambda: identity(base, ptx)
        wide_worker.install(image)
    return device_worker.main()


if __name__ == "__main__":
    sys.exit(main())
