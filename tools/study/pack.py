"""Build the standalone Study reader from an explicit source allowlist."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "study/__init__.py",
    "study/store.py",
    "study/blocks.py",
    "study/stream_reader.py",
    "study/public_tree.py",
    "study/inspection.py",
    "cuda/worker/game.py",
    "study/reports.py",
    "study/view.py",
)
ENTRY = """import sys

if sys.version_info < (3, 11):
    raise SystemExit("Study viewer requires Python 3.11 or newer")

from study.view import main

raise SystemExit(main())
"""


def pack(output):
    if output.suffix != ".pyz":
        raise ValueError("output must have a .pyz extension")
    payload = BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("__main__.py", ENTRY)
        archive.writestr("cuda/__init__.py", "")
        archive.writestr("cuda/worker/__init__.py", "")
        for name in SOURCES:
            archive.writestr(name, (ROOT / name).read_bytes())

    # Exclusive creation preserves an existing distribution at this path.
    with output.open("xb") as stream:
        try:
            stream.write(payload.getbuffer())
        except OSError:
            stream.close()
            output.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, metavar="OUTPUT.pyz")
    args = parser.parse_args()
    try:
        pack(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"pack: {exc}\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
