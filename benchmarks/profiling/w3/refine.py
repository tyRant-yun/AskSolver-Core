"""Secondary W3 experiment only: identical extra checks at 464/480/496, reverse order."""
import argparse
from pathlib import Path
import tts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--gamma", required=True, type=int, choices=(2,3))
    a = p.parse_args()
    tts.POINTS = sorted(tts.POINTS + [464,480,496])
    tts.run(a.out, 0.1, a.gamma)
