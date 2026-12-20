"""Secondary W3 experiment with the refined checkpoint schedule."""
import argparse
from pathlib import Path
from tts import run
from framework.experiment_config import DEFAULT, cli_config, refined


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--gamma", required=True, type=int, choices=(2, 3))
    p.add_argument("--config", type=Path, default=DEFAULT)
    a = p.parse_args()
    config = cli_config(p, a.config)
    run(a.out, config["comparison_target_pct"], a.gamma, config=config, points=refined(config))
