"""Versioned launch inputs. Historical evidence verifiers keep their own pins."""
from pathlib import Path

from game import DECK, MAX_CHECKPOINTS, MAX_DELAYED, MAX_TIMEOUT_SECONDS, check, exact, integer, loads

BENCHMARKS = Path(__file__).resolve().parents[1]
DEFAULT = BENCHMARKS.parent / "configs/tts-v1.json"
FIELDS = (
    "schema", "boards", "primary_board", "base_checkpoints", "extra_checkpoints",
    "w4_extra_checkpoints", "fixed_checkpoints", "targets_pct", "comparison_target_pct", "budget_s",
    "budget_rounds", "timeout_s", "disk_reserve_gib",
)


def target(value):
    check(type(value) in (int, float) and 0 < value <= 100, "invalid target percent")


def points(values):
    check(type(values) is list and values, "missing checkpoints")
    check(len(values) <= MAX_CHECKPOINTS, "too many checkpoints")
    for value in values:
        integer(value, MAX_DELAYED)
    check(values == sorted(set(values)), "checkpoints must strictly increase")


def refined(config):
    return sorted(config["base_checkpoints"] + config["extra_checkpoints"])


def w4_checkpoints(config):
    return sorted(refined(config) + config["w4_extra_checkpoints"])


def extend_checkpoints(base, extra):
    check(type(extra) is list, "extra checkpoints must be a list")
    if extra:
        points(extra)
        check(extra[-1] < base[-1] and not set(base).intersection(extra),
              "extra checkpoints must precede the limit and be disjoint")
    points(sorted(base + extra))


def load(path=DEFAULT):
    try:
        config = loads(Path(path).read_text(encoding="utf-8"))
        exact(config, FIELDS)
        check(config["schema"] == "riverline-tts-experiment/1", "unsupported schema")
        boards = config["boards"]
        check(type(boards) is dict and boards, "missing boards")
        for name, cards in boards.items():
            check(type(cards) is list and len(cards) == 3
                  and all(isinstance(card, str) and card in DECK for card in cards)
                  and len(set(cards)) == 3 and name == "".join(cards), "invalid board")
        primary = config["primary_board"]
        check(type(primary) is str and primary in boards, "unknown primary board")
        for name in ("base_checkpoints", "fixed_checkpoints"):
            points(config[name])
        extend_checkpoints(config["base_checkpoints"], config["extra_checkpoints"])
        extend_checkpoints(refined(config), config["w4_extra_checkpoints"])
        targets = config["targets_pct"]
        check(type(targets) is list and targets, "missing targets")
        for value in targets:
            target(value)
        check(len(set(targets)) == len(targets), "duplicate target")
        target(config["comparison_target_pct"])
        check(config["comparison_target_pct"] in targets, "unknown comparison target")
        integer(config["budget_rounds"], MAX_DELAYED)
        integer(config["timeout_s"], MAX_TIMEOUT_SECONDS)
        for name in ("budget_s", "disk_reserve_gib"):
            integer(config[name])
        return config
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def cli_config(parser, path):
    try:
        return load(path)
    except ValueError as error:
        parser.error(str(error))
