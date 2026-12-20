"""Pinned public ART/GTO inputs. Host planning never imports the CUDA driver."""
import csv
from hashlib import sha256
import inspect
import itertools
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKER = ROOT / "cuda" / "worker"
sys.path[:0] = [str(WORKER), str(ROOT / "benchmarks" / "profiling")]
import game

PACK = ROOT / "target" / "art8" / "public.zip"
PACK_SHA = "ac5ee0909521dbda079f9864682a198095f824fdd740804b62eebd35a958531b"
BASE_SHA = "a0c0b53da1fc96e235288a4edcc0a1fd1524ca78a392cbff59dcf157f22ece6f"
KEYS = ("4BP1", "4BP2", "3BP1", "3BP2", "BIG2", "SRP1", "BIG1", "BIG3")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replace_once(source, *edits):
    """Refuse version drift in the private copy of a frozen worker function."""
    for old, new in edits:
        require(source.count(old) == 1, f"unexpected worker source at {old!r}")
        source = source.replace(old, new)
    return source


def baseline():
    data = (HERE / "baseline.csv").read_text(encoding="utf8").replace("\r\n", "\n")
    # The Windows CSV writer included a BOM and CRLF. Normalize checkout endings.
    require(sha256(data.replace("\n", "\r\n").encode()).hexdigest() == BASE_SHA,
            "baseline changed")
    records = list(csv.DictReader(data.lstrip("\ufeff").splitlines()))
    require(tuple(r["id"] for r in records) == KEYS, "incomplete baseline")
    return {r["id"]: r for r in records}


def read_pack(path=PACK):
    from io import BytesIO
    data = path.read_bytes()
    require(sha256(data).hexdigest() == PACK_SHA, "unexpected ART8 input pack")
    with ZipFile(BytesIO(data)) as z:
        items = [json.loads(z.read(name)) for name in z.namelist() if name.endswith("/spot.json")]
        meta = json.loads(z.read("artgto-open-benchmark/published-results.json"))
    require(len(items) == 8 and {s["id"] for s in items} == set(KEYS), "missing or duplicate spot")
    results = meta["solvers"]["texassolver-gpu"]["results"]
    return {s["id"]: (s, results[s["id"]]) for s in items}


def expand(text, board):
    table = {}
    for item in text.split(","):
        name, weight = item.split(":")
        require(name not in table and 0 < float(weight) <= 1, "invalid combo weight")
        table[name] = float(weight)
    physical, seen = {}, set()
    for lo, hi in itertools.combinations([c for c in game.DECK if c not in board], 2):
        name = hi[0] + lo[0]
        if hi[0] != lo[0]:
            name += "s" if hi[1] == lo[1] else "o"
        if name in table:
            physical[lo + hi] = table[name]
            seen.add(name)
    require(seen == set(table), "unexpanded hand class")
    return physical


class ArtGame(game.Game):
    def __init__(self, spot):
        board = spot["board"].split()
        require(spot["rake"] == {"fraction": .05, "cap": 300} and spot["chips_per_bb"] == 100,
                "unsupported rake or units")
        super().__init__(dict(
            format=game.VERSION, board=board, pot=spot["pot"], stack=spot["effective_stack"],
            minBet=100, ranges=[expand(spot["range_" + s], board) for s in ("oop", "ip")],
            streetMenus={k: [{"bet": "", "raise": ""} for _ in range(2)] for k in game.STREETS},
        ))
        self.menu = [[spot["sizes_percent_of_pot"][st][p] for p in ("OOP", "IP")]
                     for st in game.STREETS]
        self.limit = spot["max_raises_per_street"]
        require(max(self.widths) <= 800 and all(r["allin"] for pair in self.menu for r in pair),
                "unsupported width or jam policy")

    def targets(self, street, seat, pot, high, last, count, donk=False):
        cap = self.cap(pot)
        if high >= cap:
            return []
        if high and count >= self.limit - 1:
            return [cap]
        matched = pot + 2 * high
        key = "raise" if high else ("donkbet" if donk and not seat else "bet")
        choices = {cap} if 100 * (cap - high) <= 195 * matched else set()
        for pct in self.menu[street][seat][key]:
            require(int(pct) == pct, "non-integral percentage")
            to = high + max(last, (matched * int(pct) + 50) // 100)
            choices.add(cap if 5 * (cap - to) <= pot + 2 * to else to)
        return sorted(choices)


def tree_type():
    # A donk is possible only at street entry after OOP called. A check
    # clears this flag. Keep the original worker protocol and hashes intact.
    source = replace_once(inspect.getsource(game.Tree),
        ("self.frontier = [], [], []", "self.frontier = [], [], []\n        lead = {}"),
        ("def after(st, p, depth, c, line):", "def after(st, p, depth, c, line, donk=False):"),
        ("self.frontier.append((i, p, line))", "self.frontier.append((i, p, line))\n                lead[i] = donk"),
        ("walk(2, p, depth + 1, r, line)", "walk(2, p, depth + 1, r, line, donk=donk)"),
        ("count=0\n", "count=0, donk=False\n"),
        ("line + (high,))", "line + (high,), seat == 0)"),
        ("game.targets(st, seat, p, high, last, count)", "game.targets(st, seat, p, high, last, count, donk)"),
        ("walk(1, p, 0, -1, line)", "walk(1, p, 0, -1, line, donk=lead[i])"),
        ("else 12) * 2", "else 16) * 2"))
    scope = {}
    exec(source, vars(game).copy(), scope)
    return scope["Tree"]


def configuration(key, pack):
    spot, reference = pack[key]
    g = ArtGame(spot)
    t = tree_type()(g)
    controls = baseline()[key]
    decisions = sum(n.kind == "d" for n in t.trunk) + 49 * len(t.dec)
    require(g.widths == [int(controls["OOP"]), int(controls["IP"])]
            and decisions == int(controls["riverline_decisions"])
            and reference["decisions"] == int(controls["art_decisions"])
            and reference["ours"]["solve_s"] == float(controls["art_s"]), "game or reference drift")
    # Bind each result to every action and amount, not only the decision count.
    fingerprint = sha256(json.dumps(spot, sort_keys=True).encode())
    for n in itertools.chain(t.trunk, t.group):
        fingerprint.update(repr((n.kind, n.seat, n.card, n.amount, n.edges)).encode())
    frozen = json.loads((HERE / "games.json").read_text("utf8"))[key]
    require(fingerprint.hexdigest() == frozen["game_sha256"] and g.pot == frozen["pot"],
            f"{key} game drift")
    return g, t, dict(spot=key, board=spot["board"], hands=g.widths, nodes=t.nodes,
                      game_sha256=fingerprint.hexdigest(), pack_sha256=PACK_SHA,
                      reference_s=reference["ours"]["solve_s"], decisions=decisions,
                      original_state_bytes=t.state, original_plan_bytes=t.estimate)
