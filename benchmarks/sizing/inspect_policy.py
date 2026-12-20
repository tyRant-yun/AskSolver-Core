"""Human-readable queries by actual street commitment, retaining the receipt anchor."""

from contextlib import contextmanager
from math import fsum

from menus import DECK, SEATS, check, digest, read
from reader import metadata, query


def token(action):
    k = action["kind"]
    if k in ("check", "call", "fold"):
        return {"check": "x", "call": "c", "fold": "f"}[k]
    return "jam" if action["jam"] else str(action["toCbb"])


def canonical(h):
    a, b = sorted([h[:2], h[2:]], key=DECK.index)
    check(a != b, "identical hand cards")
    return a + b


@contextmanager
def opened(folder):
    receipt, status = (read(folder / n) for n in ("receipt.json", "status.json"))
    check(
        status["ok"]
        and status["manifestSha256"] == receipt["manifestSha256"]
        and receipt["inputSha256"] == digest(folder / "input.json"),
        "mismatched job",
    )
    with (folder / "policy.rlp").open("rb") as fp:
        g, t, info = metadata(fp, receipt["manifestSha256"])
        check(info["inputSha256"] == receipt["inputSha256"], "wrong input in archive")
        yield fp, g, t


def inspect(folder, line="", hand=None):
    with opened(folder) as session:
        return summarize(*session, line, hand)


def summarize(fp, g, t, line="", hand=None):
    path = []
    for text in line.split(",") if line else []:
        text = text.strip()
        page = query(fp, g, t, path, 0)
        if page["kind"] == "chance":
            check(text in page["deals"], "expected a legal card")
            path.append(dict(kind="deal", card=text))
        else:
            check(page["kind"] == "decision", "line past a terminal")
            labels = [token(a) for a in page["actions"]]
            check(text in labels, f"legal moves at this step: {labels}")
            path.append(dict(kind="action", index=labels.index(text)))
    first = query(fp, g, t, path, 0)
    if first["kind"] != "decision":
        return first
    s = first["actor"]
    rows = first.pop("rows")
    for i in range(100, g.widths[s], 100):
        rows.extend(query(fp, g, t, path, i)["rows"])
    total = fsum(r["reach"] * r["compatibleMass"] for r in rows)
    for k, a in enumerate(first["actions"]):
        a["token"] = token(a)
        a["frequencyPct"] = (
            100
            * fsum(
                r["reach"] * r["compatibleMass"] * r["strategy"][k]
                for r in rows
                if r["strategy"] is not None
            )
            / total
            if total > 0
            else None
        )
    first.update(
        seat=SEATS[s],
        line=line,
        compatibleMass=total,
        liveHands=sum(r["reach"] * r["compatibleMass"] > 0 for r in rows),
    )
    if hand:
        wanted = canonical(hand)
        first["hand"] = next((r for r in rows if r["combo"] == wanted), None)
        check(first["hand"] is not None, "hand not in actor's initial support")
    return first
