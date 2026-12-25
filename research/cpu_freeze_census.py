"""Read-only CPU canonical freeze census. Independent shape/mapping calculation.

This is a planning/research tool, not a new serialization contract. It does
not allocate solver banks, train, import GPU canonical maps, or read policy.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from study.compact import geometry


def swap(card, a, b):
    suit = card % 4
    return card - suit + (b if suit == a else a if suit == b else suit)


def pairs(game):
    return [
        {tuple(sorted(((m & -m).bit_length() - 1, m.bit_length() - 1))): w
         for m, w in zip(masks, weights, strict=True)}
        for masks, weights in zip(game.masks, game.weights, strict=True)
    ]


def allowed(board, hands, iso):
    # CPU compact::plan::allowed is a set-preserving transposition test.
    # The comparison uses original weights rather than rounded/normalized ones.
    return {(a, b) for a in range(4) for b in range(4)
            if iso and all(swap(c, a, b) in board for c in board)
            and all(row.get(tuple(sorted(swap(c, a, b) for c in h))) == w
                    for row in hands for h, w in row.items())}


def representatives(board, swaps):
    reps = []
    for card in range(52):
        if card in board:
            continue
        for rep, members in reps:
            a, b = card % 4, rep % 4
            if card // 4 == rep // 4 and (a, b) in swaps and (
                len(board) == 3 or swap(board[3], a, b) == board[3]
            ):
                members.append(card)
                break
        else:
            reps.append((card, [card]))
    return reps


def widths(hands):
    incidences = [Counter(c for h in row for c in h) for row in hands]
    sizes = list(map(len, hands))

    def count(*deals):
        result = [n - sum(card[c] for c in deals) for n, card in zip(sizes, incidences, strict=True)]
        if len(deals) == 2:
            for i, row in enumerate(hands):
                result[i] += tuple(sorted(deals)) in row
        return result

    return count


def template_counts(nodes):
    row_count = [0, 0]
    arities = [0, 0]
    forced = [0, 0]
    for node in nodes:
        if node.kind != "d":
            continue
        k = len(node.edges)
        if k == 1:
            forced[node.seat] += 1
        else:
            row_count[node.seat] += 1
            arities[node.seat] += k
    return {"rows": row_count, "arities": arities, "forced": forced}


def census(frame, iso=True):
    game, tree = geometry(frame)
    board = game.board
    hands = pairs(game)
    count = widths(hands)
    maps = allowed(board, hands, iso)
    # Tree.group represents one turn and 48 river templates on a flop start;
    # on a turn start it represents one river template.
    templates = [template_counts(tree.trunk)]
    if len(board) == 3:
        templates += [
            template_counts(n for n in tree.group if n.card < 0),
            template_counts(n for n in tree.group if n.card == 0)
        ]
    elif len(board) == 4:
        templates.append(template_counts(tree.group))

    states = [[((), 1)]]
    first = representatives(board, maps) if len(board) < 5 else []
    if first:
        states.append([((t,), len(members)) for t, members in first])
    if len(board) == 3:
        rivers = []
        for t, members in first:
            for r, represented in representatives([*board, t], maps):
                rivers.append(((t, r), len(members) * len(represented)))
        states.append(rivers)
    labels = ["flop", "turn", "river"][len(board)-3:]
    per_street = {}
    training_cells = physical_slots = physical_nonforced = scale_rows = maps_bytes = 0
    for label, t, deals in zip(labels, templates, states, strict=True):
        rep_width = [0, 0]
        physical_width = [0, 0]
        for cards, mult in deals:
            for p, h in enumerate(count(*cards)):
                rep_width[p] += h
                physical_width[p] += h * mult
        dot = lambda a, b: sum(x*y for x, y in zip(a,b,strict=True))
        c = dot(t["arities"], rep_width)
        d = len(deals) * sum(t["rows"])
        live = dot(t["arities"], physical_width)
        forced = dot(t["forced"], physical_width)
        training_cells += c
        physical_slots += live + forced
        physical_nonforced += live
        scale_rows += d
        maps_bytes += 2 * sum(rep_width)
        per_street[label] = {
            **t, "representativeDeals":len(deals),
            "physicalDeals":sum(m for _,m in deals),
            "representativeHandWidthsSum":rep_width,
            "physicalHandWidthsSum":physical_width,
            "canonicalCells":c, "scaleRows":d,
            "physicalNonforcedSlots":live, "physicalForcedSlots":forced,
        }
    if physical_slots != tree.turn_cells + tree.river_cells:
        raise ValueError("physical export census mismatch")
    def estimate(q):
        # Representative hand IDs (u16 per legal lane). Directory, checksum,
        # canonical row ordering, base metadata and codec headers not included.
        return {
            "physicalPackedSpool":q*physical_slots,
            "canonicalAverageOnly":q*training_cells,
            "averagePlusScaleAndHandIds":q*training_cells+4*scale_rows+maps_bytes,
        }
    return {
        "board":game.spec["board"], "hands":game.widths, "nodes":tree.nodes,
        "iso":iso, "transpositions":[[a,b] for a,b in sorted(maps) if a<b],
        "cells":training_cells, "decisions":scale_rows,
        "nativeTurnRepCount":len(first),
        "nativeRiverRepCount":len(states[2]) if len(board)==3 else 0,
        "physicalSlots":physical_slots,"physicalNonforcedSlots":physical_nonforced,
        "physicalForcedSlots":physical_slots-physical_nonforced,
        "physicalFP32Spool":4*physical_slots,
        "canonicalHandIdsBytes":maps_bytes,"scaleBytes":4*scale_rows,
        "packed8":estimate(1), "packed16":estimate(2), "fp32":estimate(4),
        "streets":per_street,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frame",type=Path)
    p.add_argument("--full",action="store_true",help="disable public suit sharing")
    args=p.parse_args()
    print(json.dumps(census(args.frame.read_bytes(), not args.full), indent=2))


if __name__=="__main__":
    main()
