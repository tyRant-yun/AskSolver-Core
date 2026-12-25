"""Whole-study decoded-policy EV and best response, without the original job."""
import numpy as np

from .replay import Layout, Replay


def quality(db, progress=None, cancel=None):
    game, tree, blocks = db._game, db._tree, db._blocks
    top = blocks._block(0, 0)[0]
    runs = [Replay(game, tree, top) for _ in range(2)]
    if tree.groups:
        layout = Layout(tree)
        policy = np.empty(layout.length, dtype="<f4")
        for group in range(1, tree.groups + 1):
            for river, slots in enumerate(layout.slots):
                if blocks.current and river:
                    break
                if cancel and cancel():
                    raise InterruptedError("evaluation cancelled")
                policy[slots] = blocks.policy_for_quality(group, river, layout)
            for best, replay in enumerate(runs):
                replay.run(layout, group, policy, best=best)
            if progress:
                progress(group, tree.groups)
    root = Layout(tree, trunk=True)
    width = game.widths[0]
    result = {}
    for best, replay in enumerate(runs):
        replay.run(root, 0, top, best=best)
        result["br" if best else "ev"] = [
            float(np.dot(weights, value)/db._initial/100)
            for weights, value in zip(game.weights, (replay.root[:width], replay.root[width:]))]
    return dict(result, nashConv=sum(result["br"])-sum(result["ev"]), units="centred-bb")
