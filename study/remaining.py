"""Physical S3 for a current turn or river. Keep one river in memory."""
import numpy as np

from .replay import Layout, Replay
from .store import _check
from .stream_eval import _read


def evaluate_current(fp, game, tree, *, read=None):
    fp.seek(0)
    read_policy = read or _read
    top = read_policy(fp, tree.units[0])
    replay = Replay(game, tree, top)
    if tree.groups:
        layout = Layout(tree)
        masks = list(map(lambda x: np.asarray(x, dtype=np.uint64), game.masks))
        for group, card in enumerate(game.cards, 1):
            keep = [(m & (1 << card)) == 0 for m in masks]
            width = [int(np.count_nonzero(h)) for h in keep]
            raw = read_policy(fp, sum(len(n.edges)*width[n.seat] for n in tree.group if n.kind == "d"))
            policy = np.zeros(tree.units[1], dtype="<f4")
            start = 0
            for n in tree.group:
                if n.kind != "d":
                    continue
                k, s = len(n.edges), n.seat
                end = start + k*width[s]
                view = policy[n.offset:n.offset+k*tree.widths[s]].reshape(k, tree.widths[s])
                view[:, keep[s]] = raw[start:end].reshape(k, width[s])
                del view
                start = end
            del raw
            values, actions = replay.run(layout, group, policy)
            yield group, values, policy, actions
            del policy, values, actions
    _check(not fp.read(1), "unconsumed direct policy")
    values, actions = replay.run(Layout(tree, trunk=True), 0, top)
    yield 0, values, top, actions
