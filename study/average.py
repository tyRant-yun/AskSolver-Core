"""CPU physical-average/1 handoff. Accept only an identical public tree."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from itertools import chain
from pathlib import Path

from cuda.worker.game import Game, Tree

from . import rlp
from .store import _check
from .stream import _meta


def _witness(tree):
    for n in chain(tree.trunk, tree.group):
        if n.kind == "d":
            yield " ".join(map(str, ("d", n.seat, int(n.amount), *(m for m, _ in n.edges))))
        elif n.kind == "f":
            yield f"f {n.seat} {int(2*n.amount)}"
        else:
            yield f"{n.kind} {int(n.amount if n.kind == 'c' else 2*n.amount)}"


@dataclass(frozen=True)
class FrozenAverage:
    policy: Path
    topology: Path
    spec: dict
    rounds: int
    bits: int
    build: str

    def _receipt(self, fp):
        return dict(format="physical-average/1", bits=self.bits, build=self.build,
                    rounds=self.rounds, inputSha256=rlp._digest(self.spec),
                    topologySha256=rlp._digest(self.topology.read_text("ascii").splitlines()),
                    averageSha256=file_digest(fp, "sha256").hexdigest())

    def receipt(self):
        """Capture at the trusted producer boundary, before releasing the job."""
        with self.policy.open("rb") as fp:
            return rlp._digest(self._receipt(fp))

    @contextmanager
    def open(self, digest):
        from .archive import _inputs
        _check(self.bits in (8, 16, 32) and type(self.rounds) is int and self.rounds > 0
               and isinstance(self.build, str) and self.build, "missing CPU provenance")
        game = Game(self.spec)
        tree = Tree(game)
        tree.layouts(game.masks, game.cards)
        reader = rlp._reader(None)
        with self.policy.open("rb") as fp:
            identity = reader.file_identity(fp)
            _check(fp.seek(0, 2) == tree.state//2, "CPU policy size mismatch")
            fp.seek(0)
            receipt = self._receipt(fp)
            _check(rlp._digest(receipt) == digest, "unexpected CPU source")
            _check(rlp._digest(list(_witness(tree))) == receipt["topologySha256"],
                   "CPU public tree differs from Study game")
            summary = dict(inputSha256=receipt["inputSha256"], manifestSha256=digest,
                           algorithm="compact-cpu-dcfr/1", rounds=self.rounds)
            meta = _meta(game, tree, summary)
            meta["provenance"]["cpu"] = receipt
            yield _inputs(fp, game, tree, meta, identity, reader)
