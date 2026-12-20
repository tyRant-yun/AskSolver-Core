"""Opt-in parent-group packed DCFR training. No CUDA import at module load."""

from collections import Counter
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[2]
PTX = ROOT / "target/W4-GPU/propagate_w4.ptx"
SOURCE = ROOT / "cuda/worker/kernels/propagate_w4.cu"
LIMIT = 60000
ENTRY = "propagate_w4"


def require(ok, why):
    if not ok:
        raise ValueError("W4 reach: " + why)


def layer_plan(nodes, start):
    """Group the existing edge rows by parent, following Solver.part's order."""
    by_depth = {}
    for i, node in enumerate(nodes):
        if node.kind != "d":
            continue
        children = [j - start for _, j in node.edges]
        require(1 <= len(children) <= 255, "unsupported action count")
        require(all(i < j < len(nodes) and nodes[j].depth > node.depth for j in children), "unsupported tree edge order")
        starts, count = by_depth.setdefault(node.depth, ([], 0))
        starts.append(count)
        by_depth[node.depth] = starts, count + len(children)
    return [by_depth[k] for k in sorted(by_depth)]


def record(solver, jobs, layers, state):
    e = solver.e
    selected = (job for job in jobs if job[0] is e.packed_propagate)
    for parents, count, parent_ptr in layers:
        old = [next(selected, None) for _ in range(0, count, LIMIT)]
        first = old[0]
        require(first is not None, "missing packed launch")
        reach, edges, regret, width, implicit, inverse, mapper, split = first[3]
        require(implicit.value == 1 and split.value == 0 and width.value in (451, 671),
                "unexpected packed launch arguments")
        for lo, job in zip(range(0, count, LIMIT), old):
            require(job is not None and job[2] == min(LIMIT, count - lo)
                    and job[3][1].value == edges.value + 20 * lo
                    and all(job[3][i].value == first[3][i].value for i in (0, 2, 3, 4, 5, 6, 7)),
                    "unexpected packed launch partition")
        replacement = [
            e.d.invocation(state["fn"], width.value, min(LIMIT, parents - lo),
                           reach, edges, regret, width, inverse, mapper,
                           state["ptr"](parent_ptr, 4 * lo))
            for lo in range(0, parents, LIMIT)
        ]
        for i, job in enumerate(old):
            require(id(job) not in state["jobs"], "duplicate packed launch")
            state["jobs"][id(job)] = replacement if i == 0 else []
        state["counts"].update(old_launches=len(old), launches=len(replacement),
                               edge_rows=count, parent_rows=parents)
    require(next(selected, None) is None, "unmapped packed launch")


def scratch_layers(solver, plan, ptr):
    scratch, capacity = solver.scratch
    words, layers = [], []
    for starts, count in plan:
        layers.append((len(starts), count, ptr(scratch, 4 * len(words))))
        words.extend(starts)
    require(len(words) <= capacity, "packed parent index exceeds reserved scratch")
    return layers, words


def replace_graph(sequence, replacements):
    """Keep originals alive and untouched for frozen evaluation."""
    ids = [id(job) for job in sequence if id(job) in replacements]
    require(len(ids) == len(set(ids)) == len(replacements), "training graph coverage")
    sequence[:] = [new for job in sequence for new in replacements.get(id(job), [job])]


def install(training, ptx=PTX):
    """Install before constructing a Solver (and before fused.main's timing hooks).

    Requires fused showdown with unused tile scratch. Read metrics from solver.w4_reach. Add image SHA to the worker build identity.
    """
    require(not getattr(training, "_w4_installed", False), "already installed")
    path = Path(ptx)
    require(path.is_file(), "missing PTX; run w4_reach.py --emit")
    image = path.read_bytes()
    require(b".entry propagate_w4(" in image, "unexpected PTX entry")
    digest = sha256(image).hexdigest()
    active = ContextVar("w4_solver", default=None)
    original_init = training.Solver.__init__
    original_part = training.Solver.part
    stream_class = training.ScheduledStream

    class Stream(stream_class):
        def capture(self, sequence, chunk):
            state = active.get()
            if state is not None:
                require(state["jobs"] and not state["captured"], "missing or repeated capture")
                solver = state["solver"]
                scratch, capacity = solver.scratch
                frozen = (job for seat in solver.frozen for f, b, _ in seat for job in f + b)
                for jobs in (sequence, frozen):
                    require(not any(
                        isinstance(arg, training.Q)
                        and scratch.value <= arg.value < scratch.value + 4 * capacity
                        for job in jobs for arg in job[3]
                    ), "requires fused showdown with unused tile scratch")
                solver.e.d.write(training.U, scratch, state["words"])
                replace_graph(sequence, state["jobs"])
                state["captured"] = True
            return super().capture(sequence, chunk)

    def init(solver, engine, tree, weights):
        require(engine.dcfr and sorted(engine.widths) == [451, 671],
                "requires packed DCFR with 671/451 widths")
        require(tree.group and tree.pad >= 0, "requires a packed turn group")
        layers = layer_plan(tree.group, len(tree.trunk))
        require(layers, "no packed decision layers")
        fn = engine.d.function(engine.d.module_data(image), ENTRY)
        state = dict(solver=solver, fn=fn, jobs={}, counts=Counter(), ptr=training.ptr,
                     captured=False, plan=layers)
        token = active.set(state)
        try:
            original_init(solver, engine, tree, weights)
            require(state["captured"], "training graph was never captured")
            solver.w4_reach = dict(state["counts"], sha256=digest)
        finally:
            active.reset(token)

    def part(solver, seat, group, nodes, card):
        result = original_part(solver, seat, group, nodes, card)
        state = active.get()
        if not group or state is None:
            return result
        require(state["solver"] is solver and nodes is solver.tree.group,
                "unexpected packed group")
        if "layers" not in state:
            state["layers"], state["words"] = scratch_layers(solver, state["plan"], state["ptr"])
            state["counts"]["descriptor_bytes"] = 4 * len(state["words"])
        for jobs in result[:2]:
            record(solver, jobs, state["layers"], state)
        return result

    training.Solver.__init__ = init
    training.Solver.part = part
    training.ScheduledStream = Stream
    training._w4_installed = True
    return digest


def emit(reference, out):
    sys.path.insert(0, str(reference.resolve()))
    from emit import compile_source, LIB

    source = SOURCE.read_text(encoding="ascii")
    data = compile_source(source, LIB.resolve()).encode("ascii")
    require(data == compile_source(source, LIB.resolve()).encode("ascii"), "unstable build")
    require(b".entry propagate_w4(" in data, "missing compiled entry")
    if out.exists():
        require(out.read_bytes() == data, "PTX differs from rebuild")
    else:
        with out.open("xb") as file:
            file.write(data)
    print(sha256(data).hexdigest(), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", type=Path, metavar="I01_PROFILING", required=True)
    parser.add_argument("--out", type=Path, default=PTX)
    args = parser.parse_args()
    emit(args.emit, args.out)
