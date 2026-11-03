"""Measure decision-point snapshot/restore cost and per-decision branch cost.

The current engine implements snapshot/restore by recording command batches and
rebuilding the Arena from the battle start on restore. Cost therefore grows with
the replayed prefix, not with the number of units. This benchmark reports the
distribution at several prefix lengths and the cost of probing five candidates.

Run from the repository root:

    src/rl_env/.venv/Scripts/python.exe src/rl_env/bench_branch_sim.py
"""
import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import statistics
import time

from train_curriculum import EXE, engine, sha256, write_json


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def scene(seed):
    # dummy=True keeps the attacker idle, so the defender can walk many
    # decision points without the battle ending early.
    troops = [dict(monster=m, count=80) for m in (6, 3, 30)]
    return [dict(seed=seed, dummy=True, attacker=troops, defender=troops,
                 group="branch_bench")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).parent / "runs" /
                        datetime.now().strftime("branch_bench_%Y%m%d_%H%M%S"))
    parser.add_argument("--seed", type=int, default=8_500_001)
    parser.add_argument("--prefixes", type=int, nargs="+", default=[1, 5, 10, 25, 50, 100])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--executable", type=Path, default=EXE)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    scene_file = directory / "scene.json"
    write_json(scene_file, scene(args.seed))
    targets = sorted(set(args.prefixes))
    rows = []
    branch_cost_us = {}

    with engine(scene_file, "defender", diagnostics=False,
                executable=args.executable) as arena:
        state, _ = arena.reset()
        token = None
        for k in range(1, max(targets) + 1):
            if state.get("battle_over"):
                break
            begin = time.perf_counter()
            token = arena.snapshot()
            snapshot_us = (time.perf_counter() - begin) * 1e6
            if k in targets:
                restore_us = []
                for _ in range(args.repeats):
                    begin = time.perf_counter()
                    arena.restore(token)
                    restore_us.append((time.perf_counter() - begin) * 1e6)
                row = dict(prefix=k, snapshot_us=snapshot_us,
                           restore_median_us=statistics.median(restore_us),
                           restore_p95_us=percentile(restore_us, 0.95),
                           restore_p99_us=percentile(restore_us, 0.99),
                           restore_max_us=max(restore_us))
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                if k in (1, 25):
                    actions = state["valid_actions"][:args.candidates]
                    begin = time.perf_counter()
                    for action in actions:
                        arena.probe(action, token)
                    branch_cost_us[str(k)] = (time.perf_counter() - begin) * 1e6
            # Advance one real decision with a raw SKIP (no restore).
            state = arena.probe({"type": "SKIP"})

    evidence = dict(
        executable=str(args.executable), executable_sha256=sha256(args.executable),
        scene=str(scene_file), seed=args.seed, repeats=args.repeats,
        prefixes=rows,
        branch_cost_us_for_n_candidates=branch_cost_us,
        candidates=args.candidates,
        note="restore rebuilds the Arena and replays the recorded command prefix",
    )
    write_json(directory / "bench.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
