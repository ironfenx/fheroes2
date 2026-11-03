"""Read-only, matched dual-side evaluation for pure-PPO Stage 2 checkpoints."""
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch

from diagnose_stage2_rule_vs_rule import observe, summarize as summarize_rule
from train_stage2 import SCENE_FAMILIES, perspective_scenes, scene_bank
from train_curriculum import BattleBatchMaskablePPO, EXE, evaluate, sha256, write_json


def label_for(path):
    name = Path(path).stem
    return "v002" if name == "ppo_fheroes2_baseline_v002" else name


def labels_for(paths):
    """Keep familiar checkpoint names unless two inputs share the same stem."""
    paths = [Path(path) for path in paths]
    counts = defaultdict(int)
    for path in paths:
        counts[label_for(path)] += 1
    return {
        path: (label_for(path) if counts[label_for(path)] == 1
               else f"{path.parent.name}_{label_for(path)}")
        for path in paths
    }


def paired_delta(candidate, source):
    """Compare a candidate against v002 on the same seeded scenario rows."""
    def key(row):
        return row["agent_side"], row["group"], row["seed"]

    source_by_key = {key(row): row for row in source}
    assert len(source_by_key) == len(source)
    assert set(source_by_key) == {key(row) for row in candidate}
    deltas = defaultdict(int)
    counts = defaultdict(int)
    for row in candidate:
        reference = source_by_key[key(row)]
        assert (row["initial_obs_sha256"], row["layout_sha256"]) == (
            reference["initial_obs_sha256"], reference["layout_sha256"])
        group = f"{row['agent_side']}/{row['group']}"
        deltas[group] += int(row["win"]) - int(reference["win"])
        counts[group] += 1
    return {group: dict(win_delta=deltas[group], battles=counts[group],
                        win_rate_delta=deltas[group] / counts[group])
            for group in sorted(counts)}


def rule_rates(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    return {f"{side}/{group}": sum(row["winner"] == side for row in values) / len(values)
            for group, values in groups.items() for side in ("attacker", "defender")}


def score(model, name, scenes, directory):
    return {side: evaluate(model, perspective_scenes(scenes, side), directory, f"{name}_{side}",
                           policy="heuristic" if name == "heuristic" else "deterministic",
                           agent_side=side, diagnostics=True)
            for side in ("attacker", "defender")}


def compact(results, native_rates):
    values = {}
    for side, result in results.items():
        for group, summary in result["summary"].items():
            key = f"{side}/{group}"
            values[key] = dict(**summary, rule_vs_rule_win_rate=native_rates[key],
                               gain_over_rule=summary["win_rate"] - native_rates[key])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, nargs="+", type=Path)
    parser.add_argument("--episodes-per-family", type=int, default=64)
    parser.add_argument("--scene-set", choices=tuple(SCENE_FAMILIES), default="base")
    parser.add_argument("--seed-start", type=int, default=29_500_000,
                        help="Separate seed bank; once used for selection it becomes development data")
    parser.add_argument("--include-heuristic", action="store_true")
    args = parser.parse_args()
    if args.episodes_per_family < 1:
        parser.error("episodes-per-family must be positive")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    checkpoints = [path.resolve() for path in args.checkpoints]
    labels = labels_for(checkpoints)
    if len(set(labels.values())) != len(checkpoints):
        parser.error("Checkpoint file names must be unique")
    if any(not path.is_file() for path in checkpoints):
        parser.error("Every checkpoint must exist")
    hashes = {labels[path]: sha256(path) for path in checkpoints}
    scenes = scene_bank(args.seed_start, args.episodes_per_family * len(SCENE_FAMILIES[args.scene_set]), args.scene_set)
    torch.set_num_threads(1)
    manifest = dict(status="running", started=datetime.now().isoformat(), diagnostic_only=True,
                    weights_updated=False, executable_sha256=sha256(EXE), checkpoints=[str(p) for p in checkpoints],
                    checkpoint_sha256=hashes, episodes_per_family=args.episodes_per_family,
                    scene_count=len(scenes), scene_set=args.scene_set, seed_start=args.seed_start, results={})
    write_json(directory / "manifest.json", manifest)
    initial_engine_hash = manifest["executable_sha256"]
    source_rows = None
    try:
        native_rows = observe(scenes, directory)
        write_json(directory / "rule_vs_rule_episodes.json", native_rows)
        manifest["rule_vs_rule"] = summarize_rule(native_rows)
        native_rates = rule_rates(native_rows)
        for path in checkpoints:
            name = labels[path]
            model = BattleBatchMaskablePPO.load(path, device="cpu")
            weights = {key: value.detach().clone() for key, value in model.policy.state_dict().items()}
            results = score(model, name, scenes, directory)
            rows = [row for result in results.values() for row in result["episodes"]]
            manifest["results"][name] = compact(results, native_rates)
            if name == "v002":
                source_rows = rows
            elif source_rows is not None:
                manifest["results"][name]["paired_vs_v002"] = paired_delta(rows, source_rows)
            assert all(torch.equal(value, model.policy.state_dict()[key]) for key, value in weights.items())
            write_json(directory / "manifest.json", manifest)
        if args.include_heuristic:
            model = BattleBatchMaskablePPO.load(checkpoints[0], device="cpu")
            results = score(model, "heuristic", scenes, directory)
            manifest["results"]["heuristic"] = compact(results, native_rates)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["finished"] = datetime.now().isoformat()
        manifest["checkpoints_unchanged"] = hashes == {labels[path]: sha256(path) for path in checkpoints}
        manifest["engine_unchanged"] = initial_engine_hash == sha256(EXE)
        write_json(directory / "manifest.json", manifest)
        assert manifest["checkpoints_unchanged"] and manifest["engine_unchanged"]


if __name__ == "__main__":
    assert label_for("ppo_fheroes2_baseline_v002.zip") == "v002"
    main()
