"""Read-only basic-skill regression for multi-stack PPO checkpoints."""
import argparse
from datetime import datetime
import logging
from pathlib import Path

import torch

from evaluate_stage2_checkpoints import labels_for
from train_curriculum import BattleBatchMaskablePPO, EXE, evaluate, scenarios, sha256, write_json


def retention_banks(seed_start, per_monster):
    for stage_index, stage in enumerate(("dummy", "advantage", "equal")):
        bank = scenarios(seed_start + stage_index * 10_000, per_monster * 2, stage)
        for side in (("defender",) if stage == "dummy" else ("attacker", "defender")):
            # The engine's dummy is always the left army. Advantage battles
            # instead mirror armies so that the controlled side has +25%.
            scenes = [dict(scene, attacker=scene["defender"], defender=scene["attacker"])
                      for scene in bank] if side == "attacker" and stage == "advantage" else bank
            yield stage, side, scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, nargs="+", type=Path)
    parser.add_argument("--episodes-per-monster", type=int, default=32)
    parser.add_argument("--seed-start", type=int, default=31_500_000)
    args = parser.parse_args()
    if args.episodes_per_monster < 1:
        parser.error("episodes-per-monster must be positive")
    checkpoints = [path.resolve() for path in args.checkpoints]
    if any(not path.is_file() for path in checkpoints):
        parser.error("Every checkpoint must exist")
    labels = labels_for(checkpoints)
    if len(set(labels.values())) != len(checkpoints):
        parser.error("Checkpoints must be distinct")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    hashes = {labels[path]: sha256(path) for path in checkpoints}
    manifest = dict(status="running", started=datetime.now().isoformat(), weights_updated=False,
                    checkpoints=[str(path) for path in checkpoints], checkpoint_sha256=hashes,
                    executable_sha256=sha256(EXE), seed_start=args.seed_start,
                    episodes_per_monster=args.episodes_per_monster, results={})
    write_json(directory / "manifest.json", manifest)
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    try:
        for path in checkpoints:
            name = labels[path]
            model = BattleBatchMaskablePPO.load(path, device="cpu")
            results = manifest["results"][name] = {}
            for policy in ("deterministic", "stochastic"):
                for stage, side, scenes in retention_banks(args.seed_start, args.episodes_per_monster):
                    key = f"{policy}_{stage}_{side}"
                    result = evaluate(model, scenes, directory, f"{name}_{key}",
                                      policy=policy, agent_side=side, diagnostics=True)
                    results[key] = {key: value for key, value in result.items() if key != "episodes"}
                    write_json(directory / "manifest.json", manifest)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["finished"] = datetime.now().isoformat()
        manifest["checkpoints_unchanged"] = hashes == {labels[path]: sha256(path) for path in checkpoints}
        manifest["engine_unchanged"] = manifest["executable_sha256"] == sha256(EXE)
        write_json(directory / "manifest.json", manifest)
        assert manifest["checkpoints_unchanged"] and manifest["engine_unchanged"]


if __name__ == "__main__":
    for stage, side, bank in retention_banks(31_500_000, 2):
        assert len(bank) == 4
        if stage == "advantage":
            assert all(scene[side][0]["count"] > scene["defender" if side == "attacker" else "attacker"][0]["count"]
                       for scene in bank)
    main()
