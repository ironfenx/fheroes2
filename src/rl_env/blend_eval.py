"""Evaluate a read-only probability blend of compatible policy checkpoints."""
import argparse
from datetime import datetime
import json
import logging
from pathlib import Path

import numpy as np
import torch

from train_curriculum import BattleBatchMaskablePPO, RL_DIR, sha256, write_json
from train_stage1 import run_evaluation, scene_bank
from training_control import TrainingControl


class ProbabilityBlend:
    def __init__(self, models):
        self.models = models

    def predict(self, obs, action_masks, deterministic=True):
        probabilities = []
        for model in self.models:
            tensor, _ = model.policy.obs_to_tensor(obs)
            distribution = model.policy.get_distribution(
                tensor, action_masks=action_masks).distribution
            probabilities.append(distribution.probs[0].detach().cpu().numpy())
        probabilities = np.mean(probabilities, axis=0)
        probabilities = np.where(action_masks, probabilities, 0.)
        if deterministic:
            return int(np.argmax(probabilities)), None
        probabilities /= probabilities.sum()
        return int(np.random.default_rng().choice(len(probabilities), p=probabilities)), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=62000)
    parser.add_argument("--sampled", action="store_true")
    args = parser.parse_args()
    if len(args.checkpoints) < 2 or args.per_group < 1:
        parser.error("at least two checkpoints and a positive battle budget are required")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        parser.error("Use a new run directory")
    models = [BattleBatchMaskablePPO.load(path, device="cpu") for path in args.checkpoints]
    control = TrainingControl(directory)
    manifest = dict(stage=1, purpose="read_only_policy_blend", status="running",
                    started=datetime.now().isoformat(), checkpoints=[dict(path=str(p.resolve()), sha256=sha256(p)) for p in args.checkpoints],
                    executable_sha256=sha256(RL_DIR.parent.parent / "build/Release/fheroes2.exe"), results={}, weights_updated=False)
    try:
        rows = []
        for side in ("attacker", "defender"):
            bank = scene_bank("equal", side, args.per_group * 2, args.seed_start, 1938,
                              (12, 20, 28, 40, 16, 24, 32, 48))
            blend = ProbabilityBlend(models)
            result = run_evaluation(blend, bank, directory,
                                    f"blend_{side}_{'sampled' if args.sampled else 'deterministic'}",
                                    side, control, "stochastic" if args.sampled else "deterministic")
            manifest["results"][side] = result["summary"]
            rows.extend(result["episodes"])
            write_json(directory / "manifest.json", manifest)
        manifest["status"] = "finished"
        print(json.dumps(manifest["results"], ensure_ascii=False), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["finished"] = datetime.now().isoformat()
        write_json(directory / "manifest.json", manifest)
        control.close("finished" if manifest["status"] == "finished" else "failed")


if __name__ == "__main__":
    main()
