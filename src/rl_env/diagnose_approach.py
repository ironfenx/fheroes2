"""Read-only first-strike probes; neither model training nor stage acceptance."""
import argparse
from collections import Counter
from datetime import datetime
import json
import logging
from pathlib import Path

import numpy as np
import torch

from candidate_policy import route_distances
from stage0_diagnostics import audit
from train_curriculum import BattleBatchMaskablePPO, EXE, sha256, write_json
from train_stage1 import paired_gain, scene_bank
from training_control import TrainingControl, TrainingStopped
from vt2_observation import (ACTION_FEATURES, ACTION_NAMES, ACTION_OFFSET,
                             BOARD_OFFSET, GLOBAL_OFFSET, MAX_ACTIONS,
                             MAX_UNITS, RELATION_OFFSET, UNIT_FEATURES)


class ApproachProbe:
    """Keep contact decisions; compare waiting and cautious walking before it."""
    def __init__(self, model, approach):
        self.model, self.approach = model, approach
        self.choices = Counter()

    def predict(self, obs, action_masks, deterministic=True):
        index, memory = self.model.predict(obs, action_masks=action_masks, deterministic=deterministic)
        actions = obs[ACTION_OFFSET:].reshape(MAX_ACTIONS, ACTION_FEATURES)
        if not np.any(actions[:, ACTION_NAMES.index("ATTACK")] * action_masks):
            self.choices["pre_contact"] += 1
            if self.approach == "wait":
                index = 0
            elif self.approach == "safe":
                units = obs[:GLOBAL_OFFSET].reshape(MAX_UNITS, UNIT_FEATURES)
                current = units[units[:, 3] > 0][0]
                enemies = units[(units[:, 1] > 0) & (units[:, 2] < 0)]
                assert len(enemies) == 1
                board = obs[BOARD_OFFSET:RELATION_OFFSET].reshape(1, 8, 99)
                current_cell = int(round(float(current[10]) * 99)) - 1
                distances = route_distances(board, np.array([current_cell]))[0]
                enemy_speed = int(round(float(enemies[0, 17]) * 30))
                moves = np.flatnonzero((actions[:, ACTION_NAMES.index("MOVE")] > 0) & action_masks)
                cells = (actions[moves, ACTION_NAMES.index("target_cell")] * 99).round().astype(int) - 1
                safe = moves[distances[cells] > enemy_speed + 1]
                if len(safe):
                    index = min(safe, key=lambda i: (distances[int(round(float(actions[i, 7]) * 99)) - 1], i))
                else:
                    index = 0
            self.choices["pre_contact_" + ACTION_NAMES[1 + int(np.argmax(actions[int(index), 1:7]))]] += 1
        return int(index), memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--per-side", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=76000)
    args = parser.parse_args()
    if args.per_side < 1:
        parser.error("Battle budget must be positive")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        parser.error("Use a new directory")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    model_hash = sha256(args.checkpoint)
    manifest = dict(stage=1, purpose="approach_first_strike_diagnostic", status="running",
                    started=datetime.now().isoformat(), checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=model_hash, executable_sha256=sha256(EXE),
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    weights_updated=False, evaluations={})
    control = TrainingControl(directory)
    try:
        model = BattleBatchMaskablePPO.load(args.checkpoint, device="cpu")
        results = {}
        for side in ("attacker", "defender"):
            bank = [s for s in scene_bank("equal", side, args.per_side * 2, args.seed_start, 1940,
                                          (12, 20, 28, 40, 16, 24, 32, 48))
                    if s["group"] == "equal/swordsman"]
            results[side] = {}
            for approach in ("unchanged", "wait", "safe"):
                probe = ApproachProbe(model, approach)
                result = audit(probe, bank, directory, side, approach, control, trace_limit=2)
                results[side][approach] = result
                by_first = {}
                for first in ("attacker", "defender"):
                    rows = [r for r in result["episodes"] if r["first_strike"] == first]
                    by_first[first] = dict(battles=len(rows), wins=sum(r["win"] for r in rows))
                manifest["evaluations"][f"{side}_{approach}"] = dict(summary=result["summary"],
                    first_strike_outcomes=by_first, choices=dict(probe.choices))
                write_json(directory / "manifest.json", manifest)
        reference = [r for side in results.values() for r in side["unchanged"]["episodes"]]
        manifest["paired_interventions"] = {
            name: paired_gain([r for side in results.values() for r in side[name]["episodes"]], reference)
            for name in ("wait", "safe")}
        manifest["status"] = "diagnosed"
        print(json.dumps(manifest["paired_interventions"]), flush=True)
    except (TrainingStopped, KeyboardInterrupt):
        manifest["status"] = "stopped"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["weights_unchanged"] = sha256(args.checkpoint) == model_hash
        manifest["finished"] = datetime.now().isoformat()
        write_json(directory / "manifest.json", manifest)
        control.close("finished" if manifest["status"] == "diagnosed" else manifest["status"])
        assert manifest["weights_unchanged"]


if __name__ == "__main__":
    main()
