"""Read-only contact-placement probes after the stage 1 reward pilot stalls."""
import argparse
from collections import Counter
from datetime import datetime
import json
import logging
from pathlib import Path

import numpy as np
import torch

from stage0_diagnostics import audit
from train_stage1 import scene_bank, paired_gain
from train_curriculum import RL_DIR, EXE, sha256, write_json, BattleBatchMaskablePPO
from training_control import TrainingControl, TrainingStopped
from vt2_observation import (ACTION_OFFSET, ACTION_FEATURES, GLOBAL_OFFSET,
                             MAX_ACTIONS, MAX_UNITS, UNIT_FEATURES, encode_observation)
from contact_duel import solve, self_check


class ContactProbe:
    """Evaluation-only interventions, with the original full legal mask."""
    def __init__(self, model, placement="unchanged", exchange_choices=None):
        self.model, self.placement = model, placement
        self.exchange_choices = exchange_choices
        self.counts = Counter()

    def predict(self, obs, action_masks, deterministic=True):
        index, memory = self.model.predict(obs, action_masks=action_masks, deterministic=deterministic)
        index = int(index)
        actions = obs[ACTION_OFFSET:].reshape(MAX_ACTIONS, ACTION_FEATURES)
        selected = actions[index]
        if selected[3] > 0:
            same = ((actions[:, 3] > 0) & action_masks & (actions[:, 10] == selected[10])
                    & np.isclose(actions[:, 13], selected[13], atol=1e-7, rtol=0)
                    & np.isclose(actions[:, 14], selected[14], atol=1e-7, rtol=0))
            self.counts["attacks"] += 1
            self.counts["multiple_equal_estimates"] += int(same.sum() > 1)
            stationary = np.flatnonzero(same & (actions[:, 8] == 0))
            moving = np.flatnonzero(same & (actions[:, 8] > 0))
            if len(stationary):
                self.counts["stationary_available"] += 1
                if self.placement == "hold":
                    index = int(stationary[0])
                elif self.placement == "rotate" and len(moving):
                    index = int(moving[-1])
                elif self.placement == "exchange_optimal":
                    units = obs[:GLOBAL_OFFSET].reshape(MAX_UNITS, UNIT_FEATURES)
                    living = units[units[:, 1] > 0]
                    if len(living) == 2:
                        current = living[living[:, 3] > 0][0]
                        enemy = living[living[:, 2] < 0][0]
                        assert np.allclose(living[:, 17], 4 / 30) and np.all(living[:, 25:27] == 0)
                        assert np.allclose(living[:, 19:21], [7 / 100, 9 / 100]) and enemy[27] == 1
                        hp = [int(round(np.expm1(float(u[7]) * np.log1p(1e6)))) for u in (current, enemy)]
                        if self.exchange_choices[tuple(hp)]:
                            index = 0
                            self.counts["exchange_skips"] += 1
            self.counts["moving_attacks_selected"] += int(actions[index, 8] > 0)
        return index, memory


def information_probe(model, state):
    """Distinguish an unread rank from already-visible has_moved/speed inputs."""
    obs = encode_observation(state)
    changed = obs.copy()
    units = changed[:GLOBAL_OFFSET].reshape(MAX_UNITS, UNIT_FEATURES)
    present = units[:, 0] > 0
    units[present, 94] = np.linspace(.1, .9, int(present.sum()))
    with torch.no_grad():
        original = model.policy.mlp_extractor.features(torch.tensor(obs)[None])
        altered = model.policy.mlp_extractor.features(torch.tensor(changed)[None])
    return dict(raw_observation_changed=bool(np.any(obs != changed)),
                maximum_network_feature_change=max(float((a - b).abs().max()) for a, b in zip(original, altered)),
                has_moved_and_speed_are_already_read=True,
                limitation="Rank omission alone does not prove inadequate information for a two-unit battle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--per-side", type=int, default=500)
    parser.add_argument("--counts", type=int, nargs="+", default=[12, 20, 28, 40, 16, 24, 32, 48])
    parser.add_argument("--seed-start", type=int, default=62000)
    parser.add_argument("--contact-duel", action="store_true", help="Compare a restricted exchange baseline; no training")
    args = parser.parse_args()
    if args.per_side < 1:
        parser.error("--per-side must be positive")
    if not args.counts or min(args.counts) < 1 or max(args.counts) > 48:
        parser.error("Basic exchange diagnostic supports counts 1..48")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        parser.error("Use a new directory")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    foundation = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    hashes = {str(p.resolve()): sha256(p) for p in (foundation, args.candidate)}
    manifest = dict(stage=1, purpose="contact_placement_diagnostic", status="running",
                    started=datetime.now().isoformat(), executable_sha256=sha256(EXE),
                    model_hashes=hashes, weights_updated=False, evaluations={},
                    scenario_seeds=f"{args.seed_start} development bank; sealed tests remain unused",
                    counts=args.counts, seed_start=args.seed_start,
                    intervention="Change only an attack's placement when target, predicted damage and retaliation match; no training or mask change")
    control = TrainingControl(directory)
    try:
        frozen = BattleBatchMaskablePPO.load(foundation, device="cpu")
        candidate = BattleBatchMaskablePPO.load(args.candidate, device="cpu")
        exchange_choices = None
        if args.contact_duel:
            self_check()
            optimal, exchange_choices = solve(1200)
            attacking, _ = solve(1200, optimize=False)
            manifest["restricted_exchange"] = dict(
                assumptions="Two equal-speed swordsman stacks, constant defense, one retaliation, no luck/morale/spells, enemy always attacks, independent uniform damage; contact continues",
                limitation="This is not a proved upper bound for the full engine or its command-dependent PCG streams",
                equal_full_hp=[dict(count=n, optimal_win=float(optimal[n * 25, n * 25]),
                                    always_attack_win=float(attacking[n * 25, n * 25]))
                               for n in (12, 16, 20, 24, 28, 32, 40, 48)],
                skip_example=dict(own_hp=6, enemy_hp=6, optimal_win=float(optimal[6, 6]), always_attack_win=float(attacking[6, 6])),
                self_check_passed=True)
            manifest["intervention"] = "Keep the frozen pre-contact policy; use SKIP at contact only when the restricted exchange model prefers it. All actions remain legal."
        trace = json.loads((RL_DIR / "runs/stage0_20261008_1707/defender_model_traces.json").read_text(encoding="utf-8"))[0]
        manifest["information_probe"] = information_probe(frozen, trace["initial_state"])
        results = {}
        for side in ("attacker", "defender"):
            bank = scene_bank("equal", side, args.per_side * 2, args.seed_start, 1938, args.counts)
            bank = [s for s in bank if s["group"] == "equal/swordsman"]
            results[side] = {}
            policies = (("v002", frozen, "unchanged"), ("v002_exchange_optimal", frozen, "exchange_optimal")) if args.contact_duel else (
                ("v002", frozen, "unchanged"), ("candidate", candidate, "unchanged"),
                ("v002_hold", frozen, "hold"), ("v002_rotate", frozen, "rotate"))
            for name, model, placement in policies:
                probe = ContactProbe(model, placement, exchange_choices)
                result = audit(probe, bank, directory, side, name, control, trace_limit=2)
                results[side][name] = result
                manifest["evaluations"][f"{side}_{name}"] = dict(summary=result["summary"], choices=dict(probe.counts))
                write_json(directory / "manifest.json", manifest)
        manifest["paired_interventions"] = {}
        reference = [r for side in results.values() for r in side["v002"]["episodes"]]
        for name in results["attacker"]:
            if name == "v002":
                continue
            rows = [r for side in results.values() for r in side[name]["episodes"]]
            manifest["paired_interventions"][name] = paired_gain(rows, reference)
        manifest["status"] = "diagnosed"
        print(json.dumps(manifest["paired_interventions"]), flush=True)
    except (TrainingStopped, KeyboardInterrupt):
        manifest["status"] = "stopped"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["models_unchanged"] = all(sha256(Path(p)) == h for p, h in hashes.items())
        manifest["finished"] = datetime.now().isoformat()
        write_json(directory / "manifest.json", manifest)
        control.close("finished" if manifest["status"] == "diagnosed" else manifest["status"])
        assert manifest["models_unchanged"]


if __name__ == "__main__":
    main()
