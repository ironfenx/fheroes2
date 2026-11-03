"""Larger development confirmation; never consumes sealed final tests."""
import argparse
from datetime import datetime
import json
import logging
from pathlib import Path

import torch

from train_stage1 import scene_bank, run_evaluation, paired_gain
from train_curriculum import RL_DIR, EXE, sha256, write_json, BattleBatchMaskablePPO
from training_control import TrainingControl, TrainingStopped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=62000)
    parser.add_argument("--counts", type=int, nargs="+", default=[12, 20, 28, 40, 16, 24, 32, 48])
    parser.add_argument("--sampled", action="store_true")
    args = parser.parse_args()
    if args.per_group < 1 or not args.counts or min(args.counts) < 1:
        parser.error("Battle budget and counts must be positive")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        parser.error("Use a new directory")
    control = TrainingControl(directory)
    model_hash = sha256(args.checkpoint)
    manifest = dict(stage=1, purpose="development_confirmation", status="running", checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=model_hash, executable_sha256=sha256(EXE), started=datetime.now().isoformat(), results={},
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    scope="standard Stage 1 development" if args.counts == [12, 20, 28, 40, 16, 24, 32, 48] else "teaching subgroup only; does not grant Stage 1 promotion")
    try:
        models = {"candidate": BattleBatchMaskablePPO.load(args.checkpoint, device="cpu"),
                  "v002": BattleBatchMaskablePPO.load(RL_DIR / "ppo_fheroes2_baseline_v002.zip", device="cpu")}
        result_sets = {}
        for side in ("attacker", "defender"):
            bank = scene_bank("equal", side, args.per_group * 2, args.seed_start, 1938, args.counts)
            result_sets[side] = {}
            for policy in ("wait_attack", "heuristic", "v002", "candidate") + (("candidate_sampled",) if args.sampled else ()):
                selected_model = models["candidate"] if policy == "candidate_sampled" else models.get(policy)
                decision = "stochastic" if policy == "candidate_sampled" else "deterministic" if policy in models else policy
                result = run_evaluation(selected_model, bank, directory, f"{side}_{policy}", side, control, decision)
                result_sets[side][policy] = result
                manifest["results"][f"{side}_{policy}"] = result["summary"]
                write_json(directory / "manifest.json", manifest)
        candidate_rows, reference_rows = [], []
        for side, results in result_sets.items():
            reference = max((results[p] for p in ("wait_attack", "heuristic")), key=lambda r: r["summary"]["equal/swordsman"]["win_rate"])
            candidate_rows.extend(results["candidate"]["episodes"])
            reference_rows.extend(reference["episodes"])
        gain = paired_gain(candidate_rows, reference_rows)
        rates = [result_sets[s]["candidate"]["summary"]["equal/swordsman"]["win_rate"] for s in result_sets]
        manifest["candidate_macro_win"] = sum(rates) / len(rates)
        manifest["paired_gain"] = gain
        manifest["development_gate"] = manifest["candidate_macro_win"] >= .70 and min(rates) >= .60 and gain["layout_macro_gain"] >= .03 and gain["lower95"] > 0
        manifest["sampled_development_gate"] = None
        if args.sampled:
            sampled_rows = [row for results in result_sets.values() for row in results["candidate_sampled"]["episodes"]]
            sampled_gain = paired_gain(sampled_rows, reference_rows)
            sampled_rates = [result_sets[s]["candidate_sampled"]["summary"]["equal/swordsman"]["win_rate"] for s in result_sets]
            manifest["sampled_macro_win"] = sum(sampled_rates) / len(sampled_rates)
            manifest["sampled_paired_gain"] = sampled_gain
            manifest["sampled_development_gate"] = manifest["sampled_macro_win"] >= .70 and min(sampled_rates) >= .60 and sampled_gain["layout_macro_gain"] >= .03 and sampled_gain["lower95"] > 0
            manifest["development_gate"] &= manifest["sampled_development_gate"]
        manifest["status"] = "confirmed" if manifest["development_gate"] else "not_confirmed"
        print(json.dumps({k: manifest[k] for k in ("status", "candidate_macro_win", "paired_gain")}), flush=True)
    except (TrainingStopped, KeyboardInterrupt):
        manifest["status"] = "stopped"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["weights_unchanged"] = sha256(args.checkpoint) == model_hash
        manifest["finished"] = datetime.now().isoformat()
        write_json(directory / "manifest.json", manifest)
        control.close("stopped" if manifest["status"] == "stopped" else "failed" if manifest["status"] == "failed" else "finished")


if __name__ == "__main__":
    main()
