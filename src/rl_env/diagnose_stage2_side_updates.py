"""Measure basic-skill changes after each side's standard PPO update.

This is a bounded training diagnostic, not a read-only evaluation. Rule AI
remains the opponent only; the same fixed development bank measures each
checkpoint. No policy weights or legal actions are frozen or overridden.
"""
import argparse
from datetime import datetime
from pathlib import Path

import torch

from candidate_policy import CandidateActorCriticPolicy
from train_curriculum import BattleBatchMaskablePPO, EXE, sha256, write_json
from train_stage2 import run_evaluation, scene_bank, train_update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--ppo-seed", type=int, default=197)
    args = parser.parse_args()
    source = args.resume.resolve()
    if not source.is_file() or not 0 <= args.ppo_seed < 2**32:
        parser.error("An existing checkpoint and unsigned 32-bit PPO seed are required")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    source_hash, engine_hash = sha256(source), sha256(EXE)
    torch.set_num_threads(1)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    assert type(model.policy) is CandidateActorCriticPolicy
    assert not model.approach_only_updates
    assert all(parameter.requires_grad for parameter in model.policy.parameters())
    model.set_random_seed(args.ppo_seed)
    scenes = scene_bank(34_600_000, 120, "consolidation")
    validation = scene_bank(41_700_000, 80, "consolidation")
    manifest = dict(status="running", started=datetime.now().isoformat(), mode="pure_ppo_diagnostic",
                    source_model=str(source), source_sha256=source_hash, executable_sha256=engine_hash,
                    ppo_seed=args.ppo_seed, reward_version="melee_v2", learning_rate=3e-4,
                    entropy_coef=.01, side_order=["defender", "attacker"],
                    training_scenes=scenes, validation_scenes=validation, updates=[])
    write_json(directory / "manifest.json", manifest)
    try:
        manifest["initial_evaluation"] = run_evaluation(model, directory, "initial", validation)
        write_json(directory / "manifest.json", manifest)
        for index, side in enumerate(manifest["side_order"]):
            before = {name: parameter.detach().clone() for name, parameter in model.policy.named_parameters()}
            epochs_before = model._n_updates
            training = train_update(model, directory, side, index, scenes, 3e-4, .01)
            changed = [name for name, parameter in model.policy.named_parameters()
                       if not torch.equal(before[name], parameter)]
            assert changed, "No parameter changed in the PPO update"
            checkpoint = directory / f"checkpoint_after_{side}.zip"
            model.save(checkpoint)
            manifest["updates"].append(dict(side=side, training=training, checkpoint=str(checkpoint),
                                           checkpoint_sha256=sha256(checkpoint), changed_parameters=changed,
                                           optimizer_epochs=model._n_updates - epochs_before,
                                           evaluation=run_evaluation(model, directory, f"after_{side}", validation)))
            write_json(directory / "manifest.json", manifest)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["finished"] = datetime.now().isoformat()
        manifest["source_unchanged"] = source_hash == sha256(source)
        manifest["engine_unchanged"] = engine_hash == sha256(EXE)
        write_json(directory / "manifest.json", manifest)
        assert manifest["source_unchanged"] and manifest["engine_unchanged"]


if __name__ == "__main__":
    main()
