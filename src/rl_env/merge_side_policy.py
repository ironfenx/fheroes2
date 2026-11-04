"""Merge independently trained attacker and defender heads.

The side_v2 policy deliberately keeps the two perspectives disjoint.  This
utility combines the attacker branch from one checkpoint with the defender
branch from another while preserving the common VT2 action space and legal
mask.  It is intended for development experiments; the result must still be
evaluated on fresh scenes before any promotion.
"""
import argparse
import json
from pathlib import Path

from candidate_policy import IndependentSideCandidateActorCriticPolicy
from train_curriculum import BattleBatchMaskablePPO, RL_DIR, sha256, save_model_metadata, validate_model_spaces


def copy_branch(destination, source, branch):
    for name in (f"context_{branch}", f"scorer_{branch}", f"critic_{branch}"):
        getattr(destination.policy.mlp_extractor, name).load_state_dict(
            getattr(source.policy.mlp_extractor, name).state_dict()
        )


def merge(attacker_checkpoint, defender_checkpoint, output):
    attacker = BattleBatchMaskablePPO.load(attacker_checkpoint, device="cpu")
    merged = BattleBatchMaskablePPO.load(defender_checkpoint, device="cpu")
    validate_model_spaces(attacker)
    validate_model_spaces(merged)
    if type(attacker.policy) is not IndependentSideCandidateActorCriticPolicy:
        raise ValueError("attacker checkpoint must use side_v2")
    if type(merged.policy) is not IndependentSideCandidateActorCriticPolicy:
        raise ValueError("defender checkpoint must use side_v2")
    copy_branch(merged, attacker, "attacker")
    # A merged checkpoint should not resume either source optimizer's moments.
    # The policy branches are independent, while value_net is shared and has
    # no meaningful source-specific optimizer state after this operation.
    merged.policy.optimizer.state.clear()
    merged.save(output)
    save_model_metadata(str(Path(output).with_suffix("")),
                        reward_version="melee_v2+melee_stage1_f_regret_side_merge",
                        policy_class=f"{type(merged.policy).__module__}.{type(merged.policy).__name__}",
                        training_timesteps=int(merged.num_timesteps),
                        source_model_sha256=sha256(RL_DIR / "ppo_fheroes2_baseline_v002.zip"),
                        attacker_checkpoint=str(Path(attacker_checkpoint).resolve()),
                        attacker_checkpoint_sha256=sha256(attacker_checkpoint),
                        defender_checkpoint=str(Path(defender_checkpoint).resolve()),
                        defender_checkpoint_sha256=sha256(defender_checkpoint),
                        optimizer_reset=True)
    provenance = Path(output).with_suffix(".merge.json")
    provenance.write_text(json.dumps({
        "attacker_checkpoint": str(Path(attacker_checkpoint).resolve()),
        "attacker_checkpoint_sha256": sha256(attacker_checkpoint),
        "defender_checkpoint": str(Path(defender_checkpoint).resolve()),
        "defender_checkpoint_sha256": sha256(defender_checkpoint),
        "output": str(Path(output).resolve()),
        "output_sha256": sha256(output),
        "policy": "side_v2",
        "copied_branches": ["context_attacker", "scorer_attacker", "critic_attacker"],
        "weights_updated": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacker-checkpoint", type=Path, required=True)
    parser.add_argument("--defender-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    merge(args.attacker_checkpoint, args.defender_checkpoint, args.output)
    print(f"Merged side_v2 checkpoint: {args.output}")


if __name__ == "__main__":
    main()
