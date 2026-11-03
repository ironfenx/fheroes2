"""Real zero-decision scene accounting and 2->1 worker resizing at update boundaries."""
import argparse
import json
import logging
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    from training_resources import ResourceBudget, GB
    budget = ResourceBudget(4, 4 * GB, 2)
    budget.apply()
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    from large_candidate_policy import build_large_model
    from train_large_policy import batch
    from train_stage2 import train_update
    from train_curriculum import write_json
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    model = build_large_model(fresh=True)
    model.n_epochs = 1
    model.learning_audit_enabled = True
    bank = [dict(seed=99_100_000+i, dummy=False, attacker=[dict(monster=1, count=1)],
                 defender=[dict(monster=3, count=1000)], group="zero_decision") for i in range(8)]
    bank += batch(1200, 8)
    result = train_update(model, directory, "attacker", 0, bank, 1e-4, 0.01, "melee_v2", envs=2, resource_budget=budget)
    rows = [json.loads(line) for line in (directory / "training_episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    zero = [row for row in rows if row.get("zero_decision")]
    assert len(zero) >= 8 and all(row["length"] == 0 and row["actions"] == {} for row in zero), zero
    assert result["learning"]["samples"] == sum(row["length"] for row in rows)
    assert result["learning"]["zero_decision_removed"] == len(zero)
    result_one = train_update(model, directory, "defender", 1, batch(1201, 8),
                              1e-4, 0.01, "melee_v2", envs=1, resource_budget=budget)
    assert model.n_envs == result_one["envs"] == 1 and result_one["battles"] == 8
    write_json(directory / "verification.json", dict(two_env=result, resized_one_env=result_one,
               zero_decision_logged=True, zero_decision_excluded_from_ppo=True))
    print("zero-decision accounting / no fabricated PPO transition / 2->1 worker resize passed")


if __name__ == "__main__":
    main()
