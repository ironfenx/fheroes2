"""Finite control/spatial PPO ablation using the existing complete-battle pipeline."""
import argparse
import json
import logging
import os
import time
from pathlib import Path

from training_resources import ResourceBudget, memory_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--spatial", action="store_true")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--battles", type=int, default=120)
    parser.add_argument("--start-index", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cpus", type=int, default=8)
    parser.add_argument("--max-memory", type=memory_bytes, default="6G")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    if min(args.rounds, args.battles, args.envs) < 1 or args.learning_rate <= 0:
        parser.error("rounds/battles/envs/lr must be positive")
    budget = ResourceBudget(args.max_cpus, args.max_memory, args.envs)
    budget.apply()
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    import torch
    from large_candidate_policy import build_large_model
    from train_large_policy import batch
    from train_stage2 import train_update
    from train_curriculum import write_json, sha256, EXE
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    model = build_large_model(args.source, args.learning_rate, spatial=args.spatial, seed=args.seed)
    # Spatial migration resets Adam. Reset it in the continued-base control too,
    # and reseed after construction, so these are not hidden treatment changes.
    model.policy.optimizer = model.policy.optimizer_class(model.policy.parameters(), lr=args.learning_rate,
                                                         **model.policy.optimizer_kwargs)
    model.n_epochs, model.batch_size, model.target_kl = 2, 32, .004
    model.learning_audit_enabled = True
    model.set_random_seed(args.seed)
    initial_spatial = {n: p.detach().clone() for n, p in model.policy.named_parameters()
                       if "spatial" in n or "pair_encoder" in n}
    write_json(directory / "manifest.json", dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               architecture=getattr(model, "architecture", "large_candidate_v1"), source_sha256=sha256(args.source),
               engine_sha256=sha256(EXE), schema=9768, actions=256, reward="melee_v2", optimizer_reset_both_arms=True,
               seed_after_construction=args.seed, epochs=2, target_kl=.004, entropy=.01,
               parameters=sum(p.numel() for p in model.policy.parameters()), publication=False))
    rows, status, error = [], "running", None
    started = time.perf_counter()
    try:
        for r in range(args.rounds):
            begin = time.perf_counter()
            index = args.start_index + r
            scenes = batch(index, args.battles)
            row = dict(round=r + 1, bank_index=index, sides={})
            for side in ("defender", "attacker"):
                row["sides"][side] = train_update(model, directory, side, r * 2 + int(side == "attacker"),
                    scenes, args.learning_rate, .01, "melee_v2", envs=args.envs, resource_budget=budget)
            row["seconds"] = time.perf_counter() - begin
            rows.append(row)
            write_json(directory / "rounds.json", rows)
            brief = {side: {k: row["sides"][side][k] for k in ("wins", "battles", "mean_reward", "mean_length")}
                     for side in row["sides"]}
            print(json.dumps(dict(round=r + 1, seconds=row["seconds"], **brief), ensure_ascii=False), flush=True)
            if (r + 1) % 10 == 0 or r + 1 == args.rounds:
                model.spatial_stage_round = r + 1
                model.save(directory / f"stage_{r+1:03d}.zip")
        status = "completed"
    except BaseException as exc:
        status, error = "failed", repr(exc)
        model._resource_budget = None
        model.save(directory / "interrupted.zip")
        raise
    finally:
        changes = {name: float((parameter.detach() - initial_spatial[name]).norm())
                   for name, parameter in model.policy.named_parameters() if name in initial_spatial}
        write_json(directory / "spatial_parameter_changes.json", changes)
        write_json(directory / "resources.json", budget.samples)
        write_json(directory / "status.json", dict(status=status, error=error, completed_rounds=len(rows),
                   seconds=time.perf_counter() - started, publication=False))


if __name__ == "__main__":
    main()
