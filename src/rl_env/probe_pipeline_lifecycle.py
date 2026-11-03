"""Real subprocess failure cleanup and memory-stop checkpoints; no PPO updates."""
import argparse
from functools import partial
import logging
import os
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    from training_resources import ResourceBudget, ResourcePressure, GB
    budget = ResourceBudget(4, 4 * GB, 2)
    budget.apply()
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    from parallel_battles import OwnedSubprocVecEnv, make_finite_env
    from train_curriculum import write_json
    from train_large_policy import batch, main as train_main
    from large_candidate_policy import build_large_model
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "scenes.json"
    write_json(path, batch(1000, 4))
    vec = OwnedSubprocVecEnv([partial(make_finite_env, path, "defender", "melee_v2", "vt2", budget.spec)
                             for _ in range(2)], start_method="spawn")
    identities = vec.env_method("worker_identity")
    try:
        vec.reset()
        # Deliberate ordinary Python exception in each owned worker. This tests
        # the error path that upstream SubprocVecEnv.close does not handle.
        try:
            vec.env_method("intentional_missing_method_for_cleanup_probe")
        except (EOFError, BrokenPipeError, OSError):
            pass
        else:
            raise AssertionError("Expected a worker-side AttributeError")
    finally:
        vec.close()
    leftovers = [row[key] for row in identities for key in ("worker_pid", "engine_pid") if psutil.pid_exists(row[key])]
    assert not leftovers, leftovers
    # A too-small soft budget must save an explicitly interrupted archive and
    # stop, not launch workers or lower the CPU restriction.
    try:
        train_main(["1", "--fresh", "--run-dir", str(directory / "memory_stop"),
                    "--max-cpus", "4", "--max-envs", "2", "--max-memory", "1G"])
    except ResourcePressure:
        pass
    else:
        raise AssertionError("Expected memory preflight refusal")
    archive = directory / "memory_stop/interrupted.zip"
    restored = build_large_model(archive)
    assert restored.architecture == "large_candidate_v1"
    write_json(directory / "verification.json", dict(worker_failure_cleaned=True, owned_processes=identities,
               leftovers=leftovers, memory_stop_checkpoint=str(archive), checkpoint_reload=True, training_updates=0))
    print("worker failure cleanup / memory-stop checkpoint reload passed")


if __name__ == "__main__":
    main()
