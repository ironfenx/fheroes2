"""Continue a Stage 1 candidate through a controlled development curriculum.

This runner is deliberately separate from ``train_stage1.py``: it accepts a
development checkpoint produced by an earlier pilot, records its provenance,
and never promotes a model.  It keeps the same pause/resume/stop protocol and
the same engine evaluation as the normal Stage 1 runner.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import logging
from pathlib import Path
import shutil

import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from candidate_policy import (
    CandidateActorCriticPolicy,
    ExchangeCandidateActorCriticPolicy,
    TacticalCandidateActorCriticPolicy,
    ExchangeAwareTacticalCandidateActorCriticPolicy,
    IndependentExchangeAwareTacticalCandidateActorCriticPolicy,
    SideCandidateActorCriticPolicy,
    IndependentSideCandidateActorCriticPolicy,
    TimingCandidateActorCriticPolicy,
    DecisionCandidateActorCriticPolicy,
)
from train_curriculum import (
    RL_DIR,
    EXE,
    BattleBatchMaskablePPO,
    Fheroes2SB3Wrapper,
    TrainingLog,
    configure_chinese_tensorboard,
    engine,
    save_model_metadata,
    sha256,
    validate_model_spaces,
    write_json,
)
from train_stage1 import (
    run_evaluation,
    training_bank,
    validation_bank,
    scores,
)
from training_control import TrainingControl, TrainingStopped


POLICIES = {
    cls.__name__: cls for cls in (
        CandidateActorCriticPolicy,
        ExchangeCandidateActorCriticPolicy,
        TacticalCandidateActorCriticPolicy,
        ExchangeAwareTacticalCandidateActorCriticPolicy,
        IndependentExchangeAwareTacticalCandidateActorCriticPolicy,
        SideCandidateActorCriticPolicy,
        IndependentSideCandidateActorCriticPolicy,
        TimingCandidateActorCriticPolicy,
        DecisionCandidateActorCriticPolicy,
    )
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs="+", required=True)
    parser.add_argument("--steps-per-round", type=int, default=24000)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--train-seed-start", type=int, default=170000)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--entropy-coef", type=float, default=.02)
    parser.add_argument("--reward-version", default="melee_stage1_h_mutual")
    parser.add_argument("--regret-weight", type=float, default=2.)
    parser.add_argument("--approach-weight", type=float, default=.5)
    parser.add_argument("--step-cost", type=float, default=.02)
    parser.add_argument("--validation-per-group", type=int, default=64)
    parser.add_argument("--scene-multiplier", type=int, default=2)
    args = parser.parse_args()
    if min(args.counts, default=0) < 1 or max(args.counts, default=0) > 48:
        parser.error("counts must be in 1..48")
    if min(args.steps_per_round, args.rounds, args.validation_per_group, args.scene_multiplier) < 1:
        parser.error("budgets must be positive")
    if args.learning_rate <= 0 or args.entropy_coef < 0:
        parser.error("learning-rate must be positive and entropy-coef nonnegative")

    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    resume = args.resume.resolve()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        parser.error("run directory already contains a manifest")
    source_hash = sha256(resume)
    manifest = dict(
        stage=1,
        purpose="development_continuation",
        status="running",
        source_checkpoint=str(resume),
        source_checkpoint_sha256=source_hash,
        executable_sha256=sha256(EXE),
        started=datetime.now().isoformat(),
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rounds=[],
        promotion=None,
        weights_updated=False,
        note="Development curriculum only; stage gates and independent confirmation remain mandatory.",
    )
    write_json(directory / "manifest.json", manifest)
    control = TrainingControl(directory)
    model = None
    vec = None
    try:
        checkpoint = resume
        validation = {side: validation_bank(side, args.validation_per_group)
                      for side in ("attacker", "defender")}
        for round_index in range(args.rounds):
            with ExitStack() as stack:
                bases = []
                for side in ("attacker", "defender"):
                    file = directory / f"training_{side}_round{round_index}.json"
                    write_json(file, training_bank(side, round_index, tuple(args.counts),
                                                   args.train_seed_start, args.scene_multiplier))
                    bases.append(stack.enter_context(engine(file, side, control,
                                                            reward_version=args.reward_version)))
                vec = DummyVecEnv([lambda base=base: Fheroes2SB3Wrapper(base) for base in bases])
                stack.callback(vec.close)
                model = BattleBatchMaskablePPO.load(
                    checkpoint, env=vec, device="cpu", seed=args.seed,
                    learning_rate=args.learning_rate, ent_coef=args.entropy_coef)
                validate_model_spaces(model)
                for base in bases:
                    base.shaping_gamma = model.gamma
                    base.exchange_regret_weight = args.regret_weight
                    base.approach_potential_weight = args.approach_weight
                    base.step_cost = args.step_cost
                model.set_random_seed(args.seed + round_index)
                model.set_logger(configure_chinese_tensorboard(str(directory / "tensorboard"), "stage1"))
                model.logger.output_formats = [o for o in model.logger.output_formats
                                               if o.__class__.__name__ != "HumanOutputFormat"]
                stack.callback(model.logger.close)
                callback = TrainingLog(directory / "training_episodes.jsonl", 1, control)
                before = model.num_timesteps
                control.poll(f"development continuation round {round_index}")
                model.learn(total_timesteps=args.steps_per_round, callback=callback,
                            reset_num_timesteps=False)
                checkpoint = directory / f"round{round_index}.zip"
                model.save(checkpoint)
                model.save(directory / "latest.zip")
                save_model_metadata(str(checkpoint.with_suffix("")),
                                    reward_version=args.reward_version,
                                    policy_class=f"{type(model.policy).__module__}.{type(model.policy).__name__}",
                                    training_timesteps=model.num_timesteps,
                                    source_model_sha256=source_hash,
                                    development_continuation=True)
                round_result = {side: run_evaluation(
                    model, validation[side], directory,
                    f"validation_round{round_index}_{side}", side, control)
                                for side in validation}
                summary = scores(round_result)
                manifest["rounds"].append(dict(
                    round=round_index,
                    checkpoint=str(checkpoint),
                    checkpoint_sha256=sha256(checkpoint),
                    trained_actions=model.num_timesteps - before,
                    total_timesteps=model.num_timesteps,
                    validation=summary,
                ))
                manifest["weights_updated"] = True
                write_json(directory / "manifest.json", manifest)
                print(json.dumps(summary, ensure_ascii=False), flush=True)
        manifest["status"] = "finished"
    except (TrainingStopped, KeyboardInterrupt):
        manifest["status"] = "stopped"
        if model is not None:
            checkpoint = directory / "interrupted.zip"
            model.save(checkpoint)
            manifest["interrupted_checkpoint"] = str(checkpoint)
            manifest["interrupted_checkpoint_sha256"] = sha256(checkpoint)
            manifest["weights_updated"] = True
            print(f"Stopped and saved: {checkpoint}", flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["finished"] = datetime.now().isoformat()
        write_json(directory / "manifest.json", manifest)
        control.close("stopped" if manifest["status"] == "stopped" else
                      "failed" if manifest["status"] == "failed" else "finished")
        assert sha256(resume) == source_hash


if __name__ == "__main__":
    main()
