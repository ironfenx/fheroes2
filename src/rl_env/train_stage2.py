"""Pure-PPO Stage 2: train the existing candidate policy on multi-stack battles.

This is intentionally separate from the stage-1 experiments.  It keeps the
existing observation, legal-action mask, and ``melee_v2`` reward unchanged.
``--policy-version side_v2`` optionally duplicates the inherited policy into
independent attacker and defender networks; ``side_units_v1`` also adds
nearest-unit geometry to MOVE candidates. ``--train-groups`` optionally
filters PPO rollouts while leaving the validation bank unchanged. Rule AI is
only the opponent; its actions are never read as training targets. Every
artefact belongs to the supplied run directory.
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from candidate_policy import (CandidateActorCriticPolicy, IndependentSideCandidateActorCriticPolicy,
                              UnitGeometryCandidateActorCriticPolicy, migrate_independent_side_policy,
                              migrate_unit_geometry_policy)
from melee_env import MeleeTrainingEnv
from train_curriculum import (BattleBatchMaskablePPO, EXE, TrainingLog, engine,
                              evaluate, sha256, write_json)
from train_ppo import (Fheroes2SB3Wrapper, _model_state_is_finite, configure_chinese_tensorboard,
                       validate_model_spaces)


RL_DIR = Path(__file__).resolve().parent

SCENE_FAMILIES = {
    "duel": (
        ("two_swordsmen", ((6, 16), (6, 24))),
    ),
    "base": (
        ("two_swordsmen", ((6, 16), (6, 24))),
        ("swordsmen_peasants", ((6, 20), (1, 80))),
    ),
    "broad": (
        ("two_swordsmen", ((6, 16), (6, 24))),
        ("swordsmen_peasants", ((6, 20), (1, 80))),
        ("pikemen_archers", ((4, 20), (2, 24))),
        ("cavalry_pikemen", ((8, 12), (4, 20))),
    ),
    "expanded": (
        ("two_swordsmen", ((6, 16), (6, 24))),
        ("swordsmen_peasants", ((6, 20), (1, 80))),
        ("pikemen_archers", ((4, 20), (2, 24))),
        ("cavalry_pikemen", ((8, 12), (4, 20))),
        ("melee_ranged_mix", ((4, 20), (2, 24), (6, 16))),
        ("cavalry_ranged_mix", ((8, 12), (2, 22), (4, 18))),
    ),
    "advanced": (
        ("two_swordsmen", ((6, 16), (6, 24))),
        ("swordsmen_peasants", ((6, 20), (1, 80))),
        ("pikemen_archers", ((4, 20), (2, 24))),
        ("cavalry_pikemen", ((8, 12), (4, 20))),
        ("melee_ranged_mix", ((4, 20), (2, 24), (6, 16))),
        ("cavalry_ranged_mix", ((8, 12), (2, 22), (4, 18))),
        ("archer_vanguard_attacker", ((2, 32), (4, 24), (6, 20)), ((2, 20), (4, 18), (6, 14))),
        ("archer_vanguard_defender", ((2, 20), (4, 18), (6, 14)), ((2, 32), (4, 24), (6, 20))),
        ("cavalry_vanguard_attacker", ((8, 16), (4, 24), (2, 26)), ((8, 10), (4, 16), (2, 18))),
        ("cavalry_vanguard_defender", ((8, 10), (4, 16), (2, 18)), ((8, 16), (4, 24), (2, 26))),
    ),
}
SCENE_FAMILIES["consolidation"] = (
    *SCENE_FAMILIES["expanded"],
    ("dummy/peasant", ((1, 20),)),
    ("dummy/swordsman", ((6, 20),)),
    ("equal/peasant", ((1, 20),)),
    ("equal/swordsman", ((6, 20),)),
)
SCENE_FAMILIES["peasant_defense"] = (
    ("swordsmen_vs_peasants", ((6, 20),), ((1, 80),)),
)

# Extended curriculum: the ten accepted families plus one new-arity unit family.
# Kept in its own set so every existing script that assumes len==10 keeps working.
# Wolf = Monster::WOLF (id 15): narrow ground, speed 6, 25 HP, 3-5 damage.
SCENE_FAMILIES["consolidation11"] = (
    *SCENE_FAMILIES["consolidation"],
    ("wolves", ((15, 24), (15, 24))),
)

# Second new-arity unit: goblin = Monster::GOBLIN (id 12), narrow ground, speed 5.
SCENE_FAMILIES["consolidation12"] = (
    *SCENE_FAMILIES["consolidation11"],
    ("goblins", ((12, 40), (12, 40))),
)

# Orc = Monster::ORC (id 13): a shooter, unlike every family above.
SCENE_FAMILIES["consolidation13"] = (
    *SCENE_FAMILIES["consolidation12"],
    ("orcs", ((13, 40), (13, 40))),
)

# Shooter-versus-melee pairs: the orc mirror is degenerate (the defender wins ~3%
# with the native AI), so the informative question is whether a shooter side and a
# melee side are both played sensibly.
SCENE_FAMILIES["orc_pairs"] = (
    ("orcs_vs_swordsmen", ((13, 40), (6, 24))),
    ("swordsmen_vs_orcs", ((6, 24), (13, 40))),
)

# Gargoyle = Monster::GARGOYLE (id 31): flying, so it needs the open-distance
# branch in route_distances rather than the walking one.
SCENE_FAMILIES["flying_pairs"] = (
    ("gargoyles", ((31, 24), (31, 24))),
    ("gargoyles_vs_swordsmen", ((31, 24), (6, 24))),
)

# The three monsters where the sweep found the model behind the native AI.
SCENE_FAMILIES["consolidation14"] = (
    *SCENE_FAMILIES["consolidation11"],
    ("champions", ((9, 30), (9, 30))),
    ("gargoyles", ((31, 30), (31, 30))),
    ("rocs", ((43, 30), (43, 30))),
)

# Veteran pikeman (id 5): the only monster the corrected sweep found behind.
SCENE_FAMILIES["consolidation15"] = (
    *SCENE_FAMILIES["consolidation11"],
    ("veteran_pikemen", ((5, 30), (5, 30))),
)

# Single-family probe: the undead pairing the model collapses on.
SCENE_FAMILIES["skelvamp"] = (
    ("skeleton_vampire", ((48, 30), (53, 8))),
)

# The eleven curriculum families plus the undead pair, for rehearsal training.
SCENE_FAMILIES["consolidation12u"] = (
    *SCENE_FAMILIES["consolidation11"],
    ("skeleton_vampire", ((48, 30), (53, 8))),
)


def scene_bank(seed_start: int, battles_per_update: int, scene_set="base"):
    """Return a fixed, balanced bank used identically from both perspectives."""
    families = SCENE_FAMILIES[scene_set]
    if battles_per_update < len(families) or battles_per_update % len(families):
        raise ValueError(f"battles_per_update must be a multiple of {len(families)} for {scene_set}")
    scenes = []
    for family_index, family in enumerate(families):
        name, attacker_troops, defender_troops = (family if len(family) == 3 else (*family, family[1]))
        for index in range(battles_per_update // len(families)):
            if name.startswith(("dummy/", "equal/")):
                attacker_troops = defender_troops = ((attacker_troops[0][0], (12, 20, 28, 40)[index % 4]),)
            scenes.append(dict(
                seed=seed_start + family_index * 10_000 + index,
                dummy=name.startswith("dummy/"),
                attacker=[dict(monster=monster, count=count) for monster, count in attacker_troops],
                defender=[dict(monster=monster, count=count) for monster, count in defender_troops],
                group=name,
            ))
    return scenes


def perspective_scenes(scenes, side):
    # The engine implements the left army as the dummy. Sending PPO to that
    # army would bypass the bridge, so only the defender trains these scenes.
    return [scene for scene in scenes if side == "defender" or not scene["dummy"]]


def select_training_scenes(scenes, groups=()):
    if not groups:
        return scenes
    available = {scene["group"] for scene in scenes}
    unknown = set(groups) - available
    if unknown:
        raise ValueError(f"Unknown training groups: {', '.join(sorted(unknown))}")
    return [scene for scene in scenes if scene["group"] in groups]


def reset_inactive_side_optimizer_state(policy, side):
    if type(policy) not in (IndependentSideCandidateActorCriticPolicy, UnitGeometryCandidateActorCriticPolicy):
        return
    inactive = "defender" if side == "attacker" else "attacker"
    prefixes = tuple(f"mlp_extractor.{name}_{inactive}." for name in ("context", "scorer", "critic"))
    for name, parameter in policy.named_parameters():
        if name.startswith(prefixes):
            policy.optimizer.state.pop(parameter, None)


def validate_training_run(rows):
    """Fail immediately rather than hiding an invalid PPO transition."""
    if len(rows) == 0:
        raise RuntimeError("No completed battles were recorded")
    invalid = [row for row in rows if row["termination_reason"] != "army_defeated"]
    if invalid:
        raise RuntimeError(f"Unexpected battle termination: {invalid[0]}")


def train_update(model, directory, side, update_index, scenes, learning_rate, entropy_coef, reward_version,
                 *, envs=1, resource_budget=None):
    if envs > 1 or resource_budget is not None:
        from parallel_battles import parallel_train_update
        return parallel_train_update(model, directory, side, update_index, scenes, learning_rate,
                                     entropy_coef, reward_version, envs, resource_budget)
    scenes = perspective_scenes(scenes, side)
    from release_gate import require_training_mix
    from vt2_observation import SPELL_OBS_DIM, SPELL_OBS_SCHEMA, OBS_SCHEMA
    require_training_mix(model, scenes)
    model.battles_per_update = len(scenes)
    scene_file = directory / f"train_update{update_index:02d}_{side}_scenarios.json"
    write_json(scene_file, scenes)
    schema = SPELL_OBS_SCHEMA if model.observation_space.shape == (SPELL_OBS_DIM,) else OBS_SCHEMA
    with engine(scene_file, side, reward_version=reward_version, observation_schema=schema) as base:
        vec = DummyVecEnv([lambda: Fheroes2SB3Wrapper(base, observation_schema=schema)])
        try:
            model.set_env(vec, force_reset=True)
            reset_inactive_side_optimizer_state(model.policy, side)
            model.learning_rate = learning_rate
            model.lr_schedule = lambda _progress: learning_rate
            model.ent_coef = entropy_coef
            model.set_logger(configure_chinese_tensorboard(str(directory / "tensorboard"), "stage2"))
            # BattleBatchMaskablePPO always completes its battle batch before
            # returning, so a one-step request is precisely one PPO update.
            callback = TrainingLog(directory / "training_episodes.jsonl", f"stage2/{side}")
            previous_rows = len(callback.rows)
            model.learn(total_timesteps=1, callback=callback, reset_num_timesteps=False)
            validate_training_run(callback.rows[previous_rows:])
            if len(callback.rows) != len(scenes):
                raise RuntimeError("PPO battle count does not match its side's scene bank")
            if not _model_state_is_finite(model):
                raise RuntimeError("PPO produced a non-finite parameter or optimizer state")
            return dict(side=side, battles=len(callback.rows), timesteps=model.num_timesteps,
                        wins=sum(row["win"] for row in callback.rows),
                        mean_reward=float(np.mean([row["reward"] for row in callback.rows]),),
                        mean_length=float(np.mean([row["length"] for row in callback.rows])),
                        action_counts={key: sum(row["actions"].get(key, 0) for row in callback.rows)
                                       for key in ("SKIP", "MOVE", "ATTACK")})
        finally:
            model.logger.close()
            vec.close()


def run_evaluation(model, directory, name, scenes, reward_version="melee_v2"):
    """Evaluate both perspectives and retain raw episodes for later comparison."""
    # evaluate() seeds its sampling for repeatable comparisons. Preserve the
    # CPU PPO stream so validation does not reset the next training rollout.
    with torch.random.fork_rng(devices=[]):
        return {side: evaluate(model, perspective_scenes(scenes, side), directory, f"{name}_{side}",
                               agent_side=side, diagnostics=True, reward_version=reward_version)
                for side in ("attacker", "defender")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--resume", type=Path, default=RL_DIR / "ppo_fheroes2_baseline_v002.zip")
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--battles-per-update", type=int, default=32)
    parser.add_argument("--validation-per-family", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--ppo-seed", type=int, default=42,
                        help="Independent PPO sampling/optimizer seed, preserved across validation")
    parser.add_argument("--scene-set", choices=tuple(SCENE_FAMILIES), default="base")
    parser.add_argument("--train-groups", nargs="+",
                        help="Optionally restrict PPO rollouts to named groups in the selected scene set")
    parser.add_argument("--policy-version", choices=("shared", "side_v2", "side_units_v1", "spell_mechanism_v1"), default="shared",
                        help="Use the shared policy, independent side networks, or MOVE unit-geometry inputs")
    parser.add_argument("--reward-version", choices=("melee_v2", "melee_v3", "melee_v4"), default="melee_v2")
    parser.add_argument("--training-side", choices=("both", "attacker", "defender"), default="both",
                        help="Train both perspectives or isolate one side for a PPO ablation")
    parser.add_argument("--train-seed-start", type=int, default=17_600_000,
                        help="Base seed; each PPO update receives a disjoint scene bank")
    parser.add_argument("--validation-seed-start", type=int, default=27_700_000,
                        help="Development validation seeds, separate from every training update")
    args = parser.parse_args()
    if args.updates < 1 or args.validation_per_family < 1:
        parser.error("updates and validation-per-family must be positive")
    if args.learning_rate <= 0 or args.entropy_coef < 0:
        parser.error("learning-rate must be positive and entropy-coef nonnegative")
    if not 0 <= args.ppo_seed < 2**32:
        parser.error("ppo-seed must be an unsigned 32-bit integer")
    try:
        # One fixed bank per update keeps a rollout reproducible, while the
        # per-update offset prevents PPO from repeatedly fitting the same maps.
        train_scenes = [select_training_scenes(
            scene_bank(args.train_seed_start + update_index * 100_000,
                       args.battles_per_update, args.scene_set), args.train_groups)
            for update_index in range(args.updates)]
    except ValueError as error:
        parser.error(str(error))

    validation_scenes = scene_bank(args.validation_seed_start,
                                   args.validation_per_family * len(SCENE_FAMILIES[args.scene_set]),
                                   args.scene_set)
    training_seeds = {scene["seed"] for bank in train_scenes for scene in bank}
    if training_seeds.intersection(scene["seed"] for scene in validation_scenes):
        parser.error("Training and validation seeds overlap; change --validation-seed-start")
    source = args.resume.resolve()
    if not source.is_file():
        parser.error(f"Model does not exist: {source}")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    source_hash = sha256(source)
    torch.set_num_threads(1)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    model.set_random_seed(args.ppo_seed)
    validate_model_spaces(model)
    if args.policy_version == "side_v2" and type(model.policy) is CandidateActorCriticPolicy:
        migrate_independent_side_policy(model)
    if args.policy_version == "side_units_v1" and type(model.policy) is CandidateActorCriticPolicy:
        migrate_unit_geometry_policy(model)
    from spell_policy import SpellMechanismPolicy
    expected_policy = {"shared": CandidateActorCriticPolicy,
                       "side_v2": IndependentSideCandidateActorCriticPolicy,
                       "side_units_v1": UnitGeometryCandidateActorCriticPolicy,
                       "spell_mechanism_v1": SpellMechanismPolicy}[args.policy_version]
    if type(model.policy) is not expected_policy:
        raise ValueError(f"Stage 2 policy {args.policy_version} is incompatible with {type(model.policy).__name__}")
    model.battles_per_update = args.battles_per_update
    from release_gate import require_training_mix
    for bank in train_scenes:
        require_training_mix(model, bank)

    manifest = dict(status="running", started=datetime.now().isoformat(),
                    mode="ppo_residual_from_inherited_policy" if args.policy_version == "spell_mechanism_v1" else "pure_ppo",
                    source_model=str(source), source_sha256=source_hash,
                    executable_sha256=sha256(EXE), reward_version=args.reward_version,
                    policy=type(model.policy).__name__, policy_version=args.policy_version,
                    rule_ai_role="opponent_only",
                    prohibited=["rule_action_labels", "supervised_learning", "forced_action_type_mask",
                                "biased_action_sampling", "auxiliary_policy_loss"],
                    arguments={key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()},
                    training_scenes=train_scenes, validation_scenes=validation_scenes,
                    updates=[])
    write_json(directory / "manifest.json", manifest)
    try:
        manifest["initial_evaluation"] = run_evaluation(model, directory, "initial", validation_scenes,
                                                         args.reward_version)
        for update_index in range(args.updates):
            update = dict(index=update_index)
            # Both sides share the combat bank; left-side dummies are trained
            # only by the defender. Alternate side order between updates.
            sides = (("attacker", "defender") if update_index % 2 == 0 else ("defender", "attacker")) \
                if args.training_side == "both" else (args.training_side,)
            update["training"] = [train_update(model, directory, side, update_index, train_scenes[update_index],
                                                args.learning_rate, args.entropy_coef, args.reward_version)
                                  for side in sides]
            checkpoint = directory / f"checkpoint_update{update_index:02d}.zip"
            model.save(checkpoint)
            update["checkpoint"] = str(checkpoint)
            update["checkpoint_sha256"] = sha256(checkpoint)
            update["evaluation"] = run_evaluation(model, directory, f"update{update_index:02d}", validation_scenes,
                                                  args.reward_version)
            manifest["updates"].append(update)
            write_json(directory / "manifest.json", manifest)
        model.save(directory / "latest.zip")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = repr(error)
        raise
    finally:
        manifest["finished"] = datetime.now().isoformat()
        manifest["source_unchanged"] = sha256(source) == source_hash
        write_json(directory / "manifest.json", manifest)
        assert manifest["source_unchanged"], "Source model was modified"


if __name__ == "__main__":
    assert len(scene_bank(1, 64, "duel")) == 64
    assert len(scene_bank(1, 2)) == 2
    assert len(scene_bank(1, 4, "broad")) == 4
    assert len(scene_bank(1, 6, "expanded")) == 6
    assert len(scene_bank(1, 10, "advanced")) == 10
    main()
