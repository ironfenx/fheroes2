"""Matched, dual-side reward experiments; expansion requires independent gates."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import logging
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from train_curriculum import (RL_DIR, EXE, sha256, write_json, scenarios, engine, evaluate,
                              TrainingLog, BattleBatchMaskablePPO, Fheroes2SB3Wrapper,
                              configure_chinese_tensorboard, _model_state_is_finite, save_model_metadata)
from training_control import TrainingControl, TrainingStopped
from residual_candidate_policy import ResidualCandidateActorCriticPolicy, migrate_residual_policy
from candidate_policy import (CandidateActorCriticPolicy, ExchangeCandidateActorCriticPolicy,
                              TacticalCandidateActorCriticPolicy, SideCandidateActorCriticPolicy,
                              TimingCandidateActorCriticPolicy, migrate_exchange_policy,
                              DecisionCandidateActorCriticPolicy, migrate_side_policy,
                              migrate_timing_policy, migrate_decision_policy,
                              IndependentSideCandidateActorCriticPolicy, migrate_independent_side_policy,
                              IndependentTimingCandidateActorCriticPolicy, migrate_independent_timing_policy,
                              InvariantSideCandidateActorCriticPolicy, migrate_invariant_side_policy,
                              RelativeInvariantSideCandidateActorCriticPolicy,
                              RelativeInvariantSideV2CandidateActorCriticPolicy,
                              RelativeFamilyCandidateActorCriticPolicy,
                              ContactValueCandidateActorCriticPolicy, ContactValueV2CandidateActorCriticPolicy,
                              ContactRankingCandidateActorCriticPolicy, ApproachRankingCandidateActorCriticPolicy,
                              ApproachRankingV2CandidateActorCriticPolicy, ApproachRankingV3CandidateActorCriticPolicy,
                              ApproachFamilyCandidateActorCriticPolicy,
                              ApproachFamilyV2CandidateActorCriticPolicy,
                              ApproachFamilyV3CandidateActorCriticPolicy,
                              ApproachFamilyV4CandidateActorCriticPolicy,
                              ApproachFamilyV5CandidateActorCriticPolicy,
                              ApproachFamilyV6CandidateActorCriticPolicy, ApproachFamilyV7CandidateActorCriticPolicy,
                              ApproachFamilyV8CandidateActorCriticPolicy,
                              migrate_contact_value_policy,
                              migrate_relative_invariant_side_policy)
from candidate_policy import (ExchangeAwareTacticalCandidateActorCriticPolicy,
                              IndependentExchangeAwareTacticalCandidateActorCriticPolicy)
from family_anchor_policy import (FamilyAnchorCandidateActorCriticPolicy,
                                  FamilyAnchorPlacementActorCriticPolicy,
                                  FamilyAnchorPlacementGeometryActorCriticPolicy,
                                  migrate_family_anchor_policy, migrate_family_anchor_placement_policy,
                                  migrate_family_anchor_placement_geometry_policy,
                                  freeze_family_anchor_actor, freeze_family_anchor_placement_actor,
                                  freeze_family_anchor_placement_geometry_actor)


def scene_bank(stage, side, n, seed_start, rng_seed, counts=(12, 20, 28, 40)):
    bank = scenarios(seed_start, n, stage, rng_seed, counts)
    if side == "attacker" and stage == "advantage":
        for row in bank:
            row["attacker"], row["defender"] = row["defender"], row["attacker"]
    return bank


def validation_bank(side, per_group, seed_start=51000, counts=(12, 20, 28, 40, 16, 24, 32, 48)):
    bank = []
    for i, stage in enumerate(("equal", "advantage", "dummy")):
        if stage == "dummy" and side == "attacker":
            continue
        bank += scene_bank(stage, side, per_group * 2, seed_start + i * 4000, 731 + i, counts)
    return bank


def training_bank(side, round_index, counts=(12, 20, 28, 40), seed_start=40000, scene_multiplier=1):
    """Build a fresh, disjoint scene bank for each PPO round.

    A small fixed bank lets a policy memorize board layouts.  The multiplier
    expands the bank while preserving the original mixture, and the round
    offset ensures later rounds see new layouts rather than replaying the same
    maps under a different shuffle.
    """
    if scene_multiplier < 1:
        raise ValueError("scene_multiplier must be positive")
    round_start = seed_start + round_index * 8000
    equal_count = 400 * scene_multiplier
    advantage_count = (100 if side == "attacker" else 50) * scene_multiplier
    dummy_count = 50 * scene_multiplier
    bank = scene_bank("equal", side, equal_count, round_start, 513 + round_index, counts)
    bank += scene_bank("advantage", side, advantage_count, round_start + 2000, 514 + round_index, counts)
    if side == "defender":
        bank += scene_bank("dummy", side, dummy_count, round_start + 4000, 515 + round_index, counts)
    np.random.default_rng(990 + round_index).shuffle(bank)
    return bank


def start_training_round(stack, directory, round_index, args, control, version):
    """Start engines from this round's immutable scene files."""
    bases, records = [], []
    for side, repeats in (("attacker", args.attacker_repeat), ("defender", args.defender_repeat)):
        for repeat in range(repeats):
            file = directory / f"training_{side}_{repeat}_round{round_index}.json"
            bank = training_bank(side, round_index, args.training_counts, args.train_seed_start,
                                 args.training_scene_multiplier)
            write_json(file, bank)
            bases.append(stack.enter_context(engine(file, side, control, reward_version=version)))
            records.append(dict(side=side, repeat=repeat, file=str(file), sha256=sha256(file),
                                scenes=len(bank), seeds=sorted({row["seed"] for row in bank})))
    if getattr(args, 'natural_contact_start', False):
        from natural_contact import NaturalContactStart
        rng = torch.get_rng_state(), np.random.get_state(), random.getstate()
        try:
            prefix = BattleBatchMaskablePPO.load(args.resume, device='cpu')
            prefix.policy.set_training_mode(False)
            prefix.policy.requires_grad_(False)
        finally:
            torch.set_rng_state(rng[0])
            np.random.set_state(rng[1])
            random.setstate(rng[2])
        wrappers = [NaturalContactStart(base, prefix,
            directory / f'natural_prefix_env{i}_round{round_index}.jsonl')
            for i, base in enumerate(bases)]
        vec = DummyVecEnv([lambda wrapper=wrapper: wrapper for wrapper in wrappers])
    else:
        vec = DummyVecEnv([lambda base=base: Fheroes2SB3Wrapper(base) for base in bases])
    stack.callback(vec.close)
    return vec, bases, records


def run_evaluation(model, scenes, directory, name, side, control, policy="deterministic"):
    # Evaluation must not silently replace a trial's PPO sampling seed.
    states = torch.get_rng_state(), np.random.get_state(), random.getstate()
    try:
        return evaluate(model, scenes, directory, name, policy, side, control, diagnostics=True)
    finally:
        torch.set_rng_state(states[0])
        np.random.set_state(states[1])
        random.setstate(states[2])


def scores(results):
    return {f"{side}/{group}": values for side, result in results.items() for group, values in result["summary"].items()}


def soften_actor(model, scale):
    """Restore exploration while keeping every initial candidate ranking."""
    if scale == 1.:
        return
    if not isinstance(model.policy.action_net, torch.nn.Identity):
        raise ValueError("Logit scaling requires the shared candidate scorer")
    scorers = [getattr(model.policy.mlp_extractor, name, None)
               for name in ("scorer", "scorer_attacker", "scorer_defender")]
    scorers = [scorer for scorer in scorers if scorer is not None]
    layers = [scorer[-1] for scorer in scorers]
    if not layers or not all(isinstance(layer, torch.nn.Linear) for layer in layers):
        raise ValueError("Logit scaling requires candidate scorer output layers")
    with torch.no_grad():
        for layer in layers:
            for parameter in layer.parameters():
                parameter.mul_(scale)
                # The changed output layer starts with fresh Adam moments; other
                # weights and their optimizer state are inherited unchanged.
                model.policy.optimizer.state.pop(parameter, None)


def freeze_inherited_contact_weights(model, approach=False, approach_family=False, freeze_alignment=False, adapt_critic=False,
                                     placement_only=False):
    """Freeze the foundation actor; optionally adapt its separate PPO critic."""
    if type(model.policy) not in (ContactValueCandidateActorCriticPolicy, ContactValueV2CandidateActorCriticPolicy,
                                 ContactRankingCandidateActorCriticPolicy, ApproachRankingCandidateActorCriticPolicy,
                                 ApproachRankingV2CandidateActorCriticPolicy, ApproachRankingV3CandidateActorCriticPolicy,
                                 ApproachFamilyCandidateActorCriticPolicy, ApproachFamilyV2CandidateActorCriticPolicy,
                                 ApproachFamilyV3CandidateActorCriticPolicy, ApproachFamilyV4CandidateActorCriticPolicy,
                                 ApproachFamilyV5CandidateActorCriticPolicy, ApproachFamilyV6CandidateActorCriticPolicy, ApproachFamilyV7CandidateActorCriticPolicy,
                                 ApproachFamilyV8CandidateActorCriticPolicy):
        raise ValueError("Contact-only training requires the contact-value policy")
    frozen = {}
    for name, parameter in model.policy.named_parameters():
        trainable = (not approach_family and name in ("mlp_extractor.contact_gain", "mlp_extractor.contact_alignment")) or (
            approach and name in ("mlp_extractor.approach_alignment", "mlp_extractor.approach_weights",
                                  "mlp_extractor.approach_placement_alignment")) or (
            approach_family and name in ("mlp_extractor.approach_family_attacker.weight",
                                         "mlp_extractor.approach_family_attacker.bias",
                                         "mlp_extractor.approach_family_defender.weight",
                                         "mlp_extractor.approach_family_defender.bias",
                                         "mlp_extractor.approach_move_weights")) or (
            approach_family and getattr(model.policy, "approach_value_residual", False)
            and name.startswith(("approach_value_attacker.", "approach_value_defender."))) or (
            adapt_critic and name.startswith(("mlp_extractor.critic.", "value_net.")))
        if freeze_alignment and name == "mlp_extractor.contact_alignment":
            trainable = False
        if placement_only and name.startswith(("mlp_extractor.approach_family_attacker.",
                                               "mlp_extractor.approach_family_defender.")):
            trainable = False
        parameter.requires_grad_(trainable)
        if not trainable:
            parameter.grad = None
            frozen[name] = parameter.detach().clone()
    return frozen


def freeze_all_except(model, trainable_names):
    """Freeze a completed policy except for an explicit, auditable parameter set."""
    trainable_names = set(trainable_names)
    frozen = {}
    for name, parameter in model.policy.named_parameters():
        trainable = name in trainable_names
        parameter.requires_grad_(trainable)
        if not trainable:
            parameter.grad = None
            frozen[name] = parameter.detach().clone()
    missing = trainable_names - {name for name, parameter in model.policy.named_parameters() if parameter.requires_grad}
    if missing:
        raise ValueError(f"Selective unfreeze parameters not found: {sorted(missing)}")
    return frozen


def optimizer_state_summary(model):
    """Summarize inherited Adam state without serializing the optimizer."""
    state = model.policy.optimizer.state
    return dict(entries=len(state), nonempty=sum(bool(value) for value in state.values()))


def parameter_norms(parameters):
    return {name: float(value.detach().norm()) for name, value in parameters.items()}


def configure_placement_phase(model, placement_only):
    """Change gradient eligibility without resetting weights or Adam state."""
    frozen = freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True,
                                             placement_only=placement_only)
    phase = dict(name="placement_only" if placement_only else "family_and_placement",
        trainable_parameters=[name for name, p in model.policy.named_parameters() if p.requires_grad],
        trainable_scalars=sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
        frozen_parameters=list(frozen))
    if getattr(model.policy, "approach_value_residual", False):
        phase["actor_scalars"] = sum(p.numel() for name, p in model.policy.named_parameters()
                                     if p.requires_grad and name.startswith("mlp_extractor.approach_"))
        phase["value_residual_scalars"] = sum(p.numel() for name, p in model.policy.named_parameters()
                                              if p.requires_grad and name.startswith("approach_value_"))
    return frozen, phase


def approach_parameter_values(network, names):
    values = {}
    for name in names:
        parameter = getattr(network, name)
        if isinstance(parameter, torch.nn.Module):
            values[name] = {key: tensor.detach().tolist() for key, tensor in parameter.state_dict().items()}
        else:
            values[name] = parameter.detach().tolist()
    return values


def paired_gain(model_rows, reference_rows):
    model_rows = [r for r in model_rows if r["group"] == "equal/swordsman"]
    reference_rows = [r for r in reference_rows if r["group"] == "equal/swordsman"]
    assert [(r["seed"], r["group"], r["initial_obs_sha256"]) for r in model_rows] == [
        (r["seed"], r["group"], r["initial_obs_sha256"]) for r in reference_rows]
    groups = {}
    for row, baseline in zip(model_rows, reference_rows):
        if row["group"] != "equal/swordsman":
            continue
        groups.setdefault(row["layout_sha256"], []).append(int(row["win"]) - int(baseline["win"]))
    means = np.array([np.mean(values) for values in groups.values()])
    rng = np.random.default_rng(1937)
    bootstrap = means[rng.integers(len(means), size=(2000, len(means)))].mean(1)
    return dict(layout_macro_gain=float(means.mean()), lower95=float(np.quantile(bootstrap, .025)),
                upper95=float(np.quantile(bootstrap, .975)), layouts=len(means))


def validation_gate(results, references):
    details = {}
    accepted = True
    for monster in ("peasant", "swordsman"):
        rates = [results[s]["summary"][f"equal/{monster}"]["win_rate"] for s in ("attacker", "defender")]
        details[monster] = dict(macro_win=float(np.mean(rates)), side_win=rates)
        accepted &= np.mean(rates) >= .70 and min(rates) >= .60
    for side, result in results.items():
        baseline = max(references[side].values(), key=lambda r: r["summary"]["equal/swordsman"]["win_rate"])
        gain = paired_gain(result["episodes"], baseline["episodes"])
        details[side + "_gain"] = gain
        for group, values in result["summary"].items():
            accepted &= values["terminal_reasons"] == {"army_defeated": values["battles"]}
            if group.startswith("dummy/"):
                accepted &= values["win_rate"] >= .98 and values["mean_steps"] <= 25
            elif group.startswith("advantage/"):
                accepted &= values["win_rate"] >= .90
    model_rows, baseline_rows = [], []
    for side, result in results.items():
        baseline = max(references[side].values(), key=lambda r: r["summary"]["equal/swordsman"]["win_rate"])
        model_rows.extend(result["episodes"])
        baseline_rows.extend(baseline["episodes"])
    details["combined_gain"] = paired_gain(model_rows, baseline_rows)
    accepted &= details["combined_gain"]["layout_macro_gain"] >= .03 and details["combined_gain"]["lower95"] > 0
    return bool(accepted), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=RL_DIR / "ppo_fheroes2_baseline_v002.zip")
    parser.add_argument("--continue-run", type=Path, help="Continue each matching seed/reward checkpoint in a new run directory")
    parser.add_argument("--steps-per-round", type=int, default=12000)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--battles-per-update", type=int, default=64,
                        help="Complete battles collected per PPO update; increase to reduce update variance")
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--reward-versions", nargs="+", default=["melee_v2", "melee_stage1_b", "melee_stage1_c"],
                       choices=["melee_v2", "melee_stage1_b", "melee_stage1_b_equal_cost", "melee_stage1_c", "melee_stage1_e_exchange", "melee_stage1_f_regret", "melee_stage1_g_contact", "melee_stage1_h_mutual", "melee_stage1_i_initiative", "melee_stage1_j_action", "melee_stage1_k_tactical", "melee_stage1_l_exchange_advantage", "melee_stage1_m_contact", "melee_stage1_n_timing", "melee_stage1_p_defender_contact", "melee_stage1_o_win", "melee_stage1_o_win_push", "melee_stage1_o_win_progress", "melee_stage1_o_win_guard"])
    parser.add_argument("--training-counts", type=int, nargs="+", default=[12, 20, 28, 40])
    parser.add_argument('--natural-contact-start', action='store_true',
                        help='Frozen source prefixes for equal swordsmen only; prefix actions excluded from PPO')
    parser.add_argument("--training-scene-multiplier", type=int, default=1,
                        help="Multiply the per-round scene bank to reduce layout overfitting (1..4)")
    parser.add_argument("--train-seed-start", type=int, default=40000)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--max-grad-norm", type=float,
                        help="Override inherited PPO global gradient norm limit; omitted preserves the checkpoint setting")
    parser.add_argument("--vf-coef", type=float,
                        help="Override inherited PPO value loss coefficient; omitted preserves the checkpoint setting")
    parser.add_argument("--gamma", type=float, default=.99, help="PPO return discount; 1 gives each normal victory the same value")
    parser.add_argument("--gae-lambda", type=float, help="Override inherited GAE lambda; gamma=lambda=1 uses terminal returns for completed battles")
    parser.add_argument("--entropy-coef", type=float, default=.02)
    parser.add_argument("--regret-weight", type=float, default=2.)
    parser.add_argument("--exchange-advantage-weight", type=float, default=4.,
                        help="Symmetric temporary contact action advantage for melee_stage1_l_exchange_advantage")
    parser.add_argument("--actor-logit-scale", type=float, default=1., help="Scale only the initial inherited actor output; rankings and legal mask stay identical")
    parser.add_argument("--policy-version", choices=("current", "family_anchor_v1", "family_anchor_v2", "family_anchor_v3", "residual_v1", "side_v1", "side_v2", "side_timing_v1", "side_invariant_v1", "side_relative_v1", "side_relative_v2", "side_relative_family_v1", "contact_value_v1", "contact_value_v2", "contact_rank_v1", "approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8", "timing_v1", "decision_v1", "exchange_v1", "exchange_v2", "exchange_v3", "exchange_v4"), default="current")
    parser.add_argument("--approach-weight", type=float, default=.5)
    parser.add_argument("--step-cost", type=float, default=.02)
    parser.add_argument("--initiative-skip-bonus", type=float, default=.1,
                        help="Temporary equal-swordsman no-attack SKIP reward for the initiative curriculum")
    parser.add_argument("--action-quality-weight", type=float, default=5.0,
                        help="Dense relative legal-attack quality signal for melee_stage1_j_action")
    parser.add_argument("--dummy-skip-penalty", type=float, default=.2,
                        help="Temporary melee_stage1_k_tactical penalty for skipping while a dummy is out of reach")
    parser.add_argument("--terminal-weight", type=float, default=1.0,
                        help="Scale the terminal win/loss signal for a controlled reward experiment")
    parser.add_argument("--contact-pretrain-updates", type=int, default=0, help="Optional expected mechanical reward warm-up on real training states")
    parser.add_argument("--contact-pretrain-counts", type=int, nargs="+", default=[4])
    parser.add_argument("--contact-pretrain-balanced", action="store_true",
                        help="Balance rare SKIP-value and ATTACK-value stationary contact states in mechanical warm-up")
    parser.add_argument("--contact-pretrain-strict", action="store_true",
                        help="Balance strictly different contact values; retain foundation behavior on ties")
    parser.add_argument("--contact-pretrain-loss", choices=("expected_regret", "soft_value", "candidate_value"), default="expected_regret",
                        help="Warm-up objective; candidate_value compares best individual logits to match action argmax")
    parser.add_argument("--contact-pretrain-side", choices=("both", "attacker", "defender"), default="both",
                        help="Collect mechanical contact states from both sides or one independent policy head")
    parser.add_argument("--contact-retention-updates", type=int, default=0,
                        help="Replay frozen strict warm-up values between PPO rollouts, after dummy retention")
    parser.add_argument("--contact-retention-budget", type=int, default=0,
                        help="Maximum contact replay steps per training round; 0 keeps the legacy unlimited budget")
    parser.add_argument("--contact-retention-interval", type=int, default=1,
                        help="Run contact replay every N PPO rollouts")
    parser.add_argument("--post-contact-pretrain-updates", type=int, default=0,
                        help="Optional mechanical warm-up after each PPO round to restore non-contact behavior")
    parser.add_argument("--contact-only", action="store_true",
                        help="Freeze all inherited actor/critic weights; PPO updates only new contact/approach parameters")
    parser.add_argument("--freeze-contact-alignment", action="store_true",
                        help="After initial calibration, freeze contact alignment during approach PPO")
    parser.add_argument("--adapt-critic", action="store_true",
                        help="During approach PPO only, adapt the separate inherited critic; keep the foundation actor frozen")
    parser.add_argument("--critic-only", action="store_true",
                        help="Strict selective continuation: train only inherited critic/value parameters; freeze every actor parameter")
    parser.add_argument("--selective-unfreeze-scorer-output", action="store_true",
                        help="Completed v8 continuation: train only the shared scorer output layer; freeze every other parameter")
    parser.add_argument("--joint-approach-scorer-unfreeze", action="store_true",
                        help="Pilot: jointly train v8 approach heads, shared scorer output, and inherited side value residuals")
    parser.add_argument("--placement-only-rounds", type=int, default=0,
                        help="Fresh v6/v7: freeze MOVE/SKIP family for the first N rounds, then release it; no weight or optimizer reset")
    parser.add_argument("--approach-only-updates", action="store_true",
                        help="Fresh frozen-contact v6/v7: compute full-rollout GAE, then update only eligible approach decisions")
    parser.add_argument("--approach-target-kl", type=float,
                        help="Upstream PPO early-stop target measured on eligible approach decisions")
    parser.add_argument("--approach-family-decode", action="store_true",
                        help="V6/v7 deterministic approach actions: choose masked MOVE/SKIP mass, then the best candidate in that family")
    parser.add_argument("--approach-value-residual", action="store_true",
                        help="Fresh frozen-contact v7: learn separate zero-initialized state value residuals only inside the approach scope")
    parser.add_argument("--dummy-retention-updates", type=int, default=0,
                        help="Optional frozen-foundation dummy KL updates between PPO rollouts")
    parser.add_argument("--dummy-retention-battles", type=int, default=64)
    parser.add_argument("--dummy-retention-counts", type=int, nargs="+",
                        help="Freeze foundation behavior on these stack counts; defaults to training counts")
    parser.add_argument("--validation-per-group", type=int, default=64)
    parser.add_argument("--attacker-repeat", type=int, default=1,
                        help="Number of independent attacker training environments")
    parser.add_argument("--defender-repeat", type=int, default=1,
                        help="Number of independent defender training environments")
    parser.add_argument("--stage0-manifest", type=Path, default=RL_DIR / "runs/stage0_20261008_1707/manifest.json")
    args = parser.parse_args()
    if args.natural_contact_start and (
            args.policy_version != 'current' or args.reward_versions != ['melee_stage1_b']
            or args.continue_run or args.contact_only or args.contact_pretrain_updates
            or args.post_contact_pretrain_updates or args.contact_retention_updates
            or args.dummy_retention_updates):
        parser.error('Natural starts support fresh current-policy pure PPO with reward B and no auxiliary training')
    approach_parameter_names = (("approach_family_attacker", "approach_family_defender", "approach_move_weights") if args.policy_version in ("approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") else
                                ("approach_family_attacker", "approach_family_defender") if args.policy_version == "approach_family_v1" else
                                ("approach_alignment", "approach_weights") + (("approach_placement_alignment",) if args.policy_version == "approach_rank_v3" else ()))
    if min(args.steps_per_round, args.rounds, args.validation_per_group, args.battles_per_update) < 1:
        parser.error("Budgets must be positive")
    if args.max_grad_norm is not None and (not np.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
        parser.error("max-grad-norm must be finite and positive")
    if args.vf_coef is not None and (not np.isfinite(args.vf_coef) or args.vf_coef < 0):
        parser.error("vf-coef must be finite and nonnegative")
    if not 0 < args.gamma <= 1:
        parser.error("Gamma must be in (0,1]")
    if args.gae_lambda is not None and not 0 < args.gae_lambda <= 1:
        parser.error("GAE lambda must be in (0,1]")
    if args.attacker_repeat < 0 or args.defender_repeat < 0 or args.attacker_repeat + args.defender_repeat < 1:
        parser.error("Training environment repeats must be nonnegative and at least one side must be enabled")
    if not args.training_counts or min(args.training_counts) < 1 or max(args.training_counts) > 48:
        parser.error("Basic exchange training supports counts 1..48")
    if not 1 <= args.training_scene_multiplier <= 4:
        parser.error("training-scene-multiplier must be between 1 and 4")
    if not 0 < args.actor_logit_scale <= 1 or args.continue_run and args.actor_logit_scale != 1:
        parser.error("Actor scale must be in (0,1] and is applied only to fresh trials")
    if not np.isfinite([args.regret_weight, args.exchange_advantage_weight, args.approach_weight, args.step_cost, args.initiative_skip_bonus, args.action_quality_weight, args.dummy_skip_penalty, args.terminal_weight, args.learning_rate, args.entropy_coef]).all() or min(args.regret_weight, args.exchange_advantage_weight, args.approach_weight, args.step_cost, args.initiative_skip_bonus, args.action_quality_weight, args.dummy_skip_penalty, args.terminal_weight, args.entropy_coef) < 0 or args.learning_rate <= 0:
        parser.error("Reward/entropy weights must be finite and nonnegative, and learning rate positive")
    if args.contact_pretrain_updates < 0 or args.post_contact_pretrain_updates < 0 or args.continue_run and (args.contact_pretrain_updates or args.post_contact_pretrain_updates):
        parser.error("Contact warm-up requires a fresh trial and a nonnegative budget")
    if args.contact_pretrain_balanced and not (args.contact_pretrain_updates or args.post_contact_pretrain_updates):
        parser.error("Balanced contact sampling requires a mechanical warm-up budget")
    if args.contact_pretrain_strict and not args.contact_pretrain_balanced:
        parser.error("Strict contact sampling requires --contact-pretrain-balanced")
    if args.contact_pretrain_loss != "expected_regret" and not (args.contact_pretrain_updates or args.post_contact_pretrain_updates):
        parser.error("A contact loss variant requires a mechanical warm-up budget")
    if args.contact_retention_updates < 0 or args.contact_retention_updates and (not args.contact_pretrain_updates or not args.contact_pretrain_strict or args.contact_only):
        parser.error("Contact retention requires strict balanced initial warm-up and an unfrozen actor")
    if args.contact_retention_budget < 0 or args.contact_retention_interval < 1:
        parser.error("Contact retention budget must be nonnegative and interval must be positive")
    if args.contact_retention_budget and not args.contact_retention_updates:
        parser.error("A contact retention budget requires --contact-retention-updates")
    if not args.contact_pretrain_counts or min(args.contact_pretrain_counts) < 1 or max(args.contact_pretrain_counts) > 48:
        parser.error("Contact warm-up supports counts 1..48")
    if args.contact_only and (args.policy_version not in ("contact_value_v1", "contact_value_v2", "contact_rank_v1", "approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") or args.actor_logit_scale != 1.):
        parser.error("Contact-only training requires a contact-value policy and unchanged inherited actor scale")
    if args.policy_version in ("contact_rank_v1", "approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") and not args.contact_only:
        parser.error("Contact rank calibration requires --contact-only to isolate all inherited weights")
    if args.policy_version in ("approach_rank_v1", "approach_rank_v2", "approach_rank_v3") and args.post_contact_pretrain_updates:
        parser.error("Approach ranking uses initial contact calibration only; no post-round replay")
    if args.freeze_contact_alignment and (args.policy_version not in ("approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") or
                                         not args.contact_only or not (args.contact_pretrain_updates or args.continue_run or args.selective_unfreeze_scorer_output or args.joint_approach_scorer_unfreeze or args.critic_only)):
        parser.error("Frozen contact alignment requires an approach policy, contact-only, and initial calibration or a continued run")
    if args.adapt_critic and (not args.contact_only or args.policy_version not in ("approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8")):
        parser.error("Critic adaptation requires an approach policy with --contact-only")
    if args.critic_only and (
            args.policy_version != "approach_family_v8" or not args.contact_only or not args.freeze_contact_alignment
            or args.continue_run or args.contact_pretrain_updates or args.post_contact_pretrain_updates
            or args.contact_retention_updates or args.dummy_retention_updates or args.adapt_critic
            or args.selective_unfreeze_scorer_output or args.approach_only_updates
            or args.placement_only_rounds or args.approach_value_residual or args.actor_logit_scale != 1.):
        parser.error("Critic-only continuation requires a fresh frozen-contact v8 checkpoint with no actor or auxiliary updates")
    if args.selective_unfreeze_scorer_output and (
            args.policy_version != "approach_family_v8" or not args.contact_only or args.continue_run
            or args.contact_pretrain_updates or args.adapt_critic or args.approach_only_updates
            or args.placement_only_rounds):
        parser.error("Selective scorer continuation requires a fresh v8 approach checkpoint with contact-only PPO and no auxiliary updates")
    if args.joint_approach_scorer_unfreeze and (
            args.policy_version != "approach_family_v8" or not args.contact_only or not args.freeze_contact_alignment
            or args.continue_run or args.contact_pretrain_updates or args.adapt_critic or args.critic_only
            or args.selective_unfreeze_scorer_output or not args.approach_only_updates
            or args.approach_value_residual or args.placement_only_rounds or args.dummy_retention_updates
            or args.contact_retention_updates or args.post_contact_pretrain_updates or args.actor_logit_scale != 1.):
        parser.error("Joint approach/scorer pilot requires a fresh frozen-contact v8 checkpoint, eligible full-GAE PPO, and no auxiliary updates")
    if args.placement_only_rounds < 0 or args.placement_only_rounds and (
        args.policy_version not in ("approach_family_v6", "approach_family_v7", "approach_family_v8") or not args.contact_only or not args.freeze_contact_alignment
            or args.adapt_critic or args.continue_run or args.placement_only_rounds >= args.rounds
            or args.post_contact_pretrain_updates or args.contact_retention_updates or args.dummy_retention_updates):
        parser.error("Placement-only rounds require fresh frozen-contact v6/v7, no critic/replay updates, and a later joint round")
    if args.approach_only_updates and (
        args.policy_version not in ("approach_family_v6", "approach_family_v7", "approach_family_v8") or not args.contact_only or not args.freeze_contact_alignment
            or args.adapt_critic or args.continue_run or args.post_contact_pretrain_updates
            or args.contact_retention_updates or args.dummy_retention_updates
            or args.approach_target_kl is None or not np.isfinite(args.approach_target_kl) or args.approach_target_kl <= 0):
        parser.error("Approach-only updates require fresh frozen-contact v6/v7, no critic/replay, and a positive target KL")
    if not args.approach_only_updates and args.approach_target_kl is not None:
        parser.error("Approach target KL requires --approach-only-updates")
    if args.approach_family_decode and (args.policy_version not in ("approach_family_v6", "approach_family_v7", "approach_family_v8")
            or not args.contact_only or (not args.freeze_contact_alignment and not args.selective_unfreeze_scorer_output)):
        parser.error("Approach family decoding requires frozen-contact v6/v7/v8")
    if args.approach_value_residual and (args.policy_version not in ("approach_family_v7", "approach_family_v8") or not args.approach_only_updates
            or not args.placement_only_rounds or args.adapt_critic):
        parser.error("Approach value residual requires fresh frozen-contact v7, eligible PPO and a placement phase")
    if args.dummy_retention_updates < 0 or not 1 <= args.dummy_retention_battles <= 1000:
        parser.error("Dummy retention requires nonnegative updates and 1..1000 battles")
    if args.dummy_retention_counts is not None and (min(args.dummy_retention_counts) < 1 or max(args.dummy_retention_counts) > 48):
        parser.error("Dummy retention supports counts 1..48")
    if args.contact_only and args.dummy_retention_updates:
        parser.error("Dummy retention updates the actor and cannot be combined with contact-only freezing")
    stage0 = json.loads(args.stage0_manifest.read_text(encoding="utf-8"))
    resume_hash = sha256(args.resume)
    verified_source = stage0["model_sha256"] == resume_hash
    parent_manifest = args.resume.parent / "manifest.json"
    source_stage1_manifest = None
    if not verified_source and parent_manifest.exists():
        parent = json.loads(parent_manifest.read_text(encoding="utf-8"))
        verified_source = (parent.get("status") == "stopped" and parent.get("source_model_sha256") == stage0["model_sha256"]
                           and parent.get("interrupted_checkpoint_sha256") == resume_hash)
        completed_stage1 = (parent.get("stage") == 1
                            and parent.get("status") in ("validation_not_passed", "requires_independent_acceptance")
                            and parent.get("executable_sha256") == sha256(EXE)
                            and args.resume.name == "latest.zip")
        if completed_stage1:
            verified_source = True
            source_stage1_manifest = str(parent_manifest.resolve())
    if stage0["status"] != "passed" or not verified_source or stage0["executable_sha256"] != sha256(EXE):
        parser.error("Stage 0 must pass for this exact source model and executable")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        parser.error("Use a new run directory to preserve previous experiments")
    continuing = None
    if args.continue_run:
        continuing = json.loads((args.continue_run / "manifest.json").read_text(encoding="utf-8"))
        if continuing["source_model_sha256"] != sha256(args.resume) or continuing["executable_sha256"] != sha256(EXE):
            parser.error("Continued experiment must use the same foundation and executable")
    active_rounds = set()
    for version in args.reward_versions:
        for seed in args.seeds:
            inherited = next((t for t in continuing["trials"] if t["seed"] == seed and t["reward_version"] == version), None) if continuing else None
            if continuing and (inherited is None or not inherited["rounds"]):
                parser.error(f"Missing completed parent trial {version} seed{seed}")
            first_round = inherited["rounds"][-1]["round"] + 1 if inherited else 0
            active_rounds.update(range(first_round, first_round + args.rounds))
    training_seeds = set()
    training_seed_ranges = []
    for round_index in sorted(active_rounds):
        round_start = args.train_seed_start + round_index * 8000
        ranges = [[round_start, round_start + 400 * args.training_scene_multiplier - 1],
                  [round_start + 2000, round_start + 2000 + (100 if args.attacker_repeat else 50) * args.training_scene_multiplier - 1]]
        if args.defender_repeat:
            ranges.append([round_start + 4000, round_start + 4000 + 50 * args.training_scene_multiplier - 1])
        if args.dummy_retention_updates:
            ranges.append([round_start + 6000, round_start + 6000 + args.dummy_retention_battles - 1])
        training_seed_ranges.extend(ranges)
        for start, end in ranges:
            training_seeds.update(range(start, end + 1))
    reserved_seeds = {row["seed"] for s in (51000, 80000, 100000) for row in validation_bank("defender", 500, s)} | set(range(62000, 67000))
    reserved_seeds |= set(range(950000, 951000)) | set(range(960000, 961000))
    if training_seeds & reserved_seeds:
        parser.error("Training seeds must be disjoint from validation and sealed tests")
    control = TrainingControl(directory)
    source_hash = sha256(args.resume)
    manifest = dict(stage=1, status="running", started=datetime.now().isoformat(), source_model=str(args.resume.resolve()),
                    source_model_sha256=source_hash, executable_sha256=sha256(EXE), stage0=str(args.stage0_manifest.resolve()),
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    acceptance=dict(equal_macro=.70, each_side=.60, baseline_gain=.03, paired_lower95_positive=True,
                                    final_batches=2, final_battles_per_group=500, deterministic_and_sampled=True,
                                    dummy_win=.98, dummy_mean_steps=25, advantage_win=.90),
                    split=dict(train_seed_ranges=training_seed_ranges, validation_seeds=[51000, 60000],
                               reserved_test_batches=[80000, 100000], training_mixture="equal80% advantage15% dummy5%; episode sampling",
                               temporary_potential_weight=.2, exchange_potential_weight=2.0, exchange_regret_weight=args.regret_weight,
                               training_counts=args.training_counts, train_seed_start=args.train_seed_start,
                               training_scene_multiplier=args.training_scene_multiplier, round_seed_stride=8000,
                               potential_gamma=args.gamma), trials=[], published_model=None,
                    source_stage1_manifest=source_stage1_manifest)
    snapshot = directory / "source_snapshot"
    snapshot.mkdir()
    for name in ("train_stage1.py", "train_curriculum.py", "train_ppo.py", "melee_env.py", "candidate_policy.py", "family_anchor_policy.py", "vt2_observation.py", "training_control.py", "fheroes2_env.py", "contact_duel.py", "contact_pretrain.py"):
        shutil.copy2(RL_DIR / name, snapshot / name)
    manifest["source_files_sha256"] = {p.name: sha256(p) for p in snapshot.glob("*.py")}
    manifest["continued_from"] = str(args.continue_run.resolve()) if args.continue_run else None
    manifest["sampling_restart"] = ("New battles and a reproducible PPO sampling seed; checkpoint weights inherited; optimizer inheritance or migration reset recorded per trial"
                                     if continuing else None)
    write_json(directory / "manifest.json", manifest)
    model = None
    try:
        banks = {s: validation_bank(s, args.validation_per_group) for s in ("attacker", "defender")}
        for batch, seed_start in enumerate((80000, 100000)):
            for side in banks:
                write_json(directory / f"sealed_test_batch{batch}_{side}.json", validation_bank(side, 500, seed_start, (10, 18, 26, 36)))
        manifest["sealed_tests"] = {p.name: sha256(p) for p in directory.glob("sealed_test_*.json")}
        references = {}
        frozen = BattleBatchMaskablePPO.load(args.resume, device="cpu")
        for side in banks:
            references[side] = {p: run_evaluation(None, [s for s in banks[side] if p != "wait_attack" or s["group"].startswith("equal/")], directory, f"baseline_{side}_{p}", side, control, p)
                                for p in ("wait_attack", "heuristic")}
            run_evaluation(frozen, banks[side], directory, f"v002_{side}", side, control)
        for version in args.reward_versions:
            for seed in args.seeds:
                trial_dir = directory / f"{version}_seed{seed}"
                trial_dir.mkdir()
                inherited = next((t for t in continuing["trials"] if t["seed"] == seed and t["reward_version"] == version), None) if continuing else None
                if continuing and (inherited is None or not inherited["rounds"]):
                    raise ValueError(f"Missing completed parent trial {version} seed{seed}")
                checkpoint_source = Path(inherited["rounds"][-1]["checkpoint"]) if inherited else args.resume
                first_round = inherited["rounds"][-1]["round"] + 1 if inherited else 0
                with ExitStack() as stack:
                    round_stack = stack.enter_context(ExitStack())
                    vec, bases, scene_records = start_training_round(round_stack, trial_dir, first_round, args, control, version)
                    model = BattleBatchMaskablePPO.load(checkpoint_source, env=vec, device="cpu", seed=seed,
                                                       learning_rate=args.learning_rate, ent_coef=args.entropy_coef, gamma=args.gamma,
                                                       **({"gae_lambda": args.gae_lambda} if args.gae_lambda is not None else {}))
                    model.battles_per_update = args.battles_per_update
                    if args.max_grad_norm is not None:
                        model.max_grad_norm = args.max_grad_norm
                    if args.vf_coef is not None:
                        model.vf_coef = args.vf_coef
                    model.approach_only_updates = args.approach_only_updates
                    model.joint_approach_scorer_unfreeze = args.joint_approach_scorer_unfreeze
                    if args.approach_only_updates:
                        model.target_kl = args.approach_target_kl
                    model.set_random_seed(seed)
                    contact_migrated = False
                    if args.policy_version == "residual_v1" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_residual_policy(model)
                    elif args.policy_version == "family_anchor_v1" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_family_anchor_policy(model)
                    elif args.policy_version == "family_anchor_v2" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_family_anchor_placement_policy(model)
                    elif args.policy_version == "family_anchor_v3" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_family_anchor_placement_geometry_policy(model)
                    elif args.policy_version == "side_v1" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_side_policy(model)
                    elif args.policy_version == "side_v2" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_independent_side_policy(model)
                    elif args.policy_version == "side_timing_v1" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_independent_timing_policy(model)
                    elif args.policy_version == "side_invariant_v1" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_invariant_side_policy(model)
                    elif args.policy_version in ("side_relative_v1", "side_relative_v2", "side_relative_family_v1") and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_relative_invariant_side_policy(model, args.policy_version)
                    elif args.policy_version == "contact_value_v1" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_contact_value_policy(model)
                        contact_migrated = True
                    elif args.policy_version == "contact_value_v2" and type(model.policy) in (CandidateActorCriticPolicy, ContactValueCandidateActorCriticPolicy):
                        migrate_contact_value_policy(model, args.policy_version)
                        contact_migrated = True
                    elif args.policy_version in ("contact_rank_v1", "approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_contact_value_policy(model, args.policy_version, approach_value_residual=args.approach_value_residual)
                        contact_migrated = True
                    elif args.policy_version == "timing_v1" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_timing_policy(model)
                    elif args.policy_version == "decision_v1" and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_decision_policy(model)
                    elif args.policy_version in ("exchange_v1", "exchange_v2", "exchange_v3", "exchange_v4") and not inherited and type(model.policy) is CandidateActorCriticPolicy:
                        migrate_exchange_policy(model, args.policy_version)
                    expected_policy = {"current": CandidateActorCriticPolicy, "family_anchor_v1": FamilyAnchorCandidateActorCriticPolicy,
                                       "family_anchor_v2": FamilyAnchorPlacementActorCriticPolicy,
                                       "family_anchor_v3": FamilyAnchorPlacementGeometryActorCriticPolicy, "residual_v1": ResidualCandidateActorCriticPolicy, "side_v1": SideCandidateActorCriticPolicy,
                                       "side_v2": IndependentSideCandidateActorCriticPolicy,
                                       "side_timing_v1": IndependentTimingCandidateActorCriticPolicy,
                                       "side_invariant_v1": InvariantSideCandidateActorCriticPolicy,
                                       "side_relative_v1": RelativeInvariantSideCandidateActorCriticPolicy,
                                       "side_relative_v2": RelativeInvariantSideV2CandidateActorCriticPolicy,
                                       "side_relative_family_v1": RelativeFamilyCandidateActorCriticPolicy,
                                       "contact_value_v1": ContactValueCandidateActorCriticPolicy,
                                        "contact_value_v2": ContactValueV2CandidateActorCriticPolicy,
                                       "contact_rank_v1": ContactRankingCandidateActorCriticPolicy,
                                       "approach_rank_v1": ApproachRankingCandidateActorCriticPolicy,
                                       "approach_rank_v2": ApproachRankingV2CandidateActorCriticPolicy,
                                       "approach_rank_v3": ApproachRankingV3CandidateActorCriticPolicy,
                                       "approach_family_v1": ApproachFamilyCandidateActorCriticPolicy,
                                       "approach_family_v2": ApproachFamilyV2CandidateActorCriticPolicy,
                                       "approach_family_v3": ApproachFamilyV3CandidateActorCriticPolicy,
                                       "approach_family_v4": ApproachFamilyV4CandidateActorCriticPolicy,
                                       "approach_family_v5": ApproachFamilyV5CandidateActorCriticPolicy,
                                       "approach_family_v6": ApproachFamilyV6CandidateActorCriticPolicy,
                                       "approach_family_v7": ApproachFamilyV7CandidateActorCriticPolicy,
                                       "approach_family_v8": ApproachFamilyV8CandidateActorCriticPolicy,
                                       "timing_v1": TimingCandidateActorCriticPolicy,
                                       "decision_v1": DecisionCandidateActorCriticPolicy,
                                       "exchange_v1": ExchangeCandidateActorCriticPolicy,
                                       "exchange_v2": TacticalCandidateActorCriticPolicy,
                                       "exchange_v3": ExchangeAwareTacticalCandidateActorCriticPolicy,
                                       "exchange_v4": IndependentExchangeAwareTacticalCandidateActorCriticPolicy}[args.policy_version]
                    if type(model.policy) is not expected_policy:
                        raise ValueError("Continued checkpoint policy version differs from requested version")
                    if not inherited:
                        soften_actor(model, args.actor_logit_scale)
                    if args.policy_version == "family_anchor_v1":
                        frozen_weights = freeze_family_anchor_actor(model)
                    elif args.policy_version == "family_anchor_v2":
                        frozen_weights = freeze_family_anchor_placement_actor(model)
                    elif args.policy_version == "family_anchor_v3":
                        frozen_weights = freeze_family_anchor_placement_geometry_actor(model)
                    elif args.critic_only:
                        frozen_weights = freeze_all_except(model, tuple(
                            name for name, parameter in model.policy.named_parameters()
                            if name.startswith(("mlp_extractor.critic.", "value_net."))))
                    else:
                        frozen_weights = freeze_inherited_contact_weights(model, approach=bool(inherited)) if args.contact_only else {}
                    optimizer_state_before = optimizer_state_summary(model)
                    if args.critic_only and optimizer_state_before["entries"] == 0:
                        raise ValueError("Critic-only continuation requires inherited optimizer state")
                    model.set_logger(configure_chinese_tensorboard(str(trial_dir / "tensorboard"), "stage1"))
                    model.logger.output_formats = [f for f in model.logger.output_formats if f.__class__.__name__ != "HumanOutputFormat"]
                    stack.callback(model.logger.close)
                    trial = dict(reward_version=version, seed=seed, rounds=[], source_checkpoint=str(checkpoint_source),
                                 source_checkpoint_sha256=sha256(checkpoint_source), first_round=first_round,
                                 initial_actor_logit_scale=args.actor_logit_scale,
                                 actor_output_optimizer_reset=args.actor_logit_scale != 1.,
                                 ppo=dict(battles_per_update=model.battles_per_update, n_epochs=model.n_epochs,
                                          batch_size=model.batch_size, gamma=model.gamma, gae_lambda=model.gae_lambda,
                                          value_loss_coefficient=model.vf_coef,
                                          max_grad_norm=model.max_grad_norm,
                                          approach_only_updates=args.approach_only_updates, target_kl=model.target_kl,
                                          full_rollout_gae_before_selection=True if args.approach_only_updates else None,
                                          learning_rate=args.learning_rate, entropy_coefficient=args.entropy_coef),
                                 policy_version=args.policy_version,
                                 frozen_parameters=list(frozen_weights),
                                 trainable_parameters=[name for name, p in model.policy.named_parameters() if p.requires_grad],
                                 trainable_scalars=sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
                                 optimizer_state_before=optimizer_state_before,
                                 optimizer_reset=False,
                                 policy_migration=("Preserved source candidate scorer; added zero family and within-family MOVE/ATTACK placement residuals, exact initial logits and full legal mask" if args.policy_version == "family_anchor_v2" and not inherited else
                                                   "Preserved source candidate scorer; added zero family and geometry-aware within-family MOVE/ATTACK placement residuals, exact initial logits and full legal mask" if args.policy_version == "family_anchor_v3" and not inherited else
                                                   "Preserved inherited weights and Adam; added zero-output SiLU scorer bypass; exact initial logits and values, all parameters trainable" if args.policy_version == "residual_v1" and not inherited else
                                                   "Copied the inherited context, scorer, and critic into independent attacker/defender heads; fresh optimizer" if args.policy_version == "side_v2" and not inherited else
                                                   "Copied the inherited scorer and critic into independent attacker/defender heads; added normalized timing inputs; fresh optimizer" if args.policy_version == "side_timing_v1" and not inherited else
                                                   "Copied the inherited scorer and critic into independent attacker/defender heads; removed absolute candidate cells; fresh optimizer" if args.policy_version == "side_invariant_v1" and not inherited else
                                                   "Inherited foundation scorer/critic; use relative-v2 placement features; initialized independent action-family heads uniformly; fresh optimizer; overall action probabilities change" if args.policy_version == "side_relative_family_v1" and not inherited else
                                                   "Copied the inherited scorer and critic into independent attacker/defender heads; replaced absolute cells with relative placement offsets; fresh optimizer" if args.policy_version in ("side_relative_v1", "side_relative_v2") and not inherited else
                                                    "Preserved and froze inherited network; added isolated tempo-conditioned quadratic-hex context-geometry heads; zero migration, balanced uniform approach initialization after calibration, full legal mask retained" if args.policy_version == "approach_family_v8" and contact_migrated else
                                                    "Preserved and froze inherited network; added isolated quadratic-hex context-geometry heads; zero migration, balanced uniform approach initialization after calibration, full legal mask retained" if args.policy_version == "approach_family_v7" and contact_migrated else
                                                    "Preserved and froze inherited network; added isolated direction/distance-square context-geometry heads; zero migration, balanced uniform approach initialization after calibration, full legal mask retained" if args.policy_version == "approach_family_v6" and contact_migrated else
                                                    "Preserved and froze inherited network; added isolated context-geometry approach heads; zero migration, balanced uniform approach initialization after calibration, full legal mask retained" if args.policy_version == "approach_family_v5" and contact_migrated else
                                                    "Preserved and froze inherited network; added isolated pre-contact MOVE/SKIP family and context-geometry interaction placement heads; zero migration, full legal mask retained" if args.policy_version == "approach_family_v4" and contact_migrated else
                                                    "Preserved and froze inherited network; added isolated pre-contact MOVE/SKIP family and context-conditioned MOVE placement heads; zero migration, full legal mask retained" if args.policy_version == "approach_family_v3" and contact_migrated else
                                                    "Preserved and froze inherited network; added isolated pre-contact MOVE/SKIP family and conditional MOVE placement heads; zero migration, full legal mask retained" if args.policy_version == "approach_family_v2" and contact_migrated else
                                                    "Preserved and froze inherited network; added an isolated pre-contact MOVE/SKIP family head; zero migration, full legal mask retained" if args.policy_version == "approach_family_v1" and contact_migrated else
                                                    "Preserved and froze inherited network; added isolated contact and per-side approach ranking coefficients; zero migration, explicit exploration initialization after calibration; full legal mask retained" if args.policy_version in ("approach_rank_v1", "approach_rank_v2", "approach_rank_v3") and contact_migrated else
                                                    "Preserved and froze inherited parameters; added two zero-weight strict-contact ranking features; full legal mask retained" if args.policy_version == "contact_rank_v1" and contact_migrated else
                                                    "Preserved inherited parameters; scoped contact advantage by visible enemy action flags; fresh optimizer" if args.policy_version == "contact_value_v2" and contact_migrated else
                                                    "Preserved inherited context/scorer/critic; added zero-weight contact action advantage; fresh optimizer" if args.policy_version == "contact_value_v1" and contact_migrated else
                                                   "Copied the inherited scorer into independent attacker/defender heads; fresh optimizer" if args.policy_version == "side_v1" and not inherited else
                                                   "Added zeroed visible turn-order and speed inputs; fresh optimizer" if args.policy_version == "timing_v1" and not inherited else
                                                   "Added zeroed summaries of legal attack alternatives; fresh optimizer" if args.policy_version == "decision_v1" and not inherited else
                                                   "Inherited all compatible weights; zero extra input weights; fresh optimizer" if args.policy_version in ("exchange_v1", "exchange_v2", "exchange_v3", "exchange_v4") and not inherited else None))
                    manifest["trials"].append(trial)
                    write_json(directory / "manifest.json", manifest)
                    contact_data = None
                    if args.contact_pretrain_updates:
                        from contact_pretrain import pretrain_contact
                        pretraining = pretrain_contact(model, args.resume, trial_dir, control, seed, args.contact_pretrain_updates, args.contact_pretrain_counts,
                                                                       balanced_contact=args.contact_pretrain_balanced, strict_contact=args.contact_pretrain_strict,
                                                                       loss_version=args.contact_pretrain_loss,
                                                                       return_data=bool(args.contact_retention_updates),
                                                                       pretrain_side=args.contact_pretrain_side,
                                                                       checkpoint_name="contact_pretrained_initial.zip")
                        if args.contact_retention_updates:
                            trial["contact_pretraining"], contact_data = pretraining
                            trial["contact_retention"] = contact_data["report"]
                        else:
                            trial["contact_pretraining"] = pretraining
                        write_json(directory / "manifest.json", manifest)
                    if args.policy_version in ("approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8"):
                        network = model.policy.mlp_extractor
                        if not inherited and not args.critic_only:
                            current_weights = dict(model.policy.named_parameters())
                            assert all(torch.equal(value, current_weights[name]) for name, value in frozen_weights.items()), "Calibration changed frozen weights"
                            if args.policy_version in ("approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8"):
                                with torch.no_grad():
                                    network.approach_prior_scale.zero_()
                            if args.policy_version not in ("approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8"):
                                with torch.no_grad():
                                    network.approach_alignment.fill_(1.)
                                    if args.policy_version == "approach_rank_v3":
                                        network.approach_placement_alignment.fill_(1.)
                                for name in approach_parameter_names:
                                    model.policy.optimizer.state.pop(getattr(network, name), None)
                        if args.critic_only:
                            frozen_weights = freeze_all_except(model, tuple(
                                name for name, parameter in model.policy.named_parameters()
                                if name.startswith(("mlp_extractor.critic.", "value_net."))))
                        else:
                            frozen_weights = freeze_inherited_contact_weights(model, approach=True,
                                                                             approach_family=args.policy_version in ("approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8"),
                                                                             freeze_alignment=args.freeze_contact_alignment,
                                                                             adapt_critic=args.adapt_critic)
                        if args.selective_unfreeze_scorer_output:
                            frozen_weights = freeze_all_except(model, (
                                "mlp_extractor.scorer.4.weight", "mlp_extractor.scorer.4.bias"))
                        if args.joint_approach_scorer_unfreeze:
                            if not getattr(model.policy, "approach_value_residual", False):
                                raise ValueError("Joint approach/scorer pilot requires inherited v8 value residuals")
                            joint_parameters = (
                                "mlp_extractor.scorer.4.weight", "mlp_extractor.scorer.4.bias",
                                "mlp_extractor.approach_family_attacker.weight",
                                "mlp_extractor.approach_family_attacker.bias",
                                "mlp_extractor.approach_family_defender.weight",
                                "mlp_extractor.approach_family_defender.bias",
                                "mlp_extractor.approach_move_weights",
                                "approach_value_attacker.weight", "approach_value_attacker.bias",
                                "approach_value_defender.weight", "approach_value_defender.bias")
                            frozen_weights = freeze_all_except(model, joint_parameters)
                        if args.freeze_contact_alignment and not args.critic_only:
                            model.policy.optimizer.state.pop(network.contact_alignment, None)
                            trial["contact_alignment_freeze"] = dict(
                                calibrated_value=float(network.contact_alignment.detach()),
                                timing="After initial calibration; retained across PPO rounds and reload",
                                probabilities_changed_by_freezing=False)
                        trial["frozen_parameters"] = list(frozen_weights)
                        trial["trainable_parameters"] = [name for name, p in model.policy.named_parameters() if p.requires_grad]
                        trial["trainable_scalars"] = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
                        if args.joint_approach_scorer_unfreeze and trial["trainable_scalars"] != 1011:
                            raise ValueError(f"Joint approach/scorer pilot expected 1011 trainable scalars, got {trial['trainable_scalars']}")
                        trial["critic_adaptation"] = dict(enabled=args.adapt_critic or args.critic_only,
                            mode="critic_only" if args.critic_only else "adapt_critic",
                            timing="Real reward PPO only; foundation actor stays frozen",
                            parameters=[name for name, p in model.policy.named_parameters()
                                        if p.requires_grad and name.startswith(("mlp_extractor.critic.", "value_net."))])
                        if args.critic_only:
                            trial["selective_unfreeze"] = dict(
                                mode="critic_only",
                                parameters=trial["trainable_parameters"],
                                scalars=trial["trainable_scalars"],
                                actor_frozen=True,
                                scorer_frozen=True,
                                approach_heads_frozen=True,
                                legal_mask_preserved=True,
                                optimizer_reset=False)
                        if args.selective_unfreeze_scorer_output:
                            trial["selective_unfreeze"] = dict(
                                mode="shared_scorer_output_only",
                                parameters=["mlp_extractor.scorer.4.weight", "mlp_extractor.scorer.4.bias"],
                                scalars=33,
                                foundation_actor_frozen=True,
                                critic_frozen=True,
                                approach_heads_frozen=True,
                                legal_mask_preserved=True,
                                optimizer_reset=False)
                        if args.joint_approach_scorer_unfreeze:
                            trial["selective_unfreeze"] = dict(
                                mode="joint_approach_scorer_value_residual",
                                parameters=trial["trainable_parameters"],
                                scalars=trial["trainable_scalars"],
                                expected_scalars=1011,
                                foundation_actor_frozen=True,
                                context_frozen=True,
                                critic_frozen=True,
                                contact_frozen=True,
                                legal_mask_preserved=True,
                                full_rollout_gae=True,
                                optimizer_reset=False)
                        if args.approach_value_residual:
                            assert model.policy.approach_value_residual
                            trial["approach_value_residual"] = dict(enabled=True, initial_zero=True,
                                parameters=[name for name, p in model.policy.named_parameters()
                                            if name.startswith(("approach_value_attacker.", "approach_value_defender."))],
                                scalars=236, inputs="117 inherited state features; separate linear heads by side",
                                scope="Existing approach_features eligibility; zero residual outside",
                                targets="Full-trajectory PPO returns; no reward/action filtering or labels",
                                foundation_critic_frozen=True, calibration_frozen=True,
                                actor_probabilities_changed_by_value_head=False)
                        if args.placement_only_rounds:
                            frozen_weights, initial_phase = configure_placement_phase(model, True)
                            trial["placement_schedule"] = dict(placement_only_rounds=args.placement_only_rounds,
                                initial_phase=initial_phase, weight_reset=False, optimizer_reset=False,
                                method=("Keep zero family heads frozen for initial PPO rounds; learn conditional destinations and independent state value residuals from real PPO returns, then release family heads" if args.approach_value_residual else
                                        "Keep zero family heads frozen for initial PPO rounds; learn conditional destinations from real rewards, then release family heads"))
                        initial = trial_dir / "approach_initialized.zip"
                        if args.approach_family_decode:
                            model.policy.approach_family_decode = True
                            model.policy_kwargs["approach_family_decode"] = True
                            trial["deterministic_decoding"] = dict(
                                rule="eligible_masked_family_then_candidate", tie="SKIP", mass_tolerance=1e-6,
                                outside_scope="inherited_candidate", sampling_distribution_changed=False,
                                enabled_after_contact_calibration=True)
                        model.save(initial)
                        family_head = args.policy_version in ("approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8")
                        trial["approach_initialization"] = dict(checkpoint=str(initial), checkpoint_sha256=sha256(initial),
                            inherited=bool(inherited),
                            prior_scale=float(network.approach_prior_scale.detach()) if args.policy_version in ("approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") else None,
                            alignment=network.approach_alignment.detach().tolist() if not family_head else None,
                            weights=network.approach_weights.detach().tolist() if not family_head else None,
                            placement_alignment=network.approach_placement_alignment.detach().tolist() if args.policy_version == "approach_rank_v3" else None,
                            family_head=(dict(attacker=network.approach_family_attacker.weight.detach().tolist(),
                                              defender=network.approach_family_defender.weight.detach().tolist(),
                                              move_weights=network.approach_move_weights.detach().tolist()
                                              if args.policy_version in ("approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") else None)
                                         if family_head else None),
                            method=("Start eligible pre-contact MOVE/SKIP at equal family mass with uniform conditional MOVE; condition family choice on turn-order rank and remaining speed; retain quadratic hex placement interactions and full legal mask" if args.policy_version == "approach_family_v8" else
                                    "Start eligible pre-contact MOVE/SKIP at equal family mass with uniform conditional MOVE; learn relative hex axes and quadratic interactions; contact scorer and full legal mask retained" if args.policy_version == "approach_family_v7" else
                                    "Start eligible pre-contact MOVE/SKIP at equal family mass with uniform conditional MOVE; learn relative hex directions and distance-square context interactions; contact scorer and full legal mask retained" if args.policy_version == "approach_family_v6" else
                                    "Start eligible pre-contact MOVE/SKIP at equal family mass with uniform conditional MOVE; remove frozen inherited approach prior and learn context-geometry interaction scores; contact scorer and full legal mask retained" if args.policy_version == "approach_family_v5" else
                                    "Learn side-specific MOVE/SKIP family probabilities and context-geometry interaction placement scores in eligible visible pre-contact states; retain inherited contact scorer and full legal mask" if args.policy_version == "approach_family_v4" else
                                    "Learn side-specific MOVE/SKIP family probabilities and context-conditioned MOVE placement scores in eligible visible pre-contact states; retain inherited contact scorer and full legal mask" if args.policy_version == "approach_family_v3" else
                                    "Learn side-specific MOVE/SKIP family probabilities and conditional MOVE placement scores in eligible visible pre-contact states; retain inherited contact scorer and full legal mask" if args.policy_version == "approach_family_v2" else
                                    "Learn side-specific MOVE/SKIP family probabilities only in eligible visible pre-contact states; retain inherited conditional candidate distribution and full legal mask" if family_head else
                                    "Flatten conditional MOVE probabilities and balance total MOVE/SKIP only in eligible visible pre-contact states; all legal actions retained" if args.policy_version == "approach_rank_v3" else
                                    "Balance SKIP with total MOVE probability only in eligible visible pre-contact states; all legal actions retained") if not inherited else "Inherited approach coefficients unchanged")
                        write_json(directory / "manifest.json", manifest)
                    for round_index in range(first_round, first_round + args.rounds):
                        control.poll(f"stage1 {version} seed{seed} round{round_index}")
                        if round_index != first_round:
                            round_stack.close()
                            round_stack = stack.enter_context(ExitStack())
                            vec, bases, scene_records = start_training_round(round_stack, trial_dir, round_index, args, control, version)
                            # Old observations belong to the terminated battle
                            # processes. Reset before sampling from the new bank.
                            model.set_env(vec, force_reset=True)
                        phase = None
                        if args.placement_only_rounds:
                            # Verify the previous phase before removing its
                            # family freeze; otherwise a boundary could hide drift.
                            current_weights = dict(model.policy.named_parameters())
                            assert all(torch.equal(value, current_weights[name]) for name, value in frozen_weights.items())
                            frozen_weights, phase = configure_placement_phase(model, round_index < args.placement_only_rounds)
                            trial.setdefault("started_training_phases", []).append(dict(round=round_index, **phase))
                        for base in bases:
                            base.shaping_gamma = model.gamma
                            base.exchange_regret_weight = args.regret_weight
                            base.exchange_advantage_weight = args.exchange_advantage_weight
                            base.approach_potential_weight = args.approach_weight
                            base.step_cost = args.step_cost
                            base.initiative_skip_bonus = args.initiative_skip_bonus
                            base.action_quality_weight = args.action_quality_weight
                            base.dummy_skip_penalty = args.dummy_skip_penalty
                            base.terminal_weight = args.terminal_weight
                        trial.setdefault("started_training_rounds", []).append(dict(round=round_index, scenes=scene_records))
                        write_json(directory / "manifest.json", manifest)
                        before = model.num_timesteps
                        contact_gain_before = float(model.policy.mlp_extractor.contact_gain.detach()) if args.contact_only else None
                        contact_alignment_before = float(model.policy.mlp_extractor.contact_alignment.detach()) if args.policy_version in ("contact_rank_v1", "approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") else None
                        approach_before = {name: getattr(model.policy.mlp_extractor, name).detach().tolist()
                                           for name in approach_parameter_names} if args.policy_version in ("approach_rank_v1", "approach_rank_v2", "approach_rank_v3") else (
                                               approach_parameter_values(model.policy.mlp_extractor, approach_parameter_names)
                                                                     if args.policy_version in ("approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") else None)
                        critic_before = {name: p.detach().clone() for name, p in model.policy.named_parameters()
                                         if name.startswith(("mlp_extractor.critic.", "value_net."))} if (args.adapt_critic or args.critic_only) else {}
                        callback = TrainingLog(trial_dir / "training_episodes.jsonl", 1, control)
                        data = None
                        if args.dummy_retention_updates:
                            from contact_pretrain import collect_dummy_retention, DummyRetentionLog
                            retention_dir = trial_dir / f"dummy_retention_round{round_index}"
                            retention_dir.mkdir()
                            data = collect_dummy_retention(args.resume, retention_dir, control,
                                args.train_seed_start + round_index * 8000 + 6000,
                                args.dummy_retention_battles, args.dummy_retention_counts or args.training_counts)
                            trial.setdefault("dummy_retention", []).append(data[3])
                        if args.dummy_retention_updates or args.contact_retention_updates:
                            from contact_pretrain import DummyRetentionLog
                            callback = DummyRetentionLog(trial_dir / "training_episodes.jsonl", 1, control,
                                data, args.dummy_retention_updates, seed + round_index,
                                contact_data=contact_data, contact_updates=args.contact_retention_updates,
                                contact_budget=args.contact_retention_budget,
                                contact_interval=args.contact_retention_interval)
                        if args.approach_only_updates:
                            update_audit = trial_dir / f"approach_updates_round{round_index}.jsonl"
                            assert not update_audit.exists()
                            model.approach_update_audit_path = str(update_audit)
                            model.approach_update_round = round_index
                        model.learn(total_timesteps=args.steps_per_round, callback=callback, reset_num_timesteps=False)
                        assert _model_state_is_finite(model)
                        if args.post_contact_pretrain_updates:
                            from contact_pretrain import pretrain_contact
                            trial[f"post_contact_pretraining_round{round_index}"] = pretrain_contact(
                                model, args.resume, trial_dir, control, seed + 100000 + round_index,
                                args.post_contact_pretrain_updates, args.contact_pretrain_counts,
                                balanced_contact=args.contact_pretrain_balanced, strict_contact=args.contact_pretrain_strict,
                                loss_version=args.contact_pretrain_loss, pretrain_side=args.contact_pretrain_side,
                                checkpoint_name=f"post_contact_pretrained_round{round_index}.zip")
                        if frozen_weights:
                            current_weights = dict(model.policy.named_parameters())
                            assert all(torch.equal(value, current_weights[name]) for name, value in frozen_weights.items()), "Frozen inherited weights changed"
                        checkpoint = trial_dir / f"round{round_index}.zip"
                        model.save(checkpoint)
                        model.save(directory / "latest.zip")
                        save_model_metadata(str(checkpoint.with_suffix("")), reward_version=version,
                                            policy_class=f"{type(model.policy).__module__}.{type(model.policy).__name__}",
                                            training_timesteps=model.num_timesteps, source_model_sha256=source_hash)
                        results = {s: run_evaluation(model, banks[s], trial_dir, f"validation_round{round_index}_{s}", s, control) for s in banks}
                        accepted, details = validation_gate(results, references)
                        trial["rounds"].append(dict(round=round_index, trained_actions=model.num_timesteps - before,
                                                     total_timesteps=model.num_timesteps, checkpoint=str(checkpoint),
                                                     checkpoint_sha256=sha256(checkpoint),
                                                     training_scenes=scene_records,
                                                     training_phase=phase,
                                                     approach_update_audit=(dict(file=str(update_audit), sha256=sha256(update_audit))
                                                                            if args.approach_only_updates else None),
                                                     inherited_weights_unchanged=True if frozen_weights else None,
                                                     contact_gain_before=contact_gain_before,
                                                     contact_gain_after=float(model.policy.mlp_extractor.contact_gain.detach()) if args.contact_only else None,
                                                     contact_alignment_before=contact_alignment_before,
                                                     contact_alignment_after=float(model.policy.mlp_extractor.contact_alignment.detach()) if args.policy_version in ("contact_rank_v1", "approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") else None,
                                                     approach_before=approach_before,
                                                     approach_after=({name: getattr(model.policy.mlp_extractor, name).detach().tolist()
                                                                      for name in approach_parameter_names}
                                                                     if args.policy_version in ("approach_rank_v1", "approach_rank_v2", "approach_rank_v3") else
                                                                     approach_parameter_values(model.policy.mlp_extractor, approach_parameter_names)
                                                                     if args.policy_version in ("approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8") else None),
                                                     critic_update=dict(
                                                         changed_parameters=[name for name, value in critic_before.items()
                                                                             if not torch.equal(value, current_weights[name])],
                                                         max_abs_delta=max(float((value-current_weights[name]).abs().max())
                                                                           for name, value in critic_before.items())) if critic_before else None,
                                                     validation=scores(results), validation_gate=accepted, gate_details=details))
                        write_json(directory / "manifest.json", manifest)
                        print(f"TRIAL {version} seed={seed} round={round_index} {json.dumps(details)} gate={accepted}", flush=True)
        # Pilot results select a development candidate, never a released model.
        candidates = [(r, t) for t in manifest["trials"] for r in t["rounds"]]
        best, trial = max(candidates, key=lambda pair: (pair[0]["validation_gate"], pair[0]["gate_details"]["swordsman"]["macro_win"]))
        manifest["best_development_checkpoint"] = best["checkpoint"]
        manifest["best_gate_details"] = best["gate_details"]
        manifest["status"] = "requires_independent_acceptance" if best["validation_gate"] else "validation_not_passed"
        print(f"PILOT FINISHED: {manifest['status']}; no model promotion or content expansion", flush=True)
    except (TrainingStopped, KeyboardInterrupt):
        manifest["status"] = "stopped"
        if model is not None and _model_state_is_finite(model):
            checkpoint = directory / "interrupted.zip"
            model.save(checkpoint)
            save_model_metadata(str(checkpoint.with_suffix("")), reward_version=version,
                                policy_class=f"{type(model.policy).__module__}.{type(model.policy).__name__}",
                                training_timesteps=model.num_timesteps, source_model_sha256=source_hash)
            manifest["interrupted_checkpoint"] = str(checkpoint)
            manifest["interrupted_checkpoint_sha256"] = sha256(checkpoint)
            print(f"Stopped and saved: {checkpoint}", flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        if model is not None and _model_state_is_finite(model):
            checkpoint = directory / "failed_checkpoint.zip"
            model.save(checkpoint)
            manifest["failed_checkpoint"] = str(checkpoint)
        raise
    finally:
        manifest["source_model_unchanged"] = sha256(args.resume) == source_hash
        manifest["finished"] = datetime.now().isoformat()
        write_json(directory / "manifest.json", manifest)
        control.close("stopped" if manifest["status"] == "stopped" else "failed" if manifest["status"] == "failed" else "finished")
        assert manifest["source_model_unchanged"]


if __name__ == "__main__":
    main()
