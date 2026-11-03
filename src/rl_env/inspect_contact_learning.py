"""Inspect real contact decisions without changing policy actions or weights."""
import argparse
from collections import Counter
from datetime import datetime
import json
import logging
from pathlib import Path

import numpy as np
import torch

from contact_duel import swordsman_action_values
from train_stage1 import scene_bank
from train_curriculum import RL_DIR, EXE, engine, write_json, sha256, BattleBatchMaskablePPO
from training_control import TrainingControl, TrainingStopped
from vt2_observation import encode_observation, action_masks


def contact_decision_regret(skip_advantage, chosen_type):
    """Score both exchange choices; MOVE has no value in this restricted DP."""
    if chosen_type == "ATTACK":
        return max(0., skip_advantage)
    if chosen_type == "SKIP":
        return max(0., -skip_advantage)
    return None


def select_action_index(valid_actions, probabilities, decision_rule):
    """Select an action using candidate or narrowly scoped family decoding."""
    index = int(probabilities.argmax())
    if decision_rule == "candidate":
        return index

    groups = [[i for i, action in enumerate(valid_actions) if action["type"] == kind]
              for kind in ("SKIP", "MOVE", "ATTACK")]
    if decision_rule == "approach_family" and groups[2]:
        return index

    eligible_groups = groups[:2] if decision_rule == "approach_family" else groups
    selected = max((group for group in eligible_groups if group),
                   key=lambda group: probabilities[group].sum())
    return max(selected, key=lambda i: probabilities[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--per-side", type=int, default=200)
    parser.add_argument("--counts", type=int, nargs="+", default=[12, 20, 28, 40])
    parser.add_argument("--approach-opportunities", action="store_true")
    parser.add_argument("--stage", choices=("equal", "dummy"), default="equal")
    parser.add_argument("--monsters", choices=("peasant", "swordsman"), nargs="+", default=["swordsman"])
    parser.add_argument("--action-distributions", action="store_true")
    parser.add_argument("--decision-rule", choices=("candidate", "family", "approach_family", "policy"), default="candidate",
                        help="Diagnostic only: compare candidate argmax, all-family decoding, or pre-contact MOVE/SKIP decoding")
    parser.add_argument("--seed-start", type=int, default=64000)
    args = parser.parse_args()
    if args.per_side < 1:
        parser.error("Budget must be positive")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        parser.error("Use a new directory")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    manifest = dict(status="running", started=datetime.now().isoformat(), evaluations={},
                    executable_sha256=sha256(EXE), weights_updated=False,
                    stage=args.stage, seed_start=args.seed_start, counts=args.counts,
                    monsters=args.monsters, action_distributions=args.action_distributions,
                    decision_rule=args.decision_rule,
                    purpose="Policy probability and actual contact decisions on development scenes")
    control = TrainingControl(directory)
    try:
        for checkpoint in args.checkpoints:
            model_hash = sha256(checkpoint)
            model = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
            name = checkpoint.parent.name + "_" + checkpoint.stem + "_" + model_hash[:8]
            rows, episodes, distributions = [], [], []
            for side in (("defender",) if args.stage == "dummy" else ("attacker", "defender")):
                bank = [s for s in scene_bank(args.stage, side, args.per_side * 2, args.seed_start, 1939, args.counts)
                        if s["group"] in {f"{args.stage}/{monster}" for monster in args.monsters}]
                file = directory / f"{name}_{side}_scenarios.json"
                write_json(file, bank)
                with engine(file, side, control, diagnostics=True) as base:
                    for scene in bank:
                        state, info = base.reset()
                        assert not info["skipped_terminal_connections"]
                        for step in range(2000):
                            control.poll(name)
                            obs, mask = encode_observation(state), action_masks(state)
                            with torch.no_grad():
                                tensor, _ = model.policy.obs_to_tensor(obs)
                                probabilities = model.policy.get_distribution(tensor, action_masks=mask).distribution.probs[0].cpu().numpy()
                            if args.decision_rule == "policy":
                                with torch.no_grad():
                                    index = int(model.policy._predict(tensor, deterministic=True, action_masks=mask)[0])
                            else:
                                index = select_action_index(state["valid_actions"], probabilities, args.decision_rule)
                            if args.action_distributions:
                                families = {}
                                for kind in ("SKIP", "MOVE", "ATTACK"):
                                    indices = [i for i, a in enumerate(state["valid_actions"]) if a["type"] == kind]
                                    best = max(indices, key=lambda i: probabilities[i]) if indices else None
                                    families[kind] = dict(count=len(indices),
                                        probability=float(probabilities[indices].sum()),
                                        max_probability=float(probabilities[best]) if best is not None else 0.0,
                                        best_action=state["valid_actions"][best] if best is not None else None)
                                distributions.append(dict(side=side, group=scene["group"], seed=scene["seed"],
                                    turn=state["turn_number"], step=step, families=families,
                                    current_cell=next(u["head_cell"] for u in state["units"] if u["uid"] == state["current_unit_uid"]),
                                    chosen_action=state["valid_actions"][index],
                                    chosen_type=state["valid_actions"][index]["type"],
                                    chosen_probability=float(probabilities[index])))
                                approach_features = getattr(model.policy.mlp_extractor, "approach_features", None)
                                if approach_features is not None:
                                    with torch.no_grad():
                                        eligible, _, _, _, features = approach_features(tensor)
                                    distributions[-1].update(approach_eligible=bool(eligible[0]),
                                        approach_chosen_features=features[0, index].cpu().tolist()
                                            if state["valid_actions"][index]["type"] == "MOVE" else None)
                            hp = base._exchange_hp(state, allow_approach=args.approach_opportunities)
                            if hp is not None:
                                attack, skip = swordsman_action_values()[:, hp[0], hp[1]]
                                rows.append(dict(side=side, seed=scene["seed"], turn=state["turn_number"], own_hp=hp[0], enemy_hp=hp[1],
                                                 skip_advantage=float(skip - attack), skip_probability=float(probabilities[0]),
                                                 chosen_type=state["valid_actions"][index]["type"],
                                                 chosen_probability=float(probabilities[index]),
                                                 own_retaliation=next(u["retaliation_allowed"] for u in state["units"] if u["side"] == side),
                                                 enemy_has_moved=next(u["has_moved"] for u in state["units"] if u["side"] != side),
                                                 enemy_has_attacked=next(u["has_attacked"] for u in state["units"] if u["side"] != side)))
                            previous = state
                            state, _, done, truncated, info = base.step(state["valid_actions"][index])
                            if args.action_distributions:
                                distributions[-1].update(
                                    distance_before=-30 * base._potential(previous, safety=False),
                                    distance_after=-30 * base._potential(state, safety=False),
                                    legacy_move_shaping=5 * base._action_quality_shaping(previous)
                                        if distributions[-1]["chosen_type"] == "MOVE" else 0.0)
                            assert not truncated and not info["protocol_error"] and info["last_action_feedback"]["status"] == "executed"
                            if done:
                                break
                        else:
                            raise RuntimeError("Contact diagnostic timed out")
                        episodes.append(dict(side=side, group=scene["group"], seed=scene["seed"], steps=step + 1,
                                             termination_reason=state["termination_reason"],
                                             win=info["agent_won"] and state["termination_reason"] == "army_defeated"))
            better = [r for r in rows if r["skip_advantage"] > 1e-6]
            attack_better = [r for r in rows if r["skip_advantage"] < -1e-6]
            regrets = [contact_decision_regret(r["skip_advantage"], r["chosen_type"]) for r in rows]
            regrets = [value for value in regrets if value is not None]
            assert sha256(checkpoint) == model_hash, "Diagnostic changed checkpoint weights"
            distribution_summary = {}
            for group in sorted({r["group"] for r in distributions}):
                decisions = [r for r in distributions if r["group"] == group]
                precontact = [r for r in decisions if not r["families"]["ATTACK"]["count"]]
                eligible_approach = [r for r in precontact if r.get("approach_eligible", False)]
                distribution_summary[group] = dict(decisions=len(decisions),
                    chosen_types=dict(Counter(r["chosen_type"] for r in decisions)),
                    precontact_decisions=len(precontact),
                    precontact_chosen_types=dict(Counter(r["chosen_type"] for r in precontact)),
                    approach_scope_recorded=any("approach_eligible" in r for r in decisions),
                    eligible_approach_decisions=len(eligible_approach),
                    eligible_approach_chosen_types=dict(Counter(r["chosen_type"] for r in eligible_approach)),
                    skip_chosen_with_more_move_mass=sum(r["chosen_type"] == "SKIP" and
                        r["families"]["MOVE"]["probability"] > r["families"]["SKIP"]["probability"] for r in precontact),
                    mean_precontact_probabilities={kind: float(np.mean([r["families"][kind]["probability"] for r in precontact]))
                        for kind in ("SKIP", "MOVE", "ATTACK")} if precontact else {})
            summary = dict(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=model_hash,
                           decision_rule=args.decision_rule,
                           weights_unchanged=True, action_distribution_summary=distribution_summary,
                           battles=len(episodes), wins=sum(r["win"] for r in episodes), contact_decisions=len(rows),
                           mean_steps=float(np.mean([r["steps"] for r in episodes])),
                           terminal_reasons=dict(Counter(r["termination_reason"] for r in episodes)),
                           skip_better_decisions=len(better), chosen_types=dict(Counter(r["chosen_type"] for r in rows)),
                           skip_better_chosen_types=dict(Counter(r["chosen_type"] for r in better)),
                           attack_better_decisions=len(attack_better),
                           attack_better_chosen_types=dict(Counter(r["chosen_type"] for r in attack_better)),
                           skip_better_probability_quantiles=np.quantile([r["skip_probability"] for r in better], [0, .25, .5, .75, 1]).tolist() if better else [],
                           mean_regret=float(np.mean(regrets)) if regrets else None,
                           scored_contact_decisions=len(regrets),
                           regret_definition="restricted max(ATTACK, SKIP) minus chosen value; both choices scored, MOVE excluded")
            write_json(directory / f"{name}.json", dict(summary=summary, decisions=rows, episodes=episodes,
                                                       action_distributions=distributions))
            manifest["evaluations"][name] = summary
            write_json(directory / "manifest.json", manifest)
            print(json.dumps(summary), flush=True)
        manifest["status"] = "diagnosed"
    except (TrainingStopped, KeyboardInterrupt):
        manifest["status"] = "stopped"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["finished"] = datetime.now().isoformat()
        write_json(directory / "manifest.json", manifest)
        control.close("finished" if manifest["status"] == "diagnosed" else manifest["status"])


if __name__ == "__main__":
    main()
