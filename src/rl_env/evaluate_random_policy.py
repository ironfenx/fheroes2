"""Random-scene evaluation of a large-policy archive.

Training samples each round's battles from a random-mechanism pool covering all 66
monster types.  `train_curriculum.evaluate` asserts that no scene is skipped, which
holds for the fixed five-formation bank but not here: a random pairing can be decided
before the RL side ever acts (archers versus peasants), and the engine then delivers a
terminal-only packet that `melee_env.reset` already consumes.  This evaluator therefore
counts *valid* episodes -- one where the agent actually made a decision -- and keeps
drawing from the pool until it has the requested number.
"""
import argparse
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from training_resources import ResourceBudget, memory_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--battles", type=int, default=120)
    parser.add_argument("--seed", type=int, default=9_009_100)
    parser.add_argument("--max-cpus", type=int, default=4)
    parser.add_argument("--max-memory", type=memory_bytes, default="4G")
    parser.add_argument("--max-steps", type=int, default=2000)
    args = parser.parse_args(argv)
    budget = ResourceBudget(args.max_cpus, args.max_memory, 1)
    budget.apply()
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")

    from stable_baselines3.common.save_util import load_from_zip_file
    from large_candidate_policy import LargeCandidatePolicy, build_large_model
    from train_curriculum import engine, write_json, summarize
    from vt2_observation import encode_observation, action_masks
    import torch

    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    data, _, _ = load_from_zip_file(args.checkpoint, device="cpu")
    if data["policy_class"] is not LargeCandidatePolicy:
        raise ValueError("This evaluator requires a large_candidate_v1 archive; no random fallback")
    _, params, _ = load_from_zip_file(args.checkpoint, device="cpu")
    has_attn = any("action_attn" in k for k in params["policy"])
    print("[评估] 动作间注意力: %s" % ("开" if has_attn else "关"), flush=True)
    model = build_large_model(args.checkpoint, action_attention=has_attn)

    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    rng = np.random.default_rng(args.seed)
    # Draw a generous bank: skipped scenes are consumed, so ask for 4x the target.
    picks = rng.integers(0, len(pool), args.battles * 4)
    # Seeds must stay inside int32: the engine parses them as 32-bit and silently
    # fails to start on larger values (surfaces as a 120s connect timeout).
    scenes = [dict(pool[int(i)], seed=9_000_000 + j) for j, i in enumerate(picks)]
    monsters = sorted({u["monster"] for s in scenes for u in s["attacker"] + s["defender"]})

    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    scene_file = directory / "scenes.json"
    write_json(scene_file, scenes)
    print("[场景] 池 %d，抽取 %d，覆盖兵种 %d 种" % (len(pool), len(scenes), len(monsters)), flush=True)

    results = {}
    for side in ("defender", "attacker"):
        torch.manual_seed(4242)
        rows, skipped, attempts = [], 0, 0
        started = time.perf_counter()
        with engine(scene_file, side, reward_version="melee_v2", resource_spec=budget.spec) as base:
            while len(rows) < args.battles:
                if attempts >= len(scenes):
                    raise RuntimeError("Ran out of scenes after %d attempts (%d valid)" % (attempts, len(rows)))
                state, reset_info = base.reset()
                attempts += 1
                if reset_info["skipped_terminal_connections"]:
                    skipped += int(reset_info["skipped_terminal_connections"])
                    continue
                scene = base.scenario_bank[base._scene_index % len(base.scenario_bank)]
                expected = [t["monster"] for t in scene["attacker"] + scene["defender"]]
                if [u["monster_id"] for u in state["units"]] != expected:
                    skipped += 1
                    base._close_client()
                    continue
                reward = opportunities = attack_choices = 0
                counts = Counter()
                done = False
                for step in range(args.max_steps):
                    mask = action_masks(state)
                    index = int(model.predict(encode_observation(state), action_masks=mask,
                                              deterministic=True)[0])
                    assert mask[index] and index < len(state["valid_actions"])
                    action = state["valid_actions"][index]
                    available = any(a["type"] == "ATTACK" for a in state["valid_actions"])
                    opportunities += available
                    attack_choices += available and action["type"] == "ATTACK"
                    counts[action["type"]] += 1
                    state, r, done, truncated, info = base.step(action)
                    assert not truncated and not info["protocol_error"], info
                    assert not info.get("invalid_action", False), info
                    reward += r
                    if done:
                        break
                else:
                    base._close_client()
                    info = dict(info, agent_won=False, winner_side=None)
                reason = state.get("termination_reason", "unknown") if done else "evaluation_timeout"
                rows.append(dict(group=scene.get("group", "random"), seed=scene["seed"], scenario=scene,
                                 win=bool(info["agent_won"] and reason == "army_defeated"),
                                 winner=info.get("winner_side"), steps=step + 1,
                                 turns=state["turn_number"], reward=reward,
                                 remaining_hp=sum(u["hp_total"] for u in state["units"] if u["side"] == side)
                                 / base.initial_hp[side],
                                 agent_side=side, termination_reason=reason,
                                 attack_opportunities=opportunities,
                                 attacks_when_available=attack_choices,
                                 actions=dict(counts)))
                with (directory / f"{side}_episodes.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
                if len(rows) % 20 == 0:
                    print("%s: %d/%d valid (skipped %d)" % (side, len(rows), args.battles, skipped), flush=True)
        result = dict(policy="deterministic", summary=summarize(rows), episodes=rows,
                      seconds=time.perf_counter() - started, skipped_scenes=skipped,
                      attempts=attempts, protocol_errors=0, invalid_actions=0)
        results[side] = result
        write_json(directory / f"{side}.json", result)
        wins = sum(1 for r in rows if r["win"])
        print("[%s] %d/%d = %.4f  跳过 %d" % (side, wins, len(rows), wins / len(rows), skipped), flush=True)
        budget.poll(force=True)
    write_json(directory / "results.json", results)


if __name__ == "__main__":
    main()
