"""Explicit frozen evaluation of a large-policy archive; never random fallback."""
import argparse
import logging
import os
from pathlib import Path

from training_resources import ResourceBudget, memory_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--battles", type=int, default=80)
    parser.add_argument("--max-cpus", type=int, default=4)
    parser.add_argument("--max-memory", type=memory_bytes, default="4G")
    args = parser.parse_args(argv)
    if args.battles < 1:
        parser.error("battles must be positive")
    budget = ResourceBudget(args.max_cpus, args.max_memory, 1)
    budget.apply()
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    from stable_baselines3.common.save_util import load_from_zip_file
    from large_candidate_policy import LargeCandidatePolicy, build_large_model
    from spatial_candidate_policy import SpatialLargeCandidatePolicy
    from train_large_policy import batch
    from train_curriculum import evaluate, write_json
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    data, _, _ = load_from_zip_file(args.checkpoint, device="cpu")
    if data["policy_class"] not in (LargeCandidatePolicy, SpatialLargeCandidatePolicy):
        raise ValueError("This evaluator requires a large_candidate_v1 archive; no random fallback")
    # 自动识别存档结构：带动作间注意力的 checkpoint 必须用同样的结构重建，
    # 否则 load_state_dict(exact_match=True) 会因 action_attn.* 直接报错。
    from stable_baselines3.common.save_util import load_from_zip_file as _lzf
    _, _params, _ = _lzf(args.checkpoint, device="cpu")
    _has_attn = any("action_attn" in k for k in _params["policy"])
    print("[评估] 动作间注意力: %s" % ("开" if _has_attn else "关"), flush=True)
    model = build_large_model(args.checkpoint, action_attention=_has_attn)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    scenes = batch(800, args.battles)
    results = {}
    for side in ("defender", "attacker"):
        results[side] = evaluate(model, scenes, directory, side, agent_side=side, reward_version="melee_v2", resource_spec=budget.spec)
        budget.poll(force=True)
    write_json(directory / "results.json", results)
    print({side: row["summary"] for side, row in results.items()})


if __name__ == "__main__":
    main()
