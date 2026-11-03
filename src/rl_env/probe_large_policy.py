"""Real-observation forward benchmark, including legacy/direct/predict paths."""
import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from training_resources import ResourceBudget, memory_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    budget = ResourceBudget(4, memory_bytes("4G"), 1)
    budget.apply()
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    from large_candidate_policy import build_large_model
    from mixed_expert_net import build_model
    from train_large_policy import batch
    from train_curriculum import engine, write_json
    from vt2_observation import encode_observation, action_masks
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    scene_file = directory / "scenes.json"
    write_json(scene_file, batch(700, 8))
    model = build_large_model(fresh=True)
    legacy, _, _ = build_model(Path(__file__).parent / "ppo_fheroes2_baseline_v018.zip", 1e-4)
    legacy.policy.mlp_extractor.rank_enabled = True
    observations, masks = [], []
    with engine(scene_file, "defender", reward_version="melee_v2", resource_spec=budget.spec) as base:
        for _ in range(8):
            state, _ = base.reset()
            while True:
                obs, mask = encode_observation(state), action_masks(state)
                observations.append(obs)
                masks.append(mask)
                action = int(model.predict(obs, action_masks=mask, deterministic=False)[0])
                state, _, done, truncated, info = base.step(state["valid_actions"][action])
                assert not truncated and not info.get("protocol_error"), info
                if done:
                    break
    np.savez_compressed(directory / "observations.npz", observations=observations, masks=masks)
    sample = torch.from_numpy(np.asarray(observations[:16]))
    mask_batch = np.asarray(masks[:16])
    def benchmark(function):
        for i in range(8):
            function(i % len(sample))
        times = []
        for i in range(100):
            begin = time.perf_counter()
            function(i % len(sample))
            times.append((time.perf_counter() - begin) * 1000)
        return dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                    max_ms=max(times), mean_ms=float(np.mean(times)))
    results = dict(real_observations=len(observations), threads=torch.get_num_threads(),
                   parameters=sum(p.numel() for p in model.policy.parameters()))
    with torch.no_grad():
        for label, network in (("large", model), ("legacy", legacy)):
            results[label + "_extractor"] = benchmark(lambda i: network.policy.mlp_extractor(sample[i:i+1]))
            results[label + "_policy_direct"] = benchmark(lambda i: network.policy(sample[i:i+1], action_masks=mask_batch[i:i+1]))
            results[label + "_predict"] = benchmark(lambda i: network.predict(sample[i].numpy(), action_masks=mask_batch[i], deterministic=False))
        for size in (1, 4, 8):
            results[f"large_batch{size}"] = benchmark(lambda i: model.policy(sample[:size], action_masks=mask_batch[:size]))
    write_json(directory / "benchmark.json", results)
    print(results)


if __name__ == "__main__":
    main()
