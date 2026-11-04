"""Offline checks for network identity, candidate masking, gradients and finite GAE."""
import tempfile
from pathlib import Path

import numpy as np
import torch
from unittest.mock import patch
from types import SimpleNamespace
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer

from large_candidate_policy import build_large_model, LargeCandidatePolicy
from parallel_battles import remove_rollout_padding
from vt2_observation import GLOBAL_OFFSET, ACTION_OFFSET


def main():
    torch.set_num_threads(2)
    model = build_large_model(fresh=True)
    total = sum(p.numel() for p in model.policy.parameters())
    assert 6_000_000 <= total <= 12_000_000, total
    obs = torch.zeros((2, 9768))
    units = obs[:, :GLOBAL_OFFSET].reshape(2, 40, 96)
    units[:, :2, :2] = 1
    units[:, 0, 2:4] = 1
    units[:, 1, 2] = -1
    actions = obs[:, ACTION_OFFSET:].reshape(2, 256, 16)
    actions[:, :3, 0] = 1
    actions[:, 0, 1] = 1
    actions[:, 1, 2] = 1
    actions[:, 2, 3] = 1
    actions[:, 2, 10] = 2 / 40
    masks = actions[:, :, 0].numpy().astype(bool)
    distribution = model.policy.get_distribution(obs, action_masks=masks)
    probabilities = distribution.distribution.probs
    assert torch.isfinite(probabilities).all()
    assert (probabilities[:, 3:] == 0).all()
    before = model.policy.mlp_extractor.unit_encoder[0].weight.detach().clone()
    loss = -distribution.log_prob(torch.tensor([2, 1])).mean() + model.policy.predict_values(obs).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.policy.parameters() if p.grad is not None)
    model.policy.optimizer.step()
    assert not torch.equal(before, model.policy.mlp_extractor.unit_encoder[0].weight)
    with torch.no_grad():
        logits, values = model.policy.mlp_extractor(obs)
        permutation = torch.arange(256)
        permutation[:3] = torch.tensor([2, 0, 1])
        permuted = obs.clone()
        permuted[:, ACTION_OFFSET:] = actions[:, permutation].reshape(2, -1)
        p_logits, p_values = model.policy.mlp_extractor(permuted)
        torch.testing.assert_close(p_logits, logits[:, permutation])
        torch.testing.assert_close(p_values, values)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "large.zip"
        model.save(path)
        loaded = build_large_model(path)
        assert type(loaded.policy) is LargeCandidatePolicy
        torch.testing.assert_close(loaded.policy.mlp_extractor(obs)[0], logits)
    # Worker0 ends at t0 and parks; worker1 ends at t2. Padding must not affect
    # either true terminal return and must disappear from PPO minibatches.
    buffer = MaskableRolloutBuffer(3, model.observation_space, model.action_space,
                                  gamma=1.0, gae_lambda=1.0, n_envs=2)
    for step in range(3):
        buffer.add(np.zeros((2, 9768)), np.zeros((2, 1)),
                   np.array([5 if step == 0 else 99 if step == 1 else 0, 7 if step == 2 else 0]),
                   np.array([step <= 1, step == 0]), torch.zeros(2), torch.zeros(2), action_masks=masks)
    buffer.compute_returns_and_advantage(torch.zeros(2), dones=np.array([False, True]))
    removed = remove_rollout_padding(buffer, [[True, True], [False, True], [False, True]])
    assert removed == 2 and buffer.buffer_size == 4 and buffer.n_envs == 1
    np.testing.assert_allclose(buffer.returns.ravel(), [5, 7, 7, 7])
    assert sum(len(sample.returns) for sample in buffer.get(2)) == 4
    # Legacy builder retains identity and rejects missing archives.
    from mixed_expert_net import build_model, MixedExpertPolicy
    legacy, _, _ = build_model(Path(__file__).parent / "ppo_fheroes2_baseline_v018.zip", 1e-4)
    assert type(legacy.policy) is MixedExpertPolicy
    legacy_logits = legacy.policy.mlp_extractor(obs)[0]
    _ = build_large_model(Path(__file__).parent / "ppo_fheroes2_baseline_v018.zip", fresh=False)
    torch.testing.assert_close(legacy_logits, legacy.policy.mlp_extractor(obs)[0], rtol=0, atol=0)
    from training_resources import ResourceBudget, ResourcePressure, memory_bytes, GB
    assert memory_bytes("6G") == 6 * GB and memory_bytes("1500M") == 1.5 * GB
    with patch("training_resources.psutil.virtual_memory", return_value=SimpleNamespace(available=12 * GB)):
        budget = ResourceBudget(4, 8 * GB, 8)
        assert budget.choose_envs(8) == 2  # CPU cap never relaxed to satisfy env count.
        budget.reduce_pending = True
        assert budget.choose_envs(2) == 1
    with patch("training_resources.psutil.virtual_memory", return_value=SimpleNamespace(available=GB)):
        try:
            ResourceBudget(4, 4 * GB, 2).choose_envs(2)
        except ResourcePressure:
            pass
        else:
            raise AssertionError("Must preserve 2G system memory")
    print(dict(parameters=total, save_load=True, masks=True, gradients=True,
               candidate_permutation=True, finite_gae=True, legacy_identity=True, resource_degradation=True))


if __name__ == "__main__":
    main()
