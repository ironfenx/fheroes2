"""Timing inputs start neutral, receive gradients, and survive save/load."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from candidate_policy import migrate_timing_policy
from test_vt2_encode import fixture
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from vt2_observation import encode_observation, action_masks


def main():
    torch.set_num_threads(1)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    digest = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    state = fixture()
    state["battle_over"] = False
    obs, mask = encode_observation(state), action_masks(state)
    tensor, _ = model.policy.obs_to_tensor(obs)

    def outputs(policy):
        with torch.no_grad():
            return (policy.get_distribution(tensor, action_masks=mask).distribution.probs.clone(),
                    policy.predict_values(tensor).clone())

    before = outputs(model.policy)
    migrate_timing_policy(model)
    after = outputs(model.policy)
    assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(before, after))
    assert np.array_equal(model.predict(obs, action_masks=mask, deterministic=True)[0], before[0].argmax(1).numpy()[0])
    assert (after[0][0, ~mask] == 0).all() and all(p.requires_grad for p in model.policy.parameters())
    _, logprob, _ = model.policy.evaluate_actions(tensor, torch.tensor([1]), action_masks=mask)
    (-logprob.mean() + model.policy.predict_values(tensor).mean()).backward()
    assert model.policy.mlp_extractor.context_net[0].weight.grad[:, -4:].abs().sum() > 0
    assert model.policy.mlp_extractor.critic[0].weight.grad[:, -4:].abs().sum() > 0
    with TemporaryDirectory() as temp:
        checkpoint = Path(temp) / "timing.zip"
        model.save(checkpoint)
        restored = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        assert all(torch.equal(a, b) for a, b in zip(after, outputs(restored.policy)))
    assert sha256(source) == digest
    print("PASS: neutral timing migration, full legal mask, trainable actor/value timing inputs, save/load and source hash")


if __name__ == "__main__":
    main()
