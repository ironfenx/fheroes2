"""Versioned migration, visible mechanics and stable archived-model loading."""
from copy import deepcopy
from pathlib import Path
import tempfile

import numpy as np
import torch

from candidate_policy import CandidateActorCriticPolicy, ExchangeCandidateActorCriticPolicy, TacticalCandidateActorCriticPolicy, migrate_exchange_policy
from test_vt2_encode import fixture
from train_curriculum import RL_DIR, sha256, BattleBatchMaskablePPO
from vt2_observation import encode_observation, action_masks, UNIT_FEATURES


def main():
    torch.set_num_threads(1)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    original_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    state = fixture()
    for unit in state["units"]:
        unit.update(monster_id=6, count=1, hp_total=6, hp_per_unit=25, speed=4,
                    attack=7, defense=9, base_damage_min=4, base_damage_max=6,
                    is_wide=False, retaliation_allowed=True)
    obs = encode_observation(state)
    mask = action_masks(state)
    tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        before = model.policy.get_distribution(tensor, action_masks=mask).distribution.probs
    migrate_exchange_policy(model)
    assert isinstance(model.policy, ExchangeCandidateActorCriticPolicy)
    assert not model.policy.optimizer.state
    assert model.policy.optimizer.param_groups[0]["lr"] == model.lr_schedule(1.) > 0
    with torch.no_grad():
        after = model.policy.get_distribution(tensor, action_masks=mask).distribution.probs
        context, _ = model.policy.mlp_extractor.features(tensor)
    assert torch.allclose(before, after, atol=1e-7, rtol=1e-6)
    assert context.shape == (1, 131)
    extra = context[0, 117:].numpy()
    assert np.isclose(extra[0], .5) and np.isclose(extra[1], .5)
    assert np.allclose(extra[6:10], np.array([3, 5, 3, 5]) / 12)
    assert np.isclose(extra[-1], -1 / 40)
    changed = tensor.clone()
    changed[0, UNIT_FEATURES + 94] = 0
    assert not torch.equal(model.policy.mlp_extractor.features(changed)[0], context)
    _, logprob, _ = model.policy.evaluate_actions(tensor, torch.tensor([0]), action_masks=mask)
    (-logprob.mean()).backward()
    assert model.policy.mlp_extractor.context_net[0].weight.grad[:, 117:].abs().sum() > 0
    special = deepcopy(state)
    special["units"][1].update(is_archer=True)
    special_tensor = torch.as_tensor(encode_observation(special)[None])
    assert (model.policy.mlp_extractor.features(special_tensor)[0][:, 117:] == 0).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "exchange.zip"
        model.save(checkpoint)
        restored = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        assert isinstance(restored.policy, ExchangeCandidateActorCriticPolicy)
        with torch.no_grad():
            restored_probs = restored.policy.get_distribution(tensor, action_masks=mask).distribution.probs
        assert torch.equal(restored_probs, after)
    assert type(BattleBatchMaskablePPO.load(source, device="cpu").policy) is CandidateActorCriticPolicy
    assert sha256(source) == original_hash
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    migrate_exchange_policy(model, "exchange_v2")
    assert isinstance(model.policy, TacticalCandidateActorCriticPolicy)
    assert model.policy.optimizer.param_groups[0]["lr"] == model.lr_schedule(1.) > 0
    with torch.no_grad():
        direct = model.policy.get_distribution(tensor, action_masks=mask).distribution.probs
        _, rows = model.policy.mlp_extractor.features(tensor)
    assert torch.allclose(before, direct, atol=1e-7, rtol=1e-6)
    assert rows.shape == (1, 256, 82) and torch.allclose(rows[0, 0, -14:], context[0, 117:])
    _, logprob, _ = model.policy.evaluate_actions(tensor, torch.tensor([0]), action_masks=mask)
    (-logprob.mean()).backward()
    assert model.policy.mlp_extractor.scorer[0].weight.grad[:, 100:].abs().sum() > 0
    weights = model.policy.mlp_extractor.scorer[0].weight.detach().clone()
    model.policy.optimizer.step()
    assert not torch.equal(weights, model.policy.mlp_extractor.scorer[0].weight)
    print("PASS: versioned migration preserves predictions, visible damage/HP/order are read, extra inputs learn, unsupported mechanics are gated and both policy versions reload")


if __name__ == "__main__":
    main()
