"""Check scoped approach learning, visible placement inputs, freezing and reload."""
import copy
from pathlib import Path
import tempfile

import numpy as np
import torch

from candidate_policy import migrate_contact_value_policy, hex_distance
from test_vt2_encode import fixture
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from train_stage1 import freeze_inherited_contact_weights
from vt2_observation import encode_observation, action_masks


def main():
    torch.set_num_threads(1)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    source_hash = sha256(source)
    state = fixture()
    for unit in state["units"]:
        unit.update(monster_id=6, count=1, hp_total=25, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1, has_moved=False, has_attacked=False)
    state["valid_actions"] = [dict(type="SKIP"), dict(type="MOVE", target_cell=24),
                              dict(type="MOVE", target_cell=26)]
    move_feature = state["action_features"][1]
    state["action_features"] = [state["action_features"][0],
        dict(move_feature, target_cell=24, move_cell=24),
        dict(move_feature, target_cell=26, move_cell=26)]
    for cell in state["board_cells"]:
        if cell["index"] == 23:
            cell["occupant_uid"] = -1
        cell["enemy_threat_count"] = int(cell["index"] == 26)
    defender = copy.deepcopy(state)
    defender["perspective_side"] = "defender"
    defender["units"][0]["side"], defender["units"][1]["side"] = "defender", "attacker"
    dummy = copy.deepcopy(state)
    dummy["units"][1].update(has_moved=True, has_attacked=False)
    peasant = copy.deepcopy(state)
    peasant["units"][0]["monster_id"] = 1
    hero = copy.deepcopy(state)
    hero["heroes"] = {"attacker": {"attack": 1}}
    special = copy.deepcopy(state)
    special["units"][0]["is_flying"] = True
    contact = fixture()
    for unit in contact["units"]:
        unit.update(monster_id=6, count=1, hp_total=6, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1)
    contact["valid_actions"][2]["move_cell"] = -1
    contact["action_features"][2]["move_cell"] = -1
    states = [state, defender, dummy, peasant, hero, special, contact]
    obs = torch.as_tensor(np.stack([encode_observation(s) for s in states]))
    masks = np.stack([action_masks(s) for s in states])
    model = BattleBatchMaskablePPO.load(source, device="cpu", gamma=1., gae_lambda=1.)
    assert model.gamma == model.rollout_buffer.gamma == 1.
    assert model.gae_lambda == model.rollout_buffer.gae_lambda == 1.

    def probabilities():
        with torch.no_grad():
            return model.policy.get_distribution(obs, action_masks=masks).distribution.probs.clone()

    before = probabilities()
    migrate_contact_value_policy(model, "approach_rank_v1")
    assert torch.equal(before, probabilities()), "Zero migration changed probabilities"
    network = model.policy.mlp_extractor
    eligible, sides, _, _, features = network.approach_features(obs)
    assert eligible.tolist() == [True, True, False, False, False, False, False]
    assert sides[:2].tolist() == [0, 1]
    # Check known open-board routes and the move destination channel.
    assert features[0, 1, 0] == (hex_distance(22, 30) - hex_distance(24, 30)) / 4.
    assert features[0, 2, 0] == (hex_distance(22, 30) - hex_distance(26, 30)) / 4.
    assert features[0, 1, 2] == 0 and features[0, 2, 2] == 1
    blocked = copy.deepcopy(state)
    for cell in blocked["board_cells"]:
        cell["blocked"] = cell["index"] == 25
    blocked_features = network.approach_features(torch.as_tensor(encode_observation(blocked))[None])[4]
    assert not torch.equal(features[:1, :, :2], blocked_features[:, :, :2]), "Routes ignored obstacles"

    frozen_warm = freeze_inherited_contact_weights(model)
    assert not network.approach_alignment.requires_grad and not network.approach_weights.requires_grad
    assert torch.equal(before, probabilities())
    with torch.no_grad():
        network.approach_alignment.fill_(1.)
    frozen = freeze_inherited_contact_weights(model, approach=True)
    assert len([p for p in model.policy.parameters() if p.requires_grad]) == 4
    assert sum(p.numel() for p in model.policy.parameters() if p.requires_grad) == 10
    initialized = probabilities()
    assert torch.allclose(initialized[:2, 0], torch.full((2,), .5), atol=1e-6)
    assert torch.equal(initialized[2:], before[2:]), "Approach initialization escaped its scope"
    distribution = model.policy.get_distribution(obs[:1], action_masks=masks[:1]).distribution
    optimizer = torch.optim.Adam([p for p in model.policy.parameters() if p.requires_grad], lr=.05)
    loss = -distribution.log_prob(torch.tensor([2])).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert network.approach_alignment.grad[0] != 0 and network.approach_alignment.grad[1] == 0
    assert (network.approach_weights.grad[0] != 0).any() and (network.approach_weights.grad[1] == 0).all()
    optimizer.step()
    after = probabilities()
    assert not torch.equal(after[0], initialized[0]), "Approach weights did not learn"
    assert torch.equal(after[1:], initialized[1:]), "Side or non-approach probabilities changed"
    parameters = dict(model.policy.named_parameters())
    assert all(torch.equal(value, parameters[name]) for name, value in frozen.items())
    assert all(torch.equal(value, parameters[name]) for name, value in frozen_warm.items()
               if not name.startswith("mlp_extractor.approach_"))
    assert torch.isfinite(after).all() and (after[~torch.as_tensor(masks)] == 0).all()
    assert (after[torch.as_tensor(masks)] > 0).all(), "A legal action was removed"
    empty_logits, empty_values = network(torch.zeros_like(obs[:1]))
    assert torch.isfinite(empty_logits).all() and torch.isfinite(empty_values).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "approach.zip"
        model.save(checkpoint)
        model = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        freeze_inherited_contact_weights(model, approach=True)
        assert torch.equal(after, probabilities())
        assert model.gae_lambda == model.rollout_buffer.gae_lambda == 1.
    assert sha256(source) == source_hash
    print("PASS: zero migration, geometry/obstacles, scoped side gradients, warm/PPO freezing, exploration/full mask, GAE, reload, source hash")


if __name__ == "__main__":
    main()
