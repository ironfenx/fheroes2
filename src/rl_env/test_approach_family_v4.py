"""Check context can change relative MOVE ranks without changing the foundation."""
import copy
from pathlib import Path
import tempfile

import numpy as np
import torch

from candidate_policy import migrate_contact_value_policy
from test_vt2_encode import fixture
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from train_stage1 import freeze_inherited_contact_weights
from vt2_observation import encode_observation, action_masks


def main():
    torch.set_num_threads(1)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    source_hash = sha256(source)
    assert source_hash == "5a425a16f74d888f29b3f8c4dc0c940decb10e46b4614828b33e30c0564ac525"
    state = fixture()
    for unit in state["units"]:
        unit.update(monster_id=6, count=1, hp_total=25, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1, has_moved=False, has_attacked=False)
    state["valid_actions"] = [dict(type="SKIP"), dict(type="MOVE", target_cell=24),
                               dict(type="MOVE", target_cell=26)]
    feature = state["action_features"][1]
    state["action_features"] = [state["action_features"][0],
        dict(feature, target_cell=24, move_cell=24), dict(feature, target_cell=26, move_cell=26)]
    for cell in state["board_cells"]:
        if cell["index"] == 23:
            cell["occupant_uid"] = -1
        cell["enemy_threat_count"] = int(cell["index"] == 26)
    large = copy.deepcopy(state)
    for unit in large["units"]:
        unit.update(count=48, hp_total=1200, strength=1200)
    defender = copy.deepcopy(state)
    defender["perspective_side"] = "defender"
    defender["units"][0]["side"], defender["units"][1]["side"] = "defender", "attacker"
    contact = fixture()
    for unit in contact["units"]:
        unit.update(monster_id=6, count=1, hp_total=6, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1)
    contact["valid_actions"][2]["move_cell"] = -1
    contact["action_features"][2]["move_cell"] = -1
    states = [state, large, defender, contact, fixture()]
    obs = torch.as_tensor(np.stack([encode_observation(s) for s in states]))
    masks = np.stack([action_masks(s) for s in states])
    model = BattleBatchMaskablePPO.load(source, device="cpu", gamma=1., gae_lambda=1.)
    before = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    migrate_contact_value_policy(model, "approach_family_v4")
    network = model.policy.mlp_extractor
    migrated = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    assert torch.allclose(before, migrated, atol=1e-7, rtol=1e-7)
    freeze_inherited_contact_weights(model)
    assert {name for name, p in model.policy.named_parameters() if p.requires_grad} == {
        "mlp_extractor.contact_gain", "mlp_extractor.contact_alignment"}
    # Represent the calibrated boundary; actual calibration is engine-tested in the run.
    with torch.no_grad():
        network.contact_gain.fill_(1.)
        network.contact_alignment.fill_(1.)
    frozen = freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True)
    assert sum(p.numel() for p in model.policy.parameters() if p.requires_grad) == 330
    assert network.approach_move_weights.shape == (2, 99)
    eligible, sides, _, _, geometry = network.approach_features(obs)
    assert eligible.tolist() == [True, True, True, False, False]
    assert sides.tolist() == [0, 0, 1, 0, 0]
    assert torch.equal(geometry[0], geometry[1])
    with torch.no_grad():
        latent = network.context_net(network.features(obs)[0])
        baseline_logits = network(obs)[0].clone()
        # The same geometry has different context. Make the threat slope switch sign.
        coordinate = int((latent[0] - latent[1]).abs().argmax())
        difference = float(latent[0, coordinate] - latent[1, coordinate])
        assert abs(difference) > 1e-5
        strength = float((baseline_logits[:2, 2] - baseline_logits[:2, 1]).abs().max()) + 4.
        weight = 2 * strength / difference
        network.approach_move_weights[0, 3 + coordinate * 3 + 2] = weight
        network.approach_move_weights[0, 2] = -weight * latent[:2, coordinate].mean()
        ranked = network(obs)[0]
        assert ranked[0, 2] > ranked[0, 1] and ranked[1, 2] < ranked[1, 1]
        distribution = model.policy.get_distribution(obs, action_masks=masks).distribution.probs
        conditional = distribution[:2, 1:3] / distribution[:2, 1:3].sum(1, keepdim=True)
        assert conditional[0, 1] > .95 and conditional[1, 1] < .05
        # v3's concatenated context contributes the same offset to both destinations.
        old_inputs = torch.cat((latent[:, None, :].expand(-1, geometry.shape[1], -1), geometry), 2)
        assert torch.equal(old_inputs[0, 2] - old_inputs[0, 1], old_inputs[1, 2] - old_inputs[1, 1])
        assert torch.equal(ranked[2:], baseline_logits[2:])
        network.approach_move_weights.zero_()
    calibrated = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    for _ in range(10):
        distribution = model.policy.get_distribution(obs[:1], action_masks=masks[:1]).distribution
        loss = -distribution.log_prob(torch.tensor([2])).mean()
        model.policy.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert network.approach_move_weights.grad[0, 3:].abs().sum() > 0
        assert (network.approach_move_weights.grad[1] == 0).all()
        assert network.approach_family_attacker.weight.grad.abs().sum() > 0
        assert network.approach_family_defender.weight.grad is None
        model.policy.optimizer.step()
    after = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    assert not torch.equal(after[0], calibrated[0])
    assert torch.equal(after[2:], calibrated[2:])
    parameters = dict(model.policy.named_parameters())
    assert all(torch.equal(value, parameters[name]) for name, value in frozen.items())
    mask_tensor = torch.as_tensor(masks)
    assert torch.isfinite(after).all() and (after[~mask_tensor] == 0).all()
    assert (after[mask_tensor] > 0).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "approach_family_v4.zip"
        model.save(checkpoint)
        reloaded = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        freeze_inherited_contact_weights(reloaded, approach_family=True, freeze_alignment=True)
        assert torch.equal(after, reloaded.policy.get_distribution(obs, action_masks=masks).distribution.probs)
    assert sha256(source) == source_hash
    print("PASS: family-v4 context changes relative MOVE ranks and probabilities; 330 scoped scalars, frozen contact/foundation, full mask, reload, original hash")


if __name__ == "__main__":
    main()
