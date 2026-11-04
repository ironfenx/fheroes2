"""Check conditional MOVE placement learning stays scoped and mask-safe."""
import copy
from pathlib import Path
import tempfile

import numpy as np
import torch

from candidate_policy import migrate_contact_value_policy
from test_vt2_encode import fixture
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from train_stage1 import approach_parameter_values, freeze_inherited_contact_weights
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
    contact = fixture()
    for unit in contact["units"]:
        unit.update(monster_id=6, count=1, hp_total=6, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1)
    contact["valid_actions"][2]["move_cell"] = -1
    contact["action_features"][2]["move_cell"] = -1
    states = [state, defender, contact]
    obs = torch.as_tensor(np.stack([encode_observation(s) for s in states]))
    masks = np.stack([action_masks(s) for s in states])
    model = BattleBatchMaskablePPO.load(source, device="cpu", gamma=1., gae_lambda=1.)
    before = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    migrate_contact_value_policy(model, "approach_family_v2")
    after_migration = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    assert torch.allclose(before, after_migration, atol=1e-7, rtol=1e-7)

    network = model.policy.mlp_extractor
    eligible, sides, _, _, features = network.approach_features(obs)
    assert eligible.tolist() == [True, True, False]
    assert sides.tolist() == [0, 1, 0]
    assert features[0, 1, 2] == 0 and features[0, 2, 2] == 1
    frozen = freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True)
    assert set(approach_parameter_values(network, ("approach_family_attacker",
                                                   "approach_family_defender",
                                                   "approach_move_weights"))) == {
        "approach_family_attacker", "approach_family_defender", "approach_move_weights"}
    assert sum(p.numel() for p in model.policy.parameters() if p.requires_grad) == 138

    optimizer = torch.optim.Adam([p for p in model.policy.parameters() if p.requires_grad], lr=.05)
    for _ in range(20):
        distribution = model.policy.get_distribution(obs[:1], action_masks=masks[:1]).distribution
        loss = -distribution.log_prob(torch.tensor([2])).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert network.approach_family_attacker.weight.grad.abs().sum() > 0
        assert network.approach_move_weights.grad.abs().sum() > 0
        assert network.approach_family_defender.weight.grad is None
        optimizer.step()
    after = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    assert not torch.equal(after[0], after_migration[0])
    assert torch.equal(after[1], after_migration[1])
    assert torch.equal(after[2], after_migration[2])
    parameters = dict(model.policy.named_parameters())
    assert all(torch.equal(value, parameters[name]) for name, value in frozen.items())
    mask_tensor = torch.as_tensor(masks)
    assert torch.isfinite(after).all() and (after[~mask_tensor] == 0).all()
    assert (after[mask_tensor] > 0).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "approach_family_v2.zip"
        model.save(checkpoint)
        reloaded = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        freeze_inherited_contact_weights(reloaded, approach_family=True, freeze_alignment=True)
        assert torch.equal(after, reloaded.policy.get_distribution(obs, action_masks=masks).distribution.probs)
    assert sha256(source) == source_hash
    print("PASS: family-v2 conditional placement gradients, side/contact isolation, full mask, reload, source hash")


if __name__ == "__main__":
    main()
