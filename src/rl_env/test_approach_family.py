"""Check zero-migration, learned family mass, contact isolation, and reload."""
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
    dummy = copy.deepcopy(state)
    dummy["units"][1].update(has_moved=True, has_attacked=False)
    peasant = copy.deepcopy(state)
    peasant["units"][0]["monster_id"] = 1
    contact = fixture()
    for unit in contact["units"]:
        unit.update(monster_id=6, count=1, hp_total=6, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1)
    contact["valid_actions"][2]["move_cell"] = -1
    contact["action_features"][2]["move_cell"] = -1
    states = [state, defender, dummy, peasant, contact]
    obs = torch.as_tensor(np.stack([encode_observation(s) for s in states]))
    masks = np.stack([action_masks(s) for s in states])
    model = BattleBatchMaskablePPO.load(source, device="cpu", gamma=1., gae_lambda=1.)
    before = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    migrate_contact_value_policy(model, "approach_family_v1")
    after_migration = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    assert torch.allclose(before, after_migration, atol=1e-7, rtol=1e-7), "Zero family head changed policy"

    network = model.policy.mlp_extractor
    eligible, sides, _, _, _ = network.approach_features(obs)
    assert eligible.tolist() == [True, True, True, False, False], eligible.tolist()
    assert sides.tolist()[:2] == [0, 1]
    frozen = freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True)
    family_values = approach_parameter_values(network, ("approach_family_attacker", "approach_family_defender"))
    assert set(family_values) == {"approach_family_attacker", "approach_family_defender"}
    assert all(set(values) == {"weight", "bias"} for values in family_values.values())
    assert all(np.count_nonzero(values["weight"]) == 0 and np.count_nonzero(values["bias"]) == 0
               for values in family_values.values())
    trainable = {name for name, parameter in model.policy.named_parameters() if parameter.requires_grad}
    assert trainable == {
        "mlp_extractor.approach_family_attacker.weight", "mlp_extractor.approach_family_attacker.bias",
        "mlp_extractor.approach_family_defender.weight", "mlp_extractor.approach_family_defender.bias"}
    assert sum(p.numel() for p in model.policy.parameters() if p.requires_grad) == 132

    selected_move = model.policy.get_distribution(obs[:1], action_masks=masks[:1]).distribution
    before_move_mass = selected_move.probs[0, 1:].sum().item()
    optimizer = torch.optim.Adam([p for p in model.policy.parameters() if p.requires_grad], lr=.05)
    for _ in range(80):
        distribution = model.policy.get_distribution(obs[:1], action_masks=masks[:1]).distribution
        loss = -distribution.log_prob(torch.tensor([1])).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert network.approach_family_attacker.weight.grad.abs().sum() > 0
        assert network.approach_family_defender.weight.grad is None or network.approach_family_defender.weight.grad.abs().sum() == 0
        optimizer.step()

    after = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    assert after[0, 1:].sum().item() > before_move_mass
    assert torch.equal(after[1], after_migration[1]), "Attacker update changed defender head"
    assert torch.equal(after[3:], after_migration[3:]), "Family learning escaped its narrow policy scope"
    parameters = dict(model.policy.named_parameters())
    assert all(torch.equal(value, parameters[name]) for name, value in frozen.items())
    mask_tensor = torch.as_tensor(masks)
    assert torch.isfinite(after).all() and (after[~mask_tensor] == 0).all()
    assert (after[mask_tensor] > 0).all(), "A legal action was removed"
    empty_logits, empty_values = network(torch.zeros_like(obs[:1]))
    assert torch.isfinite(empty_logits).all() and torch.isfinite(empty_values).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "approach_family.zip"
        model.save(checkpoint)
        model = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True)
        reloaded = model.policy.get_distribution(obs, action_masks=masks).distribution.probs
        assert torch.equal(after, reloaded), "Reload changed the learned family distribution"
    assert sha256(source) == source_hash
    print("PASS: exact zero migration, side-scoped family gradients, contact/dummy/peasant retention, full legal mask, finite empty input, reload, source hash")


if __name__ == "__main__":
    main()
