"""Check balanced exploration, placement learning and the frozen boundary."""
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
    original_hash = sha256(source)
    state = fixture()
    for unit in state["units"]:
        unit.update(monster_id=6, count=1, hp_total=25, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1, has_moved=False, has_attacked=False)
    state["valid_actions"] = [dict(type="SKIP")] + [dict(type="MOVE", target_cell=c) for c in (24, 26)]
    feature = state["action_features"][1]
    state["action_features"] = [state["action_features"][0]] + [
        dict(feature, target_cell=c, move_cell=c) for c in (24, 26)]
    for cell in state["board_cells"]:
        if cell["index"] == 23:
            cell["occupant_uid"] = -1
        cell["enemy_threat_count"] = int(cell["index"] == 26)
    defender = copy.deepcopy(state)
    defender["perspective_side"] = "defender"
    defender["units"][0]["side"], defender["units"][1]["side"] = "defender", "attacker"
    defender["valid_actions"].append(dict(type="MOVE", target_cell=25))
    defender["action_features"].append(dict(feature, target_cell=25, move_cell=25))
    dummy = copy.deepcopy(state)
    dummy["units"][1].update(head_cell=32, has_moved=True)
    peasant = copy.deepcopy(state)
    peasant["units"][0]["monster_id"] = 1
    hero = copy.deepcopy(state)
    hero["heroes"] = {"attacker": {"attack": 1}}
    contact = fixture()
    for unit in contact["units"]:
        unit.update(monster_id=6, count=1, hp_total=6, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1)
    contact["valid_actions"][2]["move_cell"] = -1
    contact["action_features"][2]["move_cell"] = -1
    states = [state, defender, dummy, peasant, hero, contact]
    obs = torch.as_tensor(np.stack([encode_observation(s) for s in states]))
    masks = np.stack([action_masks(s) for s in states])
    model = BattleBatchMaskablePPO.load(source, device="cpu", gamma=1., gae_lambda=1.)

    def probabilities():
        with torch.no_grad():
            return model.policy.get_distribution(obs, action_masks=masks).distribution.probs.clone()

    original = probabilities()
    migrate_contact_value_policy(model, "approach_family_v5")
    network = model.policy.mlp_extractor
    assert torch.allclose(original, probabilities(), atol=1e-7, rtol=1e-7)
    freeze_inherited_contact_weights(model)
    assert {n for n, p in model.policy.named_parameters() if p.requires_grad} == {
        "mlp_extractor.contact_gain", "mlp_extractor.contact_alignment"}
    assert network.approach_prior_scale == 1 and not network.approach_prior_scale.requires_grad
    with torch.no_grad():
        network.contact_gain.fill_(1.)
        network.contact_alignment.fill_(1.)
    calibrated = probabilities()
    with torch.no_grad():
        network.approach_prior_scale.zero_()
    frozen = freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True)
    assert sum(p.numel() for p in model.policy.parameters() if p.requires_grad) == 330
    eligible, _, skip, move, _ = network.approach_features(obs)
    assert eligible.tolist() == [True, True, False, False, False, False]
    initialized = probabilities()
    for i, count in enumerate((2, 3)):
        assert torch.allclose(initialized[i, skip[i]], torch.tensor([.5]), atol=1e-7)
        assert torch.allclose(initialized[i, move[i]], torch.full((count,), .5 / count), atol=1e-7)
    assert torch.equal(initialized[2:], calibrated[2:])
    value_before = model.policy.predict_values(obs).detach().clone()
    for _ in range(10):
        distribution = model.policy.get_distribution(obs[:1], action_masks=masks[:1]).distribution
        loss = -distribution.log_prob(torch.tensor([2])).mean()
        model.policy.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert network.approach_move_weights.grad[0, 3:].abs().sum() > 0
        assert (network.approach_move_weights.grad[1] == 0).all()
        assert network.approach_family_attacker.weight.grad.abs().sum() > 0
        assert network.approach_family_defender.weight.grad is None
        assert network.approach_prior_scale.grad is None
        model.policy.optimizer.step()
    learned = probabilities()
    assert learned[0, 2] > initialized[0, 2]
    assert not torch.equal(learned[0, move[0]] / learned[0, move[0]].sum(),
                           initialized[0, move[0]] / initialized[0, move[0]].sum())
    assert torch.equal(learned[1:], initialized[1:])
    assert torch.equal(value_before, model.policy.predict_values(obs))
    assert all(torch.equal(v, dict(model.policy.named_parameters())[n]) for n, v in frozen.items())
    assert torch.isfinite(learned).all() and (learned[~torch.as_tensor(masks)] == 0).all()
    assert (learned[torch.as_tensor(masks)] > 0).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "approach_family_v5.zip"
        model.save(checkpoint)
        loaded = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        freeze_inherited_contact_weights(loaded, approach_family=True, freeze_alignment=True)
        assert loaded.policy.mlp_extractor.approach_prior_scale == 0
        assert torch.equal(learned, loaded.policy.get_distribution(obs, action_masks=masks).distribution.probs)
    assert sha256(source) == original_hash
    print("PASS: v5 zero migration, balanced/uniform approach, 330 learning scalars, side/contact/dummy isolation, frozen prior/foundation/critic, full mask, reload")


if __name__ == "__main__":
    main()
