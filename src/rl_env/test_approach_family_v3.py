"""Check context-conditioned MOVE placement migration and gradients."""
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
    state = fixture()
    for unit in state["units"]:
        unit.update(monster_id=6, count=1, hp_total=25, hp_per_unit=25, speed=4,
                    attack=7, defense=9, retaliation_allowed=True, is_wide=False,
                    tail_cell=-1, has_moved=False, has_attacked=False)
    state["valid_actions"] = [dict(type="SKIP"), dict(type="MOVE", target_cell=24),
                               dict(type="MOVE", target_cell=26)]
    feature = state["action_features"][1]
    state["action_features"] = [state["action_features"][0],
        dict(feature, target_cell=24, move_cell=24), dict(feature, target_cell=26, move_cell=26)]
    for cell in state["board_cells"]:
        if cell["index"] == 23:
            cell["occupant_uid"] = -1
        cell["enemy_threat_count"] = int(cell["index"] == 26)
    defender = copy.deepcopy(state)
    defender["perspective_side"] = "defender"
    defender["units"][0]["side"], defender["units"][1]["side"] = "defender", "attacker"
    obs = torch.as_tensor(np.stack([encode_observation(state), encode_observation(defender)]))
    masks = np.stack([action_masks(state), action_masks(defender)])
    model = BattleBatchMaskablePPO.load(source, device="cpu", gamma=1., gae_lambda=1.)
    before = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    migrate_contact_value_policy(model, "approach_family_v3")
    network = model.policy.mlp_extractor
    migrated = model.policy.get_distribution(obs, action_masks=masks).distribution.probs.detach().clone()
    assert torch.allclose(before, migrated, atol=1e-7, rtol=1e-7)
    freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True)
    assert sum(p.numel() for p in model.policy.parameters() if p.requires_grad) == 202
    distribution = model.policy.get_distribution(obs[:1], action_masks=masks[:1]).distribution
    loss = -distribution.log_prob(torch.tensor([2])).mean()
    model.policy.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert network.approach_move_weights.grad.abs().sum() > 0
    assert network.approach_family_attacker.weight.grad.abs().sum() > 0
    assert network.approach_family_defender.weight.grad is None
    assert network.approach_move_weights.shape == (2, 35)
    assert torch.isfinite(network(obs)[0]).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "approach_family_v3.zip"
        model.save(checkpoint)
        reloaded = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        assert torch.allclose(migrated, reloaded.policy.get_distribution(obs, action_masks=masks).distribution.probs,
                              atol=1e-7, rtol=1e-7)
    assert sha256(source) == source_hash
    print("PASS: family-v3 context-conditioned MOVE gradients, migration, mask, reload, source hash")


if __name__ == "__main__":
    main()
