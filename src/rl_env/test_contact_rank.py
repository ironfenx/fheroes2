"""Check isolated contact learning, exact retention, legal mask, and reload."""
import copy
from pathlib import Path
import tempfile

import numpy as np
import torch

from candidate_policy import migrate_contact_value_policy
from contact_duel import swordsman_action_values
from contact_pretrain import contact_soft_value_loss
from test_vt2_encode import fixture
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from train_stage1 import freeze_inherited_contact_weights
from vt2_observation import encode_observation, action_masks


def main():
    torch.set_num_threads(1)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    source_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    values = swordsman_action_values()
    attack_hp = np.argwhere(values[0, 1:26, 1:26] > values[1, 1:26, 1:26] + .1)[0] + 1
    states = []
    for own_hp, enemy_hp in ((6, 6), tuple(attack_hp), (25, 25)):
        state = fixture()
        for unit, hp in zip(state["units"], (own_hp, enemy_hp)):
            unit.update(monster_id=6, count=1, hp_total=int(hp), hp_per_unit=25,
                        speed=4, attack=7, defense=9, retaliation_allowed=True,
                        is_wide=False, tail_cell=-1)
        state["valid_actions"][2]["move_cell"] = -1
        state["action_features"][2]["move_cell"] = -1
        states.append(state)
    dummy = copy.deepcopy(states[0])
    dummy["units"][1].update(has_moved=True, has_attacked=False)
    noncontact = copy.deepcopy(states[0])
    noncontact["valid_actions"][2]["move_cell"] = 29
    noncontact["action_features"][2]["move_cell"] = 29
    peasant = copy.deepcopy(states[0])
    peasant["units"][0]["monster_id"] = 1
    states += [dummy, noncontact, peasant]
    obs = torch.as_tensor(np.stack([encode_observation(s) for s in states]))
    masks = np.stack([action_masks(s) for s in states])

    def probabilities():
        with torch.no_grad():
            return model.policy.get_distribution(obs, action_masks=masks).distribution.probs.clone()

    before = probabilities()
    migrate_contact_value_policy(model, "contact_rank_v1")
    assert torch.equal(before, probabilities()), "Zero migration changed predictions"
    frozen = freeze_inherited_contact_weights(model)
    assert {n for n, p in model.policy.named_parameters() if p.requires_grad} == {
        "mlp_extractor.contact_gain", "mlp_extractor.contact_alignment"}
    advantage = model.policy.mlp_extractor.contact_advantage(obs)
    assert advantage[0] > 0 and advantage[1] < 0 and (advantage[2:] == 0).all()
    optimizer = torch.optim.Adam([p for p in model.policy.parameters() if p.requires_grad], lr=.05)
    skip_mask = torch.zeros((2, masks.shape[1]), dtype=torch.bool)
    attack_mask = skip_mask.clone()
    skip_mask[:, 0], attack_mask[:, 2] = True, True
    hp = [(6, 6), tuple(attack_hp)]
    attack_values = torch.tensor([values[0, a, b] for a, b in hp], dtype=torch.float32)
    skip_values = torch.tensor([values[1, a, b] for a, b in hp], dtype=torch.float32)
    for _ in range(400):
        logits = model.policy.get_distribution(obs[:2], action_masks=masks[:2]).distribution.logits
        loss = contact_soft_value_loss(logits, skip_mask, attack_mask,
                                       skip_values, attack_values, candidate_mode=True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    after = probabilities()
    assert after[:2].argmax(1).tolist() == [0, 2], "Did not learn both contact choices"
    assert torch.equal(before[2:], after[2:]), "Changed ties, dummy, noncontact, or peasants"
    assert all(torch.equal(v, dict(model.policy.named_parameters())[n]) for n, v in frozen.items())
    assert torch.isfinite(after).all() and (after[~torch.as_tensor(masks)] == 0).all()
    empty_logits, empty_values = model.policy.mlp_extractor(torch.zeros_like(obs[:1]))
    assert torch.isfinite(empty_logits).all() and torch.isfinite(empty_values).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "contact_rank.zip"
        model.save(checkpoint)
        model = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        freeze_inherited_contact_weights(model)
        assert torch.equal(after, probabilities()), "Reload changed predictions"
    assert sha256(source) == source_hash
    print("PASS: zero migration, two-choice learning, exact tie/dummy/noncontact retention, frozen weights, full mask, finite empty input, reload, source hash")


if __name__ == "__main__":
    main()
