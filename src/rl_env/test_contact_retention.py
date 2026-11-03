"""Check migration, optimizer freezing, and a saved contact-only checkpoint."""
from pathlib import Path
import tempfile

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
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    state = fixture()
    for unit in state["units"]:
        unit.update(monster_id=6, count=1, hp_total=6, hp_per_unit=25,
                    speed=4, attack=7, defense=9, retaliation_allowed=True,
                    is_wide=False, tail_cell=-1)
    state["valid_actions"][2]["move_cell"] = -1
    state["action_features"][2]["move_cell"] = -1
    obs = torch.as_tensor(encode_observation(state)[None])
    mask = action_masks(state)

    def probabilities():
        with torch.no_grad():
            return model.policy.get_distribution(obs, action_masks=mask).distribution.probs.clone()

    before = probabilities()
    migrate_contact_value_policy(model)
    assert torch.equal(before, probabilities()), "Zero-weight migration changed inherited predictions"
    assert model.policy.mlp_extractor.contact_advantage(obs).item() > 0
    frozen = freeze_inherited_contact_weights(model)
    assert [n for n, p in model.policy.named_parameters() if p.requires_grad] == ["mlp_extractor.contact_gain"]
    model.policy.optimizer.zero_grad()
    distribution = model.policy.get_distribution(obs, action_masks=mask).distribution
    (-distribution.log_prob(torch.zeros(1, dtype=torch.long)).mean()).backward()
    model.policy.optimizer.step()
    assert model.policy.mlp_extractor.contact_gain.item() > 0
    assert all(torch.equal(value, dict(model.policy.named_parameters())[name]) for name, value in frozen.items())
    after = probabilities()
    assert after[0, 0] > before[0, 0] and (after[0, ~mask] == 0).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "contact.zip"
        model.save(checkpoint)
        model = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        freeze_inherited_contact_weights(model)
        assert torch.equal(after, probabilities())
        assert all(torch.equal(value, dict(model.policy.named_parameters())[name]) for name, value in frozen.items())
    state["units"][0]["monster_id"] = 1
    assert model.policy.mlp_extractor.contact_advantage(torch.as_tensor(encode_observation(state)[None])).item() == 0
    state["units"][0]["monster_id"] = 6
    enemy = next(unit for unit in state["units"] if unit["uid"] != state["current_unit_uid"])
    enemy.update(has_moved=True, has_attacked=False)
    obs = torch.as_tensor(encode_observation(state)[None])
    with torch.no_grad():
        model.policy.mlp_extractor.contact_gain.fill_(300.)
    assert model.policy.mlp_extractor.contact_advantage(obs).item() > 0, "Archived v1 semantics changed"
    legacy_weights = {name: value.detach().clone() for name, value in model.policy.state_dict().items()}
    migrate_contact_value_policy(model, "contact_value_v2")
    assert all(torch.equal(value, model.policy.state_dict()[name]) for name, value in legacy_weights.items())
    assert model.policy.mlp_extractor.contact_advantage(obs).item() == 0
    baseline = BattleBatchMaskablePPO.load(source, device="cpu")
    with torch.no_grad():
        baseline_probs = baseline.policy.get_distribution(obs, action_masks=mask).distribution.probs
    assert torch.equal(probabilities(), baseline_probs), "Dummy flags failed to preserve inherited behavior"
    for moved, attacked in ((False, False), (True, True)):
        enemy.update(has_moved=moved, has_attacked=attacked)
        obs = torch.as_tensor(encode_observation(state)[None])
        assert model.policy.mlp_extractor.contact_advantage(obs).item() > 0
        assert (probabilities()[0, ~mask] == 0).all()
    expected = probabilities()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "contact_v2.zip"
        model.save(checkpoint)
        model = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        freeze_inherited_contact_weights(model)
        assert torch.equal(expected, probabilities())
    assert sha256(source) == source_hash
    print("PASS: migration, frozen optimizer, dummy flag retention, legacy semantics, full mask, and reload")


if __name__ == "__main__":
    main()
