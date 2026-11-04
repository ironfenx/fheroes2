"""Verify the family-anchor migration is exact and PPO gradients are scoped."""
import json

import numpy as np
import torch

from family_anchor_policy import (migrate_family_anchor_policy, freeze_family_anchor_actor,
                                  migrate_family_anchor_placement_policy,
                                  freeze_family_anchor_placement_actor,
                                  migrate_family_anchor_placement_geometry_policy,
                                  freeze_family_anchor_placement_geometry_actor)
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from vt2_observation import ACTION_OFFSET, ACTION_FEATURES, encode_observation, action_masks


def main():
    torch.set_num_threads(1)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    source_hash = sha256(source)
    trace = json.loads((RL_DIR / "runs/stage0_20261008_1707/defender_model_traces.json").read_text(encoding="utf-8"))[0]
    transition = next(row for row in trace["transitions"] if any(a["type"] == "MOVE" for a in row["candidates"]))
    state = trace["initial_state"].copy()
    state.update(units=transition["units"], turn_order=transition["turn_order"],
                 current_unit_uid=transition["current_uid"], valid_actions=transition["candidates"],
                 action_features=transition["features"])
    obs, mask = encode_observation(state), action_masks(state)
    tensor = torch.as_tensor(np.stack((obs, obs)))
    masks = np.stack((mask, mask))
    reference = BattleBatchMaskablePPO.load(source, device="cpu")
    expected = reference.policy.get_distribution(tensor, action_masks=masks).distribution.probs
    selected = next(index for index, action in enumerate(state["valid_actions"]) if action["type"] == "MOVE")
    for migrate, freeze, placement in (
        (migrate_family_anchor_policy, freeze_family_anchor_actor, False),
        (migrate_family_anchor_placement_policy, freeze_family_anchor_placement_actor, True),
        (migrate_family_anchor_placement_geometry_policy,
         freeze_family_anchor_placement_geometry_actor, True),
    ):
        model = BattleBatchMaskablePPO.load(source, device="cpu")
        migrate(model)
        with torch.no_grad():
            before = model.policy.get_distribution(tensor, action_masks=masks).distribution.probs
        assert torch.equal(before, expected), "Migration changed the source action distribution"
        frozen = freeze(model)
        model.policy.optimizer.zero_grad(set_to_none=True)
        _, log_prob, _ = model.policy.evaluate_actions(tensor, torch.tensor([selected, selected]), action_masks=masks)
        (-log_prob.mean()).backward()
        assert model.policy.mlp_extractor.family_head.weight.grad.abs().sum() > 0
        if placement:
            assert model.policy.mlp_extractor.placement_head.weight.grad.abs().sum() > 0
        assert all(parameter.grad is None for name, parameter in model.policy.named_parameters() if name in frozen)
    assert sha256(source) == source_hash
    print("PASS: exact source probabilities, legal mask, scoped PPO family/placement gradients and immutable source")


if __name__ == "__main__":
    main()
