"""Check exploration, placement inheritance, PPO gradients and archive loading."""
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from candidate_policy import migrate_relative_invariant_side_policy
from train_curriculum import RL_DIR, sha256, BattleBatchMaskablePPO
from vt2_observation import (ACTION_OFFSET, ACTION_FEATURES, GLOBAL_OFFSET,
                            encode_observation, action_masks)


def main():
    torch.set_num_threads(1)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    source_hash = sha256(source)
    trace = json.loads((RL_DIR / "runs/stage0_20261008_1707/defender_model_traces.json").read_text(encoding="utf-8"))[0]
    state = trace["initial_state"].copy()
    transition = next(t for t in trace["transitions"] if any(a["type"] == "ATTACK" for a in t["candidates"]))
    state.update(units=transition["units"], turn_order=transition["turn_order"], current_unit_uid=transition["current_uid"],
                 valid_actions=transition["candidates"], action_features=transition["features"])
    obs, mask = encode_observation(state), action_masks(state)
    tensor = torch.as_tensor(np.stack((obs, obs)))
    tensor[0, GLOBAL_OFFSET + 2] = 1.
    tensor[1, GLOBAL_OFFSET + 2] = 0.
    masks = np.stack((mask, mask))
    reference = BattleBatchMaskablePPO.load(source, device="cpu")
    migrate_relative_invariant_side_policy(reference, "side_relative_v2")
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    migrate_relative_invariant_side_policy(model, "side_relative_family_v1")
    actions = tensor[:, ACTION_OFFSET:].reshape(2, -1, ACTION_FEATURES)
    families = [actions[:, :, kind] > 0 for kind in (1, 2, 3)]
    available = sum(bool(family[0].any()) for family in families)

    def probabilities(policy, data=tensor, valid=masks):
        with torch.no_grad():
            return policy.get_distribution(data, action_masks=valid).distribution.probs.clone()

    inherited = probabilities(reference.policy)
    before = probabilities(model.policy)
    assert np.all(before.numpy()[~masks] == 0) and torch.allclose(before.sum(1), torch.ones(2))
    for members in families:
        if not members.any():
            continue
        mass = (before * members).sum(1)
        old_mass = (inherited * members).sum(1)
        assert torch.allclose(mass, torch.full((2,), 1 / available), atol=1e-6)
        assert torch.allclose(before * members / mass[:, None], inherited * members / old_mass[:, None], atol=1e-6)
    # Adding an equivalent placement must not increase its family's mass.
    duplicate = tensor.clone()
    copied = int(torch.where(families[2][0])[0][0])
    added = int(np.flatnonzero(~mask)[0])
    duplicate[:, ACTION_OFFSET + added * ACTION_FEATURES:ACTION_OFFSET + (added + 1) * ACTION_FEATURES] = actions[:, copied]
    duplicate_masks = masks.copy()
    duplicate_masks[:, added] = True
    after_duplicate = probabilities(model.policy, duplicate, duplicate_masks)
    duplicate_actions = duplicate[:, ACTION_OFFSET:].reshape(2, -1, ACTION_FEATURES)
    assert torch.allclose((after_duplicate * (duplicate_actions[:, :, 3] > 0)).sum(1),
                          (before * families[2]).sum(1), atol=1e-6)
    # SKIP gets a useful PPO gradient in both perspectives without action labels.
    skip = int(torch.where(families[0][0])[0][0])
    model.policy.optimizer.zero_grad(set_to_none=True)
    _, logprob, entropy = model.policy.evaluate_actions(tensor, torch.tensor([skip, skip]), action_masks=masks)
    (-logprob.mean()).backward()
    for name in ("family_attacker", "family_defender"):
        gradient = getattr(model.policy.mlp_extractor, name).weight.grad
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert torch.isfinite(entropy).all()
    model.policy.optimizer.step()
    updated = probabilities(model.policy)
    assert (updated[:, skip] > before[:, skip]).all()
    assert torch.isfinite(model.policy.mlp_extractor(torch.zeros_like(tensor))[0]).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "family.zip"
        model.save(checkpoint)
        restored = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        assert torch.equal(probabilities(restored.policy), updated)
    assert sha256(source) == source_hash
    print("PASS: available families explore equally, placement probabilities inherited, duplicate candidates do not bias type mass, both heads learn, full mask/source preserved and archive reloads")


if __name__ == "__main__":
    main()
