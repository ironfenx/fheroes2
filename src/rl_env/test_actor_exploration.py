"""A real archived contact state checks exploration and checkpoint inheritance."""
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from train_stage1 import soften_actor
from train_curriculum import RL_DIR, sha256, BattleBatchMaskablePPO
from vt2_observation import encode_observation, action_masks


def main():
    torch.set_num_threads(1)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    original_hash = sha256(source)
    trace = json.loads((RL_DIR / "runs/stage0_20261008_1707/defender_model_traces.json").read_text(encoding="utf-8"))[0]
    state = trace["initial_state"].copy()
    transition = next(t for t in trace["transitions"] if any(a["type"] == "ATTACK" for a in t["candidates"]))
    state.update(units=transition["units"], turn_order=transition["turn_order"], current_unit_uid=transition["current_uid"],
                 valid_actions=transition["candidates"], action_features=transition["features"])
    obs, mask = encode_observation(state), action_masks(state)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    tensor, _ = model.policy.obs_to_tensor(obs)

    def probabilities():
        with torch.no_grad():
            return model.policy.get_distribution(tensor, action_masks=mask).distribution.probs.detach().cpu().numpy()

    before = probabilities()
    parameters = {name: value.clone() for name, value in model.policy.named_parameters()}
    soften_actor(model, .1)
    after = probabilities()
    assert np.array_equal(np.argsort(before[0, mask]), np.argsort(after[0, mask]))
    assert after[0, 0] > before[0, 0] * 1000 and after[0, 0] > .001
    assert np.all(after[0, ~mask] == 0) and np.isclose(after.sum(), 1)
    for name, value in model.policy.named_parameters():
        if name.startswith("mlp_extractor.scorer.4."):
            assert torch.allclose(value, parameters[name] * .1)
            assert value not in model.policy.optimizer.state
        else:
            assert torch.equal(value, parameters[name])
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "softened.zip"
        model.save(checkpoint)
        reloaded = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
        with torch.no_grad():
            loaded = reloaded.policy.get_distribution(tensor, action_masks=mask).distribution.probs.cpu().numpy()
        assert np.array_equal(loaded, after)
    assert sha256(source) == original_hash
    print(f"PASS: identical ranking/full mask, SKIP {before[0, 0]:.3g} -> {after[0, 0]:.3g}, source unchanged and checkpoint reloaded")


if __name__ == "__main__":
    main()
