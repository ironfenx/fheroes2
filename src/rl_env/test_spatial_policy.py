"""Compatibility, real gradients and save/resume checks for opt-in spatial policy."""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from spatial_candidate_policy import SPATIAL_PREFIXES, SpatialLargeCandidatePolicy
from vt2_observation import GLOBAL_OFFSET, ACTION_OFFSET

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runs/bc_fixed_20261030_v7/large_1200.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path,
                        default=ROOT / "runs/large_policy_pipeline_20261029_v1/benchmark/observations.npz")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sample = np.load(args.observations)
    key = "observations" if "observations" in sample else "obs"
    obs = torch.from_numpy(np.asarray(sample[key][:64], dtype=np.float32))
    masks = obs[:, ACTION_OFFSET:].reshape(-1, 256, 16)[..., 0].numpy() > 0
    spec = importlib.util.spec_from_file_location("baseline_network", ROOT / "backups/large_candidate_policy_BASELINE_20261102.py")
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    model = build_large_model(SOURCE, 1e-5)
    net = model.policy.mlp_extractor
    old = baseline.LargeCandidateNetworks()
    old.load_state_dict(net.state_dict(), strict=True)
    spatial = build_large_model(SOURCE, 1e-5, spatial=True)
    for key, value in model.policy.state_dict().items():
        assert torch.equal(value, spatial.policy.state_dict()[key]), key
    with torch.no_grad():
        logits, values = net(obs)
        old_logits, old_values = old(obs)
        assert torch.equal(logits, old_logits) and torch.equal(values, old_values)
        s_logits, s_values = spatial.policy.mlp_extractor(obs)
        assert torch.equal(logits, s_logits) and torch.equal(values, s_values)
        assert torch.equal(model.policy.predict_values(obs), spatial.policy.predict_values(obs))
        assert np.array_equal(model.predict(obs.numpy(), action_masks=masks, deterministic=True)[0],
                              spatial.predict(obs.numpy(), action_masks=masks, deterministic=True)[0])
    # A second load must not inherit another model's opt-in architecture.
    again = build_large_model(SOURCE, 1e-5)
    assert set(again.policy.state_dict()) == set(model.policy.state_dict())
    assert sum(p.numel() for p in model.policy.parameters()) == 7_616_290
    del again
    # Missing original weights must fail, even though new branch keys may be missing.
    from stable_baselines3.common.save_util import load_from_zip_file, save_to_zip_file
    with tempfile.TemporaryDirectory() as temporary:
        bad = Path(temporary) / "broken.zip"
        data, params, variables = load_from_zip_file(SOURCE, device="cpu")
        params["policy"].pop("mlp_extractor.unit_encoder.0.weight")
        save_to_zip_file(bad, data=data, params=params, pytorch_variables=variables)
        try:
            build_large_model(bad, spatial=True)
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete original layer must not silently migrate")
    sn = spatial.policy.mlp_extractor
    # Geometry is paired with identities: exchanging two distinct units'
    # positions changes the branch. Dead/padded rows cannot contribute.
    crafted = obs[:1].clone()
    u = crafted[:, :GLOBAL_OFFSET].reshape(1, 40, 96)
    u.zero_()
    u[:, :3, :2] = 1
    u[:, :2, 2] = 1
    u[:, 2, 2] = -1
    u[:, 0, 3] = 1
    u[:, 0, 4], u[:, 1, 4], u[:, 2, 4] = .1, .5, .9
    u[:, 0, 10], u[:, 1, 10], u[:, 2, 10] = 13/99, 61/99, 89/99
    swapped = crafted.clone()
    su = swapped[:, :GLOBAL_OFFSET].reshape(1, 40, 96)
    su[:, [0, 1], 10] = su[:, [1, 0], 10]
    with torch.no_grad():
        encoded = sn._encode_spatial(crafted)
        assert not torch.equal(encoded, sn._encode_spatial(swapped))
        old_context_difference = float((net.features(crafted)[0] - net.features(swapped)[0]).norm())
        assert old_context_difference > 0
        u[:, 3:, 4:] = torch.rand_like(u[:, 3:, 4:])
        assert torch.equal(encoded, sn._encode_spatial(crafted))
        assert torch.isfinite(sn._encode_spatial(torch.zeros_like(crafted))).all()
    # The zero residual must open after an optimizer step, then all relational
    # modules must receive actual finite gradients (not just have requires_grad).
    spatial.policy.set_training_mode(True)
    for _ in range(3):
        dist = spatial.policy.get_distribution(obs[:16], action_masks=masks[:16])
        targets = torch.from_numpy(np.argmax(masks[:16], axis=1))
        loss = -dist.log_prob(targets).mean() + .01 * spatial.policy.predict_values(obs[:16]).square().mean()
        spatial.policy.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(spatial.policy.parameters(), .5)
        spatial.policy.optimizer.step()
    for prefix in SPATIAL_PREFIXES:
        gradients = [p.grad for name, p in spatial.policy.named_parameters() if name.startswith(prefix)]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients), prefix
        assert sum(float(g.abs().sum()) for g in gradients) > 0, prefix
    with torch.no_grad():
        trained_logits, trained_values = sn(obs[:4])
        permutation = torch.arange(256)
        permutation[:3] = torch.tensor([2, 0, 1])
        permuted = obs[:4].clone()
        permuted[:, ACTION_OFFSET:] = obs[:4, ACTION_OFFSET:].reshape(-1, 256, 16)[:, permutation].reshape(4, -1)
        pl, pv = sn(permuted)
        torch.testing.assert_close(pl, trained_logits[:, permutation], rtol=0, atol=0)
        torch.testing.assert_close(pv, trained_values, rtol=0, atol=0)
    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "spatial.zip"
        spatial.save(checkpoint)
        loaded = build_large_model(checkpoint)
        assert type(loaded.policy) is SpatialLargeCandidatePolicy
        with torch.no_grad():
            ll, lv = loaded.policy.mlp_extractor(obs[:4])
        assert torch.equal(ll, trained_logits) and torch.equal(lv, trained_values)
        for name, tensor in spatial.policy.state_dict().items():
            assert torch.equal(tensor, loaded.policy.state_dict()[name]), name
        assert len(loaded.policy.optimizer.state) == len(spatial.policy.optimizer.state)
        state_path = Path(temporary) / "state.npz"
        np.savez(state_path, obs=obs[:4].numpy(), logits=trained_logits.numpy(), values=trained_values.numpy())
        code = ("import sys,numpy as np,torch; from large_candidate_policy import build_large_model; "
                "torch.set_num_threads(2); d=np.load(sys.argv[2]); m=build_large_model(sys.argv[1]); "
                "l,v=m.policy.mlp_extractor(torch.from_numpy(d['obs'])); "
                "assert np.array_equal(l.detach().numpy(),d['logits']); "
                "assert np.array_equal(v.detach().numpy(),d['values'])")
        subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(checkpoint), str(state_path)],
                       cwd=ROOT, check=True)
    result = dict(status="passed", real_observations=len(obs), original_parameters=7_616_290,
                  spatial_parameters=sum(p.numel() for p in spatial.policy.parameters()),
                  original_keys_shapes_values_exact=True, old_forward_exact=True,
                  zero_residual_logits_values_actions_exact=True, position_identity_sensitive=True,
                  original_trunk_identity_position_swap_l2=old_context_difference,
                  empty_dead_padding_finite=True, gradients_all_spatial_modules=True,
                  permutation_equivariant=True, incomplete_base_rejected=True,
                  save_resume_and_fresh_process_exact=True)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
