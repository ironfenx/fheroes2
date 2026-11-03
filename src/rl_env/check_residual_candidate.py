"""Exact migration, activation and genuine archived-batch PPO checks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.logger import configure

from analyze_contact_choices import phase_of
from audit_ppo_update import probabilities
from residual_candidate_policy import migrate_residual_policy
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from vt2_observation import ACTION_OFFSET


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    source = Path('ppo_fheroes2_baseline_v002.zip')
    source_hash = sha256(source)
    torch.set_num_threads(1)
    result = dict(status='running', source_sha256=source_hash, model_files_updated=False,
                  archived_batch_updates_only=True, seeds={})
    saturation = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.]))
    for seed in (141, 142):
        path = Path(f'runs/stage1_20261018_contact_signal_source_v1/seed{seed}/batch.npz')
        batch_hash = sha256(path)
        with np.load(path) as archive:
            data = {k: archive[k].copy() for k in archive.files}
        steps, envs, dim = data['observations'].shape
        obs = data['observations'].reshape(-1, dim)
        masks = data['masks'].reshape(-1, 256)
        actions = data['actions'].reshape(-1).astype(int)
        phases = np.array([phase_of(x)[0] for x in obs])
        original = BattleBatchMaskablePPO.load(source, device='cpu')
        initial = probabilities(original, obs, masks)
        # Measure activations by actual decision phase, not only overall mean.
        with torch.no_grad():
            for start in range(0, len(obs), 64):
                x = torch.as_tensor(obs[start:start + 64])
                context, rows = original.policy.mlp_extractor.features(x)
                latent = original.policy.mlp_extractor.context_net(context)[:, None, :].expand(-1, 256, -1)
                inputs = torch.cat([latent, rows], 2)
                for phase in ('approach', 'reachable_attack', 'adjacent'):
                    phase_mask = torch.as_tensor(phases[start:start + 64] == phase)[:, None]
                    for kind, j in (('MOVE', 2), ('ATTACK', 3)):
                        selected = phase_mask & (rows[:, :, j] > 0)
                        h = inputs[selected]
                        if not len(h):
                            continue
                        for index, layer in enumerate(original.policy.mlp_extractor.scorer):
                            h = layer(h)
                            if isinstance(layer, torch.nn.Tanh):
                                totals = saturation[f'{phase}/{kind}'][str(index)]
                                totals[0] += h.numel()
                                totals[1] += int((h.abs() > .99).sum())
                                totals[2] += float((1 - h.square()).double().sum())
        model = BattleBatchMaskablePPO.load(source, device='cpu')
        old = model.policy
        rng = torch.get_rng_state()
        migrate_residual_policy(model)
        assert torch.equal(rng, torch.get_rng_state())
        new = dict(model.policy.named_parameters())
        for name, p in old.named_parameters():
            assert torch.equal(p, new[name])
            assert same(old.optimizer.state.get(p, {}), model.policy.optimizer.state.get(new[name], {}))
        np.testing.assert_array_equal(initial, probabilities(model, obs, masks))
        with torch.no_grad():
            for start in range(0, len(obs), 64):
                x = torch.as_tensor(obs[start:start + 64])
                torch.testing.assert_close(old.predict_values(x), model.policy.predict_values(x), rtol=0, atol=0)
        checkpoint = args.run_dir / f'seed{seed}_initial.zip'
        model.save(checkpoint)
        restored = BattleBatchMaskablePPO.load(checkpoint, device='cpu')
        assert same(model.policy.optimizer.state_dict(), restored.policy.optimizer.state_dict())
        np.testing.assert_array_equal(initial, probabilities(restored, obs, masks))
        before = {k: v.clone() for k, v in model.policy.state_dict().items()}
        buffer = MaskableRolloutBuffer(steps, model.observation_space, model.action_space, device='cpu',
                                      n_envs=envs, gamma=model.gamma, gae_lambda=model.gae_lambda)
        for name in ('observations', 'actions', 'rewards', 'values', 'returns', 'advantages'):
            setattr(buffer, name, data[name])
        buffer.episode_starts, buffer.action_masks = data['starts'], data['masks']
        buffer.log_probs = np.log(initial[np.arange(len(obs)), actions]).reshape(steps, envs)
        buffer.full, buffer.pos = True, steps
        model.rollout_buffer = buffer
        model._current_progress_remaining = 1.
        model.learning_rate = 1e-4
        model.lr_schedule = lambda _: 1e-4
        model.ent_coef = .005
        model.set_logger(configure(str(args.run_dir / f'logger{seed}'), []))
        model.set_random_seed(seed)
        model.train()
        after = probabilities(model, obs, masks)
        changed = [k for k, v in before.items() if not torch.equal(v, model.policy.state_dict()[k])]
        assert all(torch.isfinite(p).all() for p in model.policy.parameters())
        assert all(name in changed for name in new if name.startswith('mlp_extractor.score_residual.'))
        assert all(any(name.startswith(prefix) for name in changed) for prefix in
                   ('mlp_extractor.context_net.', 'mlp_extractor.scorer.', 'mlp_extractor.critic.', 'value_net.'))
        model.save(args.run_dir / f'seed{seed}_after_check.zip')
        restored = BattleBatchMaskablePPO.load(args.run_dir / f'seed{seed}_after_check.zip', device='cpu')
        np.testing.assert_array_equal(after, probabilities(restored, obs, masks))
        assert same(model.policy.optimizer.state_dict(), restored.policy.optimizer.state_dict())
        result['seeds'][str(seed)] = dict(samples=len(obs), batch_sha256=batch_hash,
            initial_exact=True, adam_exact=True, rng_preserved=True, save_load_exact=True,
            residual_parameters=sum(p.numel() for k, p in new.items() if k.startswith('mlp_extractor.score_residual.')),
            changed_parameters=changed,
            mean_kl_by_phase={phase: float(np.mean(np.sum(initial[phases == phase] * (
                np.log(initial[phases == phase].clip(1e-30)) - np.log(after[phases == phase].clip(1e-30))), 1)))
                for phase in ('approach', 'reachable_attack', 'adjacent')})
        assert sha256(path) == batch_hash
        model.logger.close()
    result['activation'] = {group: {layer: dict(elements=n, saturated99_fraction=count/n,
        mean_derivative=derivative/n) for layer, (n, count, derivative) in layers.items()}
        for group, layers in saturation.items()}
    result.update(status='complete', source_unchanged=sha256(source) == source_hash)
    assert result['source_unchanged']
    write_json(args.run_dir / 'summary.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
