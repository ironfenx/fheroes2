"""Check isolated state baselines with full-trajectory GAE and real upstream PPO."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.logger import configure

from candidate_policy import migrate_contact_value_policy
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from train_stage1 import configure_placement_phase, freeze_inherited_contact_weights


def main():
    torch.set_num_threads(1)
    scope = json.loads((RL_DIR / 'runs/stage1_20261010_approach_rank_win_mc_v1_training_scope_geometry/scope.json').read_text())
    assert all(72000 <= x['seed'] < 74000 for x in scope['decisions'])
    pool = Path(scope['pool_file'])
    assert sha256(pool) == scope['pool_sha256']
    data = np.load(pool)
    obs, masks = torch.as_tensor(data['observations']), torch.as_tensor(data['masks'], dtype=torch.bool)
    source = RL_DIR / 'ppo_fheroes2_baseline_v002.zip'
    original_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device='cpu', seed=95, learning_rate=.005)
    foundation = {k: p.detach().clone() for k, p in model.policy.named_parameters()}
    plain = BattleBatchMaskablePPO.load(source, device='cpu', seed=95, learning_rate=.005)
    migrate_contact_value_policy(plain, 'approach_family_v7')
    migrate_contact_value_policy(model, 'approach_family_v7', approach_value_residual=True)
    assert not plain.policy.approach_value_residual
    assert model.policy_kwargs['approach_value_residual']
    assert model.policy._get_constructor_parameters()['approach_value_residual']
    assert all(torch.equal(p, dict(model.policy.named_parameters())[k]) for k, p in foundation.items())
    value_names = {f'approach_value_{side}.{field}' for side in ('attacker', 'defender') for field in ('weight', 'bias')}
    value_parameters = {k: p for k, p in model.policy.named_parameters() if k in value_names}
    assert sum(p.numel() for p in value_parameters.values()) == 236
    assert all(p.count_nonzero() == 0 for p in value_parameters.values())
    for item in (model, plain):
        with torch.no_grad():
            item.policy.mlp_extractor.contact_gain.fill_(1)
            item.policy.mlp_extractor.contact_alignment.fill_(1)
            item.policy.mlp_extractor.approach_prior_scale.zero_()
        item.policy.approach_family_decode = True
        item.policy_kwargs['approach_family_decode'] = True
    network = model.policy.mlp_extractor
    eligible, sides, skip, move, _ = network.approach_features(obs)
    selected = torch.cat([(eligible & (sides == s)).nonzero().flatten()[:32] for s in (0, 1)])
    outside = (~eligible).nonzero().flatten()[:64]
    indices = torch.stack((selected, outside), dim=1).flatten()

    def probabilities(item=model):
        with torch.no_grad():
            return item.policy.get_distribution(obs, action_masks=masks).distribution.probs.clone()

    with torch.no_grad():
        initial, base_values = probabilities(), plain.policy.predict_values(obs)
        assert torch.equal(initial, probabilities(plain))
        assert torch.equal(base_values, model.policy.predict_values(obs))
        model.policy.approach_value_attacker.bias.fill_(2)
        model.policy.approach_value_defender.bias.fill_(-3)
        expected = base_values + torch.where(eligible[:, None], torch.where(sides[:, None] == 0, 2., -3.), 0.)
        assert torch.equal(expected, model.policy.predict_values(obs))
        assert torch.equal(initial, probabilities())
        actions, values, logs = model.policy.forward(obs, deterministic=True, action_masks=masks)
        evaluated, evaluated_logs, _ = model.policy.evaluate_actions(obs, actions, action_masks=masks)
        assert torch.equal(expected, values) and torch.equal(values, evaluated)
        assert torch.equal(logs, evaluated_logs)
        assert torch.equal(actions, model.policy._predict(obs, deterministic=True, action_masks=masks))
        for p in value_parameters.values():
            p.zero_()
    # Calibration permits only the two mechanical contact scalars. In
    # particular, its actor loss cannot update a residual state baseline.
    frozen = freeze_inherited_contact_weights(model)
    assert {k for k, p in model.policy.named_parameters() if p.requires_grad} == {
        'mlp_extractor.contact_gain', 'mlp_extractor.contact_alignment'}
    model.policy.optimizer.zero_grad()
    loss = -model.policy.get_distribution(obs[selected], action_masks=masks[selected]).distribution.logits[:, 0].mean()
    loss.backward()
    assert all(p.grad is None and not p.requires_grad for p in value_parameters.values())
    assert all(torch.equal(v, dict(model.policy.named_parameters())[k]) for k, v in frozen.items())
    model.policy.optimizer.zero_grad()
    model.approach_only_updates, model.target_kl = True, .01
    model.set_logger(configure(format_strings=[]))
    model._current_progress_remaining = 1.
    model.n_epochs, model.batch_size = 6, 32

    def buffer_for(index):
        inputs, legal = obs[index], masks[index]
        with torch.no_grad():
            distribution = model.policy.get_distribution(inputs, action_masks=legal)
            actions = distribution.distribution.probs.argmax(1)
            actions[eligible[index]] = move[index][eligible[index]].float().argmax(1)
            values = model.policy.predict_values(inputs)
            logs = distribution.log_prob(actions)
        buffer = MaskableRolloutBuffer(len(index)//2, model.observation_space, model.action_space,
            device='cpu', gamma=1, gae_lambda=1, n_envs=2)
        for i in range(0, len(index), 2):
            # Synthetic rewards check PPO integration, never label or train a run.
            buffer.add(inputs[i:i+2].numpy(), actions[i:i+2].numpy(), np.array([2. + i % 3, -1.]),
                np.full(2, i % 8 == 0), values[i:i+2], logs[i:i+2], action_masks=legal[i:i+2].numpy())
        buffer.compute_returns_and_advantage(torch.zeros(2), np.ones(2, dtype=bool))
        return buffer

    frozen, phase = configure_placement_phase(model, True)
    assert phase['trainable_scalars'] == 830
    assert set(phase['trainable_parameters']) == value_names | {'mlp_extractor.approach_move_weights'}
    model.rollout_buffer = original = buffer_for(indices)
    subset, subset_sides = model._approach_update_buffer()
    flat = original.swap_and_flatten(original.observations)
    chosen = network.approach_features(torch.as_tensor(flat))[0].numpy()
    assert subset.buffer_size == 64 and sorted(subset_sides.tolist()) == [0]*32 + [1]*32
    for name in ('observations', 'actions', 'values', 'log_probs', 'advantages', 'returns', 'action_masks'):
        assert np.array_equal(getattr(subset, name), original.swap_and_flatten(getattr(original, name))[chosen])
    assert not original.generator_ready and original.n_envs == 2
    stats = model._approach_value_stats(subset, subset_sides, old_values=True)
    assert np.isclose(stats['mse'], np.mean((subset.returns - subset.values)**2))
    with tempfile.TemporaryDirectory() as directory:
        audit_path = Path(directory) / 'updates.jsonl'
        model.approach_update_audit_path = str(audit_path)
        model.target_kl = 1e-6
        before_updates = model._n_updates
        model.train()
        placed = probabilities()
        assert model._n_updates - before_updates < 6
        assert model.rollout_buffer is original and model.batch_size == 32
        assert not torch.equal(initial[eligible], placed[eligible])
        assert torch.equal(initial[~eligible], placed[~eligible])
        assert all(torch.count_nonzero(p) > 0 for p in value_parameters.values())
        assert not torch.equal(base_values[eligible], model.policy.predict_values(obs)[eligible])
        assert torch.equal(base_values[~eligible], model.policy.predict_values(obs)[~eligible])
        assert all(torch.equal(v, dict(model.policy.named_parameters())[k]) for k, v in frozen.items())
        for region in (skip, move):
            assert torch.allclose((placed * region).sum(1)[eligible], torch.full((int(eligible.sum()),), .5), atol=1e-6)
        optimizer = model.policy.optimizer
        old_state = {p: {k: v.clone() for k, v in optimizer.state[p].items()}
                     for p in [network.approach_move_weights, *value_parameters.values()]}
        old_parameters = {k: p.detach().clone() for k, p in model.policy.named_parameters()}
        frozen, joint = configure_placement_phase(model, False)
        assert joint['trainable_scalars'] == 962 and model.policy.optimizer is optimizer
        assert all(torch.equal(v, dict(model.policy.named_parameters())[k]) for k, v in old_parameters.items())
        assert all(torch.equal(v, optimizer.state[p][k]) for p, state in old_state.items() for k, v in state.items())
        model.target_kl = .01
        model.rollout_buffer = buffer_for(indices)
        model.train()
        learned, learned_values = probabilities(), model.policy.predict_values(obs).detach()
        assert not torch.equal(placed[eligible], learned[eligible])
        assert any(p.count_nonzero() > 0 for k, p in model.policy.named_parameters() if 'approach_family_' in k)
        assert all(torch.equal(v, dict(model.policy.named_parameters())[k]) for k, v in frozen.items())
        assert torch.equal(initial[~eligible], learned[~eligible]) and torch.equal(base_values[~eligible], learned_values[~eligible])
        assert (learned[~masks] == 0).all() and (learned[masks] > 0).all()
        audit = model.approach_update_last_audit
        assert audit['collected_samples'] == 128 and audit['sides'] == {'attacker': 32, 'defender': 32}
        assert audit['value_residual_enabled'] and np.isfinite(audit['post_update_value']['mse'])
        checkpoint = Path(directory) / 'residual.zip'
        model.save(checkpoint)
        restored = BattleBatchMaskablePPO.load(checkpoint, device='cpu')
        assert restored.policy.approach_value_residual and restored.policy_kwargs['approach_value_residual']
        assert restored.policy._get_constructor_parameters()['approach_value_residual']
        with torch.no_grad():
            assert torch.equal(learned, restored.policy.get_distribution(obs, action_masks=masks).distribution.probs)
            assert torch.equal(learned_values, restored.policy.predict_values(obs))
        _, restored_phase = configure_placement_phase(restored, False)
        assert restored_phase == joint
        before = {k: p.detach().clone() for k, p in model.policy.named_parameters()}
        updates = model._n_updates
        for count in (0, 1):
            sparse = outside.repeat(2)
            if count:
                sparse[0] = selected[0]
            model.rollout_buffer = buffer_for(sparse)
            model.train()
            assert not model.approach_update_last_audit['updated']
            assert model.approach_update_last_audit['eligible_samples'] == count
        assert updates == model._n_updates
        assert all(torch.equal(v, dict(model.policy.named_parameters())[k]) for k, v in before.items())
        records = [json.loads(x) for x in audit_path.read_text().splitlines()]
        assert len(records) == 4 and all(x['full_rollout_gae'] and x['value_residual_enabled'] for x in records)
        assert all('rollout_value' in x and 'post_update_value' in x for x in records[:2])
    common = ['--policy-version', 'approach_family_v7', '--contact-only', '--freeze-contact-alignment',
              '--contact-pretrain-updates', '1', '--approach-only-updates', '--approach-target-kl', '.01',
              '--placement-only-rounds', '1']
    invalid = [[], [x for x in common if x != '--approach-only-updates'],
               common + ['--adapt-critic'], [*common[:1], 'approach_family_v6', *common[2:]],
               common + ['--continue-manifest', str(RL_DIR / 'runs/stage1_20261011_approach_v7_quadratic_hex_guard_v1/manifest.json')]]
    for args in invalid:
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, str(RL_DIR / 'train_stage1.py'), '--run-dir',
                str(Path(directory) / 'unused'), '--approach-value-residual', *args], capture_output=True, text=True)
        assert result.returncode == 2, result.stderr
    assert sha256(source) == original_hash
    print('PASS: default v7 compatible; zero residual preserves actor/value; side/scope/forward/evaluate/predict consistency; calibration frozen; real PPO 830->962 with original GAE fields, KL early stop and unchanged Adam; residual/actor updates; inherited critic/contact/prior exact; mask/outside exact; value audit, zero/one skip, persistence and CLI guards')


if __name__ == '__main__':
    main()
