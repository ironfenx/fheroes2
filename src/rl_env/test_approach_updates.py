"""Check full-trajectory GAE selection and real upstream PPO on training states."""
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
from train_stage1 import configure_placement_phase


def main(version='approach_family_v6'):
    torch.set_num_threads(1)
    scope = json.loads((RL_DIR / 'runs/stage1_20261010_approach_rank_win_mc_v1_training_scope_geometry/scope.json').read_text())
    assert all(72000 <= x['seed'] < 74000 for x in scope['decisions'])
    pool = Path(scope['pool_file'])
    assert sha256(pool) == scope['pool_sha256']
    data = np.load(pool)
    obs = torch.as_tensor(data['observations'])
    masks = torch.as_tensor(data['masks'], dtype=torch.bool)
    source = RL_DIR / 'ppo_fheroes2_baseline_v002.zip'
    source_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device='cpu', seed=89, learning_rate=.005)
    migrate_contact_value_policy(model, version)
    network = model.policy.mlp_extractor
    with torch.no_grad():
        network.contact_gain.fill_(1)
        network.contact_alignment.fill_(1)
        network.approach_prior_scale.zero_()
    model.approach_only_updates, model.target_kl = True, .01
    model.set_logger(configure(format_strings=[]))
    model._current_progress_remaining = 1.
    model.n_epochs, model.batch_size = 6, 32
    eligible, sides, _, move, _ = network.approach_features(obs)
    selected = torch.cat([(eligible & (sides == s)).nonzero().flatten()[:32] for s in (0, 1)])
    outside = (~eligible).nonzero().flatten()[:64]
    indices = torch.stack((selected, outside), dim=1).flatten()

    def probabilities():
        with torch.no_grad():
            return model.policy.get_distribution(obs, action_masks=masks).distribution.probs.clone()

    def buffer_for(index):
        inputs, legal = obs[index], masks[index]
        with torch.no_grad():
            distribution = model.policy.get_distribution(inputs, action_masks=legal)
            actions = distribution.distribution.probs.argmax(1)
            # Legal MOVE actions exercise the placement head in this unit check.
            actions[eligible[index]] = move[index][eligible[index]].float().argmax(1)
            values = model.policy.predict_values(inputs)
            log_probs = distribution.log_prob(actions)
        buffer = MaskableRolloutBuffer(len(index)//2, model.observation_space, model.action_space,
            device='cpu', gamma=1, gae_lambda=1, n_envs=2)
        for i in range(0, len(index), 2):
            buffer.add(inputs[i:i+2].numpy(), actions[i:i+2].numpy(), np.array([1. + i % 3, -1.]),
                np.full(2, i % 8 == 0), values[i:i+2], log_probs[i:i+2], action_masks=legal[i:i+2].numpy())
        buffer.compute_returns_and_advantage(torch.zeros(2), np.ones(2, dtype=bool))
        return buffer

    frozen, _ = configure_placement_phase(model, True)
    model.rollout_buffer = original = buffer_for(indices)
    subset, subset_sides = model._approach_update_buffer()
    expected = original.swap_and_flatten(original.observations)
    with torch.no_grad():
        chosen = network.approach_features(torch.as_tensor(expected))[0].numpy()
    assert subset.buffer_size == 64 and sorted(subset_sides.tolist()) == [0]*32 + [1]*32
    for name in ('observations', 'actions', 'values', 'log_probs', 'advantages', 'returns', 'action_masks'):
        assert np.array_equal(getattr(subset, name), original.swap_and_flatten(getattr(original, name))[chosen])
    assert not original.generator_ready and original.n_envs == 2
    initial, critic = probabilities(), model.policy.predict_values(obs).detach().clone()
    with tempfile.TemporaryDirectory() as directory:
        model.approach_update_audit_path = str(Path(directory) / 'updates.jsonl')
        # A tiny test target must stop upstream PPO before six complete epochs.
        model.target_kl = 1e-6
        epochs_before = model._n_updates
        model.train()
        placed = probabilities()
        assert model._n_updates - epochs_before < 6 and not torch.equal(initial[eligible], placed[eligible])
        assert model.rollout_buffer is original and model.batch_size == 32
        assert all(torch.equal(v, dict(model.policy.named_parameters())[k]) for k, v in frozen.items())
        assert torch.equal(initial[~eligible], placed[~eligible])
        assert model.approach_update_last_audit['sides'] == {'attacker': 32, 'defender': 32}
        assert model.approach_update_last_audit['collected_samples'] == 128
        frozen, _ = configure_placement_phase(model, False)
        model.target_kl = .01
        model.rollout_buffer = buffer_for(indices)
        model.train()
        learned = probabilities()
        assert not torch.equal(placed[eligible], learned[eligible])
        assert torch.equal(initial[~eligible], learned[~eligible])
        assert torch.equal(critic, model.policy.predict_values(obs))
        assert all(torch.equal(v, dict(model.policy.named_parameters())[k]) for k, v in frozen.items())
        assert (learned[~masks] == 0).all() and (learned[masks] > 0).all()
        checkpoint = Path(directory) / 'subset.zip'
        model.save(checkpoint)
        restored = BattleBatchMaskablePPO.load(checkpoint, device='cpu')
        assert restored.approach_only_updates and restored.target_kl == .01
        with torch.no_grad():
            assert torch.equal(learned, restored.policy.get_distribution(obs, action_masks=masks).distribution.probs)
        before = {k: v.detach().clone() for k, v in model.policy.named_parameters()}
        updates = model._n_updates
        for count in (0, 1):
            sparse = outside.repeat(2)
            if count:
                sparse[0] = selected[0]
            model.rollout_buffer = buffer_for(sparse)
            model.train()
            assert not model.approach_update_last_audit['updated']
            assert model.approach_update_last_audit['eligible_samples'] == count
        assert model._n_updates == updates
        assert all(torch.equal(v, dict(model.policy.named_parameters())[k]) for k, v in before.items())
        audit = [json.loads(x) for x in Path(model.approach_update_audit_path).read_text().splitlines()]
        assert len(audit) == 4 and all(x['full_rollout_gae'] for x in audit)
    for args in (['--approach-only-updates'], ['--approach-target-kl', '.01'],
                 ['--policy-version', version, '--contact-only', '--freeze-contact-alignment',
                  '--contact-pretrain-updates', '1', '--approach-only-updates', '--approach-target-kl', 'nan']):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, str(RL_DIR / 'train_stage1.py'),
                '--run-dir', str(Path(directory) / 'unused'), *args], capture_output=True, text=True)
        assert result.returncode == 2 and 'Approach' in result.stderr
    assert sha256(source) == source_hash
    print(f'PASS: {version} full multi-environment GAE/old log-prob/returns/masks retained before eligible selection; real PPO placement/joint; upstream KL early stop; frozen foundation/contact/critic/prior; outside distribution and mask; zero/one samples skip; save/load and CLI guards')


if __name__ == '__main__':
    main()
