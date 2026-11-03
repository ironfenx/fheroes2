"""Exercise both gradient phases with PPO and saved training observations."""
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
    original_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device='cpu', seed=87)
    migrate_contact_value_policy(model, version)
    network = model.policy.mlp_extractor
    with torch.no_grad():
        network.contact_gain.fill_(1)
        network.contact_alignment.fill_(1)
        network.approach_prior_scale.zero_()
    model.set_logger(configure(format_strings=[]))
    model._current_progress_remaining = 1.
    model.n_epochs = 2
    model.batch_size = 64
    eligible, sides, skip, move, _ = network.approach_features(obs)
    indices = torch.cat([(eligible & (sides == s)).nonzero().flatten()[:32] for s in (0, 1)])
    inputs, legal = obs[indices], masks[indices]

    def probabilities():
        with torch.no_grad():
            return model.policy.get_distribution(obs, action_masks=masks).distribution.probs.clone()

    def update():
        # Synthetic unit-test rewards exercise real PPO, not an experimental
        # label source. All observations and actions are legal training-pool data.
        distribution = model.policy.get_distribution(inputs, action_masks=legal)
        actions = move[indices].float().argmax(1)
        values = model.policy.predict_values(inputs).detach()
        log_probs = distribution.log_prob(actions).detach()
        buffer = MaskableRolloutBuffer(len(indices), model.observation_space, model.action_space,
            device='cpu', gamma=1, gae_lambda=1, n_envs=1)
        for i in range(len(indices)):
            buffer.add(inputs[i:i+1].numpy(), actions[i:i+1].numpy(), np.array([1. + i % 3]),
                np.array([True]), values[i:i+1], log_probs[i:i+1], action_masks=legal[i:i+1].numpy())
        buffer.compute_returns_and_advantage(torch.zeros(1), np.array([True]))
        model.rollout_buffer = buffer
        model.train()

    frozen, phase = configure_placement_phase(model, True)
    placement_scalars = 594 if version == 'approach_family_v7' else 396
    assert phase['trainable_scalars'] == placement_scalars
    assert phase['trainable_parameters'] == ['mlp_extractor.approach_move_weights']
    initial = probabilities()
    critic = model.policy.predict_values(obs).detach().clone()
    update()
    placed = probabilities()
    assert not torch.equal(initial[eligible], placed[eligible])
    assert torch.equal(initial[~eligible], placed[~eligible])
    assert all(torch.equal(value, dict(model.policy.named_parameters())[name]) for name, value in frozen.items())
    for region in (skip, move):
        assert torch.allclose((placed * region).sum(1)[eligible], torch.full((int(eligible.sum()),), .5), atol=1e-6)
    assert all(torch.count_nonzero(p) == 0 and p.grad is None for n, p in model.policy.named_parameters()
               if n.startswith(('mlp_extractor.approach_family_attacker.', 'mlp_extractor.approach_family_defender.')))
    placement = network.approach_move_weights
    if version == 'approach_family_v7':
        assert all(placement[s].reshape(33, 9)[:, 6:9].count_nonzero() > 0 for s in (0, 1))
    optimizer_state = {k: v.clone() for k, v in model.policy.optimizer.state[placement].items()}
    frozen, joint = configure_placement_phase(model, False)
    assert joint['trainable_scalars'] == placement_scalars + 132
    assert torch.equal(placed, probabilities())
    assert all(torch.equal(v, model.policy.optimizer.state[placement][k]) for k, v in optimizer_state.items())
    update()
    learned = probabilities()
    assert any(torch.count_nonzero(p) > 0 for n, p in model.policy.named_parameters()
               if n.startswith(('mlp_extractor.approach_family_attacker.', 'mlp_extractor.approach_family_defender.')))
    assert not torch.equal(placed, learned)
    assert torch.equal(initial[~eligible], learned[~eligible])
    assert torch.equal(critic, model.policy.predict_values(obs))
    assert all(torch.equal(value, dict(model.policy.named_parameters())[name]) for name, value in frozen.items())
    assert (learned[~masks] == 0).all() and (learned[masks] > 0).all()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / 'schedule.zip'
        model.save(checkpoint)
        restored = BattleBatchMaskablePPO.load(checkpoint, device='cpu')
        _, restored_phase = configure_placement_phase(restored, False)
        assert restored_phase == joint
        with torch.no_grad():
            assert torch.equal(learned, restored.policy.get_distribution(obs, action_masks=masks).distribution.probs)
    for arguments in (['--placement-only-rounds', '-1'], ['--placement-only-rounds', '1'],
                      ['--policy-version', version, '--contact-only', '--freeze-contact-alignment',
                       '--contact-pretrain-updates', '1', '--placement-only-rounds', '3', '--rounds', '3']):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, str(RL_DIR / 'train_stage1.py'),
                '--run-dir', str(Path(directory) / 'unused'), *arguments], capture_output=True, text=True)
        assert result.returncode == 2 and 'Placement-only rounds require' in result.stderr
    assert sha256(source) == original_hash
    print(f'PASS: {version} real PPO placement{placement_scalars} -> joint{placement_scalars+132}; uniform family and frozen foundation/calibration/critic/prior; release preserves weights and Adam; legal mask, save/reload, invalid CLI rejected')


if __name__ == '__main__':
    main()
