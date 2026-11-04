"""Bounded current-policy opening-credit audit; no opponent action labels."""
import argparse
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from audit_ppo_update import probabilities
from candidate_policy import CandidateActorCriticPolicy
from train_curriculum import BattleBatchMaskablePPO, EXE, TrainingLog, sha256, write_json
from train_stage2 import scene_bank, select_training_scenes, train_update
from vt2_observation import ACTION_OFFSET, GLOBAL_OFFSET


def geometry(obs):
    """Describe candidate destinations, without declaring any action correct."""
    units = obs[:, :GLOBAL_OFFSET].reshape(-1, 40, 96)
    actions = obs[:, ACTION_OFFSET:].reshape(-1, 256, 16)
    cells = np.rint(units[:, :, 10] * 99).astype(int) - 1
    actor = (cells * (units[:, :, 3] > 0)).sum(1)
    destinations = np.rint(actions[:, :, 7] * 99).astype(int) - 1
    destinations = np.where(actions[:, :, 2] > 0, destinations, actor[:, None])
    dr = cells[:, None, :] // 11 - destinations[:, :, None] // 11
    dc = (cells[:, None, :] % 11 + cells[:, None, :] // 11 // 2
          - destinations[:, :, None] % 11 - destinations[:, :, None] // 11 // 2)
    distances = np.where(dr * dc >= 0, np.maximum(abs(dr), abs(dc)), abs(dr) + abs(dc))
    alive = units[:, :, 1] > 0
    friend = alive & (units[:, :, 2] > 0) & (units[:, :, 3] == 0)
    enemy = alive & (units[:, :, 2] < 0)
    nearest = [np.where(mask[:, None, :], distances, 99).min(2) for mask in (friend, enemy)]
    # Descriptive, predeclared bins; never fed to sampling, rewards, or PPO loss.
    compact = (actions[:, :, 2] > 0) & (nearest[0] <= 2) & (nearest[1] >= 4)
    return compact, nearest


def monte_carlo(rewards, starts, gamma):
    out = np.zeros_like(rewards)
    for i in reversed(range(len(rewards))):
        following = out[i + 1] if i + 1 < len(rewards) and not starts[i + 1] else 0
        out[i] = rewards[i] + gamma * following
    return out


def self_check():
    np.testing.assert_allclose(monte_carlo(np.array([1., 2., 3.]), np.array([1, 0, 1]), .5), [2, 2, 3])
    from test_unit_geometry_policy import demo
    obs = demo().numpy()
    _, (friends, enemies) = geometry(obs)
    assert friends[0, 0] == 2 and enemies[0, 0] == 1
    assert friends[0, 1] == 2 and enemies[0, 1] == 2


def analyze(source, model, data, rows, scenes):
    obs = data['observations'][:, 0]
    masks = data['action_masks'][:, 0].astype(bool)
    actions = data['actions'].reshape(-1).astype(int)
    starts = np.flatnonzero(data['episode_starts'].reshape(-1))
    ends = np.r_[starts[1:], len(obs)]
    assert len(starts) == len(rows) == len(scenes)
    np.testing.assert_array_equal(ends - starts, [row['length'] for row in rows])
    assert masks[np.arange(len(obs)), actions].all()
    features = obs[:, ACTION_OFFSET:].reshape(-1, 256, 16)
    np.testing.assert_array_equal(features[:, :, 0] > 0, masks)
    before = probabilities(source, obs[starts], masks[starts])
    after = probabilities(model, obs[starts], masks[starts])
    compact, (friends, enemies) = geometry(obs[starts])
    mc = monte_carlo(data['rewards'].reshape(-1), data['episode_starts'].reshape(-1), source.gamma)
    records = []
    for j, (start, end, row, scene) in enumerate(zip(starts, ends, rows, scenes)):
        chosen = actions[start]
        records.append(dict(seed=scene['seed'], action_index=int(chosen), win=row['win'],
            length=row['length'], episode_reward=row['reward'],
            compact_selected=bool(compact[j, chosen]),
            nearest_friend=int(friends[j, chosen]), nearest_enemy=int(enemies[j, chosen]),
            move=bool(features[start, chosen, 2]), skip=bool(features[start, chosen, 1]),
            compact_probability=float(before[j, compact[j]].sum()),
            compact_probability_after=float(after[j, compact[j]].sum()),
            selected_probability=float(before[j, chosen]),
            gae=float(data['advantages'][start, 0]), mc_advantage=float(mc[start] - data['values'][start, 0]),
            initial_reward=float(data['rewards'][start, 0]), value=float(data['values'][start, 0]),
            terminal_discount=float(source.gamma ** (end - start - 1))))
    def summarize(selected):
        if not selected:
            return dict(battles=0)
        keys = ('win', 'length', 'episode_reward', 'gae', 'mc_advantage', 'initial_reward',
                'selected_probability', 'nearest_friend', 'nearest_enemy', 'terminal_discount')
        return dict(battles=len(selected), **{key: float(np.mean([r[key] for r in selected])) for key in keys})
    return dict(samples=len(obs), battles=len(rows), gamma=source.gamma, gae_lambda=source.gae_lambda,
        compact_definition='MOVE; nearest other living ally <=2 hexes; nearest enemy >=4 hexes',
        compact_expected_samples=float(sum(r['compact_probability'] for r in records)),
        compact_actual_samples=sum(r['compact_selected'] for r in records),
        compact_mass_before=float(np.mean([r['compact_probability'] for r in records])),
        compact_mass_after=float(np.mean([r['compact_probability_after'] for r in records])),
        opening_argmax_changed=int((before.argmax(1) != after.argmax(1)).sum()),
        opening_kl=float((before * (np.log(before.clip(1e-30)) - np.log(after.clip(1e-30)))).sum(1).mean()),
        gae_mc_sign_disagreement=float(np.mean([np.sign(r['gae']) != np.sign(r['mc_advantage']) for r in records])),
        groups={label: summarize([r for r in records if predicate(r)]) for label, predicate in (
            ('all', lambda r: True), ('compact', lambda r: r['compact_selected']),
            ('other', lambda r: not r['compact_selected']), ('win', lambda r: r['win']),
            ('loss', lambda r: not r['win']))}, openings=records,
        limitation='On-policy associations, not causal action values; bins never influence training.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    self_check()
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    hashes = {str(p.resolve()): sha256(p) for p in (args.checkpoint, EXE, Path(__file__))}
    manifest = dict(status='running', started=datetime.now().isoformat(), input_sha256=hashes,
        budget_battles=256, seeds=[1901, 1902], mode='pure_ppo_credit_audit', updates=[])
    write_json(root / 'manifest.json', manifest)
    try:
        for seed in manifest['seeds']:
            directory = root / f'seed{seed}'
            directory.mkdir()
            captured = {}
            class Capture(TrainingLog):
                def _on_rollout_end(self):
                    buf = self.model.rollout_buffer
                    assert buf.full and not buf.generator_ready and buf.n_envs == 1
                    captured.update({name: getattr(buf, name).copy() for name in (
                        'observations', 'actions', 'action_masks', 'rewards', 'values', 'log_probs',
                        'returns', 'advantages', 'episode_starts')})
                    captured['rows'] = self.rows.copy()
                    np.savez_compressed(directory / 'batch.npz', **{k: v for k, v in captured.items() if k != 'rows'})
            model = BattleBatchMaskablePPO.load(args.checkpoint, device='cpu')
            assert type(model.policy) is CandidateActorCriticPolicy and not model.approach_only_updates
            assert all(p.requires_grad for p in model.policy.parameters())
            model.set_random_seed(seed)
            scenes = select_training_scenes(scene_bank(56_000_000, 256, 'base'), ['swordsmen_peasants'])
            with patch('train_stage2.TrainingLog', Capture):
                training = train_update(model, directory, 'defender', 0, scenes, 3e-4, .01, 'melee_v2')
            with torch.random.fork_rng(devices=[]):
                source = BattleBatchMaskablePPO.load(args.checkpoint, device='cpu')
                result = analyze(source, model, captured, captured.pop('rows'), scenes)
            model.save(directory / 'audit_update.zip')
            write_json(directory / 'analysis.json', result)
            manifest['updates'].append(dict(seed=seed, training=training,
                summary={k: v for k, v in result.items() if k != 'openings'}))
            write_json(root / 'manifest.json', manifest)
            print(manifest['updates'][-1], flush=True)
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['inputs_unchanged'] = all(sha256(Path(p)) == value for p, value in hashes.items())
        manifest['finished'] = datetime.now().isoformat()
        write_json(root / 'manifest.json', manifest)
        assert manifest['inputs_unchanged']


if __name__ == '__main__':
    main()
