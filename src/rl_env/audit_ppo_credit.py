"""Audit one real on-policy battle batch without running an optimizer step."""
import argparse
from contextlib import ExitStack
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from train_stage1 import start_training_round
from training_control import TrainingControl


def gae(rewards, values, starts, last_values, dones, gamma, lam):
    result = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1])
    for t in reversed(range(len(rewards))):
        alive = 1.0 - (dones if t == len(rewards) - 1 else starts[t + 1])
        following = last_values if t == len(rewards) - 1 else values[t + 1]
        carry = rewards[t] + gamma * following * alive - values[t] + gamma * lam * alive * carry
        result[t] = carry
    return result


def stats(values, targets, advantages):
    variance = np.var(targets)
    return dict(samples=len(values), value_mean=float(values.mean()), target_mean=float(targets.mean()),
                mse=float(np.mean((targets - values) ** 2)),
                explained_variance=float(1 - np.var(targets - values) / variance) if variance > 1e-8 else None,
                advantage_mean=float(advantages.mean()), advantage_positive=float(np.mean(advantages > 0)))


class AuditComplete(Exception):
    pass


def analyze_batch(model, directory):
    """Replay saved observations; diagnostic gradients never reach an optimizer."""
    with np.load(directory / 'batch.npz') as batch:
        obs = batch['observations'].reshape(-1, batch['observations'].shape[-1]).copy()
        actions = batch['actions'].reshape(-1).copy()
        masks = batch['masks'].reshape(-1, batch['masks'].shape[-1]).copy()
        advantages = batch['advantages'].reshape(-1).copy()
    rows = [json.loads(line) for line in (directory / 'transitions.jsonl').read_text(encoding='utf-8').splitlines()]
    # Display names change with stack count (Swordsman/Swordsmen); IDs do not.
    for row, observation in zip(rows, obs):
        units = observation[:3840].reshape(40, 96)
        row['monster_id'] = str(int(round(float(units[units[:, 3] > 0, 4][0]) * 72)) - 1)
    normalized = (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)
    parameters = [p for name, p in model.policy.named_parameters()
                  if name.startswith(('mlp_extractor.context_net.', 'mlp_extractor.scorer.'))]
    assert parameters, 'This audit is scoped to the original candidate network'
    gradients, summaries = {}, {}
    selections = {'all': np.arange(len(rows))}
    for key in ('phase', 'monster_id'):
        for label in sorted({r[key] for r in rows}):
            selections[f'{key}/{label}'] = np.array([i for i, r in enumerate(rows) if r[key] == label])
    selections['entropy'] = selections['all']
    for name, indices in selections.items():
        accumulated = [torch.zeros_like(p) for p in parameters]
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            x = torch.as_tensor(obs[ix], device=model.device)
            _, logp, entropy = model.policy.evaluate_actions(x, torch.as_tensor(actions[ix], device=model.device).long(), action_masks=masks[ix])
            loss = (-model.ent_coef * entropy.sum() if name == 'entropy' else
                    -(logp * torch.as_tensor(normalized[ix], device=model.device)).sum()) / len(rows)
            partial = torch.autograd.grad(loss, parameters, allow_unused=True)
            for total, gradient in zip(accumulated, partial):
                if gradient is not None:
                    total.add_(gradient.detach())
        vector = torch.cat([g.flatten() for g in accumulated])
        gradients[name] = vector
        selected = [rows[i] for i in indices]
        summaries[name] = dict(samples=len(indices), gradient_norm=float(vector.norm()),
                              advantage_mean=float(advantages[indices].mean()),
                              contact_nonattack=sum(r['phase'] == 'contact' and r['action'] != 'ATTACK' for r in selected))
    cosines = {}
    torch.testing.assert_close(gradients['all'], gradients['phase/approach'] + gradients['phase/contact'], atol=2e-5, rtol=2e-4)
    for a, left in gradients.items():
        for b, right in gradients.items():
            if a < b:
                cosines[f'{a} vs {b}'] = float(torch.nn.functional.cosine_similarity(left[None], right[None])[0])
    saturation = {}
    network = model.policy.mlp_extractor
    with torch.no_grad():
        for start in range(0, len(obs), 64):
            context, candidates = network.features(torch.as_tensor(obs[start:start + 64], device=model.device))
            hidden = network.context_net(context)
            present = candidates[:, :, 0] > 0
            x = torch.cat((hidden[:, None, :].expand(-1, 256, -1), candidates), 2)[present]
            tensors = {'context': hidden}
            for layer_index, layer in enumerate(network.scorer):
                x = layer(x)
                if isinstance(layer, torch.nn.Tanh):
                    tensors[f'scorer_tanh_{layer_index}'] = x
            for name, tensor in tensors.items():
                old = saturation.setdefault(name, [0, 0])
                old[0] += int((tensor.abs() > .99).sum())
                old[1] += tensor.numel()
    result = dict(groups=summaries, gradient_cosines=cosines,
                  tanh_saturated_fraction={k: a / b for k, (a, b) in saturation.items()},
                  limitation='Full-batch normalized initial PPO surrogate gradient, not SB3 shuffled minibatch updates; different on-policy state distributions are not paired causal comparisons.')
    write_json(directory / 'gradient_audit.json', result)
    return result


class CreditAudit(BaseCallback):
    def __init__(self, bases, directory, control):
        super().__init__()
        self.bases, self.directory, self.control = bases, directory, control
        self.rows, self.pending = [], [[] for _ in bases]

    def _on_rollout_start(self):
        self.previous = [b._current_state for b in self.bases]

    def _on_step(self):
        self.control.poll('credit audit: collecting real PPO batch')
        for i, (base, state, info) in enumerate(zip(self.bases, self.previous, self.locals['infos'])):
            assert not info.get('protocol_error') and info.get('action_was_valid', True)
            assert info.get('last_action_feedback', {}).get('status') not in ('fallback', 'rejected')
            assert not info.get('TimeLimit.truncated', False)
            row = dict(t=len(self.rows) // len(self.bases), env=i, side=base.agent_side,
                       phase='contact' if any(a['type'] == 'ATTACK' for a in state['valid_actions']) else 'approach',
                       action=info['action_taken'], reward=float(self.locals['rewards'][i]),
                       reward_breakdown=info['reward_breakdown'], done=bool(self.locals['dones'][i]),
                       monster=state['units'][0]['monster_name'], outcome='unfinished')
            self.rows.append(row)
            self.pending[i].append(row)
            if row['done']:
                assert info.get('termination_reason') == 'army_defeated'
                outcome = 'win' if info['agent_won'] else 'loss'
                discounted = 0.0
                for item in reversed(self.pending[i]):
                    discounted = item['reward'] + self.model.gamma * discounted
                    item.update(outcome=outcome, monte_carlo_return=discounted)
                self.pending[i] = []
        self.previous = [b._current_state for b in self.bases]
        return True

    def _on_rollout_end(self):
        b, m = self.model.rollout_buffer, self.model
        with torch.no_grad():
            last = m.policy.predict_values(torch.as_tensor(m._last_obs, device=m.device)).cpu().numpy().flatten()
        manual = gae(b.rewards, b.values, b.episode_starts, last, self.locals['dones'], m.gamma, m.gae_lambda)
        np.testing.assert_allclose(manual, b.advantages, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(b.returns, b.values + b.advantages, atol=2e-5)
        np.savez_compressed(self.directory / 'batch.npz', observations=b.observations, actions=b.actions,
                            masks=b.action_masks, rewards=b.rewards, values=b.values,
                            returns=b.returns, advantages=b.advantages, starts=b.episode_starts,
                            last_values=last, dones=self.locals['dones'])
        groups, mc_groups, probability_groups = {}, {}, {}
        # Time-major indexing matches callback rows, not SB3's env-major flattening.
        obs = b.observations.reshape(-1, b.observations.shape[-1])
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(obs), 64):
                x = torch.as_tensor(obs[start:start + 64], device=m.device)
                mask = b.action_masks.reshape(-1, b.action_masks.shape[-1])[start:start + 64]
                probabilities.extend(m.policy.get_distribution(x, action_masks=mask).distribution.probs.cpu().numpy())
        for row, value, target, advantage, p in zip(self.rows, b.values.flat, b.returns.flat, b.advantages.flat, probabilities):
            row.update(value=float(value), gae_return=float(target), advantage=float(advantage))
            state_actions = b.observations[row['t'], row['env'], -256 * 16:].reshape(256, 16)
            row['family_probability'] = {name: float(p[state_actions[:, col] > 0].sum())
                                         for name, col in (('SKIP', 1), ('MOVE', 2), ('ATTACK', 3))}
        for key in ('all', 'phase', 'action', 'side', 'outcome', 'monster'):
            labels = ['all'] if key == 'all' else sorted({r[key] for r in self.rows})
            for label in labels:
                selected = [r for r in self.rows if key == 'all' or r[key] == label]
                name = f'{key}/{label}'
                groups[name] = stats(*(np.array([r[field] for r in selected]) for field in ('value', 'gae_return', 'advantage')))
                complete = [r for r in selected if r['outcome'] != 'unfinished']
                if complete:
                    mc_groups[name] = stats(*(np.array([r[field] for r in complete]) for field in ('value', 'monte_carlo_return', 'advantage')))
                probability_groups[name] = {family: float(np.mean([r['family_probability'][family] for r in selected]))
                                           for family in ('SKIP', 'MOVE', 'ATTACK')}
        completed = sum(r['done'] for r in self.rows)
        summary = dict(status='complete', optimizer_steps=0, samples=len(self.rows), completed_battles=completed,
                       unfinished_samples=sum(r['outcome'] == 'unfinished' for r in self.rows),
                       gamma=m.gamma, gae_lambda=m.gae_lambda, gae_matches_manual=True,
                       terminal_rewards=[r['reward_breakdown']['terminal'] for r in self.rows if r['done']],
                       gae_groups=groups, completed_mc_groups=mc_groups, family_probability=probability_groups,
                       limitations='On-policy sampled batches, not causal action comparisons. MC only for completed episodes; GAE uses value bootstrap for unfinished tails.')
        write_json(self.directory / 'summary.json', summary)
        with (self.directory / 'transitions.jsonl').open('x', encoding='utf-8') as stream:
            for row in self.rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps({k: summary[k] for k in ('samples', 'completed_battles', 'unfinished_samples', 'gae_matches_manual')}), flush=True)
        raise AuditComplete()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[131, 132])
    parser.add_argument('--battles', type=int, default=64)
    parser.add_argument('--analyze-existing', action='store_true', help='Replay the completed saved batch, without launching engines')
    args = parser.parse_args()
    if args.battles < 2:
        parser.error('battles must be at least 2')
    if args.analyze_existing:
        torch.set_num_threads(1)
        manifest = json.loads((args.run_dir / 'manifest.json').read_text(encoding='utf-8'))
        assert manifest['status'] == 'complete' and sha256(args.model) == manifest['sha256']
        model = BattleBatchMaskablePPO.load(args.model, device='cpu', ent_coef=.005)
        before = {k: v.clone() for k, v in model.policy.state_dict().items()}
        for seed in args.seeds:
            analyze_batch(model, args.run_dir / f'seed{seed}')
        assert all(torch.equal(v, model.policy.state_dict()[k]) for k, v in before.items())
        assert sha256(args.model) == manifest['sha256']
        print('Saved-batch gradient audit complete; weights unchanged', flush=True)
        return
    args.run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    control = TrainingControl(args.run_dir)
    original_hash = sha256(args.model)
    manifest = dict(status='running', model=str(args.model.resolve()), sha256=original_hash,
                    seeds=args.seeds, battles=args.battles, reward_version='melee_stage1_b', optimizer_steps=0)
    write_json(args.run_dir / 'manifest.json', manifest)
    try:
        for seed in args.seeds:
            directory = args.run_dir / f'seed{seed}'
            directory.mkdir()
            with ExitStack() as stack:
                config = SimpleNamespace(attacker_repeat=1, defender_repeat=1, training_counts=(12, 20, 28, 40),
                                         train_seed_start=40000, training_scene_multiplier=1)
                vec, bases, _ = start_training_round(stack, directory, 0, config, control, 'melee_stage1_b')
                model = BattleBatchMaskablePPO.load(args.model, env=vec, device='cpu', seed=seed,
                                                    gamma=.99, learning_rate=.0001, ent_coef=.005)
                model.battles_per_update = args.battles
                model.set_logger(configure(str(directory), []))
                before = {k: v.clone() for k, v in model.policy.state_dict().items()}
                try:
                    model.learn(total_timesteps=1, callback=CreditAudit(bases, directory, control))
                except AuditComplete:
                    pass
                else:
                    raise AssertionError('Audit must stop before optimizer execution')
                assert all(torch.equal(v, model.policy.state_dict()[k]) for k, v in before.items())
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['weights_unchanged'] = sha256(args.model) == original_hash
        write_json(args.run_dir / 'manifest.json', manifest)
        control.close(manifest['status'])
        assert manifest['weights_unchanged']


if __name__ == '__main__':
    # Terminal barriers must prevent rewards from the next battle leaking back.
    np.testing.assert_allclose(gae(np.array([[1.], [10.], [-5.]]), np.zeros((3, 1)),
                                   np.array([[1.], [0.], [1.]]), np.array([123.]), np.array([True]), 1., 1.),
                               np.array([[11.], [10.], [-5.]]))
    main()
