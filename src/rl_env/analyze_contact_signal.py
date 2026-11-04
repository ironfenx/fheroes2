"""Read-only contact credit diagnostics from genuine on-policy saved batches."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from audit_ppo_update import probabilities
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from vt2_observation import ACTION_OFFSET, GLOBAL_OFFSET, UNIT_FEATURES


def mean(values):
    return float(np.mean(values)) if len(values) else None


def summarize(rows):
    complete = [r for r in rows if r['outcome'] != 'unfinished']
    result = dict(samples=len(rows), episodes=len({r['episode'] for r in rows}),
        raw_positive=mean([r['advantage'] > 0 for r in rows]),
        centered_positive=mean([r['centered_advantage'] > 0 for r in rows]),
        raw_advantage_mean=mean([r['advantage'] for r in rows]),
        raw_advantage_std=float(np.std([r['advantage'] for r in rows])),
        centered_advantage_mean=mean([r['centered_advantage'] for r in rows]),
        selected_probability_mean=mean([r['selected_probability'] for r in rows]),
        attack_entropy_ratio=mean([r['attack_entropy_ratio'] for r in rows if r['attack_entropy_ratio'] is not None]),
        attack_candidates_mean=mean([r['attack_candidates'] for r in rows]),
        selected_logp_delta=mean([r['selected_logp_delta'] for r in rows if 'selected_logp_delta' in r]),
        completed_samples=len(complete))
    if complete:
        result.update(mc_minus_value=mean([r['monte_carlo_return'] - r['value'] for r in complete]),
            gae_minus_mc=mean([r['gae_return'] - r['monte_carlo_return'] for r in complete]),
            gae_mc_residual_sign_agreement=mean([(r['advantage'] > 0) == (r['monte_carlo_return'] - r['value'] > 0) for r in complete]),
            positive_advantage_on_loss=mean([r['advantage'] > 0 for r in complete if r['outcome'] == 'loss']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--batches', type=Path, required=True)
    parser.add_argument('--updates', type=Path)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.batches / 'manifest.json').read_text(encoding='utf-8'))
    source_hash = sha256(args.model)
    assert manifest['status'] == 'complete' and manifest['sha256'] == source_hash
    torch.set_num_threads(1)
    model = BattleBatchMaskablePPO.load(args.model, device='cpu')
    before = {k: v.clone() for k, v in model.policy.state_dict().items()}
    result = dict(status='running', source_hash=source_hash, weights_updated=False, seeds={},
        limitation='Observational on-policy samples. Placement/outcome association is confounded by battlefield state and engine RNG; no correct-action labels. Repeated minibatch exposures are not independent episodes.')
    for seed in manifest['seeds']:
        directory = args.batches / f'seed{seed}'
        batch_hash = sha256(directory / 'batch.npz')
        with np.load(directory / 'batch.npz') as data:
            envs = data['observations'].shape[1]
            obs = data['observations'].reshape(-1, data['observations'].shape[-1]).copy()
            actions = data['actions'].reshape(-1).astype(int)
            masks = data['masks'].reshape(-1, 256).copy()
            advantages = data['advantages'].reshape(-1).copy()
        rows = [json.loads(line) for line in (directory / 'transitions.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(rows) == len(obs) and np.isfinite(advantages).all()
        centered = (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)
        probs = probabilities(model, obs, masks)
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        assert not probs[~masks.astype(bool)].any()
        feedback = None
        if args.updates:
            feedback = json.loads((args.updates / f'seed{seed}_sample_feedback.json').read_text(encoding='utf-8'))['rows']
            update = json.loads((args.updates / f'seed{seed}.json').read_text(encoding='utf-8'))
            assert update['batch_sha256'] == batch_hash and len(feedback) == len(rows)
        episode = [0] * envs
        contacted = [False] * envs
        groups, exact = defaultdict(list), defaultdict(list)
        for i, (row, x, chosen, p) in enumerate(zip(rows, obs, actions, probs)):
            assert i == row['t'] * envs + row['env']
            env = row['env']
            row['episode'] = f'{env}/{episode[env]}'
            units = x[:GLOBAL_OFFSET].reshape(40, UNIT_FEATURES)
            current = units[units[:, 3] > 0][0]
            row['monster_id'] = int(round(float(current[4]) * 72)) - 1
            features = x[ACTION_OFFSET:].reshape(256, 16)
            attack = features[:, 3] > 0
            n = int(attack.sum())
            contact = n > 0
            assert contact == (row['phase'] == 'contact')
            row.update(phase_detail=('first_contact' if not contacted[env] else 'later_contact') if contact else 'approach',
                centered_advantage=float(centered[i]), attack_candidates=n,
                selected_probability=float(p[chosen]), action_index=int(chosen), attack_entropy_ratio=None)
            if contact:
                contacted[env] = True
                conditional = p[attack] / p[attack].sum()
                row['attack_entropy_ratio'] = float(-(conditional * np.log(conditional.clip(1e-30))).sum() / np.log(n)) if n > 1 else None
                row['attack_immediate_estimates_identical'] = bool(np.all(features[attack, 13:] == features[attack, 13:][0]))
                cells = np.rint(features[:, 8] * 99).astype(int) - 1
                target_slots = np.rint(features[:, 10] * 40).astype(int) - 1
                assert not attack[chosen] or target_slots[chosen] >= 0
                if attack[chosen]:
                    dest = int(cells[chosen]) if cells[chosen] >= 0 else int(round(float(current[10]) * 99)) - 1
                    target = int(round(float(units[target_slots[chosen], 10]) * 99)) - 1
                    row['placement_grid_offset'] = f'{dest % 11 - target % 11},{dest // 11 - target // 11}'
            if feedback:
                f = feedback[i]
                assert f['index'] == i and f['action_index'] == chosen
                np.testing.assert_allclose(f['selected_probability_before'], p[chosen], atol=1e-7)
                row['selected_logp_delta'] = f['selected_logp_delta']
            for key in ('phase_detail', 'outcome', 'side', 'monster_id'):
                groups[f'{key}/{row[key]}'].append(row)
            groups[f"joint/{row['monster_id']}/{row['side']}/{row['phase_detail']}/{row['outcome']}"].append(row)
            if 'placement_grid_offset' in row:
                groups[f"placement/{row['monster_id']}/{row['side']}/{row['placement_grid_offset']}"].append(row)
            exact[hashlib.sha256(x.tobytes()).hexdigest()].append(row)
            if row['done']:
                episode[env] += 1
                contacted[env] = False
        repeated = [rs for rs in exact.values() if len(rs) > 1]
        contact_rows = [r for r in rows if r['phase'] == 'contact']
        summary = dict(samples=len(rows), completed_battles=sum(r['done'] for r in rows),
            terminal_outcomes=dict(Counter(r['outcome'] for r in rows if r['done'])),
            groups={name: summarize(rs) for name, rs in groups.items()},
            attack_estimates_identical=sum(r['attack_immediate_estimates_identical'] for r in contact_rows),
            contact_samples=len(contact_rows), exact_repeated_states=len(repeated),
            repeated_state_different_actions=sum(len({r['action_index'] for r in rs}) > 1 for rs in repeated),
            repeated_state_mixed_outcomes=sum(len({r['outcome'] for r in rs if r['outcome'] != 'unfinished'}) > 1 for rs in repeated),
            batch_sha256=batch_hash)
        if args.updates:
            summary['minibatch_feedback'] = {}
            for phase in ('contact', 'approach'):
                measurements = [r[phase] for r in update['minibatch_feedback'] if phase in r]
                count = sum(r['samples'] for r in measurements)
                summary['minibatch_feedback'][phase] = {k: sum(r[k] * r['samples'] for r in measurements) / count
                    for k in measurements[0] if k != 'samples'}
                summary['minibatch_feedback'][phase]['sample_exposures'] = count
        result['seeds'][str(seed)] = summary
        write_json(args.run_dir / 'summary.json', result)
        with (args.run_dir / f'seed{seed}_transitions.jsonl').open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        assert sha256(directory / 'batch.npz') == batch_hash
    assert all(torch.equal(v, model.policy.state_dict()[k]) for k, v in before.items())
    assert sha256(args.model) == source_hash
    result['status'] = 'complete'
    write_json(args.run_dir / 'summary.json', result)
    print(json.dumps({seed: {k: v for k, v in r.items() if k != 'groups'} for seed, r in result['seeds'].items()}, indent=2))


if __name__ == '__main__':
    # Sign/MC statistics must retain real losing samples rather than zero-fill them.
    sample = dict(episode='0/0', outcome='loss', advantage=2., centered_advantage=-1.,
                  value=-4., gae_return=-2., monte_carlo_return=-3.,
                  selected_probability=.5, attack_entropy_ratio=1., attack_candidates=2)
    assert summarize([sample])['positive_advantage_on_loss'] == 1.
    assert summarize([sample])['gae_minus_mc'] == 1.
    main()
