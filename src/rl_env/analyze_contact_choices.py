"""Frozen-policy diagnostics: attack reachability is not physical adjacency."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from candidate_policy import hex_distance
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from vt2_observation import ACTION_OFFSET, GLOBAL_OFFSET, RELATION_OFFSET, UNIT_FEATURES


SCALES = (1., .3, .1, .05)


def phase_of(x):
    units = x[:GLOBAL_OFFSET].reshape(40, UNIT_FEATURES)
    current = units[units[:, 3] > 0]
    assert len(current) == 1
    current = current[0]
    enemies = units[(units[:, 1] > 0) & (units[:, 2] < 0)]
    # This diagnostic is restricted to the existing narrow melee curriculum.
    assert len(enemies) == 1 and not np.any(units[:, [12, 14, 15]])
    cell = lambda u: int(round(float(u[10]) * 99)) - 1
    distance = hex_distance(cell(current), cell(enemies[0]))
    attacks = x[ACTION_OFFSET:].reshape(256, 16)[:, 3] > 0
    relations = x[RELATION_OFFSET:RELATION_OFFSET + 480].reshape(40, 12)
    assert (distance == 1) == bool(np.any(relations[:, 2] > 0))
    assert distance != 1 or attacks.any()
    phase = 'adjacent' if distance == 1 else ('reachable_attack' if attacks.any() else 'approach')
    return phase, enemies[0]


def scaled_probabilities(logits, masks, scale):
    assert scale > 0
    return torch.softmax((logits * scale).masked_fill(~masks, -torch.inf), dim=-1)


def summarize(rows):
    return dict(samples=len(rows), selected_types=dict(Counter(r['action_type'] for r in rows)),
        advantage_mean=float(np.mean([r['advantage'] for r in rows])),
        positive_advantage=float(np.mean([r['advantage'] > 0 for r in rows])),
        family_probabilities={str(s): {kind: float(np.mean([r['probabilities'][str(s)][kind] for r in rows]))
            for kind in ('SKIP', 'MOVE', 'ATTACK')} for s in SCALES},
        candidate_counts={kind: float(np.mean([r['candidates'][kind] for r in rows]))
            for kind in ('SKIP', 'MOVE', 'ATTACK')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    batches = Path('runs/stage1_20261018_contact_signal_source_v1')
    manifest = json.loads((batches / 'manifest.json').read_text(encoding='utf-8'))
    source = Path(manifest['model'])
    source_hash = sha256(source)
    assert source_hash == manifest['sha256'] and manifest['status'] == 'complete'
    torch.set_num_threads(1)
    model = BattleBatchMaskablePPO.load(source, device='cpu')
    before = {k: v.clone() for k, v in model.policy.state_dict().items()}
    result = dict(status='running', source_sha256=source_hash, policy_type=type(model.policy).__name__,
                  weights_updated=False, scales=SCALES, seeds={},
                  limitation='Frozen on-policy states, not counterfactual outcomes or training. '
                  'Scale < 1 means increased softmax temperature. No actions are removed or labelled correct.')
    all_rows = []
    for seed in manifest['seeds']:
        directory = batches / f'seed{seed}'
        hashes = {name: sha256(directory / name) for name in ('batch.npz', 'transitions.jsonl')}
        with np.load(directory / 'batch.npz') as data:
            obs = data['observations'].reshape(-1, data['observations'].shape[-1]).copy()
            masks = data['masks'].reshape(-1, 256).astype(bool)
            actions = data['actions'].reshape(-1).astype(int)
        rows = [json.loads(line) for line in (directory / 'transitions.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(rows) == len(obs)
        distributions = {str(s): [] for s in SCALES}
        with torch.no_grad():
            for start in range(0, len(obs), 64):
                x = torch.as_tensor(obs[start:start + 64])
                mask = torch.as_tensor(masks[start:start + 64])
                dist = model.policy.get_distribution(x, action_masks=mask).distribution
                for scale in SCALES:
                    p = scaled_probabilities(dist.logits, mask, scale)
                    assert torch.isfinite(p).all() and not p[~mask].any()
                    torch.testing.assert_close(p.sum(1), torch.ones(len(x)))
                    assert torch.equal(p.argmax(1), dist.probs.argmax(1))
                    if scale == 1.:
                        torch.testing.assert_close(p, dist.probs)
                    distributions[str(scale)].extend(p.numpy())
        for i, (row, x, chosen) in enumerate(zip(rows, obs, actions)):
            assert i == row['t'] * 2 + row['env'] and masks[i, chosen]
            phase, enemy = phase_of(x)
            features = x[ACTION_OFFSET:].reshape(256, 16)
            kinds = {kind: features[:, index] > 0 for index, kind in enumerate(('SKIP', 'MOVE', 'ATTACK'), 1)}
            assert (phase != 'approach') == (row['phase'] == 'contact')
            probabilities = {s: {kind: float(np.sum(p[i][indices])) for kind, indices in kinds.items()}
                             for s, p in distributions.items()}
            np.testing.assert_allclose(list(probabilities['1.0'].values()),
                                       [row['family_probability'][k] for k in kinds], atol=1e-6)
            all_rows.append(dict(seed=seed, phase=phase, side=row['side'], monster=row['monster'],
                enemy_moved=bool(enemy[28]), enemy_attacked=bool(enemy[29]), enemy_retaliation=bool(enemy[27]),
                outcome=row['outcome'], advantage=row['advantage'], action_type=row['action'],
                candidates={k: int(v.sum()) for k, v in kinds.items()}, probabilities=probabilities))
        assert hashes == {name: sha256(directory / name) for name in hashes}
        result['seeds'][str(seed)] = dict(samples=len(rows), input_hashes=hashes)
    groups = defaultdict(list)
    for row in all_rows:
        groups[row['phase']].append(row)
        groups[f"{row['phase']}/{row['monster']}/{row['side']}/enemy_moved={row['enemy_moved']}/{row['outcome']}"].append(row)
    result['groups'] = {key: summarize(rows) for key, rows in groups.items()}
    assert sum(result['groups'][p]['samples'] for p in ('approach', 'reachable_attack', 'adjacent')) == len(all_rows)
    assert all(torch.equal(v, model.policy.state_dict()[k]) for k, v in before.items())
    assert sha256(source) == source_hash
    result.update(status='complete', weights_unchanged=True, samples=len(all_rows))
    write_json(args.run_dir / 'summary.json', result)
    with (args.run_dir / 'transitions.jsonl').open('x', encoding='utf-8') as stream:
        for row in all_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({key: value for key, value in result['groups'].items() if '/' not in key}, indent=2))


if __name__ == '__main__':
    p = scaled_probabilities(torch.tensor([[0., 10., 100.]]), torch.tensor([[True, True, False]]), .1)
    assert p[0, 0] > .26 and p[0, 2] == 0 and p.argmax() == 1
    main()
