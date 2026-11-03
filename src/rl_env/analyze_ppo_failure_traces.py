"""Summarize full recorded probabilities without evaluating action quality."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from train_curriculum import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for rollout in ('source', 'candidate'):
        for side in ('attacker', 'defender'):
            file = args.directory / f'{rollout}_{side}_transitions.jsonl'
            with file.open(encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    if 'state' not in row:
                        continue
                    state, actions = row['state'], row['state']['valid_actions']
                    contact = any(a['type'] == 'ATTACK' for a in actions)
                    units = {u['uid']: u for u in state['units']}
                    own = units[state['current_unit_uid']]
                    enemy = next(u for u in units.values() if u['side'] != side and u['hp_total'] > 0)
                    for index, policy in enumerate(('source', 'candidate')):
                        p = np.array(row['probabilities'][index])
                        masses = {kind: float(sum(v for a, v in zip(actions, p) if a['type'] == kind))
                                  for kind in ('SKIP', 'MOVE', 'ATTACK')}
                        best = int(p.argmax())
                        groups[(rollout, side, policy, contact)].append(dict(
                            **masses, best_type=actions[best]['type'], best_probability=float(p[best]),
                            own_hp=own['hp_total'], enemy_hp=enemy['hp_total'],
                            same_target_attack_candidates=sum(a['type'] == 'ATTACK' for a in actions)))
    summaries = []
    for (rollout, side, policy, contact), rows in groups.items():
        summaries.append(dict(rollout=rollout, side=side, policy=policy, contact=contact, states=len(rows),
                              family_mass={k: dict(mean=float(np.mean([r[k] for r in rows])),
                                                   median=float(np.median([r[k] for r in rows])),
                                                   minimum=min(r[k] for r in rows), maximum=max(r[k] for r in rows))
                                           for k in ('SKIP', 'MOVE', 'ATTACK')},
                              skip_below_1e_4=sum(r['SKIP'] < 1e-4 for r in rows),
                              mean_attack_candidates=float(np.mean([r['same_target_attack_candidates'] for r in rows])),
                              best_type_counts={k: sum(r['best_type'] == k for r in rows) for k in ('SKIP', 'MOVE', 'ATTACK')}))
    write_json(args.directory / 'probability_summary.json', summaries)
    for r in summaries:
        if r['rollout'] == r['policy']:
            print(json.dumps(r))


if __name__ == '__main__':
    main()
