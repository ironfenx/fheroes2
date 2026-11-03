"""Read-only paired trajectories on an existing development bank; no action labels."""
import argparse
from collections import Counter
import json
import logging
from pathlib import Path

import numpy as np
import torch

from audit_ppo_drift import distribution
from stage0_diagnostics import initial_fingerprints, verify_state, verify_transition
from train_curriculum import BattleBatchMaskablePPO, engine, sha256, write_json
from training_control import TrainingControl


def combat_state(value):
    """Serialization timings vary between runs and are not combat facts."""
    if isinstance(value, dict):
        return {k: combat_state(v) for k, v in value.items() if not k.startswith('serialization_')}
    if isinstance(value, list):
        return [combat_state(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--bank-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    paths = [args.source, args.candidate]
    hashes = [sha256(p) for p in paths]
    models = [BattleBatchMaskablePPO.load(p, device='cpu') for p in paths]
    manifest = dict(status='running', weights_updated=False,
                    checkpoints=[dict(path=str(p.resolve()), sha256=h) for p, h in zip(paths, hashes)],
                    limitation='Paired initial conditions; different actions may consume different engine RNG draws.')
    write_json(args.run_dir / 'manifest.json', manifest)
    control = TrainingControl(args.run_dir)
    episodes, pairs = [], []
    try:
        for side in ('attacker', 'defender'):
            expected = []
            for name in ('v002_deterministic', 'timing_round1_deterministic'):
                file = args.bank_dir / f'{name}_{side}_episodes.jsonl'
                expected.append([json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()
                                 if json.loads(line)['group'] == 'equal/swordsman'])
            scenes = [r['scenario'] for r in expected[0]]
            assert scenes == [r['scenario'] for r in expected[1]]
            scene_file = args.run_dir / f'{side}_scenarios.json'
            write_json(scene_file, scenes)
            side_rows = []
            for policy_index, label in enumerate(('source', 'candidate')):
                rows = []
                with (args.run_dir / f'{label}_{side}_transitions.jsonl').open('x', encoding='utf-8') as stream:
                    with engine(scene_file, side, control, diagnostics=True) as env:
                        for episode_index, scene in enumerate(scenes):
                            state, info = env.reset()
                            assert not info['skipped_terminal_connections']
                            hashes_initial = initial_fingerprints(state, scene)
                            assert hashes_initial['initial_obs_sha256'] == expected[policy_index][episode_index]['initial_obs_sha256']
                            steps, events, actions = [], list(state['combat_events']), Counter()
                            for step in range(2000):
                                control.poll(f'{label}/{side}/{episode_index + 1}')
                                verify_state(state)
                                probs = [distribution(m, state) for m in models]
                                index = int(probs[policy_index].argmax())
                                action = state['valid_actions'][index]
                                before = state
                                state, reward, done, truncated, info = env.step(action)
                                assert not truncated and not info['protocol_error'] and info.get('action_was_valid', True)
                                verify_transition(before, state, action, side)
                                record = dict(seed=scene['seed'], step=step, state=before, action=action,
                                              probabilities=[p[:len(before['valid_actions'])].tolist() for p in probs],
                                              events=state['combat_events'], reward=reward,
                                              reward_breakdown=info['reward_breakdown'])
                                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                                steps.append(record)
                                events.extend(state['combat_events'])
                                actions[action['type']] += 1
                                if done:
                                    verify_state(state)
                                    break
                            else:
                                raise RuntimeError('Diagnostic exceeded 2000 actions')
                            win = state['winner_side'] == side and state['termination_reason'] == 'army_defeated'
                            assert win == expected[policy_index][episode_index]['win'], 'Outcome did not reproduce'
                            assert step + 1 == expected[policy_index][episode_index]['steps'], 'Length did not reproduce'
                            stream.write(json.dumps(dict(seed=scene['seed'], terminal=state)) + '\n')
                            stream.flush()
                            damage = [e for e in events if e['type'] == 'damage']
                            contact = [r for r in steps if any(a['type'] == 'ATTACK' for a in r['state']['valid_actions'])]
                            row = dict(policy=label, side=side, seed=scene['seed'], count=scene[side][0]['count'],
                                       win=win, steps=len(steps), actions=dict(actions),
                                       first_strike=damage[0]['actor_side'] if damage else None,
                                       first_contact_step=contact[0]['step'] if contact else None,
                                       contact_skips=sum(r['action']['type'] == 'SKIP' for r in contact),
                                       nonattack_at_contact=sum(r['action']['type'] != 'ATTACK' for r in contact),
                                       contact_states=len(contact),
                                       chosen_probabilities=[r['probabilities'][policy_index][int(np.argmax(r['probabilities'][policy_index]))] for r in steps],
                                       **hashes_initial)
                            episodes.append(row)
                            rows.append((row, steps))
                            write_json(args.run_dir / 'episodes.json', episodes)
                            if (episode_index + 1) % 16 == 0:
                                print(f'{label}/{side}: {episode_index + 1}/{len(scenes)}', flush=True)
                side_rows.append(rows)
            for (source, left), (candidate, right) in zip(*side_rows):
                assert source['initial_obs_sha256'] == candidate['initial_obs_sha256']
                divergence = None
                for a, b in zip(left, right):
                    if a['action'] != b['action']:
                        assert combat_state(a['state']) == combat_state(b['state']), 'States differed before first action divergence'
                        divergence = dict(step=a['step'], source=a['action'], candidate=b['action'],
                                          contact=any(x['type'] == 'ATTACK' for x in a['state']['valid_actions']))
                        break
                kind = ('both_win' if source['win'] else 'candidate_gain') if candidate['win'] else ('candidate_loss' if source['win'] else 'both_loss')
                pairs.append(dict(side=side, seed=source['seed'], count=source['count'], kind=kind,
                                  first_divergence=divergence))
        summaries = []
        for label in ('source', 'candidate'):
            for side in ('attacker', 'defender'):
                rows = [r for r in episodes if r['policy'] == label and r['side'] == side]
                probabilities = [p for r in rows for p in r['chosen_probabilities']]
                summaries.append(dict(policy=label, side=side, wins=sum(r['win'] for r in rows), battles=len(rows),
                                      first_strike=dict(Counter(r['first_strike'] for r in rows)),
                                      contact_states=sum(r['contact_states'] for r in rows),
                                      nonattack_at_contact=sum(r['nonattack_at_contact'] for r in rows),
                                      contact_skips=sum(r['contact_skips'] for r in rows),
                                      mean_chosen_probability=float(np.mean(probabilities)),
                                      chosen_probability_above_99=float(np.mean(np.array(probabilities) > .99))))
        write_json(args.run_dir / 'summary.json', dict(summaries=summaries, pair_counts=dict(Counter(p['kind'] for p in pairs)), pairs=pairs))
        manifest['status'] = 'complete'
        print(json.dumps(summaries), flush=True)
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['weights_unchanged'] = hashes == [sha256(p) for p in paths]
        write_json(args.run_dir / 'manifest.json', manifest)
        control.close(manifest['status'])
        assert manifest['weights_unchanged']


if __name__ == '__main__':
    main()
