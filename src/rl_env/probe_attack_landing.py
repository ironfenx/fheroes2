"""Frozen-policy, first-attack landing intervention; never a training policy."""
import argparse
from collections import Counter
import json
import logging
from pathlib import Path

import numpy as np
import torch

from stage0_diagnostics import fingerprint, initial_fingerprints, verify_state, verify_transition
from train_curriculum import BattleBatchMaskablePPO, EXE, engine, sha256, write_json
from train_stage1 import paired_gain, scene_bank
from training_control import TrainingControl
from vt2_observation import action_masks, encode_observation


def landing_index(actions, selected, condition):
    if actions[selected]['type'] != 'ATTACK' or condition == 'source':
        return selected
    target = actions[selected]['target_uid']
    candidates = [i for i, a in enumerate(actions) if a['type'] == 'ATTACK' and a['target_uid'] == target]
    return (min if condition == 'low_cell' else max)(
        candidates, key=lambda i: actions[i].get('move_cell', -1))


def evaluate(model, bank, directory, name, side, condition, control):
    scene_file = directory / f'{name}_scenarios.json'
    write_json(scene_file, bank)
    rows = []
    with engine(scene_file, side, control, diagnostics=True) as base:
        for episode, scene in enumerate(bank):
            state, info = base.reset()
            assert not info['skipped_terminal_connections']
            hashes = initial_fingerprints(state, scene)
            first, prefix, counts = None, [], Counter()
            for step in range(2000):
                control.poll(name)
                verify_state(state)
                obs, mask = encode_observation(state), action_masks(state)
                selected = int(model.predict(obs, action_masks=mask, deterministic=True)[0])
                index = selected
                if first is None and state['valid_actions'][selected]['type'] == 'ATTACK':
                    index = landing_index(state['valid_actions'], selected, condition)
                    target = state['valid_actions'][selected]['target_uid']
                    candidates = [a for a in state['action_features']
                                  if a['type'] == 'ATTACK' and a['target_uid'] == target]
                    first = dict(step=step, prefix_sha256=fingerprint(prefix),
                        state_sha256=fingerprint({k: state[k] for k in
                            ('units', 'turn_order', 'valid_actions', 'turn_number')}),
                        candidates=candidates, source_action=state['valid_actions'][selected],
                        actual_action=state['valid_actions'][index], changed=index != selected)
                assert mask[index]
                action = state['valid_actions'][index]
                before = state
                state, _, done, truncated, info = base.step(action)
                assert not truncated and not info['protocol_error']
                verify_transition(before, state, action, side)
                counts[action['type']] += 1
                prefix.append(dict(action=action, events=state['combat_events']))
                if first is not None and first['step'] == step:
                    first['events'] = state['combat_events']
                if done:
                    break
            else:
                raise RuntimeError('Landing probe exceeded its episode budget')
            assert first is not None and state['termination_reason'] == 'army_defeated'
            row = dict(group=scene['group'], seed=scene['seed'], scenario=scene,
                agent_side=side, **hashes, first_attack=first, steps=step + 1,
                win=state['winner_side'] == side, actions=dict(counts),
                termination_reason=state['termination_reason'])
            rows.append(row)
            with (directory / f'{name}_episodes.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            if (episode + 1) % 64 == 0:
                print(f'{name}: {episode + 1}/{len(bank)} wins={sum(r["win"] for r in rows)}', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    source = Path('ppo_fheroes2_baseline_v002.zip').resolve()
    source_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device='cpu')
    original = {k: v.clone() for k, v in model.policy.state_dict().items()}
    manifest = dict(status='running', diagnostic_only=True, weights_updated=False,
        source_sha256=source_hash, executable_sha256=sha256(EXE), banks={},
        limitation='Only first attack landing is perturbed; continuation is the frozen source policy. '
        'Command-dependent PCG means future damage streams differ. No action labels or training data are produced.')
    control = TrainingControl(directory)
    try:
        for seed_start in (17210000, 17220000):
            results = manifest['banks'][str(seed_start)] = {}
            references = {}
            for condition in ('source', 'low_cell', 'high_cell'):
                rows = []
                for side in ('attacker', 'defender'):
                    bank = [s for s in scene_bank('equal', side, 256, seed_start, 736)
                            if s['group'] == 'equal/swordsman']
                    name = f'{seed_start}_{condition}_{side}'
                    current = evaluate(model, bank, directory, name, side, condition, control)
                    if condition == 'source':
                        references[side] = current
                    else:
                        for row, ref in zip(current, references[side]):
                            for key in ('scenario', 'initial_state_sha256', 'initial_obs_sha256', 'layout_sha256'):
                                assert row[key] == ref[key]
                            for key in ('step', 'prefix_sha256', 'state_sha256', 'source_action', 'candidates'):
                                assert row['first_attack'][key] == ref['first_attack'][key]
                            if not row['first_attack']['changed']:
                                assert row['win'] == ref['win'] and row['steps'] == ref['steps']
                    rows.extend(current)
                results[condition] = dict(battles=len(rows), wins=sum(r['win'] for r in rows),
                    sides={side: dict(wins=sum(r['win'] for r in rows if r['agent_side'] == side),
                        battles=sum(r['agent_side'] == side for r in rows)) for side in references},
                    changed=sum(r['first_attack']['changed'] for r in rows),
                    execution_errors=0)
                if condition != 'source':
                    ref_rows = references['attacker'] + references['defender']
                    results[condition]['paired_vs_source'] = paired_gain(rows, ref_rows)
                    changed_pairs = [(r, ref) for r, ref in zip(rows, ref_rows) if r['first_attack']['changed']]
                    results[condition]['changed_damage_event_sequences'] = sum(
                        [e for e in r['first_attack']['events'] if e['type'] == 'damage'] !=
                        [e for e in ref['first_attack']['events'] if e['type'] == 'damage']
                        for r, ref in changed_pairs)
                write_json(directory / 'manifest.json', manifest)
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['weights_unchanged'] = sha256(source) == source_hash and all(
            torch.equal(v, model.policy.state_dict()[k]) for k, v in original.items())
        write_json(directory / 'manifest.json', manifest)
        control.close(manifest['status'])
        assert manifest['weights_unchanged']


if __name__ == '__main__':
    actions = [{'type': 'SKIP'}, {'type': 'ATTACK', 'target_uid': 2, 'move_cell': 6},
               {'type': 'ATTACK', 'target_uid': 2, 'move_cell': 4},
               {'type': 'ATTACK', 'target_uid': 3, 'move_cell': 9}]
    assert landing_index(actions, 1, 'low_cell') == 2
    assert landing_index(actions, 1, 'high_cell') == 1
    assert landing_index(actions, 0, 'low_cell') == 0
    assert landing_index(actions, 1, 'source') == 1
    main()
