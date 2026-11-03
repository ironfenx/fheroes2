"""Frozen native-engine feasibility audit; never trains or filters battles."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch

from analyze_contact_choices import phase_of
from train_curriculum import (EXE, BattleBatchMaskablePPO, Fheroes2SB3Wrapper,
                              engine, sha256, write_json)
from train_stage1 import scene_bank
from training_control import TrainingControl
from vt2_observation import action_masks, encode_observation


def digest(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def hp_by_side(state):
    return {side: sum(u['hp_total'] for u in state['units'] if u['side'] == side)
            for side in ('attacker', 'defender')}


def boundary(state, initial_hp):
    hp = hp_by_side(state)
    return (not state['battle_over'] and all(hp.values())
            and phase_of(encode_observation(state))[0] == 'adjacent'
            and any(hp[side] <= .5 * initial_hp[side] for side in hp))


def replay(model, file, side, directory, name, control):
    scenes = json.loads(file.read_text(encoding='utf-8'))
    rows = []
    with engine(file, side, control, reward_version='melee_stage1_b') as base:
        wrapper = Fheroes2SB3Wrapper(base)
        for i, scene in enumerate(scenes):
            obs, reset_info = wrapper.reset()
            assert not reset_info['skipped_terminal_connections']
            state = base._current_state
            assert [u['monster_id'] for u in state['units']] == [6, 6]
            assert all(u['count'] == scene[u['side']][0]['count'] for u in state['units'])
            initial_hp = dict(base.initial_hp)
            trace, cut, total_reward, suffix_reward = [], None, 0., 0.
            for step in range(2000):
                control.poll(name)
                state = base._current_state
                np.testing.assert_array_equal(obs, encode_observation(state))
                mask = wrapper.action_masks()
                np.testing.assert_array_equal(mask, action_masks(state))
                assert int(mask.sum()) == len(state['valid_actions'])
                if cut is None and boundary(state, initial_hp):
                    with torch.no_grad():
                        distribution = model.policy.get_distribution(
                            torch.as_tensor(obs).unsqueeze(0),
                            action_masks=torch.as_tensor(mask).unsqueeze(0)).distribution
                        probabilities = distribution.probs[0].cpu().numpy()
                    cut = dict(prefix_actions=step, obs_sha256=digest(obs),
                        initial_hp=initial_hp, hp=hp_by_side(state),
                        step_count=base._step_count,
                        probabilities={kind: float(sum(probabilities[j]
                            for j, action in enumerate(state['valid_actions']) if action['type'] == kind))
                            for kind in ('SKIP', 'MOVE', 'ATTACK')},
                        history=dict(steps_since_damage=base._steps_since_last_damage,
                                     move_sources=dict(base._move_source_by_uid)))
                    assert cut['step_count'] == step
                    write_json(directory / f'{name}_{i}_boundary.json', state)
                index = int(model.predict(obs, action_masks=mask, deterministic=True)[0])
                assert mask[index] and index < len(state['valid_actions'])
                action = state['valid_actions'][index]
                previous_hash = digest(obs)
                obs, reward, done, truncated, info = wrapper.step(index)
                assert not truncated and not info['protocol_error'], info
                assert info['action_was_valid'] and not info.get('invalid_action', False), info
                assert info['last_action_feedback'].get('status') not in ('fallback', 'rejected'), info
                assert initial_hp == base.initial_hp
                total_reward += reward
                if cut is not None:
                    suffix_reward += reward
                trace.append(dict(obs_sha256=previous_hash, mask_sha256=digest(mask),
                    action=action, reward=reward, breakdown=info['reward_breakdown'],
                    feedback=info['last_action_feedback'], next_obs_sha256=digest(obs), done=done))
                if done:
                    break
            else:
                base._close_client()
            reason = info.get('termination_reason') if done else 'evaluation_timeout'
            row = dict(scenario=scene, side=side, initial_obs_sha256=trace[0]['obs_sha256'],
                boundary=cut, steps=len(trace), suffix_steps=len(trace) - cut['prefix_actions'] if cut else 0,
                reward=total_reward, suffix_reward=suffix_reward if cut else None,
                win=done and reason == 'army_defeated' and info['agent_won'],
                termination_reason=reason, trace=trace)
            rows.append(row)
            with (directory / f'{name}.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            if len(rows) % 16 == 0:
                print(f'{name}: {len(rows)}/{len(scenes)}', flush=True)
    return rows


def summarize(rows):
    hits = [r for r in rows if r['boundary'] is not None]
    return dict(battles=len(rows), hits=len(hits), hit_rate=len(hits) / len(rows),
        non_hits=len(rows) - len(hits), wins=sum(r['win'] for r in rows),
        hit_wins=sum(r['win'] for r in hits), hit_losses=sum(not r['win'] for r in hits),
        terminal_reasons=dict(Counter(r['termination_reason'] for r in rows)),
        prefix_mean=float(np.mean([r['boundary']['prefix_actions'] for r in hits])) if hits else None,
        suffix_mean=float(np.mean([r['suffix_steps'] for r in hits])) if hits else None,
        suffix_steps=sum(r['suffix_steps'] for r in hits),
        skip_probability_mean=float(np.mean([r['boundary']['probabilities']['SKIP'] for r in hits])) if hits else None,
        boundary_hp_ratios=[{s: r['boundary']['hp'][s] / r['boundary']['initial_hp'][s]
                             for s in ('attacker', 'defender')} for r in hits])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(exist_ok=False)
    source = Path('ppo_fheroes2_baseline_v002.zip').resolve()
    hashes = dict(source=sha256(source), engine=sha256(EXE), script=sha256(Path(__file__)))
    model = BattleBatchMaskablePPO.load(source, device='cpu')
    model.policy.set_training_mode(False)
    original = {k: v.clone() for k, v in model.policy.state_dict().items()}
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    control = TrainingControl(directory)
    result = dict(status='running', started=datetime.now().isoformat(), hashes=hashes,
        weights_updated=False, diagnostic_only=True, results={},
        limitation='Native continuous trajectories split at an observable boundary; '
                   'no PPO reset adapter, training, new policy or stage acceptance.')
    bank_hashes = {}
    write_json(directory / 'manifest.json', result)
    try:
        for size, counts in [('small', (1, 2, 3, 4, 6, 8)),
                             ('large', (12, 20, 28, 40, 16, 24, 32, 48))]:
            for side in ('attacker', 'defender'):
                name = f'{size}_{side}'
                bank = [r for r in scene_bank('equal', side, 64,
                    18400000 if size == 'small' else 18410000, 2011, counts)
                        if r['group'] == 'equal/swordsman']
                assert len(bank) == 32
                file = directory / f'{name}_scenes.json'
                write_json(file, bank)
                bank_hashes[file.name] = sha256(file)
                rows = replay(model, file, side, directory, name, control)
                repeated = replay(model, file, side, directory, name + '_repeat', control)
                assert rows == repeated, f'Trajectory replay mismatch: {name}'
                result['results'][name] = summarize(rows)
                write_json(directory / 'manifest.json', result)
        result['status'] = 'complete'
        result['exact_replay_passed'] = True
    except BaseException as error:
        result.update(status='failed', error=repr(error))
        raise
    finally:
        result['finished'] = datetime.now().isoformat()
        result['weights_unchanged'] = sha256(source) == hashes['source'] and all(
            torch.equal(v, model.policy.state_dict()[k]) for k, v in original.items())
        result['engine_unchanged'] = sha256(EXE) == hashes['engine']
        result['banks_unchanged'] = all(sha256(directory / k) == v for k, v in bank_hashes.items())
        result['bank_hashes'] = bank_hashes
        write_json(directory / 'manifest.json', result)
        control.close(result['status'])
        assert result['weights_unchanged'] and result['engine_unchanged'] and result['banks_unchanged']


if __name__ == '__main__':
    main()
