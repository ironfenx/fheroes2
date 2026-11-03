"""Account for PPO suffixes and frozen prefixes without changing any weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

from train_curriculum import EXE, sha256, write_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding='utf-8').splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    manifest = read(run / 'manifest.json')
    development = read(run / 'small_development/manifest.json')
    assert manifest['status'] in ('validation_not_passed', 'requires_independent_acceptance')
    assert manifest['arguments']['natural_contact_start']
    assert development['status'] == 'complete'
    assert all(development[k] for k in ('weights_unchanged', 'banks_unchanged', 'engine_unchanged'))
    assert sha256(Path(manifest['source_model'])) == manifest['source_model_sha256']
    assert sha256(EXE) == manifest['executable_sha256']
    result = dict(trials=[], development=development['results'])
    for trial in manifest['trials']:
        directory = run / f"{trial['reward_version']}_seed{trial['seed']}"
        episodes = lines(directory / 'training_episodes.jsonl')
        assert all(e['termination_reason'] == 'army_defeated' for e in episodes)
        rounds = []
        for round_info in trial['rounds']:
            end = round_info['total_timesteps']
            start = end - round_info['trained_actions']
            completed = [e for e in episodes if start < e['step'] <= end]
            assert round_info['trained_actions'] % 2 == 0
            environments = []
            for env_index in (0, 1):
                prefix = lines(directory / f"natural_prefix_env{env_index}_round{round_info['round']}.jsonl")
                suffix = [e for e in completed if e['env_index'] == env_index]
                # Every completed battle causes one automatic reset, including
                # the final start which may have zero or partial PPO use.
                assert len(prefix) == len(suffix) + 1
                pending_steps = round_info['trained_actions'] // 2 - sum(e['length'] for e in suffix)
                assert pending_steps >= 0
                for row in prefix:
                    assert row['prefix_length'] == len(row['prefix_actions']) == len(row['prefix_rewards'])
                    assert row['step_count'] == row['prefix_length']
                    assert row['eligible'] == (row['scene']['group'] == 'equal/swordsman')
                    if row['eligible']:
                        assert 0 < row['prefix_length'] <= 100 and all(row['boundary_hp'].values())
                        assert any(row['boundary_hp'][s] <= .5 * row['initial_hp'][s]
                                   for s in row['initial_hp'])
                    else:
                        assert not row['prefix_length']
                environments.append(dict(env_index=env_index, resets=len(prefix),
                    eligible_resets=sum(p['eligible'] for p in prefix),
                    completed_battles=len(suffix),
                    prefix_actions=sum(p['prefix_length'] for p in prefix),
                    prefix_rewards=sum(sum(p['prefix_rewards']) for p in prefix),
                    prefix_actions_for_completed=sum(p['prefix_length'] for p in prefix[:-1]),
                    prefix_rewards_for_completed=sum(sum(p['prefix_rewards']) for p in prefix[:-1]),
                    pending_suffix_actions=pending_steps,
                    final_prefix_actions=prefix[-1]['prefix_length'],
                    final_start_unused=(pending_steps == 0)))
            prefixes = sum(e['prefix_actions'] for e in environments)
            rounds.append(dict(round=round_info['round'], ppo_actions=round_info['trained_actions'],
                completed_battles=len(completed), prefix_actions=prefixes,
                engine_rl_actions=round_info['trained_actions'] + prefixes,
                completed_suffix_actions=sum(e['length'] for e in completed),
                completed_suffix_reward=sum(e['reward'] for e in completed),
                environments=environments, validation=round_info['validation']))
        assert sum(r['completed_battles'] for r in rounds) == len(episodes)
        actions = Counter()
        for episode in episodes:
            actions.update(episode['actions'])
        result['trials'].append(dict(seed=trial['seed'], rounds=rounds,
            ppo_actions=sum(r['ppo_actions'] for r in rounds),
            prefix_actions=sum(r['prefix_actions'] for r in rounds),
            engine_rl_actions=sum(r['engine_rl_actions'] for r in rounds),
            completed_battles=len(episodes), completed_suffix_action_types=dict(actions)))
    for evaluation in development['results'].values():
        for mode in ('deterministic', 'stochastic'):
            assert not any(evaluation[mode]['protocol_totals'].values())
    result.update(source_unchanged=True, engine_unchanged=True,
        limitation='Engine RL actions include frozen prefixes and PPO actions, not native opponent turns. '
                   'Curriculum episode reward/length measure the suffix only; pending suffixes are not completed battles.')
    path = run / 'cost_audit.json'
    assert not path.exists(), 'Preserve the previous audit instead of overwriting it'
    write_json(path, result)
    print(json.dumps([{k: t[k] for k in ('seed', 'ppo_actions', 'prefix_actions',
          'engine_rl_actions', 'completed_battles')} for t in result['trials']]))


if __name__ == '__main__':
    main()
