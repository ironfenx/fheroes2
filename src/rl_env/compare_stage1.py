"""Evaluate completed stage-1 trials against the existing matched development bank."""
import argparse
import json
import logging
from pathlib import Path

import torch

from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256, write_json
from train_stage1 import run_evaluation, validation_bank, paired_gain
from training_control import TrainingControl, TrainingStopped


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def confirm_sampling(run):
    """Check the small-bank sampling signal on a frozen, new development bank."""
    trial = read(run / 'manifest.json')
    previous = read(run / 'post_training/manifest.json')
    assert previous['status'] == 'complete' and previous['weights_unchanged']
    assert {t['seed'] for t in trial['trials']} == {131, 132}
    paths = {'source': Path(trial['source_model'])}
    paths.update({f'control_{s}': RL_DIR / f'runs/stage1_20261017_ppo_clip_control_v1/melee_stage1_b_seed{s}/round1.zip'
                  for s in (131, 132)})
    paths.update({f'candidate_{t["seed"]}': Path(t['rounds'][-1]['checkpoint']) for t in trial['trials']})
    hashes = {name: sha256(path) for name, path in paths.items()}
    assert hashes['source'] == previous['source_hash'] == trial['source_model_sha256']
    assert all(hashes[name] == value for name, value in previous['hashes'].items())
    assert all(hashes[name] == value for name, value in previous['reference_hashes'].items())
    directory = run / 'sampled_confirmation'
    directory.mkdir(exist_ok=False)
    banks = {side: [r for r in validation_bank(side, 128, seed_start=17180000)
                    if r['group'] == 'equal/swordsman'] for side in ('attacker', 'defender')}
    assert all(len(bank) == 128 for bank in banks.values())
    for side, bank in banks.items():
        write_json(directory / f'scenes_{side}.json', bank)
    bank_hashes = {side: sha256(directory / f'scenes_{side}.json') for side in banks}
    manifest = dict(status='running', weights_updated=False, hashes=hashes, bank_hashes=bank_hashes,
                    development_scene_seed_start=17180000, per_side=128, actual_sampling_seed=4242,
                    counts=[12, 20, 28, 40, 16, 24, 32, 48], results={})
    write_json(directory / 'manifest.json', manifest)
    control = TrainingControl(directory)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    rows = {}
    try:
        for name in (*paths, 'wait_attack'):
            model = None if name == 'wait_attack' else BattleBatchMaskablePPO.load(paths[name], device='cpu')
            if model is not None:
                assert all(torch.isfinite(p).all() for p in model.policy.parameters())
            result = manifest['results'][name] = {}
            rows[name] = []
            evaluations = []
            for side, bank in banks.items():
                current = run_evaluation(model, bank, directory, f'{name}_{side}', side, control,
                                         'wait_attack' if model is None else 'stochastic')
                if name != 'source':
                    reference = read(directory / f'source_{side}.json')
                    assert [(r['scenario'], r['initial_obs_sha256']) for r in current['episodes']] == [
                        (r['scenario'], r['initial_obs_sha256']) for r in reference['episodes']]
                result[side] = current['summary']
                rows[name].extend(current['episodes'])
                evaluations.append(current)
                write_json(directory / 'manifest.json', manifest)
            result['wins'] = sum(r['win'] for r in rows[name])
            result['protocol_totals'] = {key: sum(r[key] for r in evaluations)
                for key in ('protocol_errors', 'fallbacks', 'invalid_actions', 'truncated', 'timeouts')}
            result['evaluated_episodes'] = len(rows[name])
            write_json(directory / 'manifest.json', manifest)
        for seed in (131, 132):
            result = manifest['results'][f'candidate_{seed}']
            for reference in ('source', f'control_{seed}', 'wait_attack'):
                result['paired_vs_' + reference] = paired_gain(rows[f'candidate_{seed}'], rows[reference])
        manifest['status'] = 'complete'
    except TrainingStopped:
        manifest['status'] = 'stopped'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['weights_unchanged'] = hashes == {name: sha256(path) for name, path in paths.items()}
        manifest['banks_unchanged'] = bank_hashes == {
            side: sha256(directory / f'scenes_{side}.json') for side in banks}
        write_json(directory / 'manifest.json', manifest)
        control.close(manifest['status'])
        assert manifest['weights_unchanged'] and manifest['banks_unchanged']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--sampled-confirmation', action='store_true')
    args = parser.parse_args()
    if args.sampled_confirmation:
        confirm_sampling(args.run_dir.resolve())
        return
    run = args.run_dir.resolve()
    trial = read(run / 'manifest.json')
    assert trial['status'] in ('validation_not_passed', 'requires_independent_acceptance')
    source = Path(trial['source_model'])
    source_hash = sha256(source)
    prior = RL_DIR / 'runs/stage1_20261017_ppo_optimizer_factors_v1/post_training'
    prior_manifest = read(prior / 'manifest.json')
    assert prior_manifest['status'] == 'complete' and prior_manifest['weights_unchanged']
    assert source_hash == trial['source_model_sha256'] == prior_manifest['source_hash']
    bank = RL_DIR / 'runs/stage1_20261017_ppo_timing_inherit_v1/expanded_development'
    old = RL_DIR / 'runs/stage1_20261017_ppo_family_control_v1/post_training_v2'
    assert read(old / 'manifest.json')['hashes']['source'] == source_hash
    # This comparison has matched 64-battle controls only for these source trials.
    assert len(trial['trials']) == 2 and {t['seed'] for t in trial['trials']} == {131, 132}
    assert all(t['reward_version'] == 'melee_stage1_b' and len(t['rounds']) == 2
               and t['source_checkpoint_sha256'] == source_hash for t in trial['trials'])
    paths = {f'candidate_{t["seed"]}': Path(t['rounds'][-1]['checkpoint']) for t in trial['trials']}
    references = {f'control_{s}': RL_DIR / f'runs/stage1_20261017_ppo_clip_control_v1/melee_stage1_b_seed{s}/round1.zip'
                  for s in (131, 132)}
    reference_hashes = {name: sha256(path) for name, path in references.items()}
    assert all(prior_manifest['hashes'][k] == v for k, v in reference_hashes.items())
    hashes = {name: sha256(path) for name, path in paths.items()}
    directory = run / 'post_training'
    directory.mkdir(exist_ok=False)
    manifest = dict(status='running', weights_updated=False, hashes=hashes,
                    source_hash=source_hash, reference_hashes=reference_hashes,
                    actual_sampling_seed=4242, development_scene_seed_start=91000, results={})
    write_json(directory / 'manifest.json', manifest)
    control = TrainingControl(directory)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    try:
        for name, path in paths.items():
            seed = name.split('_')[-1]
            model = BattleBatchMaskablePPO.load(path, device='cpu')
            settings = next(t['ppo'] for t in trial['trials'] if t['seed'] == int(seed))
            assert model.battles_per_update == settings['battles_per_update']
            assert model.vf_coef == settings['value_loss_coefficient']
            assert model.max_grad_norm == settings['max_grad_norm']
            assert all(torch.isfinite(p).all() for p in model.policy.parameters())
            result = manifest['results'][name] = {}
            rows = {key: [] for key in ('deterministic', 'sampled', 'source', 'wait', 'control',
                                        'source_sampled', 'control_sampled')}
            evaluations = []
            for side in ('attacker', 'defender'):
                for mode, policy in (('sampled', 'stochastic'), ('deterministic', 'deterministic')):
                    reference = read(prior / f'control_{seed}_{mode}_{side}.json')
                    scenes = [r['scenario'] for r in reference['episodes']]
                    if mode == 'sampled':
                        assert scenes == validation_bank(side, 16, seed_start=91000)
                    current = run_evaluation(model, scenes, directory, f'{name}_{mode}_{side}', side, control, policy)
                    # Verify every group, not just the swordsman rows used by paired_gain.
                    assert [(r['scenario'], r['initial_obs_sha256']) for r in current['episodes']] == [
                        (r['scenario'], r['initial_obs_sha256']) for r in reference['episodes']]
                    result[f'{mode}_{side}'] = current['summary']
                    rows[mode].extend(current['episodes'])
                    evaluations.append(current)
                    if mode == 'sampled':
                        rows['control_sampled'].extend(reference['episodes'])
                        rows['source_sampled'].extend(read(old / f'source_sampled_{side}.json')['episodes'])
                    else:
                        rows['control'].extend(reference['episodes'])
                        rows['source'].extend(read(bank / f'v002_deterministic_{side}.json')['episodes'])
                        rows['wait'].extend(read(bank / f'wait_attack_{side}.json')['episodes'])
                    write_json(directory / 'manifest.json', manifest)
            result['expanded_wins'] = sum(r['win'] for r in rows['deterministic'] if r['group'] == 'equal/swordsman')
            for key in ('source', 'wait', 'control'):
                result['paired_vs_' + key] = paired_gain(rows['deterministic'], rows[key])
            for key in ('source_sampled', 'control_sampled'):
                result['sampled_paired_vs_' + key] = paired_gain(rows['sampled'], rows[key])
            result['protocol_totals'] = {key: sum(r[key] for r in evaluations)
                for key in ('protocol_errors', 'fallbacks', 'invalid_actions', 'truncated', 'timeouts')}
            result['evaluated_episodes'] = sum(len(r['episodes']) for r in evaluations)
            write_json(directory / 'manifest.json', manifest)
        manifest['status'] = 'complete'
    except TrainingStopped:
        manifest['status'] = 'stopped'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['weights_unchanged'] = (hashes == {name: sha256(path) for name, path in paths.items()}
            and sha256(source) == source_hash
            and reference_hashes == {name: sha256(path) for name, path in references.items()})
        write_json(directory / 'manifest.json', manifest)
        control.close(manifest['status'])
        assert manifest['weights_unchanged']


if __name__ == '__main__':
    main()
