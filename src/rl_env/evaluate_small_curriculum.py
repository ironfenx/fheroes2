"""Frozen, matched development evaluation of the precommitted small-count PPO trial."""
import argparse
from datetime import datetime
import json
import logging
from pathlib import Path

import torch

from evaluate_contact_exploration import ContactSampling
from train_curriculum import EXE, BattleBatchMaskablePPO, sha256, write_json
from train_stage1 import paired_gain, run_evaluation, scene_bank, soften_actor
from training_control import TrainingControl, TrainingStopped


def identity(rows):
    return [(r['scenario'], r['initial_obs_sha256'], r['layout_sha256'], r['agent_side'])
            for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, default=18200000)
    parser.add_argument('--reference-run', type=Path,
                        help='Matched unsoftened course, final checkpoints of seeds151/152')
    parser.add_argument('--initial-logit-scale', type=float, default=1.,
                        help='Also evaluate the frozen transformed source before PPO')
    args = parser.parse_args()
    if not 0 < args.initial_logit_scale <= 1:
        parser.error('Initial logit scale must be in (0, 1]')
    run = args.run_dir.resolve()
    trial = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    assert trial['status'] in ('validation_not_passed', 'requires_independent_acceptance')
    assert {t['seed'] for t in trial['trials']} == {151, 152}
    assert all(len(t['rounds']) == 2 and t['reward_version'] == 'melee_stage1_b'
               for t in trial['trials'])
    paths = {'source': Path(trial['source_model'])}
    if args.initial_logit_scale != 1.:
        assert trial['arguments']['actor_logit_scale'] == args.initial_logit_scale
        paths['softened_source'] = paths['source']
    if args.reference_run:
        reference = json.loads((args.reference_run / 'manifest.json').read_text(encoding='utf-8'))
        assert reference['source_model_sha256'] == trial['source_model_sha256']
        assert reference['executable_sha256'] == trial['executable_sha256']
        assert reference['arguments']['actor_logit_scale'] in (1., trial['arguments']['actor_logit_scale'])
        assert reference['arguments']['training_counts'] == trial['arguments']['training_counts']
        assert {t['seed'] for t in reference['trials']} == {151, 152}
        for t in reference['trials']:
            assert len(t['rounds']) == 2 and t['reward_version'] == 'melee_stage1_b'
            path = Path(t['rounds'][1]['checkpoint'])
            assert sha256(path) == t['rounds'][1]['checkpoint_sha256']
            paths[f"control_{t['seed']}"] = path
    paths.update({f"candidate_{t['seed']}": Path(t['rounds'][1]['checkpoint'])
                  for t in trial['trials']})
    hashes = {name: sha256(path) for name, path in paths.items()}
    for t in trial['trials']:
        assert hashes[f"candidate_{t['seed']}"] == t['rounds'][1]['checkpoint_sha256']
    assert hashes['source'] == trial['source_model_sha256']
    assert sha256(EXE) == trial['executable_sha256']
    directory = run / 'small_development'
    directory.mkdir(exist_ok=False)
    banks = {side: [r for r in scene_bank('equal', side, 256, args.seed_start, 1939,
                                         counts=(1, 2, 3, 4, 6, 8))
                    if r['group'] == 'equal/swordsman']
             for side in ('attacker', 'defender')}
    assert all(len(bank) == 128 for bank in banks.values())
    for side, bank in banks.items():
        write_json(directory / f'scenes_{side}.json', bank)
    bank_hashes = {side: sha256(directory / f'scenes_{side}.json') for side in banks}
    manifest = dict(status='running', started=datetime.now().isoformat(), hashes=hashes,
                    evaluator_sha256=sha256(Path(__file__)),
                    bank_hashes=bank_hashes, executable_sha256=sha256(EXE), weights_updated=False,
                    development_seed_start=args.seed_start, counts=[1, 2, 3, 4, 6, 8],
                    initial_logit_scale=args.initial_logit_scale,
                    reference_run=str(args.reference_run.resolve()) if args.reference_run else None,
                    actual_sampling_seed=4242, per_side=128, results={})
    write_json(directory / 'manifest.json', manifest)
    control = TrainingControl(directory)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    rows = {}
    try:
        for name, path in paths.items():
            model = BattleBatchMaskablePPO.load(path, device='cpu')
            if name == 'softened_source':
                soften_actor(model, args.initial_logit_scale)
            assert all(torch.isfinite(p).all() for p in model.policy.parameters())
            original = {k: v.clone() for k, v in model.policy.state_dict().items()}
            result = manifest['results'][name] = {}
            for mode in ('deterministic', 'stochastic'):
                episodes, evaluations = [], []
                for side, bank in banks.items():
                    evaluated = ContactSampling(model, 1.) if mode == 'stochastic' else model
                    current = run_evaluation(evaluated, bank, directory, f'{name}_{mode}_{side}',
                                             side, control, mode)
                    if mode == 'stochastic':
                        write_json(directory / f'{name}_{mode}_{side}_choices.json', evaluated.rows)
                        result[f'{mode}_{side}_phases'] = evaluated.summary()
                    if name != 'source':
                        reference = json.loads((directory / f'source_{mode}_{side}.json').read_text(encoding='utf-8'))
                        assert identity(current['episodes']) == identity(reference['episodes'])
                    result[f'{mode}_{side}'] = current['summary']
                    episodes.extend(current['episodes'])
                    evaluations.append(current)
                    write_json(directory / 'manifest.json', manifest)
                rows[name, mode] = episodes
                result[mode] = dict(wins=sum(r['win'] for r in episodes), battles=len(episodes),
                    protocol_totals={k: sum(r[k] for r in evaluations) for k in
                        ('protocol_errors', 'fallbacks', 'invalid_actions', 'truncated', 'timeouts')})
                if name != 'source':
                    result[mode]['paired_vs_source'] = paired_gain(episodes, rows['source', mode])
                if name.startswith('candidate_'):
                    for reference_name in ('softened_source', name.replace('candidate_', 'control_')):
                        if (reference_name, mode) in rows:
                            result[mode][f'paired_vs_{reference_name}'] = paired_gain(
                                episodes, rows[reference_name, mode])
                write_json(directory / 'manifest.json', manifest)
            assert all(torch.equal(v, original[k]) for k, v in model.policy.state_dict().items())
        manifest['status'] = 'complete'
    except (TrainingStopped, KeyboardInterrupt):
        manifest['status'] = 'stopped'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['finished'] = datetime.now().isoformat()
        manifest['weights_unchanged'] = hashes == {name: sha256(path) for name, path in paths.items()}
        manifest['banks_unchanged'] = bank_hashes == {
            side: sha256(directory / f'scenes_{side}.json') for side in banks}
        manifest['engine_unchanged'] = manifest['executable_sha256'] == sha256(EXE)
        write_json(directory / 'manifest.json', manifest)
        control.close(manifest['status'])
        assert manifest['weights_unchanged'] and manifest['banks_unchanged'] and manifest['engine_unchanged']


if __name__ == '__main__':
    # Identity must detect a changed scenario or layout even if observation hashes match.
    sample = dict(scenario={'seed': 1}, initial_obs_sha256='a', layout_sha256='b', agent_side='attacker')
    assert identity([sample]) != identity([dict(sample, layout_sha256='c')])
    assert identity([sample]) != identity([dict(sample, scenario={'seed': 2})])
    main()
