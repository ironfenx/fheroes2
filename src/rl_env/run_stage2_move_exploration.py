"""Run the fixed-budget, matched MOVE exploration protocol next to this file."""
import argparse
import copy
from datetime import datetime
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from audit_stage2_opening_credit import analyze
from candidate_policy import migrate_move_exploration_policy
from train_curriculum import BattleBatchMaskablePPO, EXE, RL_DIR, TrainingLog, evaluate, sha256, write_json
from train_stage2 import perspective_scenes, scene_bank, select_training_scenes, train_update


SOURCE = RL_DIR / 'runs/stage2_20261018_pureppo_staged_advanced_v1/latest.zip'


def evaluate_all(model, root, name):
    result = {}
    advanced = scene_bank(58_000_000, 160, 'advanced')
    basic = select_training_scenes(scene_bank(58_500_000, 160, 'consolidation'),
                                   ['dummy/peasant', 'dummy/swordsman', 'equal/peasant', 'equal/swordsman'])
    target = select_training_scenes(scene_bank(59_000_000, 256, 'base'), ['swordsmen_peasants'])
    for bank, scenes in (('advanced', advanced), ('basic', basic), ('target', target)):
        for side in (('defender',) if bank == 'target' else ('attacker', 'defender')):
            for decoding in ('deterministic', 'stochastic'):
                key = f'{bank}_{side}_{decoding}'
                with torch.random.fork_rng(devices=[]):
                    scored = evaluate(model, perspective_scenes(scenes, side), root, f'{name}_{key}',
                        policy=decoding, agent_side=side, diagnostics=True, reward_version='melee_v2')
                result[key] = scored
                print(f'{name}/{key}: ' + str({k: v['wins'] for k, v in scored['summary'].items()}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.WARNING)
    inputs = [SOURCE, EXE, RL_DIR / 'ppo_fheroes2_baseline_v001.zip', RL_DIR / 'ppo_fheroes2_baseline_v002.zip',
              Path(__file__), RL_DIR / 'candidate_policy.py', RL_DIR / 'audit_stage2_opening_credit.py',
              RL_DIR / 'train_ppo.py', RL_DIR / 'train_stage2.py', RL_DIR / 'train_curriculum.py',
              RL_DIR / 'runs/stage2_20261020_move_exploration_protocol.md']
    hashes = {str(p): sha256(p) for p in inputs}
    manifest = dict(status='running', started=datetime.now().isoformat(), input_sha256=hashes,
        protocol=str(inputs[-1]), training_budget=1024, evaluation_budget=5440, runs=[])
    write_json(root / 'manifest.json', manifest)
    try:
        for seed in (1911, 1912):
            for arm in ('control', 'spread'):
                directory = root / f'{arm}_{seed}'
                directory.mkdir()
                model = BattleBatchMaskablePPO.load(SOURCE, device='cpu')
                if arm == 'spread':
                    with torch.random.fork_rng(devices=[]):
                        migrate_move_exploration_policy(model)
                model.set_random_seed(seed)
                record = dict(seed=seed, arm=arm, updates=[])
                for index in range(2):
                    captured = {}
                    previous = SimpleNamespace(policy=copy.deepcopy(model.policy), gamma=model.gamma, gae_lambda=model.gae_lambda)
                    class Capture(TrainingLog):
                        def _on_rollout_end(self):
                            buf = self.model.rollout_buffer
                            assert buf.full and not buf.generator_ready and buf.n_envs == 1
                            captured.update({name: getattr(buf, name).copy() for name in (
                                'observations', 'actions', 'action_masks', 'rewards', 'values', 'log_probs',
                                'returns', 'advantages', 'episode_starts')})
                            captured['rows'] = self.rows.copy()
                            np.savez_compressed(directory / f'batch{index}.npz',
                                **{k: v for k, v in captured.items() if k != 'rows'})
                    scenes = select_training_scenes(scene_bank(57_000_000 + index * 100_000, 256, 'base'),
                                                    ['swordsmen_peasants'])
                    with patch('train_stage2.TrainingLog', Capture):
                        training = train_update(model, directory, 'defender', index, scenes, 3e-4, .01, 'melee_v2')
                    audit = analyze(previous, model, captured, captured.pop('rows'), scenes)
                    write_json(directory / f'audit{index}.json', audit)
                    model.save(directory / f'update{index}.zip')
                    record['updates'].append(dict(training=training,
                        audit={k: v for k, v in audit.items() if k != 'openings'}))
                    print(f'{arm}/{seed}/update{index}: compact samples={audit["compact_actual_samples"]}, '
                          f'expected={audit["compact_expected_samples"]:.2f}, wins={training["wins"]}', flush=True)
                record['checkpoint'] = str(directory / 'update1.zip')
                record['checkpoint_sha256'] = sha256(Path(record['checkpoint']))
                manifest['runs'].append(record)
                write_json(root / 'manifest.json', manifest)
        source = BattleBatchMaskablePPO.load(SOURCE, device='cpu')
        manifest['source_evaluation'] = evaluate_all(source, root, 'source')
        write_json(root / 'manifest.json', manifest)
        for record in manifest['runs']:
            model = BattleBatchMaskablePPO.load(record['checkpoint'], device='cpu')
            record['evaluation'] = evaluate_all(model, root, f'{record["arm"]}_{record["seed"]}')
            write_json(root / 'manifest.json', manifest)
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['finished'] = datetime.now().isoformat()
        manifest['inputs_unchanged'] = all(sha256(Path(p)) == h for p, h in hashes.items())
        write_json(root / 'manifest.json', manifest)
        assert manifest['inputs_unchanged']


if __name__ == '__main__':
    main()
