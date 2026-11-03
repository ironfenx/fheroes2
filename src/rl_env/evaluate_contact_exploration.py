"""Diagnostic only: frozen weights, full legal support, contact logit scaling."""
import argparse
from collections import Counter, defaultdict
import json
import logging
from pathlib import Path

import numpy as np
import torch

from analyze_contact_choices import phase_of, scaled_probabilities
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from train_stage1 import paired_gain, run_evaluation, validation_bank
from training_control import TrainingControl
from vt2_observation import ACTION_OFFSET


class ContactSampling:
    def __init__(self, model, scale):
        self.model, self.scale = model, scale
        self.rows = []

    def predict(self, observation, action_masks, deterministic=False):
        assert not deterministic
        x = np.asarray(observation)
        assert x.ndim == 1
        phase, _ = phase_of(x)
        scale = 1. if phase == 'approach' else self.scale
        self.model.policy.set_training_mode(False)
        with torch.no_grad():
            mask = torch.as_tensor(action_masks, dtype=torch.bool).reshape(1, -1)
            dist = self.model.policy.get_distribution(torch.as_tensor(x).unsqueeze(0), action_masks=mask).distribution
            p = scaled_probabilities(dist.logits, mask, scale)
            action = torch.distributions.Categorical(probs=p).sample()
        index = int(action.item())
        assert action_masks[index]
        features = x[ACTION_OFFSET:].reshape(256, 16)
        kind = ('SKIP', 'MOVE', 'ATTACK')[int(features[index, 1:4].argmax())]
        self.rows.append(dict(phase=phase, action=kind,
            probabilities={k: float(p[0, features[:, j] > 0].sum())
                           for j, k in enumerate(('SKIP', 'MOVE', 'ATTACK'), 1)}))
        return np.array(index), None

    def summary(self):
        groups = defaultdict(list)
        for row in self.rows:
            groups[row['phase']].append(row)
        return {phase: dict(samples=len(rows), actions=dict(Counter(r['action'] for r in rows)),
            family_probability_mean={k: float(np.mean([r['probabilities'][k] for r in rows]))
                                     for k in ('SKIP', 'MOVE', 'ATTACK')}) for phase, rows in groups.items()}


def self_check(model):
    with np.load('runs/stage1_20261018_contact_signal_source_v1/seed141/batch.npz') as data:
        obs = data['observations'].reshape(-1, data['observations'].shape[-1])[:64].copy()
        masks = data['masks'].reshape(-1, 256)[:64].copy()
    rng = torch.get_rng_state()
    try:
        for x, mask in zip(obs, masks):
            before = torch.get_rng_state()
            expected = model.predict(x, action_masks=mask, deterministic=False)[0]
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            actual = ContactSampling(model, 1.).predict(x, mask)[0]
            assert int(actual) == int(expected) and torch.equal(torch.get_rng_state(), after)
        for x, mask in zip(obs, masks):
            if phase_of(x)[0] != 'approach':
                continue
            before = torch.get_rng_state()
            expected = ContactSampling(model, 1.).predict(x, mask)[0]
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            actual = ContactSampling(model, .1).predict(x, mask)[0]
            assert int(actual) == int(expected) and torch.equal(torch.get_rng_state(), after)
    finally:
        torch.set_rng_state(rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(exist_ok=False)
    source = Path('ppo_fheroes2_baseline_v002.zip').resolve()
    source_hash = sha256(source)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    model = BattleBatchMaskablePPO.load(source, device='cpu')
    before = {k: v.clone() for k, v in model.policy.state_dict().items()}
    self_check(model)
    banks = {side: [r for r in validation_bank(side, 64, seed_start=17190000)
                    if r['group'] == 'equal/swordsman'] for side in ('attacker', 'defender')}
    regression = {side: [r for r in validation_bank(side, 16, seed_start=17200000)
                         if r['group'].startswith(('advantage/', 'dummy/'))] for side in banks}
    bank_hashes = {}
    for name, sides in (('swordsman', banks), ('regression', regression)):
        for side, bank in sides.items():
            path = directory / f'{name}_{side}_bank.json'
            write_json(path, bank)
            bank_hashes[path.name] = sha256(path)
    manifest = dict(status='running', source=str(source), source_sha256=source_hash,
        weights_updated=False, diagnostic_only=True, actual_sampling_seed=4242,
        conditions={'source': 1., 'contact_scale03': .3, 'contact_scale01': .1},
        bank_hashes=bank_hashes, self_check_passed=True, results={},
        limitation='Exploration feasibility only; no training, publication or sealed acceptance. '
                   'Different actions change engine RNG consumption; matched initial states are not matched future damage.')
    write_json(directory / 'manifest.json', manifest)
    control = TrainingControl(directory)
    all_rows = {}
    try:
        for name, scale in manifest['conditions'].items():
            result = manifest['results'][name] = {}
            all_rows[name] = []
            for bank_name, sides in (('swordsman', banks), ('regression', regression)):
                for side, bank in sides.items():
                    wrapper = ContactSampling(model, scale)
                    key = f'{name}_{bank_name}_{side}'
                    evaluation = run_evaluation(wrapper, bank, directory, key, side, control, 'stochastic')
                    if name != 'source':
                        reference = json.loads((directory / f'source_{bank_name}_{side}.json').read_text(encoding='utf-8'))
                        assert [(r['scenario'], r['initial_obs_sha256']) for r in evaluation['episodes']] == [
                            (r['scenario'], r['initial_obs_sha256']) for r in reference['episodes']]
                    result[f'{bank_name}_{side}'] = dict(summary=evaluation['summary'], phases=wrapper.summary(),
                        errors={k: evaluation[k] for k in ('protocol_errors', 'fallbacks', 'invalid_actions', 'truncated', 'timeouts')})
                    with (directory / f'{key}_choices.jsonl').open('x', encoding='utf-8') as stream:
                        for row in wrapper.rows:
                            stream.write(json.dumps(row) + '\n')
                    all_rows[name].extend(evaluation['episodes'])
                    write_json(directory / 'manifest.json', manifest)
            result['swordsman_wins'] = sum(r['win'] for r in all_rows[name] if r['group'] == 'equal/swordsman')
            result['episodes'] = len(all_rows[name])
            if name != 'source':
                result['paired_vs_source'] = paired_gain(all_rows[name], all_rows['source'])
            write_json(directory / 'manifest.json', manifest)
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['weights_unchanged'] = (sha256(source) == source_hash and
            all(torch.equal(v, model.policy.state_dict()[k]) for k, v in before.items()))
        manifest['banks_unchanged'] = bank_hashes == {name: sha256(directory / name) for name in bank_hashes}
        write_json(directory / 'manifest.json', manifest)
        control.close(manifest['status'])
        assert manifest['weights_unchanged'] and manifest['banks_unchanged']


if __name__ == '__main__':
    main()
