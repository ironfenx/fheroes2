"""Real-engine reset-adapter and isolated PPO-update check."""
import argparse
from contextlib import ExitStack
import json
import logging
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from natural_contact import NaturalContactStart
from probe_natural_contact import digest
from train_curriculum import (BattleBatchMaskablePPO, TrainingLog, engine,
                              sha256, write_json, configure_chinese_tensorboard)
from train_stage1 import soften_actor, validation_bank
from training_control import TrainingControl
from vt2_observation import encode_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(exist_ok=False)
    source = Path('ppo_fheroes2_baseline_v002.zip').resolve()
    source_hash = sha256(source)
    torch.set_num_threads(1)
    logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    prefix = BattleBatchMaskablePPO.load(source, device='cpu')
    prefix.policy.set_training_mode(False)
    prefix.policy.requires_grad_(False)
    frozen = {k: v.clone() for k, v in prefix.policy.state_dict().items()}
    probe = Path('runs/stage1_20261018_natural_contact_v1')
    control = TrainingControl(directory)
    result = dict(status='running', source_sha256=source_hash, replayed=0)
    write_json(directory / 'manifest.json', result)
    try:
        for side in ('attacker', 'defender'):
            name = 'small_' + side
            rows = [json.loads(s) for s in (probe / f'{name}.jsonl').read_text(encoding='utf-8').splitlines()]
            with engine(probe / f'{name}_scenes.json', side, control, reward_version='melee_stage1_b') as base:
                wrapper = NaturalContactStart(base, prefix, directory / f'{side}_prefixes.jsonl')
                for row in rows:
                    rng = torch.get_rng_state().clone()
                    obs, info = wrapper.reset()
                    assert torch.equal(rng, torch.get_rng_state())
                    assert digest(obs) == row['boundary']['obs_sha256']
                    assert info['curriculum_prefix']['prefix_length'] == row['boundary']['prefix_actions']
                    for expected in row['trace'][row['boundary']['prefix_actions']:]:
                        assert digest(obs) == expected['obs_sha256']
                        mask = wrapper.action_masks()
                        index = int(prefix.predict(obs, action_masks=mask, deterministic=True)[0])
                        assert base._current_state['valid_actions'][index] == expected['action']
                        obs, reward, done, truncated, info = wrapper.step(index)
                        assert not truncated and reward == expected['reward'] and done == expected['done']
                        assert digest(obs) == expected['next_obs_sha256']
                    result['replayed'] += 1
        # An independent copy gets one actual PPO update; never the formal model.
        with ExitStack() as stack:
            file = directory / 'update_scenes.json'
            bank = validation_bank('defender', 4, 18420000, counts=(1, 2, 3, 4, 6, 8))
            write_json(file, bank)
            base = stack.enter_context(engine(file, 'defender', control, reward_version='melee_stage1_b'))
            wrapper = NaturalContactStart(base, prefix, directory / 'update_prefixes.jsonl')
            vec = DummyVecEnv([lambda: wrapper])
            stack.callback(vec.close)
            model = BattleBatchMaskablePPO.load(source, env=vec, device='cpu', seed=151,
                learning_rate=1e-4, ent_coef=.005)
            model.battles_per_update = 16
            soften_actor(model, .1)
            before = {k: v.clone() for k, v in model.policy.state_dict().items()}
            steps = model.num_timesteps
            updates = model._n_updates
            model.set_logger(configure_chinese_tensorboard(str(directory / 'tensorboard'), 'preflight'))
            stack.callback(model.logger.close)
            log = TrainingLog(directory / 'update_episodes.jsonl', 1, control)
            model.learn(total_timesteps=1, callback=log, reset_num_timesteps=False)
            changed = [k for k, v in model.policy.state_dict().items() if not torch.equal(v, before[k])]
            assert any(k.startswith('mlp_extractor.scorer.') for k in changed)
            assert any(k.startswith(('mlp_extractor.critic.', 'value_net.')) for k in changed)
            assert model._n_updates > updates and len(log.rows) >= 16
            starts = [json.loads(s) for s in (directory / 'update_prefixes.jsonl').read_text(encoding='utf-8').splitlines()]
            assert {r['eligible'] for r in starts} == {False, True}
            assert all(not r['prefix_length'] for r in starts if not r['eligible'])
            path = directory / 'isolated_updated.zip'
            model.save(path)
            loaded = BattleBatchMaskablePPO.load(path, device='cpu')
            torch.testing.assert_close(model.policy.state_dict(), loaded.policy.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(model.policy.optimizer.state_dict(), loaded.policy.optimizer.state_dict(), rtol=0, atol=0)
            obs = encode_observation(base._current_state)
            for deterministic in (True, False):
                rng = torch.get_rng_state()
                expected = model.predict(obs, action_masks=wrapper.action_masks(), deterministic=deterministic)[0]
                torch.set_rng_state(rng)
                actual = loaded.predict(obs, action_masks=wrapper.action_masks(), deterministic=deterministic)[0]
                np.testing.assert_array_equal(actual, expected)
            result.update(new_ppo_actions=model.num_timesteps - steps, completed_battles=len(log.rows),
                changed_parameters=changed, save_load_exact=True, passthrough_checked=True)
        result['status'] = 'passed'
    except BaseException as error:
        result.update(status='failed', error=repr(error))
        raise
    finally:
        result['prefix_unchanged'] = all(torch.equal(v, prefix.policy.state_dict()[k]) for k, v in frozen.items())
        result['source_unchanged'] = sha256(source) == source_hash
        write_json(directory / 'manifest.json', result)
        control.close(result['status'])
        assert result['source_unchanged'] and result['prefix_unchanged']


if __name__ == '__main__':
    main()
