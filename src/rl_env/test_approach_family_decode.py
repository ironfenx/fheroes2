"""Check deterministic factor decoding against the unchanged masked categorical."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from candidate_policy import migrate_contact_value_policy
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from train_stage1 import freeze_inherited_contact_weights
from vt2_observation import ACTION_OFFSET, ACTION_FEATURES, MAX_ACTIONS


def main(version='approach_family_v6'):
    torch.set_num_threads(1)
    scope = json.loads((RL_DIR / 'runs/stage1_20261010_approach_rank_win_mc_v1_training_scope_geometry/scope.json').read_text())
    pool = Path(scope['pool_file'])
    assert sha256(pool) == scope['pool_sha256']
    assert all(72000 <= x['seed'] < 74000 for x in scope['decisions'])
    data = np.load(pool)
    obs = torch.as_tensor(data['observations'])
    masks = torch.as_tensor(data['masks'], dtype=torch.bool)
    source = RL_DIR / 'ppo_fheroes2_baseline_v002.zip'
    source_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device='cpu')
    migrate_contact_value_policy(model, version)
    policy, net = model.policy, model.policy.mlp_extractor
    assert not policy.approach_family_decode
    with torch.no_grad():
        net.approach_prior_scale.zero_()
        net.contact_gain.fill_(1)
        net.contact_alignment.fill_(1)
    frozen = freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True)
    assert sum(p.numel() for p in policy.parameters() if p.requires_grad) == (726 if version == 'approach_family_v7' else 528)
    eligible, side, skip, move, _ = net.approach_features(obs)

    def check(inputs=obs, action_masks=masks):
        with torch.no_grad():
            policy.approach_family_decode = False
            old = policy.get_distribution(inputs, action_masks)
            p = old.distribution.probs.clone()
            candidates = policy._predict(inputs, True, action_masks)
            torch.manual_seed(413)
            sampled_old, values_old, log_old = policy(inputs, False, action_masks)
            policy.approach_family_decode = True
            assert torch.equal(p, policy.get_distribution(inputs, action_masks).distribution.probs)
            torch.manual_seed(413)
            sampled, values, log_prob = policy(inputs, False, action_masks)
            assert torch.equal(sampled, sampled_old) and torch.equal(values, values_old) and torch.equal(log_prob, log_old)
            actions = policy._predict(inputs, True, action_masks)
            e, _, s, m, _ = net.approach_features(inputs)
            for i in range(len(inputs)):
                assert action_masks[i, actions[i]]
                if e[i]:
                    s_i, m_i = s[i] & action_masks[i], m[i] & action_masks[i]
                    if s_i.any() and m_i.any():
                        family = m_i if p[i, m_i].sum() > p[i, s_i].sum() + 1e-6 else s_i
                        assert actions[i] == p[i].masked_fill(~family, -1).argmax()
                        continue
                assert actions[i] == candidates[i]
            forward_actions, forward_values, forward_log = policy(inputs, True, action_masks)
            assert torch.equal(actions, forward_actions) and torch.equal(forward_values, values)
            assert torch.equal(forward_log, policy.evaluate_actions(inputs, actions, action_masks)[1])
            return p, candidates, actions

    _, _, balanced = check()
    assert skip[eligible].gather(1, balanced[eligible, None]).all()
    with torch.no_grad():
        for head in (net.approach_family_attacker, net.approach_family_defender):
            head.bias[0] = .4
    p, candidates, actions = check()
    assert skip[eligible].gather(1, candidates[eligible, None]).all()
    assert move[eligible].gather(1, actions[eligible, None]).all()
    i = int(eligible.nonzero()[0])
    with torch.no_grad():
        net.approach_move_weights[:, 4] = .37
        net.approach_move_weights[:, 5] = -.23
    partial = masks.clone()
    partial[i, move[i].nonzero()[0]] = False
    check(action_masks=partial)
    _, _, actions = check()
    perm = torch.arange(MAX_ACTIONS - 1, -1, -1)
    reordered = obs[i:i+1].clone()
    rows = reordered[:, ACTION_OFFSET:].reshape(1, MAX_ACTIONS, ACTION_FEATURES)
    rows.copy_(rows[:, perm].clone())
    _, _, reordered_actions = check(reordered, masks[i:i+1, perm])
    assert perm[reordered_actions[0]] == actions[i]
    model.policy_kwargs['approach_family_decode'] = True
    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / 'decode.zip'
        model.save(checkpoint)
        loaded = BattleBatchMaskablePPO.load(checkpoint, device='cpu')
        assert loaded.policy.approach_family_decode
        assert loaded.policy._get_constructor_parameters()['approach_family_decode']
        with torch.no_grad():
            assert torch.equal(actions, loaded.policy._predict(obs, True, masks))
    assert all(torch.equal(p, dict(policy.named_parameters())[n]) for n, p in frozen.items())
    for args in ([], ['--policy-version', 'approach_family_v5', '--contact-only', '--freeze-contact-alignment'],
                 ['--policy-version', version, '--contact-only']):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / 'unused'
            result = subprocess.run([sys.executable, str(RL_DIR / 'train_stage1.py'),
                '--run-dir', str(directory), '--approach-family-decode', *args], capture_output=True, text=True)
            assert result.returncode == 2 and not directory.exists(), result.stderr
    assert sha256(source) == source_hash
    print('PASS: family mass then candidate, balanced ties SKIP, dual-side scope, partial legal masks, unchanged probabilities/stochastic rollout/value/logprob, deterministic forward logprob, permutation, saved flag and old checkpoint default, CLI rejects invalid modes; existing training observations only')


if __name__ == '__main__':
    main()
