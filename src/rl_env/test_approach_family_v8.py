"""Check v8 tempo-conditioned family heads while retaining v7 policy boundaries."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from candidate_policy import migrate_contact_value_policy, ApproachFamilyV8CandidateNetworks
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from train_stage1 import configure_placement_phase, freeze_inherited_contact_weights
from vt2_observation import ACTION_FEATURES, ACTION_OFFSET, MAX_ACTIONS


def main():
    torch.set_num_threads(1)
    scope = json.loads((RL_DIR / 'runs/stage1_20261010_approach_rank_win_mc_v1_training_scope_geometry/scope.json').read_text())
    pool = Path(scope['pool_file'])
    assert sha256(pool) == scope['pool_sha256']
    data = np.load(pool)
    obs = torch.as_tensor(data['observations'])
    masks = torch.as_tensor(data['masks'], dtype=torch.bool)
    source = RL_DIR / 'ppo_fheroes2_baseline_v002.zip'
    source_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device='cpu')
    migrate_contact_value_policy(model, 'approach_family_v8', approach_value_residual=True)
    policy, net = model.policy, model.policy.mlp_extractor
    assert isinstance(net, ApproachFamilyV8CandidateNetworks)
    assert net.family_input_dim == 36 and net.move_input_dim == 33 * 9
    assert tuple(net.approach_family_attacker.weight.shape) == (2, 36)
    assert tuple(net.approach_family_defender.weight.shape) == (2, 36)
    assert policy.approach_value_residual
    assert all(torch.count_nonzero(p) == 0 for n, p in policy.named_parameters()
               if n.startswith(('approach_value_', 'mlp_extractor.approach_family_')))

    eligible, sides, skip, move, features = net.approach_features(obs)
    assert features.shape[2] == 9 and torch.isfinite(features).all()
    tempo = net.approach_tempo_features(obs)
    assert tempo.shape == (len(obs), 4) and torch.isfinite(tempo).all()
    assert [(eligible & (sides == s)).sum().item() for s in (0, 1)] == [104, 48]

    with torch.no_grad():
        net.contact_gain.fill_(1)
        net.contact_alignment.fill_(1)
        net.approach_prior_scale.zero_()
    policy.approach_family_decode = True
    model.policy_kwargs['approach_family_decode'] = True
    frozen = freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True,
                                              placement_only=True)
    _, phase = configure_placement_phase(model, True)
    assert phase['trainable_scalars'] == 830
    assert set(phase['trainable_parameters']) == {
        'mlp_extractor.approach_move_weights',
        'approach_value_attacker.weight', 'approach_value_attacker.bias',
        'approach_value_defender.weight', 'approach_value_defender.bias'}

    with torch.no_grad():
        probs = policy.get_distribution(obs, action_masks=masks).distribution.probs
        actions = policy._predict(obs, deterministic=True, action_masks=masks)
    assert (probs[~masks] == 0).all() and (probs[masks] > 0).all()
    assert torch.all(masks[torch.arange(len(obs)), actions])
    for i in eligible.nonzero().flatten().tolist():
        assert torch.allclose(probs[i, skip[i]].sum(), torch.tensor(.5), atol=1e-6)
        assert torch.allclose(probs[i, move[i]].sum(), torch.tensor(.5), atol=1e-6)

    # Candidate order must remain a pure permutation of the same categorical.
    i = int(eligible.nonzero()[0])
    permutation = torch.arange(MAX_ACTIONS - 1, -1, -1)
    reordered = obs[i:i + 1].clone()
    rows = reordered[:, ACTION_OFFSET:].reshape(1, MAX_ACTIONS, ACTION_FEATURES)
    rows.copy_(rows[:, permutation].clone())
    reordered_masks = masks[i:i + 1, permutation]
    with torch.no_grad():
        reordered_actions = policy._predict(reordered, deterministic=True, action_masks=reordered_masks)
    assert permutation[reordered_actions[0]] == actions[i]

    # The v8 family head is the only new side-specific path; the other side stays unchanged.
    with torch.no_grad():
        net.approach_family_attacker.bias[0] = .4
        after = policy.get_distribution(obs, action_masks=masks).distribution.probs
    assert not torch.equal(after[eligible & (sides == 0)], probs[eligible & (sides == 0)])
    assert torch.equal(after[eligible & (sides == 1)], probs[eligible & (sides == 1)])

    policy.approach_family_decode = True
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / 'v8.zip'
        model.save(checkpoint)
        loaded = BattleBatchMaskablePPO.load(checkpoint, device='cpu')
        assert loaded.policy.mlp_extractor.family_input_dim == 36
        assert loaded.policy.approach_family_decode
        assert loaded.policy.approach_value_residual
        with torch.no_grad():
            assert torch.equal(after, loaded.policy.get_distribution(obs, action_masks=masks).distribution.probs)
            assert torch.equal(policy.predict_values(obs), loaded.policy.predict_values(obs))

    assert sha256(source) == source_hash
    print('PASS: v8 tempo features finite, v7 geometry retained, 36-dim zero family migration, 830 placement freeze, value residual, side isolation, decode, legal mask, permutation, persistence')


if __name__ == '__main__':
    main()
