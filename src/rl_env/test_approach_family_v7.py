"""Check quadratic hex preferences and reuse the complete v6 policy/PPO boundaries."""
import json
from pathlib import Path

import numpy as np
import torch

from candidate_policy import migrate_contact_value_policy
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, sha256
from test_approach_family_v6 import main as policy_check
from test_approach_updates import main as update_check
from test_placement_schedule import main as phase_check
from test_approach_family_decode import main as decode_check


def main():
    torch.set_num_threads(1)
    evidence = RL_DIR / 'runs/stage1_20261011_approach_v6_family_decode_analysis_readonly_v1/geometry_evidence.json'
    assert sha256(evidence) == '953cf18aac3a3074e6631af2a362515de3842ffb8cf4f1d6dedfe10388dfc551'
    report = json.loads(evidence.read_text(encoding='utf-8'))
    pool = Path(report['pool'])
    assert sha256(pool) == report['pool_sha256']
    data = np.load(pool)
    obs = torch.as_tensor(data['observations'])
    masks = torch.as_tensor(data['masks'], dtype=torch.bool)
    model = BattleBatchMaskablePPO.load(RL_DIR / 'ppo_fheroes2_baseline_v002.zip', device='cpu')
    migrate_contact_value_policy(model, 'approach_family_v7')
    net = model.policy.mlp_extractor
    with torch.no_grad():
        net.approach_prior_scale.zero_()
        eligible, side, skip, move, features = net.approach_features(obs)
        assert torch.equal(features[:, :, 6:8], features[:, :, 4:6].square())
        assert torch.equal(features[:, :, 8], features[:, :, 4] * features[:, :, 5])
        for s in (0, 1):
            # Locate one actual training-state collinear triple for each side.
            triple = None
            for i in (eligible & (side == s)).nonzero().flatten().tolist():
                indices = move[i].nonzero().flatten().tolist()
                for a in indices:
                    for b in indices:
                        if b <= a or not torch.equal(features[i, a, :4], features[i, b, :4]):
                            continue
                        middle = (features[i, a, 4:6] + features[i, b, 4:6]) / 2
                        for c in indices:
                            if c not in (a, b) and torch.equal(features[i, a, :4], features[i, c, :4]) and torch.allclose(features[i, c, 4:6], middle, atol=1e-7, rtol=0):
                                triple = i, a, c, b
                                break
                        if triple:
                            break
                    if triple:
                        break
                if triple:
                    break
            assert triple
            i, a, c, b = triple
            u, v = features[i, c, 4:6]
            weights = net.approach_move_weights[s].reshape(33, 9)
            # -(du-u)^2 -(dv-v)^2, up to the shared constant.
            weights[0, 4:8] = torch.stack((2*u, 2*v, u.new_tensor(-1), u.new_tensor(-1)))
            p = model.policy.get_distribution(obs[i:i+1], action_masks=masks[i:i+1]).distribution.probs[0]
            assert p[c] > p[a] and p[c] > p[b]
            assert torch.allclose(p[skip[i]].sum(), torch.tensor(.5), atol=1e-7)
            net.approach_move_weights.zero_()
    print('PASS: nine geometry features, squared axes/cross term, actual dual-side training-state interior preference, unchanged family mass; no battle replay or experiment update')
    for check in (policy_check, update_check, phase_check, decode_check):
        check('approach_family_v7')


if __name__ == '__main__':
    main()
