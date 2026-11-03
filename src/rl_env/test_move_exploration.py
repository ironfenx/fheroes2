"""Check probability invariants, gradients, PPO logp, and model reload."""
from pathlib import Path
import tempfile

import numpy as np
import torch

from candidate_policy import MoveExplorationCandidateNetworks, migrate_move_exploration_policy
from train_curriculum import BattleBatchMaskablePPO, RL_DIR
from vt2_observation import ACTION_OFFSET


def main():
    torch.set_num_threads(1)
    x = torch.tensor([[2., 9., 1., -2.], [3., 0., -1., 2.]], requires_grad=True)
    moves = torch.tensor([[False, True, True, False], [False, False, False, False]])
    y = MoveExplorationCandidateNetworks.spread_moves(x, moves)
    p, q = x.softmax(1), y.softmax(1)
    torch.testing.assert_close(p[~moves], q[~moves])
    torch.testing.assert_close((p * moves).sum(1), (q * moves).sum(1))
    assert q[0, 2] > p[0, 2] and torch.equal(x[1], y[1])
    y.sum().backward()
    assert torch.isfinite(x.grad).all()
    path = RL_DIR / 'runs/stage2_20261020_opening_credit_v1/seed1901/batch.npz'
    with np.load(path) as batch:
        obs, masks = batch['observations'][:128, 0], batch['action_masks'][:128, 0].astype(bool)
    model = BattleBatchMaskablePPO.load(RL_DIR / 'runs/stage2_20261018_pureppo_staged_advanced_v1/latest.zip', device='cpu')
    old_parameters = {n: p.detach().clone() for n, p in model.policy.named_parameters()}
    optimizer = model.policy.optimizer.state_dict()
    tensor = torch.as_tensor(obs)
    with torch.no_grad():
        old = model.policy.get_distribution(tensor, action_masks=masks).distribution.probs.clone()
        values = model.policy.predict_values(tensor).clone()
    with torch.random.fork_rng(devices=[]):
        migrate_move_exploration_policy(model)
    assert all(torch.equal(p, old_parameters[n]) for n, p in model.policy.named_parameters())
    new_optimizer = model.policy.optimizer.state_dict()
    assert optimizer['param_groups'] == new_optimizer['param_groups']
    for key in optimizer['state']:
        for field, value in optimizer['state'][key].items():
            assert torch.equal(value, new_optimizer['state'][key][field])
    features = obs[:, ACTION_OFFSET:].reshape(-1, 256, 16)
    move_mask = features[:, :, 2] > 0
    with torch.no_grad():
        new = model.policy.get_distribution(tensor, action_masks=masks).distribution.probs.clone()
        torch.testing.assert_close(model.policy.predict_values(tensor), values, atol=0, rtol=0)
    torch.testing.assert_close(old[~move_mask], new[~move_mask], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close((old * torch.as_tensor(move_mask)).sum(1),
                               (new * torch.as_tensor(move_mask)).sum(1), atol=2e-6, rtol=2e-5)
    assert torch.equal(new[~torch.as_tensor(masks)], torch.zeros_like(new[~torch.as_tensor(masks)]))
    actions, _, logp = model.policy(tensor, action_masks=masks)
    _, evaluated, _ = model.policy.evaluate_actions(tensor, actions, action_masks=masks)
    torch.testing.assert_close(logp, evaluated)
    (-evaluated.mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.policy.parameters() if p.grad is not None)
    with tempfile.TemporaryDirectory() as directory:
        model.save(Path(directory) / 'model.zip')
        loaded = BattleBatchMaskablePPO.load(Path(directory) / 'model.zip', device='cpu')
        with torch.no_grad():
            actual = loaded.policy.get_distribution(tensor, action_masks=masks).distribution.probs
        torch.testing.assert_close(actual, new, atol=0, rtol=0)
    print('PASS: family mass, full mask, Adam inheritance, value, logp, gradients, save/reload')


if __name__ == '__main__':
    main()
