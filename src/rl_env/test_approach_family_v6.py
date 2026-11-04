"""Check the new placement expression and all inherited policy boundaries."""
import json
from pathlib import Path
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
    assert all(72000 <= row['seed'] < 74000 for row in scope['decisions'])
    pool = Path(scope['pool_file'])
    assert sha256(pool) == scope['pool_sha256']
    data = np.load(pool)
    obs = torch.as_tensor(data['observations'])
    masks = torch.as_tensor(data['masks'], dtype=torch.bool)
    source = RL_DIR / 'ppo_fheroes2_baseline_v002.zip'
    original_hash = sha256(source)
    model = BattleBatchMaskablePPO.load(source, device='cpu')
    foundation = {n: p.detach().clone() for n,p in model.policy.named_parameters()}

    def probabilities(inputs=obs, action_masks=masks):
        with torch.no_grad():
            return torch.cat([model.policy.get_distribution(inputs[i:i+32], action_masks=action_masks[i:i+32]).distribution.probs
                              for i in range(0,len(inputs),32)])

    original = probabilities()
    migrate_contact_value_policy(model, version)
    network = model.policy.mlp_extractor
    migrated = probabilities()
    # Existing v5 family normalization also rounds float32 probabilities by 1.5e-7.
    assert torch.allclose(original, migrated, atol=2e-7, rtol=1e-7)
    assert torch.equal(original.argmax(1), migrated.argmax(1))
    assert all(torch.equal(p, foundation[n]) for n,p in model.policy.named_parameters() if n in foundation)
    freeze_inherited_contact_weights(model)
    assert {n for n,p in model.policy.named_parameters() if p.requires_grad} == {
        'mlp_extractor.contact_gain','mlp_extractor.contact_alignment'}
    with torch.no_grad():
        network.contact_gain.fill_(1)
        network.contact_alignment.fill_(1)
    calibrated = probabilities()
    with torch.no_grad():
        network.approach_prior_scale.zero_()
    frozen = freeze_inherited_contact_weights(model, approach_family=True, freeze_alignment=True)
    dimensions = 9 if version == 'approach_family_v7' else 6
    scalars = 132 + 66 * dimensions
    assert sum(p.numel() for p in model.policy.parameters() if p.requires_grad) == scalars
    eligible, sides, skip, move, features = network.approach_features(obs)
    assert features.shape == (len(obs),MAX_ACTIONS,dimensions) and torch.isfinite(features).all()
    assert [(eligible & (sides==s)).sum().item() for s in (0,1)] == [104,48]
    initialized = probabilities()
    assert torch.equal(initialized[~eligible], calibrated[~eligible])
    for i in eligible.nonzero().flatten().tolist():
        assert torch.allclose(initialized[i,skip[i]].sum(), torch.tensor(.5),atol=1e-7)
        p = initialized[i,move[i]]
        assert torch.allclose(p, torch.full_like(p,.5/len(p)),atol=1e-7)
        assert len(torch.unique(features[i,move[i]],dim=0)) == move[i].sum()

    # A distance square can rank a middle margin above both ends, unlike a line.
    interior = None
    for i in (eligible & (sides==0)).nonzero().flatten().tolist():
        margins, indices = torch.unique(features[i,move[i],1],sorted=True), move[i].nonzero().flatten()
        if len(margins)>=3:
            interior=(i,indices,margins[0],margins[len(margins)//2],margins[-1])
            break
    assert interior
    i,indices,low,middle,high=interior
    with torch.no_grad():
        network.approach_move_weights[0,1]=2*middle
        network.approach_move_weights[0,3]=-1
        p=probabilities(obs[i:i+1],masks[i:i+1])[0]
        at=lambda margin: p[indices[features[i,indices,1]==margin]][0]
        assert at(middle)>at(low) and at(middle)>at(high)
        network.approach_move_weights.zero_()

    # Two previously identical destinations can now learn different scores.
    groups={}
    for k in indices.tolist():
        groups.setdefault(tuple(features[i,k,:3].tolist()),[]).append(k)
    pair=next(g[:2] for g in groups.values() if len(g)>1)
    a,b=pair
    values_before=model.policy.predict_values(obs).detach().clone()
    for _ in range(5):
        distribution=model.policy.get_distribution(obs[i:i+1],action_masks=masks[i:i+1]).distribution
        p=distribution.probs[0]
        loss=-torch.log(p[b]/(p[a]+p[b]))-.1*distribution.log_prob(torch.tensor([b])).mean()
        model.policy.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert network.approach_move_weights.grad[0,4:6].abs().sum()>0
        assert network.approach_move_weights.grad[1].count_nonzero()==0
        assert network.approach_family_attacker.weight.grad.abs().sum()>0
        assert network.approach_family_defender.weight.grad is None
        assert network.approach_prior_scale.grad is None
        model.policy.optimizer.step()
    learned=probabilities()
    assert learned[i,b]>learned[i,a]
    untouched=~eligible | (sides==1)
    assert torch.equal(learned[untouched],initialized[untouched])
    assert torch.equal(values_before,model.policy.predict_values(obs))
    assert all(torch.equal(v,dict(model.policy.named_parameters())[n]) for n,v in frozen.items())
    assert torch.isfinite(learned).all() and (learned[~masks]==0).all() and (learned[masks]>0).all()
    permutation=torch.arange(MAX_ACTIONS-1,-1,-1)
    reordered=obs[i:i+1].clone()
    rows=reordered[:,ACTION_OFFSET:].reshape(1,MAX_ACTIONS,ACTION_FEATURES)
    rows.copy_(rows[:,permutation].clone())
    permuted=probabilities(reordered,masks[i:i+1,permutation])[0]
    assert torch.allclose(permuted,learned[i,permutation],atol=1e-7,rtol=1e-7)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint=Path(directory)/(version+'.zip')
        model.save(checkpoint)
        loaded=BattleBatchMaskablePPO.load(checkpoint,device='cpu')
        freeze_inherited_contact_weights(loaded,approach_family=True,freeze_alignment=True)
        assert loaded.policy.mlp_extractor.approach_prior_scale==0
        assert torch.equal(learned[i],loaded.policy.get_distribution(obs[i:i+1],action_masks=masks[i:i+1]).distribution.probs[0])
    assert sha256(source)==original_hash
    print(f'PASS: {version} zero migration, uniform start, {scalars} scalars, direction learning/interior distance, frozen foundation/contact/critic/prior, scope/side isolation, full mask, candidate permutation, reload; training-only saved observations')


if __name__=='__main__':
    main()
