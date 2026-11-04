"""Scope, migration, gradients and reload must preserve all out-of-scope logits."""
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from train_value_ppo import ROOT,SOURCE
from train_curriculum import BattleBatchMaskablePPO,sha256
from vt2_observation import encode_observation,action_masks
from swordsman_contact_policy import migrate,SwordsmanContactNetworks


def main():
    torch.set_num_threads(1)
    path=ROOT/'seed351/value_warm.zip'; digest=sha256(path)
    model=BattleBatchMaskablePPO.load(path,device='cpu')
    original={n:p.detach().clone() for n,p in model.policy.named_parameters()}
    groups={}
    with gzip.open(ROOT/'351_train_states.jsonl.gz','rt',encoding='utf-8') as stream:
        metadata=json.loads((ROOT/'351_train_episodes.json').read_text(encoding='utf-8'))
        for line in stream:
            row=json.loads(line); s=row['state']; group=metadata[row['episode']]['group']
            contact=any(a['type']=='ATTACK' and a.get('move_cell',-1)<0 for a in s['valid_actions'])
            key=(group,contact)
            if key not in groups: groups[key]=s
    assert ('equal/swordsman',True) in groups and any(g=='equal/peasant' for g,c in groups)
    states=list(groups.values()); obs=torch.from_numpy(np.stack([encode_observation(s) for s in states])); masks=np.stack([action_masks(s) for s in states])
    with torch.no_grad(): before=model.policy.get_distribution(obs,action_masks=masks).distribution.probs.clone()
    migrate(model)
    assert len(model.policy.optimizer.param_groups[0]['params']) == sum(p.requires_grad for p in model.policy.parameters())
    with torch.no_grad():
        after=model.policy.get_distribution(obs,action_masks=masks).distribution.probs
        assert torch.equal(before,after)
        context,rows=model.policy.mlp_extractor.features(obs); scope=SwordsmanContactNetworks.scope(context,rows)
        for i,((group,contact),s) in enumerate(groups.items()): assert bool(scope[i])==(group.endswith('/swordsman') and contact)
        base=model.policy.mlp_extractor.score(context,rows).clone()
    optimizer=torch.optim.Adam([p for p in model.policy.parameters() if p.requires_grad],lr=.001)
    loss=-model.policy.get_distribution(obs,action_masks=masks).distribution.probs[:,0].clamp_min(1e-20).log().mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        now=model.policy.get_distribution(obs,action_masks=masks).distribution.probs
        assert torch.equal(before[~scope],now[~scope])
        assert not torch.equal(before[scope],now[scope])
        assert torch.equal(base[~scope],model.policy.mlp_extractor.score(context,rows)[~scope])
    for n,p in model.policy.named_parameters():
        if 'mlp_extractor.context_net' in n or 'mlp_extractor.scorer' in n: assert torch.equal(p,original[n])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'model.zip'; model.save(p); reloaded=BattleBatchMaskablePPO.load(p,device='cpu')
        with torch.no_grad(): assert torch.equal(now,reloaded.policy.get_distribution(obs,action_masks=masks).distribution.probs)
        assert all(not p.requires_grad for n,p in reloaded.policy.named_parameters() if 'mlp_extractor.context_net' in n or 'mlp_extractor.scorer' in n)
    assert sha256(path)==digest
    print('PASS: scope, exact initial distribution, isolated gradients, outside probabilities and reload')


if __name__=='__main__': main()
