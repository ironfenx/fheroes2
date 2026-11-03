"""Zero migration, exact isolation, frozen weights and saved policy reload."""
from pathlib import Path
import tempfile
import numpy as np
import torch

from train_supervised import RL,tensors,logits
from train_curriculum import BattleBatchMaskablePPO,sha256
from contact_residual_policy import migrate,cached_logits


def main():
    torch.set_num_threads(1)
    source=RL/'runs/supervised_20261019_contact_v1/seed321/supervised_final.zip'
    digest=sha256(source)
    data=tensors(dict(np.load(source.parent.parent/'train.npz')))
    selected=((data['rows'][:,:,3]>0)&(data['rows'][:,:,8]==0)).any(1)
    idx=torch.cat([torch.where(selected)[0][:4],torch.where(~selected)[0][:4]])
    model=BattleBatchMaskablePPO.load(source,device='cpu')
    before=logits(model.policy,data,idx).detach()
    inherited={n:p.detach().clone() for n,p in model.policy.named_parameters()}
    migrate(model)
    assert torch.allclose(before,cached_logits(model.policy,data,idx),atol=1e-6)
    with torch.no_grad(): model.policy.mlp_extractor.contact_scorer[-1].bias.fill_(2)
    after=cached_logits(model.policy,data,idx).detach()
    movable=data['rows'][idx,:,2]>0
    assert torch.equal(before[4:],after[4:]) and torch.equal(before[movable],after[movable])
    assert (after[:4,0]>before[:4,0]).all()
    assert all(torch.equal(p,inherited[n]) for n,p in model.policy.named_parameters() if n in inherited)
    assert {n for n,p in model.policy.named_parameters() if p.requires_grad}=={n for n,_ in model.policy.named_parameters() if n.startswith('mlp_extractor.contact_scorer.')}
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'check.zip'; model.save(path)
        loaded=BattleBatchMaskablePPO.load(path,device='cpu')
        assert torch.equal(after,cached_logits(loaded.policy,data,idx))
    assert sha256(source)==digest
    print('PASS: zero migration, noncontact/MOVE isolation, frozen foundation and reload')


if __name__=='__main__': main()
