"""Finite follow-up: weight rare contact-wait labels without changing inference."""
import json
from datetime import datetime
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from supervised_policy import SupervisedCandidatePolicy
from train_supervised import RL, tensors, logits, accuracy, fresh, scenes, SpacesOnly
from train_curriculum import BattleBatchMaskablePPO, evaluate, sha256, write_json, EXE
from train_reference_supervised import bank_for

ROOT=RL/'runs/supervised_20261019_contact_weighted_v2'
SOURCE=RL/'runs/supervised_20261019_contact_v1'

def train(train_data, validation, seed):
    model=BattleBatchMaskablePPO(SupervisedCandidatePolicy, SpacesOnly(), seed=seed, learning_rate=3e-4,
        n_steps=1024,batch_size=128,n_epochs=6,battles_per_update=64,device='cpu',verbose=0)
    initial=fresh(seed)
    assert all(torch.equal(p,dict(initial.policy.named_parameters())[n]) for n,p in model.policy.named_parameters())
    directory=ROOT/f'seed{seed}'; directory.mkdir(); model.save(directory/'random_initial.zip')
    actor=list(model.policy.mlp_extractor.context_net.parameters())+list(model.policy.mlp_extractor.scorer.parameters())
    optimizer=torch.optim.Adam(actor,lr=3e-4); history=[]
    labels=train_data['label']; rows=train_data['rows']; counts=train_data['count']; weights=np.ones(len(labels),dtype=np.float32)
    for i,label in enumerate(labels):
        n=int(counts[i]); types=rows[i,:n,1:7].argmax(1)
        if int(label)==0 and (types==2).any(): weights[i]=12.0
    weight=torch.from_numpy(weights)
    assert 0<int((weights>1).sum())<len(weights)//10
    writer=SummaryWriter(str(directory/'tensorboard'))
    for epoch in range(40):
        losses=[]
        for batch in torch.randperm(len(labels)).split(128):
            score=logits(model.policy,train_data,batch)
            loss=torch.nn.functional.cross_entropy(score,train_data['label'][batch],reduction='none')
            loss=(loss*weight[batch]).mean()/weight[batch].mean()
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(actor,1); optimizer.step(); losses.append(float(loss.detach()))
        row=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=accuracy(model.policy,validation)); history.append(row)
        writer.add_scalar('监督学习/加权交叉熵',row['loss'],epoch+1)
        writer.add_scalar('监督学习/验证动作准确率',row['validation']['exact'],epoch+1)
        if (epoch+1)%5==0: print(seed,json.dumps(row),flush=True)
    writer.close()
    assert all(torch.equal(p,dict(initial.policy.named_parameters())[n]) for n,p in model.policy.named_parameters() if 'critic' in n or n.startswith('value_net'))
    model.save(directory/'supervised_final.zip')
    write_json(directory/'learning.json',dict(seed=seed,epochs=40,rare_weight=12,weighted_rows=int((weights>1).sum()),
        initial_validation=accuracy(initial.policy,validation),history=history,critic_trained=False,ppo_updates=0))
    return model

def main():
    torch.set_num_threads(1); ROOT.mkdir(exist_ok=False)
    train_data=tensors(dict(np.load(SOURCE/'train.npz'))); validation=tensors(dict(np.load(SOURCE/'validation.npz'))); test=tensors(dict(np.load(SOURCE/'test.npz')))
    frozen=[SOURCE/'train.npz',SOURCE/'validation.npz',SOURCE/'test.npz',EXE,
        RL/'ppo_fheroes2_baseline_v001.zip',RL/'ppo_fheroes2_baseline_v002.zip',
        RL/'train_contact_weighted.py',RL/'runs/supervised_20261019_weighted_protocol.md']
    hashes={str(p):sha256(p) for p in frozen}
    models={}; manifest=dict(status='running',started=datetime.now().isoformat(),source=str(SOURCE),models={},rare_weight=12,
        inputs_sha256=hashes,published=False,stage_promoted=False,critic_trained=False,ppo_updates=0)
    write_json(ROOT/'manifest.json',manifest)
    try:
        for seed in (321,322):
            model=train(train_data,validation,seed); models[str(seed)]=model
            manifest['models'][str(seed)]={'test':accuracy(model.policy,test)}; write_json(ROOT/'manifest.json',manifest)
        models['official_v002']=BattleBatchMaskablePPO.load(RL/'ppo_fheroes2_baseline_v002.zip',device='cpu')
        for label,model in models.items():
            directory=ROOT/f'eval_{label}'; directory.mkdir()
            for policy in ('deterministic','sampled'):
                for side in ('attacker','defender'):
                    evaluate(model,bank_for(98000000,32,side),directory,f'{policy}_{side}',policy=policy,agent_side=side,diagnostics=True)
            manifest['models'].setdefault(label,{})['evaluations']=640; write_json(ROOT/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):sha256(p) for p in frozen})
        write_json(ROOT/'manifest.json',manifest)
        assert manifest['inputs_unchanged']

if __name__=='__main__': main()
