"""Bounded supervised contact residual with frozen foundation and fresh combat."""
from datetime import datetime
import logging
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import train_reference_supervised as reference
import train_contact_supervised as contact_collection
from contact_reference_teacher import contact_teacher_action
from contact_residual_policy import migrate,cached_logits,ContactResidualNetworks
from train_supervised import RL,tensors,logits
from train_curriculum import BattleBatchMaskablePPO,EXE,evaluate,sha256,write_json

ROOT=RL/'runs/supervised_20261019_residual_v1'
SOURCE=RL/'runs/supervised_20261019_contact_v1'


def predictions(policy,data):
    compute=cached_logits if isinstance(policy.mlp_extractor,ContactResidualNetworks) else logits
    with torch.no_grad():
        return torch.cat([compute(policy,data,idx).argmax(1) for idx in torch.arange(len(data['label'])).split(256)])


def metrics(policy,data):
    predicted=predictions(policy,data); correct=predicted==data['label']
    types=data['rows'][:,:,1:7].argmax(2)
    target_type=types.gather(1,data['label'][:,None]).squeeze(1)
    predicted_type=types.gather(1,predicted[:,None]).squeeze(1)
    contact=((data['rows'][:,:,3]>0)&(data['rows'][:,:,8]==0)).any(1)
    critical=(target_type==0)&(types==2).any(1)
    attack=(target_type==2)&contact
    def subset(mask):
        return dict(count=int(mask.sum()),correct=int(correct[mask].sum()),exact=float(correct[mask].float().mean()) if mask.any() else None)
    return dict(exact=float(correct.float().mean()),type=float((target_type==predicted_type).float().mean()),
        per_type={name:subset(target_type==i) for i,name in enumerate(('SKIP','MOVE','ATTACK'))},
        contact_skip=subset(critical),contact_attack=subset(attack))


def fit(source_seed,head_seed,training,validation):
    path=SOURCE/f'seed{source_seed}/supervised_final.zip'
    model=BattleBatchMaskablePPO.load(path,device='cpu')
    torch.manual_seed(head_seed)
    inherited={n:p.detach().clone() for n,p in model.policy.named_parameters()}
    probe=torch.arange(min(256,len(training['label'])))
    before=logits(model.policy,training,probe).detach()
    migrate(model)
    assert torch.allclose(before,cached_logits(model.policy,training,probe),atol=1e-6)
    directory=ROOT/f'seed{head_seed}'; directory.mkdir()
    model.save(directory/'zero_initial.zip')
    params=[p for p in model.policy.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=3e-4)
    types=training['rows'][:,:,1:7].argmax(2)
    critical=(training['label']==0)&(types==2).any(1)
    weights=torch.where(critical,12.,1.)
    history=[]
    with SummaryWriter(str(directory/'tensorboard')) as writer:
        for epoch in range(40):
            losses=[]
            for idx in torch.randperm(len(training['label'])).split(128):
                scores=cached_logits(model.policy,training,idx)
                if not scores.requires_grad: continue
                loss=torch.nn.functional.cross_entropy(scores,training['label'][idx],reduction='none')
                loss=(loss*weights[idx]).sum()/weights[idx].sum()
                optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1); optimizer.step()
                losses.append(float(loss.detach()))
            result=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=metrics(model.policy,validation))
            history.append(result)
            writer.add_scalar('监督学习/接触残差损失',result['loss'],epoch+1)
            writer.add_scalar('监督学习/接触等待准确率',result['validation']['contact_skip']['exact'],epoch+1)
            writer.add_scalar('监督学习/接触攻击准确率',result['validation']['contact_attack']['exact'],epoch+1)
            if (epoch+1)%5==0: print(head_seed,result,flush=True)
    assert all(torch.equal(p,inherited[n]) for n,p in model.policy.named_parameters() if n in inherited)
    model.save(directory/'supervised_final.zip')
    record=dict(source_seed=source_seed,head_seed=head_seed,epochs=40,rare_weight=12,
        initial_equal=True,inherited_weights_unchanged=True,training=metrics(model.policy,training),
        history=history,checkpoint_sha256=sha256(directory/'supervised_final.zip'),critic_trained=False,ppo_updates=0)
    write_json(directory/'learning.json',record)
    return model,record


def main():
    torch.set_num_threads(1); logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    ROOT.mkdir(exist_ok=False)
    paths=[EXE,RL/'ppo_fheroes2_baseline_v001.zip',RL/'ppo_fheroes2_baseline_v002.zip',SOURCE/'train.npz',SOURCE/'validation.npz']
    paths+=[SOURCE/f'seed{s}/supervised_final.zip' for s in (321,322)]
    paths+=[RL/p for p in ('train_contact_residual.py','contact_residual_policy.py','supervised_policy.py',
        'train_reference_supervised.py','train_contact_supervised.py','contact_reference_teacher.py',
        'train_supervised.py','candidate_policy.py','vt2_observation.py','fheroes2_env.py','melee_env.py',
        'train_curriculum.py','runs/supervised_20261019_residual_protocol.md')]
    hashes={str(p):sha256(p) for p in paths}
    manifest=dict(status='running',started=datetime.now().isoformat(),inputs_sha256=hashes,models={},evaluations={},
        published=False,stage_promoted=False,ppo_updates=0,critic_trained=False)
    write_json(ROOT/'manifest.json',manifest)
    try:
        training=tensors(dict(np.load(SOURCE/'train.npz'))); validation=tensors(dict(np.load(SOURCE/'validation.npz')))
        models={}
        for source_seed,head_seed in ((321,341),(322,342)):
            model,record=fit(source_seed,head_seed,training,validation)
            models[str(head_seed)]=model; manifest['models'][str(head_seed)]=record
            write_json(ROOT/'manifest.json',manifest)
        reference.ROOT=ROOT; reference.teacher_action=contact_teacher_action; contact_collection.ROOT=ROOT
        data,audit=contact_collection.collect(99000000,32,'test',models['341'].policy.mlp_extractor)
        test=tensors(data); manifest['test_dataset']=audit
        for label,model in models.items(): manifest['models'][label]['test']=metrics(model.policy,test)
        write_json(ROOT/'manifest.json',manifest)
        for seed in (321,322): models[f'source{seed}']=BattleBatchMaskablePPO.load(SOURCE/f'seed{seed}/supervised_final.zip',device='cpu')
        models['official_v002']=BattleBatchMaskablePPO.load(RL/'ppo_fheroes2_baseline_v002.zip',device='cpu')
        for label,model in models.items():
            directory=ROOT/f'eval_{label}'; directory.mkdir()
            for policy in ('deterministic','sampled'):
                for side in ('attacker','defender'):
                    evaluate(model,reference.bank_for(101000000,32,side),directory,f'{policy}_{side}',
                        policy=policy,agent_side=side,diagnostics=True)
            manifest['evaluations'][label]=640; write_json(ROOT/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):sha256(p) for p in paths})
        write_json(ROOT/'manifest.json',manifest)
        assert manifest['inputs_unchanged']


if __name__=='__main__': main()
