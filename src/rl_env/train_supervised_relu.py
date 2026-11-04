"""Finite matched activation repair for the from-scratch supervised rebuild."""
from datetime import datetime
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from supervised_policy import SupervisedCandidatePolicy
from train_supervised import (RL, EXE, TEACHER_EXE, SpacesOnly, fresh, scenes, collect,
                              tensors, logits, accuracy)
from train_curriculum import BattleBatchMaskablePPO, evaluate, sha256, write_json
from vt2_observation import encode_observation, action_masks

SOURCE=RL/'runs/supervised_20261019_rebuild_v1'
ROOT=RL/'runs/supervised_20261019_relu_v1'


def train(seed,train_data,validation):
    model=BattleBatchMaskablePPO(SupervisedCandidatePolicy,SpacesOnly(),seed=seed,learning_rate=3e-4,
        n_steps=1024,batch_size=128,n_epochs=6,battles_per_update=64,device='cpu',verbose=0)
    original=fresh(seed)
    assert all(torch.equal(p,dict(original.policy.named_parameters())[n]) for n,p in model.policy.named_parameters())
    directory=ROOT/f'seed{seed}'; directory.mkdir()
    model.save(directory/'random_initial.zip')
    initial=accuracy(model.policy,validation)
    actor=list(model.policy.mlp_extractor.context_net.parameters())+list(model.policy.mlp_extractor.scorer.parameters())
    optimizer=torch.optim.Adam(actor,lr=3e-4)
    history=[]
    with SummaryWriter(str(directory/'tensorboard')) as writer:
        for epoch in range(40):
            losses=[]
            for batch in torch.randperm(len(train_data['label'])).split(128):
                loss=torch.nn.functional.cross_entropy(logits(model.policy,train_data,batch),train_data['label'][batch])
                optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(actor,1); optimizer.step()
                losses.append(float(loss.detach()))
            row=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=accuracy(model.policy,validation))
            history.append(row)
            writer.add_scalar('监督学习/交叉熵',row['loss'],epoch+1)
            writer.add_scalar('监督学习/验证动作准确率',row['validation']['exact'],epoch+1)
            if (epoch+1)%5==0: print(seed,json.dumps(row),flush=True)
    for name,p in model.policy.named_parameters():
        if 'critic' in name or name.startswith('value_net'):
            assert torch.equal(p,dict(original.policy.named_parameters())[name])
    model.save(directory/'supervised_final.zip')
    result=dict(initial_validation=initial,history=history,matched_initial_tensors=True,
        checkpoint_sha256=sha256(directory/'supervised_final.zip'),critic_trained=False,ppo_updates=0)
    write_json(directory/'learning.json',result)
    return model,result


def main():
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=False)
    inputs=[SOURCE/f'{p}.npz' for p in ('train','validation')]
    inputs += [RL/p for p in ('train_supervised.py','train_supervised_relu.py','supervised_policy.py',
        'candidate_policy.py','vt2_observation.py','train_curriculum.py','runs/supervised_20261019_relu_protocol.md',
        'ppo_fheroes2_baseline_v001.zip','ppo_fheroes2_baseline_v002.zip')]+[EXE,TEACHER_EXE]
    hashes={str(p):sha256(p) for p in inputs}
    manifest=dict(status='running',started=datetime.now().isoformat(),inputs_sha256=hashes,
        models={},published=False,stage_promoted=False,ppo_updates=0)
    write_json(ROOT/'manifest.json',manifest)
    try:
        training=tensors(dict(np.load(SOURCE/'train.npz')))
        validation=tensors(dict(np.load(SOURCE/'validation.npz')))
        models={}
        for seed in (301,302):
            model,result=train(seed,training,validation)
            models[seed]=model; manifest['models'][str(seed)]=result
            write_json(ROOT/'manifest.json',manifest)
        test,_,_=collect(scenes(86000000,32),ROOT,'test',models[301].policy.mlp_extractor)
        for seed,model in models.items():
            record=manifest['models'][str(seed)]
            record['test']=accuracy(model.policy,tensors(test))
            saved=BattleBatchMaskablePPO.load(ROOT/f'seed{seed}/supervised_final.zip',device='cpu')
            with gzip.open(ROOT/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
                state=json.loads(next(stream))['state']
            with torch.no_grad():
                p=saved.policy.get_distribution(torch.from_numpy(encode_observation(state)[None]),
                    action_masks=action_masks(state)[None]).distribution.probs[0]
                cached=logits(saved.policy,tensors(test),torch.tensor([0])).softmax(1)[0]
                assert torch.allclose(p[:len(cached)],cached,atol=1e-6)
            record['deployment_feature_equivalence']=True
        manifest['offline_pass']=all(r['test']['exact']>=.85 and all(v['exact']>=.8 for v in r['test']['per_type'].values())
            for r in manifest['models'].values())
        write_json(ROOT/'manifest.json',manifest)
        if not manifest['offline_pass']:
            manifest['status']='offline_not_passed'; return
        bank=scenes(87000000,32)
        collect(bank,ROOT,'teacher_evaluation',models[301].policy.mlp_extractor,capture=False)
        models['official_v002']=BattleBatchMaskablePPO.load(RL/'ppo_fheroes2_baseline_v002.zip',device='cpu')
        manifest['evaluations']={}
        for label,model in models.items():
            directory=ROOT/f'eval_{label}'; directory.mkdir()
            for policy in ('deterministic','sampled'):
                for side in ('attacker','defender'):
                    selected=[s for s in bank if side=='defender' or not s['dummy']]
                    evaluate(model,selected,directory,f'{policy}_{side}',policy=policy,agent_side=side,diagnostics=True)
            manifest['evaluations'][str(label)]=640
            write_json(ROOT/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):sha256(p) for p in inputs})
        write_json(ROOT/'manifest.json',manifest)
        assert manifest['inputs_unchanged']


if __name__=='__main__':
    main()
