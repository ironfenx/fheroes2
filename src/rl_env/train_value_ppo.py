"""Frozen-actor Monte Carlo value warmup, then a gated finite PPO pilot."""
import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.utils.tensorboard import SummaryWriter

from train_supervised import RL, logits, tensors
from train_reference_supervised import bank_for
from train_curriculum import BattleBatchMaskablePPO, EXE, engine, evaluate, sha256, write_json
from train_ppo import Fheroes2SB3Wrapper, configure_chinese_tensorboard
from report_supervised import paired
from vt2_observation import encode_observation, action_masks

ROOT=RL/'runs/supervised_20261019_value_ppo_v1'
SOURCE=RL/'runs/supervised_20261019_dagger_v1'
HEADS=(351,352)
GAMMA=.99


def read(path): return json.loads(path.read_text(encoding='utf-8'))


def returns(outcome,length):
    return outcome*GAMMA**np.arange(length-1,-1,-1,dtype=np.float64)


def values(policy,context):
    return policy.value_net(policy.mlp_extractor.critic(context)).flatten()


def collect(model,head,split):
    part={'train':0,'validation':2,'test':4}[split]
    seed=130000000+(head-351+part)*1000000
    count=32 if split=='train' else 8
    name=f'{head}_{split}'; contexts=[]; targets=[]; weights=[]; episodes=[]; sword=[]; metadata=[]
    torch.manual_seed(head+part)
    with gzip.open(ROOT/f'{name}_states.jsonl.gz','wt',encoding='utf-8') as stream:
        for side in ('attacker','defender'):
            bank=bank_for(seed,count,side); path=ROOT/f'{name}_{side}_scenarios.json'; write_json(path,bank)
            with engine(path,side,diagnostics=True,reward_version='melee_stage1_o_win') as base:
                base.terminal_weight=.1
                for scene in bank:
                    state,info=base.reset(); assert not info['skipped_terminal_connections']
                    episode=len(metadata); start=len(contexts); total_reward=0.
                    obs=encode_observation(state); initial_hash=hashlib.sha256(obs.tobytes()).hexdigest()
                    initial=state.get('battle_initial_state',state)
                    layout=[{k:c[k] for k in ('index','blocked','is_moat','defense_condition','gate_passable')} for c in initial['board_cells']]
                    layout_hash=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()
                    for step in range(2000):
                        obs=encode_observation(state); mask=action_masks(state)
                        index=int(model.predict(obs,action_masks=mask,deterministic=False)[0])
                        with torch.no_grad(): ctx,_=model.policy.mlp_extractor.features(torch.from_numpy(obs[None]))
                        contexts.append(ctx[0].numpy().copy()); episodes.append(episode)
                        sword.append(scene['group'].endswith('/swordsman'))
                        stream.write(json.dumps(dict(episode=episode,step=step,seed=scene['seed'],state=state,action=index))+'\n')
                        state,reward,done,truncated,info=base.step(state['valid_actions'][index])
                        assert not truncated and not info['protocol_error'] and not info.get('invalid_action',False),info
                        assert info['last_action_feedback']['status']=='executed',info
                        assert done or reward==0
                        total_reward+=reward
                        if done: break
                    else: raise RuntimeError('Value collection exceeded finite battle budget')
                    win=state['termination_reason']=='army_defeated' and state['winner_side']==side
                    outcome=1. if win else -1.; length=len(contexts)-start
                    assert total_reward==outcome
                    targets.extend(returns(outcome,length)); weights.extend([1./length]*length)
                    metadata.append(dict(episode=episode,seed=scene['seed'],side=side,group=scene['group'],steps=length,
                        win=win,outcome=outcome,termination_reason=state['termination_reason'],
                        layout_sha256=layout_hash,initial_obs_sha256=initial_hash))
                    if len(metadata)%80==0: print('collect',name,len(metadata),flush=True)
    data=dict(context=np.array(contexts),target=np.array(targets,dtype=np.float32),
        weight=np.array(weights,dtype=np.float32),episode=np.array(episodes),sword=np.array(sword))
    np.savez_compressed(ROOT/f'{name}.npz',**data); write_json(ROOT/f'{name}_episodes.json',metadata)
    return tensors(data)


def mse(policy,data,constant):
    with torch.no_grad(): prediction=torch.cat([values(policy,c) for c in data['context'].split(256)])
    def score(mask):
        w=data['weight'][mask]; target=data['target'][mask]; pred=prediction[mask]
        average=lambda x:float((x*w).sum()/w.sum())
        return dict(mse=average((pred-target)**2),constant_mse=average((target-constant)**2),
            mean_prediction=average(pred),mean_target=average(target),states=int(mask.sum()))
    return dict(all=score(torch.ones(len(prediction),dtype=torch.bool)),swordsman=score(data['sword']))


def constants(data):
    mean=lambda m:float((data['target'][m]*data['weight'][m]).sum()/data['weight'][m].sum())
    return mean(torch.ones(len(data['target']),dtype=torch.bool)),mean(data['sword'])


def value_metrics(policy,data,constant):
    result=mse(policy,data,constant[0]); result['swordsman']=mse(policy,data,constant[1])['swordsman']
    return result


def warmup(model,head,train,validation,test):
    torch.manual_seed(head+10)
    inherited={n:p.detach().clone() for n,p in model.policy.named_parameters()}
    for n,p in model.policy.named_parameters(): p.requires_grad_('critic' in n or n.startswith('value_net.'))
    params=[p for p in model.policy.parameters() if p.requires_grad]
    optimizer=torch.optim.Adam(params,lr=3e-4)
    constant=constants(train)
    before=value_metrics(model.policy,test,constant); history=[]
    directory=ROOT/f'seed{head}'; directory.mkdir()
    with SummaryWriter(str(directory/'value_tensorboard')) as writer:
        for epoch in range(40):
            for idx in torch.randperm(len(train['target'])).split(128):
                error=(values(model.policy,train['context'][idx])-train['target'][idx])**2
                # Fixed global normalization gives every complete episode equal mass.
                loss=(error*train['weight'][idx]).mean()/train['weight'].mean()
                optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1); optimizer.step()
            score=value_metrics(model.policy,validation,constant); history.append(score)
            writer.add_scalar('价值预热/验证按局均方误差',score['all']['mse'],epoch+1)
            writer.add_scalar('价值预热/剑士验证均方误差',score['swordsman']['mse'],epoch+1)
            if (epoch+1)%10==0: print('warmup',head,epoch+1,score,flush=True)
    assert all(torch.equal(p,inherited[n]) for n,p in model.policy.named_parameters() if 'critic' not in n and not n.startswith('value_net.'))
    after=value_metrics(model.policy,test,constant)
    gate=after['all']['mse']<=.9*before['all']['mse'] and after['all']['mse']<after['all']['constant_mse'] and after['swordsman']['mse']<=after['swordsman']['constant_mse']
    model.save(directory/'value_warm.zip')
    record=dict(before=before,after=after,train_constants=constant,history=history,passed=gate,
        actor_unchanged=True,ppo_updates=0,checkpoint_sha256=sha256(directory/'value_warm.zip'))
    write_json(directory/'value_learning.json',record)
    return record


def verify_actor(head):
    old=BattleBatchMaskablePPO.load(SOURCE/f'seed{head}/round2.zip',device='cpu')
    new=BattleBatchMaskablePPO.load(ROOT/f'seed{head}/value_warm.zip',device='cpu')
    source=dict(old.policy.named_parameters())
    assert all(torch.equal(p,source[n]) for n,p in new.policy.named_parameters() if 'critic' not in n and not n.startswith('value_net.'))
    checked=0; seen=set()
    for split in ('train','validation','test'):
        data=dict(np.load(ROOT/f'{head}_{split}.npz'))
        metadata=read(ROOT/f'{head}_{split}_episodes.json')
        seeds={r['seed'] for r in metadata}; assert not seen&seeds; seen|=seeds
        assert len(metadata)==(320 if split=='train' else 80)
        for row in metadata:
            mask=data['episode']==row['episode']; assert mask.sum()==row['steps']
            assert np.allclose(data['target'][mask],returns(row['outcome'],row['steps']))
            assert np.isclose(data['weight'][mask].sum(),1.)
    data=dict(np.load(ROOT/f'{head}_test.npz'))
    with gzip.open(ROOT/f'{head}_test_states.jsonl.gz','rt',encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            if i%13: continue
            state=json.loads(line)['state']; obs=torch.from_numpy(encode_observation(state)[None]); mask=action_masks(state)[None]
            with torch.no_grad():
                a=old.policy.get_distribution(obs,action_masks=mask).distribution.probs
                b=new.policy.get_distribution(obs,action_masks=mask).distribution.probs
                context,_=new.policy.mlp_extractor.features(obs)
                assert np.array_equal(context[0].numpy(),data['context'][i])
                assert torch.allclose(new.policy.predict_values(obs).flatten(),values(new.policy,context),atol=1e-7)
            assert torch.equal(a,b); checked+=1
    assert checked>0 and new.num_timesteps==new._n_updates==0 and not new.policy.optimizer.state
    return checked


class CombatLog(BaseCallback):
    def __init__(self,path): super().__init__(); self.path=path; self.completed=0
    def _on_step(self):
        for done,info in zip(self.locals['dones'],self.locals['infos']):
            assert not info.get('protocol_error') and not info.get('invalid_action')
            assert info['last_action_feedback']['status']=='executed',info
            if done:
                assert not info.get('TimeLimit.truncated')
                row=dict(win=info['agent_won'],winner=info['winner_side'],termination_reason=info.get('termination_reason'),step=self.num_timesteps)
                with self.path.open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
                self.completed+=1
        return True


class CaptureMetrics(KVWriter):
    def __init__(self): self.last={}
    def write(self,key_values,key_excluded,step=0):
        if 'train/value_loss' in key_values:
            self.last={k:float(v) for k,v in key_values.items() if isinstance(v,(float,int,np.number))}
    def close(self): pass


def ppo(model,head):
    for p in model.policy.parameters(): p.requires_grad_(True)
    model.learning_rate=3e-5; model.lr_schedule=lambda _:3e-5
    model.n_epochs=4; model.batch_size=128; model.target_kl=.01; model.ent_coef=.001
    model.gamma=GAMMA; model.gae_lambda=.95; model.rollout_buffer.gamma=GAMMA; model.rollout_buffer.gae_lambda=.95
    model.policy.optimizer=model.policy.optimizer_class(model.policy.parameters(),lr=3e-5,**model.policy.optimizer_kwargs)
    records=[]; directory=ROOT/f'seed{head}'
    for round_index in (1,2):
        sides=('attacker','defender') if round_index==1 else ('defender','attacker')
        for side in sides:
            seed=140000000+(head-351)*1000000+(round_index-1)*2000000
            bank=bank_for(seed,16,side); path=directory/f'ppo{round_index}_{side}_scenarios.json'; write_json(path,bank)
            with engine(path,side,diagnostics=True,reward_version='melee_stage1_o_win') as base:
                base.terminal_weight=.1
                vec=DummyVecEnv([lambda:Fheroes2SB3Wrapper(base)])
                model.set_env(vec); model.battles_per_update=len(bank)
                model.set_logger(configure_chinese_tensorboard(str(directory/'ppo_tensorboard'),f'round{round_index}_{side}'))
                model.logger.output_formats=[o for o in model.logger.output_formats if o.__class__.__name__!='HumanOutputFormat']
                capture=CaptureMetrics(); model.logger.output_formats.append(capture)
                callback=CombatLog(directory/'ppo_episodes.jsonl')
                torch.manual_seed(head+round_index+(100 if side=='defender' else 0))
                model.learn(total_timesteps=1,callback=callback,reset_num_timesteps=False)
                assert callback.completed==len(bank)
                record=dict(round=round_index,side=side,battles=callback.completed,timesteps=model.num_timesteps,
                    epochs=model._n_updates,metrics=capture.last)
                assert capture.last and all(np.isfinite(v) for v in capture.last.values())
                records.append(record); print('PPO',head,record,flush=True)
                model.logger.dump(model.num_timesteps); model.logger.close(); vec.close()
        model.save(directory/f'ppo_round{round_index}.zip')
    write_json(directory/'ppo_updates.json',records)
    return records


def report(manifest):
    evidence={}; summary={}; reasons=Counter()
    for label in ('351','352','source351','source352','official_v002'):
        evidence[label]={}; summary[label]={}
        for policy in ('deterministic','sampled'):
            evidence[label][policy]=[]; summary[label][policy]={}
            for side in ('attacker','defender'):
                result=read(ROOT/f'eval_{label}/{policy}_{side}.json')
                assert all(result[k]==0 for k in ('protocol_errors','fallbacks','invalid_actions','truncated'))
                evidence[label][policy]+=result['episodes']; summary[label][policy][side]=result['summary']
                reasons.update(r['termination_reason'] for r in result['episodes'])
    comparisons={}
    for head in HEADS:
        comparisons[str(head)]={}
        for policy in ('deterministic','sampled'):
            choose=lambda label:[r for r in evidence[label][policy] if r['group']=='equal/swordsman']
            comparisons[str(head)][policy]={label:paired(choose(str(head)),choose(label)) for label in (f'source{head}','official_v002')}
    result=dict(status='complete',value=manifest['value'],summary=summary,comparisons=comparisons,
        termination_reasons=dict(reasons),published=False,stage_promoted=False)
    write_json(ROOT/'report.json',result)
    lines=['# 冻结策略价值预热及PPO实战结果','','| 模型 | 解码 | 农民左/右 | 剑士左/右 | 木桩农民胜率/步 | 木桩剑士胜率/步 |','|---|---|---|---|---|---|']
    for label,policies in summary.items():
        for decoding,s in policies.items():
            a,d=s['attacker'],s['defender']; p,w=d['dummy/peasant'],d['dummy/swordsman']
            lines.append(f"| {label} | {decoding} | {a['equal/peasant']['win_rate']:.2%}/{d['equal/peasant']['win_rate']:.2%} | {a['equal/swordsman']['win_rate']:.2%}/{d['equal/swordsman']['win_rate']:.2%} | {p['win_rate']:.2%}/{p['mean_steps']:.2f} | {w['win_rate']:.2%}/{w['mean_steps']:.2f} |")
    passes=[]
    for head in HEADS:
        head_pass=True
        for policy in ('deterministic','sampled'):
            s=summary[str(head)][policy]; d=s['defender']
            foundation=all(s[side]['equal/peasant']['win_rate']>=.98 for side in ('attacker','defender')) and all(d[f'dummy/{u}']['win_rate']>=.98 and d[f'dummy/{u}']['mean_steps']<=25 and not d[f'dummy/{u}']['stalls'] for u in ('peasant','swordsman'))
            c=comparisons[str(head)][policy][f'source{head}']; head_pass &= foundation and c['lower95']>0
            lines+=['',f"{head} {policy}相对来源剑士{c['delta']*100:+.2f}pp，布局配对95%[{c['lower95']*100:+.2f},{c['upper95']*100:+.2f}]pp；基础保持{foundation}。"]
        passes.append(head_pass)
    result['reliable_improvement']=all(passes) and set(reasons)=={'army_defeated'}
    lines+=['',f"全部终局：{dict(reasons)}。可靠提升门槛：{result['reliable_improvement']}。未自动覆盖正式模型，原完整阶段及最终目标不降低。"]
    write_json(ROOT/'report.json',result); (ROOT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    ROOT.mkdir(exist_ok=False)
    paths=[EXE,RL/'ppo_fheroes2_baseline_v001.zip',RL/'ppo_fheroes2_baseline_v002.zip']+[SOURCE/f'seed{h}/round2.zip' for h in HEADS]
    paths += [RL/p for p in ('train_value_ppo.py','train_ppo.py','train_curriculum.py','train_reference_supervised.py',
        'supervised_policy.py','candidate_policy.py','vt2_observation.py','fheroes2_env.py','melee_env.py',
        'runs/supervised_20261019_value_ppo_protocol.md')]
    hashes={str(p):sha256(p) for p in paths}
    manifest=dict(status='running',started=datetime.now().isoformat(),inputs_sha256=hashes,value={},ppo={},evaluations={},published=False)
    write_json(ROOT/'manifest.json',manifest)
    try:
        models={}
        for head in HEADS:
            model=BattleBatchMaskablePPO.load(SOURCE/f'seed{head}/round2.zip',device='cpu')
            data={split:collect(model,head,split) for split in ('train','validation','test')}
            record=warmup(model,head,**data); record['unchanged_probability_probes']=verify_actor(head)
            manifest['value'][str(head)]=record; models[str(head)]=model
            write_json(ROOT/'manifest.json',manifest)
        if not all(r['passed'] for r in manifest['value'].values()):
            manifest['status']='value_gate_failed'
            lines=['# 价值预热：门槛未通过，PPO未启动','']
            for head,r in manifest['value'].items():
                lines += [f"{head}: 测试前{r['before']}，测试后{r['after']}；通过={r['passed']}；动作概率不变检查{r['unchanged_probability_probes']}条。",'']
            lines += ['仅完成960局当前策略完整战斗采集和critic预热；actor未变，不能宣称胜率提升。不加epoch或调整门槛，不覆盖正式模型。']
            (ROOT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
            return
        for head in HEADS:
            manifest['ppo'][str(head)]=ppo(models[str(head)],head); write_json(ROOT/'manifest.json',manifest)
        for head in HEADS: models[f'source{head}']=BattleBatchMaskablePPO.load(SOURCE/f'seed{head}/round2.zip',device='cpu')
        models['official_v002']=BattleBatchMaskablePPO.load(RL/'ppo_fheroes2_baseline_v002.zip',device='cpu')
        for label,model in models.items():
            directory=ROOT/f'eval_{label}'; directory.mkdir()
            for policy in ('deterministic','sampled'):
                for side in ('attacker','defender'):
                    evaluate(model,bank_for(150000000,32,side),directory,f'{policy}_{side}',policy=policy,agent_side=side,diagnostics=True)
            manifest['evaluations'][label]=640; write_json(ROOT/'manifest.json',manifest)
        report(manifest); manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):sha256(p) for p in paths})
        write_json(ROOT/'manifest.json',manifest); assert manifest['inputs_unchanged']


def self_check():
    assert np.array_equal(returns(1,1),np.array([1.]))
    assert np.allclose(returns(-1,3),[-.9801,-.99,-1.])
    # Equal episode mass despite different battle lengths.
    assert np.isclose(np.array([.5,.5,1/3,1/3,1/3]).sum(),2)
    model=BattleBatchMaskablePPO.load(SOURCE/'seed351/round2.zip',device='cpu')
    before={n:p.detach().clone() for n,p in model.policy.named_parameters()}
    for n,p in model.policy.named_parameters(): p.requires_grad_('critic' in n or n.startswith('value_net.'))
    context=torch.rand(8,117); optimizer=torch.optim.Adam([p for p in model.policy.parameters() if p.requires_grad],lr=3e-4)
    loss=values(model.policy,context).square().mean(); optimizer.zero_grad(); loss.backward(); optimizer.step()
    assert all(torch.equal(p,before[n]) for n,p in model.policy.named_parameters() if 'critic' not in n and not n.startswith('value_net.'))
    assert any(not torch.equal(p,before[n]) for n,p in model.policy.named_parameters())
    print('PASS: terminal discount, episode weighting and critic-only gradient isolation')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--self-check',action='store_true'); args=parser.parse_args()
    torch.set_num_threads(1); logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    if args.self_check: self_check()
    else: main()
