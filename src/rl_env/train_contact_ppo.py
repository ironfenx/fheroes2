"""Matched full-actor versus contact-actor PPO with complete rollout evidence."""
from collections import Counter
from datetime import datetime
import gzip
import json
import logging
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from train_value_ppo import ROOT as VALUE_ROOT,HEADS,read,CaptureMetrics,CombatLog
from train_supervised import RL
from train_reference_supervised import bank_for
from train_curriculum import BattleBatchMaskablePPO,EXE,engine,evaluate,write_json,sha256
from train_ppo import Fheroes2SB3Wrapper,configure_chinese_tensorboard
from swordsman_contact_policy import migrate
from report_supervised import paired

ROOT=RL/'runs/supervised_20261019_contact_ppo_v1'


class TraceWrapper(Fheroes2SB3Wrapper):
    def __init__(self,base,stream,bank):
        super().__init__(base); self.stream=stream; self.bank=bank; self.episode=-1; self.decision=0

    def reset(self,**kwargs):
        result=super().reset(**kwargs); self.episode+=1; self.decision=0
        return result

    def step(self,index):
        state=self.env._current_state
        row=dict(episode=self.episode,decision=self.decision,seed=self.bank[self.episode%len(self.bank)]['seed'],
            state=state,action=int(index))
        result=super().step(index); _,reward,done,truncated,info=result
        row.update(reward=float(reward),done=bool(done),truncated=bool(truncated),
            feedback=info['last_action_feedback'],termination_reason=info.get('termination_reason') if done else None)
        self.stream.write(json.dumps(row)+'\n'); self.decision+=1
        return result


def configure_model(model, entropy_coefficient=.001):
    model.learning_rate=3e-5; model.lr_schedule=lambda _:3e-5; model.n_epochs=4; model.batch_size=128
    model.target_kl=.01; model.ent_coef=entropy_coefficient; model.gamma=.99; model.gae_lambda=.95
    model.rollout_buffer.gamma=.99; model.rollout_buffer.gae_lambda=.95
    model.policy.optimizer=model.policy.optimizer_class([p for p in model.policy.parameters() if p.requires_grad],
        lr=3e-5,**model.policy.optimizer_kwargs)


def train(head,arm,root=ROOT,entropy_coefficient=.001,tag=None,seed_base=160000000):
    model=BattleBatchMaskablePPO.load(VALUE_ROOT/f'seed{head}/value_warm.zip',device='cpu')
    if arm=='isolated': migrate(model)
    else:
        for p in model.policy.parameters(): p.requires_grad_(True)
    configure_model(model,entropy_coefficient)
    directory=root/f'{tag or arm}{head}'; directory.mkdir()
    model.save(directory/'initial.zip'); records=[]
    for round_index in (1,2):
        for side in (('attacker','defender') if round_index==1 else ('defender','attacker')):
            seed=seed_base+(head-351)*1000000+(round_index-1)*2000000
            bank=[s for s in bank_for(seed,128,side) if s['group']=='equal/swordsman']
            assert len(bank)==128
            name=f'round{round_index}_{side}'; path=directory/f'{name}_scenarios.json'; write_json(path,bank)
            model.save(directory/f'{name}_before.zip')
            with engine(path,side,diagnostics=True,reward_version='melee_stage1_o_win') as base, gzip.open(
                    directory/f'{name}_states.jsonl.gz','wt',encoding='utf-8') as stream:
                base.terminal_weight=.1
                vec=DummyVecEnv([lambda:TraceWrapper(base,stream,bank)])
                model.set_env(vec); model.battles_per_update=len(bank)
                model.set_logger(configure_chinese_tensorboard(str(directory/'tensorboard'),name))
                model.logger.output_formats=[o for o in model.logger.output_formats if o.__class__.__name__!='HumanOutputFormat']
                capture=CaptureMetrics(); model.logger.output_formats.append(capture)
                callback=CombatLog(directory/'training_episodes.jsonl')
                torch.manual_seed(head+round_index+(100 if side=='defender' else 0))
                np.random.seed(head+round_index+(100 if side=='defender' else 0))
                model.learn(total_timesteps=1,callback=callback,reset_num_timesteps=False)
                assert callback.completed==128 and capture.last
                buffer=model.rollout_buffer
                data={n:np.array(getattr(buffer,n),copy=True) for n in ('observations','actions','rewards','returns',
                    'episode_starts','values','log_probs','advantages','action_masks')}
                np.savez_compressed(directory/f'{name}_rollout.npz',**data)
                record=dict(round=round_index,side=side,battles=128,states=buffer.buffer_size,
                    timesteps=model.num_timesteps,epochs=model._n_updates,metrics=capture.last)
                assert all(np.isfinite(v) for v in capture.last.values())
                records.append(record); print(arm,head,record,flush=True)
                model.logger.close(); vec.close()
            write_json(directory/'updates.json',records)
        model.save(directory/f'round{round_index}.zip')
    return model,records


def report():
    labels=[f'{arm}{h}' for h in HEADS for arm in ('shared','isolated')]+[f'source{h}' for h in HEADS]+['official_v002']
    summary={}; evidence={}; reasons=Counter(); comparisons={}
    for label in labels:
        summary[label]={}; evidence[label]={}
        for policy in ('deterministic','sampled'):
            summary[label][policy]={}; evidence[label][policy]=[]
            for side in ('attacker','defender'):
                result=read(ROOT/f'eval_{label}/{policy}_{side}.json')
                assert all(result[k]==0 for k in ('protocol_errors','invalid_actions','fallbacks','truncated'))
                summary[label][policy][side]=result['summary']; evidence[label][policy]+=result['episodes']
                reasons.update(r['termination_reason'] for r in result['episodes'])
    passes=[]
    for head in HEADS:
        comparisons[str(head)]={}
        for arm in ('shared','isolated'):
            name=f'{arm}{head}'; comparisons[str(head)][arm]={}
            for policy in ('deterministic','sampled'):
                choose=lambda label:[r for r in evidence[label][policy] if r['group']=='equal/swordsman']
                refs=(f'source{head}','official_v002')+((f'shared{head}',) if arm=='isolated' else ())
                c={label:paired(choose(name),choose(label)) for label in refs}
                s=summary[name][policy]; d=s['defender']
                foundation=all(s[side]['equal/peasant']['win_rate']>=.98 for side in ('attacker','defender')) and all(
                    d[f'dummy/{u}']['win_rate']>=.98 and d[f'dummy/{u}']['mean_steps']<=25 and not d[f'dummy/{u}']['stalls'] for u in ('peasant','swordsman'))
                comparisons[str(head)][arm][policy]=dict(paired=c,foundation=foundation)
                if arm=='isolated': passes.append(foundation and c[f'source{head}']['lower95']>0 and c[f'shared{head}']['delta']>=0)
    result=dict(summary=summary,comparisons=comparisons,termination_reasons=dict(reasons),
        reliable_improvement=all(passes) and set(reasons)=={'army_defeated'},published=False,stage_promoted=False)
    write_json(ROOT/'report.json',result)
    lines=['# 接触分支与共享策略的匹配PPO结果','','| 模型 | 解码 | 农民左/右 | 剑士左/右 | 木桩农民胜率/步 | 木桩剑士胜率/步 |','|---|---|---|---|---|---|']
    for label,policies in summary.items():
        for policy,s in policies.items():
            a,d=s['attacker'],s['defender']; p,w=d['dummy/peasant'],d['dummy/swordsman']
            lines.append(f"| {label} | {policy} | {a['equal/peasant']['win_rate']:.2%}/{d['equal/peasant']['win_rate']:.2%} | {a['equal/swordsman']['win_rate']:.2%}/{d['equal/swordsman']['win_rate']:.2%} | {p['win_rate']:.2%}/{p['mean_steps']:.2f} | {w['win_rate']:.2%}/{w['mean_steps']:.2f} |")
    for h,arms in comparisons.items():
        for arm,policies in arms.items():
            for policy,r in policies.items():
                lines += ['',f"{arm}{h} {policy} 基础保持{r['foundation']}："]
                for reference,c in r['paired'].items():
                    lines.append(f"- 相对{reference}剑士{c['delta']*100:+.2f}pp，布局配对95%[{c['lower95']*100:+.2f},{c['upper95']*100:+.2f}]pp。")
    lines += ['',f"终局{dict(reasons)}；可靠提升门槛{result['reliable_improvement']}。全部失败保留、不发布、不降低原阶段或最终目标。真实rollout/GAE/动作/状态已保存，不能用局数或损失代替实战。"]
    (ROOT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    torch.set_num_threads(1); logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    ROOT.mkdir(exist_ok=False)
    paths=[EXE,RL/'ppo_fheroes2_baseline_v001.zip',RL/'ppo_fheroes2_baseline_v002.zip']
    paths += [VALUE_ROOT/f'seed{h}/value_warm.zip' for h in HEADS]
    paths += [RL/p for p in ('train_contact_ppo.py','swordsman_contact_policy.py','train_value_ppo.py','train_ppo.py',
        'train_curriculum.py','train_reference_supervised.py','supervised_policy.py','candidate_policy.py',
        'fheroes2_env.py','melee_env.py','vt2_observation.py','audit_contact_ppo.py',
        'runs/supervised_20261019_contact_ppo_protocol.md')]
    hashes={str(p):sha256(p) for p in paths}
    manifest=dict(status='running',started=datetime.now().isoformat(),inputs_sha256=hashes,training={},evaluations={},published=False)
    write_json(ROOT/'manifest.json',manifest)
    try:
        models={}
        for head in HEADS:
            for arm in ('shared','isolated'):
                label=f'{arm}{head}'; model,records=train(head,arm); models[label]=model
                manifest['training'][label]=records; write_json(ROOT/'manifest.json',manifest)
        for head in HEADS: models[f'source{head}']=BattleBatchMaskablePPO.load(VALUE_ROOT/f'seed{head}/value_warm.zip',device='cpu')
        models['official_v002']=BattleBatchMaskablePPO.load(RL/'ppo_fheroes2_baseline_v002.zip',device='cpu')
        for label,model in models.items():
            directory=ROOT/f'eval_{label}'; directory.mkdir()
            for policy in ('deterministic','sampled'):
                for side in ('attacker','defender'):
                    evaluate(model,bank_for(170000000,32,side),directory,f'{policy}_{side}',policy=policy,agent_side=side,diagnostics=True)
            manifest['evaluations'][label]=640; write_json(ROOT/'manifest.json',manifest)
        report(); manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):sha256(p) for p in paths})
        write_json(ROOT/'manifest.json',manifest); assert manifest['inputs_unchanged']


if __name__=='__main__': main()
