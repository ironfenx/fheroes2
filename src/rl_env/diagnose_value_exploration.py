"""Offline reference audit; no new games, labels or changes to a policy."""
import gzip
import json
from types import SimpleNamespace
import numpy as np
import torch

from train_value_ppo import ROOT,SOURCE,HEADS,read
from train_curriculum import BattleBatchMaskablePPO,write_json
from melee_env import MeleeTrainingEnv
from contact_duel import swordsman_action_values
from vt2_observation import encode_observation,action_masks


def main():
    torch.set_num_threads(1); table=swordsman_action_values(); report={}
    for head in HEADS:
        model=BattleBatchMaskablePPO.load(SOURCE/f'seed{head}/round2.zip',device='cpu')
        metadata=read(ROOT/f'{head}_train_episodes.json'); cases=[]
        with gzip.open(ROOT/f'{head}_train_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line); meta=metadata[row['episode']]
                if meta['group']!='equal/swordsman': continue
                state=row['state']
                hp=MeleeTrainingEnv._exchange_hp(SimpleNamespace(agent_side=meta['side']),state)
                if hp is None: continue
                attack,skip=table[:,hp[0],hp[1]]; gap=float(abs(attack-skip))
                if gap<=.01: continue
                with torch.no_grad():
                    p=model.policy.get_distribution(torch.from_numpy(encode_observation(state)[None]),
                        action_masks=action_masks(state)[None]).distribution.probs[0].numpy()
                indexes=[0] if skip>attack else [i for i,a in enumerate(state['valid_actions']) if a['type']=='ATTACK']
                probability=float(p[indexes].sum())
                actual=state['valid_actions'][row['action']]['type']
                correct=actual==('SKIP' if skip>attack else 'ATTACK')
                cases.append(dict(seed=meta['seed'],side=meta['side'],step=row['step'],own_hp=hp[0],enemy_hp=hp[1],
                    reference_action='SKIP' if skip>attack else 'ATTACK',restricted_value_gap=gap,
                    reference_probability=probability,actual=actual,reference_matched=correct))
        groups={}
        for action in ('SKIP','ATTACK'):
            selected=[r for r in cases if r['reference_action']==action]
            groups[action]=dict(states=len(selected),matched=sum(r['reference_matched'] for r in selected),
                probability_quantiles=np.quantile([r['reference_probability'] for r in selected],[0,.25,.5,.75,1]).tolist() if selected else [],
                below_one_percent=sum(r['reference_probability']<.01 for r in selected),
                sum_reference_probability=sum(r['reference_probability'] for r in selected))
        report[str(head)]=dict(groups=groups,cases=cases)
    write_json(ROOT/'exploration_diagnosis.json',report)
    lines=['# 仅从已有真实轨迹诊断探索','','使用预热train原始状态；不增加战斗，不更新任何参数。参考值只来自受限双剑士接触DP，差值>0.01才计入，不能当完整引擎反事实胜率。不同决策可能来自同一战斗，不是独立胜负样本。','']
    for head,r in report.items():
        for action,g in r['groups'].items():
            lines.append(f"- {head} 参考{action}：{g['states']}状态，实际匹配{g['matched']}，参考动作概率分位数(min/25%/50%/75%/max)={g['probability_quantiles']}，概率<1%共{g['below_one_percent']}，概率和{g['sum_reference_probability']:.4f}。")
    lines+=['','本批351/352各有21个参考等待状态，其概率中位数约0.328/0.269，实际采样6/8次；概率<1%的只有352中的1个。因此全局首选概率>99%不能推出关键等待完全探索不到，更不能直接当作此次PPO失败的主因。不据此启动温度/熵扫描。',
        '每来源320局PPO只有64局等量剑士，其余是农民、木桩与兵力不等局。下一检查应区分关键状态的回报/优势信号与基础保持，避免把总体局数等同于有效战术样本量。现有记录不能证明这两项已是单一根因；不以受限DP替代真实引擎反事实验收。']
    (ROOT/'探索诊断.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({h:r['groups'] for h,r in report.items()},ensure_ascii=False))


if __name__=='__main__': main()
