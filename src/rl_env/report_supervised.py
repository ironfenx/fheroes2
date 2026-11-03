"""Audit the activation repair and report learning separately from combat strength."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train_supervised import RL, fresh, teacher_index, tensors, accuracy, logits
from train_supervised_relu import ROOT, SOURCE
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from vt2_observation import encode_observation, action_masks


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def state_layout(state):
    initial=state['battle_initial_state']
    board=[{k:c[k] for k in ('index','blocked','is_moat','defense_condition','gate_passable')} for c in initial['board_cells']]
    return hashlib.sha256(json.dumps(board,sort_keys=True).encode()).hexdigest()


def paired(rows,reference):
    key=lambda r:(r['group'],r['seed'],r['agent_side'])
    bases={key(r):r for r in reference}
    clusters={}
    for row in rows:
        base=bases.pop(key(row))
        assert row['layout_sha256']==base['layout_sha256'] and row['initial_obs_sha256']==base['initial_obs_sha256']
        clusters.setdefault(row['layout_sha256'],[]).append(int(row['win'])-int(base['win']))
    assert not bases
    totals=np.array([sum(v) for v in clusters.values()]); sizes=np.array([len(v) for v in clusters.values()])
    draws=np.random.default_rng(301).integers(len(totals),size=(5000,len(totals)))
    boot=totals[draws].sum(1)/sizes[draws].sum(1)
    return dict(delta=float(totals.sum()/sizes.sum()),lower95=float(np.quantile(boot,.025)),
                upper95=float(np.quantile(boot,.975)),layouts=len(clusters))


def main():
    torch.set_num_threads(1)
    manifest=read(ROOT/'manifest.json')
    assert manifest['status']=='complete' and manifest['inputs_unchanged'] and manifest['offline_pass']
    assert all(sha256(Path(p))==h for p,h in manifest['inputs_sha256'].items())
    original=read(SOURCE/'verification.json')
    seen_layouts=set(); seen_initials=set(); train_seeds=set()
    for name in ('train','validation'):
        train_seeds.update(s['seed'] for s in read(SOURCE/f'{name}_scenarios.json'))
        with gzip.open(SOURCE/f'{name}_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                if row['step']==0:
                    seen_layouts.add(state_layout(row['state']))
                    seen_initials.add(hashlib.sha256(encode_observation(row['state']).tobytes()).hexdigest())
    test=dict(np.load(ROOT/'test.npz')); new_layout_episodes=set(); new_initial_episodes=set()
    test_seeds=set(); labels=Counter(); count=0
    with gzip.open(ROOT/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line); state=row['state']
            assert row['label']==teacher_index(state)==int(test['label'][count])
            assert row['episode']==int(test['episode'][count])
            test_seeds.add(row['seed']); labels[state['valid_actions'][row['label']]['type']]+=1
            if row['step']==0:
                if state_layout(state) not in seen_layouts: new_layout_episodes.add(row['episode'])
                initial=hashlib.sha256(encode_observation(state).tobytes()).hexdigest()
                if initial not in seen_initials: new_initial_episodes.add(row['episode'])
            count+=1
    assert count==len(test['label'])==1642 and not train_seeds&test_seeds
    teacher=read(ROOT/'teacher_evaluation_episodes.json')
    teacher_by_seed={r['seed']:r for r in teacher}; assert len(teacher)==192
    assert not (set(teacher_by_seed)&(train_seeds|test_seeds))
    evidence={}; summaries={}; evaluated=0; normal=True
    for label in ('301','302','official_v002'):
        evidence[label]={}; summaries[label]={}
        for policy in ('deterministic','sampled'):
            rows=[]; summary={}
            for side in ('attacker','defender'):
                directory=ROOT/f'eval_{label}'
                result=read(directory/f'{policy}_{side}.json')
                raw=[json.loads(s) for s in (directory/f'{policy}_{side}_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
                assert raw==result['episodes'] and len(raw)==(128 if side=='attacker' else 192)
                assert all(result[k]==0 for k in ('protocol_errors','invalid_actions','fallbacks','truncated'))
                for row in raw:
                    assert row['initial_obs_sha256']==teacher_by_seed[row['seed']]['initial_obs_sha256'][side]
                rows+=raw
                summary[side]=result['summary']
            evidence[label][policy]=rows; summaries[label][policy]=summary; evaluated+=len(rows)
            normal=normal and all(r['termination_reason']=='army_defeated' for r in rows)
    assert evaluated==1920
    models={}
    for seed in (301,302):
        path=ROOT/f'seed{seed}/supervised_final.zip'
        model=BattleBatchMaskablePPO.load(path,device='cpu')
        initial=BattleBatchMaskablePPO.load(ROOT/f'seed{seed}/random_initial.zip',device='cpu')
        base=fresh(seed)
        assert all(torch.equal(p,dict(base.policy.named_parameters())[n]) for n,p in initial.policy.named_parameters())
        assert model._n_updates==model.num_timesteps==0 and not model.policy.optimizer.state
        assert sha256(path)==manifest['models'][str(seed)]['checkpoint_sha256']
        changed=[n for n,p in model.policy.named_parameters() if not torch.equal(p,dict(initial.policy.named_parameters())[n])]
        assert changed and all('critic' not in n and not n.startswith('value_net') for n in changed)
        actual=accuracy(model.policy,tensors(test)); assert actual==manifest['models'][str(seed)]['test']
        subsets={}
        for name,episodes in (('unseen_initial',new_initial_episodes),('unseen_layout',new_layout_episodes)):
            mask=np.isin(test['episode'],list(episodes))
            subsets[name]=dict(episodes=len(episodes),states=int(mask.sum()),metrics=accuracy(model.policy,tensors({k:v[mask] for k,v in test.items()})))
        # Verify cached training features and deployment predictions on several raw states.
        with gzip.open(ROOT/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for index,line in enumerate(stream):
                if index%257: continue
                state=json.loads(line)['state']; obs=torch.from_numpy(encode_observation(state)[None])
                with torch.no_grad():
                    p=model.policy.get_distribution(obs,action_masks=action_masks(state)[None]).distribution.probs[0]
                    q=logits(model.policy,tensors(test),torch.tensor([index])).softmax(1)[0]
                assert torch.allclose(p[:len(q)],q,atol=1e-6)
        comparisons={}
        for policy in ('deterministic','sampled'):
            comparisons[policy]={}
            for group in ('equal/peasant','equal/swordsman'):
                select=lambda name:[r for r in evidence[name][policy] if r['group']==group]
                comparisons[policy][group]=paired(select(str(seed)),select('official_v002'))
        models[str(seed)]=dict(test=actual,subsets=subsets,vs_official=comparisons)
    teacher_summary={}
    for group in sorted({r['group'] for r in teacher}):
        group_rows=[r for r in teacher if r['group']==group]
        teacher_summary[group]={s:sum(r['winner']==s for r in group_rows)/len(group_rows) for s in ('attacker','defender')}
    report=dict(status='complete',models=models,summary=summaries,teacher=teacher_summary,
        evaluated_battles=evaluated,all_normal=normal,offline_pass=True,published=False,stage_promoted=False,
        unseen_initial_episodes=len(new_initial_episodes),unseen_layout_episodes=len(new_layout_episodes),
        teacher_test_labels=dict(labels),critic_trained=False,ppo_updates=0)
    write_json(ROOT/'report.json',report)
    lines=['# 从零监督重建及评分器修复','',
        '已完成教师标签接口、原生命令重放、随机初始化监督学习和真实引擎独立评估。评分器饱和导致的一个监督种子移动学习失败已通过匹配修复消除；尚未证明超过旧正式模型或Rule AI，不发布、不晋级。','',
        '原网络首轮：768训练局6600条决策，192验证局1667条，192测试局1616条，192教师参考局、1280学员评估。12局102动作经RL重放逐步一致，原正式EXE114个含终局状态逐步一致。两个种子固定40epoch，均无PPO更新。', '',
        '| 网络 | 种子 | 验证精确动作 | 测试精确动作 | 测试MOVE | 测试ATTACK |','|---|---:|---:|---:|---:|---:|']
    for seed in ('301','302'):
        r=original['models'][seed]
        lines.append(f"| 原Tanh | {seed} | {r['final_validation']['exact']:.2%} | {r['test']['exact']:.2%} | {r['test']['per_type']['MOVE']['exact']:.2%} | {r['test']['per_type']['ATTACK']['exact']:.2%} |")
    for seed in ('301','302'):
        r=manifest['models'][seed]; t=r['test']
        lines.append(f"| 修复ReLU | {seed} | {r['history'][-1]['validation']['exact']:.2%} | {t['exact']:.2%} | {t['per_type']['MOVE']['exact']:.2%} | {t['per_type']['ATTACK']['exact']:.2%} |")
    lines += ['', '第二轮只替换动作评分器两层Tanh为ReLU，保持原context、层宽、特征、参数数、随机起点tensor、训练数据及预算。旧Tanh302对移动样本的第二隐藏层100%饱和，平均导数3.884e-7，MOVE候选分数与SKIP几乎相等；其训练移动标签2472条全部预测SKIP。这是该监督失败的直接机制，不能当作全部历史PPO失败的唯一根因。', '',
        f'新测试192局1642条：{len(new_initial_episodes)}局首次观测未在训练/验证首次观测出现，{len(new_layout_episodes)}局布局未出现。种子隔离不等于布局隔离，所有主指标保留完整分母；另报未见子集：','']
    for seed,r in models.items():
        lines.append(f"- seed{seed}：未见初态 {r['subsets']['unseen_initial']['metrics']['exact']:.2%}，未见布局 {r['subsets']['unseen_layout']['metrics']['exact']:.2%}。")
    lines += ['','## 新库真实战斗','',
        '新库87000000，192场原生教师参考，两个学员和旧正式v002各640评估，共1920局。确定性和采样均报告；原始失败保留，不筛选。左右为RL所在攻击方/防守方。', '',
        '| 模型 | 选择方式 | 农民等量左/右 | 剑士等量左/右 | 木桩农民胜率/平均行动 | 木桩剑士胜率/平均行动 |',
        '|---|---|---|---|---|---|']
    for label,policies in summaries.items():
        for policy,s in policies.items():
            a,d=s['attacker'],s['defender']; pea=d['dummy/peasant']; sword=d['dummy/swordsman']
            lines.append(f"| {label} | {policy} | {a['equal/peasant']['win_rate']:.2%}/{d['equal/peasant']['win_rate']:.2%} | {a['equal/swordsman']['win_rate']:.2%}/{d['equal/swordsman']['win_rate']:.2%} | {pea['win_rate']:.2%}/{pea['mean_steps']:.2f} | {sword['win_rate']:.2%}/{sword['mean_steps']:.2f} |")
    lines += ['',f"全部1920局正常全灭终局：{normal}；协议/非法/兜底/截断异常均为0。教师等量参考：{json.dumps({g:v for g,v in teacher_summary.items() if g.startswith('equal/')},ensure_ascii=False)}。", '',
        '相对旧正式模型的逐布局配对置信区间见report.json。模仿教师与超过教师是不同任务，不能把97%动作匹配率当成97%胜率。训练教师没有SKIP标签，本轮没有教授等待取舍。木桩会自动反击，Rule教师自身也会失败；采集仅说明标签忠实，并不保证教师最优。advantage组强侧交替，聚合值不等于“RL始终占优”的胜率。','',
        'critic未训练、PPO步数0；下一阶段须先处理教师在弱项上的策略质量，再做单独价值预热与胜负目标PPO，不直接把随机critic接上旧奖励训练。旧v001/v002、普通EXE、模式菜单及木桩1000保护保持。此轮未发布，旧阶段1B和最终击败Rule门槛保持。','',
        '复核：`python verify_supervised.py --run-dir runs/supervised_20261019_rebuild_v1`；`python report_supervised.py`。原始gzip状态、原生命令、NPZ、最终及随机起点、中文TensorBoard和逐局日志完整保留。']
    # Generated report is a training artifact, like the adjacent JSON evidence.
    (ROOT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='complete',evaluated=evaluated,all_normal=normal,models=models),ensure_ascii=False))


if __name__=='__main__':
    main()
