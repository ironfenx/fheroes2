"""Summarize all reward seeds without treating the best seed as acceptance."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from train_curriculum import write_json, sha256


def wilson(wins, battles):
    z = 1.959963984540054
    rate = wins / battles
    denominator = 1 + z * z / battles
    center = (rate + z * z / (2 * battles)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / battles + z * z / (4 * battles * battles)) / denominator
    return [center - radius, center + radius]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, nargs="+")
    parser.add_argument("--contact-audit", type=Path, nargs="+", default=[])
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--exchange", type=Path)
    parser.add_argument("--approach", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, by_version = [], defaultdict(list)
    training_battles = validated_training_battles = completed_rounds = 0
    experiments = []
    for directory in args.runs:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        completed_rounds += sum(len(t["rounds"]) for t in manifest["trials"])
        experiments.append(dict(directory=str(directory.resolve()), status=manifest["status"], arguments=manifest["arguments"]))
        episode_logs = {p.parent.resolve(): [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
                        for p in directory.glob("*/training_episodes.jsonl")}
        training_battles += sum(len(episodes) for episodes in episode_logs.values())
        for trial in manifest["trials"]:
            if not trial["rounds"]:
                continue
            result = trial["rounds"][-1]
            details = result["gate_details"]
            row = dict(experiment=directory.name, reward=trial["reward_version"], seed=trial["seed"],
                       actor_logit_scale=trial.get("initial_actor_logit_scale", 1.),
                       policy_version=trial.get("policy_version", "current"),
                       gamma=trial.get("ppo", {}).get("gamma", .99),
                       training_counts=manifest["arguments"].get("training_counts", [12, 20, 28, 40]),
                       training_round=result["round"] + 1,
                       swordsman_macro=details["swordsman"]["macro_win"],
                       side_win=details["swordsman"]["side_win"], peasants=details["peasant"]["macro_win"],
                       gain=details["combined_gain"], validation_gate=result["validation_gate"],
                       trained_actions=sum(r["trained_actions"] for r in trial["rounds"]),
                       total_timesteps=result["total_timesteps"], checkpoint=result["checkpoint"],
                       checkpoint_sha256=sha256(result["checkpoint"]),
                       side_wilson95=[wilson(result["validation"][f"{s}/equal/swordsman"]["wins"],
                                            result["validation"][f"{s}/equal/swordsman"]["battles"])
                                      for s in ("attacker", "defender")])
            rows.append(row)
            trial_directory = Path(result["checkpoint"]).parent
            episodes = [episode for episode in episode_logs[trial_directory.resolve()]
                        if episode["step"] <= result["total_timesteps"]]
            validated_training_battles += len(episodes)
            actions, reward_parts = Counter(), Counter()
            for episode in episodes:
                actions.update(episode["actions"])
                reward_parts.update(episode["reward_breakdown"])
            equal_validation = [r for side in ("attacker", "defender")
                                for r in json.loads((trial_directory / f"validation_round{result['round']}_{side}.json").read_text(encoding="utf-8"))["episodes"]
                                if r["group"] == "equal/swordsman"]
            row["training_diagnostics"] = dict(battles=len(episodes), actions=dict(actions),
                complete_episode_actions=sum(actions.values()),
                mean_reward_parts={k: v / len(episodes) for k, v in reward_parts.items()},
                validation_swordsman_skips=sum(r["actions"].get("SKIP", 0) for r in equal_validation),
                validation_swordsman_actions=sum(sum(r["actions"].values()) for r in equal_validation),
                validation_attack_opportunities=sum(r["attack_opportunities"] for r in equal_validation),
                validation_attacks_when_available=sum(r["attacks_when_available"] for r in equal_validation))
            label = f"{row['reward']}（{row['training_round']}轮）"
            if row["actor_logit_scale"] != 1.:
                label += f"／初始 actor×{row['actor_logit_scale']}"
            label += f"／{row['policy_version']}／训练数量{','.join(map(str, row['training_counts']))}"
            if row["gamma"] != .99:
                label += f"／gamma={row['gamma']:g}"
            by_version[label].append(row)
    summary = dict(completed_rounds=completed_rounds, completed_trials=len(rows), experiments=experiments,
                   trials=rows, completed_training_battles=training_battles,
                   validated_training_battles=validated_training_battles,
                   unvalidated_training_battles=training_battles - validated_training_battles,
                   new_training_actions=sum(r["trained_actions"] for r in rows))
    text = ["# 阶段 1 奖励对照结果", "", "这是开发验证结果；尚不能据此宣布独立验收通过或击败完整 Rule AI。", "",
            "| 奖励／累计轮数 | PPO 种子 | 左方剑士 | 右方剑士 | 双侧均值 | 相对基准布局宏差 | 差值 95% 区间 | 开发门槛 |",
            "|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        gain = row["gain"]
        label = f"{row['reward']}（{row['training_round']}轮）"
        if row["actor_logit_scale"] != 1.:
            label += f"／actor×{row['actor_logit_scale']}"
        label += f"／{row['policy_version']}／训练数量{','.join(map(str, row['training_counts']))}"
        if row["gamma"] != .99:
            label += f"／gamma={row['gamma']:g}"
        text.append(f"| {label} | {row['seed']} | {row['side_win'][0]:.1%} | {row['side_win'][1]:.1%} | {row['swordsman_macro']:.1%} | "
                    f"{gain['layout_macro_gain'] * 100:+.1f} 点 | [{gain['lower95'] * 100:+.1f}, {gain['upper95'] * 100:+.1f}] 点 | {'通过' if row['validation_gate'] else '未通过'} |")
    text += ["", "| 奖励 | 完成种子数 | 剑士中位数 | 最差种子 | 农民最低宏胜率 |", "|---|---:|---:|---:|---:|"]
    for version, values in by_version.items():
        rates = [r["swordsman_macro"] for r in values]
        text.append(f"| {version} | {len(values)} | {np.median(rates):.1%} | {min(rates):.1%} | {min(r['peasants'] for r in values):.1%} |")
    text += ["", f"共完成 {completed_rounds} 个已验证训练轮次；截至各试验最后已验证检查点，记录 {validated_training_battles:,} 场完整训练对局、{summary['new_training_actions']:,} 次新增训练行动。全部日志包含 {training_battles:,} 场完整对局，其中 {training_battles - validated_training_battles:,} 场属于额外未验证训练。行动数按 manifest 的实际训练步数统计，包括轮末尚未结束对局的行动；完整对局长度之和不等于全部行动数。表中列出各实验每个种子的最后一轮；同一种子的追加轮不作为新的独立种子。逐种子 Wilson 胜率区间和检查点哈希见 comparison_summary.json。",
             "", "三种基本方案分别为：A 保留 melee_v2；B 仅胜负与有符号材料变化，撤除攻击、SKIP、推进和受威胁格偏好；C 在 B 上加入 0.2 权重的有界、按时序判断的安全接敌势能。D（equal_cost）仅把 B 的己方损失权重从 1.25 改为 1.0。E（exchange）在 D 上加入权重 2 的有界交换胜率势能：只用于已经接触的普通单堆剑士，以可见 HP 计算；终局势能为 0，折扣使用 PPO 实际 gamma，随后须退出复验。所有方案都没有接收 Rule AI 的动作标签。",
             "", "第一轮对照使用相同冻结起点、场景分布和请求训练行动预算（每种子约 12,000 次行动）；追加轮从对应种子的检查点继承权重及优化器，累计训练量约 24,000 次，必须按轮数区分比较。完整 64 局批次可能稍微超过请求预算，实际行动数保存在 manifest。两侧按相同权重统计，验证时恢复 PPO 的随机状态，防止验证统一重置训练种子。所有候选始终合法且可选。",
             "", "差值区间按可见布局分组，对同布局两侧结果共同重采样；这避免把相同布局上的多局当作完全独立样本。当前按等量剑士比较两种适用基准中较强者。中位和最差种子均须关注，不能把最高种子的验证结果当作稳定成绩。",
             "", "固定目标为等量近战每兵种双侧宏胜率 ≥70%、每侧 ≥60%，剑士相对较强基准的布局宏提升 ≥3 个百分点且配对差值 95% 下界 >0；随后完成两批封存场景、确定性与采样评估，检查旧能力保留。临时奖励还需衰减／退出后复验。",
             "", "未通过时保留未通过状态，原 v001/v002 保持不变，不发布新基线，不进入两堆协作、远程或法术课程。封存测试只有在开发判断充分后使用；使用后若继续调参，应把它转为开发数据并重新封存测试。",
             ""]
    if any(r["reward"] in ("melee_stage1_o_win", "melee_stage1_o_win_push") for r in rows):
        text += ["## O：纯胜负回报", "", "正常取胜只给 +10，失败或异常终局给 −10；o_win 版本的所有中间奖励为 0。gamma=1 使完整终局回报不因对局长度而折扣。三个随机种子从原 v002 独立训练，完整合法 mask 保留；此组同时改变奖励、折扣与探索配置，不能将差异归因于单一奖励项。没有接收 Rule AI 动作标签，没有使用封存测试。", ""]
    if any(r["reward"] == "melee_stage1_o_win_push" for r in rows):
        push_rows = [r for r in rows if r["reward"] == "melee_stage1_o_win_push"]
        text += ["### O-P：仅木桩推进信号", "", "只在木桩且未结束时，MOVE 按合法目的地带来的路径距离改善给有界奖励，SKIP 受罚；等量及优势场景仍只按终局胜负计分。第一批三个种子的等量剑士宏胜率为 "
                 + "、".join(f"{r['swordsman_macro']:.1%}" for r in push_rows)
                 + "，双侧均未满足固定阶段门槛；三者在 100 场木桩农民验证中都触发 1000 回合保护。后续把木桩 SKIP 惩罚从 0.2 提高到 1.0 的单种子 20 场筛查中，木桩剑士 20/20 获胜但平均 126.8 步，农民 0/20 超时。保留 v002 共享网络的单种子筛查出现等量剑士双侧不平衡（9/20 对 14/20）且基准配对显著为负；均为未通过的开发试验。", ""]
    if any(r["reward"] == "melee_stage1_f_regret" for r in rows):
        text += ["## F：残局取舍与探索诊断", "", "F 在 D 的材料／胜负基础上，使用受限交换模型的 Q 值计算临时 regret：权重 ×（所选 ATTACK 或 SKIP 的值 − 两者较大值）。仅适用于已接触的普通单堆剑士；其它合法动作仍可选择，晋级前仍须退出辅助奖励。F 额外包含 1、2、3、4、6、8 人数教学，其它标准评估不变；训练预算为每种子两轮、每轮 24,000 次行动，因此不把它与旧方案视为只改变奖励的等预算实验。",
                 "", "真实策略概率诊断显示，原 v002 在简化计算认为 SKIP 更有利的接触状态中，SKIP 概率中位数约 3.3e-8；F 首轮最高候选仍低于 1e-6。两者都没有实际选择接触后 SKIP。仅增加奖励没有充分恢复已饱和策略的探索。见 ../stage1_20261008_learning_diagnostic/manifest.json。",
                 "", "据此单独做初始 actor 输出 ×0.1 的探索对照：保留全部动作排序、其它权重及优化器状态，仅对缩放输出层重置 Adam 状态；训练和部署均不强制动作。缩放后的概率分布、完整合法 mask、检查点保存／重载和源模型未改动已检查。此改动只作用于各试验初始模型，后续评分由训练决定。各实验的实际配置及采样范围记录在 comparison_summary.json。", ""]
    if any(r["policy_version"] == "exchange_v1" for r in rows):
        text += ["## 输入与 G 课程修正", "", "exchange_v1 为独立策略类，新增 14 项普通单堆近战机械关系：双方实际血量／数量比例、首个单位剩余 HP、伤害上下界相对目标 HP、接触与下一次攻击可达性、已行动状态、顺序差。模型接收的是可见战斗机械量，不是动态规划的最优动作或 Rule AI 的动作标签。额外输入在特殊能力、士气／幸运、英雄、宽体／飞行／射手、攻城或多堆时关闭。迁移兼容权重并将新增输入权重置零，初始预测保持一致；因层尺寸变化重置优化器并记录，旧策略类继续支持加载。",
                 "", "原 F 在木桩上也使用了假设敌方持续攻击的交换奖励，这个适用条件错误保留在历史试验中。G 显式根据逐局场景只对 Rule AI 启用交换 regret，加入可退出的 0.5 权重接敌势能与每步 0.02 成本，并提高 regret 权重到 10。新阶段门槛同时核验木桩平均行动 ≤25；赢下拖延对局仍不算合格。",
                 "", "四剑士课程仅用于阶段 1 内部教学：受限交换计算给出持续攻击 17.5%、最优攻击／SKIP 93.6% 的示例，随后仍须真实引擎训练和独立教学复验。标准数量组、原 70% 目标和基准提升条件保留；教学子组成绩不会冒充阶段 1 总体验收。", ""]
    summary["development_confirmations"] = []
    for directory in args.confirmation or []:
        confirmation = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if "arguments" not in confirmation:
            continue
        summary["development_confirmations"].append(dict(directory=str(directory.resolve()), **confirmation))
        config = confirmation["arguments"]
        text += [f"## 扩大开发复验：{directory.name}", "",
                 f"检查点：{confirmation['checkpoint']}。范围：{confirmation['scope']}。场景种子起点 {config['seed_start']}，数量 {config['counts']}，每兵种每侧每策略 {config['per_group']} 场；属于开发复验，封存测试未消费。重复使用同一开发场景不作为新的独立测试批次。",
                 "", "| 策略 | 左方剑士 | Wilson 95% 区间 | 右方剑士 | Wilson 95% 区间 | 双侧均值 |",
                 "|---|---:|---:|---:|---:|---:|"]
        policies = [("wait_attack", "等待接敌"), ("heuristic", "最短路攻击"), ("v002", "原 v002"), ("candidate", "候选确定性")]
        if "attacker_candidate_sampled" in confirmation["results"]:
            policies.append(("candidate_sampled", "候选采样"))
        for policy, label in policies:
            rates, intervals = [], []
            for side in ("attacker", "defender"):
                values = confirmation["results"][f"{side}_{policy}"]["equal/swordsman"]
                rates.append(values["win_rate"])
                low, high = wilson(values["wins"], values["battles"])
                intervals.append(f"[{low:.1%}, {high:.1%}]")
            text.append(f"| {label} | {rates[0]:.1%} | {intervals[0]} | {rates[1]:.1%} | {intervals[1]} | {np.mean(rates):.1%} |")
        gain = confirmation["paired_gain"]
        text += ["", f"确定性剑士宏胜率 {confirmation['candidate_macro_win']:.1%}，布局宏差 {gain['layout_macro_gain'] * 100:+.2f} 点，配对 95% 区间 [{gain['lower95'] * 100:+.2f}, {gain['upper95'] * 100:+.2f}] 点。复验状态：{confirmation['status']}；教学子组通过不能授予阶段 1 晋级。"]
        if "sampled_paired_gain" in confirmation:
            gain = confirmation["sampled_paired_gain"]
            text += ["", f"采样剑士宏胜率 {confirmation['sampled_macro_win']:.1%}，布局宏差 {gain['layout_macro_gain'] * 100:+.2f} 点，配对 95% 区间 [{gain['lower95'] * 100:+.2f}, {gain['upper95'] * 100:+.2f}] 点。"]
        peasants = [confirmation["results"][f"{s}_candidate"]["equal/peasant"]["win_rate"] for s in ("attacker", "defender")]
        text += ["", f"农民确定性双侧：{peasants[0]:.1%}／{peasants[1]:.1%}。单局 Wilson 区间描述各侧胜率，基准提升使用按布局分组的配对区间。"]
    summary["contact_audits"] = []
    for directory in args.contact_audit:
        audit = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        summary["contact_audits"].append(dict(directory=str(directory.resolve()), **audit))
        text += ["", f"## 行为复核：{directory.name}", "",
                 f"范围 {audit['stage']}，种子起点 {audit['seed_start']}，数量 {audit['counts']}；这是教学／行为复核，不代替标准阶段验收。", "",
                 "| 检查点 | 正常胜局／完整局数 | 平均行动 | 终局原因 |", "|---|---:|---:|---|"]
        for name, values in audit["evaluations"].items():
            text.append(f"| {name} | {values['wins']}／{values['battles']} | {values['mean_steps']:.2f} | {values['terminal_reasons']} |")
    if args.diagnostic:
        diagnostic = json.loads((args.diagnostic / "manifest.json").read_text(encoding="utf-8"))
        summary["contact_diagnostic"] = diagnostic
        text += ["", "## 接触后攻击落点诊断", "", "固定模型，以同一开发场景比较原动作、已有接触时原地攻击、已有接触时换位攻击。仅在目标、预估伤害和预估反击相同的候选中改变落点；这是诊断干预，不用于训练，不修改合法 mask。",
                 "", "| 策略 | 左方剑士 | 右方剑士 | 双侧均值 | 相对 v002 布局宏差与 95% 区间 |",
                 "|---|---:|---:|---:|---|"]
        for name, label in (("v002", "v002 原动作"), ("candidate", "候选原动作"), ("v002_hold", "v002 接触后原地攻击"), ("v002_rotate", "v002 接触后换位攻击")):
            rates = [diagnostic["evaluations"][f"{s}_{name}"]["summary"]["equal/swordsman"]["win_rate"] for s in ("attacker", "defender")]
            gain = diagnostic["paired_interventions"].get(name)
            difference = "参照" if gain is None else f"{gain['layout_macro_gain'] * 100:+.2f} 点 [{gain['lower95'] * 100:+.2f}, {gain['upper95'] * 100:+.2f}]"
            text.append(f"| {label} | {rates[0]:.1%} | {rates[1]:.1%} | {np.mean(rates):.1%} | {difference} |")
        text += ["", "引擎在执行前把整组命令参数混入 PCG 随机流，所以相同预估交换的攻击也可能产生不同的随机伤害。个别配对场景胜负改变不能单独证明站位改进；需要看独立场景上的稳定优势。两种干预都只改变已接触、可原地攻击时的选择，不能排除接敌前的战术提升。",
                 "", "候选网络没有读取 VT2 的 turn_order_rank：单独改变这个字段，网络实际输入不变。但 has_moved、速度和当前侧别已经读入，因此这个事实不能证明双单位场景缺失决策所需信息。当前没有证据需要扩大网络，也没有证明等待策略就是理论上限。"]
    if args.exchange:
        exchange = json.loads((args.exchange / "manifest.json").read_text(encoding="utf-8"))
        summary["exchange_diagnostic"] = exchange
        text += ["", "## 受限交换分析与真实执行验证", "", "建立单堆剑士接触后的随机交换模型：己方可以攻击或放弃行动，对手持续攻击，普通一次反击，伤害按引擎的整数范围独立均匀抽样；不含士气、幸运、法术、位置防御或接敌前移动。按 HP 总和递增计算动态规划，使用独立的小状态递归核对。",
                 "", "| 双方初始剑士数 | 持续攻击的计算胜率 | 最优攻击／放弃行动的计算胜率 |",
                 "|---|---:|---:|"]
        for row in exchange["restricted_exchange"]["equal_full_hp"]:
            text.append(f"| {row['count']} | {row['always_attack_win']:.2%} | {row['optimal_win']:.2%} |")
        text += ["", "明确例子：双方最后一名剑士均为 6 HP，每次伤害为 3–5。立即攻击不能杀死敌人，随后反击与敌方主动攻击合计至少 6，己方必败。放弃本次行动只承受一次攻击，己方存活并反击，下一次行动可以先击杀。这个例子说明接触后仍存在值得学习的 SKIP，而攻击利用率 100% 不能作为最优战术证明。",
                 "", "只把计算得到的取舍用作只读诊断基准，接敌前沿用 v002，原 mask 保留。真实引擎每侧 500 场：", ""]
        for name, label in (("v002", "原 v002"), ("v002_exchange_optimal", "交换诊断基准")):
            rates = [exchange["evaluations"][f"{s}_{name}"]["summary"]["equal/swordsman"]["win_rate"] for s in ("attacker", "defender")]
            text.append(f"- {label}：左 {rates[0]:.1%}，右 {rates[1]:.1%}，双侧 {np.mean(rates):.1%}。")
        gain = exchange["paired_interventions"]["v002_exchange_optimal"]
        text += ["", f"相对 v002 的布局宏差为 {gain['layout_macro_gain'] * 100:+.2f} 点，配对 95% 区间 [{gain['lower95'] * 100:+.2f}, {gain['upper95'] * 100:+.2f}]。这支持研究接触后交换取舍；诊断策略不是已训练模型，不能作为模型成绩发布。",
                 "", "上述计算在其假设范围内给出最优值，不能宣称为完整引擎的胜率上限。实际引擎会按命令改写 PCG 流，可见布局也可能带来信息；尚未证明这些条件下所有策略都无法达到原门槛。原阶段 1 的 70% 门槛及未通过状态保留，不凭简化计算直接晋级。",
                 "", "据此增加 E 奖励对照，使用原网络、原场景分布和每种子同等预算，只改变临时势能；通过开发门槛后仍须更大样本、采样策略、独立场景和辅助奖励退出复验。"]
    if args.approach:
        approach = json.loads((args.approach / "manifest.json").read_text(encoding="utf-8"))
        summary["approach_diagnostic"] = dict(directory=str(args.approach.resolve()), **approach)
        text += ["", "## 接敌与先手诊断", "",
                 f"固定检查点 {approach['checkpoint']}，每侧 {approach['arguments']['per_side']} 场开发对局，种子起点 {approach['arguments']['seed_start']}。对比原动作、接敌前等待与安全接近；模型参数保持不变：{approach['weights_unchanged']}。", "",
                 "| 接敌策略 | 左方剑士 | 右方剑士 | 双侧均值 | 相对原动作布局宏差与 95% 区间 |",
                 "|---|---:|---:|---:|---|"]
        for name, label in (("unchanged", "原动作"), ("wait", "等待"), ("safe", "安全接近")):
            rates = [approach["evaluations"][f"{side}_{name}"]["summary"]["equal/swordsman"]["win_rate"]
                     for side in ("attacker", "defender")]
            gain = approach["paired_interventions"].get(name)
            difference = "参照" if gain is None else f"{gain['layout_macro_gain'] * 100:+.2f} 点 [{gain['lower95'] * 100:+.2f}, {gain['upper95'] * 100:+.2f}]"
            text.append(f"| {label} | {rates[0]:.1%} | {rates[1]:.1%} | {np.mean(rates):.1%} | {difference} |")
        text += ["", "两种接敌干预均未显示稳定提升，不能据此固定等待或强制某类动作。源码和真实事件复核显示 has_attacked 只在主动攻击时置真、每回合重置；移动或 SKIP 后仍为假符合其含义。一个 RL step 可以包含下一引擎回合的敌方行动，不能仅据此认定字段或时序错误。该诊断不代替训练或阶段验收。"]
    text += ["", "## 动作与奖励诊断", "", "| 奖励／累计轮数 | 采样 SKIP 占比 | 验证剑士 SKIP 次数／行动数 | 有攻击机会时选择攻击 |",
             "|---|---:|---:|---:|"]
    for version, values in by_version.items():
        parts = [r["training_diagnostics"] for r in values]
        actions = Counter()
        for part in parts:
            actions.update(part["actions"])
        skip_rate = actions["SKIP"] / sum(actions.values())
        validation_skips = sum(p["validation_swordsman_skips"] for p in parts)
        validation_actions = sum(p["validation_swordsman_actions"] for p in parts)
        attacks = sum(p["validation_attacks_when_available"] for p in parts)
        opportunities = sum(p["validation_attack_opportunities"] for p in parts)
        text.append(f"| {version} | {skip_rate:.2%} | {validation_skips}／{validation_actions} | {attacks / opportunities:.2%} |")
    text += ["", "采样统计混合训练场景；验证统计只看等量剑士。验证 SKIP 可能发生于接敌前或接触后，不能把所有 SKIP 都认定为正确取舍。每个种子的各项平均训练奖励、动作数、实际训练量及检查点哈希保存在 comparison_summary.json；逐局原始记录仍在各实验目录。"]
    text += ["", "## 控制与本轮状态", "", "阶段 0 基础近战机制核验通过。这里记录的批次属于阶段 1 的连续开发工作；分阶段训练任务尚未完成。原 v001/v002 保留，封存的两批最终测试尚未运行。是否晋级按开发门槛和后续独立验收判定，暂停功能不取代原训练目标。",
             "", "暂停／继续／终止已经接入普通四模式、基础课程、阶段 0／1 和诊断入口。CMD 中按 P 暂停、R 继续、Q 终止并保存；也可双击桌面训练控制.cmd。真实 65 秒暂停后恢复、从暂停中终止和重载检查点均通过，见 ../control_verified_20261008/control_acceptance.json。",
             "", "接敌诊断没有支持固定等待。当前继续阶段 1 的纯胜负、无终局回报折扣训练对照，依据双侧开发验证和扩大复验决定后续方案。重复已停滞的权重更新不能视为进展。不得把简化模型的假设当成引擎定理，不得把同兵种单堆成绩当作多兵堆协作能力。",
             "", "![奖励对照](阶段1奖励对照.png)"]
    write_json(args.output / "comparison_summary.json", summary)
    (args.output / "阶段1奖励对照报告.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    figure, axis = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    # Keep the image legible; the tables and JSON retain every experiment.
    versions = list(by_version)[-12:]
    for i, version in enumerate(versions):
        rates = np.array([r["swordsman_macro"] for r in by_version[version]]) * 100
        axis.bar(i, rates.mean(), color="#92b6d5", width=.55)
        axis.scatter(np.full(len(rates), i) + np.linspace(-.12, .12, len(rates)), rates,
                     color="#183c65", zorder=3, label="各 PPO 种子" if i == 0 else None)
        axis.text(i, max(rates) + 1.5, f"中位 {np.median(rates):.1f}%", ha="center", fontsize=10)
    axis.axhline(70, color="#b64b44", linestyle="--", label="70% 胜率目标（另须通过基准比较）")
    labels = {"melee_v2": "A 原奖励", "melee_stage1_b": "B 材料＋胜负",
              "melee_stage1_c": "C 安全接敌势能", "melee_stage1_b_equal_cost": "D 材料等权",
              "melee_stage1_e_exchange": "E 交换势能", "melee_stage1_f_regret": "F 残局 regret", "melee_stage1_g_contact": "G 接敌＋残局"}
    axis.set_xticks(range(len(versions)), [f"{labels.get(group[0]['reward'], group[0]['reward'])}\n第 {group[0]['training_round']} 轮"
                                         + (f"\nactor×{group[0]['actor_logit_scale']}" if group[0]['actor_logit_scale'] != 1. else "")
                                         + ("\n交换输入" if group[0]['policy_version'] == "exchange_v1" else "")
                                         + ("\n四人教学" if group[0]['training_counts'] == [4] else "")
                                         for group in (by_version[v] for v in versions)])
    axis.tick_params(axis="x", labelsize=8)
    axis.set_ylim(0, 100)
    axis.set_ylabel("等量剑士双侧平均验证胜率 (%)")
    axis.set_title("阶段 1 奖励对照（末 12 组）：柱为种子均值，点为单个种子\n完整记录见报告表格；开发验证，不代表最终验收")
    axis.grid(axis="y", alpha=.2)
    axis.legend(loc="lower right")
    figure.savefig(args.output / "阶段1奖励对照.png", dpi=180)
    plt.close(figure)
    print(f"Reported {len(rows)} trials to {args.output}")


if __name__ == "__main__":
    main()
