# fheroes2 强化学习训练环境

> 2026-11-02 架构实验：新增默认关闭的 `--spatial`，保留原9768/256动作/旧网络，旧模型可原样加载；关系分支采用独立策略类与零残差迁移。`test_spatial_policy.py` 检查兼容，`train_spatial_stage.py` 做有限公平对照，`evaluate_spatial_policy.py` 做同快照完整战斗比较。40轮/臂、19,200局后空间47.92%与旧结构续训47.50%无明确差异，未通过阶段门槛，未发布或进入其他模块。实现、复现命令、数据表及限制见[阶段报告](../../RL协作/架构空间阶段_实施与验收_20261102.md)。

> 2026-10-29 三组BC采集补记：`ai_action_index == -1` 只表示当前样本无法精确标注，仍须无参数 `arena.step()` 继续至 `battle_over`。双方三组各10的20局实测223/243精确标签（91.77%），首包-1不等于整局不可用。新增 `ai_action_detail` 和仅供参考、不执行/不混入精确数据的 `ai_action_fallback`；详见[三组复核、验收与可复制命令](../../RL协作/复核与修复_BC三组场景验收_20261029.md)。9768维与原候选保持。

> 2026-10-29 BC 导出：新增 `engine(scene_file, "rule")`，双方由原生 Rule AI 控制，Python 只接收状态。状态带严格的 `ai_action_index` 和缺失原因；`export_rule_actions.py` 导出 obs/mask/action 与完整原始轨迹，未进行 BC 训练。用法、9768/10536 的覆盖差异与验收证据见[BC动作导出报告](../../RL协作/实现与验收_BC动作导出_20261029.md)。

> 2026-10-29：新增单一深网络large_candidate_v1（7616290参数）、有限场景多环境及资源预算入口。8环境5轮1200场工程验收通过，正式v018仍不替换。启动/续训/冻结评估/资源参数及已知限制见[本轮实现与验收](../../RL协作/实现与验收_网络容量训练管线资源限制_20261029.md)。普通菜单和旧模型结构保留；P80默认新架构新run，历史复现需显式--architecture legacy。


> 2026-10-27 审计工程修复：正式模型仍为 v018。旧 `vt2`（9768 维）保留兼容路径，新增独立 `vt2_spell_v1`（10536 维）、显式迁移 `spell_policy.py`、完整回归 `evaluate_release.py` 和强制门槛发布 `publish_model.py`。法术候选新增全局/召唤/复活/传送支持与可见预算，新增指标使用中文。新策略尚未训练或发布；实际结果、兼容开关及命令见[修复交接报告](../../RL协作/修复报告_全兵种全法术_20261027.md)。下方旧阶段状态保留作历史记录。

> 2026-10-20：用户暂时暂停推进，先建立双 AI 协作记录。统一入口见 [RL 协作](../../RL协作/README.md)，当前状态与模型身份以[共同台账](../../RL协作/当前进度与模型台账.md)为准。下方保留历史记录，不将旧“下一步”当作当前执行指令。

> 将 fheroes2 战斗引擎封装为 Gymnasium 兼容的强化学习环境，使用 PPO 算法训练战斗 AI。

基础兵种的自动训练与独立验收：见 [基础兵种训练说明](基础兵种训练说明.md)，或运行桌面的 `启动基础兵种训练.cmd`。该课程先训练农民、剑士，通过验收后才允许扩大范围。

2026-10-19 起新增从随机权重开始的监督重建入口 `train_supervised.py`，先采集原生 Rule AI 标签并验证逐步重放，再离线训练 actor，最后独立闭环评估。首轮范围、数据隔离和验收条件见 [监督重建协议](runs/supervised_20261019_protocol.md)。这是独立实验入口，正式模型选择和普通四模式仍使用原流程；监督模型的 critic 尚未训练，不应直接投入 PPO 续训。

监督重建已完成教师协议/逐步重放、评分器饱和修复及参考教师基础训练。两个随机种子在独立基础测试达到99.35%/99.14%动作准确率，农民左右对战与木桩均全部获胜，木桩农民约5步；剑士仍未可靠超过旧模型。后续接触时机监督显示：总体约98%准确率时，关键接触等待仅1/22学会，不能用总体准确率替代战斗能力。详见 [基础监督实战结果](runs/supervised_20261019_reference_v1/结果.md)、[接触时机结果](runs/supervised_20261019_contact_v1/结果.md) 和 [接续状态](runs/训练持续执行状态.md)。训练模型均在独立runs目录，尚未替换正式入口。

已完成一次匹配的关键等待标签加权验证：关键状态拟合提高到约86%–91%，但真实剑士和木桩能力退化，方案已淘汰。说明不能靠提高总体准确率或单一类别权重判断训练成功；[完整结果](runs/supervised_20261019_contact_weighted_v2/结果.md) 保留所有失败。下一步应解决等待条件泛化及基础保持，再预热价值网络并推进PPO。

接触残差隔离试验也未取得可靠胜率提升，未采用，见[结果](runs/supervised_20261019_residual_v1/结果.md)。新地图同时暴露未改来源模型的木桩停滞，纠正了此前基础已稳定的判断。随后按[学员轨迹纠错协议](runs/supervised_20261019_dagger_protocol.md)完成两轮DAgger式监督：640局采集4095条学员状态，3200局独立对照全部正常结束。两个学员新地图农民双侧及木桩100%、木桩农民约5步；剑士相对来源确定性无增益、采样增益区间跨0，因此仍不发布、不晋级。见[纠错结果](runs/supervised_20261019_dagger_v1/结果.md)。在此基础上冻结actor预热critic，再做有限预算PPO，结果见下一段；完整合法动作空间及普通模式保持，正式模型不覆盖。[接续状态](runs/训练持续执行状态.md)记录最新证据。

上述价值预热与PPO现已完成：960局当前策略采集、640局PPO、3200局独立对照均正常闭环。冻结actor预热使两模型独立测试回报MSE下降约92%/77%，动作概率不变，保留value_warm.zip；随后有限PPO没有可靠胜率增益且出现基础能力退化，不采用PPO候选、不发布。见[实战结果](runs/supervised_20261019_value_ppo_v1/结果.md)与[探索诊断](runs/supervised_20261019_value_ppo_v1/探索诊断.md)。关键等待已有采样，不能把全局低熵直接当失败根因；下一步检查战术训练信号和基础保持，而非继续参数扫描。

随后完成接触战术分支与全 actor PPO 的匹配对照：351/352 两个来源、每来源 shared/isolated 两臂，各训练512场并在新地图进行确定性和采样评估，总计2048场训练、4480场评估。独立审计逐条验证训练状态、动作 mask、执行反馈及GAE/returns，2048场全部通过；评估对局正常结束，农民与木桩保持，但孤立分支相对未更新来源及共享分支均未达到可靠提升门槛，因此不晋级、不发布。完整数据与配对区间见[接触分支试验结果](runs/supervised_20261019_contact_ppo_v1/结果.md)，审计入口为 `python audit_contact_ppo.py`。下一阶段须依据失败动作轨迹改变可检验机制，不追加相同配置预算。

---

## 目录结构

```
rl_env/
├── fheroes2_env.py          # Gymnasium 环境封装 (TCP Server + 奖励函数)
├── train_ppo.py             # PPO 训练脚本 (含 SB3 Wrapper)
├── vt2_observation.py       # VT2 常量、纯编码器、协议校验
├── test_vt2_encode.py       # 特征/容量/相对视角/自对弈回归
├── test_vt2_protocol.py     # 原始协议及整局通信测试
├── test_vt2_training.py     # 从零训练和真实自对弈验收
├── test_random_agent.py     # 随机基线测试
├── test_reward.py           # 奖励函数单元测试 (10 个用例)
├── .venv/                   # Python 虚拟环境
├── ppo_fheroes2_tensorboard_zh/ # 中文 TensorBoard 日志 (训练后生成)
├── ppo_fheroes2_baseline.zip  # 训练模型权重 (训练后生成)
└── README.md                # 本文档
```

---

## 一、系统架构

### 整体通信链路

```
┌─────────────────────────────┐         TCP Socket (127.0.0.1:8080)
│  fheroes2 (C++)             │◄──────────────────────────────────────┐
│  battle_rl_bridge.cpp       │   4字节大端长度前缀 + JSON UTF-8 负载   │
│  - serializeState() → JSON  │                                        │
│  - parseActionToCommands()  │                                        │
└─────────────────────────────┘                                        │
                                       ┌────────────────────────────────┘
                                       │  Python RL 训练端              │
                                       │                                │
                                       │  Fheroes2Env (gym.Env)         │
                                       │    │ _calculate_reward()       │
                                       │    ▼                           │
                                       │  Fheroes2SB3Wrapper            │
│    │ Box(9768,) + Discrete(256) │
                                       │    ▼                           │
                                       │  PPO (stable-baselines3)       │
                                       └────────────────────────────────┘
```

### 三层抽象

| 层级 | 文件 | 观测空间 | 动作空间 | 职责 |
|------|------|---------|---------|------|
| **L1: 原始环境** | `fheroes2_env.py` | JSON dict (变长) | dict `{type, target_uid, ...}` | TCP 通信 + 奖励计算 |
| **L2: SB3 Wrapper** | `train_ppo.py` | `Box(9768,) float32` | `Discrete(256)` | 观测编码 + 动作映射 |
| **L3: PPO 训练器** | `train_ppo.py` | 自动处理 | 自动处理 | 策略学习 + 日志 + 保存 |

---

## 二、任务 1：奖励函数实现

### 2.1 奖励公式

每一步的奖励由四个组件相加：

```
total_reward = hp_diff + kill_bonus + time_penalty + terminal
```

#### 组件 1：HP 差（战力差）

遍历 `units` 列表，按 `side` 字段分别统计双方总生命值，计算变化量：

```python
enemy_hp_before    = sum(u.hp_total for u in units if u.side == enemy_side)
enemy_hp_after     = sum(u.hp_total for u in next_units if u.side == enemy_side)
friendly_hp_before = sum(u.hp_total for u in units if u.side == agent_side)
friendly_hp_after  = sum(u.hp_total for u in next_units if u.side == agent_side)

enemy_hp_decrease    = enemy_hp_before - enemy_hp_after       # >0 = 打了敌人
friendly_hp_decrease = friendly_hp_before - friendly_hp_after  # >0 = 自己挨打

hp_diff = reward_hp_weight * (enemy_hp_decrease - friendly_hp_decrease)
```

**默认权重** `reward_hp_weight = 1.0`，造成 1 点伤害 = +1 奖励，受到 1 点伤害 = -1 惩罚。

#### 组件 2：消灭兵团奖励

通过 `uid` 匹配前后状态中的敌方单位，检测 `count` 或 `hp_total` 是否归零：

```python
was_alive = unit_before.count > 0 and unit_before.hp_total > 0
is_dead   = unit_after.count == 0 or unit_after.hp_total <= 0
if was_alive and is_dead:
    kills += 1

kill_bonus = reward_kill_bonus * kills   # 默认 +50.0 × 击杀数
```

鼓励集火消灭敌方兵团，而非分散伤害。

#### 组件 3：时间惩罚

每步固定负奖励，防止 AI 拖延：

```python
time_penalty = -reward_time_penalty   # 默认 -0.1 / 步
```

#### 组件 4：终局奖励

仅在 `battle_over == True` 时触发，通过存活单位数判断胜负：

```python
if enemy全灭 and 我方存活:
    terminal = +reward_win_bonus      # 默认 +500.0
elif 我方全灭 and 敌方存活:
    terminal = -reward_lose_penalty   # 默认 -500.0
```

### 2.2 可配置参数

所有奖励系数在 `Fheroes2Env.__init__()` 中配置：

```python
env = Fheroes2Env(
    port=8080,
    agent_side="attacker",         # RL 代理控制方
    reward_hp_weight=1.0,          # HP 差权重
    reward_kill_bonus=50.0,        # 击杀奖励
    reward_time_penalty=0.1,       # 时间惩罚
    reward_win_bonus=500.0,        # 胜利奖励
    reward_lose_penalty=500.0,     # 失败惩罚
)
```

### 2.3 奖励明细追踪

`step()` 返回的 `info` 字典包含 `reward_breakdown`，便于训练时分析：

```python
obs, reward, done, trunc, info = env.step(action)
print(info["reward_breakdown"])
# {'hp_diff': 20.0, 'kill_bonus': 0.0, 'time_penalty': -0.1, 'terminal': 0.0, 'total': 19.9}
```

### 2.4 单元测试

`test_reward.py` 包含 10 个测试用例，覆盖所有场景：

```bash
.venv\Scripts\python.exe test_reward.py
```

| 测试 | 场景 |
|------|------|
| `test_no_change` | 无变化，仅时间惩罚 |
| `test_damage_enemy` | 对敌造成伤害 |
| `test_took_damage` | 自身受伤 |
| `test_kill_enemy_stack` | 消灭敌方兵团 |
| `test_win_battle` | 战斗胜利终局 |
| `test_lose_battle` | 战斗失败终局 |
| `test_defender_side` | 防守方视角 |
| `test_multiple_kills` | 单回合多目标击杀 |
| `test_none_states` | None 状态安全处理 |
| `test_custom_weights` | 自定义权重验证 |

---

## 三、任务 2：PPO 训练脚本

### 3.1 SB3 兼容 Wrapper

stable-baselines3 的 PPO 要求标准化的 `Box` 观测空间和 `Discrete` 动作空间，但 `Fheroes2Env` 使用 JSON dict。`Fheroes2SB3Wrapper` 负责两者之间的转换。

#### VT2 观测编码（9768 维 float32）

协议版本为 `schema_version="vt2"`；终局包也保留完整最终单位状态。观测空间是
`Box(-1.0, 1.0, (9768,), np.float32)`，动作仍为 `Discrete(256)`。

| 半开区间 | 内容 |
|---|---|
| `[0:3840]` | 40 单位 × 96 特征 |
| `[3840:3888]` | 48 全局特征 |
| `[3888:4680]` | 99 格 × 8 通道（channel-major） |
| `[4680:5160]` | 40 个关系槽 × 12 特征 |
| `[5160:5672]` | 128 个 spell ID × 4 特征 |
| `[5672:9768]` | 256 个候选动作 × 16 特征 |

完整逐项索引见 [VT2 实施规格](VT2_通用战斗信息与观测空间扩展改造文档.md) 和
[vt2_observation.py](vt2_observation.py) 的 `UNIT_NAMES / GLOBAL_NAMES / BOARD_NAMES /
RELATION_NAMES / SPELL_NAMES / ACTION_NAMES`。常量、校验和纯编码器放在同一模块，
`train_ppo.py` 使用该编码器，`fheroes2_env.py` 只校验原始协议。

单位按 UID 升序排列，死亡单位仍占槽；关系和动作目标通过 `unit_slot_uids` 映射。
己方以当前行动单位所属阵营为准，编码为 +1，敌方为 -1。UID 本身不输入网络。
缺失的数值特征为 0；棋盘格使用 `(cell+1)/99`，缺失格为 0；ID 使用 `(id+1)/count`。
所有归一化在编码器内截断，并断言维度、float32、有限值和 [-1,1] 边界。

单位保留完整 `abilities/weaknesses` 参数和状态位/剩余回合；棋盘包含障碍、双方占格、
可达格、敌方威胁、护城河、防御结构状态和城门通行状态。关系中的 `path_distance`
是到目标相邻攻击位置的最短移动距离，无法到达为 -1，编码时除以 30。
威胁图按敌军下一次行动的剩余速度查询，包含射击并保留定身影响，不受已行动标记影响。
伤害使用引擎的战斗修正；预计击杀及反击是首击估计，不含随机暴击、额外范围目标或后续连击模拟。

`action_features[i]` 直接从 `valid_actions[i]` 生成，动作协议对象不夹带特征。
`action_masks()[i]` 与动作槽 valid 位一致。SPELLCAST/RETREAT/SURRENDER 类型位保留为 0，
本次不生成这些动作。单位 >40、动作 >256 或法术 ID >=128 会抛出 `VT2ProtocolError`，
关闭该局连接并设置 `_episode_truncated=True`；异常的 `truncated` 属性也是 True。
错误会中止训练，不能静默截断容量后继续。

**模型不兼容：VT1 必须使用 `python train_ppo.py --fresh` 从零训练。**
加载模型同时检查 Box(9768) 和 Discrete(256)。每个保存的模型旁写入
`*.metadata.json`，包含 schema、obs_dim、max_actions 和 git commit。
自对弈推理的观测、mask 和返回动作完全来自回调参数中的同一个状态。

#### 动作映射

```python
action_space = Discrete(256)

# step(action) 内部:
if 0 <= action < len(valid_actions):
    action_dict = valid_actions[action]   # 直接索引
else:
    action_dict = valid_actions[0]         # 超范围 → SKIP (总是有效)
```

### 3.2 PPO 超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `policy` | `MlpPolicy` | 2 层 MLP (256, 256) |
| `learning_rate` | `3e-4` | 学习率 |
| `n_steps` | `1024` | 每次 PPO 更新的步数 |
| `batch_size` | `64` | 小批量大小 |
| `n_epochs` | `10` | 每次更新的训练轮数 |
| `gamma` | `0.99` | 折扣因子 |
| `ent_coef` | `0.01` | 熵正则化（鼓励探索） |
| `clip_range` | `0.2` | PPO 裁剪范围 |
| `total_timesteps` | `50000` | 总训练步数 |

### 3.3 EpisodeInfoCallback

自定义回调类，每个 episode（一局战斗）结束时：
- 打印到控制台：episode 编号、步数、总奖励、耗时、累计步数
- 记录到 TensorBoard：`局统计/总奖励`、`局统计/步数`、`局统计/用时_秒`

### 3.4 模型保存

训练完成（或被 Ctrl+C 中断）后，自动保存：
- `ppo_fheroes2_baseline.zip` — PPO 模型权重
- `ppo_fheroes2_tensorboard_zh/` — 中文 TensorBoard 日志目录

---

## 四、使用指南

### 4.1 环境准备

#### 依赖安装（已完成）

```bash
cd C:\Users\Windows\fheroes2\src\rl_env
.venv\Scripts\python.exe -m pip install gymnasium stable-baselines3[extra] tensorboard
```

#### fheroes2 游戏准备

确保 `build\Release\` 目录包含：

```
build/Release/
├── fheroes2.exe               # 编译好的可执行文件 (含 RL bridge)
├── SDL2.dll                   # 依赖库
├── SDL2_mixer.dll
├── zlib.dll
├── data/                      # 原版 HoMM2 AGG 数据
├── maps/                      # 原版 HoMM2 地图
├── anim/                      # 原版 HoMM2 动画
└── files/data/resurrection.h2d  # fheroes2 自带资源
```

### 4.2 启动训练

常规训练使用两个桌面启动器：`启动RL训练.cmd` 和 `启动训练监控.cmd`。训练脚本负责 Python 通信与游戏启动；TensorBoard 独立观察数据。

#### 训练入口：Python PPO 训练脚本

```bash
cd C:\Users\Windows\fheroes2\src\rl_env
.venv\Scripts\python.exe train_ppo.py
```

脚本先显示左右两方模式菜单：用户/RL、规则 AI/RL、RL 自对弈、木桩训练；随后要求选择模型使用方式：继承并覆盖、继承并另存新版本、创建新模型。

#### 游戏进程

```powershell
cd C:\Users\Windows\fheroes2\build\Release
$env:FHEROES2_RL_PORT=8080
.\fheroes2.exe
```

普通模式下按提示启动游戏；木桩模式只需首次进入 Battle Only 配置双方兵种并点击开始，随后自动重复战斗。木桩模式在 1000 回合后仍未结束时判木桩方获胜、RL 方失败，防止战斗永久停滞。

#### TensorBoard 监控

```bash
cd C:\Users\Windows\fheroes2\src\rl_env
.venv\Scripts\tensorboard.exe --logdir ./ppo_fheroes2_tensorboard_zh/
```

浏览器打开 `http://localhost:6006` 查看训练曲线。每场战斗结束立即写入 RL 行动步数、奖励、胜负和动作统计；策略参数与状态空间指标每 10 场更新一次。

### 4.3 训练流程说明

```
┌─ 训练循环 ────────────────────────────────────────────────────┐
│                                                                │
│  1. PPO 调用 env.reset()                                       │
│     → Python TCP Server 等待 C++ 连接                          │
│     → 用户在游戏中发起战斗                                      │
│     → C++ 连接 Python, 发送第一个 state                        │
│                                                                │
│  2. PPO 循环调用 env.step(action)                              │
│     → Python 发送 action JSON 给 C++                           │
│     → C++ 执行动作, 发送下一个 state                           │
│     → Python 计算奖励, 返回 (obs, reward, done, ...)           │
│                                                                │
│  3. 战斗结束 (done=True)                                       │
│     → C++ 关闭连接                                              │
│     → PPO 回到步骤 1, 等待下一场战斗                            │
│     → 用户在游戏中发起新战斗                                    │
│                                                                │
│  4. 累计 total_timesteps 后训练完成                            │
│     → 保存模型 ppo_fheroes2_baseline.zip                       │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

> **注意：** 每局战斗结束后，需要手动在游戏中发起新战斗才能继续训练。这是因为 fheroes2 的战斗是在冒险地图上触发的，不是自动循环的。

### 4.4 可选参数

```bash
# 更长训练
.venv\Scripts\python.exe train_ppo.py --timesteps 100000

# 训练防守方
.venv\Scripts\python.exe train_ppo.py --agent-side defender

# 自定义超参数
.venv\Scripts\python.exe train_ppo.py --lr 1e-4 --n-steps 2048 --batch-size 128

# 强制 CPU 训练 (无 GPU 时)
.venv\Scripts\python.exe train_ppo.py --device cpu

# 指定端口
.venv\Scripts\python.exe train_ppo.py --port 9090
```

### 4.5 随机基线测试

在训练前可以用随机 agent 验证通信管道：

```bash
cd C:\Users\Windows\fheroes2\src\rl_env
.venv\Scripts\python.exe test_random_agent.py
```

同时启动 fheroes2（同上），随机 agent 从 `valid_actions` 中随机选动作执行，每步打印回合数/兵种名/动作类型。

### 4.6 奖励函数单元测试

```bash
cd C:\Users\Windows\fheroes2\src\rl_env
.venv\Scripts\python.exe test_reward.py
```

无需启动游戏，纯本地测试 10 个场景。

---

## 五、数据协议

### 5.1 网络通信

- **传输层：** TCP Socket, `127.0.0.1:8080`
- **Python 是 Server**（bind + listen + accept）
- **C++ 是 Client**（connect）
- **消息格式：** 4 字节大端长度前缀 + JSON UTF-8 负载

```
┌──────────────┬───────────────────────────────────┐
│ 4 bytes      │ N bytes                           │
│ length (BE)  │ JSON payload (UTF-8)              │
└──────────────┴───────────────────────────────────┘
```

### 5.2 State JSON 结构 (C++ → Python)

```json
{
  "type": "state",
  "turn_number": 3,
  "current_unit_uid": 100,
  "attacker_color": 1,
  "defender_color": 2,
  "is_siege": false,
  "board_width": 11,
  "board_height": 9,
  "units": [
    {
      "uid": 100,
      "monster_id": 7,
      "monster_name": "Archers",
      "side": "attacker",
      "is_current": true,
      "count": 10,
      "dead": 2,
      "hp_total": 200,
      "head_cell": 50,
      "tail_cell": 50,
      "is_wide": false,
      "is_flying": false,
      "is_archer": true,
      "is_reflected": false,
      "is_hand_fighting": false,
      "speed": 7,
      "attack": 15,
      "defense": 12,
      "shots_left": 24,
      "spell_effects": []
    }
  ],
  "heroes": {
    "attacker": {"name": "Knight", "power": 5, "spell_points": 20, ...},
    "defender": null
  },
  "turn_order": [100, 200, 101],
  "board_obstacles": [5, 30, 55],
  "valid_actions": [
    {"type": "SKIP"},
    {"type": "MOVE", "target_cell": 42},
    {"type": "ATTACK", "target_uid": 200, "move_cell": -1}
  ],
  "battle_over": false
}
```

### 5.3 Action JSON 结构 (Python → C++)

```json
{
  "type": "action",
  "action": {
    "type": "ATTACK",
    "target_uid": 200,
    "move_cell": -1
  }
}
```

支持的动作类型：

| type | 必需字段 | 说明 |
|------|---------|------|
| `SKIP` | 无 | 跳过回合 |
| `MOVE` | `target_cell` | 移动到指定格子 |
| `ATTACK` | `target_uid`, `move_cell` | 攻击目标单位 (-1 = 原地攻击) |
| `SPELLCAST` | `spell_id`, `target_cell` | 施放法术 |
| `RETREAT` | 无 | 撤退 |
| `SURRENDER` | 无 | 投降 |

---

## 六、C++ 端集成

RL 模式通过环境变量 `FHEROES2_RL_PORT` 激活。相关代码修改：

| 文件 | 修改内容 |
|------|---------|
| `battle_rl_bridge.h/cpp` | 新增 RLBridge 类：状态序列化 + Socket 通信 + 动作解析 |
| `battle_arena.h/cpp` | 添加 `_rlMode`, `_rlBridge`, `enableRLMode()`, `rlUnitTurn()` |
| `battle_main.cpp` | 检测 `FHEROES2_RL_PORT` 环境变量启用 RL 模式 |
| `CMakeLists.txt` | 添加 json 头文件路径 + ws2_32 链接 |

C++ 端在每个 AI 单位回合时：
1. 序列化战场状态为 JSON
2. 通过 Socket 发送给 Python
3. 阻塞等待 Python 返回动作 JSON
4. 解析动作为 `Battle::Command` 执行
5. 解析失败时打印原始 JSON 到 stderr，外层兜底 SKIP

---

## 七、常见问题

### Q: 游戏启动后提示 "data files not found"

确保 `build/Release/` 下有 `data/`, `maps/`, `anim/`, `files/data/` 四个子目录。详见 C++ 端的 `GetRootDirs()` 搜索逻辑。

### Q: PowerShell 运行 fheroes2.exe 无反应

检查 DLL 是否齐全（`SDL2.dll`, `SDL2_mixer.dll`, `zlib.dll`）。DLL 缺失时 Windows 可能静默退出。

### Q: 训练时 Python 端卡在 "Waiting for fheroes2 to connect"

需要在游戏中发起一场战斗。RL 模式只在战斗中激活，冒险地图上不会触发。

### Q: 一局战斗结束后训练暂停

SB3 会调用 `env.reset()` 等待新连接。需要在游戏中发起新战斗才能继续。

### Q: `ModuleNotFoundError: No module named 'stable_baselines3'`

```bash
.venv\Scripts\python.exe -m pip install "stable-baselines3[extra]" tensorboard
```

### Q: 如何调整奖励权重

```bash
# 在 train_ppo.py 中修改 Fheroes2Env 的构造参数
base_env = Fheroes2Env(
    port=port,
    agent_side=agent_side,
    reward_hp_weight=0.5,      # 降低 HP 差权重
    reward_kill_bonus=100.0,   # 提高击杀奖励
    reward_time_penalty=0.2,   # 加重时间惩罚
)
```

### Q: TensorBoard 看不到数据

确认 tensorboard 指向正确的日志目录，且训练至少完成了一个 PPO 更新周期（`n_steps` 步）。

## 当前训练协议（2026-09）

- 观测空间为 VT2 的 9768 维，包含单位、全局、棋盘、关系、法术和候选动作六个区块；旧模型必须使用 `--fresh` 重新训练。
- 动作空间保持 `Discrete(256)`，索引对应 C++ 状态中的 `valid_actions`；`SKIP` 固定为索引 0。非法索引不会随机替换动作，而是显式回退并记录反馈。
- 战斗结束时 C++ 会先发送 `battle_over=true`、`winner_side`、`battle_result` 和空 `valid_actions` 的终局包，再关闭连接。Python 只有收到终局包才将 episode 标记为 terminated；提前断线属于 truncated/protocol error。
- 每个后续状态的 `last_action_feedback` 会记录 `executed` 或 `fallback`、请求动作和拒绝原因。TensorBoard 额外记录 `reward/*`、`actions/*`、胜负、合法动作数量和协议异常。

## 启动方式

桌面上提供两个启动器：

1. `启动RL训练.cmd`：先对 `build\src\fheroes2\fheroes2.vcxproj` 做 Release 增量编译，然后运行 `train_ppo.py`。选择对战模式后，还需选择“继承并覆盖”“继承并另存新版本”或“创建新模型”。Python 进程负责 TCP 服务和 AUTO_LOOP 游戏进程。
2. `启动训练监控.cmd`：启动或复用 `127.0.0.1:6006` 的 TensorBoard，并打开浏览器。监控目录为 `ppo_fheroes2_tensorboard_zh`，图表标签统一使用中文。

模型选择中，“继承并覆盖”会直接更新最新健康模型文件；“继承并另存新版本”会先复制模型再训练，保留原文件；“创建新模型”会随机初始化并使用下一个版本号。命令行 `--resume` 仍等价于继承并另存新版本，`--fresh` 仍等价于创建新模型。

双击桌面启动器默认依次显示对战模式、模型使用方式、训练步数三个菜单。继承只使用与 VT2 兼容且参数正常的最新模型；VT1、不兼容或损坏的模型会跳过，不会阻止菜单显示。没有可继承模型时须选择“创建新模型”，不会把继承操作自动改为从零训练。


## 暂停、继续与终止训练（2026-10）

普通四模式入口、基础课程、阶段 0 诊断和阶段 1 对照均支持训练控制。
训练 CMD 中按 `P` 暂停、`R` 继续、`Q` 终止并保存；`Ctrl+C` 等价于终止并保存。
也可双击桌面 `训练控制.cmd`，选择正在运行的任务和操作。多个任务同时运行时会先显示任务列表。

独立 CMD 可以明确指定目录，例如在 `src/rl_env` 下执行：

```powershell
.\.venv\Scripts\python.exe training_control.py pause --run-dir runs\stage1_20261008_reward_comparison
.\.venv\Scripts\python.exe training_control.py resume --run-dir runs\stage1_20261008_reward_comparison
.\.venv\Scripts\python.exe training_control.py stop --run-dir runs\stage1_20261008_reward_comparison
.\.venv\Scripts\python.exe training_control.py status --run-dir runs\stage1_20261008_reward_comparison
```

`control_status.json` 是执行端确认的状态；发出命令后，训练器会在下一处安全边界执行。
暂停保留同一模型、优化器、采样批次及对局，支持在等待游戏连接／接收半包时暂停；暂停时间不计入通信超时。
模型更新进行中时会在最近的采样边界响应。受控训练的 C++ 接收端允许长时间暂停，普通非受控客户端保留原 60 秒超时。
手动启动模式须使用启动器显示的 `FHEROES2_RL_TRAINING_CONTROL=1` 环境变量。

终止后，普通入口按先前选择的覆盖／另存方式保存；课程与阶段 1 将检查点写为运行目录的 `interrupted.zip`，
保留已完成的模型更新和优化器状态，尚未完成的采样批次不参与更新。由训练器启动的游戏进程会清理。
暂停后的“继续”沿用同一进程和对局；终止后的继承则从保存的权重开始新对局。
`train_stage1.py --resume 运行目录/interrupted.zip --run-dir 新目录` 可继承已校验的阶段 1 中断检查点，重新进行公平对照。
直接关闭 CMD 窗口或强杀进程不是保存操作，请使用 `Q`／`Ctrl+C`／`stop`。

阶段 1 使用 `train_stage1.py`，要求匹配的阶段 0 审计已经通过；旧 `train_curriculum.py` 的基础验收门槛保留为历史入口，
其通过结果不能代替新路线的双侧独立验收。

阶段 1 当前执行结果见 [奖励对照与失败诊断报告](runs/stage1_20261008_reward_comparison/阶段1奖励对照报告.md)。
阶段 0 已核验当前基础近战；阶段 1 的候选尚未晋级，原 v001/v002 保留，后续兵种和法术按规划门槛进入。
新增的 `melee_stage1_e_exchange` 是临时交换势能实验，基础来自受限随机交换分析，
仅对已接触的普通单堆剑士使用可见 HP，不更改合法动作、不输入 Rule AI 的动作标签。
这个简化模型不等于完整引擎的胜率上限，所有候选仍按原门槛验证。

## 纯 PPO 多堆课程（2026-10-18）

`train_stage2.py` 使用现有候选动作网络和 `melee_v2` 奖励；Rule AI 仅作为对手，不提供动作标签。
`base/broad/expanded/advanced` 依次增加两堆近战、远程与骑兵、三堆混编、非对称兵力场景。
检查点写入各自的 `runs` 目录，不自动替换普通入口的正式模型。

`consolidation` 在 expanded 六类上混入农民/剑士木桩和等量单堆，用于检查基础能力保持。
木桩固定在左侧，训练和评估均只交给右侧 PPO；因此 120 场完整银行对应左侧 96 场、右侧 120 场。
`evaluate_stage2_retention.py` 对模型执行只读基础回归，同时报告确定性/采样下的胜率、平均行动和异常。
木桩全胜不代表效率保持，仍须检查平均行动 <=25 的原门槛；课程实验不是正式发布或阶段晋级。

训练种子默认从 `17600000` 开始，每轮递增 `100000`；开发验证改为 `27700000`，
若与任何训练轮重合，启动前直接报错。可用 `--validation-seed-start` 指定新的开发银行。
`--ppo-seed`（默认42）单独控制PPO随机流，开发评估会保存/恢复该随机流，避免评估重置下一轮采样。
早期Stage2运行没有这层隔离，不把相同评估采样种子误称为独立PPO重复实验。
`evaluate_stage2_checkpoints.py --seed-start 29500000` 默认使用另一批场景，包含双方换边及
Rule-vs-Rule 对照。用于挑选检查点的银行属于开发评估，不能再次称为最终封存测试。
早期固定验证种子 `17700000` 与第二轮训练重合，旧训练内分数只作诊断；源模型与历史文件保留。

相关检查：`.\.venv\Scripts\python.exe -m unittest test_stage2_seeds -v`。

## VT2 验证

在仓库根目录使用现有虚拟环境：

```powershell
.\src\rl_env\.venv\Scripts\python.exe -m unittest discover -s src/rl_env -p "test_vt2_*.py" -v
.\src\rl_env\.venv\Scripts\python.exe src/rl_env/test_vt2_protocol.py --battles 100
.\src\rl_env\.venv\Scripts\python.exe src/rl_env/test_vt2_training.py --fresh --battles 100
.\src\rl_env\.venv\Scripts\python.exe src/rl_env/test_vt2_training.py --fresh --battles 10 --self-play
```

`FHEROES2_EXE` 可指定其他 Release 程序。真实测试自动分配空闲端口，启动现有 AUTO_LOOP，
结束时关闭自己启动的进程；不会覆盖既有训练模型，冒烟模型写到 `build/`。
现有奖励、终局、初始包、非法动作、模型版本、十局更新和中文日志测试仍可独立运行。

设置 `FHEROES2_RL_VERIFY_OBSERVATION=1`（测试默认设置）会重新比较序列化前后的完整合法动作，
输出 `serialization_actions_unchanged` 和微秒计时。普通 Release 每步不打印性能日志。
测试计时包括动作校验，但不含最终 JSON dump；通信 steps/s 包含 JSON 解析，VT2 完整测试还含编码和契约校验。

2026-09-16 本机验收：Release 编译通过；100 局真实协议测试通过；100 局 Rule AI 对战
从零训练完成 746 步、10 次更新；10 局自对弈完成 679 步、1 次更新，均无协议错误、容量溢出、
非法动作回退、观测越界或非有限参数。该 AUTO_LOOP 使用既有剑士场景，攻城和不同兵种的编码
由人工状态测试覆盖，尚未用真实攻城战穷举验证。

性能：旧协议 10 局仅通信基线约 2427 steps/s；VT2 完整协议+编码检查约 565 steps/s，
两者检查负担不同，不应解释为训练速度的直接对比。因下降超过 30%，已使用 Python cProfile
及 C++ 分段计时定位重复寻路查询：一次读取每个单位的寻路图后，路径阶段由平均 152 μs 降到
42 μs，序列化查询阶段由 448 μs 降到 324 μs。随后增加候选落点的精确移动距离与护城河反击修正，最终查询平均约 365 μs；保留所有字段。100 局完整 PPO 冒烟训练约
44 steps/s（CPU、现有 512/256 网络、每次更新 1 个 epoch，仅用于验证）。

接触分支试验的只读策略归因见 `runs/supervised_20261019_contact_ppo_v1/decision_audit.json`：来源actor在原地剑士攻击状态已有约95%攻击概率，isolated只改变约0.6%–1.1%的argmax决策，并略增SKIP概率，没有形成可靠胜率提升。隔离checkpoint重载时Adam参数组大小问题已在 `swordsman_contact_policy.py` 修复；重载测试通过，修复前后源码哈希记录于该试验目录的 `posthoc_validation.json`。试验未晋级、不发布训练后权重。
