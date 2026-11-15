# 开发分支

此分支保留当前架构、后续训练入口、蒸馏/监督实验和历史诊断源码。实验脚本可能依赖未公开的本机训练档案或固定路径；核心运行和冻结评估方法见下文。选定模型仍使用 Release 中的原始检查点，实验输出不自动作为默认模型。

与稳定分支相比，搜索脚本默认 rollout 上限为 100；复现保存的历史配置时仍需显式传入 `--max-steps 24 --topk 5`。空间分支、动作注意力和更大容量均需明确选择，不代表已验收的能力提升。

---

# fheroes2 战斗强化学习

本目录通过 TCP 将 fheroes2 的 C++ 战斗引擎连接到 Python，用 PPO 训练和评估战斗策略，并提供原生 Rule 动作导出和决策快照搜索。

## 版本与模型

- `codex/rl-stable`：默认发布分支，使用保存的 0.650 配置中的网络、编码和搜索脚本，并补齐运行依赖。
- `codex/rl-development`：保留后续架构、训练和诊断实验，适合继续开发。
- [rl-0650-v1 Release](https://github.com/ironfenx/fheroes2/releases/tag/rl-0650-v1)：下载选定权重 `battle-ai-0650.zip`。

源码包含网络结构、加载器、训练和评估程序；权重通过 Release 分发。模型的 0.650 成绩对应 Top-5 搜索，具体评估范围见 [模型卡](MODEL_CARD.md)。

## Windows 环境

本次 Python 验证环境为 Python 3.13 x64、CPU 推理。C++ 需要 Visual Studio 2022 的 C++ 工具链、CMake、SDL2、SDL2_mixer 和 zlib。依赖安装与 CMake 配置见 [上游构建说明](../../docs/README_cmake.md)。

从仓库根目录执行：

```powershell
cmake -S . -B build -A x64 -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build --config Release
py -3.13 -m venv src/rl_env/.venv
src/rl_env/.venv/Scripts/python.exe -m pip install -r src/rl_env/requirements.txt
```

游戏资源需要按 [安装说明](../../docs/INSTALL.md) 自行准备。研究入口目前使用仓库内 `build/Release/fheroes2.exe`，并将 `build/Release` 作为资源根；请让该目录同时具备运行 DLL、`data`、`files` 和所需游戏资源。游戏原始资源不随本仓库或模型分发。

将 Release 权重放到自行创建的 `src/rl_env/models/battle-ai-0650.zip`，保留模型档案为 ZIP 格式。

## 观战

在 Windows 图形桌面、已构建的 `build/Release/fheroes2.exe` 和所需游戏资源就绪后，从 `src/rl_env` 启动：

```powershell
.venv/Scripts/python.exe watch_battle.py --model models/battle-ai-0650.zip --side defender
.venv/Scripts/python.exe watch_battle.py --model models/battle-ai-0650.zip --side attacker --random --step
```

默认结果写入 `runs/watch_*.json`；临时场景文件使用系统临时目录。需要指定结果文件时传入 `--out <path>`。

## 冻结评估

这些命令不会更新权重。输出目录必须是新目录。

```powershell
Set-Location src/rl_env
.venv/Scripts/python.exe evaluate_large_policy.py --checkpoint models/battle-ai-0650.zip --run-dir runs/baseline --battles 250 --max-cpus 4
```

保存的 Top-5 搜索配置需要分别评估两侧；最终比较双方胜率的算术平均：

```powershell
.venv/Scripts/python.exe lookahead_search.py --checkpoint models/battle-ai-0650.zip --side defender --battles 100 --topk 5 --max-steps 24
.venv/Scripts/python.exe lookahead_search.py --checkpoint models/battle-ai-0650.zip --side attacker --battles 100 --topk 5 --max-steps 24
```

搜索脚本每次先运行模型基线，再运行搜索，打印到终端并生成本地场景文件。其 `--out` 参数尚未实现写出结果，保留结果请使用 PowerShell `Tee-Object`。如改用 `--max-steps 100`，报告中需注明该值。

## 继续训练

```powershell
.venv/Scripts/python.exe train_large_policy.py --help
.venv/Scripts/python.exe train_large_policy.py 5 --resume models/battle-ai-0650.zip --run-dir runs/continued --battles 120 --envs 2 --max-cpus 4 --max-memory 4G
```

训练结果写入新 run 目录；正式发布的权重不会自动被替换。`--spatial` 是独立的可选架构，默认关闭。普通 `train_ppo.py` 提供用户/Rule/RL/木桩菜单及中文 TensorBoard，它是训练入口，模式 1 也会更新模型；它不会自动加载上述 Release 权重。

```powershell
.venv/Scripts/python.exe train_ppo.py
.venv/Scripts/python.exe -m tensorboard.main --logdir ppo_fheroes2_tensorboard_zh --host 127.0.0.1 --port 6006
```

## 数据流与协议

C++ `Arena/RLBridge` 生成状态和合法候选；Python 接收长度前缀 JSON，编码 VT2，策略选择候选索引，C++ 校验后执行，最终发送显式终局。动作空间为 `Discrete(256)`，候选索引仅对当前状态有意义；观测为 `(9768,)`。

完整战斗批由 `BattleBatchMaskablePPO` 收集后计算 GAE 并更新。`MeleeTrainingEnv` 的 `melee_v2` 奖励与普通菜单奖励独立。普通接口兼容路径为 `vt2`；完整法术观测 `vt2_spell_v1` 为 10536 维，需要显式匹配模型。

## 验证

从仓库根执行不依赖历史训练目录的离线检查：

```powershell
src/rl_env/.venv/Scripts/python.exe -m unittest discover -s src/rl_env -p test_vt2_encode.py -v
src/rl_env/.venv/Scripts/python.exe src/rl_env/test_battle_batch.py
```

具备编译好的引擎及资源后，可验证快照与分支提交：

```powershell
src/rl_env/.venv/Scripts/python.exe src/rl_env/test_branch_sim.py
```

部分历史测试保留本机路径或需要本机档案，不能将全目录自动发现当作干净克隆的测试入口。后续开发实验保存在开发分支。

## 仓库内容

保留上游源码、许可证、构建配置、RL 引擎改动、Python 运行/训练/评估代码及回归测试。协作过程文档、虚拟环境、下载依赖、游戏原始资源、训练数据、TensorBoard 日志、备份和中间权重均保留在本机，由 `.gitignore` 排除。
