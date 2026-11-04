#!/bin/bash
#SBATCH --job-name=fh2_ppo
#SBATCH --partition=amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=600G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# 用法：
#   sbatch train.sbatch                       # 默认从 large_6520 起跑 14 段
#   sbatch train.sbatch 8                     # 只跑 8 段
#   RESUME=large_5320.zip sbatch train.sbatch # 换起点
#
# 提交前确认：
#   1) 引擎已编译：$HOME/fh2/fheroes2/build/fheroes2
#   2) conda 环境存在：conda env list | grep fh2
#   3) 场景池与 checkpoint 已上传到 ~/fh2/

set -euo pipefail

SEGMENTS="${1:-14}"
RESUME="${RESUME:-large_6520.zip}"

cd "$HOME/fh2" || { echo "!! ~/fh2 不存在"; exit 1; }
mkdir -p logs

echo "=== 作业信息 ==="
echo "作业ID: ${SLURM_JOB_ID:-local}   节点: $(hostname)   分区: ${SLURM_JOB_PARTITION:-unknown}"
echo "核数: ${SLURM_CPUS_PER_TASK:-?}   起始时间: $(date)"
echo "起点模型: $RESUME   段数: $SEGMENTS"

echo
echo "=== 环境加载 ==="
# anaconda 模块名各集群不同，逐个试
for m in anaconda3 anaconda miniconda3; do
  module load "$m" 2>/dev/null && { echo "已加载模块: $m"; break; }
done
eval "$(conda shell.bash hook)" 2>/dev/null || true
conda activate fh2 || { echo "!! conda 环境 fh2 不存在"; exit 1; }
echo "python: $(which python)  $(python --version 2>&1)"

echo
echo "=== 运行时环境变量 ==="
export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export FHEROES2_RL_HERO=1
export FHEROES2_RL_HERO_POWER=20
export FHEROES2_RL_HERO_EXTRA_SPELLS=1
export FHEROES2_EXE="$HOME/fh2/fheroes2/build/fheroes2"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
env | grep -E 'SDL_|FHEROES2_|OMP_' | sort

echo
echo "=== 前置检查 ==="
[ -x "$FHEROES2_EXE" ] || { echo "!! 引擎不可执行: $FHEROES2_EXE"; exit 1; }
[ -f "models/$RESUME" ] || { echo "!! 模型不存在: models/$RESUME"; exit 1; }
ls -lh "$FHEROES2_EXE" "models/$RESUME"

cd "$HOME/fh2/fheroes2/src/rl_env"
echo
echo "=== 开始训练（$SEGMENTS 段 × 100 轮）==="

python -X utf8 -u train_large_policy.py 100 \
  --resume "$HOME/fh2/models/$RESUME" \
  --run-dir "runs/hpc_${SLURM_JOB_ID}" \
  --envs 24 --max-cpus 96 --max-envs 24 --max-memory 500G \
  --priority below-normal --checkpoint-every 20 \
  --learning-rate 1e-5 --target-kl 0.004 --epochs 2

echo
echo "=== 作业结束 $(date) ==="
echo "产物目录: $HOME/fh2/fheroes2/src/rl_env/runs/hpc_${SLURM_JOB_ID}"
ls -lh runs/hpc_${SLURM_JOB_ID}/*.zip 2>/dev/null | tail -5 || true
