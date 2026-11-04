"""把要上传到 HPC 的文件打成几个包，并给出明确的排除清单。

设计原则：
- 只传必需内容。`runs/` 下有 7 万文件 / 33 GB 历史产物，一律不进包。
- 每个包独立，可单独重传（改代码只传 code，换模型只传 model）。
- 输出到 `dist_hpc/`，文件名固定，供 sync_hpc.sh 引用。

用法：
    python package_for_hpc.py                    # code + data + model
    python package_for_hpc.py --with-engine      # 额外打包引擎源码（首次上传用）
    python package_for_hpc.py --only code        # 只打一个包
    python package_for_hpc.py --list             # 只列出将要打包的文件，不写文件
"""
import argparse
import tarfile
from pathlib import Path

RL = Path(__file__).resolve().parent          # .../fheroes2/src/rl_env
FROOT = RL.parents[1]                          # .../fheroes2
DIST = RL / "dist_hpc"

# 本机专用工具，不上集群
LOCAL_ONLY = {"package_for_hpc.py", "sync_hpc.sh", "build_helper.py"}

# 数据：场景池 + 两侧蒸馏标签
DATA_FILES = [
    RL / "runs" / "random_pool_3000.json",
]
DATA_GLOBS = [
    "runs/distil3_*/labels.npz",
    "runs/attacker_labels/labels.npz",
]

# 模型：训练起点（必需）
MODEL_REQUIRED = [
    RL / "runs" / "distil4_1104_0921" / "ppo14" / "large_6520.zip",
]
# 模型：对照基线（可选，用于在集群上跑同样的 120 局评估）
MODEL_BASELINE = [
    RL / "runs" / "bc_fixed_20261030_v7" / "large_1200.zip",
    RL / "runs" / "distil3_1103_1850" / "_final" / "large_5320.zip",
]

# 引擎源码：CMake 构建所需
ENGINE_ITEMS = ["CMakeLists.txt", "src"]
ENGINE_SKIP_DIRS = {"build", ".git", "__pycache__", "runs", "dist_hpc", ".venv"}


def collect_code():
    files = []
    for p in sorted(RL.glob("*.py")):
        if p.name in LOCAL_ONLY or p.name.startswith("_"):
            continue
        files.append(p)
    for p in sorted(RL.glob("*.sh")):
        if p.name in LOCAL_ONLY or p.name.startswith("_"):
            continue
        files.append(p)
    for name in ("requirements-linux.txt", "train.sbatch"):
        p = RL / name
        if p.exists():
            files.append(p)
    return files


def collect_data():
    files = [p for p in DATA_FILES if p.exists()]
    for pattern in DATA_GLOBS:
        files.extend(sorted(RL.glob(pattern)))
    return files


def collect_models(with_baseline=True):
    files = [p for p in MODEL_REQUIRED if p.exists()]
    if with_baseline:
        files.extend(p for p in MODEL_BASELINE if p.exists())
    return files


def collect_engine():
    """引擎源码：只取 CMakeLists.txt 与 src/，跳过构建产物与缓存。"""
    items = []
    for name in ENGINE_ITEMS:
        p = FROOT / name
        if p.exists():
            items.append(p)
    return items


def add_files(tar, files, preserve_path=False):
    """打包文件。

    preserve_path=True 时保留相对 rl_env 的目录结构——data 包必须这样，
    因为守方标签与攻方标签的文件名都叫 labels.npz，扁平化会互相覆盖。
    """
    for f in files:
        if preserve_path:
            try:
                arc = str(f.relative_to(RL)).replace("\\", "/")
            except ValueError:
                arc = f.name
        else:
            arc = f.name
        tar.add(f, arcname=arc)


def add_engine(tar):
    for item in collect_engine():
        if item.is_file():
            tar.add(item, arcname=item.name)
            continue
        for sub in sorted(item.rglob("*")):
            if any(part in ENGINE_SKIP_DIRS for part in sub.parts):
                continue
            if sub.is_file():
                tar.add(sub, arcname=str(sub.relative_to(FROOT)))


def write_tar(path, builder):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        builder(tar)
    size = path.stat().st_size / 2**20
    print("  %-24s %8.1f MB" % (path.name, size))
    return size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=("code", "data", "model", "engine"))
    ap.add_argument("--with-engine", action="store_true", help="额外打包引擎源码")
    ap.add_argument("--no-baseline", action="store_true", help="不打包对照基线模型")
    ap.add_argument("--list", action="store_true", help="只列清单，不生成文件")
    args = ap.parse_args()

    groups = {}
    if args.only in (None, "code"):
        groups["code"] = collect_code()
    if args.only in (None, "data"):
        groups["data"] = collect_data()
    if args.only in (None, "model"):
        groups["model"] = collect_models(not args.no_baseline)
    if args.only == "engine" or args.with_engine:
        groups["engine"] = collect_engine()

    if args.list:
        for name, files in groups.items():
            print("[%s] %d 项" % (name, len(files)))
            for f in files:
                try:
                    mb = f.stat().st_size / 2**20 if f.is_file() else 0
                except OSError:
                    mb = 0
                print("   %8.2f MB  %s" % (mb, f))
            print()
        return

    print("输出目录: %s" % DIST)
    total = 0
    if "code" in groups:
        total += write_tar(DIST / "code.tar.gz",
                           lambda t: add_files(t, groups["code"]))
    if "data" in groups:
        total += write_tar(DIST / "data.tar.gz",
                           lambda t: add_files(t, groups["data"], preserve_path=True))
    if "model" in groups:
        total += write_tar(DIST / "model.tar.gz",
                           lambda t: add_files(t, groups["model"]))
    if "engine" in groups:
        total += write_tar(DIST / "engine-src.tar.gz", add_engine)

    print("合计 %.1f MB" % total)
    print()
    print("上传：bash sync_hpc.sh upload")
    print("说明：code 解包到 ~/fh2/fheroes2/src/rl_env/，data 与 model 解包到 ~/fh2/"
          "（sync_hpc.sh 会按包名自动放到对应位置）")


if __name__ == "__main__":
    main()
