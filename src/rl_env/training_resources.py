"""Process-tree CPU/priority controls and conservative, soft RSS budgeting."""
import os
import time
from dataclasses import dataclass

import psutil


GB = 1_000_000_000


class ResourcePressure(RuntimeError):
    pass


def memory_bytes(value):
    text = str(value).strip().upper()
    multiplier = GB if text.endswith("G") else 1_000_000 if text.endswith("M") else 1
    result = int(float(text.rstrip("GM")) * multiplier)
    if result <= 0:
        raise ValueError("max-memory must be positive (e.g. 6G)")
    return result


def restrict_process(pid, spec):
    try:
        process = psutil.Process(pid)
        process.cpu_affinity(spec["cpus"])
        priority = ({"idle": psutil.IDLE_PRIORITY_CLASS,
                     "below-normal": psutil.BELOW_NORMAL_PRIORITY_CLASS,
                     "normal": psutil.NORMAL_PRIORITY_CLASS}[spec["priority"]]
                    if os.name == "nt" else {"idle": 19, "below-normal": 10, "normal": 0}[spec["priority"]])
        process.nice(priority)
        if set(process.cpu_affinity()) != set(spec["cpus"]) or process.nice() != priority:
            raise RuntimeError(f"Resource restriction did not take effect for PID {pid}")
    except psutil.NoSuchProcess:
        return None  # Exited between launch and configuration.
    return dict(pid=pid, name=process.name(), cpus=process.cpu_affinity(), priority=int(process.nice()))


@dataclass
class ResourceBudget:
    max_cpus: int
    max_memory: int
    max_envs: int
    priority: str = "below-normal"
    reserve: int = 2 * GB

    def __post_init__(self):
        available_cpus = psutil.Process().cpu_affinity()
        if self.max_cpus < 2 or self.max_envs < 1 or self.max_memory < GB:
            raise ValueError("Require >=2 CPUs, >=1 environment and >=1G soft memory budget")
        self.spec = dict(cpus=available_cpus[:min(self.max_cpus, len(available_cpus))], priority=self.priority)
        self.max_envs = min(self.max_envs, max(1, len(self.spec["cpus"]) // 2))
        self.samples = []
        self.last_poll = 0
        self.reduce_pending = False

    def apply(self):
        import torch
        restrict_process(os.getpid(), self.spec)
        torch.set_num_threads(min(2, len(self.spec["cpus"])))
        os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
        return self.spec

    def choose_envs(self, requested):
        # Worker torch imports + game RSS are significant even with centralized policy.
        current = psutil.Process().memory_info().rss
        usable = min(self.max_memory, current + psutil.virtual_memory().available - self.reserve)
        # Measured worker+game RSS was <0.30G on this runtime; retain >30%
        # headroom instead of rejecting eight workers with an unmeasured 0.5G estimate.
        worker_estimate = int(0.4 * GB)
        count = min(requested, self.max_envs, int((usable - GB) // worker_estimate))
        self.last_plan = dict(requested=requested, max_envs=self.max_envs, parent_rss=current,
                              available=psutil.virtual_memory().available, usable_soft_budget=usable,
                              system_reserve=self.reserve, parent_headroom=GB, per_worker_estimate=worker_estimate)
        if count < 1:
            raise ResourcePressure("Not enough memory for one environment while reserving 2G")
        # Documented acceptance fallback is four environments when eight do not fit.
        if requested >= 8 and count < 8:
            count = min(count, 4)
        if self.reduce_pending:
            count = min(count, max(1, requested // 2))
            self.reduce_pending = False
        self.last_plan["selected_envs"] = count
        return count

    def poll(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_poll < 1:
            return None
        self.last_poll = now
        parent = psutil.Process()
        processes = [parent, *parent.children(recursive=True)]
        rows = []
        for process in processes:
            try:
                # Verify and re-apply only to our own process tree.
                row = restrict_process(process.pid, self.spec)
                if row is not None:
                    row.update(rss=process.memory_info().rss,
                               cpu_seconds=sum(process.cpu_times()[:2]))
                    rows.append(row)
            except psutil.NoSuchProcess:
                continue
        used = sum(row["rss"] for row in rows)
        free = psutil.virtual_memory().available
        sample = dict(time=now, rss=used, available=free, processes=rows)
        self.samples.append(sample)
        if used > self.max_memory or free < self.reserve:
            if not self.reduce_pending:
                print(f"[资源] 内存压力：进程树 {used/GB:.2f}G，可用 {free/GB:.2f}G；下一更新减少环境，保持绑核。", flush=True)
            self.reduce_pending = True
        if used > self.max_memory * 1.2 or free < 0.8 * GB:
            raise ResourcePressure("Critical memory pressure; save and stop before another update")
        return sample
