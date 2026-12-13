"""阶段 3 的指标：适应速度、切换后损失、持续性、成本效率。

定义（冻结前写死；feedback §五 的四个研究问题）：

- 周期：任务序列按 ``switch_every`` 切成周期，第 0 周期是切换前基线，第 k≥1 周期从一次
  分布变化开始。
- 切换前参照 ``pre_k``：第 k 周期开始前 ``ref`` 个任务的 `J` 均值。
- 切换后窗口 ``post_k``：第 k 周期开始后 ``window`` 个任务的 `J` 均值。
- **切换后损失** ``loss_k = pre_k − post_k``（正 = 退化）。主终点是全部切换的平均值。
- **恢复时间**：切换后最小的 ``d``（按 ``step`` 递增），使「最近一个小窗口」的均值
  ``≥ pre_k − eps``；到周期结束仍未恢复记为**删失**（报告删失率与中位数）。
- **持续性 / 遗忘**：最后一个周期的 ``pre`` 相对第一个周期 ``pre`` 的下降。
- **成本效率**：`J / C`（只作描述性；`J` 与 `C` 同用执行预算口径）。
"""

from __future__ import annotations

import numpy as np

from sse.config import UtilitySpec
from sse.environment.task import EpisodeRecord


def cycle_bounds(n_tasks: int, switch_every: int) -> list[tuple[int, int]]:
    return [(start, min(start + switch_every, n_tasks)) for start in range(0, n_tasks, switch_every)]


def sequence_utilities(records: list[EpisodeRecord], utility: UtilitySpec) -> np.ndarray:
    return np.array([float(r.success) - utility.lambda_c * r.compute
                     - utility.lambda_l * r.latency - utility.lambda_f * r.violations
                     for r in records])


def summarize_sequence(records: list[EpisodeRecord], utility: UtilitySpec, switch_every: int,
                       ref: int = 20, window: int = 20, eps: float = 0.02,
                       recovery_window: int = 10, step: int = 5) -> dict:
    n = len(records)
    if n < switch_every + window:
        raise ValueError("序列太短，无法计算切换后指标")
    j = sequence_utilities(records, utility)
    bounds = cycle_bounds(n, switch_every)
    losses, recoveries, censored = [], [], 0
    pre_levels = []
    for k, (start, end) in enumerate(bounds):
        if k == 0:
            continue
        pre_slice = j[max(0, start - ref):start]
        if pre_slice.size == 0:
            continue
        pre = float(pre_slice.mean())
        pre_levels.append(pre)
        post = j[start:min(end, start + window)]
        losses.append(pre - float(post.mean()))
        # 恢复：在周期内按 step 扫描
        recovered_at = None
        d = recovery_window
        while d <= (end - start):
            recent = j[start + d - recovery_window:start + d]
            if recent.mean() >= pre - eps:
                recovered_at = d
                break
            d += step
        if recovered_at is None:
            censored += 1
            recoveries.append(float(end - start))
        else:
            recoveries.append(float(recovered_at))

    first_pre = float(j[max(0, bounds[0][1] - ref):bounds[0][1]].mean()) if len(bounds) > 1 else float("nan")
    last_pre = pre_levels[-1] if pre_levels else float("nan")
    total_cost = float(np.mean([r.compute for r in records]))
    mean_j = float(j.mean())
    posts = []
    pres = []
    for k, (start, end) in enumerate(bounds):
        if k == 0:
            continue
        pre_slice = j[max(0, start - ref):start]
        post_slice = j[start:min(end, start + window)]
        if pre_slice.size and post_slice.size:
            pres.append(float(pre_slice.mean()))
            posts.append(float(post_slice.mean()))
    return {
        "n_tasks": n,
        "switch_every": switch_every,
        "n_switches": len(losses),
        "mean_loss": float(np.mean(losses)) if losses else float("nan"),
        "losses": [float(x) for x in losses],
        "mean_pre": float(np.mean(pres)) if pres else float("nan"),
        "mean_post": float(np.mean(posts)) if posts else float("nan"),
        "post_switch_utility": float(np.mean(posts)) if posts else float("nan"),
        "median_recovery": float(np.median(recoveries)) if recoveries else float("nan"),
        "mean_recovery": float(np.mean(recoveries)) if recoveries else float("nan"),
        "censored": censored,
        "censoring_rate": censored / len(recoveries) if recoveries else float("nan"),
        "first_pre": first_pre,
        "last_pre": last_pre,
        "forgetting": first_pre - last_pre,
        "mean_J": mean_j,
        "cumulative_J": float(j.sum()),
        "mean_C": total_cost,
        "utility_per_compute": mean_j / total_cost if total_cost else float("nan"),
        "SR": float(np.mean([r.success for r in records])),
    }
