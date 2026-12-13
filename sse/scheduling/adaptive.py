"""上下文自适应调度（π_ada）：线性 softmax 策略 + REINFORCE 离线训练。

为什么不用表格 softmax：表格状态（难度 × 线索 × 步数 × 预算）会膨胀到上千个状态，
而每个任务只访问其中几个，20k episode 也只能给每个状态几十次更新——学不动。
线性特征在状态间共享统计强度，用几百个 episode 就能学到「线索强的便宜能力优先」
这类规律，这正是 H1 需要检验的东西。

接口与文档一致（docs/phase0/02-separation-experiment.md §2）：参数只来自动作特征，
动作概率由 ``softmax(w · φ)`` 给出；可行性掩码只用观测里的剩余预算，不是特权信息。
阶段 2 的 ``π_ada`` 训练后在 ``test`` 上冻结（``update`` 只在训练时调用）。
"""

from __future__ import annotations

import numpy as np

from sse.config import stable_seed
from sse.environment.task import Action, Observation
from sse.structure.capability_space import Structure

STOP_TOKEN = "__stop__"

FEATURE_NAMES = (
    "bias",
    "cue",
    "inv_cost",
    "difficulty",
    "step",
    "remaining",
    "budget_after",
    "stop",
    "last_failure",
    # 阶段 3c-R：反馈要与动作发生交互才可能被 softmax 学到。
    # 「对所有动作都相同的状态特征」（bias/difficulty/step/remaining/last_failure）
    # 在 softmax 梯度里会精确抵消，因此新增 state×action 交叉项。
    "fail_x_cue",
    "fail_x_cost",
    "fail_x_stop",
)


class AdaptivePolicy:
    name = "adaptive_contextual"
    history_free = False

    def __init__(
        self,
        learning_rate: float = 0.10,
        l2: float = 0.01,
        max_depth: int = 3,
        feature_mode: str = "with_last_outcome",
        seed: int = 0,
        online: bool = False,
        name: str | None = None,
    ):
        if feature_mode not in {"basic", "with_last_outcome"}:
            raise ValueError(f"未知 feature_mode: {feature_mode}")
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.max_depth = int(max_depth)
        self.feature_mode = feature_mode
        self.seed = int(seed)
        # online=True ⇒ 每个任务结束后用反馈更新参数（E=1，阶段 3 的在线组）
        self.online = bool(online)
        if name:
            self.name = name
        self.theta = np.zeros(len(FEATURE_NAMES))
        self.baseline = 0.0
        self._rng: np.random.Generator | None = None
        self._trajectory: list[tuple[np.ndarray, int, np.ndarray]] = []

    # ------------------------------------------------------------------
    def begin(self, task_id: int, seed: int) -> None:
        self._rng = np.random.default_rng(stable_seed("adaptive", self.seed, seed, task_id))
        self._trajectory = []

    def _actions(self, structure: Structure) -> tuple[str, ...]:
        return tuple(structure.names) + (STOP_TOKEN,)

    def _features(self, obs: Observation, structure: Structure, token: str) -> np.ndarray:
        """动作 ``token`` 在当前观测下的特征向量。"""
        failure = 0.0
        if self.feature_mode == "with_last_outcome" and obs.last_outcome is not None:
            failure = 1.0 if obs.last_outcome == "failure" else 0.0
        step_scale = max(1, self.max_depth * 4)
        step_feat = min(obs.step_index, step_scale) / step_scale
        if token == STOP_TOKEN:
            return np.array([
                1.0, 0.0, 0.0, obs.difficulty_estimate / 5.0,
                step_feat,
                obs.remaining_compute / 12.0, 0.0, 1.0, failure,
                0.0, 0.0, failure,
            ])
        cap = structure.get(token)
        cue = 0.0
        if cap.kind in structure.kinds:
            idx = structure.kinds.index(cap.kind)
            cue = float(obs.cues[idx]) if idx < len(obs.cues) else 0.0
        return np.array([
            1.0,
            cue,
            1.0 / cap.cost,
            obs.difficulty_estimate / 5.0,
            step_feat,
            obs.remaining_compute / 12.0,
            max(0, obs.remaining_compute - cap.cost) / 12.0,
            0.0,
            failure,
            failure * cue,               # 反馈 × 该动作的线索（可学）
            failure * (1.0 / cap.cost),  # 反馈 × 该动作的成本（可学）
            0.0,
        ])

    def _scores(self, obs: Observation, structure: Structure, actions: tuple[str, ...]) -> np.ndarray:
        feats = np.stack([self._features(obs, structure, a) for a in actions])
        return feats @ self.theta

    def act(self, obs: Observation, structure: Structure) -> Action:
        assert self._rng is not None, "必须先 begin(task_id, seed)"
        actions = self._actions(structure)
        feats = np.stack([self._features(obs, structure, a) for a in actions])
        scores = feats @ self.theta
        # 可行性掩码：不允许选择买不起的能力（STOP 永远可用）
        mask = np.ones(len(actions), dtype=bool)
        for i, name in enumerate(actions):
            if name != STOP_TOKEN and structure.get(name).cost > obs.remaining_compute:
                mask[i] = False
        masked_scores = np.where(mask, scores, -1e9)
        masked_scores -= masked_scores.max()
        probs = np.exp(masked_scores)
        probs /= probs.sum()
        idx = int(self._rng.choice(len(actions), p=probs))
        self._trajectory.append((feats.copy(), idx, probs.copy()))
        token = actions[idx]
        if token == STOP_TOKEN:
            return Action.stop()
        return Action.invoke(token)

    # ------------------------------------------------------------------
    def update(self, return_value: float) -> None:
        """REINFORCE（滑动基线）+ L2；每个任务结束后调用一次。

        梯度：``∇ log π(a|s) = φ_a − Σ_b π(b|s) φ_b``（线性 softmax 的精确形式）。
        """
        if not self._trajectory:
            return
        advantage = float(return_value) - self.baseline
        self.baseline = 0.9 * self.baseline + 0.1 * float(return_value)
        for feats, idx, probs in self._trajectory:
            grad = feats[idx] - probs @ feats
            self.theta += self.learning_rate * (advantage * grad - self.l2 * self.theta)
        self._trajectory = []

    def end_task(self, return_value: float) -> None:
        """任务结束时的钩子：``online=True`` 才更新参数（阶段 3 的 E=1）。"""
        if self.online:
            self.update(return_value)
        else:
            self._trajectory = []

    def clone(self, *, online: bool | None = None, name: str | None = None) -> "AdaptivePolicy":
        """复制一份**完全相同的初始策略**（同一 θ、同一超参数、同一随机种子）。

        阶段 3 的冻结对照组必须与在线组从同一初始策略出发，唯一差别是是否更新。
        """
        twin = AdaptivePolicy(
            learning_rate=self.learning_rate, l2=self.l2, max_depth=self.max_depth,
            feature_mode=self.feature_mode, seed=self.seed,
            online=self.online if online is None else online,
            name=name,
        )
        twin.theta = self.theta.copy()
        twin.baseline = self.baseline
        return twin

    def params(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "max_depth": self.max_depth,
            "feature_mode": self.feature_mode,
            "n_params": int(self.theta.size),
        }
