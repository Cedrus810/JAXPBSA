"""MD 回调的失败策略（2026-12-16 第一阶段任务 6）。

起因：CLN025 v1（2026-12-12）PB 回调在 1506 次调用中返回全为 inf 的梯度，同时 s 有限、求解 status 0；回调只记录不拦截，
inf 力照样送进积分器（experiments/2026-12-12_cln025_pbsa/README.md）。

失败 = 求解报告无效（info["grad_valid"] 为假），或值 / 梯度非有限，或超过调用者给的 max_force（默认不设：没有依据就不设阈值）。
policy：hold = 返回上一次有效的值与梯度（还没有有效值时返回 0）；zero = 返回 0；raise = 抛 FloatingPointError。
成功调用的结果原样返回；所有失败都计数并保留最后一次的 info，供日志与后验检查。
"""
from __future__ import annotations

import numpy as np


class GuardedEvaluator:
    def __init__(self, fn, policy: str = "hold", max_force: float | None = None):
        """fn(positions) -> (value, grad, info)；info 至少可含 "grad_valid"。"""
        if policy not in ("hold", "zero", "raise"):
            raise ValueError(f"policy 必须是 hold / zero / raise，得到 {policy!r}")
        self.fn, self.policy, self.max_force = fn, policy, max_force
        self.n_calls = self.n_invalid = self.n_held = 0
        self.last_invalid_info = None
        self._last = None

    def __call__(self, positions):
        """返回 (value, grad, ok)。ok 为假时 value / grad 按 policy 给出。"""
        self.n_calls += 1
        value, grad, info = self.fn(positions)
        grad = np.asarray(grad, np.float64)
        ok = bool(info.get("grad_valid", True)) and bool(np.isfinite(value)) and bool(np.isfinite(grad).all())
        if ok and self.max_force is not None:
            ok = float(np.abs(grad).max()) <= self.max_force
        if ok:
            self._last = (float(value), grad.copy())
            return float(value), grad, True
        self.n_invalid += 1
        self.last_invalid_info = {"call": self.n_calls, **dict(info)}
        if self.policy == "raise":
            raise FloatingPointError(f"invalid evaluation at call {self.n_calls}: {self.last_invalid_info}")
        if self.policy == "hold" and self._last is not None:
            self.n_held += 1
            return self._last[0], self._last[1].copy(), False
        return 0.0, np.zeros_like(grad), False
