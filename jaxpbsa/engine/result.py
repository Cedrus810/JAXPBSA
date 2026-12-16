"""3.0 M04：带状态码的求解结果（总稿 §6.4；细化稿 §5.1）。

状态由 2.0 求解器的返回值推断，不改 2.0 求解器。失败时不抛异常：返回状态码与
``grad_valid=False``（全局规则：不加拦运行的门）；``raise_if_failed`` 供调用者显式 strict。
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

CONVERGED = 0
MAX_ITER = 1
STAGNATED = 2          # pcg_solve 外层"无进展"退出 (pb/solver.py outer_cond)
NONFINITE = 3
LINESEARCH_FAIL = 4    # Newton 回溯失败 (nonlinear_ions.npbe_newton_ions 的 good=False)
UNSTABLE = 5           # M11：约化 Hessian 不正定（CG 遇到 pᵀKp ≤ 0；QEq 不稳定或极化灾难）

BREAKDOWN = 6           # Krylov 崩溃：pᵀAp ≤ 0（SPD 假设被破坏；非 UNSTABLE 的物理失稳）
INVALID_MODEL = 7       # 模型 / 边界组合无定义（构建期检查用，总稿 §13.1）
CONSTRAINT_FAILURE = 8  # 约束或相容条件不满足（例如周期 / Neumann 无盐净电荷 ≠ 0 且无中和背景）

STATUS_NAMES = {CONVERGED: "CONVERGED", MAX_ITER: "MAX_ITER", STAGNATED: "STAGNATED",
                NONFINITE: "NONFINITE", LINESEARCH_FAIL: "LINESEARCH_FAIL", UNSTABLE: "UNSTABLE",
                BREAKDOWN: "BREAKDOWN", INVALID_MODEL: "INVALID_MODEL", CONSTRAINT_FAILURE: "CONSTRAINT_FAILURE"}

# 失败阶段：第一个失败发生在哪一步（2026-12-16 第一阶段任务 1；不是错误类型）
(STAGE_NONE, STAGE_INPUT, STAGE_FORWARD_SOLVENT, STAGE_FORWARD_REFERENCE, STAGE_OUTPUT,
 STAGE_ADJOINT, STAGE_TANGENT, STAGE_COARSE, STAGE_FINE, STAGE_POLARIZATION) = range(10)
STAGE_NAMES = {STAGE_NONE: "NONE", STAGE_INPUT: "INPUT", STAGE_FORWARD_SOLVENT: "FORWARD_SOLVENT",
               STAGE_FORWARD_REFERENCE: "FORWARD_REFERENCE", STAGE_OUTPUT: "OUTPUT", STAGE_ADJOINT: "ADJOINT",
               STAGE_TANGENT: "TANGENT", STAGE_COARSE: "COARSE", STAGE_FINE: "FINE",
               STAGE_POLARIZATION: "POLARIZATION"}


class SolveDiagnostics(NamedTuple):
    """规范与约束诊断（总稿 §6.4；2026-12-16 第一阶段任务 9）。只对无盐的周期 / Neumann（奇异）问题非零。"""
    constraint_violation: jnp.ndarray   # 相容条件偏离 |Σb| / Σ|b|
    gauge_error: jnp.ndarray            # 规范 mean(u) = 0 的偏离 |mean u| / max|u|


class SolveResult(NamedTuple):
    u: jnp.ndarray                  # [nx,ny,nz] kT/e
    status: jnp.ndarray             # int32
    iterations: jnp.ndarray         # 线性 PCG 迭代数 (非线性时为初始 LPB 解的迭代数)
    newton_steps: jnp.ndarray       # 线性时 0
    relative_residual: jnp.ndarray  # 真残差 / ‖b·mask‖
    max_abs_qu_ion: jnp.ndarray     # 非线性: 离子区 max|q u|; 线性时 0
    grad_valid: jnp.ndarray         # bool

    @property
    def converged(self):
        return self.status == CONVERGED


def linear_status(converged, iters, relres, max_iter):
    return jnp.where(converged, CONVERGED,
                     jnp.where(~jnp.isfinite(relres), NONFINITE,
                               jnp.where(iters >= max_iter, MAX_ITER, STAGNATED))).astype(jnp.int32)


def newton_status(converged, steps, relres, max_newton):
    return jnp.where(converged, CONVERGED,
                     jnp.where(~jnp.isfinite(relres), NONFINITE,
                               jnp.where(steps >= max_newton, MAX_ITER, LINESEARCH_FAIL))).astype(jnp.int32)


def finite_inputs(*arrays):
    """输入全部有限才为真。非有限坐标在电荷映射（转整数下标）和边界求和（XLA 的 max(NaN, ε)）里
    会变成有限的垃圾值而不是 NaN，所以不能靠下游 NaN 传播判失败（2026-12-05 实测，
    experiments/2026-12-05_jaxpbsa3_gpu/README.md）。"""
    ok = jnp.asarray(True)
    for a in arrays:
        ok = ok & jnp.all(jnp.isfinite(a))
    return ok


def outputs_finite(*arrays):
    """输出全部有限才为真。与 ``finite_inputs`` 分开：CLN025 v1（2026-12-12）出现过输入有限、求解状态 0、
    梯度全为 inf（experiments/2026-12-12_cln025_pbsa/README.md）。"""
    ok = jnp.asarray(True)
    for a in arrays:
        ok = ok & jnp.all(jnp.isfinite(a))
    return ok


def first_failure(pairs):
    """pairs = [(stage, status), ...]：按顺序返回第一个非 CONVERGED 的 (status, stage)；全成功为 (0, STAGE_NONE)。"""
    st = jnp.asarray(CONVERGED, jnp.int32)
    stage = jnp.asarray(STAGE_NONE, jnp.int32)
    for s, code in reversed(pairs):
        bad = jnp.asarray(code) != CONVERGED
        st = jnp.where(bad, jnp.asarray(code, jnp.int32), st)
        stage = jnp.where(bad, jnp.int32(s), stage)
    return st, stage


def with_input_check(status, ok):
    """输入非有限时状态码改为 NONFINITE。"""
    return jnp.where(ok, status, NONFINITE).astype(jnp.int32)


def raise_if_failed(result: SolveResult) -> SolveResult:
    """strict 模式（调用者显式使用；在 jit 外调用）。"""
    st = int(result.status)
    if st != CONVERGED:
        raise RuntimeError(f"求解失败: {STATUS_NAMES.get(st, st)}, "
                           f"relres={float(result.relative_residual):.3e}")
    return result
