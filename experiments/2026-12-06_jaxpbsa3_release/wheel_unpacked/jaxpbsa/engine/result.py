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

STATUS_NAMES = {CONVERGED: "CONVERGED", MAX_ITER: "MAX_ITER", STAGNATED: "STAGNATED",
                NONFINITE: "NONFINITE", LINESEARCH_FAIL: "LINESEARCH_FAIL", UNSTABLE: "UNSTABLE"}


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
