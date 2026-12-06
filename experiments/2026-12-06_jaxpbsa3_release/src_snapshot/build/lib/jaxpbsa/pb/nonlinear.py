"""非线性 PB 的阻尼 Newton 与离子能量项 (从 energy.py 原样搬出, 2.0 计划 Task 2)。

搬家的原因: single_state.solve_state 需要调用 npb_newton, 而 energy.py 又要调用 single_state;
放在 energy.py 会成环。数值与签名不变。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import ACCUM_DTYPE
from ..constants import BJERRUM_VAC, KT_TO_KCAL
from .multigrid import build_levels, make_preconditioner
from .operator import apply_operator, jacobi_diagonal
from .solver import pcg_solve

#: NPB 的有界双曲函数转折点(kT/e)。|u| > U 时 sinh 按一阶延拓 sinh(U) + cosh(U)(u − U)(同 pyDelPhi 的
#: bounded hyperbolic), 能量项与 Jacobian 取**与之严格对应**的原函数与导数 —— 泛函仍凸、C¹, 阻尼 Newton
#: 全局收敛。硬截断(sinh 平掉)会让 F 不再是 E 的梯度: GCS 下离子区从 vdW 面紧外侧开始, 带电原子旁的
#: LPB 初值有几十 kT/e, 实测硬截断下 Newton 发散。收敛解在离子区 |u| 远小于 U 时与精确 sinh 相同。
NPB_U_CLIP = 30.0


def _bsinh(u):
    U = NPB_U_CLIP
    a = jnp.clip(u, -U, U)
    return jnp.sinh(a) + jnp.cosh(a) * (u - a)


def _bcosh(u):  # d/du _bsinh
    return jnp.cosh(jnp.clip(u, -NPB_U_CLIP, NPB_U_CLIP))


def _bcosh_m1(u):  # ∫₀ᵘ _bsinh = cosh(a) − 1 + sinh(a)(u − a) + ½cosh(a)(u − a)²
    a = jnp.clip(u, -NPB_U_CLIP, NPB_U_CLIP)
    return jnp.cosh(a) - 1.0 + jnp.sinh(a) * (u - a) + 0.5 * jnp.cosh(a) * (u - a) ** 2


def npb_newton(ex, ey, ez, kbar2, b, u_start, mask, h, *, tol, inner_tol, max_newton, max_iter,
               use_mg, mg_min_n=7, mg_nu=2, mg_coarse_sweeps=50):
    """非线性 PB  F(u) = −∇·(ε∇u) + κ̄² sinh u − b = 0  的阻尼 Newton(JCP 545 (2026) 114452 式 1)。

    J(u) = −∇·ε∇ + diag(κ̄² cosh u): 就是把 κ̄² 换成 κ̄² cosh u 的 LPB 算子, 仍 SPD —— 内层直接用
    现有 PCG(+MG)。u_start 的 shell 值即 Dirichlet 边界(Newton 步在边界上取 0)。NPB 是凸泛函
    E(u) 的 Euler–Lagrange 方程(∇E = F), 线搜索是对 E 的 Armijo 回溯。收敛: ‖F·mask‖ ≤ tol·‖b·mask‖(fp64 外层, 见下), 线搜索失败即停。κ̄² ≡ 0 时 u_start 已是解, 0 步返回。
    返回 (u, newton_iters, rel_residual, converged)。"""
    dt = u_start.dtype
    # 混合精度(同迭代精化): 外层 u / 残差 / 线搜索能量走 fp64, 内层 Jacobian PCG 仍 fp32。
    # fp32 外层的残差底线实测 1–3e-4·‖b‖(GCS 离子区紧贴 vdW 面, 带电原子旁 u 几十 kT, κ̄² sinh u 与
    # ∇·ε∇u 大数相消), 到不了 tol; fp32 能量在线搜索里也分辨不出下降。外层只多几次模板运算, 不进 PCG。
    f64 = ACCUM_DTYPE
    ex, ey, ez, kbar2, b = (a.astype(f64) for a in (ex, ey, ez, kbar2, b))
    ion = kbar2 > 0
    zk = jnp.zeros_like(kbar2)
    bnorm = jnp.sqrt(jnp.sum((b * mask) ** 2))
    nrm = lambda f: jnp.sqrt(jnp.sum(f * f))
    ex32, ey32, ez32 = (a.astype(dt) for a in (ex, ey, ez))

    def resid(u):
        sh = jnp.where(ion, kbar2 * _bsinh(u), 0.0)
        return (apply_operator(u, ex, ey, ez, zk, h) + sh - b) * mask

    def energy(u):
        # 离散凸泛函 E(u), ∇_内节点 E = resid(u)(A₀ 对称; 边界值作已知源): 线搜索用它, 不用 ‖F‖ ——
        # 内层 PCG 不精确时 Newton 方向对 ‖F‖ 未必下降, 对 E 一定下降(J SPD)。
        au = apply_operator(u, ex, ey, ez, zk, h)
        ab = apply_operator(jnp.where(mask, 0.0, u), ex, ey, ez, zk, h)
        ion_e = jnp.where(ion, kbar2 * _bcosh_m1(u), 0.0)
        dens = jnp.where(mask, 0.5 * u * au + 0.5 * u * ab + ion_e - b * u, 0.0)
        return jnp.sum(dens)

    # 停: 到 tol、到步数上限、或线搜索失败(那一步不走)。**不看 ‖F‖ 降没降**: 离解远时(LPB 初值在离子区
    # 进了 |u| > U 的延拓段)E 降而 ‖F‖ 升是正常的 —— Kirkwood h=0.5 实测第一步 E 1.59e12 → 1.38e12、
    # ‖F‖ 反升, 按 ‖F‖ 判停滞会在第一步就停。
    def cond(st):
        _, _, fn, it, moved = st
        return (fn > tol * bnorm) & (it < max_newton) & moved

    def body(st):
        u, f, fn, it, _ = st
        keff = jnp.where(ion, kbar2 * _bcosh(u), 0.0).astype(dt)
        pre = None
        if use_mg:
            pre = make_preconditioner(build_levels(ex32, ey32, ez32, keff, h, min_n=mg_min_n),
                                      nu1=mg_nu, nu2=mg_nu, coarse_sweeps=mg_coarse_sweeps)
        d, _, _, _ = pcg_solve(lambda v: apply_operator(v, ex32, ey32, ez32, keff, h),
                                 (-f).astype(dt), jnp.zeros_like(u, dtype=dt),
                                 jacobi_diagonal(ex32, ey32, ez32, keff, h), mask,
                                 precond=pre, tol=inner_tol, max_iter=max_iter)
        d = d.astype(f64)

        e0 = energy(u)
        slope = jnp.sum(f * d)  # ∇E·d < 0

        def ls_cond(s):  # 试探点非有限(溢出)也减半, 不当作通过(NaN 比较恒假)
            a, enew, j = s
            return (~jnp.isfinite(enew) | (enew > e0 + 1e-4 * a * slope)) & (j < 30)

        def ls_body(s):
            a, _, j = s
            a = a * 0.5
            return a, energy(u + a * d), j + 1

        a, enew, _ = jax.lax.while_loop(ls_cond, ls_body, (jnp.asarray(1.0, f64), energy(u + d), 0))
        # 线搜索失败(或 d 不是下降方向)就不走, 并停。早先版本照走 a = 2⁻²⁰ 那一步, 且能量是 fp32 逐点算的
        # —— 5090 上 4/27 个蛋白残差一步涨到 1e7–1e8·‖b‖。
        good = (slope < 0) & jnp.isfinite(enew) & (enew <= e0 + 1e-4 * a * slope)
        a = jnp.where(good, a, 0.0)
        u_new = u + a * d
        f_new = resid(u_new)
        return u_new, f_new, nrm(f_new), it + 1, good

    u0 = u_start.astype(f64)
    f0 = resid(u0)
    fn0 = nrm(f0)
    u, _, fn, it, _ = jax.lax.while_loop(
        cond, body, (u0, f0, fn0, jnp.asarray(0, jnp.int32), jnp.asarray(True)))
    return u.astype(dt), it, (fn / bnorm).astype(dt), fn <= tol * bnorm


def npb_ion_energy(u, kbar2, mask, h):
    """JCP 545 (2026) 114452 式 13 的离子项(kcal/mol): (h³/4πl_B) Σ κ̄² [−(cosh u − 1) + ½ u sinh u],
    只在溶剂侧 Ω_i^C(κ̄² > 0)求和; 两个边界面积分按原文丢掉。小 u 时两项 −u²/2 + u²/2 抵消 → 退回 LPB。"""
    dens = jnp.where((kbar2 > 0) & mask, kbar2 * (-_bcosh_m1(u) + 0.5 * u * _bsinh(u)), 0.0)
    return jnp.sum(dens, dtype=ACCUM_DTYPE) * (h ** 3) / (4.0 * jnp.pi * BJERRUM_VAC) * KT_TO_KCAL
