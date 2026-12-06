"""一般离子组成的非线性 PB (APBS `npbe`), 2.0 Phase 4.4 Task D1
(计划 docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-npbe.md)。

APBS 定义 (快照 pmgc/mypdec.c eval_boltzmann_vec、mg/vpmg.c:178-182, 355-359, 450-466):
    −∇·ε∇u + κ̄²·f(u) = b,   f(u) = Σ_j (−s_j q_j) exp(−q_j u),   s_j = c_j / (2I),
κ̄² = zkappa2·κ (κ 为离子可及度)。Σ_j s_j q_j² = 1, 所以 f′(0) = 1, 小 u 退回 LPBE;
1:1 等浓度时 f = sinh, 与 nonlinear.npb_newton 的方程相同。

延拓: |q_j u| > U 时指数按一阶延拓 (同 nonlinear._bsinh 的理由: 泛函保持凸、C¹, 阻尼
Newton 全局收敛)。U 取 nonlinear.NPB_U_CLIP。APBS 自己在 ±85 截断 (c 平、dc 不为 0),
并在能量的 Vcap_exp 截断时 VASSERT 中止。离子区 max|q u| 作为诊断返回, 用来判断延拓
或 APBS 截断是否被触发; 收敛解在离子区 |q u| ≤ U 时与精确指数相同。

现有 nonlinear.py (1:1 sinh) 不动。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .. import ACCUM_DTYPE
from .multigrid import build_levels, make_preconditioner
from .nonlinear import NPB_U_CLIP
from .operator import apply_operator, jacobi_diagonal
from .solver import pcg_solve

VSMALL = 1e-9  # MALOC; Vpmg_qmEnergyNONLIN 的 pvec·κ > VSMALL 门槛


def ion_terms(charges, conc):
    """(q_j, s_j)，s_j = c_j/(2I)。校验电中性 (Σ c q = 0，同 vpbe.c:405-409 / input.py)。"""
    q = np.asarray(charges, np.float64)
    c = np.asarray(conc, np.float64)
    if q.shape != c.shape or q.ndim != 1 or q.size == 0:
        raise ValueError("charges 与 conc 必须是等长的一维序列")
    if abs(float(np.sum(c * q))) > 1e-12:
        raise ValueError(f"离子组成不满足电中性: Σcq = {float(np.sum(c * q)):g} M")
    ionic = 0.5 * float(np.sum(c * q * q))
    if ionic <= 0:
        raise ValueError("离子强度为 0: 非线性离子项不存在, 请用线性 PB")
    return q, c / (2.0 * ionic)


def _bexp(x):
    a = jnp.clip(x, -NPB_U_CLIP, NPB_U_CLIP)
    return jnp.exp(a) * (1.0 + (x - a))


def _bexp_d(x):          # d/dx _bexp
    return jnp.exp(jnp.clip(x, -NPB_U_CLIP, NPB_U_CLIP))


def _bexp_int(x):        # ∫ 使 d/dx = _bexp, 且 |x| ≤ U 时 = exp(x)
    a = jnp.clip(x, -NPB_U_CLIP, NPB_U_CLIP)
    return jnp.exp(a) * (1.0 + (x - a) + 0.5 * (x - a) ** 2)


def ion_f(u, q, s):
    """f(u) = Σ_j (−s_j q_j) bexp(−q_j u)。"""
    return sum(float(-sj * qj) * _bexp(-qj * u) for qj, sj in zip(q, s))


def ion_fprime(u, q, s):
    return sum(float(sj * qj * qj) * _bexp_d(-qj * u) for qj, sj in zip(q, s))


def ion_G(u, q, s):
    """G(u) = Σ_j s_j (bexp_int(−q_j u) − 1), G′ = f, G(0) = 0。"""
    return sum(float(sj) * (_bexp_int(-qj * u) - 1.0) for qj, sj in zip(q, s))


def npbe_newton_ions(ex, ey, ez, kbar2, b, u_start, mask, h, q, s, *, tol, inner_tol, max_newton,
                     max_iter, use_mg, mg_min_n=7, mg_nu=2, mg_coarse_sweeps=50):
    """−∇·ε∇u + κ̄² f(u) = b 的阻尼 Newton, 结构同 nonlinear.npb_newton (fp64 外层、对凸泛函
    E 的 Armijo、内层 PCG(+MG) 用 κ̄² f′(u))。与之不同: 每步先试全步, 残差范数减半即接受
    (近收敛时能量 Armijo 被舍入支配, 见 body 注释)。u_start 的壳层值即 Dirichlet 边界。

    返回 (u, newton_iters, rel_residual, converged, max_abs_qu_ion)。最后一项是离子区
    (κ̄² > 0 的内点) 上 max_j|q_j|·|u|, 用来报告延拓 (> U) 或 APBS 截断 (> 85) 是否触发。"""
    dt = u_start.dtype
    f64 = ACCUM_DTYPE
    ex, ey, ez, kbar2, b = (a.astype(f64) for a in (ex, ey, ez, kbar2, b))
    ion = kbar2 > 0
    zk = jnp.zeros_like(kbar2)
    bnorm = jnp.sqrt(jnp.sum((b * mask) ** 2))
    nrm = lambda f: jnp.sqrt(jnp.sum(f * f))
    ex32, ey32, ez32 = (a.astype(dt) for a in (ex, ey, ez))
    qmax = float(np.max(np.abs(q)))

    def resid(u):
        return (apply_operator(u, ex, ey, ez, zk, h) + jnp.where(ion, kbar2 * ion_f(u, q, s), 0.0)
                - b) * mask

    def energy(u):
        au = apply_operator(u, ex, ey, ez, zk, h)
        ab = apply_operator(jnp.where(mask, 0.0, u), ex, ey, ez, zk, h)
        ion_e = jnp.where(ion, kbar2 * ion_G(u, q, s), 0.0)
        return jnp.sum(jnp.where(mask, 0.5 * u * au + 0.5 * u * ab + ion_e - b * u, 0.0))

    def cond(st):
        _, _, fn, it, moved = st
        return (fn > tol * bnorm) & (it < max_newton) & moved

    def body(st):
        u, f, fn, it, _ = st
        keff = jnp.where(ion, kbar2 * ion_fprime(u, q, s), 0.0).astype(dt)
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
        slope = jnp.sum(f * d)

        def ls_cond(st_):
            a, enew, j = st_
            return (~jnp.isfinite(enew) | (enew > e0 + 1e-4 * a * slope)) & (j < 30)

        def ls_body(st_):
            a, _, j = st_
            a = a * 0.5
            return a, energy(u + a * d), j + 1

        # 近收敛时一步的能量下降低于能量本身的舍入 (强电荷自能大), Armijo 判据被噪声支配,
        # 全步被拒、只走噪声级小步, 残差停滞 (2026-12-04 ion q×3 1:1 实测停在 1.66e-10·‖b‖)。
        # 所以先试全 Newton 步: 残差范数至少减半就直接接受; 否则走能量 Armijo 回溯 (远离解时的全局收敛)。
        f_full = resid(u + d)
        full_ok = jnp.isfinite(nrm(f_full)) & (nrm(f_full) <= 0.5 * fn)
        a, enew, _ = jax.lax.cond(
            full_ok, lambda: (jnp.asarray(1.0, f64), e0, 0),
            lambda: jax.lax.while_loop(ls_cond, ls_body, (jnp.asarray(1.0, f64), energy(u + d), 0)))
        good = full_ok | ((slope < 0) & jnp.isfinite(enew) & (enew <= e0 + 1e-4 * a * slope))
        a = jnp.where(good, a, 0.0)
        u_new = u + a * d
        f_new = jnp.where(full_ok, f_full, resid(u_new))
        return u_new, f_new, nrm(f_new), it + 1, good

    u0 = u_start.astype(f64)
    f0 = resid(u0)
    u, _, fn, it, _ = jax.lax.while_loop(
        cond, body, (u0, f0, nrm(f0), jnp.asarray(0, jnp.int32), jnp.asarray(True)))
    quq = jnp.max(jnp.where(ion & mask, qmax * jnp.abs(u), 0.0))
    return u.astype(dt), it, (fn / bnorm).astype(dt), fn <= tol * bnorm, quq


def npbe_energy_kT(u, qf_kT, eps_x, eps_y, eps_z, kbar2, grid, zmagic, q, s, *, zkappa2) -> dict:
    """APBS `Vpmg_energy` (vpmg.c:1273-1300) 的 npbe 口径, kT:
    有盐 total = qf − diel − qm; 零盐 total = ½·qf。qf_kT 由调用方按 chgm 给 (Σqu 或 Σρu h³, 不乘 ½)。
    qm = h³/zmagic · Σ_{κ > VSMALL} κ̄² Σ_j s_j (e^{−q_j u} − 1) (Vpmg_qmEnergyNONLIN, 全部节点, pvec ≡ 1);
    指数不延拓 (同 APBS Vcap_exp), 另报 max|q u| 与是否超过 APBS 的 85 截断。"""
    from .observables import dielectric_energy_kT
    u = jnp.asarray(u, ACCUM_DTYPE)
    qmax_u = float(jnp.max(jnp.where(jnp.asarray(kbar2) > 0,
                                     float(np.max(np.abs(q))) * jnp.abs(u), 0.0)))
    if zkappa2 < VSMALL:
        return {"qf": float(qf_kT), "diel": None, "qm": 0.0, "total": 0.5 * float(qf_kT),
                "max_abs_qu_ion": qmax_u, "apbs_exp_chopped": False}
    diel = float(dielectric_energy_kT(u, eps_x, eps_y, eps_z, grid, zmagic=zmagic))
    k2 = jnp.asarray(kbar2, ACCUM_DTYPE)
    live = (k2 / zkappa2) > VSMALL
    g = sum(float(sj) * (jnp.exp(-qj * u) - 1.0) for qj, sj in zip(q, s))
    qm = float(jnp.sum(jnp.where(live, k2 * g, 0.0)) * grid.h ** 3 / zmagic)
    return {"qf": float(qf_kT), "diel": diel, "qm": qm, "total": float(qf_kT) - diel - qm,
            "max_abs_qu_ion": qmax_u, "apbs_exp_chopped": qmax_u > 85.0}
