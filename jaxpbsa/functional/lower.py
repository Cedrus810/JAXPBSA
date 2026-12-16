"""3.0 M03：模型 → 离散场 → 能量 / 残差 / 线性化 / 求解（细化稿 §4.3）。

``fields`` 只调用 2.0 的公开构图函数，与 2.0 ``make_force_solver(srfm=…)`` 的溶剂态构图相同。
能量 J(v; x) = c·Σ_terms E(u)，u = g(x) + v；残差（自然单位）= A u + κ̄² f(u) − b（内点），
满足 ∂J/∂v = −c·残差。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import BJERRUM_VAC, debye_kappa2

from ..pb.boundary import _multipole_tensor, apbs_solute_center_radius, mdh_boundary_values, sdh_boundary_values
from ..pb.charges import assign_density_bspline_vectorized, source_term
from ..pb.grid import GridSpec
from ..pb.multigrid import build_levels, make_preconditioner
from ..pb.nonlinear_ions import npbe_newton_ions
from .coulomb_fast import coulomb_sum, make_exterior
from ..pb.operator import (coulomb_boundary_values, dh_boundary_values, interior_mask,
                           shell_indices)
from ..pb.single_state import PBProblem, SolveConfig, solve_state
from ..pb.surface_spline import spline_offsets
from .surface import spline_maps_stable
from ..engine.result import SolveResult, linear_status, newton_status
from .discrete import DirichletOperator, compose, metric_constant
from .model import LinearSalt, PBModel
from .terms import Dielectric, IonicLinear, IonicNonlinear, Source


@dataclass(frozen=True, eq=False)
class Lowered:
    model: PBModel
    grid: GridSpec
    mask: jnp.ndarray
    shell_xyz: jnp.ndarray
    shell_flat: jnp.ndarray
    center: jnp.ndarray
    offsets: jnp.ndarray
    kappa2_phys: float
    ion_q: tuple
    ion_s: tuple
    _faces: tuple = ()
    # 2026-12-16 第一阶段任务 7：t = T/298.15。u = eφ/kT_T，源项 b_T = 4π l_B(T) ρ = b₂₉₈/t，度量 c_T = c₂₉₈·t（kT_T 单位），
    # 换成 kT₂₉₈ 再乘 t；所以 energy = c₂₉₈·t²·S，边界值 ∝ l_B(T) 除以 t，盒外场能（kT₂₉₈）对 g 二次、乘 t²。
    # 线性 PB 下这些因子相消，T 只经 κ²(T) 进入（与 with_params 的 dE/dT 一致）；t = 1 时全部为乘除 1.0，逐位不变。
    t_scale: object = 1.0

    # ---- x → 离散场 -------------------------------------------------------------------------
    def _shell_field(self, values, dt):
        n = self.grid.shape
        return jnp.zeros(n, dt).reshape(-1).at[self.shell_flat].set(values).reshape(n)

    def boundary_values(self, points, coords, q, radii):
        """边界模型在任意点 [S,3] 上的值（kT_T/e）；``boundary`` 与盒外场能 ``exterior_energy`` 共用。"""
        return self._boundary_values_298(points, coords, q, radii) / self.t_scale

    def _boundary_values_298(self, points, coords, q, radii):
        m = self.model
        k2 = self.kappa2_phys
        if isinstance(k2, float):
            kappa = float(np.sqrt(k2)) if k2 > 0 else 0.0
        else:  # with_params：κ² 是可导量（有电解质时恒 > 0）
            kappa = jnp.sqrt(k2)
        traced = not isinstance(kappa, float)
        # 点坐标（numpy fp64 常量）转成输入 dtype：fp32 路径不被提升到 fp64（2026-12-05 整体收口，
        # experiments/2026-12-05_jaxpbsa3_consolidation/diag_nan_fp32.log）。fp64 路径不变。
        points = points.astype(coords.dtype)
        if m.boundary == "zero":
            return jnp.zeros(points.shape[:-1], coords.dtype)
        if m.boundary == "dh_netcharge":
            s = jnp.sum((coords - self.center) ** 2, axis=1)  # 安全范数：原子恰在网格中心时导数不出 NaN
            dist = jnp.where(s > 0, jnp.sqrt(jnp.where(s > 0, s, 1.0)), 0.0)
            a = jnp.max(jnp.where(q != 0, dist, -jnp.inf)) + m.ion_radius
            if traced:
                r = jnp.linalg.norm(points - self.center, axis=-1)
                return (BJERRUM_VAC * q.sum() / m.eps_out * jnp.exp(-kappa * (r - a)) / (r * (1.0 + kappa * a)))
            return dh_boundary_values(points, self.center, q.sum(), m.eps_out, kappa, a)
        if m.boundary == "coulomb":  # 闭式导数（functional/coulomb_fast.py，2026-12-06）；取值与 _blocked_atom_sum 逐位相同
            return BJERRUM_VAC * coulomb_sum(points, coords, q) / m.eps_in
        if m.boundary == "mdh":
            return BJERRUM_VAC * _blocked_atom_sum(points, coords, q, radii, kappa) / m.eps_out
        if traced:
            return _sdh_salt(points, coords, q, radii, m.eps_in, m.eps_out, kappa)
        return _sdh_fast(points, coords, q, radii, m.eps_in, m.eps_out, kappa)

    def with_params(self, eps_in=None, eps_out=None, ionic_strength_M=None, temperature=None, swin=None,
                    ion_radius=None, ion_conc_M=None) -> "Lowered":
        """模型参数换成（可导的）给定值。网格与表面 stencil 不变（stencil 按原 w、离子半径建，取同值时覆盖范围相同）。

        - ε_in、ε_out：全部模型。
        - ionic_strength_M：线性盐（LinearSalt）。
        - temperature（K）：只对线性 PB。3.0 的无量纲写法里，线性 PB 的 u 与 J* 按 1/T 缩放、再乘 kT 换回
          kcal/mol，二者抵消，T 只经 κ² = debye_kappa2(I, ε_out, T) 进入能量；非线性 PB 的 Boltzmann 项
          处处含 T，不在此列。默认 298.15 K（与 KT_TO_KCAL 一致）。
        - swin（Å）、ion_radius（Å）：表面窗口与离子排除半径。
        - ion_conc_M：非线性 PB 各离子浓度（M）；I = ½Σc q²，s_j = c_j/(2I)，κ² 随之变。单独改一种离子会
          破坏电中性，只在电中性方向上有物理意义。
        包络定理对参数成立：dU/dθ = ∂(J_s − J_r − W_s + W_r)/∂θ（固定解）。
        """
        m = self.model
        el = m.electrolyte
        if ionic_strength_M is not None and not isinstance(el, LinearSalt):
            raise ValueError("离子强度梯度只对线性 PB（LinearSalt）")
        if temperature is not None and m.nonlinear:
            raise ValueError("温度梯度只对线性 PB")
        if ion_conc_M is not None and not m.nonlinear:
            raise ValueError("离子浓度梯度只对非线性 PB（Ions）")
        ei = m.eps_in if eps_in is None else eps_in
        eo = m.eps_out if eps_out is None else eps_out
        t = m.temperature_K if temperature is None else temperature
        ion_s = self.ion_s
        if ion_conc_M is not None:
            q = jnp.asarray(el.charges, dtype=jnp.asarray(ion_conc_M).dtype)
            c = jnp.asarray(ion_conc_M)
            i_s = 0.5 * jnp.sum(c * q * q)
            ion_s = tuple(c[j] / (2.0 * i_s) for j in range(len(self.ion_q)))
        elif ionic_strength_M is not None:
            i_s = ionic_strength_M
            el = LinearSalt(ionic_strength_M)
        else:
            i_s = m.ionic_strength_M()
        k2 = debye_kappa2(i_s, eo, t) if el is not None else 0.0
        nm = replace(m, eps_in=ei, eps_out=eo, electrolyte=el)
        if swin is not None:  # 绕过 __post_init__ 的 swin > 0 检查（可导量不能做 Python 比较）
            object.__setattr__(nm, "swin", swin)
        if ion_radius is not None:
            object.__setattr__(nm, "ion_radius", ion_radius)
        return replace(self, model=nm, kappa2_phys=k2, ion_s=ion_s)

    def boundary(self, coords, q, radii):
        if self.model.boundary == "zero":
            return jnp.zeros(self.grid.shape, coords.dtype)
        return self._shell_field(self.boundary_values(self.shell_xyz, coords, q, radii), coords.dtype)

    def exterior_energy(self, coords, q, radii):
        """盒外场能 W_out（kT）：边界模型的场在盒外（均匀 ε_out、κ）的能量
        ½∫_out(ε|∇φ|² + εκ²φ²) = −(1/8πl_B) ∮ g ε_out ∂_n g dS（n 为盒的外法向）。
        六个面上梯形求积，∂_n g 对 ``boundary_values`` 做 jvp。只依赖 x，不依赖盒内解，
        所以 J* − W_out 仍对 v 驻值（包络定理成立）。零边界时为 0。
        依据：Born 离子实测 ΔJ* − ½ρᵀΔu = −22.8 kcal/mol（ε_in=1，盒半长 6 Å），
        ΔJ* − ΔW_out 与 ½ρᵀΔu 差 0.14（experiments/2026-12-05_jaxpbsa3_m05/README.md）。"""
        if self.model.boundary == "zero":
            return jnp.zeros((), coords.dtype)
        if self.model.boundary == "coulomb":  # 同一公式的闭式导数版（functional/coulomb_fast.py，2026-12-06）
            a = BJERRUM_VAC / self.model.eps_in
            return -self.model.eps_out * a * a * make_exterior(self._faces)(coords, q) / (8.0 * math.pi * BJERRUM_VAC)
        tot = jnp.zeros((), coords.dtype)
        for pts, w, nrm in self._faces:
            pts, w, nrm = (x.astype(coords.dtype) for x in (pts, w, nrm))
            g, dg = jax.jvp(lambda p: self.boundary_values(p, coords, q, radii), (pts,),
                            (jnp.broadcast_to(nrm, pts.shape),))
            tot = tot + jnp.sum(w * (-g * self.model.eps_out * dg))
        return tot / (8.0 * math.pi * BJERRUM_VAC) * self.t_scale ** 2

    def fields(self, coords, q, radii) -> PBProblem:
        m = self.model
        rho = assign_density_bspline_vectorized(coords, q, self.grid, int(m.chgm[-1]))
        b = source_term(rho, self.grid) / self.t_scale
        maps = spline_maps_stable(coords, radii, self.grid, m.eps_in, m.eps_out, m.swin, m.ion_radius,
                           self.kappa2_phys, int(m.srfm[-1]), self.offsets)
        return PBProblem(b, maps["eps_x"], maps["eps_y"], maps["eps_z"], maps["kbar2"],
                         self.boundary(coords, q, radii))

    # ---- 能量项与求值 ----------------------------------------------------------------------
    def terms(self, f: PBProblem):
        ion = (IonicNonlinear(f.kbar2, self.ion_q, self.ion_s) if self.model.nonlinear
               else IonicLinear(f.kbar2))
        return (Source(f.b), Dielectric(f.eps_x, f.eps_y, f.eps_z), ion)

    def energy(self, v, f: PBProblem):
        """J(v)，kT。"""
        u = compose(v, f, self.mask)
        return metric_constant(self.grid.h) * self.t_scale ** 2 * sum(t.energy(u, self.mask, self.grid.h)
                                                  for t in self.terms(f))

    def residual(self, v, f: PBProblem):
        """A u + κ̄² f(u) − b（内点，自然单位）；∂J/∂v = −c·residual。"""
        u = compose(v, f, self.mask)
        return sum(t.residual(u, self.mask, self.grid.h) for t in self.terms(f))

    def linearize(self, v, f: PBProblem) -> DirichletOperator:
        u = compose(v, f, self.mask)
        k_eff = sum(t.curvature(u) for t in self.terms(f)) + jnp.zeros_like(u)
        return DirichletOperator(f.eps_x, f.eps_y, f.eps_z, k_eff, self.mask, float(self.grid.h))

    def project_rhs(self, v):
        """伴随 / 切线右端投影到算符值域；Dirichlet 算符非奇异，恒等（PeriodicLowered 覆盖）。"""
        return v

    def make_preconditioner(self, op, cfg: SolveConfig):
        """切线 / 伴随 PCG 的预条件（2026-12-16 第一阶段任务 8：从 autodiff/implicit.py 搬入，代码逐字相同）。
        Dirichlet 用几何多重网格；无壳层边界（周期、Neumann）由 ``PeriodicLowered`` 给出各自的预条件。"""
        if not cfg.use_mg:
            return None
        return make_preconditioner(build_levels(op.eps_x, op.eps_y, op.eps_z, op.kbar2, op.h, min_n=cfg.mg_min_n),
                                   nu1=cfg.mg_nu, nu2=cfg.mg_nu, coarse_sweeps=cfg.mg_coarse_sweeps,
                                   coarse=cfg.mg_coarse, dense_max_n=cfg.mg_dense_max_n)

    # ---- 求解 ------------------------------------------------------------------------------
    def _uniform_linear(self) -> bool:
        """均匀介电（ε_in = ε_out，面介电恒为 ε_in）、无电解质：参考态的情形，可用 DST 直接解。"""
        m = self.model
        return (m.electrolyte is None and isinstance(m.eps_in, float) and isinstance(m.eps_out, float)
                and m.eps_in == m.eps_out)

    def solve(self, f: PBProblem, cfg: SolveConfig, u_init=None) -> SolveResult:
        if self._uniform_linear() and cfg.method == "pcg":
            # 参考态用 DST 直接解（2026-12-05 GPU 剖析：参考态 PCG+MG 在 S4 复合物上约 21 ms/次）。
            # 状态由真残差判定，不默认收敛：relres = ‖F(u)‖/‖b‖（内点），≤ tol 为 CONVERGED。
            # 切线/伴随求解仍走 PCG（implicit.py），与这里无关。
            lin = solve_state(f, self.grid, SolveConfig(**{**cfg.__dict__, "method": "dst", "dst_eps": self.model.eps_in}))
            v = jnp.where(self.mask, lin.u, 0.0)
            rr = (jnp.linalg.norm(self.residual(v, f) * self.mask)
                  / jnp.maximum(jnp.linalg.norm(f.b * self.mask), jnp.finfo(lin.u.dtype).tiny))
            st = linear_status(rr <= cfg.tol, jnp.asarray(0, jnp.int32), rr, cfg.max_iter)
            zero = jnp.zeros((), rr.dtype)
            return SolveResult(lin.u, st, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32), rr, zero, st == 0)
        lin_cfg = cfg if not cfg.nonlinear else SolveConfig(**{**cfg.__dict__, "nonlinear": False})
        lin = solve_state(f, self.grid, lin_cfg, u_init)
        zero = jnp.zeros((), lin.relres.dtype)
        if not self.model.nonlinear:
            st = linear_status(lin.converged, lin.iters, lin.relres, cfg.max_iter)
            return SolveResult(lin.u, st, lin.iters, jnp.asarray(0, jnp.int32), lin.relres, zero,
                               st == 0)
        u, steps, rr, ok, quq = npbe_newton_ions(
            f.eps_x, f.eps_y, f.eps_z, f.kbar2, f.b, lin.u, self.mask, self.grid.h,
            self.ion_q, self.ion_s, tol=cfg.tol, inner_tol=cfg.newton_inner_tol,
            max_newton=cfg.newton_max_iter, max_iter=cfg.max_iter, use_mg=cfg.use_mg,
            mg_min_n=cfg.mg_min_n, mg_nu=cfg.mg_nu, mg_coarse_sweeps=cfg.mg_coarse_sweeps)
        st = newton_status(ok, steps, rr, cfg.newton_max_iter)
        return SolveResult(u, st, lin.iters, steps, rr, quq.astype(rr.dtype), st == 0)


def lower(model: PBModel, grid: GridSpec, r_max: float) -> Lowered:
    """r_max：最大原子半径（Å），决定表面构图的静态 stencil。周期 / Neumann 返回 ``PeriodicLowered``（同一方法集）。"""
    if model.boundary in ("periodic", "neumann"):
        from .periodic import PeriodicLowered
        ion_q = ion_s = ()
        if model.nonlinear:
            q, s = model.electrolyte.terms()
            ion_q, ion_s = tuple(float(x) for x in q), tuple(float(x) for x in s)
        return PeriodicLowered(model, grid, spline_offsets(float(r_max), model.swin, model.ion_radius, grid.h),
                               model.kappa2_phys(), ion_q, ion_s, model.temperature_K / 298.15, model.boundary)
    shell_xyz, shell_flat = shell_indices(grid)
    center = jnp.asarray(np.asarray(grid.origin) + 0.5 * (np.asarray(grid.shape) - 1) * grid.h)
    if model.nonlinear:
        q, s = model.electrolyte.terms()
        ion_q, ion_s = tuple(float(x) for x in q), tuple(float(x) for x in s)
    else:
        ion_q = ion_s = ()
    return Lowered(model, grid, interior_mask(grid), shell_xyz, shell_flat, center,
                   spline_offsets(float(r_max), model.swin, model.ion_radius, grid.h),
                   model.kappa2_phys(), ion_q, ion_s, _box_faces(grid), t_scale=model.temperature_K / 298.15)


def _blocked_atom_sum(points, coords, q, radii, kappa: float, atom_block: int = 128):
    """Σ_j q_j k(|p − r_j|)，k = 1/d（kappa = 0，库仑边界）或 e^{−κ(d−R_j)}/(d(1+κR_j))（mdh）。

    与 2.0 ``coulomb_boundary_values`` / ``mdh_boundary_values`` 同一公式、同一分块与求和顺序，区别是每块用
    ``jax.checkpoint``：反向求导时重算该块，不保存每块的 [S, block] 中间量。2026-12-05 fulda 5090 上
    S4 复合物（N = 1835，S = 174082）不加 checkpoint 时一次要分配 7.49 GiB（15 块 × S × 128 × 3 × fp64）而 OOM
    （experiments/2026-12-05_jaxpbsa3_gpu/README.md）。
    """
    n = coords.shape[0]
    nb = -(-n // atom_block)
    pad = nb * atom_block - n
    c_pad = jnp.concatenate([coords, jnp.repeat(coords[:1], pad, axis=0)], axis=0).reshape(nb, atom_block, 3)
    q_pad = jnp.concatenate([q, jnp.zeros((pad,), q.dtype)]).reshape(nb, atom_block)
    r_pad = jnp.concatenate([radii, jnp.zeros((pad,), radii.dtype)]).reshape(nb, atom_block)

    @jax.checkpoint
    def block(cb, qb, rb):
        d = jnp.sqrt(((points[:, None, :] - cb[None, :, :]) ** 2).sum(-1))
        term = qb[None, :] / jnp.maximum(d, 1e-8)
        if not isinstance(kappa, float) or kappa > 1e-9:  # 同 2.0 _VSMALL；可导 κ 时恒走有盐分支
            term = term * jnp.exp(-kappa * (d - rb[None, :])) / (1.0 + kappa * rb[None, :])
        return term.sum(-1)

    def step(acc, x):
        return acc + block(*x), None

    acc, _ = jax.lax.scan(step, jnp.zeros(points.shape[0], points.dtype), (c_pad, q_pad, r_pad))
    return acc


def _sdh_salt(points, coords, q, radii, eps_p, eps_w, kappa, lb: float = BJERRUM_VAC):
    """2.0 ``sdh_boundary_values`` 的有盐分支（κ 为可导量时用；2.0 版本对 κ 做 Python 分支，不能接 tracer）。
    公式与运算顺序同 ``pb/boundary.py``（单极 + 偶极 + 无迹四极，APBS multipolebc）。"""
    center, size = apbs_solute_center_radius(coords, radii)
    d = coords - center
    charge = jnp.sum(q)
    dip = jnp.sum(d * q[:, None], axis=0)
    outer = d[:, :, None] * d[:, None, :] * q[:, None, None]
    tr = (outer[:, 0, 0] + outer[:, 1, 1] + outer[:, 2, 2]) / 3.0
    quad = jnp.sum(1.5 * (outer - tr[:, None, None] * jnp.eye(3, dtype=d.dtype)), axis=0) / 3.0
    xr = points - center
    r = jnp.sqrt(jnp.sum(xr * xr, axis=1))
    eps_r = eps_w / eps_p
    t0 = (1.0 / eps_w) / r
    t1 = (1.0 / eps_w) * (-1.0) / r ** 3
    t2 = (1.0 / eps_w) * 3.0 / r ** 5
    ka, kr = kappa * size, kappa * r
    e = jnp.exp(ka - kr)
    t0 = e / (1.0 + ka) * t0
    t1 = 3.0 * eps_r * e * (1.0 + kr) * t1 / (1.0 + ka + eps_r * (2.0 + 2.0 * ka + ka * ka))
    t2 = (5.0 * eps_r * e * (3.0 + 3.0 * kr + kr * kr) * t2
          / (6.0 + 6.0 * ka + 2.0 * ka * ka + eps_r * (9.0 + 9.0 * ka + 4.0 * ka * ka + ka ** 3)))
    dterm, quad_term = _dip_quad_terms(xr, dip, quad)
    return lb * charge * t0 - lb * dterm * t1 + lb * quad_term * t2


def _sdh_multipoles(coords, q, radii):
    """sdh 的中心、半径、总电荷、偶极、无迹四极（同 2.0 ``pb/boundary.sdh_boundary_values``）。"""
    center, size = apbs_solute_center_radius(coords, radii)
    d = coords - center
    dip = jnp.sum(d * q[:, None], axis=0)
    outer = d[:, :, None] * d[:, None, :] * q[:, None, None]
    tr = (outer[:, 0, 0] + outer[:, 1, 1] + outer[:, 2, 2]) / 3.0
    quad = jnp.sum(1.5 * (outer - tr[:, None, None] * jnp.eye(3, dtype=d.dtype)), axis=0) / 3.0
    return center, size, jnp.sum(q), dip, quad


def _dip_quad_terms(xr, dip, quad):
    """xr·dip 与 xrᵀ·quad·xr，逐元素乘加（quad 对称）。

    2.0 写法 ``xr @ dip`` 与 ``einsum("sa,ab,sb->s")`` 在盒外场能的 jvp + 反传里被 XLA 编成低效 dot：
    CLN025 97³（6 × 9409 个面点）2080 Ti 上 sdh 盒外场能值 + 梯度 fp32 3.16 → 0.35 ms、fp64 121.8 → 1.57 ms；
    fp64 对 2.0 写法相对差能量 1.5e-16、梯度 4.3e-15（2026-12-15，experiments/2026-12-15_pbcv_speed/README.md）。"""
    x, y, z = xr[:, 0], xr[:, 1], xr[:, 2]
    dterm = x * dip[0] + y * dip[1] + z * dip[2]
    qterm = (x * x * quad[0, 0] + y * y * quad[1, 1] + z * z * quad[2, 2]
             + 2.0 * (x * y * quad[0, 1] + x * z * quad[0, 2] + y * z * quad[1, 2]))
    return dterm, qterm


def _sdh_fast(points, coords, q, radii, eps_p: float, eps_w: float, kappa: float, lb: float = BJERRUM_VAC):
    """2.0 ``sdh_boundary_values`` 的 3.0 版（κ 为 Python 数）：径向因子同 2.0 ``_multipole_tensor``，
    只把偶极 / 四极缩并换成 ``_dip_quad_terms``。2.0 函数本身不动（APBS 对拍仍走 2.0）。"""
    center, size, charge, dip, quad = _sdh_multipoles(coords, q, radii)
    xr = points - center
    dist = jnp.sqrt(jnp.sum(xr * xr, axis=1))
    t0, t1, t2 = _multipole_tensor(dist, kappa, eps_p, eps_w, size)
    dterm, qterm = _dip_quad_terms(xr, dip, quad)
    return lb * charge * t0 - lb * dterm * t1 + lb * qterm * t2


def _box_faces(grid: GridSpec):
    """六个盒面的 (点 [S,3]、梯形权重 [S]（边 ½、角 ¼）、外法向 [3])。"""
    o, n, h = np.asarray(grid.origin, float), grid.shape, grid.h
    out = []
    for ax in range(3):
        a1, a2 = [i for i in range(3) if i != ax]
        u1, u2 = o[a1] + h * np.arange(n[a1]), o[a2] + h * np.arange(n[a2])
        w1, w2 = np.full(n[a1], h), np.full(n[a2], h)
        w1[[0, -1]] *= 0.5
        w2[[0, -1]] *= 0.5
        p1, p2 = np.meshgrid(u1, u2, indexing="ij")
        w = np.outer(w1, w2).ravel()
        for side, val in ((-1.0, o[ax]), (1.0, o[ax] + h * (n[ax] - 1))):
            pts = np.zeros((p1.size, 3))
            pts[:, ax], pts[:, a1], pts[:, a2] = val, p1.ravel(), p2.ravel()
            nrm = np.zeros(3)
            nrm[ax] = side
            out.append((jnp.asarray(pts), jnp.asarray(w), jnp.asarray(nrm)))
    return tuple(out)
