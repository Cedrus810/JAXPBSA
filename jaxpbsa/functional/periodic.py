"""无壳层边界族：周期、规范化 Neumann（2026-12-16 第一阶段任务 9–11；总稿 §6.1）。

节点 i = 0..n−1，坐标 origin + i·h，全部节点都是未知量（mask 全 True）。
- 周期：周期 L = n·h；面 i 位于节点 i 与 (i+1) mod n 之间，每轴面数 = n（PBProblem 的面数组形状与节点相同）。
- Neumann（零通量）：面 i 位于 i 与 i+1 之间，每轴面数 = n−1（同 Dirichlet 的形状），盒外无通量。
电荷分配（B 样条）与介电图（3.0 稳定 spl 表面）与 Dirichlet 同一公式；周期时邻域下标 mod n，而节点坐标用未取模下标，
所以原子到节点的距离自动是最近镜像。半径 ≤ VPMGSMALL 的原子不进介电图（同 2.0/3.0 Dirichlet 写法）。
Poisson（无盐）算符奇异、零空间为常数：解的规范 mean(u) = 0，相容条件 Σb = 0。中和约定 ``PBModel.effective_background``：
uniform 时减去均匀中和背景（同 particle/ 的 Ewald 约定；Neumann 按控制体积加权），none 时带净电荷则状态 CONSTRAINT_FAILURE。
background="auto"：周期 → uniform，Neumann → none（第二阶段 T0.5，2026-12-16）。有盐时算符非奇异，不投影。
能量单位与 ``Lowered.energy`` 相同（kT₂₉₈）；无盒外场能（W_out ≡ 0）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from ..engine.result import (BREAKDOWN, CONSTRAINT_FAILURE, CONVERGED, MAX_ITER, NONFINITE, SolveDiagnostics,
                             SolveResult, newton_status)
from ..pb.charges import _bspline_nodes, assign_density_bspline_vectorized, source_term
from ..pb.grid import GridSpec
from ..pb.single_state import PBProblem, SolveConfig
from ..pb.surface_spline import VPMGSMALL, _product_map
from .discrete import metric_constant
from .model import PBModel
from .surface import _char_stable
from .terms import IonicLinear, IonicNonlinear


# ---- 场构建 -------------------------------------------------------------------------------------
def periodic_density(coords, q, grid: GridSpec, order: int):
    """B 样条电荷密度（e/Å³），邻域下标 mod n。"""
    idx, w, _ = _bspline_nodes(coords, grid, order)
    idx = jnp.mod(idx, jnp.asarray(grid.shape))
    values = q[:, None] * w / grid.h ** 3
    rho = jnp.zeros(grid.shape, coords.dtype)
    return rho.at[tuple(idx.reshape(-1, 3).T)].add(values.reshape(-1))


def periodic_maps(coords, radii, grid: GridSpec, eps_in, eps_out, swin, irad, kappa2_phys, order, offsets,
                  periodic=True):
    """面介电 eps_x/y/z、κ̄² 与离子可及度。周期：面数组形状 = 节点形状；Neumann：形状同 Dirichlet（n−1）。"""
    dt = coords.dtype
    h = grid.h
    origin = jnp.asarray(grid.origin, dt)
    shape = tuple(grid.shape)
    cell = jnp.rint((coords - origin) / h).astype(jnp.int32)
    cand = cell[:, None, :] + offsets[None, :, :]
    nodes = origin + cand.astype(dt) * h                       # 未取模：最近镜像距离
    has_volume = (radii > VPMGSMALL)[:, None]

    def build(d2, rad, fshape):
        s, zero = _char_stable(d2, rad, swin, order)
        fs = jnp.asarray(fshape)
        if periodic:
            c = jnp.mod(cand, fs)
            live = jnp.broadcast_to(has_volume, cand.shape[:2])
        else:
            c = cand
            live = has_volume & jnp.all((cand >= 0) & (cand < fs), axis=-1)
        return _product_map(fshape, c, s, zero, live, dt)

    access = build(((coords[:, None, :] - nodes) ** 2).sum(-1), radii + irad, shape)
    out = {}
    for axis, key in enumerate(("s_x", "s_y", "s_z")):
        shift = jnp.zeros(3, dt).at[axis].set(0.5 * h)
        fshape = shape if periodic else tuple(m - 1 if a == axis else m for a, m in enumerate(shape))
        out[key] = build(((coords[:, None, :] - (nodes + shift)) ** 2).sum(-1), radii, fshape)
    de = eps_out - eps_in
    return {"eps_x": de * out["s_x"] + eps_in, "eps_y": de * out["s_y"] + eps_in, "eps_z": de * out["s_z"] + eps_in,
            "kbar2": (eps_out * kappa2_phys) * access, "access": access}


def control_volume_weights(shape):
    """节点式 Neumann 的控制体积权重：内点 1，面 ½，棱 ¼，角 ⅛（边界节点只有半个控制体积；
    与 ``apply_periodic(periodic=False)`` 在边界节点只有一侧通量一致，二阶精度，见 tests/test_v3_neumann.py）。"""
    w = np.ones(tuple(shape))
    for ax in range(3):
        for end in (0, -1):
            sl = [slice(None)] * 3
            sl[ax] = end
            w[tuple(sl)] *= 0.5
    return jnp.asarray(w)



def face_area_weights(shape):
    """节点式 Neumann 的面面积权重：轴 a 方向的面，在其余每个轴上落在边界平面时面积减半（棱上 ¼）。
    与 control_volume_weights 一起使 W⁻¹A 等于偶延拓的周期算符（二阶精度、FFT 预条件精确；2026-12-16 任务 11
    第一版漏了面积权重，制造解观测阶只有 1.0，experiments/2026-12-16_phase1/t11.log）。返回 (w_x, w_y, w_z)。"""
    n = tuple(shape)
    end = [np.where((np.arange(m) == 0) | (np.arange(m) == m - 1), 0.5, 1.0) for m in n]
    out = []
    for a in range(3):
        fshape = [m - 1 if b == a else m for b, m in enumerate(n)]
        w = np.ones(fshape)
        for b in range(3):
            if b == a:
                continue
            sh = [1, 1, 1]
            sh[b] = n[b]
            w = w * end[b].reshape(sh)
        out.append(jnp.asarray(w))
    return tuple(out)


# ---- 算符 -------------------------------------------------------------------------------------
def _face_diff(u, axis, periodic):
    if periodic:
        return jnp.roll(u, -1, axis=axis) - u                  # 面 i：u_{(i+1) mod n} − u_i
    n = u.shape[axis]
    return jax.lax.slice_in_dim(u, 1, n, axis=axis) - jax.lax.slice_in_dim(u, 0, n - 1, axis=axis)


def _div_flux(u, e, axis, h, periodic):
    flux = e * _face_diff(u, axis, periodic)
    if periodic:
        return (flux - jnp.roll(flux, 1, axis=axis)) / (h * h)
    lo = [(0, 0)] * u.ndim
    lo[axis] = (1, 0)
    hi = [(0, 0)] * u.ndim
    hi[axis] = (0, 1)
    return (jnp.pad(flux, hi) - jnp.pad(flux, lo)) / (h * h)   # 盒外通量为 0


def apply_periodic(u, eps_x, eps_y, eps_z, kbar2, h, periodic=True):
    """A u = −∇·(ε∇u) + κ̄² u（7 点、对称）；periodic=False 为零通量 Neumann。"""
    out = kbar2 * u
    for ax, e in enumerate((eps_x, eps_y, eps_z)):
        out = out - _div_flux(u, e, ax, h, periodic)
    return out


def fft_preconditioner(eps_mean, kbar2_mean, shape, h, periodic=True):
    """常系数 ε̄、κ̄²̄ 的 A 的 FFT 逆（零模在无盐时置 0）。周期：直接周期 FFT 逆。
    Neumann（节点式、边界半控制体积 W）：W⁻¹A = R·L_per·E，L_per 为偶延拓到 2(n−1) 的周期算符，所以
    A⁻¹r = R·L_per⁻¹·E(W⁻¹r)——先除以控制体积权重再镜像延拓，得到常系数算符的精确逆（对称正定）。
    第一版漏了 W⁻¹，预条件不对称，带盐 Neumann 跑满迭代不收敛（2026-12-16，experiments/2026-12-16_phase1/t11.log）。"""
    ext = tuple(shape) if periodic else tuple(2 * (m - 1) for m in shape)
    lam = jnp.zeros((ext[0], ext[1], ext[2] // 2 + 1)) + kbar2_mean
    for ax in range(3):
        m = ext[ax]
        k = np.arange(m // 2 + 1 if ax == 2 else m)
        e = (2.0 - 2.0 * np.cos(2.0 * np.pi * k / m)) / (h * h)
        sh = [1, 1, 1]
        sh[ax] = e.size
        lam = lam + eps_mean * jnp.asarray(e).reshape(sh)
    inv = jnp.where(lam > 0, 1.0 / jnp.where(lam > 0, lam, 1.0), 0.0)

    def pre(r):
        if periodic:          # 输出转回输入 dtype：inv 为 fp64 时 fp32 输入会被提升（第二阶段 T0.2）
            return jnp.fft.irfftn(jnp.fft.rfftn(r) * inv, s=r.shape).astype(r.dtype)
        rr = r / control_volume_weights(r.shape).astype(r.dtype)
        for ax in range(3):
            n = r.shape[ax]
            mirror = jax.lax.rev(jax.lax.slice_in_dim(rr, 1, n - 1, axis=ax), (ax,))
            rr = jnp.concatenate([rr, mirror], axis=ax)
        z = jnp.fft.irfftn(jnp.fft.rfftn(rr) * inv, s=rr.shape)
        return z[: r.shape[0], : r.shape[1], : r.shape[2]].astype(r.dtype)
    return pre


def projected_pcg(matvec, b, x0, precond, tol, max_iter, project):
    """PCG（对称正定，或投影到 project 的值域后正定）。返回 (x, iters, relres, status)；
    pᵀAp ≤ 0 → BREAKDOWN，残差非有限 → NONFINITE，用满迭代 → MAX_ITER。"""
    b = project(b)
    bn = jnp.maximum(jnp.linalg.norm(b), jnp.finfo(b.dtype).tiny)
    x = project(x0)
    r = b - project(matvec(x))
    z = project(precond(r))
    p = z
    rz = jnp.vdot(r, z)
    st0 = jnp.where(jnp.linalg.norm(r) / bn <= tol, CONVERGED, -1).astype(jnp.int32)

    def cond(s):
        return (s[4] < max_iter) & (s[5] == -1)

    def body(s):
        x, r, p, rz, it, _ = s
        ap = project(matvec(p))
        pap = jnp.vdot(p, ap)
        broke = ~(pap > 0)
        alpha = rz / jnp.where(broke, 1.0, pap)
        x = x + alpha * p
        r = r - alpha * ap
        rel = jnp.linalg.norm(r) / bn
        z = project(precond(r))
        rz_new = jnp.vdot(r, z)
        p = z + (rz_new / jnp.where(rz == 0, 1.0, rz)) * p
        st = jnp.where(broke, BREAKDOWN, jnp.where(~jnp.isfinite(rel), NONFINITE,
                                                   jnp.where(rel <= tol, CONVERGED, -1))).astype(jnp.int32)
        return x, r, p, rz_new, it + 1, st

    x, r, p, rz, it, st = jax.lax.while_loop(cond, body, (x, r, p, rz, jnp.int32(0), st0))
    st = jnp.where(st == -1, MAX_ITER, st).astype(jnp.int32)
    return x, it, jnp.linalg.norm(r) / bn, st


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PeriodicOperator:
    """无壳层线性算符（与 DirichletOperator 同一契约：apply_full、matvec、diagonal）。"""
    eps_x: jnp.ndarray
    eps_y: jnp.ndarray
    eps_z: jnp.ndarray
    kbar2: jnp.ndarray
    h: float = field(metadata=dict(static=True))
    periodic: bool = field(default=True, metadata=dict(static=True))

    def apply_full(self, u):
        return apply_periodic(u, self.eps_x, self.eps_y, self.eps_z, self.kbar2, self.h, self.periodic)

    def matvec(self, v):
        return self.apply_full(v)

    def rmatvec(self, v):
        return self.apply_full(v)

    def diagonal(self):
        """Jacobi 对角（pcg_solve 的接口需要；有 FFT 预条件时不用）。"""
        d = self.kbar2 + 0.0
        for ax, e in enumerate((self.eps_x, self.eps_y, self.eps_z)):
            if self.periodic:
                d = d + (e + jnp.roll(e, 1, axis=ax)) / (self.h * self.h)
            else:
                lo = [(0, 0)] * 3
                lo[ax] = (1, 0)
                hi = [(0, 0)] * 3
                hi[ax] = (0, 1)
                d = d + (jnp.pad(e, lo) + jnp.pad(e, hi)) / (self.h * self.h)
        return d


# ---- Lowered 对应物 ------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class PeriodicLowered:
    model: PBModel
    grid: GridSpec
    offsets: jnp.ndarray
    kappa2_phys: float
    ion_q: tuple
    ion_s: tuple
    t_scale: object = 1.0
    kind: str = "periodic"           # "periodic" | "neumann"

    @property
    def periodic(self) -> bool:
        return self.kind == "periodic"

    @property
    def mask(self):
        return jnp.ones(self.grid.shape, bool)

    @property
    def singular(self) -> bool:
        return self.model.electrolyte is None          # 无盐：常数零空间

    def _project(self, v):
        return v - jnp.mean(v) if self.singular else v

    def project_rhs(self, v):
        """伴随 / 切线右端投影到 K 的值域（无盐奇异时去均值；审查 I4，2026-12-16）。"""
        return self._project(v)

    def fields(self, coords, q, radii) -> PBProblem:
        m = self.model
        order = int(m.chgm[-1])
        rho = (periodic_density(coords, q, self.grid, order) if self.periodic
               else assign_density_bspline_vectorized(coords, q, self.grid, order))
        b = source_term(rho, self.grid) / self.t_scale
        if self.singular and m.effective_background == "uniform":
            # 均匀中和背景 ρ − Q/V（Ewald 约定）。Neumann 为节点式有限体积，体积按控制体积权重 w 计：
            # b ← b − Σwb/Σw，加权后 Σ w·b = 0（第二阶段 T0.5）。只作用于无盐（奇异）态；有盐态由离子中和。
            w = (jnp.ones_like(b) if self.periodic else control_volume_weights(self.grid.shape).astype(b.dtype))
            b = b - jnp.sum(w * b) / jnp.sum(w)
        maps = periodic_maps(coords, radii, self.grid, m.eps_in, m.eps_out, m.swin, m.ion_radius,
                             self.kappa2_phys, int(m.srfm[-1]), self.offsets, periodic=self.periodic)
        ex, ey, ez, kbar2 = maps["eps_x"], maps["eps_y"], maps["eps_z"], maps["kbar2"]
        if not self.periodic:                            # Neumann：边界节点半控制体积、边界平面上的面半面积
            w = control_volume_weights(self.grid.shape).astype(b.dtype)
            wx, wy, wz = (a.astype(b.dtype) for a in face_area_weights(self.grid.shape))
            b, kbar2, ex, ey, ez = b * w, kbar2 * w, ex * wx, ey * wy, ez * wz
        return PBProblem(b, ex, ey, ez, kbar2, jnp.zeros_like(b))

    def _ion(self, f: PBProblem):
        if self.model.nonlinear:
            return IonicNonlinear(f.kbar2, self.ion_q, self.ion_s)
        return IonicLinear(f.kbar2)

    def linearize(self, v, f: PBProblem) -> PeriodicOperator:
        """K = −∇·ε∇ + κ̄² f′(u)（线性 PB 时 f′ ≡ 1，与 v 无关）。"""
        k_eff = self._ion(f).curvature(v) + jnp.zeros_like(f.b) if self.model.nonlinear else f.kbar2
        return PeriodicOperator(f.eps_x, f.eps_y, f.eps_z, k_eff, float(self.grid.h), self.periodic)

    def make_preconditioner(self, op, cfg: SolveConfig):
        eps_mean = jnp.mean(jnp.concatenate([op.eps_x.ravel(), op.eps_y.ravel(), op.eps_z.ravel()]))
        return fft_preconditioner(jax.lax.stop_gradient(eps_mean), jax.lax.stop_gradient(jnp.mean(op.kbar2)),
                                  self.grid.shape, self.grid.h, periodic=self.periodic)

    def residual(self, v, f: PBProblem):
        """−∇·ε∇u + κ̄² f(u) − b（全部节点）；∂J/∂v = −c·residual（同 Lowered.residual 的约定）。"""
        zero = jnp.zeros_like(f.b)
        diel = apply_periodic(v, f.eps_x, f.eps_y, f.eps_z, zero, self.grid.h, self.periodic)
        return diel + self._ion(f).residual(v, self.mask, self.grid.h) - self._project(f.b)

    def _incompatible(self, f: PBProblem):
        if not self.singular:
            return jnp.asarray(False)
        # 相对阈值：fp64 1e-10（实测中性偏差 6.5e-17）；fp32 6.4e-7 = 实测中性最大偏差 6.4e-8 × 10
        # （181 CPU，16³–129³ 网格、20–500 原子随机中性体系，偏差不随网格增大；experiments/2026-12-16_phase2/probe_fp32*.py）
        tol = 1e-10 if f.b.dtype == jnp.float64 else 6.4e-7
        return jnp.abs(jnp.sum(f.b)) > tol * jnp.maximum(jnp.sum(jnp.abs(f.b)), jnp.finfo(f.b.dtype).tiny)

    def solve(self, f: PBProblem, cfg: SolveConfig) -> SolveResult:
        if self.model.nonlinear:
            return self._solve_newton(f, cfg)
        op = self.linearize(None, f)
        pre = self.make_preconditioner(op, cfg)
        u, it, rr, st = projected_pcg(op.apply_full, f.b, jnp.zeros_like(f.b), pre, cfg.tol, cfg.max_iter,
                                      self._project)
        st = jnp.where(self._incompatible(f), CONSTRAINT_FAILURE, st).astype(jnp.int32)
        zero = jnp.zeros((), rr.dtype)
        return SolveResult(u, st, it, jnp.asarray(0, jnp.int32), rr, zero, st == CONVERGED)

    def _solve_newton(self, f: PBProblem, cfg: SolveConfig) -> SolveResult:
        """NPB 阻尼 Newton（同 2.0 ``npbe_newton_ions`` 的结构：先试全步，残差范数减半即接受；否则对凸泛函走
        能量 Armijo 回溯）。内层：周期 / Neumann 算符 + FFT 预条件的 PCG（有盐，非奇异，不投影）。"""
        h = self.grid.h
        mask = self.mask
        bnorm = jnp.linalg.norm(f.b)
        nrm = jnp.linalg.norm
        ion = self._ion(f)

        def resid(u):
            return self.residual(u, f)

        def energy(u):      # −S（凸，最小化）；与 self.energy 只差度量常数与符号
            zero = jnp.zeros_like(u)
            au = apply_periodic(u, f.eps_x, f.eps_y, f.eps_z, zero, h, self.periodic)
            return 0.5 * jnp.sum(u * au) - ion.energy(u, mask, h) - jnp.sum(f.b * u)

        def cond(st):
            _, _, fn, it, moved = st
            return (fn > cfg.tol * bnorm) & (it < cfg.newton_max_iter) & moved

        def body(st):
            u, r, fn, it, _ = st
            op = self.linearize(u, f)
            pre = self.make_preconditioner(op, cfg)
            d, _, _, _ = projected_pcg(op.apply_full, -r, jnp.zeros_like(u), pre, cfg.newton_inner_tol, cfg.max_iter,
                                       lambda x: x)
            e0 = energy(u)
            slope = jnp.sum(r * d)

            def ls_cond(s_):
                a, enew, j = s_
                return (~jnp.isfinite(enew) | (enew > e0 + 1e-4 * a * slope)) & (j < 30)

            def ls_body(s_):
                a, _, j = s_
                a = a * 0.5
                return a, energy(u + a * d), j + 1

            r_full = resid(u + d)
            full_ok = jnp.isfinite(nrm(r_full)) & (nrm(r_full) <= 0.5 * fn)
            a, enew, _ = jax.lax.cond(
                full_ok, lambda: (jnp.asarray(1.0, u.dtype), e0, 0),
                lambda: jax.lax.while_loop(ls_cond, ls_body, (jnp.asarray(1.0, u.dtype), energy(u + d), 0)))
            good = full_ok | ((slope < 0) & jnp.isfinite(enew) & (enew <= e0 + 1e-4 * a * slope))
            a = jnp.where(good, a, 0.0)
            u_new = u + a * d
            r_new = jnp.where(full_ok, r_full, resid(u_new))
            return u_new, r_new, nrm(r_new), it + 1, good

        u0 = jnp.zeros_like(f.b)
        r0 = resid(u0)
        u, _, fn, it, _ = jax.lax.while_loop(cond, body, (u0, r0, nrm(r0), jnp.asarray(0, jnp.int32),
                                                         jnp.asarray(True)))
        rr = fn / jnp.maximum(bnorm, jnp.finfo(bnorm.dtype).tiny)
        st = newton_status(fn <= cfg.tol * bnorm, it, rr, cfg.newton_max_iter)
        qmax = max(abs(q) for q in self.ion_q)
        quq = jnp.max(jnp.where(f.kbar2 > 0, qmax * jnp.abs(u), 0.0))
        return SolveResult(u, st, jnp.asarray(0, jnp.int32), it, rr, quq, st == CONVERGED)

    def diagnostics(self, f: PBProblem, u) -> SolveDiagnostics:
        """相容条件偏离 |Σb|/Σ|b| 与规范偏离 |mean u|/max|u|（只对无盐奇异问题有意义，其余为 0）。"""
        tiny = jnp.finfo(f.b.dtype).tiny
        if not self.singular:
            z = jnp.zeros((), f.b.dtype)
            return SolveDiagnostics(z, z)
        cv = jnp.abs(jnp.sum(f.b)) / jnp.maximum(jnp.sum(jnp.abs(f.b)), tiny)
        ge = jnp.abs(jnp.mean(u)) / jnp.maximum(jnp.max(jnp.abs(u)), tiny)
        return SolveDiagnostics(cv, ge)

    def energy(self, v, f: PBProblem):
        """J* = c·t²·[Σ b u − ½ Σ_faces ε Δu²/h² + 离子项]（全部节点；kT₂₉₈ 单位，同 Lowered.energy）。
        离子项：线性 −½ Σ κ̄² u²；非线性 −Σ κ̄² G(u)（``functional/terms.py``）。"""
        u = v
        h = self.grid.h
        fe = 0.0
        for ax, e in enumerate((f.eps_x, f.eps_y, f.eps_z)):
            du = _face_diff(u, ax, self.periodic)
            fe = fe + jnp.sum(e * du * du)
        s = jnp.sum(f.b * u) - 0.5 * fe / (h * h) + self._ion(f).energy(u, self.mask, h)
        return metric_constant(h) * self.t_scale ** 2 * s

    def exterior_energy(self, coords, q, radii):
        return jnp.zeros((), coords.dtype)

    def with_params(self, *args, **kwargs):
        """同 ``Lowered.with_params``（只用 model、ion_q、ion_s 与 dataclasses.replace，两类共用同一实现）。"""
        from .lower import Lowered
        return Lowered.with_params(self, *args, **kwargs)

    def boundary_values(self, *args, **kwargs):
        raise NotImplementedError("periodic / neumann 边界没有壳层，没有边界值")
