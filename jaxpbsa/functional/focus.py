"""3.0 可微 focusing（两层网格）：粗层整盒 + 细层局部盒，能量对坐标光滑、经隐式微分可求任意阶导数。

计划 docs/superpowers/plans/2026-12-07-interface-curvature-focus.md（P1）。动机：S4 复合物界面方向的曲率在
均匀网格 h ≥ 0.35 Å 上受网格伪效应主导，均匀加密到 0.3 Å 即 OOM（experiments/2026-12-06_paper_s4/README.md）。

每个态（溶剂 / 参考）：
1. 粗层：``lower(model, coarse)``，全部原子，模型自带边界（sdh / coulomb …），隐式解 u_c。
2. 细层：边界 = u_c 在细层壳层节点上的三线性插值（2.0 ``pb.focus.interpolate_shell``；壳层节点在实验室系
   固定，插值权重是常数，所以边界对 x 光滑），隐式解 u_f。
3. 能量 E = ½ h_f³ Σ ρ_f,in · u_f + ½ h_c³ Σ ρ_c,out · u_c（kT）。ρ 用模型的 B 样条电荷映射（spl4），
   "in" = 电荷 stencil 完全落在细层内点的原子（按当前坐标判定，stop_gradient），其余原子的电荷进粗层。
   这与 APBS mg-auto 的按原子分区同一思路，但 APBS / 2.0 ``focus_energy_kT`` 在原子处做三线性取点，
   对坐标只有 C⁰（原子跨网格平面处二阶导有折点，experiments/2026-12-07_interface_focus/README.md P0b）；
   这里用 B 样条映射的伴随（ρᵀu），对坐标的光滑阶与电荷映射相同。
ΔE = E_s − E_r（kcal/mol）。原子跨越细盒内外分界时 ΔE 不连续，导数在那里无意义（只报告，不拦）。

与单网格 3.0 能量（U = ΔJ* − ΔW_out）的关系：同为两态反应场能，单网格时二者差 O(h)（M05：≤ 0.15%）。

细层介电表面：同 ``functional.surface.spline_maps_stable`` 的数学（七次 smoothstep、log 空间连乘），区别：
- 按原子分块累加 log 积（``jax.checkpoint`` + ``lax.scan``），0.125 Å 下每原子 stencil 约 17 万点，不分块
  会一次分配 N × 17 万 × 多个数组；求和顺序不同，结果与不分块版只差舍入；
- 不要求原子中心在网格内：细盒外的原子，球伸进盒内的部分照样计入（2.0 / APBS 的 on_mesh 规则会丢掉它们，
  细盒边界附近的介电因此不对）。
- 只用 ``fine_atoms`` 指定的原子子集（静态下标）。调用方用 ``atoms_near_box`` 选。
"""
from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import KT_TO_KCAL
from ..pb.charges import assign_density_bspline_vectorized, source_term
from ..pb.focus import interpolate_shell
from ..pb.grid import GridSpec
from ..pb.single_state import PBProblem, SolveConfig
from ..pb.surface_spline import VPMGSMALL, spline_offsets
from ..autodiff.implicit import implicit_solve
from .lower import lower
from .model import PBModel
from .surface import _char_stable


def atoms_near_box(coords, fine: GridSpec, cutoff: float) -> np.ndarray:
    """与细盒（含边界）距离 ≤ cutoff（Å）的原子下标（host 侧，静态）。cutoff 取 r_max + 离子半径 + w + 余量。"""
    c = np.asarray(coords, float)
    lo = np.asarray(fine.origin, float)
    hi = lo + (np.asarray(fine.shape) - 1) * fine.h
    d = np.maximum(np.maximum(lo - c, c - hi), 0.0)
    return np.nonzero(np.sqrt((d * d).sum(1)) <= cutoff)[0]


def _maps_blocked(coords, radii, grid: GridSpec, eps_in, eps_out, swin, irad, kappa2_phys, offsets,
                  block: int):
    """spl4 稳定表面的面介电与离子可及度，按原子分块累加（见模块说明）。"""
    dt = coords.dtype
    h = grid.h
    origin = jnp.asarray(grid.origin, dt)
    shape = tuple(grid.shape)
    n_at = coords.shape[0]
    nb = -(-n_at // block)
    pad = nb * block - n_at
    c = jnp.concatenate([coords, jnp.repeat(coords[:1], pad, axis=0)]).reshape(nb, block, 3)
    r = jnp.concatenate([radii, jnp.zeros((pad,), dt)]).reshape(nb, block)
    keys = (("access", None, irad), ("s_x", 0, 0.0), ("s_y", 1, 0.0), ("s_z", 2, 0.0))
    fshapes = {k: tuple(m - 1 if a == ax else m for a, m in enumerate(shape)) if ax is not None else shape
               for k, ax, _ in keys}

    @jax.checkpoint
    def one(cb, rb):
        out = []
        cell = jnp.rint((cb - origin) / h).astype(jnp.int32)
        cand = cell[:, None, :] + offsets[None, :, :]
        nodes = origin + cand.astype(dt) * h
        has = (rb > VPMGSMALL)[:, None]
        for key, ax, add in keys:
            pts = nodes if ax is None else nodes + jnp.zeros(3, dt).at[ax].set(0.5 * h)
            d2 = ((cb[:, None, :] - pts) ** 2).sum(-1)
            s, zero = _char_stable(d2, rb + add, swin, 4)
            fs = jnp.asarray(fshapes[key])
            live = has & jnp.all((cand >= 0) & (cand < fs), axis=-1)
            pos = live & ~zero
            lg = jnp.where(pos, jnp.log(jnp.where(pos & (s > 0), s, 1.0)), 0.0)
            nz = jnp.where(live & zero, 1.0, 0.0).astype(dt)
            idx = jnp.clip(cand, 0, fs - 1)
            at = (idx[..., 0], idx[..., 1], idx[..., 2])
            out.append(jnp.zeros(fshapes[key], dt).at[at].add(lg))
            out.append(jnp.zeros(fshapes[key], dt).at[at].add(nz))
        return tuple(out)

    def step(acc, x):
        return tuple(a + b for a, b in zip(acc, one(*x))), None

    init = tuple(jnp.zeros(fshapes[k], dt) for k, _, _ in keys for _ in (0, 1))
    acc, _ = jax.lax.scan(step, init, (c, r))
    prod = {k: jnp.where(acc[2 * i + 1] > 0, 0.0, jnp.exp(acc[2 * i])) for i, (k, _, _) in enumerate(keys)}
    de = eps_out - eps_in
    return {"eps_x": de * prod["s_x"] + eps_in, "eps_y": de * prod["s_y"] + eps_in,
            "eps_z": de * prod["s_z"] + eps_in, "kbar2": (eps_out * kappa2_phys) * prod["access"]}


def _inside(coords, grid: GridSpec):
    """电荷 B 样条（spl4：floor−2 … floor+3）完全落在内点（1 … n−2）的原子。"""
    frac = (coords - jnp.asarray(grid.origin, coords.dtype)) / grid.h
    n = jnp.asarray(grid.shape)
    return jax.lax.stop_gradient(jnp.all((frac >= 3.0) & (frac < (n - 5).astype(coords.dtype)), axis=1))


def make_focus_energy(model: PBModel, coarse: GridSpec, fine: GridSpec, r_max: float, cfg: SolveConfig,
                      fine_atoms, reference_boundary: str = "coulomb", block: int = 32,
                      tangent_tol: float | None = None, with_info: bool = False):
    """返回 ``energy(coords Å, q, radii Å) -> ΔE kcal/mol``（未 jit；可 jax.grad / jvp 任意阶）。

    ``fine_atoms``：参与细层表面构图的原子下标（静态，``atoms_near_box``）；细层电荷只来自其中 "in" 的原子，
    所以 "in" 原子必须都在 ``fine_atoms`` 里（调用方保证：cutoff ≥ 0）。
    ``with_info=True`` 时返回 (ΔE, info)：各层求解状态、残差、迭代数与 "in" 原子数。
    """
    if model.temperature_K != 298.15:
        raise ValueError("focusing 的能量写法尚未贯通温度（2026-12-16 第一阶段任务 7 只贯通 Lowered）")
    if model.chgm != "spl4" or model.srfm != "spl4" or model.nonlinear:
        raise ValueError("focusing 目前只实现线性 PB、spl4 电荷 + spl4 表面")
    if reference_boundary not in ("zero", "coulomb"):
        raise ValueError(f'reference_boundary 必须是 "zero" 或 "coulomb"，得到 {reference_boundary!r}')
    idx = np.asarray(fine_atoms, dtype=np.int64)
    states = []
    for m in (model, model.reference(reference_boundary)):
        Lc = lower(m, coarse, r_max)
        Lf = lower(replace(m, boundary="zero"), fine, r_max)
        states.append((m, Lc, Lf))
    offs = spline_offsets(float(r_max), model.swin, model.ion_radius, fine.h)
    k2 = model.kappa2_phys()

    def state_energy(m, Lc, Lf, coords, q, radii, inside):
        dt = coords.dtype
        q_out = jnp.where(inside, 0.0, q)
        fc = Lc.fields(coords, q, radii)
        rc = implicit_solve(Lc, fc, cfg, tangent_tol)
        cf, qf, rf = coords[idx], jnp.where(inside[idx], q[idx], 0.0), radii[idx]
        rho_f = assign_density_bspline_vectorized(cf, qf, fine, 4)
        if m.eps_in == m.eps_out and m.electrolyte is None:   # 参考态：均匀介电，不构表面
            one = jnp.ones((), dt) * m.eps_in
            ex = jnp.broadcast_to(one, (fine.shape[0] - 1, fine.shape[1], fine.shape[2]))
            ey = jnp.broadcast_to(one, (fine.shape[0], fine.shape[1] - 1, fine.shape[2]))
            ez = jnp.broadcast_to(one, (fine.shape[0], fine.shape[1], fine.shape[2] - 1))
            kb = jnp.zeros(fine.shape, dt)
        else:
            mp = _maps_blocked(cf, rf, fine, m.eps_in, m.eps_out, m.swin, m.ion_radius, k2, offs, block)
            ex, ey, ez, kb = mp["eps_x"], mp["eps_y"], mp["eps_z"], mp["kbar2"]
        ff = PBProblem(source_term(rho_f, fine), ex, ey, ez, kb, interpolate_shell(rc.u, coarse, fine))
        rf_ = implicit_solve(Lf, ff, cfg, tangent_tol)
        rho_c = assign_density_bspline_vectorized(coords, q_out, coarse, 4)
        e = 0.5 * fine.h ** 3 * jnp.sum(rho_f * rf_.u) + 0.5 * coarse.h ** 3 * jnp.sum(rho_c * rc.u)
        return e, (rc, rf_)

    def energy(coords, q, radii):
        inside = _inside(coords, fine)
        es, (rcs, rfs) = state_energy(*states[0], coords, q, radii, inside)
        er, (rcr, rfr) = state_energy(*states[1], coords, q, radii, inside)
        de = (es - er) * KT_TO_KCAL
        if not with_info:
            return de
        info = {"n_inside": jnp.sum(inside), "n_fine_atoms": len(idx)}
        for name, r in (("coarse_solvent", rcs), ("fine_solvent", rfs), ("coarse_ref", rcr), ("fine_ref", rfr)):
            info[name] = {"status": r.status, "relres": r.relative_residual, "iters": r.iterations}
        return de, info

    return energy


def make_single_grid_energy(model: PBModel, grid: GridSpec, r_max: float, cfg: SolveConfig,
                            reference_boundary: str = "coulomb", tangent_tol: float | None = None,
                            with_info: bool = False):
    """与 ``make_focus_energy`` 同一能量定义（每态 ½h³Σρu，spl4 B 样条映射，经隐式微分）的单网格版：每态只解一次。

    作为 focusing 的成本基线（耗时、显存、OOM）。值与 ``make_focus_energy(model, grid, grid, …)`` 相同
    （``tests/test_v3_focus.py``）；后者每态要解两次（粗层 + 与之重合的细层）。
    ``with_info=True`` 时 info 的键与 ``make_focus_energy`` 同形（``coarse_*``；``n_inside`` = 全部原子数）。
    """
    if model.temperature_K != 298.15:
        raise ValueError("focusing 的能量写法尚未贯通温度（2026-12-16 第一阶段任务 7 只贯通 Lowered）")
    if model.chgm != "spl4" or model.srfm != "spl4" or model.nonlinear:
        raise ValueError("目前只实现线性 PB、spl4 电荷 + spl4 表面")
    states = [(m, lower(m, grid, r_max)) for m in (model, model.reference(reference_boundary))]

    def energy(coords, q, radii):
        es, info = [], {}
        for name, (m, L) in zip(("solvent", "ref"), states):
            f = L.fields(coords, q, radii)
            r = implicit_solve(L, f, cfg, tangent_tol)
            rho = assign_density_bspline_vectorized(coords, q, grid, 4)
            es.append(0.5 * grid.h ** 3 * jnp.sum(rho * r.u))
            info[f"coarse_{name}"] = {"status": r.status, "relres": r.relative_residual, "iters": r.iterations}
        de = (es[0] - es[1]) * KT_TO_KCAL
        if not with_info:
            return de
        info["n_inside"] = jnp.asarray(coords.shape[0])
        info["n_fine_atoms"] = 0
        return de, info

    return energy


def directional_derivatives(energy, coords, q, radii, direction):
    """沿 ``direction``（与 coords 同形，坐标单位）的 E、dE/ds、d²E/ds²：前向套前向（jvp of jvp），
    每层各多一次切线求解，不构造 Hessian。"""
    def f(s):
        return energy(coords + s * direction, q, radii)

    def df(s):
        return jax.jvp(f, (s,), (jnp.ones_like(s),))

    s0 = jnp.zeros((), coords.dtype)
    (e, d1), (_, d2) = jax.jvp(df, (s0,), (jnp.ones_like(s0),))
    return e, d1, d2
