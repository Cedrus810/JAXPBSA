"""PB / PBSA 集体变量接入 OpenMM（第二阶段 2.7，2026-12-16）。

CV s(x)：选中原子（atom_indices）平移到 Engine 网格中心（recenter，网格随分子走，s 对整体平移不变）后的
两态反应场能 U = ΔJ* − ΔW_out（quantity="energy"）或 U + γA_smooth + β（"pbsa"），kJ/mol；
力为包络力（两态解 stop_gradient，对 ΔJ* − ΔW_out 求导），同 experiments/2026-12-15_pbcv_speed/molink_pbsa.py。

后端：
- python：``openmm.PythonForce``（每步回调；失败按 ``jaxpbsa.md.GuardedEvaluator`` 的 policy 处理）；
  给 ``expression`` 时包进 ``CustomCVForce``（CV 名为 s）。回调对象可 pickle（CustomCVForce 建内层 Context 时会序列化），
  实体放在模块级登记表里，所以只在同一进程内有效。
- molink：``Engine.export_for_molink`` 写配置，``jaxpbsa.md.molink_adapter:load`` 供
  ``python -m molink.jaxmlp.export --model jaxpbsa.md.molink_adapter:load`` 使用；``.pjrt`` 需在目标 GPU 机器上 jaxc 编译。
  molink 不是核心依赖（用户 2026-12-16 采纳："作为可选后端，不增加核心安装依赖"）。
  已知 molink 问题：基本形式 G ≥ 2 时 donate 下标错（molink/jaxmlp/export.py:284），所以只用一个全局参数 lam。
"""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import KT_TO_KCAL
from ..engine.units import KCAL_TO_KJ

_REG = {}
_KEYS = itertools.count()


def make_cv(eng, system, atom_indices, quantity: str = "energy", recenter: bool = True, sa_w_nm: float = 0.01,
            gamma_kj_mol_nm2: float | None = None, beta_kj_mol: float | None = None, n_points: int = 960,
            probe_nm: float | None = None):
    """返回 (s_fn, vg)：s_fn(pos_nm [N_total,3]) -> (s kJ/mol, ok)；vg = jit(value_and_grad)，vg(pos) -> (s, ∂s/∂pos, ok)。"""
    if quantity not in ("energy", "pbsa"):
        raise ValueError(f"quantity 必须是 energy 或 pbsa，得到 {quantity!r}")
    from ..constants import NM_TO_ANGSTROM, PROBE_RADIUS
    from ..sa import BETA_INP1, GAMMA_INP1
    from ..sa.smooth import smooth_sasa
    idx = np.asarray(atom_indices, np.int64)
    dt = eng.dtype
    q = jnp.asarray(system.charges, dt)
    r = jnp.asarray(system.radii, dt) * NM_TO_ANGSTROM
    if q.shape[0] != idx.size:
        raise ValueError(f"system 原子数 {q.shape[0]} 与 atom_indices {idx.size} 不一致")
    Ls, Lr, cfg = eng._ls, eng._lr, eng.solver
    g = eng.grid
    cen = jnp.asarray((np.asarray(g.origin_nm) + 0.5 * (np.asarray(g.shape) - 1) * g.spacing_nm) * NM_TO_ANGSTROM, dt)
    to_kj = KT_TO_KCAL * KCAL_TO_KJ
    gam = (GAMMA_INP1 * KCAL_TO_KJ if gamma_kj_mol_nm2 is None else float(gamma_kj_mol_nm2) / NM_TO_ANGSTROM ** 2)
    bet = BETA_INP1 * KCAL_TO_KJ if beta_kj_mol is None else float(beta_kj_mol)          # gam: kJ/mol/Å²
    probe = PROBE_RADIUS if probe_nm is None else float(probe_nm) * NM_TO_ANGSTROM
    w = float(sa_w_nm) * NM_TO_ANGSTROM

    def s_fn(pos_nm):
        x = jnp.asarray(pos_nm, dt)[idx] * NM_TO_ANGSTROM
        placed = x - jnp.mean(x, axis=0) + cen if recenter else x
        fs, fr = Ls.fields(placed, q, r), Lr.fields(placed, q, r)
        rs = Ls.solve(jax.lax.stop_gradient(fs), cfg)
        rr = Lr.solve(jax.lax.stop_gradient(fr), cfg)
        us, ur = jax.lax.stop_gradient(rs.u), jax.lax.stop_gradient(rr.u)
        dj = Ls.energy(us, fs) - Lr.energy(ur, fr)
        dw = Ls.exterior_energy(placed, q, r) - Lr.exterior_energy(placed, q, r)
        e = (dj - dw) * to_kj
        if quantity == "pbsa":
            e = e + gam * smooth_sasa(x, r, probe, n_points, w) + bet
        return e, rs.grad_valid & rr.grad_valid

    vg_ = jax.jit(jax.value_and_grad(s_fn, has_aux=True))

    def vg(pos_nm):
        (e, ok), gr = vg_(jnp.asarray(pos_nm, dt))
        return e, gr, ok

    return s_fn, vg


class _Callback:
    """可 pickle 的 PythonForce 回调：只携带登记表的键。"""

    def __init__(self, key: int):
        self.key = key

    def __call__(self, state):
        return _REG[self.key](state)


def as_openmm_force(eng, system, atom_indices, *, quantity: str = "energy", expression: str | None = None,
                    global_parameters: dict | None = None, guard_policy: str = "hold", max_force=None, **cv_kw):
    import openmm as mm
    import openmm.unit as u
    from .guard import GuardedEvaluator
    _, vg = make_cv(eng, system, atom_indices, quantity, **cv_kw)

    def fn(x):
        e, gr, ok = vg(x)
        return float(e), np.asarray(gr, np.float64), {"grad_valid": bool(ok)}

    guard = GuardedEvaluator(fn, policy=guard_policy, max_force=max_force)

    def compute(state):
        pos = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        e, gr, _ = guard(pos)
        return e, -gr

    key = next(_KEYS)
    _REG[key] = compute
    GUARDS[key] = guard                    # 计数（n_calls / n_invalid / n_held）供调用方查看：GUARDS[force_key(f)]
    pyf = mm.PythonForce(_Callback(key))
    if expression is None:
        out = pyf
    else:
        out = mm.CustomCVForce(expression)
        for k, v in (global_parameters or {}).items():
            out.addGlobalParameter(k, float(v))
        out.addCollectiveVariable("s", pyf)
    _FORCE_KEY[id(out)] = key
    return out


GUARDS = {}
_FORCE_KEY = {}


def guard_of(force):
    """as_openmm_force 返回的 Force 对应的 GuardedEvaluator（同一 Python 对象）。"""
    return GUARDS[_FORCE_KEY[id(force)]]
