"""JAXPBSA 3.0 M05：解析对照与盒外场能修正（experiments/2026-12-05_jaxpbsa3_m05/README.md）。

依据（181 CPU fp64，盒半长 6 Å，球半径 2 Å，ε_in=1，ε_out=78.54，溶剂 sdh / 参考 coulomb）：
- U = ΔJ* − ΔW_out 与 ½ρᵀΔu（h=0.25、w=0.3）：Born 1.5e-3、Kirkwood（s=1 Å）1.1e-3、DH（0.15 M）1.5e-3（相对），
  随 h 减半而减半（O(h) 离散差，h=0.125 时 7.5e-4）。容差取 × 10。不减 ΔW_out 时差 25%（Born）。
- 尖锐界面极限：h=0.25 下 w=0.3、0.15 线性外推到 w→0 与解析值差 Born −1.15%、DH −1.15%（probe_m05.json）。
  这是平滑表面模型偏差，不是噪声，容差取实测 × 2。网格收敛后（h=0.0625）外推差 0.55%；Kirkwood 外推差 2.1%
  （对 w 非线性），不作测试。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.autodiff import make_energy_force
from jaxpbsa.constants import COULOMB_K, KT_TO_KCAL, debye_kappa2
from jaxpbsa.functional import LinearSalt, PBModel, lower
from jaxpbsa.pb.charges import interpolate_bspline
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

TOL_U_VS_HALF = 1.5e-2
TOL_SHARP_LIMIT = 2.3e-2

EO, A, LH, H = 78.54, 2.0, 6.0, 0.25
G = GridSpec((-LH,) * 3, (49, 49, 49), H)
CFG = SolveConfig(tol=1e-10, max_iter=50000)
K = float(np.sqrt(debye_kappa2(0.15, EO)))


def _kirkwood(s, nmax=80):
    return 0.5 * COULOMB_K * sum((n + 1) * (1.0 - EO) / (n + (n + 1) * EO) * s ** (2 * n) / A ** (2 * n + 1)
                                 for n in range(nmax))


CASES = {
    "born": ([[0., 0., 0.]], [1.0], [A], None, 2.0, _kirkwood(0.0)),
    "kirkwood_s1": ([[1., 0., 0.], [0., 0., 0.], [-1., 0., 0.]], [1.0, 0.0, 0.0], [0.5, A, 0.5], None, 2.0,
                    _kirkwood(1.0)),
    "debye_huckel": ([[0., 0., 0.]], [1.0], [A], LinearSalt(0.15), 0.0,
                     0.5 * COULOMB_K * (1 / (EO * A * (1 + K * A)) - 1 / A)),
}


def _energies(name, w):
    c, q, r, el, irad, ref = CASES[name]
    c, q, r = (jnp.asarray(x, jnp.float64) for x in (c, q, r))
    m = PBModel(eps_in=1.0, eps_out=EO, swin=w, electrolyte=el, ion_radius=irad, boundary="sdh")
    o = make_energy_force(m, G, float(r.max()), CFG, "coulomb")(c, q, r)
    ls, lr = lower(m, G, float(r.max())), lower(m.reference("coulomb"), G, float(r.max()))
    us = ls.solve(jax.jit(ls.fields)(c, q, r), CFG).u
    ur = lr.solve(jax.jit(lr.fields)(c, q, r), CFG).u
    half = float(0.5 * jnp.sum(q * (interpolate_bspline(us, c, G, 4) - interpolate_bspline(ur, c, G, 4)))) * KT_TO_KCAL
    return float(o["energy_kcal_mol"]), float(o["delta_J_kcal_mol"]), half, ref


@pytest.mark.parametrize("name", list(CASES))
def test_physical_energy_matches_two_point_energy(name):
    u, dj, half, _ = _energies(name, 0.3)
    assert abs(u - half) / abs(half) <= TOL_U_VS_HALF
    if name != "debye_huckel":   # 无盐时盒外场能不可忽略：不减它就差 ~25%
        assert abs(dj - half) / abs(half) > 10 * TOL_U_VS_HALF


@pytest.mark.parametrize("name", ["born", "debye_huckel"])
def test_sharp_interface_limit(name):
    u30, _, _, ref = _energies(name, 0.3)
    u15, _, _, _ = _energies(name, 0.15)
    extrap = u15 - (u30 - u15)           # 对 w 线性外推到 0
    assert abs(extrap - ref) / abs(ref) <= TOL_SHARP_LIMIT
