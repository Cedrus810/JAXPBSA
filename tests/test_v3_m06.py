"""JAXPBSA 3.0 M06 包络力（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m06.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_m06/probe_m06_stable.json（181 CPU fp64，33³ h=0.5，稳定 spl4 表面）：
- 对 2.0 伴随路径（zero/zero 线性）：能量相对差 ≤ 6.3e-10；力差 / max|F| ≤ 2.1e-6（单离子）。差值来自 2.0
  照搬 APBS 的 spl4 单项式求值噪声（可及度 ≤ 1.2e-7），不是包络与伴随的差。取 × 10。
- 中心差分（lin sdh/coulomb 与 npb zero，dipole）：R、radii 在 δ=1e-5 处 ≤ 1.6e-8 kcal/mol/Å；
  q 在 δ=1e-4 处 ≤ 5.5e-10 kcal/mol/e。取 × 10。
- 2026-12-05 能量改为 U = ΔJ* − ΔW_out 后重测（probe_m06_wout.json）：中心差分 R、radii ≤ 1.55e-8，q ≤ 5.5e-10，容差不变。
- 残差律：PCG tol 1e-4/1e-6/1e-8 下包络误差 / 伴随误差 = 1.0000/1.0001/1.0116；包络误差随 tol 单调下降。
"""
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.autodiff import make_energy, make_energy_force
from jaxpbsa.functional import Ions, LinearSalt, PBModel
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.forces import make_force_solver
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

TOL_E_VS_2_0 = 7e-9
TOL_F_VS_2_0 = 2.2e-5     # 相对 max|F|
TOL_FD_COORD = 2e-7       # kcal/mol/Å，R 与 radii
TOL_FD_Q = 6e-9           # kcal/mol/e
RATIO_ENV_ADJ = 1.12

G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
DIP = (jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.0, -0.6]),
       jnp.asarray([1.8, 1.6]))
ION = (jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
LIN0 = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="zero")


def _cfg(tol):
    return SolveConfig(tol=tol, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)


def _adjoint_2_0(sysm, tol):
    c, q, r = sysm
    p = PBParams(eps_in=2.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0,
                 gauss_selfcorr=False, tol=tol, max_iter=20000)
    return make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm="spl4", swin=0.3,
                             boundary="zero", reference_boundary="zero")(c, q, r)


@pytest.mark.parametrize("sysm", [ION, DIP], ids=["ion", "dipole"])
def test_envelope_matches_2_0_adjoint(sysm):
    c, q, r = sysm
    env = make_energy_force(LIN0, G, float(r.max()), _cfg(1e-12))(c, q, r)
    adj = _adjoint_2_0(sysm, 1e-12)
    assert bool(env["grad_valid"])
    e_rel = abs(float(env["energy_kcal_mol"]) - float(adj["energy_kcal_mol"])) / abs(float(adj["energy_kcal_mol"]))
    assert e_rel <= TOL_E_VS_2_0
    fa = np.asarray(adj["force_kcal_mol_A"])
    assert np.abs(np.asarray(env["force_kcal_mol_A"]) - fa).max() / np.abs(fa).max() <= TOL_F_VS_2_0


CASES = {"lin_sdh_coulomb": (PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh"), "coulomb"),
         "npb_zero": (PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15))), "zero")}


@pytest.mark.parametrize("case", list(CASES))
def test_envelope_matches_central_difference(case):
    m, rb = CASES[case]
    c, q, r = DIP
    out = make_energy_force(m, G, 1.8, _cfg(1e-13), rb)(c, q, r)
    energy = make_energy(m, G, 1.8, _cfg(1e-13), rb)

    def fd(which, idx, d):
        def at(s):
            cc = c.at[idx].add(s) if which == "c" else c
            qq = q.at[idx].add(s) if which == "q" else q
            rr = r.at[idx].add(s) if which == "r" else r
            return float(energy(cc, qq, rr))
        return (at(d) - at(-d)) / (2 * d)

    grad_c = -np.asarray(out["force_kcal_mol_A"])
    assert abs(fd("c", (0, 0), 1e-5) - grad_c[0, 0]) <= TOL_FD_COORD
    assert abs(fd("c", (1, 1), 1e-5) - grad_c[1, 1]) <= TOL_FD_COORD
    assert abs(fd("r", (1,), 1e-5) - float(out["dE_dradii"][1])) <= TOL_FD_COORD
    assert abs(fd("q", (0,), 1e-4) - float(out["dE_dq"][0])) <= TOL_FD_Q


def test_residual_law_matches_adjoint():
    c, q, r = DIP
    ref = np.asarray(make_energy_force(LIN0, G, 1.8, _cfg(1e-12))(c, q, r)["force_kcal_mol_A"])
    ref_adj = np.asarray(_adjoint_2_0(DIP, 1e-12)["force_kcal_mol_A"])
    errs = []
    for tol in (1e-4, 1e-6, 1e-8):
        fe = np.asarray(make_energy_force(LIN0, G, 1.8, _cfg(tol))(c, q, r)["force_kcal_mol_A"])
        fa = np.asarray(_adjoint_2_0(DIP, tol)["force_kcal_mol_A"])
        e_env, e_adj = np.abs(fe - ref).max(), np.abs(fa - ref_adj).max()
        assert e_env <= RATIO_ENV_ADJ * e_adj, (tol, e_env, e_adj)
        errs.append(e_env)
    assert errs[0] > errs[1] > errs[2]


def test_failed_solve_marks_gradient_invalid():
    c, q, r = DIP
    out = make_energy_force(LIN0, G, 1.8, SolveConfig(tol=1e-12, max_iter=2))(c, q, r)
    assert not bool(out["grad_valid"])
    assert np.all(np.isfinite(np.asarray(out["force_kcal_mol_A"])))
