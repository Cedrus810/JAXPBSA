"""第二阶段 2.3：Engine.binding_energy（C/R/L 三态，grid_policy）与多放置评价（2026-12-16，
计划 docs/superpowers/plans/2026-12-16-phase2-public-interface.md）。
shared_cr 对照 experiments/2026-12-13_inverse_design/run_bd.py 的写法：C、R 在复合物网格（make_grid(complex)），
L 在自己的网格（make_grid(ligand)），参考态 coulomb，ΔU_RF = U_C − U_R − U_L。"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.autodiff.envelope import make_energy_force
from jaxpbsa.constants import COULOMB_K
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.grid import make_grid
from jaxpbsa.pb.single_state import SolveConfig

CFG = SolveConfig(tol=1e-10, max_iter=20000, use_mg=True)
_rng = np.random.default_rng(7)
C = np.concatenate([_rng.uniform(-3.0, 3.0, (6, 3)), _rng.uniform(-1.0, 1.0, (3, 3)) + np.array([4.5, 0.0, 0.0])])  # Å
Q = np.array([0.5, -0.4, 0.3, -0.6, 0.2, -0.1, 0.4, -0.3, 0.25])
RAD = _rng.uniform(1.3, 1.9, 9)
REC, LIG = np.arange(6), np.arange(6, 9)
SYS = System.create(C / 10, Q, RAD / 10)
MODEL = pb_model(1.0, salt_molar=0.15, boundary="sdh")
H, PAD = 0.5, 6.0                                           # Å（小体系；run_bd 用 0.5 / 20）


def _grid_nm(spec):
    return Grid(tuple(x / 10 for x in spec.origin), spec.shape, spec.h / 10)


GC = _grid_nm(make_grid(C[None], H, padding=PAD))
GL = _grid_nm(make_grid(C[LIG][None], H, padding=PAD))
GR = _grid_nm(make_grid(C[REC][None], H, padding=PAD))


@pytest.fixture(scope="module")
def eng():
    return Engine(MODEL, GC, float(RAD.max()) / 10, CFG)


def test_grid_around_matches_make_grid():
    g = Grid.around(C / 10, H / 10, PAD / 10)
    assert g.shape == GC.shape and np.allclose(g.origin_nm, GC.origin_nm, rtol=0, atol=1e-15) \
        and g.spacing_nm == pytest.approx(GC.spacing_nm, rel=1e-15)


def test_shared_cr_matches_run_bd(eng):
    ef_c = make_energy_force(MODEL, GC.spec(), float(RAD.max()), CFG, "coulomb")
    ef_l = make_energy_force(MODEL, GL.spec(), float(RAD.max()), CFG, "coulomb")
    j = jnp.asarray
    uc = float(ef_c(j(C), j(Q), j(RAD))["energy_kcal_mol"])
    ur = float(ef_c(j(C[REC]), j(Q[REC]), j(RAD[REC]))["energy_kcal_mol"])
    ul = float(ef_l(j(C[LIG]), j(Q[LIG]), j(RAD[LIG]))["energy_kcal_mol"])
    o = eng.binding_energy(SYS, REC, LIG, grid_policy="shared_cr", ligand_grid=GL)
    assert float(o["delta_reaction_field"]) == pytest.approx(4.184 * (uc - ur - ul), rel=1e-12)
    d = np.linalg.norm(C[LIG][:, None] - C[REC][None], axis=-1)
    ecoul = COULOMB_K / MODEL.eps_in * np.sum(Q[LIG][:, None] * Q[REC][None] / d)
    assert float(o["delta_coulomb"]) == pytest.approx(4.184 * ecoul, rel=1e-12)
    assert float(o["delta_elec"]) == pytest.approx(float(o["delta_coulomb"]) + float(o["delta_reaction_field"]), rel=1e-14)
    assert bool(o["valid"]) and o["grid_policy"] == "shared_cr"


@pytest.mark.parametrize("policy", ["shared_cr", "shared_all", "independent"])
def test_binding_gradients_match_fd(eng, policy):
    kw = {"shared_cr": {"ligand_grid": GL}, "shared_all": {}, "independent": {"ligand_grid": GL, "receptor_grid": GR}}[policy]
    o = eng.binding_energy(SYS, REC, LIG, grid_policy=policy, **kw)
    f = lambda s: float(eng.binding_energy(s, REC, LIG, grid_policy=policy, **kw)["delta_elec"])  # noqa: E731
    d = np.random.default_rng(8).normal(size=C.shape)
    d /= np.linalg.norm(d)
    st = 1e-5
    fd = (f(SYS.replace(positions=SYS.positions + st * d)) - f(SYS.replace(positions=SYS.positions - st * d))) / (2 * st)
    an = float(-jnp.sum(o["forces"] * d))
    dq = np.zeros(9)
    dq[7] = 1.0
    sq = 1e-4
    fdq = (f(SYS.replace(charges=SYS.charges + sq * dq)) - f(SYS.replace(charges=SYS.charges - sq * dq))) / (2 * sq)
    err_f, err_q = abs(fd - an) / abs(an), abs(fdq - float(o["dE_dcharges"][7])) / abs(fdq)
    print(f"{policy}: force fd {err_f:.2e}  dq fd {err_q:.2e}")
    assert err_f <= TOL_BIND_FORCE and err_q <= TOL_BIND_DQ


# 181 CPU 实测（t3_green.log，位置步长 1e-5 nm、电荷步长 1e-4 e）：力 5.1e-10 / 4.5e-8 / 2.0e-8，
# dE/dq 1.5e-9 / 3.3e-8 / 1.5e-9（shared_cr / shared_all / independent）；取最大 × 10
TOL_BIND_FORCE = 4.5e-7
TOL_BIND_DQ = 3.4e-7


def test_independent_requires_grids(eng):
    with pytest.raises(ValueError):
        eng.binding_energy(SYS, REC, LIG, grid_policy="independent", ligand_grid=GL)
    with pytest.raises(ValueError):
        eng.binding_energy(SYS, REC, LIG, grid_policy="shared_cr")
    with pytest.raises(ValueError):
        eng.binding_energy(SYS, REC, LIG, grid_policy="bogus")


def test_placement_report(eng):
    offs = np.array([[0.0, 0.0, 0.0], [0.013, 0.021, 0.034], [0.04, 0.007, 0.019]])
    rep = eng.binding_placement_report(SYS, REC, LIG, offs, grid_policy="shared_cr", ligand_grid=GL)
    base = float(eng.binding_energy(SYS, REC, LIG, grid_policy="shared_cr", ligand_grid=GL)["delta_elec"])
    assert rep["delta_elec"].shape == (3,) and float(rep["delta_elec"][0]) == pytest.approx(base, rel=1e-13)
    assert float(rep["mean"]) == pytest.approx(float(np.mean(rep["delta_elec"])), rel=1e-14)
    assert float(rep["std"]) > 0 and bool(rep["all_valid"])
