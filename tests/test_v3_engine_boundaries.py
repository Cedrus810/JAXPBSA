"""第一阶段收尾：公开接口 pb_model / Engine 走周期、Neumann 与温度（2026-12-16）。
Engine（nm、kJ/mol）与内部函数（Å、kcal/mol）的单位换算应逐位一致（同 tests/test_v3_m09.py 的写法）。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.autodiff import make_energy_force
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

CFG = SolveConfig(tol=1e-12, max_iter=5000)
GRID = Grid((0.0, 0.0, 0.0), (32, 32, 32), 0.05)          # 周期 L = 1.6 nm
POS = np.array([[0.61, 0.803, 0.79], [0.99, 0.795, 0.81]])
SYS = System.create(POS, np.array([1.0, -1.0]), np.array([0.18, 0.16]))


def test_pb_model_passes_temperature_and_background():
    m = pb_model(2.0, salt_molar=0.15, boundary="periodic", background="none", temperature_K=310.0)
    assert m.temperature_K == 310.0 and m.background == "none" and m.boundary == "periodic"
    d = pb_model(2.0, salt_molar=0.15)
    assert d.temperature_K == 298.15 and d.background == "auto"          # 第二阶段 T0.5：默认 auto


def test_engine_periodic_matches_internal_and_reports_capability():
    m = pb_model(2.0, salt_molar=0.15, boundary="periodic")
    eng = Engine(m, GRID, 0.18, CFG)
    assert eng.reference_boundary == "periodic" and eng.capabilities()["periodic"]
    o = eng.energy_and_forces(SYS)
    assert bool(o["grad_valid"])
    ref = make_energy_force(m, GRID.spec(), 1.8, CFG, "periodic")(jnp.asarray(POS * 10), jnp.asarray([1.0, -1.0]),
                                                                  jnp.asarray(np.array([0.18, 0.16]) * 10))
    assert float(o["energy"]) == 4.184 * float(ref["energy_kcal_mol"])
    assert np.array_equal(np.asarray(o["forces"]), 41.84 * np.asarray(ref["force_kcal_mol_A"]))


def test_observable_grad_flags_nonfinite_input():
    # 审查 I3：非有限坐标在电荷映射中变成有限垃圾值，必须由输入检查拦下
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05), 0.18,
                 SolveConfig(tol=1e-10, max_iter=2000, use_mg=True))
    bad = System.create(np.array([[np.nan, 0.0, 0.0], [0.2, -0.011, 0.005]]), np.array([1.0, -0.6]), np.array([0.18, 0.16]))
    rep = eng.observable_grad(bad, lambda u, x: jnp.sum(u * u))
    assert not bool(rep["grad_valid"])


def test_observable_adjoint_periodic_singular_converges():
    # 审查 I4：周期无盐（奇异）时伴随右端须投影到零均值，否则零模分量消不掉、伴随跑满迭代
    m = pb_model(2.0, boundary="periodic")
    eng = Engine(m, GRID, 0.18, SolveConfig(tol=1e-10, max_iter=2000))
    obs = lambda u, x: u[5, 7, 9]
    rep = eng.observable_grad(SYS, obs)
    assert int(rep["adjoint_status"]) == 0 and bool(rep["grad_valid"])
    ref = jax.grad(lambda r: eng.observable_value_implicit(SYS.replace(positions=r), obs))(SYS.positions)
    err = float(jnp.abs(rep["grad_positions"] - ref).max() / jnp.abs(ref).max())
    assert err <= 1e-8
