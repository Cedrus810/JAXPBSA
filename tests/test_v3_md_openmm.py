"""第二阶段 2.7：Engine.as_openmm_force（PythonForce 后端）与 molink 适配器（2026-12-16，
计划 docs/superpowers/plans/2026-12-16-phase2-public-interface.md）。181 CPU：OpenMM Reference 平台（双精度）。
CV s(x) = 选中原子平移到网格中心后的 U（或 U + γA + β），包络力；同 experiments/2026-12-15_pbcv_speed/molink_pbsa.py 的写法。"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import openmm as mm  # noqa: E402
import openmm.unit as u  # noqa: E402

from jaxpbsa.engine import Engine, Grid, System, pb_model  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

CFG = SolveConfig(tol=1e-10, max_iter=2000, use_mg=True)
_rng = np.random.default_rng(21)
NPEP, NTOT = 6, 9                                     # 前 6 个原子进 CV，后 3 个（"溶剂"）不进
POS = np.concatenate([_rng.uniform(-0.3, 0.3, (NPEP, 3)) + 1.0, _rng.uniform(0.0, 2.0, (3, 3))])   # nm
QV = np.array([0.5, -0.4, 0.3, -0.6, 0.2, -0.1])
RV = _rng.uniform(0.14, 0.19, NPEP)
PEP = System.create(POS[:NPEP], QV, RV)
IDX = np.arange(NPEP)
OUT = Path(__file__).resolve().parents[1] / "experiments/2026-12-16_phase2/molink_cfg_test"


@pytest.fixture(scope="module")
def eng():
    return Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05), 0.19,
                  CFG)


def _context(force):
    s = mm.System()
    for _ in range(NTOT):
        s.addParticle(12.0)
    s.addForce(force)
    ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(POS * u.nanometer)
    return ctx


@pytest.mark.parametrize("quantity", ["energy", "pbsa"])
def test_cv_function_matches_engine_and_fd(eng, quantity):
    vg = eng.cv_function(PEP, IDX, quantity=quantity)
    s, g, ok = vg(jnp.asarray(POS))
    cen = np.asarray(eng.grid.origin_nm) + 0.5 * (np.asarray(eng.grid.shape) - 1) * eng.grid.spacing_nm
    placed = PEP.replace(positions=PEP.positions - jnp.mean(PEP.positions, axis=0) + cen)
    ref = eng.energy_and_forces(placed) if quantity == "energy" else eng.pbsa(placed)
    assert float(s) == pytest.approx(float(ref["energy"]), rel=1e-12) and bool(ok)
    assert not np.any(np.asarray(g)[NPEP:])
    d = np.random.default_rng(22).normal(size=POS.shape)
    d[NPEP:] = 0.0
    d /= np.linalg.norm(d)
    st = 1e-5
    fd = (float(vg(jnp.asarray(POS + st * d))[0]) - float(vg(jnp.asarray(POS - st * d))[0])) / (2 * st)
    err = abs(fd - float(np.sum(np.asarray(g) * d))) / abs(fd)
    print(f"{quantity} cv grad fd {err:.3e}")
    assert err <= TOL_CV_FD


TOL_CV_FD = 1.4e-7   # 181 CPU 实测 1.40e-8 / 1.37e-8（energy / pbsa，步长 1e-5 nm）× 10


def test_python_backend_in_openmm(eng):
    vg = eng.cv_function(PEP, IDX)
    s, g, _ = vg(jnp.asarray(POS))
    ctx = _context(eng.as_openmm_force(PEP, IDX))
    st = ctx.getState(getEnergy=True, getForces=True)
    e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    assert e == pytest.approx(float(s), rel=1e-12)
    assert np.allclose(f, -np.asarray(g), rtol=1e-10, atol=1e-9)
    k, s0 = 2.5, float(s) + 3.0
    ctx2 = _context(eng.as_openmm_force(PEP, IDX, expression="0.5*k*(s-s0)^2", global_parameters={"k": k, "s0": s0}))
    e2 = ctx2.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert e2 == pytest.approx(0.5 * k * 9.0, rel=1e-9)


def test_molink_adapter_matches_cv(eng):
    from jaxpbsa.md.molink_adapter import load
    cfg_path = eng.export_for_molink(PEP, IDX, OUT, n_total=NTOT, lam=1.0)
    cfg = json.loads(Path(cfg_path).read_text())
    m = load(cfg, ["C"] * NTOT)
    vg = eng.cv_function(PEP, IDX)
    s, g, _ = vg(jnp.asarray(POS))
    lam = jnp.asarray([0.7])
    e, gm = jax.value_and_grad(m.energy)(jnp.asarray(POS), jnp.eye(3) * 3.0, lam)
    assert float(e) == pytest.approx(0.7 * float(s), rel=1e-12)
    assert np.allclose(np.asarray(gm), 0.7 * np.asarray(g), rtol=1e-10, atol=1e-10)
    assert m.globals == ["lam"] and m.globals_default == [1.0]
