"""第二阶段 2.1：统一状态、单位、精度、能力声明、缓存失效（2026-12-16，计划
docs/superpowers/plans/2026-12-16-phase2-public-interface.md §2.1）。"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine import result as R
from jaxpbsa.pb.single_state import SolveConfig

CFG = SolveConfig(tol=1e-10, max_iter=2000, use_mg=True)
GSDH = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
G16 = Grid((0.0, 0.0, 0.0), (16, 16, 16), 0.1)
G17 = Grid((0.0, 0.0, 0.0), (17, 17, 17), 0.1)
SYS = System.create(np.array([[0.0, 0.0, 0.0], [0.2, -0.011, 0.005]]), np.array([1.0, -0.6]), np.array([0.18, 0.16]))
PSYS = System.create(np.array([[0.6, 0.8, 0.8], [1.0, 0.81, 0.79]]), np.array([1.0, -0.6]), np.array([0.2, 0.18]))
ION = System.create(np.array([[0.8, 0.8, 0.8]]), np.array([1.0]), np.array([0.2]))
OBS = lambda u, x: jnp.sum(u * u)  # noqa: E731
REPORTS = ("energy_report", "energy_and_forces", "parameter_gradients", "energy_grad_report", "observable_grad",
           "hvp_report")


def _sdh(dtype=jnp.float64, tol=1e-10):
    return Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), GSDH, 0.18,
                  SolveConfig(tol=tol, max_iter=2000, use_mg=True), dtype=dtype)


def _call(eng, name, s):
    if name == "observable_grad":
        return eng.observable_grad(s, OBS)
    if name == "hvp_report":
        return eng.hvp_report(s, np.ones(s.positions.shape) * 0.1)
    return getattr(eng, name)(s)


def _numeric_keys(d):
    out = []
    for k, v in d.items():
        vs = v if isinstance(v, tuple) else (v,)
        if any(isinstance(x, (float, int, np.ndarray, jax.Array)) and not isinstance(x, bool) for x in vs):
            out.append(k)
    return out


# ---- T1.1 缓存失效 ----------------------------------------------------------------------------------
def test_engine_configuration_read_only():
    eng = _sdh()
    for k in ("model", "grid", "solver", "dtype", "reference_boundary"):
        with pytest.raises(AttributeError):
            setattr(eng, k, getattr(eng, k))


def test_replace_rebuilds_all_caches():
    eng = _sdh()
    e0 = float(eng.energy_and_forces(SYS)["energy"])
    m2 = dataclasses.replace(eng.model, eps_in=4.0)
    e2 = eng.replace(model=m2)
    fresh = Engine(m2, GSDH, 0.18, eng.solver)
    a, b = float(e2.energy_and_forces(SYS)["energy"]), float(fresh.energy_and_forces(SYS)["energy"])
    assert a == b and a != e0
    assert e2.max_radius_nm == eng.max_radius_nm == 0.18
    assert float(eng.energy_and_forces(SYS)["energy"]) == e0          # 原 Engine 不受影响


# ---- T1.2 单位 ---------------------------------------------------------------------------------------
def test_every_numeric_output_has_unit():
    from jaxpbsa.engine.units import OUTPUT_UNITS
    eng = _sdh()
    missing = {}
    for name in REPORTS:
        miss = [k for k in _numeric_keys(_call(eng, name, SYS)) if k not in OUTPUT_UNITS]
        if miss:
            missing[name] = miss
    assert not missing, missing
    assert eng.units("energy_and_forces")["forces"] == "kJ/mol/nm"
    assert eng.units("energy_report")["energy"] == "kJ/mol"


# ---- T1.3 统一有效性字段 ---------------------------------------------------------------------------
def test_uniform_validity_keys_success():
    eng = _sdh()
    for name in REPORTS:
        o = _call(eng, name, SYS)
        assert {"valid", "failure_status", "failure_stage"} <= set(o), name
        assert bool(o["valid"]) and int(o["failure_status"]) == R.CONVERGED, name


def test_uniform_validity_reference_failure():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="neumann"), G17, 0.2, SolveConfig(tol=1e-10, max_iter=3000))
    for name in ("energy_report", "energy_and_forces", "parameter_gradients", "energy_grad_report", "hvp_report"):
        o = _call(eng, name, ION)
        assert not bool(o["valid"]), name
        assert int(o["failure_status"]) == R.CONSTRAINT_FAILURE, name
        assert int(o["failure_stage"]) == R.STAGE_FORWARD_REFERENCE, name


# ---- T1.4 精度贯通 ---------------------------------------------------------------------------------
@pytest.mark.parametrize("bc", ["sdh", "periodic"])
def test_fp32_engine_outputs_fp32(bc):
    if bc == "sdh":
        eng, s = _sdh(jnp.float32, 1e-5), SYS
    else:
        eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="periodic"), G16, 0.2,
                     SolveConfig(tol=1e-5, max_iter=3000), dtype=jnp.float32)
        s = PSYS
    bad = {}
    for name in REPORTS + ("energy",):
        o = _call(eng, name, s)
        o = o if isinstance(o, dict) else {"value": o}
        for k, v in o.items():
            for x in (v if isinstance(v, tuple) else (v,)):
                if isinstance(x, (np.ndarray, jax.Array)) and jnp.issubdtype(x.dtype, jnp.floating) \
                        and x.dtype != jnp.float32:
                    bad.setdefault(name, []).append((k, str(x.dtype)))
    assert not bad, bad


# ---- T1.5 能力声明 ---------------------------------------------------------------------------------
def test_capabilities_declare_boundary_and_interfaces():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="periodic", temperature_K=310.0), G16, 0.2,
                 SolveConfig(tol=1e-8, max_iter=3000))
    cap = eng.capabilities()
    assert cap["boundary"] == "periodic" and cap["background"] == "uniform" and cap["temperature_K"] == 310.0
    for k in ("focus", "binding", "pbsa", "finite_size", "openmm"):
        assert k in cap and isinstance(cap[k], bool)
