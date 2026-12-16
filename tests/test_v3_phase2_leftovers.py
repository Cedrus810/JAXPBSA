"""第二阶段 2.0：第一阶段遗留（2026-12-16，计划 docs/superpowers/plans/2026-12-16-phase2-public-interface.md）。
T0.1 Engine.energy 不再隐藏硬失败；T0.2 周期 / Neumann fp32；T0.3 参数梯度输出有限性按模型选键；
T0.4 energy_grad_report 的 adjoint_valid 计入前向状态；T0.5 Neumann 显式均匀背景、background="auto"、model_id 含背景。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine import result as R
from jaxpbsa.functional.model import Ions, LinearSalt, PBModel
from jaxpbsa.pb.single_state import SolveConfig

CFG = SolveConfig(tol=1e-10, max_iter=3000)
G16 = Grid((0.0, 0.0, 0.0), (16, 16, 16), 0.1)          # L = 1.6 nm（与审查复现同规模）
G17 = Grid((0.0, 0.0, 0.0), (17, 17, 17), 0.1)          # Neumann 节点式
ION = System.create(np.array([[0.8, 0.8, 0.8]]), np.array([1.0]), np.array([0.2]))
DIP = System.create(np.array([[0.6, 0.8, 0.8], [1.0, 0.81, 0.79]]), np.array([1.0, -1.0]), np.array([0.2, 0.18]))


def test_energy_nan_on_constraint_failure_and_report_status():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="neumann", background="none"), G17, 0.2, CFG)
    assert np.isnan(float(eng.energy(ION)))
    g = jax.grad(lambda p: eng.energy(ION.replace(positions=p)))(ION.positions)
    assert bool(jnp.all(jnp.isnan(g)))
    rep = eng.energy_report(ION)
    assert (int(rep["status"][0]), int(rep["status"][1])) == (R.CONVERGED, R.CONSTRAINT_FAILURE)
    assert not bool(rep["valid"])
    assert int(rep["failure_status"]) == R.CONSTRAINT_FAILURE and int(rep["failure_stage"]) == R.STAGE_FORWARD_REFERENCE


def test_energy_finite_when_neutralized():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="periodic", background="uniform"), G16, 0.2, CFG)
    e = float(eng.energy(ION))
    rep = eng.energy_report(ION)
    assert np.isfinite(e) and bool(rep["valid"]) and float(rep["energy"]) == e


def test_periodic_and_neumann_fp32_run():
    for bc, grid, sys_ in (("periodic", G16, ION), ("neumann", G17, DIP)):
        m = pb_model(2.0, salt_molar=0.15, boundary=bc)
        o32 = Engine(m, grid, 0.2, CFG.__class__(tol=1e-5, max_iter=3000), dtype=jnp.float32).energy_and_forces(sys_)
        o64 = Engine(m, grid, 0.2, CFG).energy_and_forces(sys_)
        assert o32["energy"].dtype == jnp.float32 and bool(o32["grad_valid"])
        rel = abs(float(o32["energy"]) - float(o64["energy"])) / abs(float(o64["energy"]))
        print(f"{bc} fp32 vs fp64 energy rel {rel:.3e}")
        assert rel <= TOL_FP32


TOL_FP32 = 2.8e-6   # 181 CPU 实测 periodic 3.3e-8、neumann 2.8e-7（t02.log），取最大 × 10


def _o(**kw):
    base = {k: jnp.asarray(1.0) for k in ("energy_kcal_mol", "dE_deps_in", "dE_deps_out", "dE_dswin", "dE_dion_radius",
                                          "dE_dionic_strength_M", "dE_dtemperature")}
    base["dE_dion_conc_M"] = None
    base.update(kw)
    return base


def test_param_outputs_ok_selects_keys_by_model():
    from jaxpbsa.engine.api import _param_outputs_ok
    nan = jnp.asarray(jnp.nan)
    lpb = PBModel(electrolyte=LinearSalt(0.15))
    none = PBModel()
    npb = PBModel(electrolyte=Ions((1, -1), (0.15, 0.15)))
    assert not bool(_param_outputs_ok(_o(dE_dtemperature=nan), lpb))
    assert not bool(_param_outputs_ok(_o(dE_dionic_strength_M=nan), lpb))
    assert bool(_param_outputs_ok(_o(dE_dtemperature=nan, dE_dionic_strength_M=nan), none))
    assert not bool(_param_outputs_ok(_o(dE_dtemperature=nan, dE_dionic_strength_M=nan,
                                         dE_dion_conc_M=jnp.asarray([nan, 1.0])), npb))
    assert bool(_param_outputs_ok(_o(), lpb))


def test_energy_grad_report_invalid_when_forward_fails():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="neumann", background="none"), G17, 0.2, CFG)
    rep = eng.energy_grad_report(ION)
    assert not rep["adjoint_valid"]


def test_background_auto_resolution_and_model_id():
    assert PBModel(boundary="periodic").effective_background == "uniform"
    assert PBModel(boundary="neumann").effective_background == "none"
    assert PBModel(boundary="neumann", background="uniform").effective_background == "uniform"
    assert pb_model(2.0, boundary="neumann").background == "auto"
    assert "bg=uniform" in PBModel(boundary="periodic").model_id()
    assert "bg=none" in PBModel(boundary="neumann").model_id()
    sdh = PBModel(boundary="sdh")
    assert "bg=" not in sdh.model_id() and sdh.model_id() == PBModel(boundary="sdh", background="uniform").model_id()


def _fd_force_and_charge(eng, sys_, step_x=1e-5, step_q=1e-4):
    # 位置差分步长 1e-5 nm：截断误差 ∝ 步长²（16³、h 0.1 nm 上 1e-3/1e-4/1e-5 → 4e-2/4e-4/4e-6，probe_neu_force.py）
    o = eng.energy_and_forces(sys_)
    d = np.random.default_rng(4).normal(size=sys_.positions.shape)
    d /= np.linalg.norm(d)
    ep = float(eng.energy(sys_.replace(positions=sys_.positions + step_x * d)))
    em = float(eng.energy(sys_.replace(positions=sys_.positions - step_x * d)))
    an = float(-jnp.sum(o["forces"] * d))
    err_f = abs((ep - em) / (2 * step_x) - an) / abs(an)
    dq = np.zeros(sys_.charges.shape)
    dq[0] = 1.0
    qp = float(eng.energy(sys_.replace(charges=sys_.charges + step_q * dq)))
    qm = float(eng.energy(sys_.replace(charges=sys_.charges - step_q * dq)))
    err_q = abs((qp - qm) / (2 * step_q) - float(o["dE_dcharges"][0])) / abs(float(o["dE_dcharges"][0]))
    return o, err_f, err_q


def test_neumann_uniform_background_charged():
    for salt in (0.0, 0.15):
        eng = Engine(pb_model(2.0, salt_molar=salt, boundary="neumann", background="uniform"), G17, 0.2,
                     SolveConfig(tol=1e-12, max_iter=5000))
        o, err_f, err_q = _fd_force_and_charge(eng, ION.replace(positions=ION.positions + 0.013))
        rep = eng.energy_report(ION)
        print(f"neumann uniform salt={salt}: E {float(o['energy']):.6f} force fd {err_f:.2e} dq fd {err_q:.2e}")
        assert bool(rep["valid"]) and bool(o["grad_valid"])
        assert err_f <= TOL_NEU_FORCE and err_q <= TOL_NEU_DQ


# 181 CPU 实测（t05_meas.log）：力 vs 差分 4.15e-6（差分截断主导），dE/dq vs 差分 5.7e-12；取 × 10
TOL_NEU_FORCE = 4.2e-5
TOL_NEU_DQ = 5.7e-11
