"""第一阶段任务 2：输出有限性与失败阶段（总稿 §16.2 失败注入；计划 2026-12-16-phase1-numerical-reliability.md）。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine import result as R
from jaxpbsa.functional.lower import Lowered
from jaxpbsa.pb.single_state import SolveConfig

GRID = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
SYS = System.create(np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), np.array([1.0, -0.6]),
                    np.array([0.18, 0.16]))
MODEL = pb_model(2.0, salt_molar=0.15, boundary="sdh")


def test_success_has_no_failure_stage():
    o = Engine(MODEL, GRID, 0.18, SolveConfig(tol=1e-10, max_iter=20000, use_mg=True)).energy_and_forces(SYS)
    assert bool(o["grad_valid"]) and bool(o["output_finite"])
    assert int(o["failure_status"]) == R.CONVERGED and int(o["failure_stage"]) == R.STAGE_NONE


def test_max_iter_reports_forward_solvent_stage():
    o = Engine(MODEL, GRID, 0.18, SolveConfig(tol=1e-14, max_iter=1, use_mg=True)).energy_and_forces(SYS)
    assert not bool(o["grad_valid"])
    assert int(o["failure_status"]) == R.MAX_ITER and int(o["failure_stage"]) == R.STAGE_FORWARD_SOLVENT


def test_output_nonfinite_flagged(monkeypatch):
    # 输入有限、两态求解成功、输出 inf（CLN025 v1 的情形）：必须 grad_valid=False、stage=OUTPUT
    monkeypatch.setattr(Lowered, "exterior_energy", lambda self, c, q, r: jnp.asarray(jnp.inf, c.dtype))
    o = Engine(MODEL, GRID, 0.18, SolveConfig(tol=1e-10, max_iter=20000, use_mg=True)).energy_and_forces(SYS)
    assert int(o["status"][0]) == 0 and int(o["status"][1]) == 0
    assert not bool(o["output_finite"]) and not bool(o["grad_valid"])
    assert int(o["failure_status"]) == R.NONFINITE and int(o["failure_stage"]) == R.STAGE_OUTPUT


def test_nonfinite_input_reports_input_stage():
    bad = System.create(np.array([[np.nan, 0.0, 0.0], [0.2, -0.011, 0.005]]), np.array([1.0, -0.6]),
                        np.array([0.18, 0.16]))
    o = Engine(MODEL, GRID, 0.18, SolveConfig(tol=1e-10, max_iter=200, use_mg=True)).energy_and_forces(bad)
    assert not bool(o["grad_valid"])
    assert int(o["failure_stage"]) == R.STAGE_INPUT and int(o["failure_status"]) == R.NONFINITE
