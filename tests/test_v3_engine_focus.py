"""第二阶段 2.2：Engine.focus（公开接口，nm / kJ/mol；计划 docs/superpowers/plans/2026-12-16-phase2-public-interface.md）。
内部实现 jaxpbsa/functional/focus.py 不变；本文件只验公开封装：单位换算、细原子选择、状态与能量定义声明。
体系与网格同 tests/test_v3_focus.py（8 原子；粗层 0.5 Å 49³、细层 0.25 Å 49³）。"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine import result as R
from jaxpbsa.functional.focus import atoms_near_box, make_focus_energy, make_single_grid_energy
from jaxpbsa.pb.single_state import SolveConfig

CFG = SolveConfig(tol=1e-11, max_iter=20000, use_mg=True)
COARSE = Grid((-1.2, -1.2, -1.2), (49, 49, 49), 0.05)
FINE = Grid((-0.6, -0.6, -0.6), (49, 49, 49), 0.025)
_rng = np.random.default_rng(0)
_C = _rng.uniform(-2.5, 2.5, (8, 3))
_Q = np.array([0.6, -0.4, 0.3, -0.7, 0.5, -0.2, 0.4, -0.5])
_R = _rng.uniform(1.3, 1.8, 8)
SYS = System.create(_C / 10, _Q, _R / 10)
MODEL = pb_model(1.0, salt_molar=0.15, boundary="sdh")


@pytest.fixture(scope="module")
def eng():
    return Engine(MODEL, COARSE, 0.18, CFG)


def test_focus_degenerate_equals_single_grid(eng):
    o = eng.focus(SYS, COARSE)
    ref = make_single_grid_energy(MODEL, COARSE.spec(), 1.8, CFG, eng.reference_boundary)(
        jnp.asarray(_C), jnp.asarray(_Q), jnp.asarray(_R))
    assert abs(float(o["energy"]) - 4.184 * float(ref)) <= 1e-12 * abs(4.184 * float(ref))
    assert o["energy_definition"] != eng.capabilities()["energy_definition"]
    assert bool(o["valid"]) and int(o["failure_stage"]) == R.STAGE_NONE


def test_focus_two_layer_matches_internal_and_fd(eng):
    o = eng.focus(SYS, FINE)
    cutoff = 1.8 + MODEL.ion_radius + MODEL.swin + 2 * 0.25
    idx = atoms_near_box(_C, FINE.spec(), cutoff)
    fn = make_focus_energy(MODEL, COARSE.spec(), FINE.spec(), 1.8, CFG, idx, eng.reference_boundary)
    e, g = jax.value_and_grad(fn)(jnp.asarray(_C), jnp.asarray(_Q), jnp.asarray(_R))
    assert float(o["energy"]) == pytest.approx(4.184 * float(e), rel=1e-12)
    assert np.allclose(np.asarray(o["forces"]), -41.84 * np.asarray(g), rtol=1e-10, atol=1e-10)
    assert int(o["n_fine_atoms"]) == len(idx) and bool(o["valid"])
    d = np.random.default_rng(5).normal(size=_C.shape)
    d /= np.linalg.norm(d)
    s = 1e-5                                                     # nm
    ep = float(eng.focus(SYS.replace(positions=SYS.positions + s * d), FINE)["energy"])
    em = float(eng.focus(SYS.replace(positions=SYS.positions - s * d), FINE)["energy"])
    an = float(-jnp.sum(o["forces"] * d))
    err = abs((ep - em) / (2 * s) - an) / abs(an)
    print(f"focus force fd rel {err:.3e}")
    assert err <= TOL_FOCUS_FD


TOL_FOCUS_FD = 4.4e-8   # 181 CPU 实测 4.4e-9（t2_green.log，步长 1e-5 nm）× 10


def test_focus_capability_and_rejection():
    e = Engine(MODEL, COARSE, 0.18, CFG)
    assert e.capabilities()["focus"] is True
    npb = Engine(pb_model(1.0, ions=((1, 0.15), (-1, 0.15)), boundary="sdh"), COARSE, 0.18, CFG)
    assert npb.capabilities()["focus"] is False
    with pytest.raises(ValueError):
        npb.focus(SYS, FINE)
