"""第二阶段 2.6：Engine.response（原子空间反应场响应）与 Engine.optimize_charges（多放置平均目标、留出放置评价）
的公开薄封装（2026-12-16，计划 docs/superpowers/plans/2026-12-16-phase2-public-interface.md）。
体系与网格同 tests/test_v3_engine_binding.py。"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.grid import make_grid
from jaxpbsa.pb.single_state import SolveConfig

CFG = SolveConfig(tol=1e-10, max_iter=20000, use_mg=True)
_rng = np.random.default_rng(7)
C = np.concatenate([_rng.uniform(-3.0, 3.0, (6, 3)), _rng.uniform(-1.0, 1.0, (3, 3)) + np.array([4.5, 0.0, 0.0])])
Q = np.array([0.5, -0.4, 0.3, -0.6, 0.2, -0.1, 0.4, -0.3, 0.25])
RAD = _rng.uniform(1.3, 1.9, 9)
REC, LIG = np.arange(6), np.arange(6, 9)
SYS = System.create(C / 10, Q, RAD / 10)
MODEL = pb_model(1.0, salt_molar=0.15, boundary="sdh")


def _grid_nm(spec):
    return Grid(tuple(x / 10 for x in spec.origin), spec.shape, spec.h / 10)


GC = _grid_nm(make_grid(C[None], 0.5, padding=6.0))
GL = _grid_nm(make_grid(C[LIG][None], 0.5, padding=6.0))


@pytest.fixture(scope="module")
def eng():
    return Engine(MODEL, GC, float(RAD.max()) / 10, CFG)


def test_response_quadratic_energy_and_symmetry(eng):
    rop = eng.response(SYS)
    e_q, ok = rop.energy(SYS.charges)
    e = float(eng.energy_and_forces(SYS)["energy"])
    K, oks = rop.dense()
    asym = float(jnp.abs(K - K.T).max() / jnp.abs(K).max())
    rel = abs(float(e_q) - e) / abs(e)
    print(f"response energy rel {rel:.3e}  asym {asym:.3e}")
    assert bool(ok) and bool(jnp.all(oks)) and rel <= TOL_RESP_E and asym <= TOL_RESP_SYM


# 181 CPU 实测（t6_green.log）：½qᵀKq 对 energy_and_forces 1.9e-15；K 不对称 3.6e-12（求解 tol 1e-10）。取 × 10
TOL_RESP_E = 1.9e-14
TOL_RESP_SYM = 3.6e-11


def test_response_rejects_nonlinear():
    e = Engine(pb_model(1.0, ions=((1, 0.15), (-1, 0.15)), boundary="sdh"), GC, float(RAD.max()) / 10, CFG)
    assert e.capabilities()["response"] is False
    with pytest.raises(ValueError):
        e.response(SYS)


def test_optimize_charges_multi_placement(eng):
    train = np.array([[0.0, 0.0, 0.0], [0.021, 0.013, 0.008]])
    held = np.array([[0.011, 0.031, 0.017], [0.04, 0.005, 0.027]])
    rep = eng.optimize_charges(SYS, REC, LIG, mu_kj_mol_e2=200.0, grid_policy="shared_cr", ligand_grid=GL,
                               offsets_nm=train, eval_offsets_nm=held, max_iter=30)
    q = np.asarray(rep["charges"])
    assert abs(q[LIG].sum() - Q[LIG].sum()) <= 1e-12 and np.array_equal(q[REC], Q[REC])
    base = np.mean([float(eng.binding_energy(SYS.replace(positions=SYS.positions + o), REC, LIG, grid_policy="shared_cr",
                                             ligand_grid=GL)["delta_elec"]) for o in train])
    assert float(rep["objective_initial"]) == pytest.approx(base, rel=1e-13)
    assert float(rep["objective_final"]) < float(rep["objective_initial"])
    assert rep["eval_initial"]["delta_elec"].shape == (2,) and rep["eval_final"]["delta_elec"].shape == (2,)
    print(f"objective {float(rep['objective_initial']):.4f} -> {float(rep['objective_final']):.4f}; held-out mean "
          f"{float(rep['eval_initial']['mean']):.4f} -> {float(rep['eval_final']['mean']):.4f}")


def test_optimize_charges_gradient_matches_fd(eng):
    f, th = eng.charge_objective(SYS, REC, LIG, mu_kj_mol_e2=200.0, grid_policy="shared_cr", ligand_grid=GL)
    d = np.random.default_rng(3).normal(size=th.shape)
    d /= np.linalg.norm(d)
    st = 1e-4
    th2 = th + 0.05 * d                           # 离开 μ 项极小点，μ 项梯度不为 0
    vp, _ = f(th2 + st * d)
    vm, _ = f(th2 - st * d)
    _, g2 = f(th2)
    err = abs((vp - vm) / (2 * st) - float(np.dot(g2, d))) / abs(float(np.dot(g2, d)))
    print(f"charge objective fd {err:.3e}")
    assert err <= TOL_OBJ_FD


TOL_OBJ_FD = 6.6e-10  # 181 CPU 实测 6.6e-11（θ 步长 1e-4）× 10
