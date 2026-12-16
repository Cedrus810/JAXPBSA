"""第一阶段任务 5：极化 / QEq 观测量的伴随报告（收尾计划 §B 第 1 行"极化联合求解的伴随收敛报告"）。
体系与参数同 tests/test_v3_m11.py::test_derivatives（3 个水分子、电荷 + 偶极、Gaussian 屏蔽）。
容差：2026-12-16 181 CPU fp64 实测——对 jax.grad 穿 implicit_solve 差 0（同一投影 CG 解同一伴随方程，只证接线与符号）；
对中心差分（δ = 1e-5 Å，3 个分量）相对差 3.2e-10（experiments/2026-12-16_phase1/t5.log）。TOL_GRAD 取 1e-14 兜底舍入，TOL_FD 取实测 × 10。"""
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from jaxpbsa.engine.result import UNSTABLE
from jaxpbsa.polarization import PolModel, PolParams, implicit_solve
from jaxpbsa.polarization.report import adjoint_report
from test_v3_m11 import _cluster, _params  # pytest 把 tests/ 插入 sys.path

TOL_GRAD = 1e-14
TOL_FD = 3.3e-9


def obs(z, coords):
    return jnp.sum(z * z) + 0.1 * coords[0, 2]


def test_polarization_adjoint_matches_implicit_grad():
    coords, groups, par = _cluster(3, seed=5)
    n = len(coords)
    m = PolModel(True, True, "gaussian", groups)
    p = _params(par, n, e_ext=np.random.default_rng(6).normal(0, 0.01, (n, 3)))
    Q = jnp.asarray([0.0, 0.3, -0.1])
    c = jnp.asarray(coords)
    rep = adjoint_report(m, c, p, Q, obs, tol=1e-13)
    assert int(rep["status"]) == 0 and bool(rep["grad_valid"])
    ref = jax.grad(lambda cc: obs(implicit_solve(m, cc, p, Q, tol=1e-13).z, cc))(c)
    err = float(jnp.abs(rep["grad_coords"] - ref).max() / jnp.abs(ref).max())
    print(f"rel grad err {err:.3e}")
    assert err <= TOL_GRAD


def test_unstable_forward_is_not_valid():
    c = np.array([[0, 0, 0], [1.1, 0, 0]])  # 同 test_v3_m11.py::test_instability_is_reported：r³ < 2α
    p = PolParams.create(2, alpha=1.0, sigma=0.7, e_ext=np.array([[0.02, 0, 0], [0.02, 0, 0]]))
    m = PolModel(False, True, "none")
    rep = adjoint_report(m, jnp.asarray(c, jnp.float64), p, None, obs, tol=1e-12)
    assert int(rep["forward_status"]) == UNSTABLE and not bool(rep["grad_valid"])


def test_polarization_adjoint_matches_central_difference():
    # 独立对照：上面对 implicit grad 的差为 0（同一投影 CG 解同一伴随方程），只证明接线与符号
    coords, groups, par = _cluster(3, seed=5)
    n = len(coords)
    m = PolModel(True, True, "gaussian", groups)
    p = _params(par, n, e_ext=np.random.default_rng(6).normal(0, 0.01, (n, 3)))
    Q = jnp.asarray([0.0, 0.3, -0.1])
    rep = adjoint_report(m, jnp.asarray(coords), p, Q, obs, tol=1e-13)
    d = 1e-5
    worst = 0.0
    for i, a in ((0, 0), (4, 2), (8, 1)):
        cp, cm = coords.copy(), coords.copy()
        cp[i, a] += d
        cm[i, a] -= d
        fp = float(adjoint_report(m, jnp.asarray(cp), p, Q, obs, tol=1e-13)["value"])
        fm = float(adjoint_report(m, jnp.asarray(cm), p, Q, obs, tol=1e-13)["value"])
        num = (fp - fm) / (2 * d)
        an = float(rep["grad_coords"][i, a])
        worst = max(worst, abs(num - an) / max(abs(an), 1e-12))
    print(f"rel fd err {worst:.3e}")
    assert worst <= TOL_FD
