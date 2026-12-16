"""第一阶段任务 4：任意观测量的伴随报告（总稿 §7.3）。对照 jax.grad 穿 implicit_solve 与中心差分。
容差：2026-12-16 181 CPU fp64 实测对隐式 grad 相对差 2.0e-16、对中心差分 4.3e-7（experiments/2026-12-16_phase1/t4.log）；
前者取 × 10，后者用总稿 §16.2 Reference64 门槛 1e-5。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

GRID = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
POS = np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]])
SYS = System.create(POS, np.array([1.0, -0.6]), np.array([0.18, 0.16]))
CFG = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)
TOL_IMPLICIT = 2e-15


def probe_obs(u, x_A):
    # 非线性观测量：溶剂态电势平方和（只依赖 u）+ 原子 0 的 x 坐标项（显式依赖 x，Å）
    return jnp.sum(u * u) * 1e-4 + 0.3 * x_A[0, 0]


def _eng():
    return Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), GRID, 0.18, CFG)


def test_observable_adjoint_matches_implicit_grad():
    eng = _eng()
    rep = eng.observable_grad(SYS, probe_obs)
    assert int(rep["adjoint_status"]) == 0 and bool(rep["grad_valid"])
    ref = jax.grad(lambda r: eng.observable_value_implicit(SYS.replace(positions=r), probe_obs))(SYS.positions)
    err = float(jnp.abs(rep["grad_positions"] - ref).max() / jnp.abs(ref).max())
    print(f"rel err vs implicit grad {err:.3e}")
    assert err <= TOL_IMPLICIT


def test_observable_adjoint_matches_central_difference():
    eng = _eng()
    rep = eng.observable_grad(SYS, probe_obs)
    d = np.random.default_rng(5).normal(size=POS.shape)
    d /= np.linalg.norm(d)
    h = 1e-5  # nm
    fp = float(eng.observable_grad(SYS.replace(positions=SYS.positions + h * d), probe_obs)["value"])
    fm = float(eng.observable_grad(SYS.replace(positions=SYS.positions - h * d), probe_obs)["value"])
    fd = (fp - fm) / (2 * h)
    an = float(np.sum(np.asarray(rep["grad_positions"]) * d))
    print(f"fd {fd:.10e} an {an:.10e} rel {abs(fd - an) / abs(an):.3e}")
    assert abs(fd - an) <= 1e-5 * abs(an)
