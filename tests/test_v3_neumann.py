"""第一阶段任务 11：规范化 Neumann（零通量；总稿 §6.1）。
节点式有限体积：边界节点控制体积为 ½（棱 ¼、角 ⅛），源项与 κ̄² 项按此加权；落在边界平面上的切向面面积减半，面介电按此加权
（PeriodicLowered.fields 对 neumann 同样加权）。
门槛：制造解观测阶 ≥ 1.8（总稿 §16.1）。2026-12-16 181 CPU fp64 实测（experiments/2026-12-16_phase1/t11.log）：观测阶 2.06 / 2.03；
规范误差 9.9e-19，门槛取 × 10。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import result as R
from jaxpbsa.functional.lower import lower
from jaxpbsa.functional.model import LinearSalt, PBModel
from jaxpbsa.functional.periodic import (apply_periodic, control_volume_weights, face_area_weights, fft_preconditioner,
                                         projected_pcg)
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

G = GridSpec((0.0, 0.0, 0.0), (33, 33, 33), 0.5)
CFG = SolveConfig(tol=1e-12, max_iter=5000)
TOL_GAUGE = 1e-17


def test_neumann_charged_poisson_constraint_failure():
    Lw = lower(PBModel(eps_in=1.0, eps_out=78.54, boundary="neumann"), G, 2.0)
    f = Lw.fields(jnp.asarray([[8.0, 8.0, 8.0]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
    res = Lw.solve(f, CFG)
    assert int(res.status) == R.CONSTRAINT_FAILURE and not bool(res.grad_valid)


def test_neumann_neutral_poisson_converges_with_gauge():
    Lw = lower(PBModel(eps_in=1.0, eps_out=78.54, boundary="neumann"), G, 2.0)
    f = Lw.fields(jnp.asarray([[6.0, 8.0, 8.0], [10.0, 8.0, 8.0]]), jnp.asarray([1.0, -1.0]), jnp.asarray([2.0, 2.0]))
    res = Lw.solve(f, CFG)
    assert int(res.status) == R.CONVERGED
    ge = float(Lw.diagnostics(f, res.u).gauge_error)
    print(f"gauge {ge:.3e}")
    assert ge <= TOL_GAUGE


def test_neumann_salt_nonsingular():
    Lw = lower(PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="neumann"), G, 2.0)
    f = Lw.fields(jnp.asarray([[8.0, 8.0, 8.0]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
    assert int(Lw.solve(f, CFG).status) == R.CONVERGED


def test_neumann_manufactured_second_order():
    # u* = cos(πx/L) cos(πy/L) cos(πz/L)（端点法向导数为 0），ε ≡ 2，κ̄² ≡ 0.5（非奇异，避开规范）
    errs = []
    for n in (17, 33, 65):
        Lx = 8.0
        h = Lx / (n - 1)
        x = np.arange(n) * h
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        k = np.pi / Lx
        u = np.cos(k * X) * np.cos(k * Y) * np.cos(k * Z)
        b = 2.0 * 3 * k * k * u + 0.5 * u
        w = np.asarray(control_volume_weights((n, n, n)))
        wx, wy, wz = (np.asarray(a) for a in face_area_weights((n, n, n)))
        ex, ey, ez = 2.0 * wx, 2.0 * wy, 2.0 * wz
        kb = jnp.asarray(0.5 * w)
        mv = lambda v: apply_periodic(v, jnp.asarray(ex), jnp.asarray(ey), jnp.asarray(ez), kb, h, periodic=False)
        pre = fft_preconditioner(2.0, 0.5, (n, n, n), h, periodic=False)
        sol, it, rr, st = projected_pcg(mv, jnp.asarray(b * w), jnp.zeros((n, n, n)), pre, 1e-13, 5000, lambda v: v)
        assert int(st) == R.CONVERGED
        errs.append(float(jnp.sqrt(jnp.mean((sol - u) ** 2))))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    print(f"errors {errs} orders {orders}")
    assert min(orders) >= 1.8
