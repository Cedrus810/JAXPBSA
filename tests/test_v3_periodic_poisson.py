"""第一阶段任务 9：周期 Poisson（总稿 §6.1、§16.1 Periodic neutral / charged system）。
制造解：周期盒 L = 8 Å，u*(x,y,z) = sin(kx) cos(ky) sin(2kz)，k = 2π/L，ε(x) = 2 + cos(kx)（面上取值），
b = −∇·(ε∇u*) 解析给出；n = 16, 32, 64；观测阶 = log2(e_n / e_2n)，门槛 1.8（总稿 §16.1）。
2026-12-16 181 CPU fp64 实测（experiments/2026-12-16_phase1/t9.log）：观测阶 2.02 / 2.01；晶格平移能量差 0；规范误差 7.8e-19；
常数平移能量差 0；带背景相容偏差 6.5e-17。门槛取实测 × 10，实测为 0 的取 1e-14（舍入余量）。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import result as R
from jaxpbsa.functional.lower import lower
from jaxpbsa.functional.model import PBModel
from jaxpbsa.functional.periodic import apply_periodic, fft_preconditioner, projected_pcg
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

L = 8.0
CFG = SolveConfig(tol=1e-12, max_iter=5000)
TOL_TRANSLATE = 1e-14
TOL_GAUGE = 1e-17
TOL_SHIFT = 1e-14
TOL_CONSTRAINT = 7e-16


def _mms(n):
    h = L / n
    x = np.arange(n) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    k = 2 * np.pi / L
    u = np.sin(k * X) * np.cos(k * Y) * np.sin(2 * k * Z)
    eps_node = lambda xx: 2.0 + np.cos(k * xx)
    ex = eps_node(X + 0.5 * h)                       # 面 i+½（x 方向）
    ey = eps_node(X)
    ez = eps_node(X)
    ux = k * np.cos(k * X) * np.cos(k * Y) * np.sin(2 * k * Z)
    epsx = -k * np.sin(k * X)
    b = -(epsx * ux + eps_node(X) * (-k * k * u)) + eps_node(X) * (k * k) * u + eps_node(X) * (4 * k * k) * u
    return h, u, ex, ey, ez, b


def test_manufactured_solution_second_order():
    errs = []
    for n in (16, 32, 64):
        h, u, ex, ey, ez, b = _mms(n)
        ex, ey, ez, b, u = (jnp.asarray(a) for a in (ex, ey, ez, b, u))
        kb = jnp.zeros_like(b)
        pre = fft_preconditioner(float(jnp.mean(ex)), 0.0, b.shape, h)
        mv = lambda v: apply_periodic(v, ex, ey, ez, kb, h)
        proj = lambda v: v - jnp.mean(v)
        x, it, rr, st = projected_pcg(mv, proj(b), jnp.zeros_like(b), pre, 1e-13, 5000, proj)
        assert int(st) == R.CONVERGED
        errs.append(float(jnp.sqrt(jnp.mean((x - (u - jnp.mean(u))) ** 2))))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    print(f"errors {errs} orders {orders}")
    assert min(orders) >= 1.8


def _ion_pair(model, shift=(0.0, 0.0, 0.0)):
    g = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)       # 周期 L = 16 Å
    Lw = lower(model, g, 2.0)
    x = jnp.asarray([[6.1, 8.03, 7.9], [9.9, 7.95, 8.1]]) + jnp.asarray(shift)
    q, r = jnp.asarray([1.0, -1.0]), jnp.asarray([1.8, 1.6])
    f = Lw.fields(x, q, r)
    res = Lw.solve(f, CFG)
    return Lw, f, res


def test_lattice_translation_invariance():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic")
    Lw, f0, r0 = _ion_pair(m)
    _, f1, r1 = _ion_pair(m, shift=(16.0, 0.0, -16.0))
    e0 = float(Lw.energy(r0.u, f0))
    e1 = float(Lw.energy(r1.u, f1))
    print(f"translation rel diff {abs(e1 - e0) / abs(e0):.3e}")
    assert abs(e1 - e0) <= TOL_TRANSLATE * abs(e0)


def test_neutral_gauge_independent_and_reported():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic")
    Lw, f, res = _ion_pair(m)
    assert int(res.status) == R.CONVERGED
    d = Lw.diagnostics(f, res.u)
    print(f"gauge {float(d.gauge_error):.3e}")
    assert float(d.gauge_error) <= TOL_GAUGE
    e0 = float(Lw.energy(res.u, f))
    e1 = float(Lw.energy(res.u + 3.7, f))                 # 常数平移不改能量（中性）
    print(f"constant shift rel diff {abs(e1 - e0) / abs(e0):.3e}")
    assert abs(e1 - e0) <= TOL_SHIFT * abs(e0)


def test_periodic_charged_without_background_is_constraint_failure():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic", background="none")
    g = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)
    Lw = lower(m, g, 2.0)
    f = Lw.fields(jnp.asarray([[8.0, 8.0, 8.0]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
    res = Lw.solve(f, CFG)
    assert int(res.status) == R.CONSTRAINT_FAILURE and not bool(res.grad_valid)


def test_periodic_charged_with_uniform_background_converges():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic", background="uniform")
    g = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)
    Lw = lower(m, g, 2.0)
    f = Lw.fields(jnp.asarray([[8.0, 8.0, 8.0]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
    res = Lw.solve(f, CFG)
    assert int(res.status) == R.CONVERGED
    print(f"constraint violation {float(Lw.diagnostics(f, res.u).constraint_violation):.3e}")
    assert float(Lw.diagnostics(f, res.u).constraint_violation) <= TOL_CONSTRAINT
