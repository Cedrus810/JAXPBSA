"""3.0 物理测试补齐（总稿 §16.1）：制造解观测阶、介电平板（镜像电荷解析解）。求解走 3.0 ``Lowered.solve``。

观测阶门槛 1.8 取自总稿 §16.1（"光滑解的二阶空间收敛，目标观测阶 ≥ 1.8"）。
probe：experiments/2026-12-06_jaxpbsa3_physics/probe_physics.json（181 CPU fp64）——
变系数 PCG+MG 观测阶 2.005/1.998/2.000，DST 2.005/2.001/2.000（n = 17→129）；平板 1.97/1.99，
h = 0.25 Å 相对误差 4.1e-4 → 容差 4.1e-3（× 10）。这里只用较粗的网格（n ≤ 65、h ≥ 0.25 Å）控制耗时。
"""
import math

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jaxpbsa.constants import BJERRUM_VAC  # noqa: E402
from jaxpbsa.engine.result import CONVERGED  # noqa: E402
from jaxpbsa.functional import LinearSalt, PBModel, lower  # noqa: E402
from jaxpbsa.pb.charges import assign_density_bspline_vectorized, source_term  # noqa: E402
from jaxpbsa.pb.grid import GridSpec  # noqa: E402
from jaxpbsa.pb.single_state import PBProblem, SolveConfig  # noqa: E402

CFG = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)
L = 8.0


def _u(p):
    x, y, z = p
    return jnp.sin(math.pi * x / L) * jnp.sin(2 * math.pi * y / L) * jnp.sin(math.pi * z / L) + 0.1 * x + 0.05 * y * z


def _eps(p):
    x, y, z = p
    return 2.0 + 0.5 * jnp.sin(math.pi * x / L) * jnp.cos(math.pi * y / L) + 0.3 * z / L


def _k2(p):
    x, y, z = p
    return 0.3 * (1.0 + 0.5 * jnp.cos(math.pi * x / L) * jnp.sin(math.pi * z / L))


def _manufactured_err(n, eps_fn, k2_fn, model):
    h = L / (n - 1)
    x = np.arange(n) * h
    pts = jnp.asarray(np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3))
    u = jax.vmap(_u)(pts).reshape(n, n, n)
    b = jax.vmap(lambda p: -jnp.trace(jax.jacfwd(lambda q: eps_fn(q) * jax.grad(_u)(q))(p))
                 + k2_fn(p) * _u(p))(pts).reshape(n, n, n)

    def face(ax):
        axes = [x, x, x]
        axes[ax] = x[:-1] + h / 2
        fp = jnp.asarray(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3))
        return jax.vmap(eps_fn)(fp).reshape([len(a) for a in axes])

    lw = lower(model, GridSpec((0.0, 0.0, 0.0), (n, n, n), h), 1.0)
    res = lw.solve(PBProblem(b, face(0), face(1), face(2), jax.vmap(k2_fn)(pts).reshape(n, n, n), u), CFG)
    assert int(res.status) == CONVERGED
    return float(jnp.max(jnp.abs(jnp.where(lw.mask, res.u - u, 0.0))))


def test_manufactured_variable_coefficient_second_order():
    m = PBModel(eps_in=2.0, eps_out=80.0, electrolyte=LinearSalt(0.15))  # 非均匀 → PCG + MG
    e = [_manufactured_err(n, _eps, _k2, m) for n in (17, 33, 65)]
    assert min(math.log2(e[0] / e[1]), math.log2(e[1] / e[2])) >= 1.8, e


def test_manufactured_uniform_dst_second_order():
    m = PBModel(eps_in=2.0, eps_out=2.0)  # 均匀 ε、无盐 → DST
    e = [_manufactured_err(n, lambda p: 2.0 + 0.0 * p[0], lambda p: 0.0 * p[0], m) for n in (17, 33, 65)]
    assert min(math.log2(e[0] / e[1]), math.log2(e[1] / e[2])) >= 1.8, e


E1, E2, Q, D = 2.0, 80.0, 1.0, 3.0
QI, QT = Q * (E1 - E2) / (E1 + E2), 2 * E2 * Q / (E1 + E2)


def _slab_rel_err(h):
    """点电荷 q 在 ε1 中距平面界面 z = 0 为 d；镜像电荷解析解作箱面边界；界面在 z 面中点上。"""
    nx, nz = int(round(16 / h)) + 1, int(round(16 / h)) + 3
    g = GridSpec((-8.0, -8.0, -8.0 - h / 2), (nx, nx, nz), h)
    x, z = -8.0 + h * np.arange(nx), -8.0 - h / 2 + h * np.arange(nz)
    pts = jnp.asarray(np.stack(np.meshgrid(x, x, z, indexing="ij"), -1))
    r = jnp.linalg.norm(pts - jnp.array([0.0, 0.0, -D]), axis=-1)
    ri = jnp.linalg.norm(pts - jnp.array([0.0, 0.0, D]), axis=-1)
    phi_slab = jnp.where(pts[..., 2] < 0, BJERRUM_VAC / E1 * (Q / r + QI / ri), BJERRUM_VAC / E2 * QT / r)
    e = np.where(z < 0, E1, E2)
    ex = jnp.asarray(np.broadcast_to(e, (nx - 1, nx, nz)).copy())
    ey = jnp.asarray(np.broadcast_to(e, (nx, nx - 1, nz)).copy())
    ez = jnp.asarray(np.broadcast_to(2 * e[:-1] * e[1:] / (e[:-1] + e[1:]), (nx, nx, nz - 1)).copy())
    rho = assign_density_bspline_vectorized(jnp.array([[0.0, 0.0, -D]]), jnp.array([Q]), g, 4)
    b, zero = source_term(rho, g), jnp.zeros((nx, nx, nz))
    rs = lower(PBModel(eps_in=E1, eps_out=E2, electrolyte=LinearSalt(0.15)), g, 1.0).solve(
        PBProblem(b, ex, ey, ez, zero, phi_slab), CFG)
    rr = lower(PBModel(eps_in=E1, eps_out=E1), g, 1.0).solve(
        PBProblem(b, jnp.full(ex.shape, E1), jnp.full(ey.shape, E1), jnp.full(ez.shape, E1), zero,
                  BJERRUM_VAC / E1 * Q / r), CFG)
    assert int(rs.status) == CONVERGED and int(rr.status) == CONVERGED
    exact = 0.5 * BJERRUM_VAC * Q * QI / (E1 * 2 * D)
    return (0.5 * float(jnp.sum(rho * (rs.u - rr.u))) * h ** 3 - exact) / abs(exact)


def test_dielectric_slab_image_charge():
    e1, e2 = _slab_rel_err(0.5), _slab_rel_err(0.25)
    assert abs(e2) <= 4.1e-3 and math.log2(abs(e1) / abs(e2)) >= 1.8, (e1, e2)
