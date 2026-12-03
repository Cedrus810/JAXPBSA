import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.pb.multigrid import prolong


def _prolong_axis_scatter_reference(c, axis):
    c = jnp.moveaxis(c, axis, -1)
    out = jnp.zeros(c.shape[:-1] + (2 * c.shape[-1] - 1,), c.dtype)
    out = out.at[..., ::2].set(c).at[..., 1::2].set(0.5 * (c[..., :-1] + c[..., 1:]))
    return jnp.moveaxis(out, -1, axis)


def _prolong_scatter_reference(e):
    for axis in (-3, -2, -1):
        e = _prolong_axis_scatter_reference(e, axis)
    return e


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("batch_shape", [(), (2,)])
@pytest.mark.parametrize("coarse_shape", [(1, 1, 1), (2, 3, 4), (3, 2, 5)])
def test_prolong_interleave_is_bitwise_equal_to_scatter(dtype, batch_shape, coarse_shape):
    shape = batch_shape + coarse_shape
    x = jax.random.normal(jax.random.PRNGKey(17), shape, dtype)
    got = jax.jit(prolong)(x)
    ref = jax.jit(_prolong_scatter_reference)(x)
    assert got.shape == batch_shape + tuple(2 * n - 1 for n in coarse_shape)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


# ---- 粗层尾部稠密化 (设计稿 docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md §2.7) ----

def _jump_levels(n=33, dtype=jnp.float64):
    """球内 ε=1、球外 ε=80 (生产的 1:80 跳跃), 球外 κ̄²>0。"""
    from jaxpbsa.pb.multigrid import build_levels
    h = 0.5
    x = (jnp.arange(n, dtype=dtype) - (n - 1) / 2) * h
    X, Y, Z = jnp.meshgrid(x, x, x, indexing="ij")
    inside = X ** 2 + Y ** 2 + Z ** 2 < 4.0 ** 2
    eps_node = jnp.where(inside, 1.0, 80.0).astype(dtype)
    ex = 0.5 * (eps_node[1:] + eps_node[:-1])
    ey = 0.5 * (eps_node[:, 1:] + eps_node[:, :-1])
    ez = 0.5 * (eps_node[:, :, 1:] + eps_node[:, :, :-1])
    k2 = jnp.where(inside, 0.0, 80.0 * 0.0157).astype(dtype)
    return build_levels(ex, ey, ez, k2, h)


def test_dense_tail_equals_sweeps_tail_fp64():
    """同一线性映射, 只差求和次序。容差依据: fp64 u=1.1e-16, 稠密乘每个输出 ≤343 项,
    γ_343 ≈ 3.8e-14; 取 1e-12 × 峰值。2026-12-03 GPU 实测 S4 三体系 ≤ 4.5e-16。"""
    from jaxpbsa.pb.multigrid import build_dense_tail, v_cycle
    lv = _jump_levels()
    k, cols = build_dense_tail(lv, max_n=1024)
    assert k == 2 and cols.shape == (343, 343)          # 33 -> 17 -> 9 (内点 7³) -> 5
    r = jax.random.normal(jax.random.PRNGKey(3), lv[0]["kbar2"].shape, jnp.float64) * lv[0]["mask"]
    zs = v_cycle(lv, jnp.zeros_like(r), r)
    zd = v_cycle(lv, jnp.zeros_like(r), r, dense=(k, cols))
    err = float(jnp.max(jnp.abs(zd - zs)) / jnp.max(jnp.abs(zs)))
    assert err < 1e-12, err


def test_dense_tail_without_fitting_level_keeps_sweeps_bitwise():
    from jaxpbsa.pb.multigrid import build_dense_tail, make_preconditioner
    lv = _jump_levels()
    assert build_dense_tail(lv, max_n=1) is None
    r = jax.random.normal(jax.random.PRNGKey(5), lv[0]["kbar2"].shape, jnp.float64) * lv[0]["mask"]
    a = make_preconditioner(lv)(r)
    b = make_preconditioner(lv, coarse="dense", dense_max_n=1)(r)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    with pytest.raises(ValueError):
        make_preconditioner(lv, coarse="cuda")


def test_solve_state_dense_coarse_matches_sweeps():
    """容差依据同 test_pb_single_state: 两个解都在 cond·tol 内, tol=1e-10、cond~1e3 → 1e-6。"""
    from jaxpbsa.pb.grid import GridSpec
    from jaxpbsa.pb.single_state import PBProblem, SolveConfig, solve_state
    lv = _jump_levels()
    n = 33
    grid = GridSpec(origin=(-8.0,) * 3, shape=(n, n, n), h=0.5)
    b = jnp.zeros((n, n, n), jnp.float64).at[16, 16, 16].set(1.0).at[14, 17, 15].set(-0.5)
    prob = PBProblem(b, lv[0]["eps_x"], lv[0]["eps_y"], lv[0]["eps_z"], lv[0]["kbar2"],
                     jnp.zeros((n, n, n), jnp.float64))
    cfg = SolveConfig(tol=1e-10, use_mg=True)
    s = solve_state(prob, grid, cfg)
    d = solve_state(prob, grid, SolveConfig(tol=1e-10, use_mg=True, mg_coarse="dense"))
    assert bool(s.converged) and bool(d.converged)
    err = float(jnp.max(jnp.abs(d.u - s.u)) / jnp.max(jnp.abs(s.u)))
    assert err < 1e-6, err
    print("iters sweeps/dense", int(s.iters), int(d.iters), "err", err)
