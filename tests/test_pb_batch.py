import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.pb import PBParams
from jaxpbsa.pb import batch as batch_mod
from jaxpbsa.pb.batch import plan_batches, solve_potential_batch
from jaxpbsa.pb.grid import make_grid
from jaxpbsa.pb.surface import build_maps
from jaxpbsa.pb.standalone import solve_potential


P = PBParams(eps_in=1.0, eps_out=78.54, ionic_strength_M=0.0,
             swin=0.0, tol=1e-10, max_iter=5000)


@pytest.fixture(autouse=True)
def clear_batch_compile_cache():
    batch_mod._SOLVER_CACHE.clear()
    yield
    batch_mod._SOLVER_CACHE.clear()


def _case(shift=0.0):
    c = np.array([[0.21, -0.13, 0.05], [1.9, 0.4, -0.3]], dtype=np.float64) + shift
    return c, np.array([0.7, -0.4]), np.array([1.8, 1.6])


def test_plan_batches_groups_shape_dtype_and_capacity():
    c1, _, _ = _case()
    c2, _, _ = _case([0.13, 0.17, -0.11])
    groups = plan_batches([c1, c2], h=0.5, padding=8.0, dtype=jnp.float64)
    assert len(groups) == 1
    g = groups[0]
    assert g.members == (0, 1) and g.n_cap == 64
    assert g.grid.shape == make_grid(c1, 0.5, padding=8.0).shape
    assert g.origins[0] != g.origins[1]


@pytest.mark.parametrize("boundary", ["zero", "dh_netcharge"])
def test_batch_matches_individual_grids_with_one_compile_per_group(boundary):
    """同组不同原点的分子平移到公共原点后合批, 只编译一次 (设计稿 §1.3)。
    容差依据: 平移只改变舍入。独立入口的壳层值按全局精度 fp32 计算 (assemble.make_statics 的
    dt, 现有行为不改), fp32 相对舍入 ~6e-8; 2026-12-03 实测 dh_netcharge 壳层绝对差 1.5e-8、
    全场相对差 1.7e-11, zero 边界 1.2e-16 (experiments/2026-12-03_jaxpbsa2_accept/)。
    取 1e-7 × 峰值 (fp32 舍入量级), 迭代数要求相同。"""
    cases = [_case(), _case([0.13, 0.17, -0.11]), _case([-0.07, 0.19, 0.05])]
    coords = [x[0] for x in cases]
    q = [x[1] for x in cases]
    r = [x[2] for x in cases]
    batch = solve_potential_batch(coords, q, r, 0.5, P, padding=8.0,
                                  boundary=boundary, dtype=jnp.float64)
    for i, (c, qq, rr) in enumerate(cases):
        grid = make_grid(c, 0.5, padding=8.0)
        single = solve_potential(jnp.asarray(c), jnp.asarray(qq), jnp.asarray(rr),
                                 grid, P, boundary=boundary)
        got = batch[i]
        peak = float(np.max(np.abs(np.asarray(single["u"]))))
        np.testing.assert_allclose(got["u"], np.asarray(single["u"]), rtol=0, atol=1e-7 * peak)
        np.testing.assert_allclose(got["atom_potential"], np.asarray(single["atom_potential"]),
                                   rtol=0, atol=1e-7 * peak)
        np.testing.assert_allclose(got["energy_kT"], float(single["energy_kT"]), rtol=1e-7)
        for key in ("iters", "converged", "n_atoms_outside"):
            assert got[key] == single[key], (i, key, got[key], single[key])
        np.testing.assert_allclose(got["charge_assigned"], float(single["charge_assigned"]), rtol=1e-7)
        assert got["n_physical"] == len(c) and got["n_padding"] == 64 - len(c)
        assert got["grid_origin"] == list(grid.origin)  # 报告分子自己的网格原点
        assert got["compile_count"] == 1                # 三个不同原点, 一次编译


def test_second_identical_group_call_has_zero_new_compilations():
    c1, q1, r1 = _case()
    c2, q2, r2 = _case([0.13, 0.17, -0.11])
    first = solve_potential_batch([c1, c2], [q1, q2], [r1, r2], 0.5, P,
                                  padding=8.0, boundary="zero", dtype=jnp.float64)
    second = solve_potential_batch([c1, c2], [q1, q2], [r1, r2], 0.5, P,
                                   padding=8.0, boundary="zero", dtype=jnp.float64)
    assert first[0]["compile_count"] == 1  # 两个不同原点平移到公共原点, 一次编译
    assert second[0]["compile_count"] == 0
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a["u"], b["u"])


def test_chunked_vmap_and_group_max_radius_match_individual_solves():
    c1, q1, r1 = _case()
    # Same bounding box -> same grid origin, but different radii/order.  The
    # group uses max(r1)=1.8 for static offsets; the second molecule must still
    # match its own standalone solve with max radius 1.2.
    c2 = c1[::-1].copy()
    q2 = q1[::-1].copy()
    r2 = np.array([1.2, 1.0])
    out = solve_potential_batch([c1, c2], [q1, q2], [r1, r2], 0.5, P,
                                padding=8.0, boundary="dh_netcharge",
                                dtype=jnp.float64, chunk=2)
    assert out[0]["grid_origin"] == out[1]["grid_origin"]
    assert out[0]["compile_count"] == 1
    for got, c, q, r in zip(out, [c1, c2], [q1, q2], [r1, r2]):
        single = solve_potential(jnp.asarray(c), jnp.asarray(q), jnp.asarray(r),
                                 make_grid(c, 0.5, padding=8.0), P,
                                 boundary="dh_netcharge")
        np.testing.assert_array_equal(got["u"], np.asarray(single["u"]))
        assert got["iters"] == single["iters"]
        assert got["energy_kT"] == single["energy_kT"]


def test_padding_does_not_change_potential_or_dielectric_maps():
    c, q, r = _case()
    a = solve_potential_batch([c], [q], [r], 0.5, P, padding=8.0,
                              boundary="zero", dtype=jnp.float64,
                              cap_multiple=1)[0]
    b = solve_potential_batch([c], [q], [r], 0.5, P, padding=8.0,
                              boundary="zero", dtype=jnp.float64,
                              cap_multiple=64)[0]
    np.testing.assert_array_equal(a["u"], b["u"])
    np.testing.assert_array_equal(a["atom_potential"], b["atom_potential"])
    assert a["energy_kT"] == b["energy_kT"]

    grid = make_grid(c, 0.5, padding=8.0)
    base = build_maps(jnp.asarray(c), jnp.asarray(r), grid, P.eps_in, P.eps_out,
                      P.probe_radius, P.ion_radius, 0.0)
    far = np.asarray(grid.origin) - 1.0e4
    cp = np.concatenate([c, far[None]])
    rp = np.concatenate([r, [0.0]])
    padded = build_maps(jnp.asarray(cp), jnp.asarray(rp), grid, P.eps_in, P.eps_out,
                        P.probe_radius, P.ion_radius, 0.0)
    for key in ("eps", "eps_x", "eps_y", "eps_z", "kbar2", "ses"):
        np.testing.assert_array_equal(np.asarray(base[key]), np.asarray(padded[key]))


def test_physical_zero_charge_atom_still_shapes_dielectric():
    c, q, r = _case()
    extra = np.array([[0.9, 0.1, 0.0]])
    c2 = np.concatenate([c, extra])
    q2 = np.concatenate([q, [0.0]])
    r2 = np.concatenate([r, [1.7]])
    out = solve_potential_batch([c, c2], [q, q2], [r, r2], 0.5, P,
                                padding=8.0, boundary="zero", dtype=jnp.float64)
    assert out[0]["grid_origin"] == out[1]["grid_origin"]
    assert not np.array_equal(out[0]["u"], out[1]["u"])
    assert out[1]["charge_input"] == out[0]["charge_input"]
