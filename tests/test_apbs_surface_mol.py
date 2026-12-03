import numpy as np
import pytest

from jaxpbsa.apbs.surface_mol import ref_sphere, ref_sphere_npts, sas_points


@pytest.mark.parametrize("rmax,expect", [(2.0, 1936), (1.8, 1740)])
def test_ref_sphere_point_counts_match_apbs_341_logs(rmax, expect):
    # 依据: experiments/2026-12-01_jaxpbsa2_apbs_compare/{ion,dipole}_fixed/io.mc
    # "Using N-point reference sphere"; srad 1.4, 无盐, sdens 10
    n = ref_sphere_npts(np.array([rmax]), 1.4, 0.0, 10.0)
    assert ref_sphere(n).shape == (expect, 3)


def test_ref_sphere_is_on_unit_sphere():
    p = ref_sphere(500)
    np.testing.assert_allclose(np.linalg.norm(p, axis=1), 1.0, atol=1e-12)


def test_isolated_atom_keeps_all_points_and_buried_point_is_dropped():
    ref = ref_sphere(200)
    one = sas_points(np.zeros((1, 3)), np.array([1.5]), 1.4, ref)
    assert one.shape[0] == ref.shape[0]
    two = sas_points(np.array([[0.0, 0, 0], [1.0, 0, 0]]), np.array([1.5, 1.5]), 1.4, ref)
    assert two.shape[0] < 2 * ref.shape[0]
    d = np.linalg.norm(two[:, None, :] - np.array([[0.0, 0, 0], [1.0, 0, 0]])[None], axis=-1)
    assert np.all(d >= 2.9 - 1e-12)  # 每个可及点到两个原子都不小于 r + srad


from jaxpbsa.apbs.surface_mol import ion_access_apbs, mol_faces_apbs
from jaxpbsa.pb.grid import GridSpec


def _grid(n=33, h=0.5):
    return GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)


def test_zero_probe_gives_vdw_faces_exactly():
    g = _grid()
    c, r = np.array([[0.13, 0.07, 0.21]]), np.array([2.0])
    ex, ey, ez = mol_faces_apbs(c, r, g, 1.0, 78.54, 0.0, 10.0)
    ax = g.origin[0] + np.arange(33) * g.h
    X, Y, Z = np.meshgrid(ax + g.h / 2, ax, ax, indexing="ij")
    inside = (X - 0.13) ** 2 + (Y - 0.07) ** 2 + (Z - 0.21) ** 2 <= 4.0
    assert np.array_equal(ex == 1.0, inside)
    assert ex.shape == ey.shape == ez.shape == (33, 33, 33)


def test_isolated_atom_with_probe_is_close_to_vdw():
    """孤立原子: 探针回滚后应近似回到 vdW 球; 差异只来自 SAS 点采样间距 (sdens 10 → ~0.3 Å)。"""
    g = _grid()
    c, r = np.array([[0.13, 0.07, 0.21]]), np.array([2.0])
    ex, _, _ = mol_faces_apbs(c, r, g, 1.0, 78.54, 1.4, 10.0)
    ax = g.origin[0] + np.arange(33) * g.h
    X, Y, Z = np.meshgrid(ax + g.h / 2, ax, ax, indexing="ij")
    d = np.sqrt((X - 0.13) ** 2 + (Y - 0.07) ** 2 + (Z - 0.21) ** 2)
    assert np.all(ex[d <= 1.7] == 1.0) and np.all(ex[d >= 2.3] == 78.54)


def test_ion_access_is_inflated_vdw_and_zero_without_salt():
    g = _grid()
    c, r = np.array([[0.13, 0.07, 0.21]]), np.array([2.0])
    assert np.all(ion_access_apbs(c, r, g, 2.0, 0.0) == 0.0)
    k = ion_access_apbs(c, r, g, 2.0, 0.15)
    ax = g.origin[0] + np.arange(33) * g.h
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    excl = (X - 0.13) ** 2 + (Y - 0.07) ** 2 + (Z - 0.21) ** 2 <= 16.0
    assert np.array_equal(k == 0.0, excl)


# ---- Phase 3 Task 3.3: srfm smol (Bruccoleri 9 点调和平均, vpmg.c fillcoCoefMolDielSmooth) ----
def _smooth_reference(ex, ey, ez):
    """逐行照搬快照 vpmg.c:4628-4750 的循环 (测试用参考实现)。"""
    a1, a2, a3 = 1.0 / ex, 1.0 / ey, 1.0 / ez
    nx, ny, nz = ex.shape
    ox, oy, oz = np.empty_like(ex), np.empty_like(ey), np.empty_like(ez)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                f = a1[i, j, k] + a2[i, j, k] + a3[i, j, k]; n = 3
                if j > 0: f += a2[i, j - 1, k]; n += 1
                if k > 0: f += a3[i, j, k - 1]; n += 1
                if i < nx - 1:
                    f += a2[i + 1, j, k]; f += a3[i + 1, j, k]; n += 2
                    if j > 0: f += a2[i + 1, j - 1, k]; n += 1
                    if k > 0: f += a3[i + 1, j, k - 1]; n += 1
                ox[i, j, k] = n / f
                f = a2[i, j, k] + a1[i, j, k] + a3[i, j, k]; n = 3
                if i > 0: f += a1[i - 1, j, k]; n += 1
                if k > 0: f += a3[i, j, k - 1]; n += 1
                if j < ny - 1:
                    f += a1[i, j + 1, k]; f += a3[i, j + 1, k]; n += 2
                    if i > 0: f += a1[i - 1, j + 1, k]; n += 1
                    if k > 0: f += a3[i, j + 1, k - 1]; n += 1
                oy[i, j, k] = n / f
                f = a3[i, j, k] + a1[i, j, k] + a2[i, j, k]; n = 3
                if i > 0: f += a1[i - 1, j, k]; n += 1
                if j > 0: f += a2[i, j - 1, k]; n += 1
                if k < nz - 1:
                    f += a1[i, j, k + 1]; f += a2[i, j, k + 1]; n += 2
                    if i > 0: f += a1[i - 1, j, k + 1]; n += 1
                    if j > 0: f += a2[i, j - 1, k + 1]; n += 1
                oz[i, j, k] = n / f
    return ox, oy, oz


def test_smol_smoothing_matches_apbs_loop_bitwise():
    from jaxpbsa.apbs.surface_mol import smol_smooth
    rng = np.random.default_rng(3)
    faces = [np.where(rng.random((5, 4, 6)) < 0.5, 2.0, 78.54) for _ in range(3)]
    got = smol_smooth(*faces)
    want = _smooth_reference(*faces)
    for g, w in zip(got, want):
        assert np.array_equal(g, w)


def test_smol_keeps_uniform_dielectric():
    from jaxpbsa.apbs.surface_mol import smol_smooth
    f = np.full((4, 4, 4), 78.54)
    for g in smol_smooth(f, f, f):
        np.testing.assert_allclose(g, 78.54, rtol=1e-14)


def test_tie_on_sphere_boundary_follows_apbs_grid_frame_arithmetic():
    """APBS markSphere 在网格坐标系里算 (pos − h·i)², pos = x − xmin。
    原子恰在节点上、r + irad = 8h 时, 沿轴第 8 个节点 d² 恰为 16.0 → 判为排除。
    按绝对坐标算会多出 ~7e-15 而判为可及 (ion_apbsmol_salt0.15 实测 2 个节点)。"""
    g = GridSpec(origin=(-15.87, -15.93, -15.79), shape=(65, 65, 65), h=0.5)
    k = ion_access_apbs(np.array([[0.13, 0.07, 0.21]]), np.array([2.0]), g, 2.0, 0.15)
    assert k[40, 32, 32] == 0.0 and k[32, 32, 40] == 0.0
