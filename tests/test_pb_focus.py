import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.pb.focus import focus_energy_kT, focus_levels, interpolate_shell
from jaxpbsa.pb.grid import GridSpec


def test_focus_levels_match_apbs_341_two_and_shifted_three_levels():
    # 来源: experiments/2026-12-01_jaxpbsa2_apbs_compare/ion_mgauto_probe/apbs.log
    # cglen=64, fglen=24 -> 2 层, h=1/0.375, center=(0)/1.5。
    two = focus_levels((64, 64, 64), (24, 24, 24), (0, 0, 0), (1.5, 0, 0), (65, 65, 65))
    assert len(two) == 2
    np.testing.assert_allclose([g.h for g in two], [1.0, 0.375], rtol=1e-14)
    np.testing.assert_allclose(two[0].center, [0, 0, 0], atol=1e-14)
    np.testing.assert_allclose(two[1].center, [1.5, 0, 0], atol=1e-14)
    # cglen=64, fglen=8 -> 3 层, h=1/0.3535533905932738/0.125。
    # 中间层先放 fine center=24, 超出粗盒 max=32, 平移到 20.68629150101524。
    three = focus_levels((64, 64, 64), (8, 8, 8), (0, 0, 0), (24, 0, 0), (65, 65, 65))
    assert len(three) == 3
    np.testing.assert_allclose([g.h for g in three], [1.0, 0.125 ** 0.5, 0.125], rtol=1e-14)
    np.testing.assert_allclose(three[1].center, [32 - 32 * 0.125 ** 0.5, 0, 0], rtol=1e-14)
    np.testing.assert_allclose(three[2].center, [24, 0, 0], atol=1e-14)


def test_focus_levels_rejects_finest_outside_coarse():
    with pytest.raises(ValueError, match="Finest|最细"):
        focus_levels((64, 64, 64), (8, 8, 8), (0, 0, 0), (29, 0, 0), (65, 65, 65))


def test_interpolate_shell_is_exact_on_affine_field():
    coarse = GridSpec(origin=(-2.0, -2.0, -2.0), shape=(9, 9, 9), h=1.0)
    fine = GridSpec(origin=(-0.7, -0.4, -0.2), shape=(9, 9, 9), h=0.5)
    ax = [coarse.origin[d] + np.arange(9) * coarse.h for d in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    a = np.array([0.3, -0.7, 1.1]); b = 2.3
    u = jnp.asarray(a[0] * X + a[1] * Y + a[2] * Z + b, jnp.float64)
    shell = np.asarray(interpolate_shell(u, coarse, fine))
    inside = np.zeros(fine.shape, bool); inside[1:-1, 1:-1, 1:-1] = True
    np.testing.assert_array_equal(shell[inside], 0.0)
    ax = [fine.origin[d] + np.arange(9) * fine.h for d in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    exact = a[0] * X + a[1] * Y + a[2] * Z + b
    np.testing.assert_allclose(shell[~inside], exact[~inside], rtol=0, atol=1e-12)


def test_interpolate_shell_rejects_off_mesh():
    coarse = GridSpec(origin=(0.0, 0.0, 0.0), shape=(5, 5, 5), h=1.0)
    fine = GridSpec(origin=(-1.0, 0.0, 0.0), shape=(5, 5, 5), h=1.0)
    with pytest.raises(ValueError, match="contained|contain|old|coarse"):
        interpolate_shell(jnp.ones(coarse.shape), coarse, fine)


def test_focus_energy_uses_previous_level_for_atoms_outside_fine_box():
    coarse = GridSpec(origin=(-4.0, -4.0, -4.0), shape=(9, 9, 9), h=1.0)
    fine = GridSpec(origin=(-1.0, -1.0, -1.0), shape=(5, 5, 5), h=0.5)
    coords = jnp.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], jnp.float64)
    q = jnp.asarray([1.0, 2.0], jnp.float64)
    u0 = jnp.full(coarse.shape, 10.0); u1 = jnp.full(fine.shape, 20.0)
    # 粗层 qf=30; 盒内原子替换为 20, 盒外保留 20; 线性能量取一半。
    assert float(focus_energy_kT([u0, u1], [coarse, fine], coords, q)) == 20.0


# ---- 审查修复 2026-12-02 ----
def test_reposition_rechecks_upper_end_after_lower_shift():
    """APBS nosh.c: 下端平移后重新检查上端; 两端都放不下时报 "Both ends"。"""
    from jaxpbsa.pb.focus import _reposition
    assert _reposition(0.0, 10.0, 0.0, 20.0, finest=False) == 0.0
    np.testing.assert_allclose(_reposition(-8.0, 10.0, 0.0, 20.0, finest=False), -5.0)  # 下端平移
    np.testing.assert_allclose(_reposition(8.0, 10.0, 0.0, 20.0, finest=False), 5.0)    # 上端平移
    with pytest.raises(ValueError, match="Both ends"):
        _reposition(-1.0, 30.0, 0.0, 20.0, finest=False)
    with pytest.raises(ValueError, match="Finest"):
        _reposition(-8.0, 10.0, 0.0, 20.0, finest=True)


def test_focus_levels_shift_up_from_lower_end():
    three = focus_levels((64, 64, 64), (8, 8, 8), (0, 0, 0), (-24, 0, 0), (65, 65, 65))
    np.testing.assert_allclose(three[1].center, [-(32 - 32 * 0.125 ** 0.5), 0, 0], rtol=1e-14)


def test_focus_energy_atom_on_upper_face_uses_boundary_value_like_apbs():
    """Vpmg_qfEnergyPoint: 恰在上界面时 ceil = floor = n−1 仍有效, 取边界节点值;
    extEnergy: 坐标 > partMax 才算盒外, 所以盒面上的原子归当前层。"""
    coarse = GridSpec(origin=(-4.0, -4.0, -4.0), shape=(9, 9, 9), h=1.0)
    fine = GridSpec(origin=(-1.0, -1.0, -1.0), shape=(5, 5, 5), h=0.5)
    coords = jnp.asarray([[1.0, 0.0, 0.0]], jnp.float64)  # 细网格 x 上界面
    q = jnp.asarray([1.0], jnp.float64)
    u0 = jnp.full(coarse.shape, 10.0); u1 = jnp.full(fine.shape, 20.0)
    assert float(focus_energy_kT([u0, u1], [coarse, fine], coords, q)) == 10.0
