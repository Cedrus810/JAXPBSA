import numpy as np
import pytest

from jaxpbsa.apbs.maps import faces_from_apbs, grid_from_dx, rho_from_apbs
from jaxpbsa.formats.dx import DXGrid


def _dx(shape, origin, h, fill):
    return DXGrid(np.fromfunction(fill, shape), origin, (h, h, h))


def test_face_maps_drop_outer_layer_and_check_half_offset():
    shape, h, o = (5, 4, 3), 0.5, (-1.0, -0.75, -0.5)
    pot = _dx(shape, o, h, lambda i, j, k: 0 * i)
    g = grid_from_dx(pot)
    assert g.shape == shape and g.h == h and g.origin == o
    dx_ = _dx(shape, (o[0] + h / 2, o[1], o[2]), h, lambda i, j, k: 100 * i + 10 * j + k)
    dy_ = _dx(shape, (o[0], o[1] + h / 2, o[2]), h, lambda i, j, k: 100 * i + 10 * j + k)
    dz_ = _dx(shape, (o[0], o[1], o[2] + h / 2), h, lambda i, j, k: 100 * i + 10 * j + k)
    ex, ey, ez = faces_from_apbs(dx_, dy_, dz_, g)
    assert ex.shape == (4, 4, 3) and ey.shape == (5, 3, 3) and ez.shape == (5, 4, 2)
    assert ex[3, 2, 1] == 321 and ey[4, 2, 1] == 421 and ez[4, 3, 1] == 431


def test_face_map_without_half_offset_is_rejected():
    shape, h, o = (5, 4, 3), 0.5, (0.0, 0.0, 0.0)
    g = grid_from_dx(_dx(shape, o, h, lambda i, j, k: 0 * i))
    same = _dx(shape, o, h, lambda i, j, k: 0 * i + 1)
    with pytest.raises(ValueError, match="dielx"):
        faces_from_apbs(same, same, same, g)


def test_unequal_spacing_grid_is_rejected():
    with pytest.raises(ValueError, match="间距"):
        grid_from_dx(DXGrid(np.zeros((3, 3, 3)), (0, 0, 0), (0.5, 0.5, 0.4)))


def test_rho_requires_same_grid():
    g = grid_from_dx(_dx((3, 3, 3), (0, 0, 0), 1.0, lambda i, j, k: 0 * i))
    ok = _dx((3, 3, 3), (0, 0, 0), 1.0, lambda i, j, k: i + j + k)
    np.testing.assert_array_equal(rho_from_apbs(ok, g), ok.data)
    with pytest.raises(ValueError, match="charge"):
        rho_from_apbs(_dx((3, 3, 3), (0.5, 0, 0), 1.0, lambda i, j, k: 0 * i), g)
