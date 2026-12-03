import numpy as np
import pytest

from jaxpbsa.formats.pqr import read_pqr, write_pqr


def test_pqr_with_and_without_chain(tmp_path):
    p = tmp_path / "a.pqr"
    p.write_text(
        "REMARK test\n"
        "ATOM      1  N   ALA A   1      -1.000   2.500  -3.250  0.1414 1.8240\n"
        "ATOM      2  CA  ALA     1       0.000  -0.000   0.000  0.0000 1.9080\n"
        "HETATM99999  O   HOH   200     -10.125 -20.250 -30.500 -0.8340 1.6612\n"
        "TER\nEND\n")
    a = read_pqr(p)
    np.testing.assert_allclose(a.coords[0], [-1.0, 2.5, -3.25])
    np.testing.assert_allclose(a.charges, [0.1414, 0.0, -0.834])
    np.testing.assert_allclose(a.radii, [1.824, 1.908, 1.6612])
    assert a.chain_ids == ("A", "", "")
    assert a.atom_names[2] == "O"


def test_pqr_bad_record_reports_line(tmp_path):
    p = tmp_path / "b.pqr"
    p.write_text("ATOM      1  N   ALA A   1      -1.000   2.500  x.xxx  0.1414 1.8240\n")
    with pytest.raises(ValueError, match=r"b.pqr:1"):
        read_pqr(p)


def test_pqr_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    c = rng.normal(0, 30, (5, 3))
    q = rng.normal(0, 0.5, 5)
    r = rng.uniform(1, 2, 5)
    write_pqr(tmp_path / "c.pqr", c, q, r)
    a = read_pqr(tmp_path / "c.pqr")
    np.testing.assert_allclose(a.coords, c, atol=1e-6)
    np.testing.assert_allclose(a.charges, q, atol=1e-6)
    np.testing.assert_allclose(a.radii, r, atol=1e-6)


from jaxpbsa.formats.dx import read_dx, write_dx


def test_dx_roundtrip_rectangular_z_fastest(tmp_path):
    data = np.arange(3 * 4 * 5, dtype=np.float64).reshape(3, 4, 5) * 0.37 - 2.0
    write_dx(tmp_path / "g.dx", data, origin=(-1.0, 2.0, 3.5), delta=(0.5, 0.5, 0.5))
    g = read_dx(tmp_path / "g.dx")
    assert g.data.shape == (3, 4, 5)
    np.testing.assert_allclose(g.data, data, rtol=1e-12, atol=0)
    assert g.origin == (-1.0, 2.0, 3.5) and g.delta == (0.5, 0.5, 0.5)
    body = (tmp_path / "g.dx").read_text().split("data follows")[1].split()
    np.testing.assert_allclose([float(v) for v in body[:3]], data[0, 0, :3])  # z 最快


def test_dx_count_mismatch_is_an_error(tmp_path):
    p = tmp_path / "bad.dx"
    p.write_text("object 1 class gridpositions counts 2 2 2\norigin 0 0 0\n"
                 "delta 1 0 0\ndelta 0 1 0\ndelta 0 0 1\n"
                 "object 2 class gridconnections counts 2 2 2\n"
                 "object 3 class array type double rank 0 items 8 data follows\n"
                 "1 2 3\n4 5 6\n7\n")
    with pytest.raises(ValueError, match="8"):
        read_dx(p)
