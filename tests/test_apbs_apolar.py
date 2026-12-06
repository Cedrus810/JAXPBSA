"""APBS APOLAR (计划 docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-apolar.md Task E1)。"""
import math

import numpy as np
import pytest

from jaxpbsa.apbs import apolar
from jaxpbsa.apbs.input import ApbsInputError, parse_apbs_input, unsupported_phase1
from jaxpbsa.apbs.run import run_input
from jaxpbsa.apbs.surface_mol import ref_sphere
from jaxpbsa.formats.pqr import write_pqr

APOL = """read
    mol pqr m.pqr
end
apolar name np
    bconc 0.0
    dpos 0.2
    gamma 0.0226778
    grid 0.5 0.5 0.5
    mol 1
    press 0.2394
    sdens 10.0
    srad 1.4
    srfm sacc
    swin 0.5
    temp 298.15
    calcenergy total
    calcforce no
end
print apolEnergy np end
quit
"""


def test_parse_and_required_keys():
    inp = parse_apbs_input(APOL)
    assert len(inp.apolars) == 1 and inp.apolars[0].name == "np"
    assert unsupported_phase1(inp) == []
    msgs = unsupported_phase1(parse_apbs_input(APOL.replace("    dpos 0.2\n", "")))
    assert any("缺 dpos" in m for m in msgs)
    with pytest.raises(ApbsInputError, match="sacc"):
        parse_apbs_input(APOL.replace("srfm sacc", "srfm mol"))
    with pytest.raises(ApbsInputError, match="name"):
        parse_apbs_input(APOL.replace("apolar name np", "apolar"))
    msgs = unsupported_phase1(parse_apbs_input(APOL.replace("bconc 0.0", "bconc 0.033428")))
    assert any("read parm" in m for m in msgs)


def test_single_sphere_sasa_is_full_area():
    c = np.array([[0.1, 0.2, 0.3]])
    r = np.array([1.7])
    ref = ref_sphere(apolar.apolar_ref_npts(r, 1.4, 0.2, 10.0))
    a = apolar.atom_sasa(c, r, 1.4, ref)
    assert a[0] == pytest.approx(4 * math.pi * 3.1 ** 2, rel=1e-14)


def test_two_spheres_occlude_each_other_symmetrically():
    c = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    r = np.array([1.5, 1.5])
    ref = ref_sphere(apolar.apolar_ref_npts(r, 1.4, 0.2, 10.0))
    a = apolar.atom_sasa(c, r, 1.4, ref)
    full = 4 * math.pi * 2.9 ** 2
    assert 0.3 * full < a[0] < full and a[0] == pytest.approx(a[1], rel=0.05)
    # 解析: 球冠被遮 (两 SAS 球半径 2.9, 间距 2) → 每球剩 1 − (1 − 1/2.9)/2 的面积
    exact = full * (1 - (1 - 1.0 / 2.9) / 2)
    assert a[0] == pytest.approx(exact, rel=0.02)   # 参考球离散 (sdens 10) 的量级


def test_sav_single_sphere_converges_to_ball_volume():
    c = np.array([[0.1, 0.2, 0.3]])
    r = np.array([1.7])
    exact = 4.0 / 3.0 * math.pi * 3.1 ** 3
    errs = [abs(apolar.total_sav(c, r, 1.4, (h, h, h), 1.8) / exact - 1.0) for h in (0.5, 0.25)]
    print("SAV rel err h=0.5/0.25:", errs)
    assert errs[1] < errs[0] < 0.05


def test_clist_domain_and_axis_points():
    lo, hi = apolar.clist_domain(np.array([[0.0, 1.0, 2.0], [3.0, -1.0, 0.0]]), np.array([1.0, 2.0]), 1.8)
    np.testing.assert_allclose(lo, [0.0 - 1.42 * 3.8, -1.0 - 1.42 * 3.8, 0.0 - 1.42 * 3.8])
    np.testing.assert_allclose(hi, [3.0 + 1.42 * 3.8, 1.0 + 1.42 * 3.8, 2.0 + 1.42 * 3.8])
    xs, w = apolar._axis_points(0.0, 1.0, 0.25)
    np.testing.assert_array_equal(xs, [0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_array_equal(w, [0.5, 1, 1, 1, 0.5])


def test_wca_int_truncation_window():
    # pos = −0.3: int(−14.3) = −14 (向零截断), int(13.7) = 13 —— 积分窗口不对称
    c = np.array([[-0.3, 0.0, 0.0]])
    e = apolar.wca_energy_atoms(c, np.array([1.5]), np.array([0.5]), 1.4, 0.033428, (0.5, 0.5, 0.5),
                                1.7683, 0.6363864)
    assert e[0] < 0.0


def test_run_input_apolar_energy_and_print(tmp_path):
    c = np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]])
    write_pqr(tmp_path / "m.pqr", c, [1.0, -0.5], [2.0, 1.7])
    (tmp_path / "a.in").write_text(APOL)
    res = run_input(tmp_path / "a.in")
    a = res[-1]
    assert a["apolar"] and a["energy_kJ_mol"] == pytest.approx(
        0.0226778 * a["sasa_A2"] + 0.2394 * a["sav_A3"])
    assert a["prints"][0]["energy_kJ_mol"] == a["energy_kJ_mol"]


# ---- E2: read parm flat 与 WCA ----
def test_vparam_flat_lookup_rules(tmp_path):
    from jaxpbsa.formats.vparam import read_vparam_flat
    (tmp_path / "p.dat").write_text("# c\nALA CA 0.1 1.9 0.45  # x\nala cb -0.2 1.9 0.46\n"
                                    "GLY CA 0.0 1.9 0.4\nALA N -0.4 1.8 0.7\nWAT OW 0 1.7683 0.6363864\n")
    prm = read_vparam_flat(tmp_path / "p.dat")
    assert prm.get("ala", "Cb").charge == -0.2          # 不分大小写
    assert prm.get("ALA", "N") is None                  # 只查第一个 ALA 组 (vparam.c getResData)
    assert prm.get("WAT", "OW").radius == 1.7683


def test_parm_overrides_pqr_and_wca_runs(tmp_path):
    from jaxpbsa.formats.vparam import read_vparam_flat
    (tmp_path / "p.dat").write_text("ALA CA 0.1 1.9 0.4577296\nALA CB -0.2 1.9 0.4577296\n"
                                    "WAT OW 0 1.7683 0.6363864\n")
    (tmp_path / "m.pqr").write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  9.0 9.0\n"
        "ATOM      2  CB  ALA A   1       1.530   0.000   0.000  9.0 9.0\n")
    txt = (APOL.replace("bconc 0.0", "bconc 0.033428")
           .replace("read\n    mol pqr m.pqr\nend", "read\n    mol pqr m.pqr\n    parm flat p.dat\nend"))
    (tmp_path / "a.in").write_text(txt)
    assert unsupported_phase1(parse_apbs_input(txt)) == []
    a = run_input(tmp_path / "a.in")[-1]
    assert a["wca_kJ_mol"] < 0 and len(a["wca_atom_kJ_mol"]) == 2
    # 半径来自参数文件 (1.9), 不是 PQR 的 9.0: SASA 远小于 R=9 的球面
    assert a["sasa_A2"] < 2 * 4 * math.pi * (1.9 + 1.4) ** 2
    (tmp_path / "m.pqr").write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  9.0 9.0\n"
        "ATOM      2  XX  ALA A   1       1.530   0.000   0.000  9.0 9.0\n")
    with pytest.raises(ValueError, match="找不到原子 XX"):
        run_input(tmp_path / "a.in")


# ---- E3: APOLAR 力 ----
def test_apolar_force_terms_basic_properties():
    c = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    r = np.array([1.5, 1.5])
    ref = ref_sphere(apolar.apolar_ref_npts(r, 1.4, 0.2, 10.0))
    # 孤立原子: 自身 SASA 与位置无关 → dSASA = 0
    one = apolar.atom_dsasa(c[:1], r[:1], 1.4, ref, 0.2)
    assert np.all(one == 0.0)
    d = apolar.atom_dsasa(c, r, 1.4, ref, 0.2)
    # 原子 0 向 +x (靠近原子 1) 被遮更多 → 自身 SASA 减小, 原子 1 反之。参考球点从 φ=0 (+x) 起排,
    # 不关于 x 镜像对称, 离散计数的差分两侧不严格相反 (实测 −9.53 / +10.68), 只检查符号
    assert d[0, 0] < 0 < d[1, 0]
    sv = apolar.atom_dsav(c, r, 1.4, ref)
    # 可及点的位移和指向远离邻居一侧 → 原子 0 为 −x, 原子 1 为 +x
    assert sv[0, 0] < 0 < sv[1, 0]


def test_run_input_apolar_forces_and_print(tmp_path):
    (tmp_path / "p.dat").write_text("ALA CA 0.1 1.9 0.4577296\nALA CB -0.2 1.9 0.4577296\n"
                                    "WAT OW 0 1.7683 0.6363864\n")
    (tmp_path / "m.pqr").write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  9.0 9.0\n"
        "ATOM      2  CB  ALA A   1       1.530   0.000   0.000  9.0 9.0\n")
    txt = (APOL.replace("bconc 0.0", "bconc 0.033428").replace("calcforce no", "calcforce comps")
           .replace("read\n    mol pqr m.pqr\nend", "read\n    mol pqr m.pqr\n    parm flat p.dat\nend")
           .replace("print apolEnergy np end", "print apolEnergy np end\nprint apolForce np end"))
    (tmp_path / "a.in").write_text(txt)
    assert unsupported_phase1(parse_apbs_input(txt)) == []
    res = run_input(tmp_path / "a.in")[-1]
    f = res["apolar_force"]
    pr = res["prints"][1]["force_kJ_mol_A"]
    np.testing.assert_allclose(pr["tot"], np.asarray(f["sasa"]) + np.asarray(f["sav"]) + np.asarray(f["wca"]))
    want = -(0.0226778 * np.asarray(f["sasa"]) + 0.2394 * np.asarray(f["sav"]) + 0.033428 * np.asarray(f["wca"]))
    np.testing.assert_allclose(f["tot_comps_print"], want)
