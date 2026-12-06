import pytest

from jaxpbsa.apbs.input import ApbsInputError, parse_apbs_input, unsupported_phase1

OK = """
# minimal
read
    mol pqr ion.pqr
end
elec name solv
    mg-manual
    dime 65 65 65
    grid 0.5 0.5 0.5
    gcent mol 1
    mol 1
    lpbe
    bcfl zero
    pdie 1.0
    sdie 78.54
    chgm spl0
    srfm mol
    srad 1.4
    sdens 10.0
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce no
    write pot dx pot
end
quit
"""


def test_minimal_mg_manual_parses_and_is_supported():
    inp = parse_apbs_input(OK)
    e = inp.elecs[0]
    assert e.name == "solv" and e.method == "mg-manual" and e.dime == (65, 65, 65)
    assert e.gcent == ("mol", 1) and e.equation == "lpbe" and e.bcfl == "zero"
    assert e.writes[0].kind == "pot" and e.writes[0].stem == "pot"
    assert inp.reads[0].kind == "mol" and inp.reads[0].fmt == "pqr"
    assert unsupported_phase1(inp) == []


@pytest.mark.parametrize("line,needle", [
    ("bcfl focus", "bcfl"),
    ("ion charge 1 conc 0.15 radius 2.0", "ion"),
    ("temp 310.0", "temp"),
    ("calcforce total", "calcforce"),
    ("chgm spl3", "chgm"),
])
def test_unsupported_options_are_listed_with_block_and_line(line, needle):
    key = line.split()[0]
    lines = [l for l in OK.splitlines() if l.strip().split()[:1] != [key]]
    i = next(k for k, l in enumerate(lines) if l.strip() == "mg-manual")
    lines.insert(i + 1, "    " + line)
    msgs = unsupported_phase1(parse_apbs_input("\n".join(lines)))
    assert any(needle in m and "solv" in m and "行" in m for m in msgs), msgs


@pytest.mark.parametrize("chgm", ["spl2", "spl4"])
def test_bspline_charge_methods_are_supported(chgm):
    assert unsupported_phase1(parse_apbs_input(OK.replace("chgm spl0", f"chgm {chgm}"))) == []


@pytest.mark.parametrize("chgm", ["spl2", "spl4"])
def test_run_input_bspline_charge_and_energy(tmp_path, chgm):
    import jax.numpy as jnp
    from jaxpbsa.pb.charges import assign_density_bspline
    from jaxpbsa.pb.grid import GridSpec
    from jaxpbsa.pb.observables import state_energy_kT, state_energy_volume_kT
    c = np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]])
    q = np.array([1.0, -0.5]); r = np.array([2.0, 1.7])
    write_pqr(tmp_path / "m.pqr", c, q, r)
    txt = OK.replace("ion.pqr", "m.pqr").replace("dime 65 65 65", "dime 17 17 17")
    txt = txt.replace("chgm spl0", f"chgm {chgm}")
    txt = txt.replace("    write pot dx pot", "    write pot dx pot\n    write charge dx charge")
    (tmp_path / "in.in").write_text(txt)
    res = run_input(tmp_path / "in.in")[0]
    pot = read_dx(tmp_path / "pot.dx")
    rho = read_dx(tmp_path / "charge.dx")
    grid = GridSpec(origin=pot.origin, shape=pot.data.shape, h=pot.delta[0])
    want_rho = np.asarray(assign_density_bspline(jnp.asarray(c), jnp.asarray(q), grid, int(chgm[-1])))
    # write_dx uses 11 significant digits, so the round trip is not bitwise equal.
    np.testing.assert_allclose(rho.data, want_rho, rtol=1e-9, atol=1e-14)
    want_e = (state_energy_volume_kT(jnp.asarray(pot.data), jnp.asarray(rho.data), grid)
              if chgm == "spl2" else state_energy_kT(jnp.asarray(pot.data), jnp.asarray(c), jnp.asarray(q), grid))
    np.testing.assert_allclose(res["energy_kT"], float(want_e), rtol=1e-10, atol=1e-10)


def test_mg_auto_spl2_volume_partition_is_listed():
    auto = OK.replace("mg-manual", "mg-auto").replace("    grid 0.5 0.5 0.5\n", "")
    auto = auto.replace("    gcent mol 1\n", "    cglen 64 64 64\n    fglen 24 24 24\n"
                        "    cgcent 0 0 0\n    fgcent 0 0 0\n").replace("chgm spl0", "chgm spl2")
    msgs = unsupported_phase1(parse_apbs_input(auto))
    assert any("spl2" in m and "体积能量" in m for m in msgs)


def test_npbe_is_supported_for_mg_manual_and_listed_otherwise():
    # 2026-12-04 Phase 4.4 起 npbe (mg-manual) 已支持; 仍不支持: mg-auto、calcforce、calcenergy comps
    assert unsupported_phase1(parse_apbs_input(OK.replace("lpbe", "npbe"))) == []
    auto = OK.replace("lpbe", "npbe").replace("mg-manual", "mg-auto").replace(
        "    grid 0.5 0.5 0.5\n    gcent mol 1\n",
        "    cglen 40 40 40\n    fglen 20 20 20\n    cgcent 0 0 0\n    fgcent 0 0 0\n")
    assert any("npbe 目前只支持 mg-manual" in m for m in unsupported_phase1(parse_apbs_input(auto)))
    comps = OK.replace("lpbe", "npbe").replace("calcenergy total", "calcenergy comps")
    assert any("npbe + calcenergy comps" in m for m in unsupported_phase1(parse_apbs_input(comps)))


def test_run_input_npbe_salt_and_zero_salt(tmp_path):
    c = np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]])
    write_pqr(tmp_path / "m.pqr", c, [2.0, -0.5], [2.0, 1.7])
    base = _manual_and_dummy()[0].replace("ion.pqr", "m.pqr")
    (tmp_path / "lin.in").write_text(base)
    (tmp_path / "npbe0.in").write_text(base.replace("lpbe", "npbe"))
    (tmp_path / "npbe.in").write_text(base.replace("    lpbe\n", "    npbe\n" + _SALT))
    (tmp_path / "linsalt.in").write_text(base.replace("    lpbe\n", "    lpbe\n" + _SALT))
    lin = run_input(tmp_path / "lin.in", tol=1e-10)[0]
    z = run_input(tmp_path / "npbe0.in", tol=1e-10)[0]
    # 零盐 npbe = lpbe (APBS Vpmg_energy: 零盐 total = ½ qf)
    assert z["energy_kT"] == pytest.approx(lin["energy_kT"], rel=1e-12)
    n = run_input(tmp_path / "npbe.in", tol=1e-10)[0]
    ls = run_input(tmp_path / "linsalt.in", tol=1e-10)[0]
    assert n["converged"] and n["npbe"]["newton_converged"]
    assert n["npbe"]["total"] == pytest.approx(n["npbe"]["qf"] - n["npbe"]["diel"] - n["npbe"]["qm"])
    # npbe 与有盐 lpbe 不同但同量级 (精确数值由 APBS 对拍检验, 见对拍 README §14)
    assert n["energy_kT"] != ls["energy_kT"]
    assert abs(n["energy_kT"] - ls["energy_kT"]) < 0.1 * abs(ls["energy_kT"])


def test_unequal_spacing_is_listed():
    msgs = unsupported_phase1(parse_apbs_input(OK.replace("grid 0.5 0.5 0.5", "grid 0.5 0.5 0.4")))
    assert any("间距" in m for m in msgs)


def test_unknown_keyword_is_an_error_with_line():
    bad = OK.replace("srad 1.4", "sradius 1.4")
    with pytest.raises(ApbsInputError, match=r"第 \d+ 行.*sradius"):
        parse_apbs_input(bad)


import numpy as np

from jaxpbsa.apbs.run import run_input
from jaxpbsa.formats.dx import read_dx
from jaxpbsa.formats.pqr import write_pqr


def test_run_input_writes_pot_dx(tmp_path):
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    (tmp_path / "in.in").write_text(OK.replace("dime 65 65 65", "dime 33 33 33"))
    res = run_input(tmp_path / "in.in")
    assert res[0]["converged"] and res[0]["n_atoms_outside"] == 0
    g = read_dx(tmp_path / "pot.dx")
    assert g.data.shape == (33, 33, 33) and g.delta == (0.5, 0.5, 0.5)
    assert np.all(g.data[0] == 0.0) and g.data.max() > 0  # bcfl zero 壳层为 0, 正电荷附近为正
    assert any("srfm mol" in n for n in res[0]["model_notes"])
    assert not any("不声称等价" in n for n in res[0]["model_notes"])


# ---- Phase 3 Task 3.1: mg-dummy (只构图不求解) ----
_MAPS = ("    write pot dx pot\n    write charge dx charge\n    write dielx dx dielx\n"
         "    write diely dx diely\n    write dielz dx dielz")


def _manual_and_dummy():
    manual = OK.replace("dime 65 65 65", "dime 33 33 33").replace("    write pot dx pot", _MAPS)
    dummy = manual.replace("mg-manual", "mg-dummy").replace("    write pot dx pot\n", "")
    return manual, dummy


def test_mg_dummy_maps_equal_the_maps_used_by_the_solve(tmp_path):
    write_pqr(tmp_path / "m.pqr", np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]]), [1.0, -0.5], [2.0, 1.7])
    manual, dummy = _manual_and_dummy()
    for name, txt in (("a", manual), ("b", dummy)):
        (tmp_path / name).mkdir()
        (tmp_path / f"{name}.in").write_text(txt.replace("ion.pqr", "m.pqr"))
        run_input(tmp_path / f"{name}.in", out_dir=tmp_path / name)
    assert not (tmp_path / "b" / "pot.dx").exists()
    for m in ("charge", "dielx", "diely", "dielz"):
        a, b = read_dx(tmp_path / "a" / f"{m}.dx"), read_dx(tmp_path / "b" / f"{m}.dx")
        assert a.origin == b.origin and np.array_equal(a.data, b.data), m


def test_mg_dummy_does_not_call_the_solver(tmp_path, monkeypatch):
    import jaxpbsa.apbs.run as run_mod

    def boom(*a, **k):
        raise AssertionError("mg-dummy 调用了 solve_state")

    monkeypatch.setattr(run_mod, "solve_state", boom)
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    (tmp_path / "d.in").write_text(_manual_and_dummy()[1])
    res = run_input(tmp_path / "d.in")
    assert res[0]["solved"] is False and res[0]["energy_kT"] is None


def test_mg_dummy_with_write_pot_is_listed():
    dummy = OK.replace("mg-manual", "mg-dummy")
    msgs = unsupported_phase1(parse_apbs_input(dummy))
    assert any("mg-dummy" in m and "pot" in m for m in msgs), msgs


# ---- Phase 3 Task 3.2 Task D: srfm mol 用 APBS 一致的面介电, 写出 nx 层 ----
def test_srfm_mol_uses_apbs_faces_and_writes_full_layout(tmp_path):
    from jaxpbsa.apbs.surface_mol import mol_faces_apbs
    from jaxpbsa.pb.grid import GridSpec
    c = np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]])
    write_pqr(tmp_path / "m.pqr", c, [1.0, -0.5], [2.0, 1.7])
    txt = _manual_and_dummy()[1].replace("ion.pqr", "m.pqr")
    (tmp_path / "d.in").write_text(txt)
    run_input(tmp_path / "d.in")
    g = read_dx(tmp_path / "dielx.dx")
    assert g.data.shape == (33, 33, 33)
    center = 0.5 * (c.min(0) + c.max(0))
    grid = GridSpec(origin=tuple(float(center[i] - 16 * 0.5) for i in range(3)), shape=(33, 33, 33), h=0.5)
    ex, _, _ = mol_faces_apbs(c, np.array([2.0, 1.7]), grid, 1.0, 78.54, 1.4, 10.0)
    assert np.array_equal(g.data, ex)


def test_srfm_smol_is_supported():
    assert unsupported_phase1(parse_apbs_input(OK.replace("srfm mol", "srfm smol"))) == []


# ---- Phase 4.4: srfm spl2/spl4 (计划 2026-12-03-jaxpbsa-2-0-srfm-spline.md Task A) ----
@pytest.mark.parametrize("srfm", ["spl2", "spl4"])
def test_srfm_spline_is_supported(srfm):
    assert unsupported_phase1(parse_apbs_input(OK.replace("srfm mol", f"srfm {srfm}"))) == []


@pytest.mark.parametrize("srfm", ["spl2", "spl4"])
def test_srfm_spline_without_swin_is_listed(srfm):
    # pbeparm.c:237-248: spline 表面必须显式给 swin
    txt = OK.replace("srfm mol", f"srfm {srfm}").replace("    swin 0.3\n", "")
    msgs = unsupported_phase1(parse_apbs_input(txt))
    assert any("swin" in m for m in msgs), msgs


def test_srfm_spl3_is_still_listed():
    msgs = unsupported_phase1(parse_apbs_input(OK.replace("srfm mol", "srfm spl3")))
    assert any("srfm spl3" in m for m in msgs), msgs


@pytest.mark.parametrize("srfm,order", [("spl2", 2), ("spl4", 4)])
def test_srfm_spline_run_uses_apbs_spline_faces(tmp_path, srfm, order):
    from jaxpbsa.apbs.surface_spline import spline_faces_access_apbs
    from jaxpbsa.pb.grid import GridSpec
    c = np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]])
    write_pqr(tmp_path / "m.pqr", c, [1.0, -0.5], [2.0, 1.7])
    txt = (_manual_and_dummy()[1].replace("ion.pqr", "m.pqr").replace("srfm mol", f"srfm {srfm}")
           .replace("    lpbe\n", "    lpbe\n" + _SALT).replace("    write dielx dx dielx\n",
                                                                "    write dielx dx dielx\n    write kappa dx kappa\n"))
    (tmp_path / "d.in").write_text(txt)
    run_input(tmp_path / "d.in")
    center = 0.5 * (c.min(0) + c.max(0))
    grid = GridSpec(origin=tuple(float(center[i] - 16 * 0.5) for i in range(3)), shape=(33, 33, 33), h=0.5)
    ex, _, _, acc = spline_faces_access_apbs(c, np.array([2.0, 1.7]), grid, 1.0, 78.54, 0.3, 2.0, 0.15, order)
    # write_dx 用 %.10e (11 位有效数字): 判据取写出精度 rtol 1e-10
    np.testing.assert_allclose(read_dx(tmp_path / "dielx.dx").data, ex, rtol=1e-10, atol=0)
    np.testing.assert_allclose(read_dx(tmp_path / "kappa.dx").data, acc, rtol=1e-10, atol=1e-300)
    assert acc.min() < 1.0 and acc.max() == 1.0       # 确实走了带盐的 spline 可及度
    assert np.any((ex > 1.0) & (ex < 78.54))          # 有过渡带


# ---- Phase 3 Task 3.4: 线性盐 ----
_SALT = "    ion charge 1 conc 0.15 radius 2.0\n    ion charge -1 conc 0.15 radius 2.0\n"


def test_balanced_salt_is_supported_and_imbalance_is_listed():
    ok = OK.replace("    lpbe\n", "    lpbe\n" + _SALT)
    assert unsupported_phase1(parse_apbs_input(ok)) == []
    bad = OK.replace("    lpbe\n", "    lpbe\n    ion charge 1 conc 0.15 radius 2.0\n")
    msgs = unsupported_phase1(parse_apbs_input(bad))
    assert any("电中性" in m for m in msgs), msgs


def test_mg_dummy_salt_writes_apbs_ion_accessibility(tmp_path):
    from jaxpbsa.apbs.surface_mol import ion_access_apbs
    from jaxpbsa.pb.grid import GridSpec
    c = np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]])
    write_pqr(tmp_path / "m.pqr", c, [1.0, -0.5], [2.0, 1.7])
    txt = _manual_and_dummy()[1].replace("ion.pqr", "m.pqr").replace("    lpbe\n", "    lpbe\n" + _SALT)
    txt = txt.replace("    write dielz dx dielz", "    write dielz dx dielz\n    write kappa dx kappa")
    (tmp_path / "d.in").write_text(txt)
    run_input(tmp_path / "d.in")
    center = 0.5 * (c.min(0) + c.max(0))
    grid = GridSpec(origin=tuple(float(center[i] - 8.0) for i in range(3)), shape=(33, 33, 33), h=0.5)
    want = ion_access_apbs(c, np.array([2.0, 1.7]), grid, 2.0, 0.15)
    assert np.array_equal(read_dx(tmp_path / "kappa.dx").data, want)


def test_salt_solve_uses_eps_w_kappa2_and_screens(tmp_path):
    from jaxpbsa.constants import debye_kappa2
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    base = OK.replace("dime 65 65 65", "dime 33 33 33")
    (tmp_path / "a.in").write_text(base)
    (tmp_path / "b.in").write_text(base.replace("    lpbe\n", "    lpbe\n" + _SALT).replace("write pot dx pot", "write pot dx pots"))
    ra, rb = run_input(tmp_path / "a.in")[0], run_input(tmp_path / "b.in")[0]
    assert rb["converged"]
    np.testing.assert_allclose(rb["zkappa2"], 78.54 * debye_kappa2(0.15, 78.54), rtol=1e-12)
    assert ra["zkappa2"] == 0.0
    assert rb["energy_kT"] < ra["energy_kT"]


# ---- Phase 3 Task 3.5: bcfl sdh / mdh ----
@pytest.mark.parametrize("bc", ["sdh", "mdh"])
def test_sdh_mdh_are_supported(bc):
    assert unsupported_phase1(parse_apbs_input(OK.replace("bcfl zero", f"bcfl {bc}"))) == []


def test_focus_is_still_listed_for_manual_grid():
    msgs = unsupported_phase1(parse_apbs_input(OK.replace("bcfl zero", "bcfl focus")))
    assert any("bcfl focus" in m and "mg-auto" in m for m in msgs)


def test_mg_auto_and_map_are_supported():
    auto = OK.replace("mg-manual", "mg-auto").replace("    grid 0.5 0.5 0.5\n", "")
    auto = auto.replace("    gcent mol 1\n", "    cglen 64 64 64\n    fglen 24 24 24\n"
                        "    cgcent 0 0 0\n    fgcent 0 0 0\n")
    assert unsupported_phase1(parse_apbs_input(auto)) == []
    mapped = OK.replace("bcfl zero", "bcfl map").replace("    write pot dx pot", "    usemap pot 1\n    write pot dx pot")
    mapped = "read\n    pot dx source.dx\nend\n" + mapped.split("read\n", 1)[1].split("end\n", 1)[1]
    assert unsupported_phase1(parse_apbs_input(mapped)) == []


@pytest.mark.parametrize("bc", ["sdh", "mdh"])
def test_run_input_shell_equals_boundary_function(tmp_path, bc):
    import jax.numpy as jnp
    from jaxpbsa.constants import debye_kappa2
    from jaxpbsa.pb.boundary import mdh_boundary_values, sdh_boundary_values
    from jaxpbsa.pb.grid import GridSpec
    from jaxpbsa.pb.operator import shell_indices
    c = np.array([[-1.2, 0.07, 0.21], [1.2, 0.07, 0.21]]); q = np.array([0.5, -0.5]); r = np.array([1.6, 1.6])
    write_pqr(tmp_path / "ion.pqr", c, q, r)
    txt = OK.replace("dime 65 65 65", "dime 33 33 33").replace("bcfl zero", f"bcfl {bc}")
    txt = txt.replace("    lpbe\n", "    lpbe\n" + _SALT)
    (tmp_path / "in.in").write_text(txt)
    run_input(tmp_path / "in.in")
    pot = read_dx(tmp_path / "pot.dx")
    center = 0.5 * (c.min(0) + c.max(0))
    grid = GridSpec(origin=tuple(float(center[i] - 8.0) for i in range(3)), shape=(33, 33, 33), h=0.5)
    pts, flat = shell_indices(grid)
    kappa = float(np.sqrt(debye_kappa2(0.15, 78.54)))
    args = (jnp.asarray(pts, jnp.float64), jnp.asarray(c), jnp.asarray(q), jnp.asarray(r))
    want = (sdh_boundary_values(*args, 1.0, 78.54, kappa) if bc == "sdh"
            else mdh_boundary_values(*args, 78.54, kappa))
    # 依据: write_dx 写 11 位有效数字 ({:.10e}), 读回相对舍入 ~1e-11; 取 1e-9
    np.testing.assert_allclose(pot.data.reshape(-1)[np.asarray(flat)], np.asarray(want), rtol=1e-9, atol=1e-15)


# ---- Phase 3 Task 3.6: mg-auto / bcfl map ----
def test_run_mg_auto_reports_apbs_levels(tmp_path):
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    txt = OK.replace("mg-manual", "mg-auto").replace("dime 65 65 65", "dime 17 17 17")
    txt = txt.replace("    grid 0.5 0.5 0.5\n", "").replace("    gcent mol 1\n",
        "    cglen 8 8 8\n    fglen 4 4 4\n    cgcent 0 0 0\n    fgcent 0 0 0\n")
    (tmp_path / "in.in").write_text(txt)
    res = run_input(tmp_path / "in.in")[0]
    assert res["converged"] and len(res["levels"]) == 2
    np.testing.assert_allclose([v["h"] for v in res["levels"]], [0.5, 0.25], rtol=1e-14)
    assert read_dx(tmp_path / "pot.dx").data.shape == (17, 17, 17)


def test_bcfl_map_shell_equals_interpolated_source(tmp_path):
    import jax.numpy as jnp
    from jaxpbsa.apbs.maps import grid_from_dx
    from jaxpbsa.pb.focus import interpolate_shell
    from jaxpbsa.pb.grid import GridSpec
    from jaxpbsa.pb.operator import shell_indices
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    base = OK.replace("dime 65 65 65", "dime 17 17 17").replace("write pot dx pot", "write pot dx source")
    (tmp_path / "a.in").write_text(base)
    run_input(tmp_path / "a.in")
    source = read_dx(tmp_path / "source.dx")
    mapped = base.replace("write pot dx source", "write pot dx mapped").replace("bcfl zero", "bcfl map")
    mapped = mapped.replace("    write pot dx mapped", "    usemap pot 1\n    write pot dx mapped")
    mapped = "read\n    mol pqr ion.pqr\n    pot dx source.dx\nend\n" + mapped[mapped.index("elec name"):]
    (tmp_path / "b.in").write_text(mapped)
    run_input(tmp_path / "b.in")
    grid = grid_from_dx(source)
    shell = np.asarray(interpolate_shell(jnp.asarray(source.data), grid, grid))
    _, flat = shell_indices(grid)
    np.testing.assert_allclose(read_dx(tmp_path / "mapped.dx").data.reshape(-1)[np.asarray(flat)],
                               shell.reshape(-1)[np.asarray(flat)], rtol=1e-9, atol=1e-15)


# ---- 审查修复 2026-12-02 ----
_AUTO = OK.replace("mg-manual", "mg-auto").replace("    dime 65 65 65\n    grid 0.5 0.5 0.5\n    gcent mol 1\n",
                                                  "    dime 33 33 33\n    cglen 32 32 32\n    fglen 12 12 12\n    cgcent mol 1\n    fgcent mol 1\n")


def test_mg_auto_unequal_spacing_is_listed_not_raised():
    msgs = unsupported_phase1(parse_apbs_input(_AUTO.replace("cglen 32 32 32", "cglen 32 32 30")))
    assert any("间距" in m for m in msgs), msgs


def test_mg_auto_reports_unconverged_coarse_level(tmp_path, monkeypatch):
    import jax.numpy as jnp
    import jaxpbsa.apbs.run as run_mod
    real = run_mod.solve_state
    calls = []

    def first_fails(*a, **k):
        sol = real(*a, **k)
        calls.append(1)
        return sol._replace(converged=jnp.asarray(False)) if len(calls) == 1 else sol

    monkeypatch.setattr(run_mod, "solve_state", first_fails)
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    (tmp_path / "a.in").write_text(_AUTO)
    res = run_input(tmp_path / "a.in")[0]
    assert res["levels"][0]["converged"] is False
    assert res["converged"] is False


def test_run_input_apbs_constants_scales_linear_zero_bc_solution(tmp_path):
    """无盐、bcfl zero: 方程线性, APBS 常数的解 = JAXPBSA 常数的解 × 源项比。"""
    from jaxpbsa.apbs.constants import apbs_source_scale
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    base = OK.replace("dime 65 65 65", "dime 33 33 33")
    (tmp_path / "a.in").write_text(base)
    (tmp_path / "b.in").write_text(base.replace("write pot dx pot", "write pot dx potb"))
    ra = run_input(tmp_path / "a.in", tol=1e-12)[0]
    rb = run_input(tmp_path / "b.in", tol=1e-12, constants="apbs")[0]
    ua, ub = read_dx(tmp_path / "pot.dx").data, read_dx(tmp_path / "potb.dx").data
    np.testing.assert_allclose(ub, ua * apbs_source_scale(), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(rb["energy_kT"], ra["energy_kT"] * apbs_source_scale(), rtol=1e-8)
    assert rb["constants"] == "apbs" and ra["constants"] == "jaxpbsa"


def test_run_input_rejects_unknown_constants(tmp_path):
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    (tmp_path / "a.in").write_text(OK.replace("dime 65 65 65", "dime 33 33 33"))
    with pytest.raises(ValueError, match="constants"):
        run_input(tmp_path / "a.in", constants="si")



# ---- Phase 4.4: calcforce (计划 2026-12-03-jaxpbsa-2-0-calcforce.md Task C2) ----
_FORCE_IN = """read
    mol pqr m.pqr
end
elec name solv
    mg-manual
    dime 33 33 33
    grid 0.5 0.5 0.5
    gcent 0 0 0
    mol 1
    lpbe
    bcfl zero
    pdie 1.0
    sdie 78.54
    chgm spl2
    srfm SRFM
    srad 1.4
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce comps
end
elec name ref
    mg-manual
    dime 33 33 33
    grid 0.5 0.5 0.5
    gcent 0 0 0
    mol 1
    lpbe
    bcfl zero
    pdie 1.0
    sdie 1.0
    chgm spl2
    srfm SRFM
    srad 1.4
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce comps
end
print elecForce solv - ref end
quit
"""


def _dipole_pqr(tmp_path):
    c = np.array([[-0.7, 0.11, 0.09], [0.8, -0.13, 0.05]])
    write_pqr(tmp_path / "m.pqr", c, [1.0, -1.0], [1.8, 1.8])
    return c


def test_calcforce_is_supported_for_spline_and_listed_otherwise():
    inp = parse_apbs_input(_FORCE_IN.replace("SRFM", "spl2"))
    assert unsupported_phase1(inp) == []
    msgs = unsupported_phase1(parse_apbs_input(_FORCE_IN.replace("SRFM", "spl2")
                                               .replace("chgm spl2", "chgm spl0")))
    assert any("calcforce + chgm spl0" in m for m in msgs), msgs
    mixed = _FORCE_IN.replace("SRFM", "spl2").replace("calcforce comps\nend\nprint",
                                                       "calcforce total\nend\nprint")
    assert any("calcforce 不一致" in m for m in unsupported_phase1(parse_apbs_input(mixed)))


def test_print_elecforce_is_solvent_minus_reference_and_matches_jax_force(tmp_path):
    import jax.numpy as jnp
    import jaxpbsa
    from jaxpbsa.constants import KT_TO_KCAL
    from jaxpbsa.pb import PBParams, make_force_solver
    from jaxpbsa.pb.grid import GridSpec
    c = _dipole_pqr(tmp_path)
    (tmp_path / "f.in").write_text(_FORCE_IN.replace("SRFM", "spl2"))
    res = run_input(tmp_path / "f.in", tol=1e-11, max_iter=50000)
    pr = res[-1]["prints"][0]["force_kT_A"]
    for k in ("qf", "db", "ib", "tot"):
        want = np.asarray(res[0]["force_kT_A"][k]) - np.asarray(res[1]["force_kT_A"][k])
        np.testing.assert_array_equal(np.asarray(pr[k]), want)
    assert np.all(np.asarray(res[1]["force_kT_A"]["db"]) == 0.0)   # 参考态均匀介电
    old = jaxpbsa.dtype()
    jaxpbsa.set_precision(64)
    try:
        g = GridSpec(origin=(-8.0,) * 3, shape=(33, 33, 33), h=0.5)
        p = PBParams(surface="gaussian", gauss_selfcorr=False, ionic_strength_M=0.0, eps_out=78.54,
                     tol=1e-11, max_iter=50000, precond="jacobi", ref_solver="pcg")
        out = make_force_solver(g, np.array([1.8, 1.8]), p, chgm="spl2", boundary="zero",
                                reference_boundary="zero", srfm="spl2", swin=0.3,
                                components=True)(jnp.asarray(c), jnp.asarray([1.0, -1.0]),
                                                 jnp.asarray([1.8, 1.8]))
    finally:
        jaxpbsa.set_precision(32 if old == jnp.float32 else 64)
    # APBS 路径 (主机构图 + APBS 公式) 与 JAX 自动微分: 只差构图的 VPMGSMALL 跳过与求解容差。
    # 2026-12-04 实测 (tol 1e-11): qf 4.9e-10 / 峰值 90.4 (5.5e-12)、db 1.0e-11 / 31.4 (3.3e-13);
    # 判据取实测相对峰值 ×10 → 1e-10·峰值。
    for k in ("qf", "db", "ib"):
        jx = np.asarray(out[k]) / KT_TO_KCAL
        np.testing.assert_allclose(np.asarray(pr[k]), jx, rtol=0,
                                   atol=1e-10 * max(1.0, float(np.abs(jx).max())))


def test_calcforce_with_srfm_mol_gives_zero_db_ib_with_note(tmp_path):
    _dipole_pqr(tmp_path)
    (tmp_path / "f.in").write_text(_FORCE_IN.replace("SRFM", "mol"))
    res = run_input(tmp_path / "f.in")
    assert np.all(np.asarray(res[0]["force_kT_A"]["db"]) == 0.0)
    assert any("db/ib 只对 spline" in n for n in res[0]["force_notes"])


# ---- Phase 4.4: 派生场写出 (计划 2026-12-04-jaxpbsa-2-0-derived-fields.md) ----
def test_derived_writes_supported_and_limits_listed():
    kinds = ("lap", "edens", "ndens", "qdens", "smol", "sspl", "vdw", "ivdw")
    txt = OK.replace("    write pot dx pot", "    write pot dx pot\n" + "\n".join(
        f"    write {k} dx {k}" for k in kinds))
    assert unsupported_phase1(parse_apbs_input(txt)) == []
    dummy = txt.replace("mg-manual", "mg-dummy").replace("    write pot dx pot\n", "")
    msgs = unsupported_phase1(parse_apbs_input(dummy))
    for k in ("lap", "edens", "ndens", "qdens"):
        assert any(f"不能 write {k}" in m for m in msgs), (k, msgs)
    assert not any("write smol" in m or "write vdw" in m for m in msgs)
    no_swin = txt.replace("    swin 0.3\n", "")
    assert any("write sspl 需要 swin" in m for m in unsupported_phase1(parse_apbs_input(no_swin)))


def test_run_input_writes_vdw_and_lap(tmp_path):
    from jaxpbsa.apbs import derived
    from jaxpbsa.pb.grid import GridSpec
    c = np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]])
    write_pqr(tmp_path / "m.pqr", c, [1.0, -0.5], [2.0, 1.7])
    txt = (_manual_and_dummy()[0].replace("ion.pqr", "m.pqr")
           .replace("    write pot dx pot\n", "    write pot dx pot\n    write vdw dx vdw\n    write lap dx lap\n"))
    (tmp_path / "d.in").write_text(txt)
    run_input(tmp_path / "d.in", tol=1e-10)
    center = 0.5 * (c.min(0) + c.max(0))
    grid = GridSpec(origin=tuple(float(center[i] - 16 * 0.5) for i in range(3)), shape=(33, 33, 33), h=0.5)
    assert np.array_equal(read_dx(tmp_path / "vdw.dx").data, derived.vdw_acc(c, np.array([2.0, 1.7]), grid))
    pot = read_dx(tmp_path / "pot.dx").data
    np.testing.assert_allclose(read_dx(tmp_path / "lap.dx").data, derived.lap_field(pot, grid),
                               rtol=0, atol=1e-6 * float(np.abs(derived.lap_field(pot, grid)).max()))
