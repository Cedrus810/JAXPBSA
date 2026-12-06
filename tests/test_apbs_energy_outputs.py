import numpy as np
import pytest

from jaxpbsa.apbs.constants import apbs_kT_to_kJmol
from jaxpbsa.apbs.input import ApbsInputError, parse_apbs_input, unsupported_phase1
from jaxpbsa.apbs.run import run_input
from jaxpbsa.formats.pqr import write_pqr


BASE = """
read
    mol pqr m.pqr
end
elec name solv
    mg-manual
    dime 17 17 17
    grid 0.5 0.5 0.5
    gcent mol 1
    mol 1
    lpbe
    bcfl zero
    pdie 1.0
    sdie 78.54
    chgm spl0
    srfm mol
    calcenergy total
    write pot dx pot
end
"""


def test_print_energy_resolves_names_numbers_and_legacy_keyword():
    inp = parse_apbs_input(BASE + "print elecEnergy solv - 1 + solv end\n")
    assert unsupported_phase1(inp) == []
    p = inp.prints[0]
    assert p.kind == "elecenergy" and p.terms == [(1, 0), (-1, 0), (1, 0)]
    legacy = parse_apbs_input(BASE + "print energy 1 end\n")
    assert legacy.prints[0].kind == "energy"


@pytest.mark.parametrize("expr", ["solv -", "- solv", "missing", "0", "2"])
def test_print_invalid_expressions_are_input_errors(expr):
    with pytest.raises(ApbsInputError):
        parse_apbs_input(BASE + f"print elecEnergy {expr} end\n")


def test_print_force_requires_calcforce():
    # 2026-12-04 Phase 4.4 起 PRINT elecForce 已支持; 仍不支持的是引用未设 calcforce 的 ELEC
    inp = parse_apbs_input(BASE + "print elecForce solv end\n")
    assert any("未设置 calcforce" in m for m in unsupported_phase1(inp))


def test_print_requires_calculated_energy():
    inp = parse_apbs_input(BASE.replace("calcenergy total", "calcenergy no")
                           + "print elecEnergy solv end\n")
    assert any("calcenergy" in m for m in unsupported_phase1(inp))


def test_run_input_writes_atompot_and_components(tmp_path):
    c = np.array([[0.1, -0.2, 0.05], [1.9, 0.3, 0.1]])
    write_pqr(tmp_path / "m.pqr", c, [1.0, -0.5], [2.0, 1.7])
    txt = BASE.replace("calcenergy total", "calcenergy comps")
    txt = txt.replace("write pot dx pot", "write pot dx pot\n    write atompot flat atompot")
    (tmp_path / "in.in").write_text(txt)
    res = run_input(tmp_path / "in.in", constants="apbs")[0]
    lines = (tmp_path / "atompot.txt").read_text().splitlines()
    assert lines[:4] == ["# Data from JAXPBSA 2.0", "# ", "# ATOM POTENTIALS", "# "]
    values = np.array([float(x) for x in lines[4:]])
    np.testing.assert_allclose(values, res["atom_potential_kT"], rtol=5e-7, atol=1e-10)
    comps = res["energy_components_kT"]
    assert comps["mobile"] == 0.0
    assert comps["fixed"] == pytest.approx(res["energy_kT"], rel=1e-14)
    assert np.sum(res["atom_energy_kT"]) == pytest.approx(res["energy_kT"], rel=1e-14)
    assert res["energy_components_kJ_mol"]["fixed"] == pytest.approx(
        comps["fixed"] * apbs_kT_to_kJmol(), rel=1e-14)


def test_two_elec_print_solvation_energy(tmp_path):
    write_pqr(tmp_path / "m.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    ref = BASE.split("elec name", 1)[1]
    ref = "elec name" + ref.replace("solv", "ref", 1).replace(
        "sdie 78.54", "sdie 1.0").replace("write pot dx pot", "write pot dx ref")
    txt = BASE + ref + "print elecEnergy solv - ref end\n"
    (tmp_path / "in.in").write_text(txt)
    results = run_input(tmp_path / "in.in", constants="apbs")
    p = results[-1]["prints"][0]
    assert p["energy_kT"] == pytest.approx(results[0]["energy_kT"] - results[1]["energy_kT"], rel=1e-14)
    assert p["energy_kJ_mol"] == pytest.approx(p["energy_kT"] * apbs_kT_to_kJmol(), rel=1e-14)


def test_mg_auto_components_are_explicitly_rejected():
    auto = BASE.replace("mg-manual", "mg-auto")
    auto = auto.replace("dime 17 17 17\n    grid 0.5 0.5 0.5\n    gcent mol 1",
                        "dime 17 17 17\n    cglen 8 8 8\n    fglen 4 4 4\n    cgcent mol 1\n    fgcent mol 1")
    auto = auto.replace("calcenergy total", "calcenergy comps")
    assert any("comps" in m for m in unsupported_phase1(parse_apbs_input(auto)))


def test_components_mobile_energy_with_salt(tmp_path):
    """有盐 + calcenergy comps: mobile 不能写死为 0 (2026-12-03 验收发现)。"""
    import numpy as np
    from jaxpbsa.apbs.constants import apbs_zmagic
    from jaxpbsa.apbs.run import run_input
    from jaxpbsa.formats.dx import read_dx
    from jaxpbsa.formats.pqr import write_pqr
    write_pqr(tmp_path / "ion.pqr", np.array([[0.1, -0.2, 0.05]]), [1.0], [2.0])
    (tmp_path / "s.in").write_text(f"""read
    mol pqr ion.pqr
end
elec name solv
    mg-manual
    dime 33 33 33
    grid 0.5 0.5 0.5
    gcent mol 1
    mol 1
    lpbe
    ion charge 1 conc 0.15 radius 2.0
    ion charge -1 conc 0.15 radius 2.0
    bcfl zero
    pdie 1.0
    sdie 78.54
    chgm spl0
    srfm mol
    srad 1.4
    temp 298.15
    calcenergy comps
    calcforce no
    write pot dx pot
    write kappa dx kappa
end
quit
""")
    res = run_input(tmp_path / "s.in", constants="apbs", tol=1e-11)[0]
    u = read_dx(tmp_path / "pot.dx").data
    access = read_dx(tmp_path / "kappa.dx").data
    want = 0.5 * float(np.sum(res["zkappa2"] * access * u * u)) * 0.5 ** 3 / apbs_zmagic()
    got = res["energy_components_kT"]["mobile"]
    assert got > 0.0
    # 依据: pot.dx 写 11 位有效数字, 读回相对舍入 ~1e-11, 平方后 ~2e-11; 取 1e-9
    np.testing.assert_allclose(got, want, rtol=1e-9)
