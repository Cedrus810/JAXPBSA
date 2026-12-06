"""JAXPBSA 3.0 整体收口（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-consolidation.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_consolidation/probe.json（181 CPU fp64）。均取实测 × 10：
- HVP 切线残差：切线 tol 1e-10 时两态 ≤ 9.5e-11；tol 1e-3 时 9.2e-4–9.3e-4（下界取 /10 = 9e-5，确认诊断随切线精度变化）。
- 批量 vs 单独：能量 3.4e-13 kJ/mol，力 1.2e-11 kJ/mol/nm。
- 公开封装 vs 内部 × 单位因子：相对 ≤ 1.9e-15；PME padding 槽位能量差 4.5e-13 kJ/mol。
- 模型参数梯度（probe_params.json，PCG 1e-12）vs 中心差分（每个 θ±δ 重建 Engine）：ε_in、ε_out、盐离子强度，
  6 种模型（sdh/mdh/dh_netcharge/zero、无盐、NPB）相对误差 ≤ 2.6e-8（无盐 ε_in 1.0e-8）。取 × 10 → 2.6e-7。
- 单离子 sdh 力（修 NaN 后）vs 中心差分 δ=1e-5 nm：1.28e-6（相对 max(1,|F|)）；随 δ² 下降。
"""
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from jaxpbsa.autodiff import make_hvp
from jaxpbsa.constants import COULOMB_K
from jaxpbsa.engine import Engine, Grid, ParticleEngine, PolarizationEngine, System, pb_model
from jaxpbsa.engine.result import CONVERGED, MAX_ITER, NONFINITE
from jaxpbsa.particle import PME
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.polarization import PolModel, PolParams, make_energy_force

TOL_TANGENT = 1e-9
TANGENT_LOOSE = (9e-5, 1e-2)
TOL_BATCH_E, TOL_BATCH_F = 3.5e-12, 1.2e-10
TOL_WRAP = 2e-14
TOL_PAD = 5e-12
TOL_PARAM = 2.6e-7
TOL_ION_FD = 1.3e-5  # probe single_ion_fd：δ=1e-5 nm 时 1.28e-6（相对 max(1,|F|)）× 10

MODEL = pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh")
DIP = System.create(np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), [1.0, -0.6], [0.18, 0.16])
GDIP = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
CFG = SolveConfig(tol=1e-10, max_iter=20000)


def test_precision_report_detects_x64():
    eng = Engine(MODEL, GDIP, 0.18, CFG)
    p = eng.precision()
    assert p == {"requested": "float64", "actual": "float64", "x64_enabled": True, "truncated": False}
    assert Engine(MODEL, GDIP, 0.18, CFG, dtype=jnp.float32).precision()["actual"] == "float32"
    jax.config.update("jax_enable_x64", False)
    try:
        p = eng.precision()
    finally:
        jax.config.update("jax_enable_x64", True)
    assert p["requested"] == "float64" and p["actual"] == "float32" and p["truncated"] and not p["x64_enabled"]


def test_hvp_tangent_residual_diagnostic():
    eng = Engine(MODEL, GDIP, 0.18, CFG)
    c, q, r = eng._internal(DIP)
    t = jnp.asarray(np.random.default_rng(0).normal(size=(2, 3)))
    z = jnp.zeros(2)
    d = make_hvp(MODEL, GDIP.spec(), 1.8, CFG, "coulomb", 1e-10, diagnostics=True)(c, q, r, t, z, z)[3]
    assert bool(d["forward_valid"])
    assert max(float(d["tangent_relres_solvent"]), float(d["tangent_relres_ref"])) <= TOL_TANGENT
    d = make_hvp(MODEL, GDIP.spec(), 1.8, CFG, "coulomb", 1e-3, diagnostics=True)(c, q, r, t, z, z)[3]
    for k in ("tangent_relres_solvent", "tangent_relres_ref"):
        assert TANGENT_LOOSE[0] <= float(d[k]) <= TANGENT_LOOSE[1]
    rep = eng.hvp_report(DIP, np.asarray(t) / 10)
    h = eng.hvp(DIP, np.asarray(t) / 10)
    assert np.array_equal(np.asarray(rep["hvp"]), np.asarray(h))


def test_failure_injection():
    r = Engine(MODEL, GDIP, 0.18, SolveConfig(tol=1e-10, max_iter=3)).energy_and_forces(DIP)
    # 参考态（均匀介电、无盐）2026-12-05 起用 DST 直接解，不受迭代上限影响；溶剂态 MAX_ITER 已使 grad_valid 为假
    assert [int(s) for s in r["status"]] == [MAX_ITER, CONVERGED] and not bool(r["grad_valid"])
    eng = Engine(MODEL, GDIP, 0.18, CFG)
    bad = DIP.replace(positions=DIP.positions.at[0, 0].set(jnp.nan))
    r = eng.energy_and_forces(bad)
    assert [int(s) for s in r["status"]] == [NONFINITE, NONFINITE] and not bool(r["grad_valid"])
    assert not bool(eng.hvp_report(bad, np.ones((2, 3)) * 0.01)["forward_valid"])
    from jaxpbsa.polarization import solve
    pm = PolModel(True, False, "gaussian")
    p = PolParams.create(3, chi=[200.0, 110.0, 110.0], eta=[600.0, 550.0, 550.0])
    c = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    rr = solve(pm, c, p, jnp.zeros(1), tol=1e-14, max_iter=1)
    assert int(rr.status) == MAX_ITER and not bool(rr.grad_valid)
    rr = solve(pm, np.where(np.arange(9).reshape(3, 3) == 0, np.nan, c), p, jnp.zeros(1))
    assert int(rr.status) == NONFINITE and not bool(rr.grad_valid)


def test_batch_matches_single_and_isolates_bad_sample():
    eng = Engine(MODEL, GDIP, 0.18, CFG)
    rng = np.random.default_rng(1)
    pos = np.stack([np.asarray(DIP.positions) + rng.normal(0, 0.01, (2, 3)) for _ in range(4)])
    pos[2, 0, 0] = np.nan
    rb = eng.energy_and_forces_batch(System.create(pos, np.tile([1.0, -0.6], (4, 1)), np.tile([0.18, 0.16], (4, 1))))
    assert [bool(x) for x in rb["grad_valid"]] == [True, True, False, True]
    assert int(rb["status"][0][2]) == NONFINITE and int(rb["status"][0][0]) == CONVERGED
    for i in (0, 1, 3):
        s = eng.energy_and_forces(System.create(pos[i], [1.0, -0.6], [0.18, 0.16]))
        assert abs(float(rb["energy"][i]) - float(s["energy"])) <= TOL_BATCH_E
        assert np.abs(np.asarray(rb["forces"][i]) - np.asarray(s["forces"])).max() <= TOL_BATCH_F
    assert eng.capabilities()["batched"]


def test_public_particle_and_polarization_units():
    rng = np.random.default_rng(3)
    box = np.array([[13.0, 0, 0], [3.0, 12.5, 0], [-2.0, 4.0, 12.0]])
    c = rng.uniform(0, 1, (16, 3)) @ box
    q = rng.normal(0, 0.5, 16)
    q -= q.mean()
    pme = PME((32,) * 3, 0.65, 5.5, 6)
    ei = float(pme.energy(c, q, box)["energy"])
    gi = -np.asarray(jax.grad(lambda x: pme.energy(x, q, box)["energy"])(jnp.asarray(c)))
    pe = ParticleEngine("pme", mesh=(32,) * 3, alpha_per_nm=6.5, cutoff_nm=0.55, order=6)
    rp = pe.energy_and_forces(System.create(c / 10, q, np.zeros(16)), box / 10)
    assert abs(float(rp["energy"]) / 4.184 - ei) / abs(ei) <= TOL_WRAP
    assert np.abs(np.asarray(rp["forces"]) / 41.84 - gi).max() / np.abs(gi).max() <= TOL_WRAP
    assert pe.capabilities()["periodic"] and not ParticleEngine("open").capabilities()["periodic"]
    sp = System.create(np.vstack([c, c[:1], c[:1]]) / 10, np.r_[q, 0.3, -0.2], np.zeros(18),
                       np.r_[np.ones(16, bool), False, False])
    rpad = pe.energy_and_forces(sp, box / 10)
    assert abs(float(rpad["energy"]) - float(rp["energy"])) <= TOL_PAD
    assert np.all(np.isfinite(np.asarray(rpad["forces"])))

    cc = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0], [3.0, 0.2, 0.1], [3.9, 0.5, 0.1], [2.8, 1.1, 0.4]])
    chi, eta = np.tile([200.0, 110.0, 110.0], 2), np.tile([600.0, 550.0, 550.0], 2)
    sig, alp = np.tile([0.8, 0.6, 0.6], 2), np.tile([0.84, 0.5, 0.5], 2)
    e_int = rng.normal(0, 0.01, (6, 3))
    m = PolModel(True, True, "gaussian", (0, 0, 0, 1, 1, 1))
    oi = make_energy_force(m, 1e-12)(jnp.asarray(cc), PolParams.create(6, chi=chi, eta=eta, sigma=sig, alpha=alp,
                                                                     e_ext=e_int), jnp.zeros(2))
    pp = PolarizationEngine.params(6, chi=chi * 4.184, eta=eta * 4.184, sigma_nm=sig / 10, alpha_nm3=alp / 1000,
                                   e_ext=e_int * 4.184 * 10 * COULOMB_K)
    op = PolarizationEngine(m, 1e-12).energy_and_forces(cc / 10, pp)
    assert abs(float(op["energy"]) / 4.184 - float(oi["energy"])) / abs(float(oi["energy"])) <= TOL_WRAP
    assert np.abs(np.asarray(op["q"]) - np.asarray(oi["q"])).max() <= TOL_WRAP
    assert np.abs(np.asarray(op["mu"]) * 10 - np.asarray(oi["mu"])).max() / np.abs(np.asarray(oi["mu"])).max() <= TOL_WRAP
    assert (np.abs(np.asarray(op["forces"]) / 41.84 - np.asarray(oi["forces"])).max()
            / np.abs(np.asarray(oi["forces"])).max()) <= TOL_WRAP


def test_single_ion_sdh_force_is_finite_and_matches_fd():
    """2026-12-05：apbs_solute_center_radius 在原子与中心重合时 norm 导数为 NaN，单离子 sdh 力全为 NaN。"""
    eng = Engine(MODEL, GDIP, 0.2, CFG)
    pos = np.array([[0.01, 0.02, 0.0]])
    s = System.create(pos, [1.0], [0.2])
    f = np.asarray(eng.energy_and_forces(s)["forces"])
    assert np.all(np.isfinite(f))
    d = 1e-5
    for a in range(3):
        pp, pm = pos.copy(), pos.copy()
        pp[0, a] += d
        pm[0, a] -= d
        num = -(float(eng.energy(System.create(pp, [1.0], [0.2]))) - float(eng.energy(System.create(pm, [1.0], [0.2])))) / (2 * d)
        assert abs(num - f[0, a]) <= TOL_ION_FD * max(1.0, abs(f[0, a]))


def test_model_parameter_gradients_match_fd():
    cfg = SolveConfig(tol=1e-12, max_iter=20000)
    for kw in (dict(eps_in=2.0, salt_molar=0.15, boundary="sdh"),
               dict(eps_in=2.0, salt_molar=0.15, boundary="mdh"),
               dict(eps_in=2.0, ions=((1.0, 0.15), (-1.0, 0.15)), boundary="sdh")):
        def energy(**over):
            k = {**kw, **over}
            m = pb_model(k.pop("eps_in"), k.pop("eps_out", 78.54), **k)
            return float(Engine(m, GDIP, 0.2, cfg).energy_and_forces(DIP)["energy"])
        m = pb_model(kw["eps_in"], 78.54, **{k: v for k, v in kw.items() if k != "eps_in"})
        pg = Engine(m, GDIP, 0.2, cfg).parameter_gradients(DIP)
        assert bool(pg["grad_valid"])
        checks = [("eps_in", "dE_deps_in", kw["eps_in"], 1e-4), ("eps_out", "dE_deps_out", 78.54, 1e-3)]
        if "salt_molar" in kw:
            checks.append(("salt_molar", "dE_dsalt_molar", kw["salt_molar"], 1e-5))
        else:
            assert np.isnan(float(pg["dE_dsalt_molar"]))
        for p, key, base, d in checks:
            num = (energy(**{p: base + d}) - energy(**{p: base - d})) / (2 * d)
            an = float(pg[key])
            assert abs(an - num) / abs(an) <= TOL_PARAM, (kw, p, an, num)


def test_eggbox_report_matches_manual_translation():
    """eggbox_report 与逐个平移后单独计算一致（批量 vs 单独容差同上）。"""
    eng = Engine(MODEL, GDIP, 0.18, CFG)
    rep = eng.eggbox_report(DIP, n_offsets=4, seed=3)
    assert rep["all_valid"] and rep["E_std"] > 0 and rep["F_noise_rms"] > 0
    es, fs = [], []
    for o in rep["offsets_nm"]:
        r = eng.energy_and_forces(DIP.replace(positions=DIP.positions + o))
        es.append(float(r["energy"]))
        fs.append(np.asarray(r["forces"]))
    es, fs = np.array(es), np.array(fs)
    assert abs(es.mean() - rep["E_mean"]) <= TOL_BATCH_E and abs(es.std() - rep["E_std"]) <= TOL_BATCH_E
    assert abs(np.sqrt((fs.std(0) ** 2).mean()) - rep["F_noise_rms"]) <= TOL_BATCH_F
    assert np.abs(fs.mean(0) - rep["forces_mean"]).max() <= TOL_BATCH_F


def test_error_report_components_match_manual_engines():
    """error_report 各分项 = 手动构造同配置 Engine 的差；各项不合成。"""
    eng = Engine(MODEL, GDIP, 0.18, CFG)
    rep = eng.error_report(DIP, n_offsets=4)
    assert rep["combined"] is None and rep["grad_valid"]
    for k in ("residual", "grid_noise", "grid_2h", "boundary", "precision"):
        assert rep[k]["kind"] == "estimate" and rep[k]["grad_valid"], k
    for k in ("smoothing_bias", "adjoint_residual", "low_rank"):
        assert rep[k]["kind"] == "not_computed"
    e0 = float(eng.energy_and_forces(DIP)["energy"])
    g2 = Grid(GDIP.origin_nm, (17, 17, 17), 0.1)
    e2 = float(Engine(MODEL, g2, 0.18, CFG).energy_and_forces(DIP)["energy"])
    assert abs(rep["grid_2h"]["dE"] - (e2 - e0)) <= TOL_BATCH_E
    eb = float(Engine(pb_model(1.0, 78.54, salt_molar=0.15, boundary="mdh"), GDIP, 0.18, CFG).energy_and_forces(DIP)["energy"])
    assert abs(rep["boundary"]["dE"] - (eb - e0)) <= TOL_BATCH_E
    assert abs(rep["residual"]["dE"]) < abs(rep["grid_2h"]["dE"])


def test_energy_grad_report_explains_implicit_minus_envelope():
    """伴随修正项 = 隐式梯度 − 包络梯度（experiments/2026-12-05_jaxpbsa3_adjoint：tol 1e-6 时差 ≤ 5.2e-11 → × 10）。"""
    for m in (pb_model(2.0, 78.54, salt_molar=0.15, boundary="sdh"),
              pb_model(2.0, 78.54, ions=((1.0, 0.15), (-1.0, 0.15)), boundary="sdh")):
        eng = Engine(m, GDIP, 0.18, SolveConfig(tol=1e-6, max_iter=20000, use_mg=True))
        g = np.asarray(jax.grad(lambda p: eng.energy(DIP.replace(positions=p)))(DIP.positions))
        f = np.asarray(eng.energy_and_forces(DIP)["forces"])
        rep = eng.energy_grad_report(DIP)
        assert rep["adjoint_valid"]
        assert np.abs((g + f) - np.asarray(rep["adjoint_correction"])).max() <= 5.3e-10
    rep = Engine(MODEL, GDIP, 0.18, SolveConfig(tol=1e-12, max_iter=2, use_mg=False)).energy_grad_report(DIP)
    assert not rep["adjoint_valid"]


def test_more_parameter_gradients_match_fd():
    """表面窗口 w、离子排除半径、NPB 离子浓度（电中性方向）vs 中心差分；温度经 κ² 的一致性。
    probe_params2.json：相对误差 ≤ 7.5e-8 → × 10。"""
    cfg = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)

    def energy(**kw):
        ei = kw.pop("eps_in")
        return float(Engine(pb_model(ei, 78.54, **kw), GDIP, 0.2, cfg).energy_and_forces(DIP)["energy"])

    lin = dict(eps_in=2.0, salt_molar=0.15, boundary="sdh")
    npb = dict(eps_in=2.0, ions=((2.0, 0.1), (-1.0, 0.2)), boundary="sdh")
    for base in (lin, npb):
        kw = dict(base)
        pg = Engine(pb_model(kw.pop("eps_in"), 78.54, **kw), GDIP, 0.2, cfg).parameter_gradients(DIP)
        for p, key, b0 in (("swin_nm", "dE_dswin_nm", 0.03), ("ion_radius_nm", "dE_dion_radius_nm", 0.2)):
            num = (energy(**{**base, p: b0 + 1e-5}) - energy(**{**base, p: b0 - 1e-5})) / 2e-5
            assert abs(float(pg[key]) - num) / abs(num) <= 7.5e-7, (base, p)
        if base is lin:
            assert abs(float(pg["dE_dtemperature"]) + 0.15 / 298.15 * float(pg["dE_dsalt_molar"])) <= 1e-12
            assert pg["dE_dion_conc_molar"] is None
        else:
            assert np.isnan(float(pg["dE_dtemperature"]))
            c = np.array([0.1, 0.2])
            ions = lambda f: tuple((z, cc * f) for (z, _), cc in zip(npb["ions"], c))  # noqa: E731
            num = (energy(**{**npb, "ions": ions(1 + 1e-5)}) - energy(**{**npb, "ions": ions(1 - 1e-5)})) / 2e-5
            an = float(np.dot(np.asarray(pg["dE_dion_conc_molar"]), c))
            assert abs(an - num) / abs(num) <= 7.5e-7
