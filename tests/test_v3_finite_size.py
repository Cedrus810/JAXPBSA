"""第二阶段 2.5：周期带电体系有限尺寸修正 FS1（立方盒、无盐、均匀中和背景，Wigner 常数；2026-12-16）。
用户 2026-12-16 采纳："周期带电 O(1/L) 修正：做，作为独立可微修正模块，默认关闭"。
两态领先项 ΔU_per − ΔU_iso = k_e ξ Q²/(2L)·(1/ε_out − 1/ε_in)，ξ = −2.837297（简单立方 Ewald/Wigner 常数）；
修正 = −该项。探针 experiments/2026-12-16_phase2/probe_fs1.py：残差按 O(1/L³) 衰减（溶质空腔项，FS1 不修）。"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.constants import COULOMB_K
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine.units import KCAL_TO_KJ
from jaxpbsa.pb.single_state import SolveConfig

H, A = 0.05, 0.2
KE = COULOMB_K * KCAL_TO_KJ / 10            # kJ·nm/mol/e²（库内同一换算）
CFG = SolveConfig(tol=1e-12, max_iter=5000)
NS = (24, 32, 40, 48)


def _ion(n, q=1.0):
    c = n // 2 * H
    return System.create(np.array([[c + 0.013, c + 0.007, c + 0.019]]), np.array([q]), np.array([A]))


def _eng(n, **kw):
    return Engine(pb_model(1.0, 78.54, boundary="periodic", **kw), Grid((0.0,) * 3, (n,) * 3, H), A, CFG)


@pytest.fixture(scope="module")
def scan():
    return [(n * H, _eng(n).finite_size_report(_ion(n))) for n in NS]


def test_raw_energy_has_predicted_one_over_L(scan):
    from jaxpbsa.functional.finite_size import WIGNER_SC
    Ls = np.array([L for L, _ in scan])
    E = np.array([float(r["raw_energy"]) for _, r in scan])
    coef = np.linalg.lstsq(np.vstack([np.ones_like(Ls), 1 / Ls, 1 / Ls ** 3]).T, E, rcond=None)[0]
    b_th = KE * WIGNER_SC / 2 * (1 / 78.54 - 1.0)
    rel = abs(coef[1] - b_th) / abs(b_th)
    print(f"slope fit {coef[1]:.4f} predicted {b_th:.4f} rel {rel:.3e}")
    assert rel <= TOL_SLOPE


def test_corrected_energy_removes_leading_term(scan):
    raw = np.array([float(r["raw_energy"]) for _, r in scan])
    cor = np.array([float(r["corrected_energy"]) for _, r in scan])
    assert np.allclose(cor, raw + np.array([float(r["correction"]) for _, r in scan]), rtol=1e-14)
    spread_raw, spread_cor = np.ptp(raw), np.ptp(cor)
    print(f"spread raw {spread_raw:.3f} corrected {spread_cor:.3f}")
    assert spread_cor <= TOL_SPREAD_RATIO * spread_raw
    d = np.abs(np.diff(cor))                       # 剩余 O(1/L³)：相邻盒长的差逐档缩小
    assert np.all(d[1:] < d[:-1])


def test_corrected_vs_open_boundary(scan):
    n = 97
    eo = float(Engine(pb_model(1.0, 78.54, boundary="sdh"), Grid((0.0,) * 3, (n,) * 3, H), A,
                      SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)).energy(_ion(n)))
    last = float(scan[-1][1]["corrected_energy"])
    rel = abs(last - eo) / abs(eo)
    print(f"L {scan[-1][0]:.2f} corrected {last:.4f} open {eo:.4f} rel {rel:.3e}")
    assert rel <= TOL_OPEN


def test_gradients_and_neutral():
    eng = _eng(32)
    s = System.create(np.array([[0.7, 0.8, 0.8], [0.95, 0.8, 0.8]]), np.array([1.0, 0.5]), np.array([A, A]))
    r = eng.finite_size_report(s)
    corr = lambda q, L: _corr_formula(q, L)      # noqa: E731
    L = 32 * H
    st = 1e-6
    fd_q = (corr(1.5 + st, L) - corr(1.5 - st, L)) / (2 * st)
    fd_L = (corr(1.5, L + st) - corr(1.5, L - st)) / (2 * st)
    assert float(r["correction"]) == pytest.approx(corr(1.5, L), rel=1e-14)
    assert np.allclose(np.asarray(r["dcorrection_dcharges"]), fd_q, rtol=1e-8)
    assert float(r["dcorrection_dbox"]) == pytest.approx(fd_L, rel=1e-8)
    neu = eng.finite_size_report(s.replace(charges=jnp.asarray([1.0, -1.0])))
    assert float(neu["correction"]) == 0.0 and not np.any(np.asarray(neu["dcorrection_dcharges"]))


def _corr_formula(Q, L):
    from jaxpbsa.functional.finite_size import WIGNER_SC
    return -KE * WIGNER_SC * Q * Q / (2 * L) * (1 / 78.54 - 1.0)


def test_unsupported_rejected():
    s = _ion(32)
    for m, g in ((pb_model(1.0, 78.54, salt_molar=0.15, boundary="periodic"), Grid((0.0,) * 3, (32,) * 3, H)),
                 (pb_model(1.0, 78.54, boundary="periodic"), Grid((0.0,) * 3, (32, 32, 40), H)),
                 (pb_model(1.0, 78.54, boundary="periodic", background="none"), Grid((0.0,) * 3, (32,) * 3, H)),
                 (pb_model(1.0, 78.54, boundary="sdh"), Grid((0.0,) * 3, (33,) * 3, H))):
        e = Engine(m, g, A, CFG)
        assert e.capabilities()["finite_size"] is False
        with pytest.raises(ValueError):
            e.finite_size_report(s)
    assert _eng(32).capabilities()["finite_size"] is True


# 181 CPU 实测（t5_green.log）：斜率（a + b/L + c/L³ 拟合）对预测 2.0e-4；修正后 / 原始能量极差 4.712/76.368 = 0.062；
# L 2.4 nm 修正后对 sdh 97³ 开放边界 1.57e-3。均取实测 × 10
TOL_SLOPE = 2.0e-3
TOL_SPREAD_RATIO = 0.62
TOL_OPEN = 1.6e-2
