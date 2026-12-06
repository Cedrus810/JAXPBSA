"""3D 引擎 vs 平滑球的一维精确解（jaxpbsa/diagnostics/radial.py；experiments/2026-12-05_jaxpbsa3_kirkwood/README.md）。

容差依据：M05 的 3D 结果（h = 0.125 Å，w = 0.3 Å，盒半长 6 Å，MG tol 1e-9，溶剂 sdh / 参考 coulomb）对一维精确值：
Born 7.8e-4、Kirkwood（s = 1 Å）9.3e-4（相对）。取 × 10 → 9.3e-3。
一维参考自身：w → 0 时趋向尖锐 Kirkwood 解析值（w = 0.002 Å 时 Born 6.6e-4、Kirkwood 1.1e-3，按 w 线性下降）。
"""
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from jaxpbsa.autodiff import make_energy
from jaxpbsa.diagnostics import kirkwood, smoothed_sphere_energy
from jaxpbsa.functional import PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

TOL_3D = 9.3e-3
LH, H, W = 6.0, 0.125, 0.3
N = int(round(2 * LH / H)) + 1
G = GridSpec((-LH,) * 3, (N, N, N), H)
CFG = SolveConfig(tol=1e-9, max_iter=50000, use_mg=True)


def test_radial_reference_tends_to_sharp_kirkwood():
    for s in (0.0, 1.0):
        ana = kirkwood(1.0, 78.54, 2.0, s)
        b1 = smoothed_sphere_energy(2.0, 0.01, s) - ana
        b2 = smoothed_sphere_energy(2.0, 0.005, s) - ana
        assert abs(b2) < abs(b1) and abs(b1 / b2 - 2.0) < 0.05  # 小 w 时偏差 ∝ w


def test_engine_matches_smoothed_sphere():
    m = PBModel(eps_in=1.0, eps_out=78.54, swin=W, electrolyte=None, ion_radius=2.0, boundary="sdh")
    cases = {"born": ([[0., 0., 0.]], [1.0], [2.0], 0.0),
             "kirkwood_s1": ([[1., 0., 0.], [0., 0., 0.], [-1., 0., 0.]], [1.0, 0.0, 0.0], [0.5, 2.0, 0.5], 1.0)}
    for name, (c, q, r, s) in cases.items():
        c, q, r = (jnp.asarray(x, jnp.float64) for x in (c, q, r))
        u = float(make_energy(m, G, float(r.max()), CFG, "coulomb")(c, q, r))
        ref = smoothed_sphere_energy(2.0, W, s)
        assert abs(u - ref) / abs(ref) <= TOL_3D, (name, u, ref)
