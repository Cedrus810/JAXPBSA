"""平滑球（spl4 介电）中偏心点电荷反应场能的一维精确参考（与 3D 网格无关；总稿 §16.1 解析/独立参考）。

2026-12-05 用于查清 M05 Kirkwood 外推的 2.1%（experiments/2026-12-05_jaxpbsa3_kirkwood/README.md）。

ε(r) = ε_in + (ε_out − ε_in)·S(r)，S = t⁴(35 − 84t + 70t² − 20t³)，t = (r − (R − w))/(2w)（3.0 functional/surface.py）。
电荷 q 在距球心 s 处（s < R − w，均匀 ε_in 区）。多极 n 的径向方程 (ε r² f′)′ − n(n+1) ε f = 0：
从 r_max ≥ R + w 处的衰减解 f = r^{−n−1} 向内积分到 r1 = R − w，在均匀区写成 f = α r^{−n−1} + β r^n，
反应场能 E = ½ k q² Σ_n (β_n/α_n) s^{2n} / ε_in（推导见 README）。尖锐界面（w → 0）时即 Kirkwood 级数。
单位：Å、e、kcal/mol（k = COULOMB_K），与 M05 一致。
"""
import numpy as np
from scipy.integrate import solve_ivp

from jaxpbsa.constants import COULOMB_K


def S(r, R, w):
    t = np.clip((r - (R - w)) / (2 * w), 0.0, 1.0)
    return t ** 4 * (35 + t * (-84 + t * (70 - 20 * t)))


def beta_over_alpha(n, R, w, ei, eo):
    r1, r2 = R - w, R + w
    eps = lambda r: ei + (eo - ei) * S(r, R, w)  # noqa: E731

    # y = (f, z)，z = ε r² f′
    def rhs(r, y):
        e = eps(r)
        return [y[1] / (e * r * r), n * (n + 1) * e * y[0]]

    f0 = r2 ** (-n - 1)
    z0 = eo * r2 * r2 * (-(n + 1)) * r2 ** (-n - 2)
    sol = solve_ivp(rhs, (r2, r1), [f0, z0], method="DOP853", rtol=1e-13, atol=1e-300)
    f, z = sol.y[0, -1], sol.y[1, -1]
    fp = z / (ei * r1 * r1)
    # f = α r^{-n-1} + β r^n ; f' = -(n+1) α r^{-n-2} + n β r^{n-1}
    m = np.array([[r1 ** (-n - 1), r1 ** n], [-(n + 1) * r1 ** (-n - 2), n * r1 ** (n - 1) if n > 0 else 0.0]])
    a, b = np.linalg.solve(m, [f, fp])
    return b / a


def energy(R, w, s, ei=1.0, eo=78.54, nmax=60, q=1.0):
    tot = 0.0
    for n in range(nmax if s > 0 else 1):
        tot += beta_over_alpha(n, R, w, ei, eo) * s ** (2 * n)
    return 0.5 * COULOMB_K * q * q * tot / ei


def kirkwood(ei, eo, a, s, nmax=80):
    return 0.5 * COULOMB_K * sum((n + 1) * (ei - eo) / (ei * (n * ei + (n + 1) * eo)) * s ** (2 * n) / a ** (2 * n + 1)
                                 for n in range(nmax))
