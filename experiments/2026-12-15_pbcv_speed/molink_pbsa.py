"""molink `jax_mlp` 基本形式适配器：CLN025 PBSA CV 偏置能 E = lam · (s_PBSA − s_offset)（2026-12-15）。

用户 2026-12-15 原话："前面加速 然后 molink 一点？"。目的：用 molink 的 JaxForce（PJRT 在 OpenMM 进程内执行导出的
StableHLO）替掉 PythonForce + CustomCVForce 回调，去掉每步 Python / 主机往返开销。molink 代码不改，只用它的
`python -m molink.jaxmlp.export --model molink_pbsa:load`。

s_PBSA 与 ../2026-12-12_cln025_pbsa/paired.py 的 `pbsa_fp32` 相同：
  U_RF：fp32，97³ h 0.5 Å，MG-PCG tol 1e-5，sdh 边界，库仑参考态（DST），包络定理（求解 stop_gradient，对 ΔJ* − ΔW_out 求导）；
  γ·A_smooth：fp32 平滑 SASA（w 0.1 Å，960 点）。
`value_and_grad(energy)` 由导出工具做，结果即包络力（与 pbcv.PBCV.urf_vg 同一公式）。
全局参数：lam（默认 0，Context.setParameter 可改）；s_offset（kJ/mol）是导出时定的常数，只平移能量。
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (str(EXP / "2026-12-12_cln025_pbsa"),):
    if p not in sys.path:
        sys.path.insert(0, p)


class PBSAModel:
    name = "cln025_pbsa_cv"
    globals = ["lam"]   # molink export 基本形式 + G ≥ 2 时 donate 下标算错（export.py:284，range(2+ng, 5+ng)），只用 1 个

    def __init__(self, config, symbols):
        import jax
        import jax.numpy as jnp
        import numpy as np
        import pbsa_cv as P  # sets sys.path for jaxpbsa / pbcv / cln025
        import cln025 as C
        import pbcv
        from jaxpbsa.constants import KT_TO_KCAL
        from jaxpbsa.functional.lower import lower
        from jaxpbsa.pb.grid import GridSpec
        from jaxpbsa.pb.single_state import SolveConfig

        C.GRID_CHOICE = "h05n97"
        prm, crd, sysm, npep = C.load_system("native")
        if len(symbols) != sysm.getNumParticles():
            raise ValueError(f"symbols {len(symbols)} != system particles {sysm.getNumParticles()}")
        q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
        self.npep = npep
        self.globals_default = [float(config.get("lam", 0.0))]
        self.s_offset = float(config.get("s_offset", 0.0))   # 只平移能量，不影响力；f64 能量输出不需要它保有效位
        dt = jnp.float32
        h, nn = 0.5, 97
        grid = GridSpec(tuple([-0.5 * (nn - 1) * h] * 3), (nn, nn, nn), h)
        cen = jnp.asarray(np.asarray(grid.origin) + 0.5 * (np.asarray(grid.shape) - 1) * h, dt)
        cfg = SolveConfig(tol=1e-5, max_iter=20000, use_mg=True)
        Ls = lower(pbcv.MODEL, grid, float(rad.max()))
        Lr = lower(pbcv.MODEL.reference("coulomb"), grid, float(rad.max()))
        qj, rj = jnp.asarray(q, dt), jnp.asarray(rad, dt)
        R = jnp.asarray(rad + P.PROBE_RADIUS, dt)
        u = jnp.asarray(P.golden_spiral(P.N_POINTS), dt)
        w = float(config.get("sa_w", P.W_DEFAULT))
        to_kj = KT_TO_KCAL * 4.184

        def s_pbsa(x):                               # x: f32 [npep,3] Å -> kJ/mol
            placed = x - jnp.mean(x, axis=0) + cen
            fs, fr = Ls.fields(placed, qj, rj), Lr.fields(placed, qj, rj)
            us = jax.lax.stop_gradient(Ls.solve(jax.lax.stop_gradient(fs), cfg).u)
            ur = jax.lax.stop_gradient(Lr.solve(jax.lax.stop_gradient(fr), cfg).u)
            dj = Ls.energy(us, fs) - Lr.energy(ur, fr)
            dw = Ls.exterior_energy(placed, qj, rj) - Lr.exterior_energy(placed, qj, rj)
            area = jnp.sum(P.smooth_area(x, R, u, w))
            return (dj - dw) * to_kj + P.GAMMA_KJ * area + P.BETA_KJ

        self._s = s_pbsa

    def type_index(self, symbols):
        # 导出工具要求的接口；本模型不按元素取参数（电荷、半径来自 prmtop），原样返回下标
        return list(range(len(symbols)))

    def energy(self, pos_nm, box, g):
        import jax.numpy as jnp
        x = (pos_nm[: self.npep] * 10.0).astype(jnp.float32)
        lam, off = (g[0] if g is not None else 0.0), self.s_offset
        return lam * (self._s(x).astype(jnp.float64) - off)


def load(config, symbols):
    return PBSAModel(config, symbols)
