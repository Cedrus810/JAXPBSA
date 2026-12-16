"""FS1 探针：周期无盐单离子，固定 h 与相位，4 档盒长；原始能量 vs 1/L，对照 Wigner 预测与 sdh 开放边界。"""
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig
KE = 138.935456          # kJ·nm/mol/e²（同 OpenMM ONE_4PI_EPS0）
XI = -2.837297
h, a = 0.05, 0.2
cfg = SolveConfig(tol=1e-12, max_iter=5000)
rows = []
for n in (24, 32, 40, 48, 64):
    L = n * h
    pos = np.array([[n // 2 * h + 0.013, n // 2 * h + 0.007, n // 2 * h + 0.019]])   # 相位固定
    s = System.create(pos, np.array([1.0]), np.array([a]))
    m = pb_model(1.0, 78.54, boundary="periodic")
    e = float(Engine(m, Grid((0.0,) * 3, (n,) * 3, h), a, cfg).energy(s))
    th = KE * XI / (2 * L) * (1 / 78.54 - 1 / 1.0)
    rows.append((L, e, th))
    print(f"L {L:.2f} raw {e:.6f} wigner {th:.6f} corrected {e - th:.6f}", flush=True)
Ls = np.array([r[0] for r in rows]); E = np.array([r[1] for r in rows])
A = np.vstack([np.ones_like(Ls), 1 / Ls]).T
coef = np.linalg.lstsq(A, E, rcond=None)[0]
b_th = KE * XI / 2 * (1 / 78.54 - 1)
print(f"fit E = {coef[0]:.6f} + {coef[1]:.6f}/L ; predicted slope {b_th:.6f} ; rel {abs(coef[1]-b_th)/abs(b_th):.3e}")
# 开放边界参照：sdh 无盐（= coulomb 边界）大盒，同 h 同相位
n = 97
pos = np.array([[n // 2 * h + 0.013, n // 2 * h + 0.007, n // 2 * h + 0.019]])
s = System.create(pos, np.array([1.0]), np.array([a]))
eo = float(Engine(pb_model(1.0, 78.54, boundary="sdh"), Grid((0.0,) * 3, (n,) * 3, h), a, SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)).energy(s))
print(f"sdh open-boundary reference (97^3) {eo:.6f}")
