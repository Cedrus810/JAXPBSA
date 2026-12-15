"""离线复查 yayoi06 起点 2 λ=0 轨迹里 PB 回调梯度出现 inf（2026-12-12）：逐帧分开算 PB 与 SA 的 fp32 值与梯度，各重复 3 次。"""
import json, sys
import numpy as np
sys.argv = [sys.argv[0]]
import paired as Pd
import pbsa_cv as P
import cln025 as C
import jax.numpy as jnp
C.GRID_CHOICE = "h05n97"
prm, sysm, npep = Pd.base_system()
q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
cv, _ = C.make_cv(prm, sysm, npep, dtype="fp32")
sa = P.make_sa(rad, P.W_DEFAULT, dtype=jnp.float32)[0]
X = np.load("paired/start2_lam0.npz")["X"]
bad = {"pb": 0, "sa": 0, "pb_s": 0, "sa_s": 0}
first = {}
for rep in range(3):
    for i, x in enumerate(X):
        s, g, info = cv("urf", x.astype(np.float64))
        A, gA = sa(jnp.asarray(x, jnp.float32))
        for k, ok in (("pb", np.isfinite(g).all()), ("sa", np.isfinite(np.asarray(gA)).all()),
                      ("pb_s", np.isfinite(s)), ("sa_s", np.isfinite(float(A)))):
            if not ok:
                bad[k] += 1
                first.setdefault(k, (rep, i))
print(json.dumps({"frames": len(X), "repeats": 3, "nonfinite_counts": bad, "first": first}))
