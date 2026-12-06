"""M08 HVP：spl4 表面二阶导、HVP vs 力的中心差分、6×6 Hessian 对称性、fwd-over-rev 参照（181 CPU fp64，33³）。"""
import json, time
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import implicit_solve, make_energy_force, make_hvp
from jaxpbsa.constants import KT_TO_KCAL
from jaxpbsa.functional import Ions, LinearSalt, PBModel, lower
from jaxpbsa.functional.surface import spline_accessibility_stable
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.pb.surface_spline import spline_offsets

OUT = "experiments/2026-12-05_jaxpbsa3_m08/probe_m08_wout.json"
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
C, Q, R = jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.0, -0.6]), jnp.asarray([1.8, 1.6])
CFG = SolveConfig(tol=1e-13, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
res = {}
def dump(): json.dump(res, open(OUT, "w"), indent=1)

# 1. spl4 表面二阶导（稳定求值 + log 空间连乘）
off = spline_offsets(1.8, 0.3, 2.0, G.h)
rng = np.random.default_rng(0)
W = {k: jnp.asarray(rng.normal(size=s)) for k, s in (("s_x", (32, 33, 33)), ("s_y", (33, 32, 33)), ("s_z", (33, 33, 32)), ("access", (33, 33, 33)))}
def S(c):
    a = spline_accessibility_stable(c, R, G, 0.3, 2.0, 4, off)
    return sum(jnp.sum(W[k] * a[k]) for k in W)
gS = jax.jit(jax.grad(S))
e = jnp.zeros_like(C).at[0, 0].set(1.0).at[1, 1].set(0.7)
d2 = float(jnp.sum(jax.jit(lambda c: jax.jvp(jax.grad(S), (c,), (e,))[1])(C) * e))
row = {"d2_ad": d2}
for d in (1e-3, 1e-4, 1e-5, 1e-6):
    fd = float(jnp.sum((gS(C + d * e) - gS(C - d * e)) * e) / (2 * d))
    row[str(d)] = abs(fd - d2)
a = spline_accessibility_stable(C, R, G, 0.3, 2.0, 4, off)
pos = jnp.concatenate([a[k].ravel() for k in W]); pos = pos[(pos > 0) & (pos < 1)]
row["min_s_in_band"] = float(pos.min()); row["n_in_band"] = int(pos.size)
res["surface_d2"] = row; print("surface_d2", row, flush=True); dump()

models = {"lin_sdh_coulomb": (PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh"), "coulomb"),
          "npb_zero": (PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15))), "zero")}
for name, (m, rb) in models.items():
    hvp = make_hvp(m, G, 1.8, CFG, rb, 1e-13)
    ef = make_energy_force(m, G, 1.8, CFG, rb)
    def grads(c, q, r):
        o = ef(c, q, r); return -np.asarray(o["force_kcal_mol_A"]), np.asarray(o["dE_dq"]), np.asarray(o["dE_dradii"])
    tc = jnp.asarray(np.random.default_rng(1).normal(size=C.shape)); tq = jnp.asarray([0.3, -0.2]); tr = jnp.zeros_like(R)
    t0 = time.perf_counter(); Hc, Hq, Hr = hvp(C, Q, R, tc, tq, tr); jax.block_until_ready(Hc); t_first = time.perf_counter() - t0
    t0 = time.perf_counter(); Hc, Hq, Hr = hvp(C, Q, R, tc, tq, tr); jax.block_until_ready(Hc); t_hvp = time.perf_counter() - t0
    t0 = time.perf_counter(); grads(C, Q, R); t_grad = time.perf_counter() - t0
    row = {"Hc": np.asarray(Hc).tolist(), "Hq": np.asarray(Hq).tolist(), "t_hvp_s": t_hvp, "t_hvp_first_s": t_first, "t_energy_force_s": t_grad, "fd": {}}
    for d in (1e-3, 1e-4, 1e-5):
        gp, gm = grads(C + d * tc, Q + d * tq, R), grads(C - d * tc, Q - d * tq, R)
        fc, fq = (gp[0] - gm[0]) / (2 * d), (gp[1] - gm[1]) / (2 * d)
        row["fd"][str(d)] = {"coords_maxabs": float(np.abs(fc - np.asarray(Hc)).max()), "q_maxabs": float(np.abs(fq - np.asarray(Hq)).max())}
    row["Hc_max"] = float(np.abs(np.asarray(Hc)).max())
    # 6×6 坐标 Hessian
    basis = jnp.eye(6).reshape(6, 2, 3)
    Hcols = hvp(C, Q, R, basis, jnp.zeros((6, 2)), jnp.zeros((6, 2)))[0]
    H = np.asarray(Hcols).reshape(6, 6).T
    row["sym_rel"] = float(np.linalg.norm(H - H.T) / np.linalg.norm(H)); row["H_eigs"] = np.linalg.eigvalsh(0.5 * (H + H.T)).tolist()
    # fwd-over-rev 参照
    Ls, Lr = lower(m, G, 1.8), lower(m.reference(rb), G, 1.8)
    def dj(c, q):
        fs, fr = Ls.fields(c, q, R), Lr.fields(c, q, R)
        return (Ls.energy(implicit_solve(Ls, fs, CFG, 1e-13).u, fs) - Lr.energy(implicit_solve(Lr, fr, CFG, 1e-13).u, fr) - (Ls.exterior_energy(c, q, R) - Lr.exterior_energy(c, q, R))) * KT_TO_KCAL
    try:
        ref = jax.jit(lambda: jax.jvp(jax.grad(dj, argnums=(0, 1)), (C, Q), (tc, tq))[1])()
        row["fwd_over_rev"] = {"coords_maxabs": float(jnp.abs(ref[0] - Hc).max()), "q_maxabs": float(jnp.abs(ref[1] - Hq).max())}
    except Exception as ex:
        row["fwd_over_rev"] = {"error": f"{type(ex).__name__}: {str(ex)[:500]}"}
    res[name] = row; print(name, json.dumps({k: v for k, v in row.items() if k not in ("Hc",)}), flush=True); dump()
