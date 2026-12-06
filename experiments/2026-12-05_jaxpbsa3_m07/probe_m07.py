"""M07 隐式微分：δ 扫描、前向/反向一致、对包络与 2.0、充电积分（181 CPU fp64，33³ h=0.5）。"""
import json
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import implicit_solve, make_energy_force
from jaxpbsa.functional import Ions, LinearSalt, PBModel, lower, metric_constant
from jaxpbsa.pb.charges import interpolate_bspline
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig, solve_state_diff
from jaxpbsa.constants import KT_TO_KCAL

OUT = "experiments/2026-12-05_jaxpbsa3_m07/probe_m07.json"
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
c, q, r = jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.0, -0.6]), jnp.asarray([1.8, 1.6])
CFG = SolveConfig(tol=1e-13, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
res = {}
def dump(): json.dump(res, open(OUT, "w"), indent=1)
models = {"npb_zero": PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15))),
          "lin_sdh": PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh")}
for name, m in models.items():
    L = lower(m, G, 1.8)
    def obs(cc, qq, rr):   # 原子势加权和 Σ q_i u(r_i)（kT），不是能量
        u = implicit_solve(L, L.fields(cc, qq, rr), CFG, 1e-13).u
        return jnp.sum(qq * interpolate_bspline(u, cc, G, 4))
    obs_j = jax.jit(obs)
    gc, gq, gr = jax.jit(jax.grad(obs, argnums=(0, 1, 2)))(c, q, r)
    row = {}
    for cname, which, idx in (("R0x", "c", (0, 0)), ("R1y", "c", (1, 1)), ("q0", "q", (0,)), ("a1", "r", (1,))):
        g = float({"c": gc, "q": gq, "r": gr}[which][idx]); errs = {}
        for d in (1e-3, 1e-4, 1e-5):
            def at(s):
                return float(obs_j(c.at[idx].add(s) if which == "c" else c, q.at[idx].add(s) if which == "q" else q,
                                   r.at[idx].add(s) if which == "r" else r))
            errs[str(d)] = abs((at(d) - at(-d)) / (2 * d) - g)
        row[cname] = {"grad": g, "abs_err": errs}
    res[f"fd/{name}"] = row; print("fd", name, json.dumps(row), flush=True); dump()
    # 前向 vs 反向
    rng = np.random.default_rng(1); tc = jnp.asarray(rng.normal(size=c.shape)); tq = jnp.asarray(rng.normal(size=q.shape)); tr = jnp.asarray(rng.normal(size=r.shape))
    _, jv = jax.jit(lambda: jax.jvp(obs, (c, q, r), (tc, tq, tr)))()
    rv = float(jnp.sum(gc * tc) + jnp.sum(gq * tq) + jnp.sum(gr * tr))
    res[f"fwd_rev/{name}"] = {"jvp": float(jv), "grad_dot": rv, "rel": abs(float(jv) - rv) / abs(rv)}
    print("fwd_rev", name, res[f"fwd_rev/{name}"], flush=True); dump()
    # J*(隐式 u) 全梯度 vs 包络
    rb = "coulomb" if m.boundary == "sdh" else "zero"
    Lr = lower(m.reference(rb), G, 1.8)
    def dJ(cc):
        fs, fr = L.fields(cc, q, r), Lr.fields(cc, q, r)
        return (L.energy(implicit_solve(L, fs, CFG, 1e-13).u, fs) - Lr.energy(implicit_solve(Lr, fr, CFG, 1e-13).u, fr)) * KT_TO_KCAL
    f_imp = -np.asarray(jax.jit(jax.grad(dJ))(c))
    f_env = np.asarray(make_energy_force(m, G, 1.8, CFG, rb)(c, q, r)["force_kcal_mol_A"])
    res[f"vs_envelope/{name}"] = {"maxabs": float(np.abs(f_imp - f_env).max()), "Fmax": float(np.abs(f_env).max())}
    print("vs_envelope", name, res[f"vs_envelope/{name}"], flush=True); dump()

# 线性：对场的梯度 vs 2.0 solve_state_diff
L = lower(models["lin_sdh"], G, 1.8); f = jax.jit(L.fields)(c, q, r)
w = jnp.asarray(np.random.default_rng(2).normal(size=G.shape))
g3 = jax.grad(lambda ff: jnp.sum(w * implicit_solve(L, ff, CFG, 1e-13).u))(f)
g2 = jax.grad(lambda ff: jnp.sum(w * solve_state_diff(ff, G, CFG).u))(f)
res["vs_2_0_fields"] = {k: float(jnp.abs(getattr(g3, k) - getattr(g2, k)).max() / jnp.abs(getattr(g2, k)).max()) for k in ("b", "eps_x", "kbar2", "u_bc")}
print("vs_2_0_fields", res["vs_2_0_fields"], flush=True); dump()

# 充电积分（NPB 零边界）
L = lower(models["npb_zero"], G, 1.8); f = jax.jit(L.fields)(c, q, r)
J1 = float(L.energy(L.solve(f, CFG).u, f)); cst = metric_constant(G.h)
ci = {}
for n in (2, 4, 6, 8, 12):
    x, wt = np.polynomial.legendre.leggauss(n); t = 0.5 * (x + 1); wt = 0.5 * wt
    s = 0.0
    for ti, wi in zip(t, wt):
        ft = f._replace(b=f.b * ti); s += wi * float(cst * jnp.sum(f.b * L.solve(ft, CFG).u))
    ci[str(n)] = {"integral": s, "rel_diff": abs(s - J1) / abs(J1)}
res["charging"] = {"J1": J1, "gauss_legendre": ci}
print("charging", json.dumps(res["charging"]), flush=True); dump()
