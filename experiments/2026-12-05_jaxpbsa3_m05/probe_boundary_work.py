"""盒外场能修正 W_out = −(1/8πl_B)∮ g ε_b ∂_n g dS（梯形求积，∂_n g 对 2.0 边界函数做 jvp）。
检验 U = ΔJ* + ΔW_out 与 ½ρᵀΔu（能量）及其包络力与伴随力（力）。"""
import json, math
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import implicit_solve
from jaxpbsa.constants import BJERRUM_VAC, COULOMB_K, KT_TO_KCAL
from jaxpbsa.functional import PBModel, lower
from jaxpbsa.pb.boundary import sdh_boundary_values
from jaxpbsa.pb.charges import interpolate_bspline
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.operator import coulomb_boundary_values, dh_boundary_values
from jaxpbsa.pb.single_state import SolveConfig

def g_at(L, pts, coords, q, radii):
    m = L.model; kappa = float(np.sqrt(L.kappa2_phys)) if L.kappa2_phys > 0 else 0.0
    if m.boundary == "coulomb":
        return coulomb_boundary_values(pts, coords, q, m.eps_in)
    if m.boundary == "dh_netcharge":
        dist = jnp.linalg.norm(coords - L.center, axis=1)
        a = jnp.max(jnp.where(q != 0, dist, -jnp.inf)) + m.ion_radius
        return dh_boundary_values(pts, L.center, q.sum(), m.eps_out, kappa, a)
    if m.boundary == "sdh":
        return sdh_boundary_values(pts, coords, q, radii, m.eps_in, m.eps_out, kappa)
    raise ValueError(m.boundary)

def faces(G):
    o, n, h = np.asarray(G.origin), G.shape, G.h
    out = []
    for ax in range(3):
        a1, a2 = [i for i in range(3) if i != ax]
        u1 = o[a1] + h * np.arange(n[a1]); u2 = o[a2] + h * np.arange(n[a2])
        w1 = np.full(n[a1], h); w1[[0, -1]] *= 0.5; w2 = np.full(n[a2], h); w2[[0, -1]] *= 0.5
        P1, P2 = np.meshgrid(u1, u2, indexing="ij"); W = np.outer(w1, w2).ravel()
        for side, val in ((-1.0, o[ax]), (1.0, o[ax] + h * (n[ax] - 1))):
            pts = np.zeros((P1.size, 3)); pts[:, ax] = val; pts[:, a1] = P1.ravel(); pts[:, a2] = P2.ravel()
            nrm = np.zeros(3); nrm[ax] = side
            out.append((jnp.asarray(pts), jnp.asarray(W), jnp.asarray(nrm)))
    return out

def w_out(L, G, coords, q, radii, eps_b):
    if L.model.boundary == "zero":
        return 0.0
    tot = 0.0
    for pts, W, nrm in faces(G):
        f = lambda p: g_at(L, p, coords, q, radii)
        g, dg = jax.jvp(f, (pts,), (jnp.broadcast_to(nrm, pts.shape),))
        tot = tot + jnp.sum(W * (-g * eps_b * dg))
    return tot / (8 * math.pi * BJERRUM_VAC)   # kT

cfg = SolveConfig(tol=1e-10, max_iter=50000)
out = {}
cases = {"born_eps1": (GridSpec((-6., -6., -6.), (49, 49, 49), 0.25), jnp.asarray([[0., 0., 0.]]), jnp.asarray([1.0]), jnp.asarray([2.0]), "dh_netcharge"),
         "ion_offcenter_dh": (GridSpec((-8., -8., -8.), (65, 65, 65), 0.25), jnp.asarray([[1.0, 0.3, -0.4]]), jnp.asarray([1.0]), jnp.asarray([2.0]), "dh_netcharge"),
         "ion_offcenter_sdh": (GridSpec((-8., -8., -8.), (65, 65, 65), 0.25), jnp.asarray([[1.0, 0.3, -0.4]]), jnp.asarray([1.0]), jnp.asarray([2.0]), "sdh"),
         "dipole_sdh": (GridSpec((-8., -8., -8.), (65, 65, 65), 0.25), jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.0, -1.0]), jnp.asarray([1.8, 1.6]), "sdh")}
for name, (G, c, q, r, bc) in cases.items():
    m = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, boundary=bc)
    Ls, Lr = lower(m, G, float(r.max())), lower(m.reference("coulomb"), G, float(r.max()))
    def U(cc):
        fs, fr = Ls.fields(cc, q, r), Lr.fields(cc, q, r)
        us = jax.lax.stop_gradient(Ls.solve(jax.lax.stop_gradient(fs), cfg).u)
        ur = jax.lax.stop_gradient(Lr.solve(jax.lax.stop_gradient(fr), cfg).u)
        dj = Ls.energy(us, fs) - Lr.energy(ur, fr)
        dw = w_out(Ls, G, cc, q, r, m.eps_out) - w_out(Lr, G, cc, q, r, m.eps_in)
        return (dj + dw) * KT_TO_KCAL, (dj * KT_TO_KCAL, dw * KT_TO_KCAL)
    def half(cc):
        fs, fr = Ls.fields(cc, q, r), Lr.fields(cc, q, r)
        us, ur = implicit_solve(Ls, fs, cfg).u, implicit_solve(Lr, fr, cfg).u
        return 0.5 * jnp.sum(q * (interpolate_bspline(us, cc, G, 4) - interpolate_bspline(ur, cc, G, 4))) * KT_TO_KCAL
    (u, (dj, dw)), gu = jax.jit(jax.value_and_grad(U, has_aux=True))(c)
    eh, gh = jax.jit(jax.value_and_grad(half))(c)
    row = {"U_env": float(u), "deltaJ": float(dj), "deltaW_out": float(dw), "half_rho_du": float(eh),
           "U_minus_half": float(u - eh), "F_env": (-np.asarray(gu)).tolist(), "F_half": (-np.asarray(gh)).tolist(),
           "F_maxabs_diff": float(np.abs(np.asarray(gu) - np.asarray(gh)).max()), "F_half_max": float(np.abs(np.asarray(gh)).max())}
    if name == "born_eps1":
        row["born_analytic"] = -0.5 * COULOMB_K * (1 - 1 / 78.54) / 2.0
    out[name] = row; print(name, json.dumps(row), flush=True)
json.dump(out, open("experiments/2026-12-05_jaxpbsa3_m05/probe_boundary_work.json", "w"), indent=1)
