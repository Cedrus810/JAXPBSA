"""M13：路径导数（解析与 λ 差分）、拟合梯度（θ 差分）、合成数据恢复与可辨识性（181 CPU fp64，33³ h=0.5）。"""
import json, time
import jax, jax.numpy as jnp, numpy as np
from scipy.optimize import minimize
from jaxpbsa.autodiff import make_implicit_energy
from jaxpbsa.functional import Ions, LinearSalt, PBModel
from jaxpbsa.inverse import ChargeParam, RadiusParam, make_energy_fit, make_force_fit, sensitivity_svd
from jaxpbsa.paths import make_path_derivatives
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
OUT = "experiments/2026-12-05_jaxpbsa3_m13/probe_m13.json"
G = GridSpec((-8., -8., -8.), (33, 33, 33), 0.5)
CFG = SolveConfig(tol=1e-12, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
C0 = jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]); Q0 = jnp.asarray([1.0, -0.6]); R0 = jnp.asarray([1.8, 1.6])
LIN = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh")
NPB = PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15)))
res = {}
def dump(): json.dump(res, open(OUT, "w"), indent=1)

# A1 电荷缩放（线性）：U = λ²U1
fn = make_path_derivatives(LIN, G, 1.8, CFG, lambda l: (C0, l * Q0, R0))
u1 = float(fn(1.0)["U"]); o = fn(0.7)
res["A1_scaling"] = {"U1": u1, "U_rel": abs(float(o["U"]) - 0.49 * u1) / abs(u1), "dU_rel": abs(float(o["dU"]) - 1.4 * u1) / abs(u1),
                     "d2U_rel": abs(float(o["d2U"]) - 2 * u1) / abs(u1)}
print("A1", res["A1_scaling"], flush=True); dump()
# A2 一般路径
dc = jnp.asarray([[0.3, -0.2, 0.1], [-0.1, 0.25, -0.15]])
path = lambda l: (C0 + l * dc, Q0 * (1 + 0.3 * l ** 2), R0 + 0.1 * jnp.sin(l))
for name, m in (("lin_sdh", LIN), ("npb_zero", NPB)):
    fn = make_path_derivatives(m, G, 1.9, CFG, path)
    lam = 0.4; o = fn(lam); row = {"U": float(o["U"]), "dU": float(o["dU"]), "d2U": float(o["d2U"]), "fd": {}}
    for d in (1e-2, 1e-3, 1e-4):
        p, mm = fn(lam + d), fn(lam - d)
        row["fd"][str(d)] = {"dU_from_U": abs((float(p["U"]) - float(mm["U"])) / (2 * d) - row["dU"]),
                             "d2U_from_dU": abs((float(p["dU"]) - float(mm["dU"])) / (2 * d) - row["d2U"])}
    res[f"A2_{name}"] = row; print("A2", name, json.dumps(row), flush=True); dump()

# C 反演：3 原子、4 构象
base = np.array([[-1.8, 0.1, 0.0], [0.0, 0.0, 0.2], [1.9, -0.1, 0.0]])
confs = [base + np.random.default_rng(i).normal(0, 0.3, base.shape) for i in range(4)]
rad = np.array([1.6, 1.5, 1.7]); q_true = np.array([0.6, -0.9, 0.3]); q0 = np.array([0.3, -0.5, 0.2])
qp = ChargeParam(q0)
E_true = make_implicit_energy(LIN, G, 1.7, CFG)
u_ref = [float(E_true(jnp.asarray(c), jnp.asarray(q_true), jnp.asarray(rad))) for c in confs]
fit = make_energy_fit(LIN, G, 1.7, CFG, confs, u_ref, qp, radii_fixed=rad)
th = jnp.asarray([0.05, -0.02])
L0, gq, _, _ = fit(th)
fd = {}
for d in (1e-3, 1e-4, 1e-5):
    e = jnp.eye(2) * d
    num = np.array([(fit(th + e[i])[0] - fit(th - e[i])[0]) / (2 * d) for i in range(2)])
    fd[str(d)] = float(np.abs(num - np.asarray(gq)).max())
res["C1_energy_fit_grad"] = {"loss": L0, "grad": np.asarray(gq).tolist(), "fd_abs_err": fd}
print("C1", res["C1_energy_fit_grad"], flush=True); dump()
# 半径参数的梯度
rp = RadiusParam(0.5)
fit_r = make_energy_fit(LIN, G, 1.9, CFG, confs, u_ref, qp, rparam=rp)
tr = rp.theta_of(jnp.asarray(rad * 1.05))
Lr, _, gr, _ = fit_r(th, tr); fdr = {}
for d in (1e-3, 1e-4, 1e-5):
    e = jnp.eye(3) * d
    num = np.array([(fit_r(th, tr + e[i])[0] - fit_r(th, tr - e[i])[0]) / (2 * d) for i in range(3)])
    fdr[str(d)] = float(np.abs(num - np.asarray(gr)).max())
res["C1_radius_grad"] = {"loss": Lr, "grad": np.asarray(gr).tolist(), "fd_abs_err": fdr}
print("C1r", res["C1_radius_grad"], flush=True); dump()
# 力拟合梯度（混合二阶，rev-over-rev 经隐式解）
f_ref = [np.asarray(-jax.grad(E_true)(jnp.asarray(c), jnp.asarray(q_true), jnp.asarray(rad))) for c in confs[:2]]
ff = make_force_fit(LIN, G, 1.7, CFG, confs[:2], f_ref, qp, rad)
try:
    Lf, gf = ff(th); fdf = {}
    for d in (1e-3, 1e-4, 1e-5):
        e = jnp.eye(2) * d
        num = np.array([(float(ff(th + e[i])[0]) - float(ff(th - e[i])[0])) / (2 * d) for i in range(2)])
        fdf[str(d)] = float(np.abs(num - np.asarray(gf)).max())
    res["C2_force_fit_grad"] = {"loss": float(Lf), "grad": np.asarray(gf).tolist(), "fd_abs_err": fdf}
except Exception as ex:
    res["C2_force_fit_grad"] = {"error": f"{type(ex).__name__}: {str(ex)[:400]}"}
print("C2", res["C2_force_fit_grad"], flush=True); dump()
# 恢复
calls = {"n": 0}
def f_and_g(t):
    calls["n"] += 1; L, g, _, _ = fit(jnp.asarray(t)); return float(L), np.asarray(g, float)
t0 = time.perf_counter()
sol = minimize(f_and_g, np.zeros(2), jac=True, method="L-BFGS-B", options={"gtol": 1e-12, "ftol": 1e-20, "maxiter": 200})
q_fit = np.asarray(qp(jnp.asarray(sol.x)))
pred = lambda t: jnp.stack([E_true(jnp.asarray(c), qp(t), jnp.asarray(rad)) for c in confs])
s, vt = sensitivity_svd(pred, sol.x)
res["C3_recovery"] = {"q_true": q_true.tolist(), "q_start": q0.tolist(), "q_fit": q_fit.tolist(), "max_abs_err": float(np.abs(q_fit - q_true).max()),
                      "loss_final": float(sol.fun), "n_eval": calls["n"], "message": str(sol.message), "seconds": time.perf_counter() - t0,
                      "jac_singular_values": s.tolist()}
print("C3", res["C3_recovery"], flush=True); dump()
