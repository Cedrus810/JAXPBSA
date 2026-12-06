"""3.0 物理测试补齐（总稿 §16.1）：变系数制造解的观测阶；介电平板（点电荷 + 平面介电界面，镜像电荷解析解）。

求解都走 3.0 ``Lowered.solve``：非均匀问题走 PCG + MG，均匀 ε、无盐走 DST（状态按真残差）。
输出 probe_physics.json。181 CPU fp64。
"""
import json
import math
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jaxpbsa.constants import BJERRUM_VAC  # noqa: E402
from jaxpbsa.functional import LinearSalt, PBModel, lower  # noqa: E402
from jaxpbsa.pb.charges import assign_density_bspline_vectorized, source_term  # noqa: E402
from jaxpbsa.pb.grid import GridSpec  # noqa: E402
from jaxpbsa.pb.single_state import PBProblem, SolveConfig  # noqa: E402

OUT = {}
CFG = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)


# ------------------------------------------------------------------------------------------------
# 1. 变系数制造解：−∇·(ε∇u) + κ̄² u = b，Dirichlet 边界取精确解；面 ε 取面中点的值
# ------------------------------------------------------------------------------------------------
L = 8.0


def u_ex(p):
    x, y, z = p
    return jnp.sin(math.pi * x / L) * jnp.sin(2 * math.pi * y / L) * jnp.sin(math.pi * z / L) + 0.1 * x + 0.05 * y * z


def eps_f(p):
    x, y, z = p
    return 2.0 + 0.5 * jnp.sin(math.pi * x / L) * jnp.cos(math.pi * y / L) + 0.3 * z / L


def k2_f(p):
    x, y, z = p
    return 0.3 * (1.0 + 0.5 * jnp.cos(math.pi * x / L) * jnp.sin(math.pi * z / L))


def rhs_f(p, eps_fn, k2_fn):
    flux = lambda q: eps_fn(q) * jax.grad(u_ex)(q)  # noqa: E731
    div = jnp.trace(jax.jacfwd(flux)(p))
    return -div + k2_fn(p) * u_ex(p)


def manufactured(n, eps_fn, k2_fn, model):
    h = L / (n - 1)
    g = GridSpec((0.0, 0.0, 0.0), (n, n, n), h)
    x = np.arange(n) * h
    pts = jnp.asarray(np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3))
    u = jax.vmap(u_ex)(pts).reshape(n, n, n)
    b = jax.vmap(lambda p: rhs_f(p, eps_fn, k2_fn))(pts).reshape(n, n, n)
    xm = x[:-1] + h / 2

    def face(ax):
        axes = [x, x, x]
        axes[ax] = xm
        fp = jnp.asarray(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3))
        return jax.vmap(eps_fn)(fp).reshape([len(a) for a in axes])

    prob = PBProblem(b, face(0), face(1), face(2), jax.vmap(k2_fn)(pts).reshape(n, n, n), u)
    lw = lower(model, g, 1.0)
    t0 = time.time()
    res = lw.solve(prob, CFG)
    err = float(jnp.max(jnp.abs(jnp.where(lw.mask, res.u - u, 0.0))))
    return {"n": n, "h": h, "max_err": err, "status": int(res.status), "iterations": int(res.iterations),
            "relres": float(res.relative_residual), "seconds": time.time() - t0}


def orders(rows):
    e = [r["max_err"] for r in rows]
    return [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


var_model = PBModel(eps_in=2.0, eps_out=80.0, electrolyte=LinearSalt(0.15))  # 只用于求解分派（非均匀 → PCG+MG）
rows = [manufactured(n, eps_f, k2_f, var_model) for n in (17, 33, 65, 129)]
OUT["manufactured_variable"] = {"rows": rows, "observed_order": orders(rows)}
print(json.dumps(OUT["manufactured_variable"], indent=1), flush=True)

dst_model = PBModel(eps_in=2.0, eps_out=2.0)  # 均匀 ε、无盐 → Lowered.solve 走 DST
rows = [manufactured(n, lambda p: 2.0 + 0.0 * p[0], lambda p: 0.0 * p[0], dst_model) for n in (17, 33, 65, 129)]
OUT["manufactured_dst"] = {"rows": rows, "observed_order": orders(rows)}
print(json.dumps(OUT["manufactured_dst"], indent=1), flush=True)


# ------------------------------------------------------------------------------------------------
# 2. 介电平板：点电荷 q 在介质 1（ε1）中，距平面界面 z = 0 为 d；介质 2（ε2）在 z > 0
#    介质 1：φ = l_B/ε1 [q/r + q'/r']，q' = q(ε1−ε2)/(ε1+ε2)，镜像在 (0,0,+d)
#    介质 2：φ = l_B/ε2 · q''/r，q'' = 2ε2 q/(ε1+ε2)
#    反应场能 ½ q φ_rf = ½ l_B q q'/(ε1 · 2d)
#    界面放在 z 向面中点上（面 ε 取所在介质的值，跨界面的 z 面取调和平均 = 串联，平面通量连续精确）
#    箱面取解析值（无有限盒误差）；参考态为均匀 ε1 + 库仑解析边界。数值能量 ½ρᵀΔu·h³。
# ------------------------------------------------------------------------------------------------
E1, E2, Q, D = 2.0, 80.0, 1.0, 3.0
QI = Q * (E1 - E2) / (E1 + E2)
QT = 2 * E2 * Q / (E1 + E2)
exact_rf = 0.5 * BJERRUM_VAC * Q * QI / (E1 * 2 * D)


def phi_slab(p):
    r = jnp.linalg.norm(p - jnp.array([0.0, 0.0, -D]), axis=-1)
    ri = jnp.linalg.norm(p - jnp.array([0.0, 0.0, D]), axis=-1)
    return jnp.where(p[..., 2] < 0, BJERRUM_VAC / E1 * (Q / r + QI / ri), BJERRUM_VAC / E2 * QT / r)


def phi_ref(p):
    return BJERRUM_VAC / E1 * Q / jnp.linalg.norm(p - jnp.array([0.0, 0.0, -D]), axis=-1)


def slab(h):
    nx = int(round(16 / h)) + 1
    nz = int(round(16 / h)) + 3
    g = GridSpec((-8.0, -8.0, -8.0 - h / 2), (nx, nx, nz), h)
    x = -8.0 + h * np.arange(nx)
    z = -8.0 - h / 2 + h * np.arange(nz)
    pts = jnp.asarray(np.stack(np.meshgrid(x, x, z, indexing="ij"), -1))
    zn = z
    # 面 ε：x/y 面位于节点层（z_k），z 面位于 (z_k + z_{k+1})/2；界面 z = 0 恰在某 z 面的中点上
    e_node = np.where(zn < 0, E1, E2)
    ex = jnp.asarray(np.broadcast_to(e_node[None, None, :], (nx - 1, nx, nz)).copy())
    ey = jnp.asarray(np.broadcast_to(e_node[None, None, :], (nx, nx - 1, nz)).copy())
    ez_line = 2 * e_node[:-1] * e_node[1:] / (e_node[:-1] + e_node[1:])
    ez = jnp.asarray(np.broadcast_to(ez_line[None, None, :], (nx, nx, nz - 1)).copy())
    rho = assign_density_bspline_vectorized(jnp.array([[0.0, 0.0, -D]]), jnp.array([Q]), g, 4)
    b = source_term(rho, g)
    zero = jnp.zeros((nx, nx, nz))
    t0 = time.time()
    ls = lower(PBModel(eps_in=E1, eps_out=E2, electrolyte=LinearSalt(0.15)), g, 1.0)  # 分派：PCG+MG
    rs = ls.solve(PBProblem(b, ex, ey, ez, zero, phi_slab(pts)), CFG)
    lr = lower(PBModel(eps_in=E1, eps_out=E1), g, 1.0)  # 分派：DST
    full = lambda s: jnp.full(s, E1)  # noqa: E731
    rr = lr.solve(PBProblem(b, full(ex.shape), full(ey.shape), full(ez.shape), zero, phi_ref(pts)), CFG)
    e_num = 0.5 * float(jnp.sum(rho * (rs.u - rr.u))) * h ** 3
    return {"h": h, "shape": [nx, nx, nz], "energy_kT": e_num, "exact_kT": exact_rf,
            "rel_err": (e_num - exact_rf) / abs(exact_rf), "status": [int(rs.status), int(rr.status)],
            "iterations": [int(rs.iterations), int(rr.iterations)],
            "relres": [float(rs.relative_residual), float(rr.relative_residual)], "seconds": time.time() - t0}


rows = [slab(h) for h in (0.5, 0.25, 0.125)]
errs = [abs(r["rel_err"]) for r in rows]
OUT["dielectric_slab"] = {"eps1": E1, "eps2": E2, "q": Q, "d_A": D, "rows": rows,
                          "observed_order": [math.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]}
print(json.dumps(OUT["dielectric_slab"], indent=1), flush=True)

(Path(__file__).parent / "probe_physics.json").write_text(json.dumps(OUT, indent=1))
