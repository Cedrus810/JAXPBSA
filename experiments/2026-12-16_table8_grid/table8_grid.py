#!/usr/bin/env python3
"""Table 8 网格敏感性与直接等幅验证（2026-12-16）。

依据：docs/JAXPBSA_CLOSEOUT_20261216.md A.3——"固定原始 δq，分别在原网格直接计算等幅库仑步、在平移相位和更细网格重评
两条方向及净梯度，记录各状态求解和方向夹角。若排序改变，按单网格示例报告差异。"
原计算：../2026-12-13_inverse_design/run_bd.py（S4；a6 rep02 接触、rep01 无接触代表帧；h 0.5 Å，padding 20 Å，
复合物网格与配体单独网格各按坐标建；fp64，tol 1e-8，MG；sdh；库仑参考态；μ = 25 的 L-BFGS-B）。

步骤（每个体系）：
  1. 原网格上用同一目标、同一 L-BFGS-B 设置重跑 μ = 25 的 PB 耦合优化，得到 δq_PB（原 JSON 没存向量），
     核对 ΔE 与 Table 8（−9.05 / −5.25 / −2.22）。
  2. 等长库仑步 δq_C = −‖δq_PB‖ · B ĝ_C，ĝ_C = BᵀV_R / ‖BᵀV_R‖（B 为保净电荷的正交基；原表此列来自二次插值）。
  3. 网格变体：orig；shift_a（坐标平移 (½,½,½)h，网格不动）；shift_b（(0.31, 0.17, 0.43)h）；fine（h 0.35 Å 重建网格）。
     每个变体在 q0 处算 g_C、g_RF 的投影夹角、范数比、净梯度与库仑方向的夹角；直接算 ΔE(δq_PB)、ΔE(δq_C)。
  只对 q 求导（求解 stop_gradient，包络公式同 autodiff/envelope.py），省坐标梯度的显存。

    python table8_grid.py --systems S4 --variants orig,shift_a --out smoke   # 冒烟
    python table8_grid.py --out full
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-13_inverse_design"))
import run_bd as R  # noqa: E402  (x64、MODEL、加载器)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from jaxpbsa.constants import KT_TO_KCAL  # noqa: E402
from jaxpbsa.functional.lower import lower  # noqa: E402
from jaxpbsa.inverse.params import ChargeParam  # noqa: E402
from jaxpbsa.pb.grid import make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

TABLE8 = {"S4": -9.05, "a6_contact": -5.25, "a6_nocontact": -2.22}
TABLE8_COUL = {"S4": +0.76, "a6_contact": -0.67, "a6_nocontact": -0.11}
SHIFTS = {"orig": (0.0, 0.0, 0.0), "shift_a": (0.5, 0.5, 0.5), "shift_b": (0.31, 0.17, 0.43)}


def make_eq(grid, rmax, cfg):
    """fn(coords Å, q e, radii Å) -> (E kcal/mol, dE/dq kcal/mol/e, status_s, status_r)；只对 q 求导。"""
    Ls = lower(R.MODEL, grid, rmax)
    Lr = lower(R.MODEL.reference("coulomb"), grid, rmax)

    def dj(q, coords, radii):
        fs, fr = Ls.fields(coords, q, radii), Lr.fields(coords, q, radii)
        rs = Ls.solve(jax.lax.stop_gradient(fs), cfg)
        rr = Lr.solve(jax.lax.stop_gradient(fr), cfg)
        us, ur = jax.lax.stop_gradient(rs.u), jax.lax.stop_gradient(rr.u)
        e = Ls.energy(us, fs) - Lr.energy(ur, fr) - (Ls.exterior_energy(coords, q, radii) - Lr.exterior_energy(coords, q, radii))
        return e, (rs.status, rr.status)

    @jax.jit
    def fn(coords, q, radii):
        (e, st), g = jax.value_and_grad(dj, has_aux=True)(q, coords, radii)
        return e * KT_TO_KCAL, g * KT_TO_KCAL, st[0], st[1]

    return fn


def run_system(sd, variants, mu=25.0, h=0.5, h_fine=0.35, padding=20.0, tol=1e-8, reuse_dq=False, save=None):
    t0 = time.time()
    pos, q_all, rad = sd["coords"], sd["charges"].copy(), sd["radii"]
    ri, li = sd["rec_idx"], sd["lig_idx"]
    q_rec, q_l0 = q_all[ri], q_all[li]
    v_r = R.coulomb_potential_on_ligand(pos, q_rec, ri, li, eps_in=R.MODEL.eps_in)
    B = np.asarray(ChargeParam(q_l0).B, np.float64)
    cfg = SolveConfig(tol=tol, max_iter=20000, use_mg=True)
    rmax_c, rmax_l = float(rad.max()), float(rad[li].max())
    cache = {}

    def grids(var):
        if var not in cache:
            hh = h_fine if var == "fine" else h
            gc, gl = make_grid(pos[None], hh, padding=padding), make_grid(pos[li][None], hh, padding=padding)
            cache[var] = (gc, gl, make_eq(gc, rmax_c, cfg), make_eq(gl, rmax_l, cfg), hh)
        return cache[var]

    def ev(var, q_l):
        gc, gl, fc, fl, hh = grids(var)
        s = np.asarray(SHIFTS.get(var, (0.0, 0.0, 0.0))) * hh
        qf = q_all.copy()
        qf[li] = q_l
        ec, gqc, sc1, sc2 = fc(jnp.asarray(pos + s), jnp.asarray(qf), jnp.asarray(rad))
        el, gql, sl1, sl2 = fl(jnp.asarray(pos[li] + s), jnp.asarray(q_l), jnp.asarray(rad[li]))
        g_rf = np.asarray(gqc)[li] - np.asarray(gql)
        st = [int(x) for x in (sc1, sc2, sl1, sl2)]
        return dict(e=float(q_l @ v_r) + float(ec) - float(el), g=v_r + g_rf, g_rf=g_rf, status=st)

    dq_file = HERE / f"dq_{sd['name']}.npy"
    if reuse_dq:
        # 2026-12-16：细网格单独进程跑（与原网格同进程时 2080 Ti 显存不够），δq 取前一次在原网格上的优化结果
        dq_pb, dq_c = np.load(dq_file)
        opt = dict(reused_from=dq_file.name, dq_l2=float(np.linalg.norm(dq_pb)), dq_rms=float(np.sqrt(np.mean(dq_pb ** 2))))
    else:
        # 1. 原网格重跑 μ = 25 优化
        def obj(th):
            e = ev("orig", q_l0 + B @ th)
            return e["e"] + 0.5 * mu * float(th @ th), B.T @ e["g"] + mu * th
        res = minimize(obj, np.zeros(B.shape[1]), method="L-BFGS-B", jac=True,
                       options={"gtol": 1e-6, "ftol": 1e-12, "maxiter": 60})
        dq_pb = B @ res.x
        gc_sub = B.T @ v_r
        dq_c = -np.linalg.norm(res.x) * (B @ (gc_sub / np.linalg.norm(gc_sub)))
        np.save(dq_file, np.stack([dq_pb, dq_c]))
        opt = dict(converged=bool(res.success), nit=int(res.nit), nfev=int(res.nfev),
                   dq_l2=float(np.linalg.norm(dq_pb)), dq_rms=float(np.sqrt(np.mean(dq_pb ** 2))))
    out = dict(system=sd["name"], n_ligand=int(len(li)), opt=opt,
               table8_dE_pb=TABLE8[sd["name"]], table8_dE_coul_interp=TABLE8_COUL[sd["name"]], variants={})
    for var in variants:
        gc, gl, _, _, hh = grids(var)
        b = ev(var, q_l0)
        p, c = ev(var, q_l0 + dq_pb), ev(var, q_l0 + dq_c)
        gC, gR, gT = B.T @ v_r, B.T @ b["g_rf"], B.T @ b["g"]
        cos_cr = float(gC @ gR / np.linalg.norm(gC) / np.linalg.norm(gR))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(gT @ gC) / np.linalg.norm(gT) / np.linalg.norm(gC)))))
        out["variants"][var] = dict(
            h=hh, shift_h=list(SHIFTS.get(var, (0.0, 0.0, 0.0))), grid_complex=list(gc.shape), grid_ligand=list(gl.shape),
            cos_coul_rf=cos_cr, norm_ratio_pct=100.0 * float(np.linalg.norm(gT) / np.linalg.norm(gC)), angle_deg=ang,
            dE_pb=p["e"] - b["e"], dE_coul_direct=c["e"] - b["e"], pb_lower=bool(p["e"] - b["e"] < c["e"] - b["e"]),
            status=dict(base=b["status"], pb=p["status"], coul=c["status"]))
        print(sd["name"], var, json.dumps({k: v for k, v in out["variants"][var].items() if k not in ("status",)}),
              f"{time.time() - t0:.0f}s", flush=True)
        out["wall_s"] = time.time() - t0
        if save is not None:
            save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="S4,a6_contact,a6_nocontact")
    ap.add_argument("--variants", default="orig,shift_a,shift_b,fine")
    ap.add_argument("--out", default="full")
    ap.add_argument("--reuse-dq", action="store_true", help="读 dq_<体系>.npy，不重跑优化（细网格单独进程用）")
    a = ap.parse_args()
    loaders = {"S4": R.load_s4, "a6_contact": lambda: R.load_a6("rep02", "a6_contact"),
               "a6_nocontact": lambda: R.load_a6("rep01", "a6_nocontact")}
    res = dict(host=platform.node(), device=str(jax.devices()[0]), jax=jax.__version__, systems=[])
    out = HERE / f"table8_grid_{a.out}.json"
    for name in a.systems.split(","):
        res["systems"].append(None)

        def save(o):
            res["systems"][-1] = o
            out.write_text(json.dumps(res, indent=1) + "\n")
        run_system(loaders[name](), a.variants.split(","), reuse_dq=a.reuse_dq, save=save)


if __name__ == "__main__":
    main()
