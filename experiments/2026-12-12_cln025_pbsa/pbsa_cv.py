#!/usr/bin/env python3
"""CLN025：PBSA CV = U_RF + γ·A_smooth + β 的值、力分解与偏置力有限差分（181，2026-12-12）。

用户 2026-12-12 贴的计划（"这样理解了吧"）：把 SA 的值和力接进 CV；在同一批 CLN025 构象上比较 PB 与 SA 的能量和力
（发夹氢键、侧链、溶剂暴露方向上是抵消还是叠加）；第一份结果 = PB/SA 能量与力分解图 + 偏置力有限差分对照图。

平滑 SASA（新写；库里 jax_sr 是硬遮挡计数，apbs/apolar 的 dSASA 是 APBS 式有限差分，都不光滑）：
  采样点 p_ik = x_i + R_i u_k（R_i = r_i + 1.4 Å，u = jax_sr.golden_spiral(960)，与 jax_sr 同一套点）；
  j 对 p 的遮挡 b_jk = σ((R_j² − |p − x_j|²) / (2 R_j w))，w → 0 时就是 jax_sr 的硬判据 |p − x_j|² < R_j²；
  暴露 e_ik = Π_{j≠i}(1 − b_jk)，A_i = 4π R_i² / P · Σ_k e_ik。
  半径 = PB 用的 mbondi2（assign_radii）；γ = 0.005 kcal/mol/Å²、β = 0（jaxpbsa.sa 的 INP=1 默认）。
PB 部分沿用 ../2026-12-11_cln025_pbcv（97³ 网格 h 0.5 Å，cln025.make_cv）。

    python pbsa_cv.py areas      # 平滑 vs 硬 SR 面积（w 扫描），native/extended 各 50 帧
    python pbsa_cv.py decomp     # PB / SA 能量与力分解 → decomp.json、fig_decomp.png
    python pbsa_cv.py fd         # OpenMM 双精度 Context 里偏置能有限差分 vs −F·d（PB 与 PBSA）→ fd.json、fig_fd.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLN = HERE.parent / "2026-12-11_cln025_pbcv"
for p in (str(ROOT), str(HERE.parent / "2026-12-11_folded_pb_research"), str(CLN)):
    sys.path.insert(0, p)
import cln025 as C  # noqa: E402
from jaxpbsa.constants import PROBE_RADIUS  # noqa: E402
from jaxpbsa.sa import GAMMA_INP1, BETA_INP1, sasa as hard_sasa  # noqa: E402
from jaxpbsa.sa.jax_sr import golden_spiral  # noqa: E402

KJ = 4.184
GAMMA_KJ = GAMMA_INP1 * KJ          # kJ/mol/Å²
BETA_KJ = BETA_INP1 * KJ
N_POINTS = 960
W_DEFAULT = 0.1                     # Å，见 areas 子命令的扫描结果（README）


def smooth_area(x, R, u, w):
    """x [N,3] Å，R [N] Å（已含探针），u [P,3] → 每原子面积 [N] Å²（可微）。"""
    p = x[:, None, :] + R[:, None, None] * u[None, :, :]                    # [N,P,3]
    d2 = jnp.sum((p[:, :, None, :] - x[None, None, :, :]) ** 2, axis=-1)    # [N,P,N]
    arg = (R[None, None, :] ** 2 - d2) / (2.0 * R[None, None, :] * w)
    logfree = jax.nn.log_sigmoid(-arg)                                      # log(1 − σ(arg))
    n = x.shape[0]
    logfree = jnp.where(jnp.eye(n, dtype=bool)[:, None, :], 0.0, logfree)  # 自身不遮挡
    e = jnp.exp(jnp.sum(logfree, axis=-1))                                  # [N,P]
    return 4.0 * jnp.pi * R ** 2 / u.shape[0] * jnp.sum(e, axis=-1)


def setup(dtype="fp64"):
    C.GRID_CHOICE = "h05n97"
    prm, crd, sysm, npep = C.load_system("native")
    q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
    cv, _ = C.make_cv(prm, sysm, npep, dtype=dtype)
    return prm, crd, sysm, npep, q, rad, ca, cv


def frames(start, n=50):
    X = np.concatenate([np.load(f) for f in sorted((CLN / "md" / start).glob("chunk_*.npy"))])
    return X[:: len(X) // n][:n].astype(np.float64)


def make_sa(rad, w, dtype=jnp.float64):
    R = jnp.asarray(rad + PROBE_RADIUS, dtype)
    u = jnp.asarray(golden_spiral(N_POINTS), dtype)

    def area(x):
        return jnp.sum(smooth_area(x, R, u, w))
    per_atom = jax.jit(lambda x: smooth_area(x, R, u, w))
    return jax.jit(jax.value_and_grad(area)), per_atom


# ------------------------------------------------------------------ areas
def cmd_areas(a):
    prm, crd, sysm, npep, q, rad, ca, cv = setup("fp32")
    X = {s: frames(s) for s in ("native", "extended")}
    out = {"n_points": N_POINTS, "probe": PROBE_RADIUS, "rows": {}}
    hard = {s: np.asarray(hard_sasa(X[s].astype(np.float32), rad.astype(np.float32))) for s in X}
    for w in (0.05, 0.1, 0.2, 0.3):
        f, _ = make_sa(rad, w)
        r = {}
        for s in X:
            A = np.array([float(f(jnp.asarray(x))[0]) for x in X[s]])
            r[s] = dict(mean_smooth=float(A.mean()), mean_hard=float(hard[s].mean()),
                        mean_rel_diff=float(np.mean((A - hard[s]) / hard[s])),
                        pearson=float(np.corrcoef(A, hard[s])[0, 1]))
        out["rows"][str(w)] = r
        print(w, json.dumps(r), flush=True)
    (HERE / "areas.json").write_text(json.dumps(out, indent=1) + "\n")


# ------------------------------------------------------------------ decomposition
def hairpin_hbonds(prm, npep):
    """5AWL 上骨架 N–O < 3.5 Å、|i − j| ≥ 2 的对（N 带 H 的那一方是供体）。"""
    import openmm.unit as u
    atoms = list(prm.topology.atoms())[:npep]
    x = np.asarray(C.load_system("native")[1].positions.value_in_unit(u.angstrom))[:npep]
    Ns = [a for a in atoms if a.name == "N" and a.residue.name != "PRO"]
    Os = [a for a in atoms if a.name in ("O", "OXT")]
    pairs = []
    for n in Ns:
        for o in Os:
            if abs(n.residue.index - o.residue.index) >= 2 and np.linalg.norm(x[n.index] - x[o.index]) < 3.5:
                pairs.append((n.index, o.index, f"{n.residue.name}{n.residue.index + 1}N–{o.residue.name}{o.residue.index + 1}{o.name}"))
    return pairs


def cmd_decomp(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prm, crd, sysm, npep, q, rad, ca, cv = setup("fp64")
    sa_vg, _ = make_sa(rad, a.w)
    atoms = list(prm.topology.atoms())[:npep]
    resid = np.array([at.residue.index for at in atoms])
    resn = [f"{r.name}{r.index + 1}" for r in list(prm.topology.residues())[:10]]
    backbone = np.array([at.name in ("N", "CA", "C", "O", "H", "HA", "H1", "H2", "H3", "OXT", "HA2", "HA3") for at in atoms])
    hb = hairpin_hbonds(prm, npep)
    rows = {}
    for s in ("native", "extended"):
        rr = []
        for x in frames(s):
            u_rf, g_pb, info = cv("urf", x)                     # kJ/mol, kJ/mol/Å
            A, gA = sa_vg(jnp.asarray(x))
            g_sa = GAMMA_KJ * np.asarray(gA)
            F_pb, F_sa = -g_pb, -g_sa
            cen = x.mean(0)
            res = []
            for k in range(10):
                m = resid == k
                sc = m & ~backbone
                fpb, fsa = F_pb[m].ravel(), F_sa[m].ravel()
                cos = float(fpb @ fsa / (np.linalg.norm(fpb) * np.linalg.norm(fsa) + 1e-30))
                if sc.any():
                    rdir = x[sc].mean(0) - cen
                    rdir /= np.linalg.norm(rdir)
                    rad_pb, rad_sa = float(F_pb[sc].sum(0) @ rdir), float(F_sa[sc].sum(0) @ rdir)
                else:
                    rad_pb = rad_sa = 0.0
                res.append(dict(norm_pb=float(np.linalg.norm(F_pb[m])), norm_sa=float(np.linalg.norm(F_sa[m])),
                                cos=cos, sc_radial_pb=rad_pb, sc_radial_sa=rad_sa))
            hbs = []
            for i, j, name in hb:
                uvec = (x[i] - x[j]) / np.linalg.norm(x[i] - x[j])
                hbs.append(dict(name=name, d=float(np.linalg.norm(x[i] - x[j])),
                                f_pb=float((F_pb[i] - F_pb[j]) @ uvec / 2), f_sa=float((F_sa[i] - F_sa[j]) @ uvec / 2)))
            rr.append(dict(u_rf_kcal=u_rf / KJ, g_sa_kcal=(GAMMA_KJ * float(A) + BETA_KJ) / KJ, area=float(A),
                           pb_status=int(info["coarse_solvent"]["status"]),
                           total_norm_pb=float(np.linalg.norm(F_pb)), total_norm_sa=float(np.linalg.norm(F_sa)),
                           total_cos=float(F_pb.ravel() @ F_sa.ravel() / (np.linalg.norm(F_pb) * np.linalg.norm(F_sa))),
                           res=res, hb=hbs))
        rows[s] = rr
        print(s, len(rr), flush=True)
    out = dict(w=a.w, gamma_kcal_A2=GAMMA_INP1, beta=BETA_INP1, residues=resn, hbond_pairs=[h[2] for h in hb],
               force_units="kJ/mol/Å (plots converted to kcal/mol/Å)", rows=rows)
    (HERE / "decomp.json").write_text(json.dumps(out) + "\n")

    plot_decomp(out)


def plot_decomp(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, resn, w = out["rows"], out["residues"], out["w"]
    hb = [(None, None, n) for n in out["hbond_pairs"]]

    class A:
        pass
    a = A()
    a.w = w
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for s, c in (("native", "C0"), ("extended", "C3")):
        r = rows[s]
        ax[0, 0].scatter([x["u_rf_kcal"] for x in r], [x["g_sa_kcal"] for x in r], s=12, c=c, label=s)
    ax[0, 0].set_xlabel("U_RF (kcal/mol)")
    ax[0, 0].set_ylabel("γ·A_smooth (kcal/mol)")
    ax[0, 0].set_title("A  energies per frame (50 + 50 frames)")
    ax[0, 0].legend(frameon=False)
    nat = rows["native"]
    xs = np.arange(10)
    npb = np.array([[f["res"][k]["norm_pb"] for k in range(10)] for f in nat]) / KJ
    nsa = np.array([[f["res"][k]["norm_sa"] for k in range(10)] for f in nat]) / KJ
    ax[0, 1].bar(xs - 0.2, npb.mean(0), 0.4, yerr=npb.std(0), label="|F_PB|", color="C0")
    ax[0, 1].bar(xs + 0.2, nsa.mean(0), 0.4, yerr=nsa.std(0), label="|F_SA|", color="C2")
    ax[0, 1].set_xticks(xs, resn, rotation=45)
    ax[0, 1].set_ylabel("per-residue force norm (kcal mol⁻¹ Å⁻¹)")
    ax[0, 1].set_title("B  native frames: force magnitude by residue")
    ax[0, 1].legend(frameon=False)
    rpb = np.array([[f["res"][k]["sc_radial_pb"] for k in range(10)] for f in nat]) / KJ
    rsa = np.array([[f["res"][k]["sc_radial_sa"] for k in range(10)] for f in nat]) / KJ
    ax[1, 0].axhline(0, color="0.6", lw=0.8)
    ax[1, 0].bar(xs - 0.2, rpb.mean(0), 0.4, yerr=rpb.std(0), label="PB", color="C0")
    ax[1, 0].bar(xs + 0.2, rsa.mean(0), 0.4, yerr=rsa.std(0), label="SA", color="C2")
    ax[1, 0].set_xticks(xs, resn, rotation=45)
    ax[1, 0].set_ylabel("side-chain force along outward radial (kcal mol⁻¹ Å⁻¹)")
    ax[1, 0].set_title("C  native: + pushes side chain outward (more exposed)")
    ax[1, 0].legend(frameon=False)
    hpb = np.array([[h["f_pb"] for h in f["hb"]] for f in nat]) / KJ
    hsa = np.array([[h["f_sa"] for h in f["hb"]] for f in nat]) / KJ
    xh = np.arange(len(hb))
    ax[1, 1].axhline(0, color="0.6", lw=0.8)
    ax[1, 1].bar(xh - 0.2, hpb.mean(0), 0.4, yerr=hpb.std(0), label="PB", color="C0")
    ax[1, 1].bar(xh + 0.2, hsa.mean(0), 0.4, yerr=hsa.std(0), label="SA", color="C2")
    ax[1, 1].set_xticks(xh, [h[2] for h in hb], rotation=30, fontsize=8)
    ax[1, 1].set_ylabel("force along N···O distance (kcal mol⁻¹ Å⁻¹)")
    ax[1, 1].set_title("D  native hairpin H-bonds: + favors a longer N···O distance", fontsize=10)
    ax[1, 1].legend(frameon=False)
    fig.suptitle(f"CLN025: PB vs SA (γ = {GAMMA_INP1} kcal mol⁻¹ Å⁻², smooth SASA w = {a.w} Å); forces = −∇ of each term", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "fig_decomp.png", dpi=160)
    fig.savefig(HERE / "fig_decomp.pdf")




def cmd_plot(a):
    plot_decomp(json.loads((HERE / "decomp.json").read_text()))


# ------------------------------------------------------------------ finite differences
_SA = {}


def pbsa_cv_fn(name, x):
    """供 pbcv.pb_compute 调用的 cvf：name ∈ {"pb", "pbsa"} → (s kJ/mol, ∇s kJ/mol/Å, info)。"""
    cv, sa_vg = _SA["cv"], _SA["sa"]
    s, g, info = cv("urf", x)
    if name == "pbsa":
        A, gA = sa_vg(jnp.asarray(x, jnp.float64))
        s = s + GAMMA_KJ * float(A) + BETA_KJ
        g = g + GAMMA_KJ * np.asarray(gA)
    return s, g, info


def cmd_fd(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import openmm as mm
    import openmm.unit as u
    import pbcv
    prm, crd, sysm, npep, q, rad, ca, cv = setup("fp64")
    _SA.update(cv=cv, sa=make_sa(rad, a.w)[0])
    st0 = mm.XmlSerializer.deserialize((CLN / "md/native/state.xml").read_text())
    base = np.asarray(st0.getPositions(asNumpy=True).value_in_unit(u.nanometer))

    class Crd:
        positions = st0.getPositions()
        boxVectors = st0.getPeriodicBoxVectors()
    rng = np.random.default_rng(11)
    test = [("native", i) for i in (0, 25, 49)] + [("extended", i) for i in (0, 25, 49)]
    deltas = (1e-3, 1e-4, 1e-5)
    res = {"w": a.w, "deltas_nm": deltas, "rows": []}
    for name in ("pb", "pbsa"):
        for s, i in test:
            x = frames(s)[i]
            s_val = pbsa_cv_fn(name, x)[0]
            ctx, integ, cvf, log = pbcv.make_context(prm, Crd, sysm, npep, pbsa_cv_fn, name, k=1.0, s0=-1.0,
                                                     precision="double", offset=s_val)
            pos = base.copy()
            pos[:npep] = x / 10.0
            ctx.setPositions(pos * u.nanometer)
            F = ctx.getState(getForces=True, groups={pbcv.CV_GROUP}).getForces(asNumpy=True).value_in_unit(
                u.kilojoule_per_mole / u.nanometer)
            d = np.zeros_like(F)
            d[:npep] = rng.normal(size=(npep, 3))
            d /= np.linalg.norm(d)
            fd = []
            for delta in deltas:
                ctx.setPositions((pos + delta * d) * u.nanometer)
                ep = pbcv.bias_energy(ctx)
                ctx.setPositions((pos - delta * d) * u.nanometer)
                em = pbcv.bias_energy(ctx)
                fd.append((ep - em) / (2 * delta))
            mFd = float(-(F * d).sum())
            row = dict(cv=name, start=s, frame=i, minus_F_dot_d=mFd, fd=fd,
                       rel_err=[abs(v - mFd) / abs(mFd) for v in fd])
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
            del ctx, integ
    (HERE / "fd.json").write_text(json.dumps(res, indent=1) + "\n")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for r in res["rows"]:
        ax.loglog(deltas, r["rel_err"], "-o" if r["cv"] == "pbsa" else "--s", color="C2" if r["cv"] == "pbsa" else "C0",
                  alpha=0.7, ms=4)
    ax.plot([], [], "--s", color="C0", label="PB (U_RF)")
    ax.plot([], [], "-o", color="C2", label="PBSA (U_RF + γA)")
    ax.set_xlabel("central-difference step δ (nm)")
    ax.set_ylabel("|FD − (−F·d)| / |F·d|")
    ax.set_title("bias force vs FD of bias energy\nOpenMM double-precision Context; 3 native + 3 extended frames", fontsize=9)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "fig_fd.png", dpi=160)
    fig.savefig(HERE / "fig_fd.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("areas", "decomp", "fd", "plot"))
    ap.add_argument("--w", type=float, default=W_DEFAULT)
    a = ap.parse_args()
    {"areas": cmd_areas, "decomp": cmd_decomp, "fd": cmd_fd, "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    main()
