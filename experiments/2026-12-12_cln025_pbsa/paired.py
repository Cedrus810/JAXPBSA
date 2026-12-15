#!/usr/bin/env python3
"""CLN025：PBSA 固定偏置 vs 无偏置的配对短跑（2026-12-12）。

用户 2026-12-12 原话："下一步做 PBSA 固定偏置 vs 无偏置的配对短跑。从几个分开的 native 帧出发，每对用相同的初始坐标和速度，
把 PBSA 往低值方向轻推。主读数看 Tyr1 N···Tyr10 OXT 是否拉长、Tyr10 N···Tyr1 O 是否缩短。Asp3 和 Trp9 的侧链暴露度作为
辅助读数，发夹中部的两对氢键作为内部对照。要回答的是：偏置把 CV 推低时，最先响应的是端基、侧链，还是整个发夹？"

设计：
  starts  从 native 1 ns 末态（../2026-12-11_cln025_pbcv/md/native/state.xml）续跑无偏置 MD，每 100 ps 存一份完整状态
          （坐标、速度、盒子）→ starts/start_K.xml，K = 1..n，起点彼此相隔 100 ps。
  run     同一体系加 CustomCVForce("lam*s")，s = s_PBSA = U_RF + γA_smooth（PythonForce，fp32；PB 97³ h 0.5 Å tol 1e-5，
          SA w 0.1 Å）。线性偏置 = 固定广义力 −λ∇s，推向 s 的低值。λ = 0 即无偏置对照：体系、力的计算路径、初始坐标与
          速度、Langevin 与 barostat 随机种子都相同，CUDA DeterministicForces 打开，配对差只来自偏置。
          LangevinMiddle 2 fs（不用 MTS），340 K，1 bar；每 0.1 ps 记录肽坐标与 s。
  analyze 读数（Å）：Tyr1 N···Tyr10 羧基 O（O/OXT 对称，取较近者）、Tyr10 N···Tyr1 O、Asp3 N···Thr8 O、Gly7 N···Asp3 O，
          Asp3 / Trp9 侧链平滑 SASA（Å²），Cα RMSD，s_PBSA。配对差 Δ(t) = 偏置 − 无偏置，跨起点平均 ± SE；
          另给每个读数在无偏置轨迹里的 SD，作为响应大小的尺度。

    python paired.py starts --n 5
    python paired.py run --start 1 --lam 0.1 --ps 20
    python paired.py run --start 1 --lam 0   --ps 20
    python paired.py analyze
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pbsa_cv as P  # noqa: E402  (sets sys.path for jaxpbsa / pbcv / cln025)
import cln025 as C  # noqa: E402

TEMP_K, DT_FS = C.TEMP_K, C.DT_FS
SEED = 20261212


def base_system():
    import openmm as mm
    import openmm.unit as u
    prm, crd, sysm, npep = C.load_system("native")
    for f in sysm.getForces():
        f.setForceGroup(0)
    baro = mm.MonteCarloBarostat(1 * u.bar, TEMP_K * u.kelvin)
    baro.setRandomNumberSeed(SEED)
    sysm.addForce(baro)
    return prm, sysm, npep


def set_state(ctx, path):
    import openmm as mm
    st = mm.XmlSerializer.deserialize(Path(path).read_text())
    ctx.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
    ctx.setPositions(st.getPositions())
    ctx.setVelocities(st.getVelocities())


def cmd_starts(a):
    import openmm as mm
    import openmm.unit as u
    prm, sysm, npep = base_system()
    integ = mm.LangevinMiddleIntegrator(TEMP_K * u.kelvin, 1 / u.picosecond, DT_FS * u.femtosecond)
    integ.setRandomNumberSeed(SEED)
    ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    set_state(ctx, C.HERE / "md/native/state.xml")
    out = HERE / "starts"
    out.mkdir(exist_ok=True)
    for k in range(1, a.n + 1):
        integ.step(int(a.gap_ps / (DT_FS * 1e-3)))
        st = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
        (out / f"start_{k}.xml").write_text(mm.XmlSerializer.serialize(st))
        x = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)[:npep]
        print(json.dumps({"start": k, "ps": k * a.gap_ps, "rmsd_ca": C.kabsch_rmsd(x[_ca(prm, npep)], C.native_ca())}), flush=True)


def _ca(prm, npep):
    return np.array([at.index for at in prm.topology.atoms() if at.name == "CA" and at.index < npep])


_CV = {}


def pbsa_fp32(name, x):
    import jax.numpy as jnp
    s, g, info = _CV["cv"]("urf", x)
    A, gA = _CV["sa"](jnp.asarray(x, jnp.float32))
    return s + P.GAMMA_KJ * float(A) + P.BETA_KJ, g + P.GAMMA_KJ * np.asarray(gA, np.float64), info


def cmd_run(a):
    import jax.numpy as jnp
    import openmm as mm
    import openmm.unit as u
    import pbcv
    C.GRID_CHOICE = "h05n97"
    prm, sysm, npep = base_system()
    q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
    cv, _ = C.make_cv(prm, sysm, npep, dtype="fp32")
    _CV.update(cv=cv, sa=P.make_sa(rad, a.w, dtype=jnp.float32)[0])
    st0 = mm.XmlSerializer.deserialize((HERE / "starts" / f"start_{a.start}.xml").read_text())
    x0 = st0.getPositions(asNumpy=True).value_in_unit(u.angstrom)[:npep]
    offset = pbsa_fp32("pbsa", x0)[0]
    log = {"calls": 0, "seconds": 0.0, "last_info": None}
    pbcv._ACTIVE.clear()
    pbcv._ACTIVE.update(cvf=pbsa_fp32, name="pbsa", nprot=npep, log=log, offset=offset)
    cvf = mm.CustomCVForce("lam*s")
    cvf.addGlobalParameter("lam", a.lam)
    cvf.addCollectiveVariable("s", mm.PythonForce(pbcv.pb_compute))
    cvf.setForceGroup(1)
    sysm.addForce(cvf)
    integ = mm.LangevinMiddleIntegrator(TEMP_K * u.kelvin, 1 / u.picosecond, DT_FS * u.femtosecond)
    integ.setRandomNumberSeed(SEED + a.start)
    ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName("CUDA"),
                     {"Precision": "mixed", "DeterministicForces": "true"})
    set_state(ctx, HERE / "starts" / f"start_{a.start}.xml")
    every = int(round(a.rec_ps / (DT_FS * 1e-3)))
    n = int(round(a.ps / a.rec_ps))
    X, S, T = [x0.astype(np.float32)], [offset], [0.0]
    t0 = time.time()
    for i in range(n):
        integ.step(every)
        x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)[:npep]
        X.append(x.astype(np.float32))
        S.append(float(cvf.getCollectiveVariableValues(ctx)[0]) + offset)
        T.append((i + 1) * a.rec_ps)
    wall = time.time() - t0
    out = HERE / a.out_dir
    out.mkdir(exist_ok=True)
    tag = f"start{a.start}_lam{a.lam:g}"
    np.savez(out / f"{tag}.npz", X=np.asarray(X), s=np.asarray(S), t=np.asarray(T))
    meta = dict(start=a.start, lam=a.lam, ps=a.ps, rec_ps=a.rec_ps, w=a.w, seed=SEED + a.start, wall_s=wall,
                ns_per_day=a.ps * 1e-3 / (wall / 86400), pb_calls=log["calls"], pb_seconds=log["seconds"],
                last_pb_status=int(log["last_info"]["coarse_solvent"]["status"]),
                last_grad_valid=bool(log["last_info"].get("grad_valid", True)), host=platform.node(),
                s_start=offset, s_end=S[-1])
    (out / f"{tag}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta), flush=True)


def readouts(prm, npep, X, sa_atoms):
    atoms = list(prm.topology.atoms())[:npep]
    idx = {(at.residue.index + 1, at.name): at.index for at in atoms}
    ca = _ca(prm, npep)
    nat = C.native_ca()

    def d(a, b):
        return np.linalg.norm(X[:, a] - X[:, b], axis=-1)
    y1n = idx[(1, "N")]
    term = np.minimum(d(y1n, idx[(10, "O")]), d(y1n, idx[(10, "OXT")]))
    out = {"Y1N–Y10 carboxyl O": term, "Y10N–Y1O": d(idx[(10, "N")], idx[(1, "O")]),
           "D3N–T8O (mid)": d(idx[(3, "N")], idx[(8, "O")]), "G7N–D3O (mid)": d(idx[(7, "N")], idx[(3, "O")]),
           "Cα RMSD": np.array([C.kabsch_rmsd(x[ca], nat) for x in X])}
    out.update(sa_atoms(X))
    return out


def cmd_analyze(a):
    import jax.numpy as jnp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prm, sysm, npep = base_system()
    q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
    _, per_atom = P.make_sa(rad, a.w, dtype=jnp.float64)
    atoms = list(prm.topology.atoms())[:npep]
    bb = {"N", "CA", "C", "O", "H", "HA", "H1", "H2", "H3", "OXT"}
    sc = {k: [at.index for at in atoms if at.residue.index + 1 == k and at.name not in bb] for k in (3, 9)}

    def sa_atoms(X):
        A = np.array([np.asarray(per_atom(jnp.asarray(x, jnp.float64))) for x in X])
        return {"Asp3 side-chain SASA": A[:, sc[3]].sum(1), "Trp9 side-chain SASA": A[:, sc[9]].sum(1)}
    pd = HERE / a.out_dir
    lams = sorted({float(f.stem.split("_lam")[1]) for f in pd.glob("start*_lam*.npz")} - {0.0})
    starts = sorted({int(f.stem.split("_")[0][5:]) for f in pd.glob("start*_lam0.npz")})
    res = {}
    for lam in lams:
        D, U, t = {}, {}, None
        for k in starts:
            fb, fu = pd / f"start{k}_lam{lam:g}.npz", pd / f"start{k}_lam0.npz"
            if not fb.exists():
                continue
            b, ub = np.load(fb), np.load(fu)
            rb, ru = readouts(prm, npep, b["X"], sa_atoms), readouts(prm, npep, ub["X"], sa_atoms)
            rb["s_PBSA (kcal/mol)"], ru["s_PBSA (kcal/mol)"] = b["s"] / P.KJ, ub["s"] / P.KJ
            t = b["t"]
            for key in rb:
                D.setdefault(key, []).append(rb[key] - ru[key])
                U.setdefault(key, []).append(ru[key])
        keys = list(D)
        res[str(lam)] = {"t_ps": t.tolist(), "n_starts": len(D[keys[0]]), "readouts": {}}
        for key in keys:
            Dk = np.array(D[key])
            m, se = Dk.mean(0), Dk.std(0, ddof=1) / np.sqrt(len(Dk)) if len(Dk) > 1 else np.zeros(Dk.shape[1])
            sd_u = float(np.concatenate(U[key]).std())
            res[str(lam)]["readouts"][key] = dict(mean_diff=m.tolist(), se=se.tolist(), sd_unbiased=sd_u,
                                                  unbiased_start_mean=float(np.mean([u_[0] for u_ in U[key]])))
        fig, axs = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
        for ax, key in zip(axs.ravel(), keys):
            r = res[str(lam)]["readouts"][key]
            m, se = np.array(r["mean_diff"]), np.array(r["se"])
            ax.axhline(0, color="0.6", lw=0.8)
            for Dk in D[key]:
                ax.plot(t, Dk, color="0.8", lw=0.6)
            ax.plot(t, m, color="C3", lw=1.5)
            ax.fill_between(t, m - se, m + se, color="C3", alpha=0.25)
            ax.axhspan(-r["sd_unbiased"], r["sd_unbiased"], color="C0", alpha=0.08)
            ax.set_title(key, fontsize=9)
        for ax in axs[-1]:
            ax.set_xlabel("time (ps)")
        for ax in axs.ravel()[len(keys):]:
            ax.axis("off")
        fig.suptitle(f"CLN025 paired runs: biased (V = {lam:g}·s_PBSA) − unbiased, same start/velocities/seed; "
                     f"red = mean ± SE over {res[str(lam)]['n_starts']} starts, grey = each start, "
                     f"blue band = ±1 SD in unbiased runs", fontsize=9)
        fig.tight_layout()
        fig.savefig(pd / f"fig_paired_lam{lam:g}.png", dpi=150)
    (pd / "paired_summary.json").write_text(json.dumps(res) + "\n")
    for lam, r in res.items():
        t = np.array(r["t_ps"])
        for key, v in r["readouts"].items():
            m = np.array(v["mean_diff"])
            pts = [p for p in (1.0, 5.0, t[-1]) if p <= t[-1]]
            print(lam, key, " ".join(f"Δ@{p:g}ps={m[np.argmin(abs(t - p))]:+.3f}" for p in pts), f"SD_unb={v['sd_unbiased']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("starts")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--gap-ps", type=float, default=100.0)
    p = sp.add_parser("run")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--lam", type=float, required=True)
    p.add_argument("--ps", type=float, default=20.0)
    p.add_argument("--rec-ps", type=float, default=0.1)
    p.add_argument("--w", type=float, default=P.W_DEFAULT)
    p.add_argument("--out-dir", default="paired")
    p = sp.add_parser("analyze")
    p.add_argument("--w", type=float, default=P.W_DEFAULT)
    p.add_argument("--out-dir", default="paired")
    a = ap.parse_args()
    {"starts": cmd_starts, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
