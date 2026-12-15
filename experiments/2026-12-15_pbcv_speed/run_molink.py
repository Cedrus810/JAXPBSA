#!/usr/bin/env python3
"""PBSA 偏置 MD：molink JaxForce vs PythonForce + CustomCVForce（2026-12-15，183 冒烟）。

两种模式各开一个新进程，体系、起点（../2026-12-12_cln025_pbsa/starts/start_1.xml）、种子、lam 相同，
偏置 E = lam · s_PBSA（s 的定义见 molink_pbsa.py，与 paired.py 的 pbsa_fp32 相同），force group 1。
  python  PythonForce(pbcv.pb_compute) + CustomCVForce("lam*s")（同 paired.py cmd_run）
  molink  molink.jaxmlp.force.JaxForce(导出目录)，进程内不 import jax
记录：起点的偏置力（肽原子，kJ/mol/nm）存 npy；跑 --steps 步计时（ns/day）。之后 compare 子命令比两边的起点力。

    python run_molink.py python --steps 2000 --out out
    python run_molink.py molink --model molink_export/pbsa --module ... --pjrt ... --steps 2000 --out out
    python run_molink.py compare --out out
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "2026-12-11_cln025_pbcv"))
import cln025 as C  # noqa: E402  (不 import jax)

LAM = 0.1
SEED = 20261215


def base(npep_only=False):
    import openmm as mm
    import openmm.unit as u
    prm, crd, sysm, npep = C.load_system("native")
    for f in sysm.getForces():
        f.setForceGroup(0)
    baro = mm.MonteCarloBarostat(1 * u.bar, C.TEMP_K * u.kelvin)
    baro.setRandomNumberSeed(SEED)
    sysm.addForce(baro)
    return prm, sysm, npep


def context(sysm):
    import openmm as mm
    import openmm.unit as u
    integ = mm.LangevinMiddleIntegrator(C.TEMP_K * u.kelvin, 1 / u.picosecond, C.DT_FS * u.femtosecond)
    integ.setRandomNumberSeed(SEED)
    ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName("CUDA"),
                     {"Precision": "mixed", "DeterministicForces": "true"})
    st = mm.XmlSerializer.deserialize((EXP / "2026-12-12_cln025_pbsa/starts/start_1.xml").read_text())
    ctx.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
    ctx.setPositions(st.getPositions())
    ctx.setVelocities(st.getVelocities())
    return ctx, integ


def run(ctx, integ, npep, steps, tag, out, extra):
    import openmm.unit as u
    t = time.perf_counter()
    s0 = ctx.getState(getForces=True, getEnergy=True, groups={1})
    t_first = time.perf_counter() - t
    F = s0.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[:npep]
    np.save(out / f"force0_{tag}.npy", np.asarray(F, np.float64))
    integ.step(10)                                     # 预热
    t = time.perf_counter()
    integ.step(steps)
    ctx.getState(getEnergy=True)                       # 同步
    wall = time.perf_counter() - t
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    res = dict(mode=tag, host=platform.node(), steps=steps, lam=LAM, wall_s=wall,
               ms_per_step=1e3 * wall / steps, ns_per_day=steps * C.DT_FS * 1e-6 / (wall / 86400.0),
               first_eval_s=t_first, energy0_group1_kJ=float(s0.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)),
               positions_finite=bool(np.isfinite(pos).all()), **extra)
    print(json.dumps(res), flush=True)
    (out / f"run_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")


def cmd_python(a):
    import openmm as mm
    sys.path.insert(0, str(EXP / "2026-12-12_cln025_pbsa"))
    import jax.numpy as jnp
    import paired
    import pbcv
    import pbsa_cv as P
    out = HERE / a.out
    C.GRID_CHOICE = "h05n97"
    prm, sysm, npep = base()
    q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
    cv, _ = C.make_cv(prm, sysm, npep, dtype="fp32")
    paired._CV.update(cv=cv, sa=P.make_sa(rad, P.W_DEFAULT, dtype=jnp.float32)[0])
    log = {"calls": 0, "seconds": 0.0, "last_info": None}
    pbcv._ACTIVE.clear()
    pbcv._ACTIVE.update(cvf=paired.pbsa_fp32, name="pbsa", nprot=npep, log=log, offset=0.0)
    cvf = mm.CustomCVForce("lam*s")
    cvf.addGlobalParameter("lam", LAM)
    cvf.addCollectiveVariable("s", mm.PythonForce(pbcv.pb_compute))
    cvf.setForceGroup(1)
    sysm.addForce(cvf)
    ctx, integ = context(sysm)
    run(ctx, integ, npep, a.steps, "python", out, dict(pb_calls=log["calls"], pb_seconds=log["seconds"]))


def cmd_molink(a):
    from molink.jaxmlp.force import JaxForce
    out = HERE / a.out
    prm, sysm, npep = base()
    f = JaxForce(str(HERE / a.model), module=a.module, pjrt_plugin=a.pjrt, force_group=1)
    sysm.addForce(f)
    ctx, integ = context(sysm)
    ctx.setParameter("lam", LAM)
    run(ctx, integ, npep, a.steps, "molink", out, dict(model=a.model))


def cmd_compare(a):
    out = HERE / a.out
    Fp, Fm = np.load(out / "force0_python.npy"), np.load(out / "force0_molink.npy")
    r = dict(rel_dF=float(np.linalg.norm(Fm - Fp) / np.linalg.norm(Fp)),
             max_abs_dF_kJ_nm=float(np.abs(Fm - Fp).max()), norm_python=float(np.linalg.norm(Fp)),
             cos=float((Fm * Fp).sum() / np.linalg.norm(Fm) / np.linalg.norm(Fp)))
    for t in ("python", "molink"):
        p = out / f"run_{t}.json"
        if p.exists():
            r[t] = json.loads(p.read_text())
    print(json.dumps(r, indent=1))
    (out / "molink_vs_python.json").write_text(json.dumps(r, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("python", "molink", "compare"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", default="out")
    ap.add_argument("--model", default="molink_export/pbsa")
    ap.add_argument("--module", default=None)
    ap.add_argument("--pjrt", default=None)
    a = ap.parse_args()
    {"python": cmd_python, "molink": cmd_molink, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
