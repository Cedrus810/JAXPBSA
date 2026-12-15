#!/usr/bin/env python3
"""CLN025（YYDPETGTWY，PDB 5AWL）：可微 PB 作为 CV 进入哈密顿量的试验（183，2026-12-11）。

用户 2026-12-11 原话："开干 （我们 拿一个多肽试试把 ……" / "CLN025 👆" / "没叫你 测试 我们的多态"。
PB-CV 组件沿用 ../2026-12-11_folded_pb_research/pbcv.py（PythonForce + CustomCVForce；FD 一致性已在凝血酶上核过）。

子命令（都在 183，openmm_dev 只读使用）：
  prep     native（5AWL 重原子）与 extended（tleap sequence）两个起点：ff14SB / TIP3P / JC，带电端基（NH3+ / COO−），
           12 Å 盒，中和后加 0.15 M NaCl（与 PB 模型的盐浓度一致）。
  md       无偏置 MD：最小化 → 100 ps NPT 平衡 → 生产（340 K，1 bar，2 fs，HBonds，PME 0.9 nm），
           每 1 ps 存一帧肽坐标（Å，npy），按 100 ps 分块落盘，可续跑。
  analyze  每帧离线算 CV：U_RF（kJ/mol）、χ_D3 = δqᵀ∇_q U_RF（Asp3：OD1/OD2 各 −0.5 e、CG +1.0 e）、
           Cα RMSD 对 5AWL、Cα1–Cα10 距离。fp32、tol 1e-5，单网格 0.5 Å、padding 15 Å，网格按 native 起点定尺。
  mts      偏置 MD 冒烟：native 起点，CV = U_RF，s0 = extended 段 U_RF 均值，k 使起始偏置 10 kT；
           MTSLangevinIntegrator：PB 力组每 n 个内步算一次（外步 = n × 2 fs），对照 n = 1（每步都算）。

    python cln025.py prep
    python cln025.py md --start native --ns 1
    python cln025.py analyze --start native
    python cln025.py mts --nsub 5 --steps 5000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-11_folded_pb_research"))
ENV_BIN = Path(sys.executable).parent
TEMP_K, DT_FS, SALT_M, BOX_A = 340.0, 2.0, 0.15, 12.0
SEQ = "TYR TYR ASP PRO GLU THR GLY THR TRP TYR".split()


# ------------------------------------------------------------------ prep
def run(cmd, cwd, log):
    env = dict(os.environ, AMBERHOME=str(ENV_BIN.parent), PATH=str(ENV_BIN) + os.pathsep + os.environ["PATH"])
    with open(log, "w") as fh:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    txt = Path(log).read_text()
    if p.returncode or "FATAL" in txt or "Errors = 0" not in txt:
        raise RuntimeError(f"{cmd} failed; see {log}")
    return txt


def leap(work: Path, tag: str, load: str, ions=None, solvate=True):
    lines = ["source leaprc.protein.ff14SB", "source leaprc.water.tip3p", load, "check P", "charge P"]
    if solvate:
        lines.append(f"solvatebox P TIP3PBOX {BOX_A}")
        if ions:
            if ions[0]:
                lines.append(f"addionsrand P Na+ {ions[0]}")
            if ions[1]:
                lines.append(f"addionsrand P Cl- {ions[1]}")
    lines += ["charge P", f"saveamberparm P {tag}.prmtop {tag}.rst7", "savepdb P " + tag + ".pdb", "quit"]
    (work / f"leap_{tag}.in").write_text("\n".join(lines) + "\n")
    return run(["tleap", "-f", f"leap_{tag}.in"], work, work / f"leap_{tag}.log")


def prep(_a):
    import openmm.app as app
    for start in ("native", "extended"):
        work = HERE / "prep" / start
        work.mkdir(parents=True, exist_ok=True)
        if start == "native":
            # heavy atoms of 5AWL (no altlocs, complete incl. OXT); terminal residues renamed for ff14SB
            out = []
            for ln in (HERE / "pdb_raw/5AWL.pdb").read_text().splitlines():
                if ln.startswith("ATOM"):
                    out.append(ln)
            (work / "peptide_heavy.pdb").write_text("\n".join(out) + "\nTER\nEND\n")
            load = "P = loadpdb peptide_heavy.pdb"
        else:
            load = "P = sequence { N" + SEQ[0] + " " + " ".join(SEQ[1:-1]) + " C" + SEQ[-1] + " }"
        txt = leap(work, "dry", load, solvate=False)
        q = float(re.findall(r"Total unperturbed charge:\s+(-?[\d.]+)", txt)[-1])
        leap(work, "probe", load)
        nwat = sum(1 for r in app.AmberPrmtopFile(str(work / "probe.prmtop")).topology.residues() if r.name in ("WAT", "HOH"))
        ns = round(SALT_M * nwat / 55.5)
        qn = int(round(q))
        ions = (ns + max(0, -qn), ns + max(0, qn))
        leap(work, "system", load, ions=ions)
        for f in ("probe.prmtop", "probe.rst7", "probe.pdb"):
            (work / f).unlink(missing_ok=True)
        top = app.AmberPrmtopFile(str(work / "system.prmtop")).topology
        npep = app.AmberPrmtopFile(str(work / "dry.prmtop")).topology.getNumAtoms()
        rec = dict(start=start, charge=q, n_water_probe=nwat, ions_na_cl=list(ions), n_atoms=top.getNumAtoms(),
                   n_peptide_atoms=npep, residues=[r.name for r in list(top.residues())[:10]])
        (work / "prep_record.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(rec, flush=True)


# ------------------------------------------------------------------ helpers
def load_system(start):
    import openmm.app as app
    import openmm.unit as u
    work = HERE / "prep" / start
    prm = app.AmberPrmtopFile(str(work / "system.prmtop"))
    crd = app.AmberInpcrdFile(str(work / "system.rst7"))
    rec = json.loads((work / "prep_record.json").read_text())
    sysm = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    return prm, crd, sysm, rec["n_peptide_atoms"]


def peptide_params(prm, sysm, npep):
    from jaxpbsa.openmm_io import assign_radii, extract_nonbonded
    idx = np.arange(npep)
    q = np.asarray(extract_nonbonded(sysm).charge)[idx]
    rad = np.asarray(assign_radii(prm.topology, "mbondi2", atom_indices=idx))[idx]
    res = list(prm.topology.residues())
    asp = res[2]
    assert asp.name == "ASP", asp.name
    dq = np.zeros(npep)
    for at in asp.atoms():
        dq[at.index] = {"OD1": -0.5, "OD2": -0.5, "CG": 1.0}.get(at.name, 0.0)
    assert np.count_nonzero(dq) == 3 and abs(dq.sum()) < 1e-12
    ca = np.array([at.index for at in prm.topology.atoms() if at.name == "CA" and at.index < npep])
    return q, rad, dq, ca


def native_ca():
    xs = [ln for ln in (HERE / "pdb_raw/5AWL.pdb").read_text().splitlines() if ln.startswith("ATOM") and ln[12:16].strip() == "CA"]
    return np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in xs])


def kabsch_rmsd(P, Q):
    P, Q = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    S[-1] *= d
    return float(np.sqrt(max(0.0, (np.sum(P * P) + np.sum(Q * Q) - 2 * S.sum()) / len(P))))


# ------------------------------------------------------------------ md
def md(a):
    import openmm as mm
    import openmm.unit as u
    out = HERE / "md" / a.start
    out.mkdir(parents=True, exist_ok=True)
    prm, crd, sysm, npep = load_system(a.start)
    sysm.addForce(mm.MonteCarloBarostat(1 * u.bar, TEMP_K * u.kelvin))
    integ = mm.LangevinMiddleIntegrator(TEMP_K * u.kelvin, 1 / u.picosecond, DT_FS * u.femtosecond)
    ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    chk = out / "state.chk"
    nchunk = int(round(a.ns * 1000 / 100))
    done = sorted(out.glob("chunk_*.npy"))
    if done and chk.exists():
        ctx.loadCheckpoint(chk.read_bytes())
    else:
        ctx.setPositions(crd.positions)
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 5000)
        ctx.setVelocitiesToTemperature(TEMP_K * u.kelvin, 1)
        t0 = time.time()
        integ.step(int(100 / (DT_FS * 1e-3)))
        (out / "equil.json").write_text(json.dumps({"equil_ps": 100, "wall_s": time.time() - t0}) + "\n")
        done = []
    steps_per_frame = int(1.0 / (DT_FS * 1e-3))
    for c in range(len(done), nchunk):
        t0 = time.time()
        frames = []
        for _ in range(100):
            integ.step(steps_per_frame)
            frames.append(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)[:npep])
        np.save(out / f"chunk_{c:03d}.npy", np.asarray(frames, np.float32))
        chk.write_bytes(ctx.createCheckpoint())
        (out / "state.xml").write_text(mm.XmlSerializer.serialize(
            ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)))
        wall = time.time() - t0
        print(json.dumps({"start": a.start, "chunk": c, "ps": (c + 1) * 100, "wall_s": round(wall, 1),
                          "ns_per_day": round(0.1 / (wall / 86400), 1)}), flush=True)


# ------------------------------------------------------------------ analyze
def make_cv(prm, sysm, npep, dtype="fp32"):
    import jax.numpy as jnp
    from pbcv import PBCV
    q, rad, dq, ca = peptide_params(prm, sysm, npep)
    # one fixed cubic grid for every frame and both starts, sized from the native 5AWL start (centred):
    # half-width = largest native half-extent + padding (22 A) ~ 30 A, enough for an extended 10-mer (~35 A)
    import openmm.unit as u
    ref = np.asarray(load_system("native")[1].positions.value_in_unit(u.angstrom))[:npep]
    grid = None
    if GRID_CHOICE != "ref":
        # 2026-12-11 提速（bench/grid_mg.json）：MG 友好边长、以原点为中心的立方网格；半宽 24 Å 盖住全部伸展帧（最大半跨度 ~19 Å）
        from jaxpbsa.pb.grid import GridSpec
        h, nn = {"h05n97": (0.5, 97), "h10n49": (1.0, 49)}[GRID_CHOICE]
        grid = GridSpec(tuple([-0.5 * (nn - 1) * h] * 3), (nn, nn, nn), h)
    cv = PBCV(ref, q, rad, dq, padding=a_padding, cubic=True, dtype=jnp.float32 if dtype == "fp32" else jnp.float64,
              tol=1e-5 if dtype == "fp32" else 1e-8, grid=grid)
    return cv, ca


a_padding = 22.0
GRID_CHOICE = "ref"   # ref = 161³ h0.5（第 1、2 项所用）；h05n97 / h10n49 见 bench_grid.py


def analyze(a):
    prm, crd, sysm, npep = load_system(a.start)
    cv, ca = make_cv(prm, sysm, npep)
    nca = native_ca()
    out = HERE / "md" / a.start / "cv.json"
    rows = json.loads(out.read_text())["rows"] if out.exists() else []
    chunks = sorted((HERE / "md" / a.start).glob("chunk_*.npy"))
    t0 = time.time()
    fi = 0
    for ch in chunks:
        X = np.load(ch)
        for x in X:
            if fi < len(rows):
                fi += 1
                continue
            s_u, _, info_u = cv("urf", x)
            s_c, _, _ = cv("chi", x)
            ext = (x.max(0) - x.min(0)).tolist()
            rows.append(dict(frame=fi, ps=fi + 1, urf=s_u, chi_d3=s_c, rmsd_ca=kabsch_rmsd(x[ca], nca),
                             ca1_ca10=float(np.linalg.norm(x[ca[0]] - x[ca[-1]])), extent_A=ext,
                             status=int(info_u["coarse_solvent"]["status"])))
            fi += 1
        json.dump({"start": a.start, "grid": list(cv.grid.shape), "padding_A": a_padding, "rows": rows,
                   "wall_s": time.time() - t0}, open(out, "w"))
        print(a.start, ch.name, len(rows), flush=True)
    r = rows
    summ = {k: [float(np.mean([x[k] for x in r])), float(np.std([x[k] for x in r]))] for k in ("urf", "chi_d3", "rmsd_ca", "ca1_ca10")}
    summ["n"] = len(r)
    summ["bad_status"] = sum(x["status"] != 0 for x in r)
    print(a.start, json.dumps(summ), flush=True)


# ------------------------------------------------------------------ mts smoke
def mts(a):
    import openmm as mm
    import openmm.unit as u
    import pbcv
    prm, crd, sysm, npep = load_system("native")
    cv, ca = make_cv(prm, sysm, npep)
    nat = json.loads((HERE / "md/native/cv.json").read_text())["rows"]
    ext = json.loads((HERE / "md/extended/cv.json").read_text())["rows"]
    s_nat = float(np.mean([x["urf"] for x in nat]))
    s_ext = float(np.mean([x["urf"] for x in ext]))
    kT = 0.0083144626 * TEMP_K
    k = 2 * 10 * kT / (s_nat - s_ext) ** 2
    # start from the end of the native unbiased run
    for f in sysm.getForces():
        f.setForceGroup(0)
    log = {"calls": 0, "seconds": 0.0, "last_info": None}
    x_last = np.load(sorted((HERE / "md/native").glob("chunk_*.npy"))[-1])[-1]
    s_start = cv("urf", x_last)[0]
    pbcv._ACTIVE.clear()
    pbcv._ACTIVE.update(cvf=cv, name="urf", nprot=npep, log=log, offset=s_start)
    pyf = mm.PythonForce(pbcv.pb_compute)
    cvf = mm.CustomCVForce("0.5*k*(s-s0)^2")
    cvf.addGlobalParameter("k", k)
    cvf.addGlobalParameter("s0", s_ext - s_start)
    cvf.addCollectiveVariable("s", pyf)
    cvf.setForceGroup(1)
    sysm.addForce(cvf)
    sysm.addForce(mm.MonteCarloBarostat(1 * u.bar, TEMP_K * u.kelvin))
    if a.nsub == 1:
        integ = mm.LangevinMiddleIntegrator(TEMP_K * u.kelvin, 1 / u.picosecond, DT_FS * u.femtosecond)
        dt_outer = DT_FS
    else:
        dt_outer = DT_FS * a.nsub
        integ = mm.MTSLangevinIntegrator(TEMP_K * u.kelvin, 1 / u.picosecond, dt_outer * u.femtosecond,
                                         [(1, 1), (0, a.nsub)])
    ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    st0 = mm.XmlSerializer.deserialize((HERE / "md/native/state.xml").read_text())
    ctx.setPeriodicBoxVectors(*st0.getPeriodicBoxVectors())
    ctx.setPositions(st0.getPositions())
    ctx.setVelocities(st0.getVelocities())
    nat_ca = native_ca()
    traj = []
    n_outer = int(a.steps * DT_FS / dt_outer)
    every = max(1, int(1.0 / (dt_outer * 1e-3)))   # report every 1 ps
    t0 = time.time()
    for i in range(n_outer // every):
        integ.step(every)
        st = ctx.getState(getPositions=True, getEnergy=True, groups={1})
        x = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)[:npep]
        s = float(cvf.getCollectiveVariableValues(ctx)[0]) + s_start
        traj.append(dict(ps=round((i + 1) * every * dt_outer * 1e-3, 3), urf=s,
                         bias=st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                         rmsd_ca=kabsch_rmsd(x[ca], nat_ca), status=int(log["last_info"]["coarse_solvent"]["status"])))
    wall = time.time() - t0
    out = HERE / "mts"
    out.mkdir(exist_ok=True)
    res = dict(nsub=a.nsub, dt_outer_fs=dt_outer, inner_steps=a.steps, k=k, s_native_mean=s_nat, s_extended_mean=s_ext,
               s_start=s_start, wall_s=wall, ns_per_day=a.steps * DT_FS * 1e-6 / (wall / 86400),
               pyforce_calls=log["calls"], pyforce_seconds=log["seconds"], host=platform.node(), traj=traj)
    res["grid"] = GRID_CHOICE
    (out / f"mts_n{a.nsub}{'' if GRID_CHOICE == 'ref' else '_' + GRID_CHOICE}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k2: v for k2, v in res.items() if k2 != "traj"}), flush=True)
    print("first/last", traj[0], traj[-1], flush=True)


# ------------------------------------------------------------------ metadynamics
def metad(a):
    """Well-tempered metaD（2026-12-12，用户："可以 你先181冒烟"）。CV = U_RF（PB，PythonForce）或 Cα RMSD（RMSDForce，对照）。
    偏置力（Metadynamics 内部的 CustomCVForce）放在力组 1；MTSLangevin 每外步算一次，其余力每外步 nsub 次。
    起点 = native 无偏置 1 ns 末态。每 1 ps：记录 CV、偏置能、肽坐标；每块落盘（chunk_*.npy、traj.json、state.chk），
    偏置由 Metadynamics 写进 bias/（续跑时按"其他进程"的偏置读回，总偏置不变）。"""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import pbcv
    out = HERE / "metad" / f"{a.cv}_n{a.nsub}_rep{a.rep}"
    (out / "bias").mkdir(parents=True, exist_ok=True)
    prm, crd, sysm, npep = load_system("native")
    for f in sysm.getForces():
        f.setForceGroup(0)
    sysm.addForce(mm.MonteCarloBarostat(1 * u.bar, TEMP_K * u.kelvin))
    q, rad, dq, ca = peptide_params(prm, sysm, npep)
    log = {"calls": 0, "seconds": 0.0, "last_info": None}
    if a.cv == "urf":
        cv, _ = make_cv(prm, sysm, npep)
        offset = float(np.mean([x["urf"] for x in json.loads((HERE / "md/native/cv.json").read_text())["rows"]]))
        pbcv._ACTIVE.clear()
        pbcv._ACTIVE.update(cvf=cv, name="urf", nprot=npep, log=log, offset=offset)
        var = app.BiasVariable(mm.PythonForce(pbcv.pb_compute), -1200.0, 400.0, a.width or 20.0, False)
        cv_unit = "kJ/mol relative to native mean U_RF"
    else:
        offset = 0.0
        nat = native_ca() * 0.1
        ref = np.zeros((sysm.getNumParticles(), 3))
        ref[ca] = nat
        var = app.BiasVariable(mm.RMSDForce(ref * u.nanometer, [int(i) for i in ca]), 0.0, 1.2, a.width or 0.03, False)
        cv_unit = "nm"
    dt_outer = DT_FS * a.nsub
    freq = max(1, int(round(1.0 / (dt_outer * 1e-3))))            # one Gaussian per ps
    steps_chunk = freq * a.chunk_ps
    meta = app.Metadynamics(sysm, [var], TEMP_K * u.kelvin, a.bias_factor, a.height * u.kilojoule_per_mole, freq,
                            saveFrequency=steps_chunk, biasDir=str(out / "bias"))
    meta._force.setForceGroup(1)
    if a.nsub == 1:
        integ = mm.LangevinMiddleIntegrator(TEMP_K * u.kelvin, 1 / u.picosecond, DT_FS * u.femtosecond)
    else:
        integ = mm.MTSLangevinIntegrator(TEMP_K * u.kelvin, 1 / u.picosecond, dt_outer * u.femtosecond, [(1, 1), (0, a.nsub)])
    sim = app.Simulation(prm.topology, sysm, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    chk = out / "state.chk"
    trajf = out / "traj.json"
    traj = json.loads(trajf.read_text())["traj"] if trajf.exists() and chk.exists() else []
    if traj:
        sim.loadCheckpoint(str(chk))
    else:
        st0 = mm.XmlSerializer.deserialize((HERE / "md/native/state.xml").read_text())
        sim.context.setPeriodicBoxVectors(*st0.getPeriodicBoxVectors())
        sim.context.setPositions(st0.getPositions())
        sim.context.setVelocities(st0.getVelocities())
    nat_ca = native_ca()
    n_chunks = int(round(a.ns * 1000 / a.chunk_ps))
    for c in range(len(traj) // a.chunk_ps, n_chunks):
        t0 = time.time()
        frames = []
        for _ in range(a.chunk_ps):
            meta.step(sim, freq)
            st = sim.context.getState(getPositions=True, getEnergy=True, groups={1})
            x = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)[:npep]
            frames.append(x.astype(np.float32))
            s = float(meta.getCollectiveVariables(sim)[0])
            traj.append(dict(ps=len(traj) + 1, cv=s + offset if a.cv == "urf" else s,
                             bias=st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                             rmsd_ca=kabsch_rmsd(x[ca], nat_ca), ca1_ca10=float(np.linalg.norm(x[ca[0]] - x[ca[-1]])),
                             pb_status=int(log["last_info"]["coarse_solvent"]["status"]) if log["last_info"] else None))
        np.save(out / f"chunk_{c:04d}.npy", np.asarray(frames))
        sim.saveCheckpoint(str(chk))
        wall = time.time() - t0
        json.dump(dict(cv=a.cv, cv_unit=cv_unit, offset=offset, nsub=a.nsub, dt_outer_fs=dt_outer, height_kJ=a.height,
                       bias_factor=a.bias_factor, width=a.width or (20.0 if a.cv == "urf" else 0.03), freq_outer=freq,
                       temperature_K=TEMP_K, grid=GRID_CHOICE, host=platform.node(), pb_calls=log["calls"],
                       pb_seconds=log["seconds"], traj=traj), open(trajf, "w"))
        np.save(out / "free_energy.npy", np.asarray(meta.getFreeEnergy().value_in_unit(u.kilojoule_per_mole)))
        print(json.dumps({"cv": a.cv, "chunk": c, "ps": len(traj), "ns_per_day": round(a.chunk_ps * 1e-3 / (wall / 86400), 1),
                          "cv_last": traj[-1]["cv"], "rmsd_last": round(traj[-1]["rmsd_ca"], 2),
                          "rmsd_max_chunk": round(max(t["rmsd_ca"] for t in traj[-a.chunk_ps:]), 2)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prep")
    p = sp.add_parser("md")
    p.add_argument("--start", choices=("native", "extended"), required=True)
    p.add_argument("--ns", type=float, default=1.0)
    p = sp.add_parser("analyze")
    p.add_argument("--start", choices=("native", "extended"), required=True)
    p = sp.add_parser("mts")
    p.add_argument("--nsub", type=int, default=5)
    p.add_argument("--steps", type=int, default=5000, help="inner 2 fs steps")
    p.add_argument("--grid", choices=("ref", "h05n97", "h10n49"), default="ref")
    p = sp.add_parser("metad")
    p.add_argument("--cv", choices=("urf", "rmsd"), required=True)
    p.add_argument("--nsub", type=int, default=10)
    p.add_argument("--ns", type=float, default=100.0)
    p.add_argument("--chunk-ps", type=int, default=100)
    p.add_argument("--rep", type=int, default=1)
    p.add_argument("--height", type=float, default=1.0, help="kJ/mol")
    p.add_argument("--bias-factor", type=float, default=8.0)
    p.add_argument("--width", type=float, default=None, help="urf: kJ/mol (default 20); rmsd: nm (default 0.03)")
    p.add_argument("--grid", choices=("ref", "h05n97", "h10n49"), default="h05n97")
    a = ap.parse_args()
    global GRID_CHOICE
    GRID_CHOICE = getattr(a, "grid", "ref")
    if a.cmd in ("analyze", "mts", "metad"):
        import jax
        jax.config.update("jax_enable_x64", True)
        sys.path.insert(0, str(HERE.parents[1]))
    else:
        sys.path.insert(0, str(HERE.parents[1]))
    {"prep": prep, "md": md, "analyze": analyze, "mts": mts, "metad": metad}[a.cmd](a)


if __name__ == "__main__":
    main()
