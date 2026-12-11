#!/usr/bin/env python3
"""Thrombin Y225P E / E*: MODELLER heavy.pdb -> solvated Amber inputs (183, openmm_dev; user 2026-12-11 "183 全都是183").

Follows experiments/2026-10-17_small_molecule_benchmark/scripts/prepare_hou_thrombin.py (Hou a1-a7):
  1. His states from `reduce -NOFLIP -HIS -NUClear`, all H then dropped and rebuilt by tleap.
     The two endpoints must share protonation: where reduce disagrees, the E assignment is used for both
     (recorded in prep_record.json).
  2. Truncated ends get ACE / NME: light chain both ends (1B, 14K are observation truncations), heavy chain
     C end (244); heavy N end Ile16 is the real terminus (NH3+, salt bridge to Asp194).
  3. SSBOND records inside the common range -> CYX + explicit S-S bonds.
  4. No crystal waters or ions (3S7K's K+ is a packing ion on a 2-fold axis; 3S7H has none).
  5. ff14SB / TIP3P / JC ions, rectangular box 12 A, neutralise, then n_salt = round(0.15 * N_wat / 55.5) NaCl.
Output: prep/<state>/{system.prmtop, system.rst7, protein.pdb, prep_record.json, tleap logs}.

    python prep_ee.py            # both states
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENV_BIN = Path(sys.executable).parent
BOX_A, SALT_M = 12.0, 0.15
RAW = dict(E="3S7K", Estar="3S7H")


def run(cmd, cwd: Path, log: Path, ok=(0,)):
    env = dict(os.environ, AMBERHOME=str(ENV_BIN.parent), OMP_NUM_THREADS="1",
               PATH=str(ENV_BIN) + os.pathsep + os.environ.get("PATH", ""))
    t = time.monotonic()
    with log.open("w") as fh:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, shell=isinstance(cmd, str))
    if p.returncode not in ok:
        raise RuntimeError(f"{cmd} -> rc {p.returncode}; see {log}")
    return round(time.monotonic() - t, 2)


def residues_from(path: Path):
    out = []
    for ln in path.read_text().splitlines():
        if not ln.startswith("ATOM"):
            continue
        key = (ln[21], int(ln[22:26]), ln[26].strip())
        if not out or out[-1]["key"] != key:
            out.append(dict(key=key, chain=ln[21], resseq=int(ln[22:26]), icode=ln[26].strip(), res=ln[17:20], atoms=[]))
        name = ln[12:16].strip()
        out[-1]["atoms"].append(dict(name=name, element=ln[76:78].strip() or name[0],
                                     xyz=np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])))
    return out


def write_pdb(path: Path, residues, renumber=True):
    lines, serial, rnum, prev, numbering = [], 0, 0, None, {}
    for r in residues:
        if prev is not None and r["chain"] != prev:
            lines.append("TER")
        prev = r["chain"]
        rnum += 1
        numbering[(r["chain"], r["resseq"], r["icode"])] = rnum
        for a in r["atoms"]:
            serial += 1
            nm = a["name"] if len(a["name"]) == 4 else " " + a["name"]
            if renumber:
                lines.append("ATOM  %5d %-4s %3s %s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s" % (
                    serial, nm, r["res"], "A", rnum, *a["xyz"], a["element"]))
            else:
                lines.append("ATOM  %5d %-4s %3s %s%4d%1s   %8.3f%8.3f%8.3f  1.00  0.00          %2s" % (
                    serial, nm, r["res"], r["chain"], r["resseq"], r["icode"] or " ", *a["xyz"], a["element"]))
    lines += ["TER", "END"]
    path.write_text("\n".join(lines) + "\n")
    return numbering


def his_states(residues, work: Path):
    write_pdb(work / "reduce_in.pdb", residues, renumber=False)
    run("reduce -NOFLIP -HIS -NUClear reduce_in.pdb > reduce_out.pdb", work, work / "reduce.log", ok=(0, 1))
    hs = {}
    for ln in (work / "reduce_out.pdb").read_text().splitlines():
        if ln.startswith("ATOM") and ln[17:20] == "HIS":
            hs.setdefault((ln[21], int(ln[22:26]), ln[26].strip()), set()).add(ln[12:16].strip())
    return {k: ("HIP" if {"HD1", "HE2"} <= v else "HID" if "HD1" in v else "HIE") for k, v in hs.items()}


def place(a, b, c, bond, angle_deg, torsion_deg):
    ang, tor = math.radians(angle_deg), math.radians(torsion_deg)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([-bond * math.cos(ang), bond * math.sin(ang) * math.cos(tor), bond * math.sin(ang) * math.sin(tor)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def dihedral(a, b, c, d):
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def add_caps(residues):
    out, by = [], {}
    for r in residues:
        by.setdefault(r["chain"], []).append(r)
    for ch, rs in by.items():
        first, last = rs[0], rs[-1]
        xyz = lambda r, n: next(a["xyz"] for a in r["atoms"] if a["name"] == n)
        if ch == "A":
            N, CA, C = xyz(first, "N"), xyz(first, "CA"), xyz(first, "C")
            c_ace = place(C, CA, N, 1.335, 121.9, -65.0)
            out.append(dict(chain=ch, resseq=first["resseq"], icode="cap", res="ACE", atoms=[
                dict(name="CH3", element="C", xyz=place(CA, N, c_ace, 1.522, 116.6, 180.0)),
                dict(name="C", element="C", xyz=c_ace),
                dict(name="O", element="O", xyz=place(CA, N, c_ace, 1.229, 122.5, 0.0))]))
        out.extend(rs)
        N, CA, C, O = (xyz(last, n) for n in ("N", "CA", "C", "O"))
        n_nme = place(N, CA, C, 1.335, 116.2, dihedral(N, CA, C, O) + 180.0)
        out.append(dict(chain=ch, resseq=last["resseq"], icode="cap", res="NME", atoms=[
            dict(name="N", element="N", xyz=n_nme), dict(name="C", element="C", xyz=place(CA, C, n_nme, 1.449, 121.9, 180.0))]))
    return out


def tleap(work: Path, tag: str, ss, ions=None, solvate=True):
    lines = ["source leaprc.protein.ff14SB", "source leaprc.water.tip3p", "P = loadpdb protein_amber.pdb"]
    lines += [f"bond P.{i}.SG P.{j}.SG" for i, j in ss]
    lines += ["check P", "charge P"]
    if solvate:
        lines.append(f"solvatebox P TIP3PBOX {BOX_A}")
        if ions:
            lines.append(f"addionsrand P Na+ {ions[0]} Cl- {ions[1]}")
    lines += ["charge P", f"saveamberparm P {tag}.prmtop {tag}.rst7", "quit"]
    (work / f"tleap_{tag}.in").write_text("\n".join(lines) + "\n")
    for f in (f"{tag}.prmtop", f"{tag}.rst7"):
        (work / f).unlink(missing_ok=True)
    run(["tleap", "-f", f"tleap_{tag}.in"], work, work / f"tleap_{tag}.log")
    log = (work / f"tleap_{tag}.log").read_text()
    if "FATAL" in log or "Errors = 0" not in log or not (work / f"{tag}.prmtop").exists():
        raise RuntimeError(f"tleap {tag} reported errors; see tleap_{tag}.log")
    return log


def main():
    rec_all, states_all, prepared = {}, {}, {}
    for st in ("E", "Estar"):
        work = HERE / "prep" / st
        work.mkdir(parents=True, exist_ok=True)
        res = [r for r in residues_from(HERE / "modeller" / st / "heavy.pdb")]
        for r in res:
            r["atoms"] = [a for a in r["atoms"] if a["element"] != "H"]
        states_all[st] = his_states(res, work)
        prepared[st] = (work, res)
    his = {}
    for k in sorted(set(states_all["E"]) | set(states_all["Estar"])):
        his[k] = states_all["E"].get(k, states_all["Estar"].get(k))
    for st, (work, res) in prepared.items():
        rec = dict(state=st, pdb=RAW[st], his_reduce={f"{k[0]}{k[1]}{k[2]}": v for k, v in sorted(states_all[st].items())},
                   his_used={f"{k[0]}{k[1]}{k[2]}": v for k, v in sorted(his.items())})
        rec["his_disagree"] = sorted(f"{k[0]}{k[1]}{k[2]}" for k in his
                                     if states_all["E"].get(k) != states_all["Estar"].get(k))
        ss = []
        for ln in (HERE / "pdb_raw" / f"{RAW[st]}.pdb").read_text().splitlines():
            if ln.startswith("SSBOND"):
                a = (ln[15], int(ln[17:21]), ln[21].strip())
                b = (ln[29], int(ln[31:35]), ln[35].strip())
                ss.append((a, b))
        keys = {r["key"] for r in res}
        ss = [(a, b) for a, b in ss if a in keys and b in keys]
        sskeys = {k for p in ss for k in p}
        for r in res:
            if r["res"] == "HIS":
                r["res"] = his[r["key"]]
            if r["res"] == "CYS" and r["key"] in sskeys:
                r["res"] = "CYX"
        capped = add_caps(res)
        numbering = write_pdb(work / "protein_amber.pdb", capped)
        sg = {r["key"]: next(a["xyz"] for a in r["atoms"] if a["name"] == "SG") for r in res if r["res"] == "CYX"}
        rec["disulfides"] = [dict(a=f"{a[0]}{a[1]}{a[2]}", b=f"{b[0]}{b[1]}{b[2]}", leap=[numbering[a], numbering[b]],
                                  sg_sg_A=round(float(np.linalg.norm(sg[a] - sg[b])), 3)) for a, b in ss]
        pairs = [(numbering[a], numbering[b]) for a, b in ss]
        log = tleap(work, "dry", pairs, solvate=False)
        qdry = float(re.findall(r"Total unperturbed charge:\s+(-?[\d.]+)", log)[-1])
        log = tleap(work, "probe", pairs)
        import openmm.app as app
        top = app.AmberPrmtopFile(str(work / "probe.prmtop")).topology
        nwat = sum(1 for r in top.residues() if r.name in ("WAT", "HOH"))
        nsalt = round(SALT_M * nwat / 55.5)
        qn = int(round(qdry))
        ions = (nsalt + max(0, -qn), nsalt + max(0, qn))
        tleap(work, "system", pairs, ions=ions)
        for f in ("probe.prmtop", "probe.rst7"):
            (work / f).unlink(missing_ok=True)
        top = app.AmberPrmtopFile(str(work / "system.prmtop")).topology
        rec.update(protein_charge=qdry, n_water_probe=nwat, ions_na_cl=list(ions), n_atoms=top.getNumAtoms(),
                   n_protein_atoms=app.AmberPrmtopFile(str(work / "dry.prmtop")).topology.getNumAtoms(),
                   caps=[f"{r['chain']}{r['resseq']}:{r['res']}" for r in capped if r["res"] in ("ACE", "NME")])
        (work / "prep_record.json").write_text(json.dumps(rec, indent=1) + "\n")
        rec_all[st] = rec
        print(st, {k: rec[k] for k in ("protein_charge", "n_protein_atoms", "n_atoms", "ions_na_cl", "his_disagree")}, flush=True)


if __name__ == "__main__":
    main()
