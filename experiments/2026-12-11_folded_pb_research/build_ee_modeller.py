#!/usr/bin/env python3
"""Thrombin Y225P E (3S7K) / E* (3S7H): build the autolysis loop with MODELLER so both share one sequence.

Research memo docs/DIFFERENTIABLE_PB_FOLDED_PROTEIN_RESEARCH.md step 2 (E/E* endpoint check).
Run with the SYSTEM python on 181 (MODELLER 10.8; not openmm_dev), same arrangement as the Hou a1-a4
loop build (experiments/2026-10-17_small_molecule_benchmark/scripts/build_thrombin_loop_modeller.py):

    python3 experiments/2026-12-11_folded_pb_research/build_ee_modeller.py --state E  --models 10
    python3 experiments/2026-12-11_folded_pb_research/build_ee_modeller.py --state Estar --models 10

Choices (2026-12-11):
  * copy: chains A (light) / B (heavy) of each entry; 3S7K's second copy C/D is not used.
  * common range = residues observed in BOTH entries: light 1B..14K, heavy 16..244 (chymotrypsin
    numbering).  3S7K's extra light 15 and heavy 245-246 are trimmed, so both targets are identical.
  * loop (from each file's REMARK 465): E builds B149-149E (TANVGK); E* builds B147-149E (TWTANVGK).
    Only the built residues are optimised; every observed atom keeps its crystal xyz.
  * template = ATOM records only, altloc ' ' or 'A' (3S7H has 8 residues with altlocs).
    Heteroatoms are dropped: 3S7K's K+ sits on the crystallographic 2-fold axis (occupancy 0.5,
    ligands Tyr14J O, Tyr134 OH, waters), not in the Na+ site; 3S7H has no cation.  Both endpoints
    are therefore compared with an empty Na+ site.  NAG/GOL/TRS and waters are not kept.
  * MODELLER cannot use insertion codes, so the template is renumbered sequentially per chain;
    numbering.csv maps sequential -> chymotrypsin numbering.
Output: experiments/2026-12-11_folded_pb_research/modeller/<state>/  (template_clean.pdb, alignment.ali,
numbering.csv, model_NN.pdb, build_record.json, heavy.pdb = lowest loop-DOPE model renumbered back).
stdlib + modeller only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import time

HERE = Path(__file__).resolve().parent
AA1 = dict(zip("ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
               "ACDEFGHIKLMNPQRSTVWY"))
SEED0 = -1000
STATES = {"E": dict(pdb="3S7K", insert_after="148"), "Estar": dict(pdb="3S7H", insert_after="146")}
LIGHT = ("1B", "14K")
HEAVY = ("16", "244")


def rid(ln):
    return ln[22:27].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True, choices=list(STATES))
    ap.add_argument("--models", type=int, default=10)
    a = ap.parse_args()
    st = STATES[a.state]
    src = HERE / "pdb_raw" / f"{st['pdb']}.pdb"
    out = HERE / "modeller" / a.state
    out.mkdir(parents=True, exist_ok=True)
    lines = src.read_text().splitlines()

    # residues per chain in file order, with their atom lines (altloc ' '/'A' only)
    chains = {"A": [], "B": []}
    for ln in lines:
        if ln.startswith("ATOM") and ln[21] in chains and ln[16] in " A":
            c = chains[ln[21]]
            if not c or c[-1]["id"] != rid(ln):
                c.append(dict(id=rid(ln), res=ln[17:20], atoms=[]))
            c[-1]["atoms"].append(ln)

    def trim(c, lo, hi):
        ids = [r["id"] for r in c]
        return c[ids.index(lo): ids.index(hi) + 1]

    ra, rb = trim(chains["A"], *LIGHT), trim(chains["B"], *HEAVY)
    loop = []
    for ln in lines:
        p = ln.split()
        if ln.startswith("REMARK 465") and len(p) == 5 and p[3] == "B" and p[2] in AA1:
            n = p[4]
            if n.startswith("147") or n.startswith("148") or n.startswith("149"):
                loop.append((n, p[2]))
    cut = [r["id"] for r in rb].index(st["insert_after"]) + 1
    if "".join(AA1[r] for _, r in loop) not in ("TANVGK", "TWTANVGK") or rb[cut]["id"] != "150":
        raise SystemExit(f"unexpected loop {loop} or gap end {rb[cut]['id']}")

    # sequential renumbering; template written without altloc column and insertion codes
    num, tl = [], []
    for ch, seg in (("A", ra), ("B", rb[:cut] + [dict(id=n, res=r, atoms=[]) for n, r in loop] + rb[cut:])):
        for i, r in enumerate(seg, 1):
            num.append((ch, i, r["id"], r["res"], "built" if not r["atoms"] else "observed"))
            for at in r["atoms"]:
                tl.append(at[:16] + " " + at[17:22] + f"{i:4d} " + at[27:])
    (out / "template_clean.pdb").write_text("\n".join(tl) + "\nEND\n")
    (out / "numbering.csv").write_text("chain,seq,chymotrypsin,resname,status\n"
                                       + "".join(",".join(map(str, x)) + "\n" for x in num))
    sa = "".join(AA1[r["res"]] for r in ra)
    sb_obs = "".join(AA1[r["res"]] for r in rb[:cut]) + "-" * len(loop) + "".join(AA1[r["res"]] for r in rb[cut:])
    sb = "".join(AA1[r["res"]] for r in rb[:cut]) + "".join(AA1[r] for _, r in loop) + "".join(AA1[r["res"]] for r in rb[cut:])
    nb = len(sb)
    ali = (f">P1;tmpl\nstructureX:template_clean:1:A:{nb}:B::::\n{sa}/{sb_obs}*\n\n"
           f">P1;target\nsequence:target:::::::0.00: 0.00\n{sa}/{sb}*\n")
    (out / "alignment.ali").write_text(ali)
    b0, b1 = cut + 1, cut + len(loop)

    import modeller
    from modeller import Environ, Selection, log
    from modeller.automodel import AutoModel, assess

    class LoopOnly(AutoModel):
        def special_patches(self, aln):
            self.rename_segments(segment_ids=["A", "B"], renumber_residues=[1, 1])

        def select_atoms(self):
            return Selection(self.residue_range(f"{b0}:B", f"{b1}:B"))

    log.none()
    rec_path = out / "build_record.json"
    record = json.loads(rec_path.read_text()) if rec_path.exists() else dict(
        state=a.state, pdb=st["pdb"], source=str(src), light=LIGHT, heavy=HEAVY,
        loop=[f"B{n}{r}" for n, r in loop], loop_seq_index=[b0, b1], target_sequence=f"{sa}/{sb}",
        alignment=ali, optimised="built loop only; all other atoms keep crystal xyz",
        seed_rule=f"model i: Environ(rand_seed={SEED0}-i)", models={})
    record.update(modeller=modeller.info.version, python=platform.python_version(), host=platform.node())
    cwd = os.getcwd()
    os.chdir(out)
    try:
        for i in range(1, a.models + 1):
            name = f"model_{i:02d}.pdb"
            if (out / name).exists():
                continue
            t0 = time.monotonic()
            env = Environ(rand_seed=SEED0 - i)
            env.io.atom_files_directory = [str(out)]
            env.io.hetatm = False
            m = LoopOnly(env, alnfile="alignment.ali", knowns="tmpl", sequence="target", assess_methods=(assess.DOPE,))
            m.starting_model = m.ending_model = 1
            m.make()
            res = m.outputs[0]
            if res.get("failure"):
                record["models"][name] = dict(seed=SEED0 - i, failure=str(res["failure"]))
                continue
            shutil.move(res["name"], name)
            mdl = modeller.Model(env, file=name)
            loop_dope = Selection(mdl.residue_range(f"{b0}:B", f"{b1}:B")).assess_dope()
            record["models"][name] = dict(seed=SEED0 - i, molpdf=res["molpdf"], dope=res["DOPE score"],
                                          loop_dope=loop_dope, wall_s=round(time.monotonic() - t0, 2))
            rec_path.write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps({name: record["models"][name]}), flush=True)
    finally:
        for f in os.listdir(out):
            if f.startswith("target.") and not f.endswith(".pdb"):
                os.remove(out / f)
        os.chdir(cwd)

    # observed atoms must keep crystal xyz (same residue, same element, nearest atom; MODELLER may swap
    # symmetric labels); pick the lowest loop-DOPE model, map back to chymotrypsin numbering
    obs = {}
    for ln in tl:
        obs.setdefault((ln[21], int(ln[22:26]), ln[76:78].strip()), []).append(
            (float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    back = {(c, i): (cid, status) for c, i, cid, _, status in num}
    for name, m in record["models"].items():
        if "failure" in m:
            continue
        dmax = 0.0
        for ln in (out / name).read_text().splitlines():
            if not ln.startswith("ATOM"):
                continue
            k = (ln[21], int(ln[22:26]), ln[76:78].strip())
            if back[(k[0], k[1])][1] == "observed" and ln[12:16].strip() != "OXT":
                x = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
                dmax = max(dmax, min(sum((p - q) ** 2 for p, q in zip(x, y)) ** 0.5 for y in obs[k]))
        m["observed_max_shift_A"] = round(dmax, 4)
    ok = {k: v for k, v in record["models"].items() if "failure" not in v}
    best = min(ok, key=lambda k: ok[k]["loop_dope"])
    record["selected"] = best
    hl = []
    for ln in (out / best).read_text().splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() != "OXT":
            cid = back[(ln[21], int(ln[22:26]))][0]
            n, ic = (cid[:-1], cid[-1]) if cid[-1].isalpha() else (cid, " ")
            hl.append(ln[:22] + f"{int(n):4d}{ic}" + ln[27:])
    (out / "heavy.pdb").write_text("\n".join(hl) + "\nEND\n")
    rec_path.write_text(json.dumps(record, indent=2) + "\n")
    print("selected", best, ok[best])


if __name__ == "__main__":
    main()
