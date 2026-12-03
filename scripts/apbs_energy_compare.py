#!/usr/bin/env python
"""Task 3.8 APBS comparison: solvation energy, atom potentials and components."""
import json
import os
import re
import subprocess

import numpy as np

from apbs_compare import APBS, OUT, case_atoms
from jaxpbsa.apbs.constants import apbs_kT_to_kJmol
from jaxpbsa.apbs.run import run_input
from jaxpbsa.formats.pqr import write_pqr


def block(name, n, h, center, sdie):
    return f"""elec name {name}
    mg-manual
    dime {n} {n} {n}
    grid {h} {h} {h}
    gcent {center[0]:.12g} {center[1]:.12g} {center[2]:.12g}
    mol 1
    lpbe
    bcfl zero
    pdie 1.0
    sdie {sdie}
    chgm spl0
    srfm mol
    srad 1.4
    sdens 10.0
    swin 0.3
    temp 298.15
    calcenergy comps
    etol 1e-10
    calcforce no
    write pot dx {name}_pot
    write atompot flat {name}_atom
end
"""


def numbers(pattern, text):
    return [float(x) for x in re.findall(pattern, text)]


def read_atompot(path):
    with open(path) as f:
        return np.array([float(line) for line in f if not line.startswith("#")])


def compare(case):
    coords, q, radii, n, h = case_atoms(case)
    wd = os.path.join(OUT, f"{case}_energy")
    os.makedirs(wd, exist_ok=True)
    jdir = os.path.join(wd, "jax")
    os.makedirs(jdir, exist_ok=True)
    write_pqr(os.path.join(wd, "mol.pqr"), coords, q, radii)
    center = 0.5 * (coords.min(0) + coords.max(0))
    text = ("read\n    mol pqr mol.pqr\nend\n"
            + block("solv", n, h, center, 78.54)
            + block("ref", n, h, center, 1.0)
            + "print elecEnergy solv - ref end\nquit\n")
    with open(os.path.join(wd, "apbs.in"), "w") as f:
        f.write(text)
    proc = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    log = proc.stdout + "\n--- stderr ---\n" + proc.stderr
    with open(os.path.join(wd, "apbs.log"), "w") as f:
        f.write(log)
    if proc.returncode:
        raise RuntimeError(f"APBS failed for {case}: {proc.returncode}")
    results = run_input(os.path.join(wd, "apbs.in"), out_dir=jdir, precision=64,
                        tol=1e-11, max_iter=50000, constants="apbs")
    conversion = apbs_kT_to_kJmol()
    total_a = numbers(r"Total electrostatic energy\s*=\s*([-+0-9.Ee]+)\s*kJ/mol", log)
    fixed_a = numbers(r"Fixed charge energy\s*=\s*([-+0-9.Ee]+)\s*kJ/mol", log)
    diel_a = numbers(r"Dielectric energy\s*=\s*([-+0-9.Ee]+)\s*kJ/mol", log)
    mobile_a = numbers(r"Mobile charge energy\s*=\s*([-+0-9.Ee]+)\s*kJ/mol", log)
    atom_a = numbers(r"Atom\s+\d+:\s*([-+0-9.Ee]+)\s*kJ/mol", log)
    glob_a = numbers(r"Global net ELEC energy\s*=\s*([-+0-9.Ee]+)\s*kJ/mol", log)[-1]
    if len(total_a) != 2 or len(atom_a) != 2 * len(q):
        raise RuntimeError(f"unexpected APBS log counts for {case}: {len(total_a)}, {len(atom_a)}")
    atom_a = np.asarray(atom_a).reshape(2, len(q)) / conversion
    per_case = []
    for i, name in enumerate(("solv", "ref")):
        r = results[i]
        atom_j = read_atompot(os.path.join(jdir, f"{name}_atom.txt"))
        atompot_a = read_atompot(os.path.join(wd, f"{name}_atom.txt"))
        comps_j = r["energy_components_kT"]
        comps_a = {"fixed": fixed_a[i] / conversion, "mobile": mobile_a[i] / conversion,
                   "dielectric": diel_a[i] / conversion}
        per_case.append({
            "name": name,
            "energy_kT": {"jax": r["energy_kT"], "apbs": total_a[i] / conversion,
                          "diff": r["energy_kT"] - total_a[i] / conversion},
            "components_kT": {"jax": comps_j, "apbs": comps_a,
                              "diff": {k: comps_j[k] - comps_a[k] for k in comps_j}},
            "atompot_max_abs": float(np.max(np.abs(atom_j - atompot_a))),
            "atompot_max_rel_to_peak": float(np.max(np.abs(atom_j - atompot_a))
                                             / max(np.max(np.abs(atompot_a)), 1e-30)),
            "atom_energy_kT_diff_max": float(np.max(np.abs(
                np.asarray(r["atom_energy_kT"]) - atom_a[i]))),
        })
    print_j = results[-1]["prints"][0]
    solvation = {"jax_kT": print_j["energy_kT"], "apbs_kT": glob_a / conversion,
                 "diff_kT": print_j["energy_kT"] - glob_a / conversion}
    solvation["pass"] = abs(solvation["diff_kT"]) <= max(1e-3, 1e-5 * abs(solvation["apbs_kT"]))
    report = {"case": case, "grid": [n, n, n], "h": h, "conversion_kJ_mol_per_kT": conversion,
              "cases": per_case, "solvation": solvation}
    with open(os.path.join(wd, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    if not solvation["pass"]:
        raise RuntimeError(f"{case}: solvation energy outside Task 3.8 tolerance")


if __name__ == "__main__":
    import sys
    for case in sys.argv[1:] or ["ion", "dipole", "s4lig"]:
        compare(case)
