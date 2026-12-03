"""验收修复核对: 有盐 + calcenergy comps 时 mobile/fixed/dielectric 与 APBS 3.4.1 日志比较。"""
import os, re, subprocess, sys, json
import numpy as np
ROOT = "/home/ruigengji/JAXPBSA"; sys.path.insert(0, ROOT)
from jaxpbsa.apbs.run import run_input
from jaxpbsa.apbs.constants import apbs_kT_to_kJmol
from jaxpbsa.formats.pqr import write_pqr
APBS = "/home/ruigengji/software/APBS-3.4.1.Linux/bin/apbs"
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"ion": (np.array([[0.13, 0.07, 0.21]]), [1.0], [2.0]),
         "dipole": (np.array([[-1.2, 0.07, 0.21], [1.2, 0.07, 0.21]]), [0.5, -0.5], [1.6, 1.6])}
TPL = """read
    mol pqr mol.pqr
end
elec name solv
    mg-manual
    dime 65 65 65
    grid 0.5 0.5 0.5
    gcent {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}
    mol 1
    lpbe
    ion charge 1 conc 0.15 radius 2.0
    ion charge -1 conc 0.15 radius 2.0
    bcfl sdh
    pdie 1.0
    sdie 78.54
    chgm spl0
    srfm mol
    srad 1.4
    sdens 10.0
    swin 0.3
    temp 298.15
    etol 1e-10
    calcenergy comps
    calcforce no
end
quit
"""
out = {}
for name, (c, q, r) in CASES.items():
    wd = os.path.join(HERE, name); os.makedirs(wd, exist_ok=True)
    write_pqr(os.path.join(wd, "mol.pqr"), c, q, r)
    open(os.path.join(wd, "apbs.in"), "w").write(TPL.format(c=0.5 * (c.min(0) + c.max(0))))
    p = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    open(os.path.join(wd, "apbs.log"), "w").write(p.stdout)
    conv = apbs_kT_to_kJmol()
    grab = lambda key: float(re.search(key + r"\s*=\s*([-+0-9.Ee]+)\s*kJ/mol", p.stdout).group(1)) / conv
    apbs = {"total": grab("Total electrostatic energy"), "fixed": grab("Fixed charge energy"),
            "mobile": grab("Mobile charge energy"), "dielectric": grab("Dielectric energy")}
    jd = os.path.join(wd, "jax"); os.makedirs(jd, exist_ok=True)
    res = run_input(os.path.join(wd, "apbs.in"), out_dir=jd, constants="apbs", tol=1e-11)[0]
    jax = dict(res["energy_components_kT"]); jax["total"] = res["energy_kT"]
    out[name] = {k: {"jax": jax[k], "apbs": apbs[k], "diff": jax[k] - apbs[k]} for k in apbs}
json.dump(out, open(os.path.join(HERE, "report.json"), "w"), indent=1)
for name, d in out.items():
    print(name, {k: f"jax={v['jax']:.6g} apbs={v['apbs']:.6g} diff={v['diff']:.2e}" for k, v in d.items()})
