"""CPU fp64: golden 9 例在 mg_coarse="dense" 下与录制值的差 (设计稿 §2.7 (1) 端到端口径)。
只在本进程里把 energy.solvent_config 包一层改 mg_coarse, 库代码不动。只报告, 不判定。"""
import json, os, sys
from dataclasses import replace
ROOT = "/home/ruigengji/JAXPBSA"; sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import jaxpbsa
jaxpbsa.set_precision(64)
import jaxpbsa.pb.energy as E
_orig = E.solvent_config
E.solvent_config = lambda st, p: replace(_orig(st, p), mg_coarse="dense")
from pb_golden_cases import run_all
ref = json.load(open(os.path.join(ROOT, "tests", "data", "pb_golden_v01.json")))
got = run_all()
rows = {}
for case, vals in ref.items():
    for k, v in vals.items():
        g = got[case][k]
        if isinstance(v, list):
            import numpy as np
            a, b = np.asarray(g, float), np.asarray(v, float)
            rows[f"{case}.{k}"] = {"max_rel": float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))}
        elif isinstance(v, (int, float, bool)):
            rows[f"{case}.{k}"] = {"ref": v, "dense": g if isinstance(g, (int, float, bool)) else float(g)}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_dense.json")
json.dump(rows, open(out, "w"), indent=1)
for k, v in rows.items():
    print(k, v)
