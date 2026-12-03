"""用指定的 jaxpbsa 包目录录 S4 TripletSolver 结果 (2.0 计划 Task 1 Step 4 / Task 7 Step 1)。

用法: python run_s4_snapshot.py PKG_PARENT_DIR OUT_JSON
  PKG_PARENT_DIR: 含 jaxpbsa/ 的目录 —— 重构前用 jaxpbsa_before/, 重构后用仓库根。
sys.path[0] 显式插入, 不依赖 PYTHONPATH 与当前目录的先后。
"""
import json
import os
import sys

pkg, out = os.path.abspath(sys.argv[1]), sys.argv[2]
sys.path.insert(0, pkg)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax  # noqa: E402
import numpy as np  # noqa: E402
import openmm.unit as u  # noqa: E402

import jaxpbsa  # noqa: E402
from jaxpbsa.openmm_io import load_canonical  # noqa: E402
from jaxpbsa.pb import TripletSolver  # noqa: E402

assert os.path.dirname(os.path.dirname(jaxpbsa.__file__)) == pkg, jaxpbsa.__file__
d = load_canonical(root=ROOT)
masses = np.array([d["system"].getParticleMass(i).value_in_unit(u.dalton)
                   for i in range(len(d["charge"]))])
tri = TripletSolver(d["positions_A"], masses, d["radii"], d["receptor_idx"], d["ligand_idx"])
o = tri(d["positions_A"], d["charge"])
rec = {"package": jaxpbsa.__file__, "backend": jax.default_backend(), "dtype": str(jaxpbsa.dtype()),
       **{k: float(o[k]) for k in ("delta_g_pb", "g_pb_complex", "g_pb_receptor", "g_pb_ligand")},
       "iters": [int(v) for v in np.asarray(o["iters"])], "converged": int(o["converged"])}
with open(out, "w") as f:
    json.dump(rec, f, indent=1)
print(json.dumps(rec, indent=1))
