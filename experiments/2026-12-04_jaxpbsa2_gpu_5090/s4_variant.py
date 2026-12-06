"""S4 TripletSolver 单帧 (GPU fp32 前后对照, 2.0 收尾 A.2)。
用法: python s4_variant.py PKG_PARENT_DIR OUT_JSON [MG_COARSE]
  PKG_PARENT_DIR: 重构前快照 experiments/2026-12-01_jaxpbsa2_phase1/jaxpbsa_before 或仓库根;
  MG_COARSE: 只对新代码有效 ("dense" 默认 / "sweeps" 复现 2026-12-03 前的粗层)。
"""
import json
import os
import sys

pkg, out = os.path.abspath(sys.argv[1]), sys.argv[2]
coarse = sys.argv[3] if len(sys.argv) > 3 else None
sys.path.insert(0, pkg)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax  # noqa: E402
import numpy as np  # noqa: E402
import openmm.unit as u  # noqa: E402

import jaxpbsa  # noqa: E402
from jaxpbsa.openmm_io import load_canonical  # noqa: E402
from jaxpbsa.pb import PBParams, TripletSolver  # noqa: E402

assert os.path.dirname(os.path.dirname(jaxpbsa.__file__)) == pkg, jaxpbsa.__file__
d = load_canonical(root=ROOT)
masses = np.array([d["system"].getParticleMass(i).value_in_unit(u.dalton)
                   for i in range(len(d["charge"]))])
params = PBParams(mg_coarse=coarse) if coarse else None
tri = TripletSolver(d["positions_A"], masses, d["radii"], d["receptor_idx"], d["ligand_idx"], params)
o = tri(d["positions_A"], d["charge"])
rec = {"package": jaxpbsa.__file__, "backend": jax.default_backend(),
       "device": str(jax.devices()[0]), "dtype": str(jaxpbsa.dtype()), "mg_coarse": coarse,
       **{k: float(o[k]) for k in ("delta_g_pb", "g_pb_complex", "g_pb_receptor", "g_pb_ligand")},
       "iters": [int(v) for v in np.asarray(o["iters"])], "converged": int(o["converged"])}
with open(out, "w") as f:
    json.dump(rec, f, indent=1)
print(json.dumps(rec, indent=1))
