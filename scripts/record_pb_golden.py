#!/usr/bin/env python
"""录制 make_frame_solver 在 CPU fp64 下的输出 (2.0 计划 Task 1)。

用法:
  JAX_PLATFORMS=cpu python scripts/record_pb_golden.py tests/data/pb_golden_v01.json
  python scripts/record_pb_golden.py --s4 experiments/2026-12-01_jaxpbsa2_phase1/s4_before.json   # 183 GPU fp32
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import jax  # noqa: E402
import jaxpbsa  # noqa: E402


def s4_record():
    import numpy as np
    from jaxpbsa.openmm_io import load_canonical
    from jaxpbsa.pb import TripletSolver
    d = load_canonical(root=ROOT)
    import openmm.unit as u
    masses = np.array([d["system"].getParticleMass(i).value_in_unit(u.dalton)
                       for i in range(len(d["charge"]))])
    tri = TripletSolver(d["positions_A"], masses, d["radii"], d["receptor_idx"], d["ligand_idx"])
    out = tri(d["positions_A"], d["charge"])
    return {"backend": jax.default_backend(), "dtype": str(jaxpbsa.dtype()),
            **{k: float(out[k]) for k in ("delta_g_pb", "g_pb_complex", "g_pb_receptor", "g_pb_ligand")},
            "iters": [int(v) for v in np.asarray(out["iters"])], "converged": int(out["converged"])}


def main():
    if sys.argv[1] == "--s4":
        rec, path = s4_record(), sys.argv[2]
    else:
        jaxpbsa.set_precision(64)
        assert jax.default_backend() == "cpu", "golden 必须在 CPU 上录 (JAX_PLATFORMS=cpu)"
        from pb_golden_cases import run_all
        rec, path = run_all(), sys.argv[1]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    print(json.dumps(rec, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
