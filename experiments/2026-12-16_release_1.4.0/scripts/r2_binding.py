"""R2b：Engine.binding_energy(grid_policy="shared_cr") 对 Table 8 网格对照（12-16 table8_grid.py 的 ev()）。
每体系 orig、shift_a 两种放置，q0 与 q0+δq_PB（dq_<体系>.npy）。ΔE_PB = ΔG_elec(q0+δq) − ΔG_elec(q0)，kJ/mol。"""
import json, sys, time
from pathlib import Path
import numpy as np
T8 = Path("/home/ruigengji/JAXPBSA/experiments/2026-12-16_table8_grid")
sys.path.insert(0, str(T8.parent / "2026-12-13_inverse_design"))
import run_bd as R  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jaxpbsa.engine import Engine, Grid, System  # noqa: E402
from jaxpbsa.pb.grid import make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402
out = Path(sys.argv[1])
ref = {}
for f in ("table8_grid_full.json", "table8_grid_a6c.json", "table8_grid_a6n.json"):
    for s in json.loads((T8 / f).read_text())["systems"]:
        if s:
            ref.setdefault(s["system"], {}).update(s["variants"])
loaders = {"S4": R.load_s4, "a6_contact": lambda: R.load_a6("rep02", "a6_contact"),
           "a6_nocontact": lambda: R.load_a6("rep01", "a6_nocontact")}
res = {"rows": []}
for name, ld in loaders.items():
    sd = ld()
    pos, q, rad, ri, li = sd["coords"], sd["charges"].copy(), sd["radii"], sd["rec_idx"], sd["lig_idx"]
    dq_pb = np.load(T8 / f"dq_{name}.npy")[0]
    nm = lambda g: Grid(tuple(x / 10 for x in g.origin), g.shape, g.h / 10)  # noqa: E731
    gc, gl = nm(make_grid(pos[None], 0.5, padding=20.0)), nm(make_grid(pos[li][None], 0.5, padding=20.0))
    eng = Engine(R.MODEL, gc, float(rad.max()) / 10, SolveConfig(tol=1e-8, max_iter=20000, use_mg=True))
    for var, sh in (("orig", 0.0), ("shift_a", 0.25)):
        t0 = time.time()
        e = []
        for qq in (q, None):
            qf = q.copy()
            if qq is None:
                qf[li] = q[li] + dq_pb
            s = System.create((pos + sh) / 10, qf, rad / 10)
            o = eng.binding_energy(s, ri, li, grid_policy="shared_cr", ligand_grid=gl)
            e.append((float(o["delta_elec"]), bool(o["valid"])))
        de = (e[1][0] - e[0][0]) / 4.184
        r0 = ref[name][var]["dE_pb"]
        row = {"system": name, "variant": var, "dE_pb_engine_kcal": de, "dE_pb_table8grid_kcal": r0,
               "rel_diff": abs(de - r0) / abs(r0), "valid": e[0][1] and e[1][1], "seconds": time.time() - t0}
        print(row, flush=True)
        res["rows"].append(row)
        out.write_text(json.dumps(res, indent=1) + "\n")
