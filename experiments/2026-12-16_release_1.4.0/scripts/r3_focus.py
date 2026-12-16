"""R3：Engine.focus 对 12-08 P1（S4，h_c 0.5、h_f 0.25 Å，细盒 40×24×30 Å，8 相位，tol 1e-10）的 dE 与斜率。"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ruigengji/JAXPBSA")
sys.path.insert(0, str(ROOT / "experiments/2026-12-06_paper_s4"))
import jax, jax.numpy as jnp  # noqa: E402
jax.config.update("jax_enable_x64", True)
import s4_paper as S  # noqa: E402
from jaxpbsa.engine import Engine, Grid, System  # noqa: E402
from jaxpbsa.functional.model import LinearSalt, PBModel  # noqa: E402
from jaxpbsa.openmm_io import load_canonical  # noqa: E402
from jaxpbsa.pb.grid import make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402
out = Path(sys.argv[1])
ref = json.loads((ROOT / "experiments/2026-12-08_focus_p1/p1_yayoi30/hf0.25.json").read_text())
pos, q, rad, d = S.frame("complex")
lig = np.asarray(load_canonical(root=str(ROOT))["ligand_idx"])
lc = 0.5 * (pos[lig].min(0) + pos[lig].max(0))
hf, fbox = 0.25, (40.0, 24.0, 30.0)
n = [int(round(L / hf)) + 1 for L in fbox]
fine = Grid(tuple(float(lc[i] - 0.5 * (n[i] - 1) * hf) / 10 for i in range(3)), tuple(n), hf / 10)
gc = make_grid(pos[None], 0.5, padding=20.0)
model = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")
eng = Engine(model, Grid(tuple(x / 10 for x in gc.origin), gc.shape, gc.h / 10), float(rad.max()) / 10,
             SolveConfig(tol=1e-10, max_iter=20000, use_mg=True))
cut = (float(rad.max()) + 2.0 + 0.3 + 2 * hf + 0.625) / 10          # 同 s4_focus.py：cutoff + shift_max
res = {"rows": []}
for row_ref in ref["rows"]:
    t0 = time.time()
    sft = np.asarray(row_ref["shift_A"])
    o = eng.focus(System.create((pos + sft) / 10, q, rad / 10), fine, cutoff_nm=cut)
    slope = float(-jnp.sum(o["forces"] * jnp.asarray(d)) / 10)        # kJ/mol/Å（d 为 Å 坐标方向）
    row = {"phase": row_ref["phase"], "dE_engine": float(o["energy"]), "dE_p1": row_ref["dE_kJ"],
           "rel_dE": abs(float(o["energy"]) - row_ref["dE_kJ"]) / abs(row_ref["dE_kJ"]),
           "slope_engine": slope, "slope_p1": row_ref["slope"], "rel_slope": abs(slope - row_ref["slope"]) / abs(row_ref["slope"]),
           "valid": bool(o["valid"]), "n_inside": int(o["n_inside"]), "seconds": time.time() - t0}
    print(row, flush=True)
    res["rows"].append(row)
    out.write_text(json.dumps(res, indent=1) + "\n")
