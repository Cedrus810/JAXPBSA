"""从解包的 wheel 导入（python -I，不用仓库源码），跑 USAGE §1 最小例子。"""
import sys
sys.path.insert(0, sys.argv[1])
import jax
import numpy as np
import jaxpbsa
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig
assert jaxpbsa.__file__.startswith(sys.argv[1]), jaxpbsa.__file__
system = System.create(positions=np.array([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]]), charges=[1.0, -0.6], radii=[0.18, 0.16])
grid = Grid(origin_nm=(-0.8, -0.8, -0.8), shape=(33, 33, 33), spacing_nm=0.05)
engine = Engine(pb_model(eps_in=2.0, eps_out=78.54, salt_molar=0.15, boundary="sdh"), grid, max_radius_nm=0.18,
                solver=SolveConfig(tol=1e-8, max_iter=20000))
out = engine.energy_and_forces(system)
hv = engine.hvp(system, np.ones((2, 3)))
print("version", jaxpbsa.__version__, "from", jaxpbsa.__file__)
print("energy_kJ_mol", float(out["energy"]), "status", [int(s) for s in out["status"]], "grad_valid", bool(out["grad_valid"]))
print("forces", np.asarray(out["forces"]).round(6).tolist())
print("hvp_norm", float(np.linalg.norm(np.asarray(hv))))
