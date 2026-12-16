"""1.4.0 wheel 隔离导入冒烟（CPU）：用法 python -I smoke/wheel_smoke.py <wheel_unpacked>。覆盖 USAGE §1 与 §13 的新接口。"""
import sys
sys.path.insert(0, sys.argv[1])
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
import jaxpbsa
assert jaxpbsa.__file__.startswith(sys.argv[1]), jaxpbsa.__file__
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig
print("version", jaxpbsa.__version__, "from", jaxpbsa.__file__)
cfg = SolveConfig(tol=1e-10, max_iter=2000, use_mg=True)
rng = np.random.default_rng(7)
C = np.concatenate([rng.uniform(-0.3, 0.3, (6, 3)), rng.uniform(-0.1, 0.1, (3, 3)) + [0.45, 0, 0]])
S = System.create(C, [0.5, -0.4, 0.3, -0.6, 0.2, -0.1, 0.4, -0.3, 0.25], rng.uniform(0.13, 0.19, 9))
eng = Engine(pb_model(1.0, salt_molar=0.15), Grid.around(C, 0.05, 0.6), 0.19, cfg)
o = eng.energy_and_forces(S); print("energy_and_forces", float(o["energy"]), bool(o["valid"]))
r = eng.energy_report(S); print("energy_report", float(r["energy"]), bool(r["valid"]))
b = eng.binding_energy(S, np.arange(6), np.arange(6, 9), grid_policy="shared_all"); print("binding delta_elec", float(b["delta_elec"]), bool(b["valid"]))
p = eng.pbsa(S); print("pbsa", float(p["energy"]), float(p["area_nm2"]))
print("capabilities", {k: v for k, v in eng.capabilities().items() if isinstance(v, bool)})
per = Engine(pb_model(1.0, 78.54, boundary="periodic"), Grid((0.0,) * 3, (24,) * 3, 0.05), 0.2, SolveConfig(tol=1e-10, max_iter=3000))
f = per.finite_size_report(System.create([[0.613, 0.607, 0.619]], [1.0], [0.2])); print("finite_size raw/corr", float(f["raw_energy"]), float(f["correction"]))
mods = sorted({m.__file__ for n, m in sys.modules.items() if n.startswith("jaxpbsa") and getattr(m, "__file__", None)})
print("modules", len(mods), "outside wheel", [x for x in mods if not x.startswith(sys.argv[1])])
