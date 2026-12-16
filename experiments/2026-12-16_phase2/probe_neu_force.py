import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig
CFG = SolveConfig(tol=1e-12, max_iter=5000)
ION = System.create(np.array([[0.813, 0.813, 0.813]]), np.array([1.0]), np.array([0.2]))
DIP = System.create(np.array([[0.6, 0.8, 0.8], [1.0, 0.81, 0.79]]), np.array([1.0, -1.0]), np.array([0.2, 0.18]))
d = np.random.default_rng(4).normal(size=(1, 3)); d /= np.linalg.norm(d)
d2 = np.random.default_rng(4).normal(size=(2, 3)); d2 /= np.linalg.norm(d2)
for name, bc, g, bg, salt, S, dd in (("neu uni q", "neumann", (17,), "uniform", 0.0, ION, d), ("per uni q", "periodic", (16,), "uniform", 0.0, ION, d),
                                     ("neu dip", "neumann", (17,), "none", 0.0, DIP, d2), ("neu uni q salt", "neumann", (17,), "uniform", 0.15, ION, d)):
    eng = Engine(pb_model(2.0, salt_molar=salt, boundary=bc, background=bg), Grid((0.0,)*3, g * 3, 0.1), 0.2, CFG)
    o = eng.energy_and_forces(S)
    an = float(-jnp.sum(o["forces"] * dd))
    gi = jax.grad(lambda p: eng.energy(S.replace(positions=p)))(S.positions)
    an_imp = float(jnp.sum(gi * dd))
    errs = []
    for st in (1e-3, 1e-4, 1e-5):
        ep = float(eng.energy(S.replace(positions=S.positions + st * dd))); em = float(eng.energy(S.replace(positions=S.positions - st * dd)))
        errs.append(abs((ep - em) / (2 * st) - an) / abs(an))
    print(name, "status", [int(x) for x in o["status"]], "env vs fd", [f"{e:.1e}" for e in errs], "env vs implicit", f"{abs(an-an_imp)/abs(an):.1e}", flush=True)
