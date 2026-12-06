import jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import make_energy_force
from jaxpbsa.functional import LinearSalt, PBModel
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.forces import make_force_solver
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
c, q, r = jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([1.0]), jnp.asarray([2.0])
for tol in (1e-12, 1e-13):
    m = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15))
    e = make_energy_force(m, G, 2.0, SolveConfig(tol=tol, max_iter=20000))(c, q, r)
    p = PBParams(eps_in=2.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0, gauss_selfcorr=False, tol=tol, max_iter=20000)
    a = make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm="spl4", swin=0.3, boundary="zero", reference_boundary="zero")(c, q, r)
    print(tol, "env", float(e["energy_kcal_mol"]), int(e["status_solvent"]), int(e["status_ref"]), float(e["relres_solvent"]), float(e["relres_ref"]),
          "| adj", float(a["energy_kcal_mol"]), bool(a["converged"]), float(a["relres_solvent"]), float(a["relres_ref"]),
          "| dF", float(jnp.abs(e["force_kcal_mol_A"] - a["force_kcal_mol_A"]).max()), flush=True)
