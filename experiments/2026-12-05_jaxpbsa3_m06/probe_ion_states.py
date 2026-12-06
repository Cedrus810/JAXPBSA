import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.functional import LinearSalt, PBModel, lower
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.forces import make_force_solver
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.observables import state_energy_bspline_kT
from jaxpbsa.pb.single_state import SolveConfig
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
cfg = SolveConfig(tol=1e-13, max_iter=20000)
c, q, r = jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([1.0]), jnp.asarray([2.0])
m = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15))
p = PBParams(eps_in=2.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0, gauss_selfcorr=False, tol=1e-13, max_iter=20000)
o = make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm="spl4", swin=0.3, boundary="zero", reference_boundary="zero", return_fields=True)(c, q, r)
for tag, L, u2 in (("solv", lower(m, G, 2.0), o["u_solvent"]), ("ref", lower(m.reference("zero"), G, 2.0), o["u_ref"])):
    f = jax.jit(L.fields)(c, q, r); u3 = L.solve(f, cfg).u
    e3, e2 = float(state_energy_bspline_kT(u3, c, q, G, 4)), float(state_energy_bspline_kT(u2, c, q, G, 4))
    res2 = L.residual(u2, f); rel2 = float(jnp.linalg.norm(res2) / jnp.linalg.norm(f.b * L.mask))
    print(tag, "E3", e3, "E2", e2, "dE", e3 - e2, "max|u3-u2|", float(jnp.abs(u3 - u2).max()), "u2 relres on 3.0 problem", rel2,
          "u2 dtype", u2.dtype, "max|u2 shell|", float(jnp.abs(jnp.where(L.mask, 0, u2)).max()), flush=True)
from jaxpbsa.constants import KT_TO_KCAL
from jaxpbsa.pb.charges import interpolate_bspline
e_eager = (float(state_energy_bspline_kT(o["u_solvent"], c, q, G, 4)) - float(state_energy_bspline_kT(o["u_ref"], c, q, G, 4))) * KT_TO_KCAL
print("2.0 reported", float(o["energy_kcal_mol"]), "recomputed eager from its own u", e_eager, flush=True)
jit_pt = jax.jit(lambda u: interpolate_bspline(u, c, G, 4))
print("interp eager", float(interpolate_bspline(o["u_ref"], c, G, 4)[0]), "jit", float(jit_pt(o["u_ref"])[0]), flush=True)
