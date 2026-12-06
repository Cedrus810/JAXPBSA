"""3.0 lower().fields 与 2.0 make_force_solver(return_fields=True) 的构图差异定位。"""
import jax
import jax.numpy as jnp
import numpy as np

from jaxpbsa.functional import LinearSalt, PBModel, lower
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.forces import make_force_solver
from jaxpbsa.pb.grid import GridSpec

G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
c = jnp.asarray([[0.13, 0.07, 0.21]]); q = jnp.asarray([1.0]); r = jnp.asarray([2.0])
m = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15))
L = lower(m, G, 2.0)
f_eager = L.fields(c, q, r)
f_jit = jax.jit(L.fields)(c, q, r)
p = PBParams(eps_in=2.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0,
             gauss_selfcorr=False, tol=1e-6, max_iter=20000)
o = make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm="spl4", swin=0.3, boundary="zero",
                      reference_boundary="zero", return_fields=True)(c, q, r)
print("dtypes 3.0", f_eager.eps_x.dtype, "2.0", o["eps_x"].dtype, flush=True)
for name, f in (("eager", f_eager), ("jit", f_jit)):
    for k in ("eps_x", "kbar2"):
        d = np.asarray(o[k], np.float64) - np.asarray(getattr(f, k), np.float64)
        i = np.unravel_index(np.abs(d).argmax(), d.shape)
        print(name, k, "maxabs", float(np.abs(d).max()), "at", i, "rel", float(d[i] / np.asarray(getattr(f, k))[i]),
              "n_diff", int((d != 0).sum()), flush=True)
d = np.asarray(f_jit.eps_x) - np.asarray(f_eager.eps_x)
print("jit vs eager eps_x maxabs", float(np.abs(d).max()), flush=True)
