import numpy as np, jax.numpy as jnp
import jaxpbsa
from jaxpbsa.pb import PBParams, make_grid
from jaxpbsa.pb.batch import solve_potential_batch, plan_batches
from jaxpbsa.pb.standalone import solve_potential
P = PBParams(eps_in=1.0, eps_out=78.54, ionic_strength_M=0.0, swin=0.0, tol=1e-10, max_iter=5000)
def case(s=0.0):
    c = np.array([[0.21, -0.13, 0.05], [1.9, 0.4, -0.3]]) + s
    return c, np.array([0.7, -0.4]), np.array([1.8, 1.6])
cs = [case(), case([0.13, 0.17, -0.11]), case([-0.07, 0.19, 0.05])]
g = plan_batches([c for c,_,_ in cs], 0.5, 8.0)
print("groups", len(g), [x.grid.shape for x in g], g[0].origins)
out = solve_potential_batch([c for c,_,_ in cs], [q for _,q,_ in cs], [r for _,_,r in cs], 0.5, P, padding=8.0, boundary="dh_netcharge")
for i,(c,q,r) in enumerate(cs):
    grid = make_grid(c, 0.5, padding=8.0)
    s = solve_potential(jnp.asarray(c), jnp.asarray(q), jnp.asarray(r), grid, P, boundary="dh_netcharge")
    u, v = out[i]["u"], np.asarray(s["u"])
    print(i, grid.origin, grid.center, "maxrel", np.max(np.abs(u-v))/np.max(np.abs(v)), "shell x0 diff", np.max(np.abs(u[0]-v[0])), "iters", out[i]["iters"], int(s["iters"]))
