"""M05 解析算例定义（probe_m05.py 与 probe_m05_fine.py 共用）。"""
import math
from jaxpbsa.constants import COULOMB_K, debye_kappa2
from jaxpbsa.functional import LinearSalt
EO, A, LH = 78.54, 2.0, 6.0
def kirkwood(ei, eo, a, s, nmax=80):
    return 0.5 * COULOMB_K * sum((n + 1) * (ei - eo) / (ei * (n * ei + (n + 1) * eo)) * s ** (2 * n) / a ** (2 * n + 1) for n in range(nmax))
k = math.sqrt(debye_kappa2(0.15, EO))
CASES = {
    "born": dict(c=[[0., 0., 0.]], q=[1.0], r=[A], el=None, irad=2.0, ref=kirkwood(1.0, EO, A, 0.0)),
    "kirkwood_s1": dict(c=[[1., 0., 0.], [0., 0., 0.], [-1., 0., 0.]], q=[1.0, 0.0, 0.0], r=[0.5, A, 0.5], el=None, irad=2.0,
                        ref=kirkwood(1.0, EO, A, 1.0)),
    "debye_huckel": dict(c=[[0., 0., 0.]], q=[1.0], r=[A], el=LinearSalt(0.15), irad=0.0,
                         ref=0.5 * COULOMB_K * (1 / (EO * A * (1 + k * A)) - 1 / A)),
}
