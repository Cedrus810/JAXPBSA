"""Rebuild manuscript Table 8 and check the quadratic interpolation against all five steps."""
from pathlib import Path
import json
from math import acos, degrees, isclose

out = Path(__file__).resolve().parent / 'out'
charges = json.loads((out / 'charge_opt.json').read_text())['systems']
params = json.loads((out / 'param_calib.json').read_text())['b1_sensitivity']
names = {'S4': 'S4', 'a6_contact': 'a6, replica 2 (contact)', 'a6_nocontact': 'a6, replica 1 (no contact)'}
assert len(charges) == len(params) == 3
for case, param in zip(charges, params):
    assert case['system'] == param['system']
    g = case['baseline']
    assert g['grad_valid'] and isclose(g['du_rf'], param['delta_g_pb_kcal_mol'])
    c, r, t = (g['grad_norm_' + key] for key in ('coul', 'rf', 'total'))
    # The slope along the negative projected unit Coulomb gradient is -k.
    k = (c*c + t*t - r*r)/(2*c)
    angle = degrees(acos(k/t))
    pb = next(x['pb_opt'] for x in case['sweep'] if x['mu'] == 25)
    assert pb['converged'] and pb['grad_valid']
    length = pb['dq_l2']
    points = []
    for x in case['sweep']:
        v = x['vac_opt']
        assert v['grad_valid'] and isclose(v['dq_l2'], c/x['mu'])
        points.append((v['dq_l2'], v['delta_dg_elec']))
    # Fit through the origin and the two shortest nonzero steps.
    (a, ya), (b, yb) = sorted(points)[:2]
    quad = (yb/b - ya/a)/(b-a)
    slope = ya/a - quad*a
    assert 0 < length < a and isclose(slope, -k, abs_tol=1e-4)
    def energy(s):
        return (slope + quad*s)*s
    assert all(isclose(energy(s), y, rel_tol=1e-6, abs_tol=1e-5) for s, y in points)
    p = param['param_sens']
    eps = p['dE_deps_in']['elasticity_kcal_mol'] - g['e_coul']
    w = p['dE_dswin']['elasticity_kcal_mol']
    values = f"{g['cos_grad_coul_rf']:.5f} | {100*t/c:.2f} | {angle:.1f} | {pb['dq_rms']:.4f} | {pb['delta_dg_elec']:+.2f} | {energy(length):+.2f} | {eps:+.2f} | {w:+.2f}"
    print('|', names[case['system']], '|', values.replace('-', '−'), '|')
