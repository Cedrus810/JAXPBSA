"""APBS APOLAR：SASA、SAV、WCA 色散与非极性能 (2.0 Phase 4.4, 计划
docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-apolar.md)。

照快照 src/routines.c initAPOL/energyAPOL (5043-5340)、src/generic/vacc.c Vacc_SASA/atomSurf
(735-965)、Vacc_totalSAV (1546-1640)、Vacc_wcaEnergyAtom (1650-1795)、vclist.c 自动区域
(95-160)。可及性判据 ivdwAcc: 任一原子 (center − apos)² < (R + r)² 即不可及 (SASA 点不含
自身原子)。主机端 numpy fp64; 采样坐标按 C 的浮点累加生成。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .surface_mol import ref_sphere

VSMALL = 1e-9
VCLIST_INFLATE = 1.42          # vclist.c:128
VACC_WCA_CUTOFF = 14.0         # vacc.c


def clist_domain(coords, radii, max_radius):
    """Vclist CLIST_AUTO_DOMAIN: 原子中心包围盒 ± 1.42·(r_max + max_radius)。"""
    c = np.asarray(coords, float)
    r_max = max(-1.0, float(np.max(radii)))
    pad = VCLIST_INFLATE * (r_max + max_radius)
    return c.min(0) - pad, c.max(0) + pad


def apolar_ref_npts(radii, srad, dpos, sdens) -> int:
    """vacc.c Vacc_storeParms: ceil(4π (r_max + sradPad)² sdens), sradPad = srad + 2 dpos。"""
    maxrad = float(np.max(radii)) + (srad + 2.0 * dpos)
    return int(math.ceil(4.0 * math.pi * maxrad * maxrad * sdens))


def atom_sasa(coords, radii, srad, ref: np.ndarray) -> np.ndarray:
    """Vacc_atomSurf: 每原子 SAS 点 (R+srad)·ref + pos, 被其他原子挡住 (d² < (R_j+srad)²) 不计;
    面积 4π(R+srad)²·n_acc/n_ref; R < VSMALL 为 0。"""
    c = np.asarray(coords, float)
    r = np.asarray(radii, float)
    tree = cKDTree(c)
    reach = float(r.max()) + srad
    out = np.zeros(len(r))
    nref = ref.shape[0]
    for i in range(len(r)):
        if r[i] < VSMALL:
            continue
        rad = r[i] + srad
        pts = np.stack([rad * ref[:, d] + c[i, d] for d in range(3)], axis=1)
        ok = np.ones(nref, bool)
        for j in tree.query_ball_point(c[i], rad + reach + 1e-6):
            if j == i:
                continue
            d2 = ((pts[:, 0] - c[j, 0]) ** 2 + (pts[:, 1] - c[j, 1]) ** 2) + (pts[:, 2] - c[j, 2]) ** 2
            rr = r[j] + srad
            ok &= ~(d2 < rr * rr)
        out[i] = 4.0 * math.pi * rad * rad * float(np.count_nonzero(ok)) / float(nref)
    return out


def _axis_points(lo, hi, step):
    """C 循环 for (x = lo; x <= hi; x = x + step) 的取值与端点权重 (|x − 端| < VSMALL 取 ½)。"""
    xs = []
    x = lo
    while x <= hi:
        xs.append(x)
        x = x + step
    xs = np.asarray(xs, float)
    w = np.where((np.abs(xs - lo) < VSMALL) | (np.abs(xs - hi) < VSMALL), 0.5, 1.0)
    return xs, w


def ivdw_lattice(xs, ys, zs, coords, radii, radius) -> np.ndarray:
    """直积网格上的 ivdwAcc (1 可及 / 0 不可及)。逐原子只看其包围范围内的切片。"""
    chi = np.ones((len(xs), len(ys), len(zs)))
    for apos, R in zip(np.asarray(coords, float), np.asarray(radii, float)):
        rr = R + radius
        sl = []
        for ax, p in zip((xs, ys, zs), apos):
            a = np.searchsorted(ax, p - rr - 1e-9, side="left")
            b = np.searchsorted(ax, p + rr + 1e-9, side="right")
            sl.append(slice(a, b))
        if any(s.start >= s.stop for s in sl):
            continue
        dx = (xs[sl[0]] - apos[0]) ** 2
        dy = (ys[sl[1]] - apos[1]) ** 2
        dz = (zs[sl[2]] - apos[2]) ** 2
        d2 = (dx[:, None, None] + dy[None, :, None]) + dz[None, None, :]
        chi[tuple(sl)][d2 < rr * rr] = 0.0
    return chi


def total_sav(coords, radii, srad, grid, max_radius) -> float:
    """Vacc_totalSAV: Vclist 包围盒上按 grid 取点, 端点权重 ½, Σ w(1 − ivdwAcc)·hx·hy·hz。"""
    lo, hi = clist_domain(coords, radii, max_radius)
    axes = [_axis_points(lo[d], hi[d], grid[d]) for d in range(3)]
    chi = ivdw_lattice(axes[0][0], axes[1][0], axes[2][0], coords, radii, srad)
    w = axes[0][1][:, None, None] * axes[1][1][None, :, None] * axes[2][1][None, None, :]
    return float(np.sum(w * (1.0 - chi))) * (grid[0] * grid[1] * grid[2])


def wca_energy_atoms(coords, radii, epsilons, srad, bconc, grid, wat_sigma, wat_eps) -> np.ndarray:
    """Vacc_wcaEnergyAtom (kJ/mol): 每原子在 [int(pos−14), int(pos+14)] (C 的 int 截断) 上积分。"""
    c = np.asarray(coords, float)
    r = np.asarray(radii, float)
    e = np.asarray(epsilons, float)
    cut2 = VACC_WCA_CUTOFF * VACC_WCA_CUTOFF
    pad = int(VACC_WCA_CUTOFF)
    out = np.zeros(len(r))
    for i in range(len(r)):
        pos = c[i]
        sigma = r[i] + wat_sigma
        eps = math.sqrt(e[i] * wat_eps)
        s6 = sigma ** 6
        s12 = sigma ** 12
        ax = [_axis_points(float(int(pos[d] - pad)), float(int(pos[d] + pad)), grid[d])
              for d in range(3)]
        xs, ys, zs = (a[0] for a in ax)
        x2 = (xs - pos[0]) ** 2
        y2 = (ys - pos[1]) ** 2
        z2 = (zs - pos[2]) ** 2
        xy = x2[:, None] + y2[None, :]
        rr2 = xy[:, :, None] + z2[None, None, :]
        keep = (xy[:, :, None] <= cut2) & (rr2 <= cut2)
        chi = ivdw_lattice(xs, ys, zs, c, r, srad)
        rad = np.sqrt(rr2)
        with np.errstate(divide="ignore", invalid="ignore"):
            lj = chi * bconc * eps * (-2.0 * s6 / rad ** 6 + s12 / rad ** 12)
        eni = np.where(rad >= sigma, lj, -1.0 * eps * chi * bconc)
        eni = np.where(keep & (np.abs(chi) > VSMALL), eni, 0.0)
        w = ax[0][1][:, None, None] * ax[1][1][None, :, None] * ax[2][1][None, None, :]
        out[i] = float(np.sum(eni * w)) * (grid[0] * grid[1] * grid[2])
    return out


def apolar_energy(a, coords, radii, epsilons=None, wat=None) -> dict:
    """initAPOL + energyAPOL: γ·SASA + p·SAV + WCA (kJ/mol); |γ|, |p|, |bconc| ≤ VSMALL 的项记 0。"""
    c = np.asarray(coords, float)
    r = np.asarray(radii, float)
    sradpad = a.srad + 2.0 * a.dpos
    if abs(a.gamma) > VSMALL:
        sasa_i = atom_sasa(c, r, a.srad, ref_sphere(apolar_ref_npts(r, a.srad, a.dpos, a.sdens)))
    else:
        sasa_i = np.zeros(len(r))
    sav = total_sav(c, r, a.srad, a.grid, sradpad) if abs(a.press) > VSMALL else 0.0
    if abs(a.bconc) > VSMALL:
        if epsilons is None or wat is None:
            raise ValueError("bconc ≠ 0 需要原子 ε 与 WAT OW 参数 (read parm)")
        wca_i = wca_energy_atoms(c, r, epsilons, a.srad, a.bconc, a.grid, wat[0], wat[1])
    else:
        wca_i = np.zeros(len(r))
    sasa = float(sum(sasa_i))
    wca = float(sum(wca_i))
    total = (a.gamma * sasa) + (a.press * sav) + wca
    return {"sasa_atom_A2": sasa_i.tolist(), "sasa_A2": sasa, "sav_A3": sav,
            "wca_atom_kJ_mol": wca_i.tolist(), "wca_kJ_mol": wca,
            "gamma_sasa_kJ_mol": a.gamma * sasa, "press_sav_kJ_mol": a.press * sav,
            "energy_kJ_mol": total}


# ---- E3：APOLAR 力 (routines.c forceAPOL 5343-; vacc.c Vacc_atomdSASA 1363、Vacc_atomdSAV 1243、
# Vacc_wcaForceAtom 1831) ----

def _one_atom_sasa(i, c, r, srad, ref, pos_i):
    """Vacc_atomSASAPos(mode 0): 只重算原子 i 的面 (位置 pos_i), 其他原子不动。"""
    cc = c.copy()
    cc[i] = pos_i
    rad = r[i] + srad
    if r[i] < VSMALL:
        return 0.0
    pts = np.stack([rad * ref[:, d] + cc[i, d] for d in range(3)], axis=1)
    ok = np.ones(ref.shape[0], bool)
    for j in range(len(r)):
        if j == i:
            continue
        d2 = ((pts[:, 0] - cc[j, 0]) ** 2 + (pts[:, 1] - cc[j, 1]) ** 2) + (pts[:, 2] - cc[j, 2]) ** 2
        rr = r[j] + srad
        ok &= ~(d2 < rr * rr)
    return 4.0 * math.pi * rad * rad * float(np.count_nonzero(ok)) / float(ref.shape[0])


def atom_dsasa(c, r, srad, ref, dpos) -> np.ndarray:
    """Vacc_atomdSASA: 原子 i **自身** SASA 对其坐标的中心差分 (步长 dpos); 邻居 SASA 的变化不计。"""
    out = np.zeros((len(r), 3))
    for i in range(len(r)):
        for d in range(3):
            pb, pt = c[i].copy(), c[i].copy()
            pb[d] = c[i, d] - dpos
            pt[d] = c[i, d] + dpos
            out[i, d] = (_one_atom_sasa(i, c, r, srad, ref, pt)
                         - _one_atom_sasa(i, c, r, srad, ref, pb)) / (2.0 * dpos)
    return out


def atom_dsav(c, r, srad, ref) -> np.ndarray:
    """Vacc_atomdSAV (解析式, 不是差分): area/(R+srad)·Σ_{可及点} (vec − pos), area = 4π(R+srad)²/n_ref。"""
    out = np.zeros((len(r), 3))
    for i in range(len(r)):
        if r[i] == 0.0:
            continue
        rad = r[i] + srad
        area = 4.0 * math.pi * rad * rad / float(ref.shape[0])
        vec = np.stack([rad * ref[:, d] + c[i, d] for d in range(3)], axis=1)
        ok = np.ones(ref.shape[0], bool)
        for j in range(len(r)):
            if j == i:
                continue
            d2 = ((vec[:, 0] - c[j, 0]) ** 2 + (vec[:, 1] - c[j, 1]) ** 2) + (vec[:, 2] - c[j, 2]) ** 2
            rr = r[j] + srad
            ok &= ~(d2 < rr * rr)
        acc = np.zeros(3)
        for p in vec[ok]:   # C: dx = dx + vec[0] - tPos[0], 逐点按序累加
            acc = (acc + p) - c[i]
        if rad != 0:
            out[i] = acc * area / rad
    return out


def wca_force_atoms(c, r, epsilons, srad, bconc, grid, wat_sigma, wat_eps) -> np.ndarray:
    """Vacc_wcaForceAtom: Σ w·fpt·hx·hy·hz, fo = 12·chi·ρ·ε(σ⁶/r⁷ − σ¹²/r¹³), fpt = −(pos − x)·fo/r,
    只在 σ ≤ r ≤ 14 计 (r < σ 为 0)。积分窗口同能量 (int 截断)。"""
    e = np.asarray(epsilons, float)
    cut2 = VACC_WCA_CUTOFF * VACC_WCA_CUTOFF
    pad = int(VACC_WCA_CUTOFF)
    out = np.zeros((len(r), 3))
    for i in range(len(r)):
        pos = c[i]
        sigma = r[i] + wat_sigma
        eps = math.sqrt(e[i] * wat_eps)
        s6, s12 = sigma ** 6, sigma ** 12
        ax = [_axis_points(float(int(pos[d] - pad)), float(int(pos[d] + pad)), grid[d])
              for d in range(3)]
        xs, ys, zs = (a[0] for a in ax)
        x2 = (xs - pos[0]) ** 2
        y2 = (ys - pos[1]) ** 2
        z2 = (zs - pos[2]) ** 2
        xy = x2[:, None] + y2[None, :]
        rr2 = xy[:, :, None] + z2[None, None, :]
        keep = (xy[:, :, None] <= cut2) & (rr2 <= cut2)
        chi = ivdw_lattice(xs, ys, zs, c, r, srad)
        rad = np.sqrt(rr2)
        live = keep & (chi != 0.0) & (rad <= VACC_WCA_CUTOFF) & (rad >= sigma)
        with np.errstate(divide="ignore", invalid="ignore"):
            fo = 12.0 * chi * bconc * eps * (s6 / rad ** 7 - s12 / rad ** 13)
        w = ax[0][1][:, None, None] * ax[1][1][None, :, None] * ax[2][1][None, None, :]
        grids = (xs[:, None, None], ys[None, :, None], zs[None, None, :])
        for d in range(3):
            fpt = -1.0 * (pos[d] - grids[d]) * fo / rad
            out[i, d] = float(np.sum(np.where(live, w * fpt, 0.0))) * (grid[0] * grid[1] * grid[2])
    return out


def apolar_forces(a, coords, radii, epsilons=None, wat=None) -> dict:
    """forceAPOL: sasa = dSASA、sav = dSAV、wca = WCA 力 (均为 APBS 存的原始量, 未乘 γ/p);
    comps 打印的 tot = −(γ·dSASA + p·dSAV + bconc·wca) (源码如此, wca 已含 ρ 又乘一次 bconc);
    PRINT apolForce 的 tot = sasa + sav + wca (原始量直接相加)。两种 tot 都照源码给出。"""
    c = np.asarray(coords, float)
    r = np.asarray(radii, float)
    ref = ref_sphere(apolar_ref_npts(r, a.srad, a.dpos, a.sdens))
    n = len(r)
    dsasa = atom_dsasa(c, r, a.srad, ref, a.dpos) if abs(a.gamma) > VSMALL else np.zeros((n, 3))
    dsav = atom_dsav(c, r, a.srad, ref) if abs(a.press) > VSMALL else np.zeros((n, 3))
    if abs(a.bconc) > VSMALL:
        if epsilons is None or wat is None:
            raise ValueError("bconc ≠ 0 需要原子 ε 与 WAT OW 参数 (read parm)")
        wca = wca_force_atoms(c, r, epsilons, a.srad, a.bconc, a.grid, wat[0], wat[1])
    else:
        wca = np.zeros((n, 3))
    tot_comps = -((a.gamma * dsasa) + (a.press * dsav) + (a.bconc * wca))
    return {"sasa": dsasa.tolist(), "sav": dsav.tolist(), "wca": wca.tolist(),
            "tot_comps_print": tot_comps.tolist(), "tot_print_apolforce": (wca + dsav + dsasa).tolist()}
