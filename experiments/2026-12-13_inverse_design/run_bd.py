#!/usr/bin/env python3
"""JAXPBSA 可微反演与逆向设计实验（Route D + Route B，2026-12-13）。

D（charge-opt）：配体静电电荷逆向优化（Tidor 现代全原子可微版）
  - 体系：S4（Src SH2 + 磷酸酪氨酰肽，180 原子配体）、Hou a6 contact（rep02）与 no_contact（rep01）代表帧。
  - 参数化：ChargeParam(q_L0)，严格保持配体净电荷；包络定理 make_energy_force 给精确 dU_RF/dq_L。
  - 对照：PB 耦合优化 min [ΔE_Coul + ΔU_RF + (μ/2)‖q−q0‖²] vs 仅优化真空库仑再放到 PB 下评估。

B（param-calib）：连续介质参数灵敏度归因 + 粗到细网格有效半径端到端校准
  - B1：S4 与 Hou a6 上 ΔG_PB 对 (ε_in, ε_out, I, w, r_ion, T) 及各元素半径 (H, C, N, O, S, P) 的精确梯度。
  - B2：CLN025（20 native + 20 extended，前后半段 20 训练 / 20 留出测试）：用 4 个元素半径参数 (H, C, N, O)
        在粗网格 h = 0.75 Å 上通过 L-BFGS-B + dE/dradii 校准到细网格 h = 0.25 Å 参考能，检验留出泛化。

用法：
  python run_bd.py charge-opt --out out
  python run_bd.py param-calib --out out
  python run_bd.py all --out out
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

ROOT = Path("/home/ruigengji/JAXPBSA")
sys.path.insert(0, str(ROOT))

from jaxpbsa.autodiff.envelope import make_energy_force, make_param_grad  # noqa: E402
from jaxpbsa.functional.model import LinearSalt, PBModel  # noqa: E402
from jaxpbsa.inverse.params import ChargeParam, RadiusParam  # noqa: E402
from jaxpbsa.openmm_io import assign_radii, extract_nonbonded, load_canonical  # noqa: E402
from jaxpbsa.pb.grid import GridSpec, make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

MODEL = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")
KE_KCAL_A = 138.935456 / 4.184 * 10.0  # 332.063713 kcal·Å/(mol·e²), OpenMM ONE_4PI_EPS0
A6_DIR = ROOT / "experiments/2026-10-17_small_molecule_benchmark/md/hou/a6/ph74_gaff2"
A6_FRAMES_JSON = ROOT / "experiments/2026-12-06_paper_a6/frames.json"
CLN_DIR = ROOT / "experiments/2026-12-11_cln025_pbcv"


# ---------------------------------------------------------------------------
# System loaders
# ---------------------------------------------------------------------------
def _elem_of(atom) -> str:
    if atom.element is not None and atom.element.symbol:
        return atom.element.symbol.upper()
    name = "".join(ch for ch in atom.name if ch.isalpha())
    return name[:1].upper() if name else "X"


def load_s4():
    d = load_canonical("S4", root=ROOT)
    atoms = list(d["topology"].atoms())
    elems = [_elem_of(a) for a in atoms]
    labels = [f"{a.residue.name}{a.residue.id}:{a.name}" for a in atoms]
    return dict(
        name="S4",
        coords=np.asarray(d["positions_A"], np.float64),
        charges=np.asarray(d["charge"], np.float64),
        radii=np.asarray(d["radii"], np.float64),
        rec_idx=np.asarray(d["receptor_idx"], np.int64),
        lig_idx=np.asarray(d["ligand_idx"], np.int64),
        elems=elems,
        labels=labels,
    )


def load_a6(replica: str, tag: str):
    import mdtraj as md
    import openmm
    import openmm.app as app

    fmeta = json.loads(A6_FRAMES_JSON.read_text())
    row = next(r for r in fmeta["frames"] if r["replica"] == replica and r["representative"])
    rec = json.loads((A6_DIR / "setup/setup_record.json").read_text())
    n = rec["n_solute_atoms"]
    system = openmm.XmlSerializer.deserialize((A6_DIR / "setup/system.xml").read_text())
    prm = app.AmberPrmtopFile(rec["prmtop"])
    idx = np.arange(n)
    q = np.asarray(extract_nonbonded(system).charge, np.float64)[idx]
    rad = np.asarray(assign_radii(prm.topology, "mbondi2", atom_indices=idx), np.float64)[idx]
    l0, l1 = rec["ligand_local_idx"]
    top_md = md.load_topology(str(A6_DIR / replica / "analysis/solute_dry.pdb"))
    pos = md.load_frame(str(A6_DIR / replica / "analysis/solute_dry.dcd"), row["frame"], top=top_md).xyz[0].astype(np.float64) * 10.0
    atoms = list(prm.topology.atoms())[:n]
    elems = [_elem_of(a) for a in atoms]
    labels = [f"{a.residue.name}{a.residue.index + 1}:{a.name}" for a in atoms]
    return dict(
        name=tag,
        coords=pos,
        charges=q,
        radii=rad,
        rec_idx=np.arange(0, l0, dtype=np.int64),
        lig_idx=np.arange(l0, l1, dtype=np.int64),
        elems=elems,
        labels=labels,
        meta=dict(replica=replica, frame=row["frame"], contact_state=row["contact_state"],
                  ligN_asp189_A=row["ligN_asp189_A"]),
    )


def coulomb_potential_on_ligand(coords, q_rec, rec_idx, lig_idx, eps_in=1.0):
    """v_R[i] = Σ_{j∈R} (k_e / ε_in) q_j / |r_i − r_j| (kcal/mol/e), so ΔE_Coul = q_L · v_R."""
    c_l = coords[lig_idx]  # [NL, 3]
    c_r = coords[rec_idx]  # [NR, 3]
    diff = c_l[:, None, :] - c_r[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    return (KE_KCAL_A / eps_in) * (q_rec[None, :] / dist).sum(axis=1)


# ---------------------------------------------------------------------------
# Route D: Differentiable Electrostatic Charge Optimization
# ---------------------------------------------------------------------------
def run_charge_opt_system(sys_data: dict, mus=(25.0, 50.0, 100.0, 200.0, 500.0), h=0.5, padding=20.0, tol=1e-8):
    t_start = time.perf_counter()
    pos = sys_data["coords"]
    q_all = sys_data["charges"].copy()
    rad = sys_data["radii"]
    rec_idx, lig_idx = sys_data["rec_idx"], sys_data["lig_idx"]
    q_rec, q_l0 = q_all[rec_idx], q_all[lig_idx]
    pos_l, rad_l = pos[lig_idx], rad[lig_idx]

    g_c = make_grid(pos[None], h, padding=padding)
    g_l = make_grid(pos_l[None], h, padding=padding)
    cfg = SolveConfig(tol=tol, max_iter=20000, use_mg=True)
    ef_c = make_energy_force(MODEL, g_c, float(rad.max()), cfg, reference_boundary="coulomb")
    ef_l = make_energy_force(MODEL, g_l, float(rad_l.max()), cfg, reference_boundary="coulomb")

    pos_cj, rad_cj = jnp.asarray(pos, jnp.float64), jnp.asarray(rad, jnp.float64)
    pos_lj, rad_lj = jnp.asarray(pos_l, jnp.float64), jnp.asarray(rad_l, jnp.float64)

    # Receptor reaction field (constant wrt q_L)
    q_r_only = np.zeros_like(q_all)
    q_r_only[rec_idx] = q_rec
    # Evaluate receptor on its own grid? Shared C/R grid (exact same convention as a6_rf.py & MM/PBSA)
    out_r = ef_c(pos_cj[rec_idx], jnp.asarray(q_rec, jnp.float64), rad_cj[rec_idx])
    u_r = float(out_r["energy_kcal_mol"])

    v_r = coulomb_potential_on_ligand(pos, q_rec, rec_idx, lig_idx, eps_in=MODEL.eps_in)
    qparam = ChargeParam(q_l0)
    B = np.asarray(qparam.B, np.float64)

    def eval_elec(q_l: np.ndarray):
        q_full = q_all.copy()
        q_full[lig_idx] = q_l
        oc = ef_c(pos_cj, jnp.asarray(q_full, jnp.float64), rad_cj)
        ol = ef_l(pos_lj, jnp.asarray(q_l, jnp.float64), rad_lj)
        u_c = float(oc["energy_kcal_mol"])
        u_l = float(ol["energy_kcal_mol"])
        du_rf = u_c - u_r - u_l
        e_coul = float(np.dot(q_l, v_r))
        g_q = v_r + np.asarray(oc["dE_dq"], np.float64)[lig_idx] - np.asarray(ol["dE_dq"], np.float64)
        ok = bool(oc["grad_valid"] and ol["grad_valid"])
        return dict(
            dg_elec=e_coul + du_rf,
            e_coul=e_coul,
            du_rf=du_rf,
            u_c=u_c,
            u_r=u_r,
            u_l=u_l,
            g_q=g_q,
            g_coul=v_r,
            g_rf=np.asarray(oc["dE_dq"], np.float64)[lig_idx] - np.asarray(ol["dE_dq"], np.float64),
            grad_valid=ok,
        )

    base = eval_elec(q_l0)

    # Central-difference self-check on theta
    rng = np.random.default_rng(42)
    d_th = rng.normal(size=qparam.n_params)
    d_th /= np.linalg.norm(d_th)
    delta = 1e-4
    ep = eval_elec(q_l0 + delta * (B @ d_th))["dg_elec"]
    em = eval_elec(q_l0 - delta * (B @ d_th))["dg_elec"]
    fd_slope = (ep - em) / (2.0 * delta)
    an_slope = float(np.dot(B.T @ base["g_q"], d_th))
    fd_rel_err = abs(fd_slope - an_slope) / max(abs(an_slope), 1e-12)

    # Cosine between vacuum Coulomb gradient and PB desolvation gradient in charge-conserving subspace
    g_coul_sub = B.T @ base["g_coul"]
    g_rf_sub = B.T @ base["g_rf"]
    cos_coul_rf = float(np.dot(g_coul_sub, g_rf_sub) / (np.linalg.norm(g_coul_sub) * np.linalg.norm(g_rf_sub)))

    sweep = []
    for mu in mus:
        # 1) PB-coupled optimization: min ΔG_elec(q) + 0.5*mu*||q - q0||^2
        def obj(th):
            q_l = q_l0 + B @ th
            ev = eval_elec(q_l)
            val = ev["dg_elec"] + 0.5 * mu * float(np.dot(th, th))
            grad = B.T @ ev["g_q"] + mu * th
            return val, grad

        res = minimize(obj, np.zeros(qparam.n_params), method="L-BFGS-B", jac=True,
                       options={"gtol": 1e-6, "ftol": 1e-12, "maxiter": 60})
        q_pb = q_l0 + B @ res.x
        ev_pb = eval_elec(q_pb)
        dq_pb = q_pb - q_l0

        # 2) Vacuum-Coulomb-only optimum (exact closed form): th_vac = -(1/mu) B^T v_R
        th_vac = -(1.0 / mu) * (B.T @ v_r)
        q_vac = q_l0 + B @ th_vac
        ev_vac = eval_elec(q_vac)
        dq_vac = q_vac - q_l0

        # Top 10 ligand atoms by |Δq| under PB-coupled opt
        top_idx = np.argsort(-np.abs(dq_pb))[:10]
        lig_labels = [sys_data["labels"][i] for i in lig_idx]
        top_atoms = [
            dict(atom=lig_labels[i], q0=float(q_l0[i]), q_pb=float(q_pb[i]), dq_pb=float(dq_pb[i]),
                 dq_vac=float(dq_vac[i]))
            for i in top_idx
        ]

        sweep.append(dict(
            mu=float(mu),
            pb_opt=dict(
                converged=bool(res.success),
                nit=int(res.nit),
                nfev=int(res.nfev),
                dg_elec=ev_pb["dg_elec"],
                delta_dg_elec=ev_pb["dg_elec"] - base["dg_elec"],
                e_coul=ev_pb["e_coul"],
                delta_e_coul=ev_pb["e_coul"] - base["e_coul"],
                du_rf=ev_pb["du_rf"],
                delta_du_rf=ev_pb["du_rf"] - base["du_rf"],
                dq_rms=float(np.sqrt(np.mean(dq_pb ** 2))),
                dq_max=float(np.max(np.abs(dq_pb))),
                dq_l2=float(np.linalg.norm(dq_pb)),
                net_charge_drift=float(abs(q_pb.sum() - q_l0.sum())),
                grad_valid=ev_pb["grad_valid"],
                top_atoms=top_atoms,
            ),
            vac_opt=dict(
                dg_elec=ev_vac["dg_elec"],
                delta_dg_elec=ev_vac["dg_elec"] - base["dg_elec"],
                e_coul=ev_vac["e_coul"],
                delta_e_coul=ev_vac["e_coul"] - base["e_coul"],
                du_rf=ev_vac["du_rf"],
                delta_du_rf=ev_vac["du_rf"] - base["du_rf"],
                dq_rms=float(np.sqrt(np.mean(dq_vac ** 2))),
                dq_max=float(np.max(np.abs(dq_vac))),
                dq_l2=float(np.linalg.norm(dq_vac)),
                grad_valid=ev_vac["grad_valid"],
            ),
        ))
        print(f"[D:{sys_data['name']}] mu={mu:5.1f} | PB-opt ΔΔG={ev_pb['dg_elec']-base['dg_elec']:+7.2f} "
              f"(dq_rms={np.sqrt(np.mean(dq_pb**2)):.3f}e, nit={res.nit}) | "
              f"Vac-opt ΔΔG={ev_vac['dg_elec']-base['dg_elec']:+7.2f} "
              f"(ΔCoul={ev_vac['e_coul']-base['e_coul']:+7.2f}, ΔRF={ev_vac['du_rf']-base['du_rf']:+7.2f})", flush=True)

    return dict(
        system=sys_data["name"],
        n_complex=int(pos.shape[0]),
        n_ligand=int(len(lig_idx)),
        ligand_net_charge=float(q_l0.sum()),
        grid_complex=list(g_c.shape),
        grid_ligand=list(g_l.shape),
        h_A=h,
        fd_check=dict(delta=delta, fd_slope=fd_slope, an_slope=an_slope, rel_err=fd_rel_err),
        baseline=dict(
            dg_elec=base["dg_elec"],
            e_coul=base["e_coul"],
            du_rf=base["du_rf"],
            cos_grad_coul_rf=cos_coul_rf,
            grad_norm_coul=float(np.linalg.norm(g_coul_sub)),
            grad_norm_rf=float(np.linalg.norm(g_rf_sub)),
            grad_norm_total=float(np.linalg.norm(B.T @ base["g_q"])),
            grad_valid=base["grad_valid"],
        ),
        sweep=sweep,
        wall_s=time.perf_counter() - t_start,
    )


def plot_charge_opt(results: dict, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    systems = results["systems"]
    fig, axs = plt.subplots(1, len(systems), figsize=(5.2 * len(systems), 4.2), sharey=False)
    if len(systems) == 1:
        axs = [axs]
    for ax, s in zip(axs, systems):
        sw = s["sweep"]
        x_pb = [r["pb_opt"]["dq_rms"] for r in sw]
        y_pb = [r["pb_opt"]["delta_dg_elec"] for r in sw]
        x_vac = [r["vac_opt"]["dq_rms"] for r in sw]
        y_vac = [r["vac_opt"]["delta_dg_elec"] for r in sw]
        ax.axhline(0.0, color="0.6", ls="--", lw=0.9)
        ax.plot(x_pb, y_pb, "o-", color="C0", lw=2.0, label="PB-coupled opt")
        ax.plot(x_vac, y_vac, "s--", color="C3", lw=1.8, label="Vacuum-Coulomb opt\n(evaluated in PB)")
        for r in sw:
            ax.annotate(f"μ={int(r['mu'])}", (r["pb_opt"]["dq_rms"], r["pb_opt"]["delta_dg_elec"]),
                        textcoords="offset points", xytext=(4, -10), fontsize=7.5, color="C0")
        ax.set_xlabel(r"Ligand charge shift $\mathrm{RMS}(\Delta q)$ (e)")
        ax.set_ylabel(r"$\Delta\Delta G_{\mathrm{elec}}$ (kcal/mol)")
        ax.set_title(f"{s['system']} (cos(∇Coul, ∇RF) = {s['baseline']['cos_grad_coul_rf']:+.2f})", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Differentiable electrostatic charge optimization: PB-coupled vs vacuum Coulomb", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_charge_opt.png", dpi=180)
    fig.savefig(out_dir / "fig_charge_opt.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Route B1: Continuum Parameter & Element Radius Sensitivity
# ---------------------------------------------------------------------------
def run_param_sensitivity(sys_data: dict, h=0.5, padding=20.0, tol=1e-8):
    t_start = time.perf_counter()
    pos, q, rad = sys_data["coords"], sys_data["charges"], sys_data["radii"]
    rec_idx, lig_idx = sys_data["rec_idx"], sys_data["lig_idx"]
    g_c = make_grid(pos[None], h, padding=padding)
    g_l = make_grid(pos[lig_idx][None], h, padding=padding)
    cfg = SolveConfig(tol=tol, max_iter=20000, use_mg=True)

    pg_c = make_param_grad(MODEL, g_c, float(rad.max()), cfg, reference_boundary="coulomb")
    pg_l = make_param_grad(MODEL, g_l, float(rad[lig_idx].max()), cfg, reference_boundary="coulomb")
    ef_c = make_energy_force(MODEL, g_c, float(rad.max()), cfg, reference_boundary="coulomb")
    ef_l = make_energy_force(MODEL, g_l, float(rad[lig_idx].max()), cfg, reference_boundary="coulomb")

    pc = jnp.asarray(pos, jnp.float64)
    qc = jnp.asarray(q, jnp.float64)
    rc = jnp.asarray(rad, jnp.float64)

    gc = pg_c(pc, qc, rc)
    gr = pg_c(pc[rec_idx], qc[rec_idx], rc[rec_idx])
    gl = pg_l(pc[lig_idx], qc[lig_idx], rc[lig_idx])

    pkeys = ["dE_deps_in", "dE_deps_out", "dE_dionic_strength_M", "dE_dswin", "dE_dion_radius", "dE_dtemperature"]
    pvals = {"dE_deps_in": MODEL.eps_in, "dE_deps_out": MODEL.eps_out, "dE_dionic_strength_M": 0.15,
             "dE_dswin": MODEL.swin, "dE_dion_radius": MODEL.ion_radius, "dE_dtemperature": 298.15}
    param_sens = {}
    for k in pkeys:
        val = float(gc[k]) - float(gr[k]) - float(gl[k])
        param_sens[k] = dict(
            d_deltaG_dtheta=val,
            theta=pvals[k],
            elasticity_kcal_mol=val * pvals[k],
            complex=float(gc[k]),
            receptor=float(gr[k]),
            ligand=float(gl[k]),
        )

    # Element-grouped radius sensitivities for ΔG_PB
    ec = ef_c(pc, qc, rc)
    er = ef_c(pc[rec_idx], qc[rec_idx], rc[rec_idx])
    el = ef_l(pc[lig_idx], qc[lig_idx], rc[lig_idx])
    dg_pb = float(ec["energy_kcal_mol"]) - float(er["energy_kcal_mol"]) - float(el["energy_kcal_mol"])
    dr_c = np.asarray(ec["dE_dradii"], np.float64)
    dr_r = np.asarray(er["dE_dradii"], np.float64)
    dr_l = np.asarray(el["dE_dradii"], np.float64)

    dr_total = np.zeros_like(dr_c)
    dr_total[rec_idx] = dr_c[rec_idx] - dr_r
    dr_total[lig_idx] = dr_c[lig_idx] - dr_l

    elems = sys_data["elems"]
    elem_sens = {}
    for el_sym in sorted(set(elems)):
        r_mask = [i for i in rec_idx if elems[i] == el_sym]
        l_mask = [i for i in lig_idx if elems[i] == el_sym]
        elem_sens[el_sym] = dict(
            n_rec=len(r_mask),
            n_lig=len(l_mask),
            d_deltaG_dr_rec=float(dr_total[r_mask].sum()) if r_mask else 0.0,
            d_deltaG_dr_lig=float(dr_total[l_mask].sum()) if l_mask else 0.0,
            d_deltaG_dr_total=float(dr_total[r_mask + l_mask].sum()),
        )

    # FD self-check on global uniform radius shift (δr = 1e-4 Å)
    delta_r = 1e-4
    dg_p = (float(ef_c(pc, qc, rc + delta_r)["energy_kcal_mol"])
            - float(ef_c(pc[rec_idx], qc[rec_idx], rc[rec_idx] + delta_r)["energy_kcal_mol"])
            - float(ef_l(pc[lig_idx], qc[lig_idx], rc[lig_idx] + delta_r)["energy_kcal_mol"]))
    dg_m = (float(ef_c(pc, qc, rc - delta_r)["energy_kcal_mol"])
            - float(ef_c(pc[rec_idx], qc[rec_idx], rc[rec_idx] - delta_r)["energy_kcal_mol"])
            - float(ef_l(pc[lig_idx], qc[lig_idx], rc[lig_idx] - delta_r)["energy_kcal_mol"]))
    fd_dr = (dg_p - dg_m) / (2.0 * delta_r)
    an_dr = float(dr_total.sum())
    fd_dr_rel = abs(fd_dr - an_dr) / max(abs(an_dr), 1e-12)

    print(f"[B1:{sys_data['name']}] ΔG_PB={dg_pb:.2f} kcal/mol | dΔG/dε_in={param_sens['dE_deps_in']['d_deltaG_dtheta']:+.2f} "
          f"| dΔG/dw={param_sens['dE_dswin']['d_deltaG_dtheta']:+.2f} | ΣdΔG/dr={an_dr:+.2f} (FD rel={fd_dr_rel:.2e})",
          flush=True)
    return dict(
        system=sys_data["name"],
        delta_g_pb_kcal_mol=dg_pb,
        param_sens=param_sens,
        elem_radius_sens=elem_sens,
        fd_uniform_radius_check=dict(delta_A=delta_r, fd=fd_dr, an=an_dr, rel_err=fd_dr_rel),
        wall_s=time.perf_counter() - t_start,
    )


# ---------------------------------------------------------------------------
# Route B2: Coarse-to-Fine Effective Radius Calibration on CLN025
# ---------------------------------------------------------------------------
def run_cln025_radius_calibration(n_per_state=20, h_coarse=0.75, h_fine=0.25, tol=1e-8):
    t_start = time.perf_counter()
    sys.path.insert(0, str(CLN_DIR))
    sys.path.insert(0, str(ROOT / "experiments/2026-12-11_folded_pb_research"))
    import cln025 as C

    prm, _, sysm, npep = C.load_system("native")
    q, rad0, _, _ = C.peptide_params(prm, sysm, npep)
    atoms = list(prm.topology.atoms())[:npep]
    elems = [_elem_of(a) for a in atoms]
    elem_list = sorted(set(elems))  # ['C', 'H', 'N', 'O']
    elem_idx = np.array([elem_list.index(e) for e in elems], dtype=np.int64)

    # Load frames: first half -> train, second half -> held-out test
    confs_train, labels_train, confs_test, labels_test = [], [], [], []
    for st in ("native", "extended"):
        X_all = np.concatenate([np.load(f) for f in sorted((CLN_DIR / "md" / st).glob("chunk_*.npy"))])
        step = max(1, len(X_all) // n_per_state)
        Xs = X_all[::step][:n_per_state].astype(np.float64)
        half = len(Xs) // 2
        for x in Xs[:half]:
            confs_train.append(x - x.mean(0))
            labels_train.append(st)
        for x in Xs[half:]:
            confs_test.append(x - x.mean(0))
            labels_test.append(st)

    # Centered cubic grids covering all native + extended frames (half-width 24 Å)
    g_fine = GridSpec((-24.0, -24.0, -24.0), (193, 193, 193), h_fine)
    g_coarse = GridSpec((-24.0, -24.0, -24.0), (65, 65, 65), h_coarse)
    cfg = SolveConfig(tol=tol, max_iter=20000, use_mg=True)

    # Fine reference energies (fp64)
    ef_fine = make_energy_force(MODEL, g_fine, float(rad0.max()) + 0.5, cfg, reference_boundary="coulomb")
    qj = jnp.asarray(q, jnp.float64)
    r0j = jnp.asarray(rad0, jnp.float64)
    u_fine_train = np.array([float(ef_fine(jnp.asarray(c, jnp.float64), qj, r0j)["energy_kcal_mol"]) for c in confs_train])
    u_fine_test = np.array([float(ef_fine(jnp.asarray(c, jnp.float64), qj, r0j)["energy_kcal_mol"]) for c in confs_test])
    print(f"[B2:CLN025] Computed {len(u_fine_train)}+{len(u_fine_test)} fine (h={h_fine} Å) refs in {time.perf_counter()-t_start:.1f}s", flush=True)

    # Coarse model + element-wise additive radius shifts (4 parameters, bounded via RadiusParam)
    ef_coarse = make_energy_force(MODEL, g_coarse, float(rad0.max()) + 0.8, cfg, reference_boundary="coulomb")
    # Parameterize per-element scale factor s_e > 0 so r_i = s_{elem(i)} * r0_i (keeps H/C/N/O ratios sensible)
    # Use log-scale theta_e: s_e = exp(theta_e), initialized at theta = 0.

    def eval_dataset(confs, u_ref, theta):
        scale = np.exp(theta)
        r_vec = rad0 * scale[elem_idx]
        rj = jnp.asarray(r_vec, jnp.float64)
        us, g_th, ok = [], np.zeros_like(theta), True
        for c, ur in zip(confs, u_ref):
            o = ef_coarse(jnp.asarray(c, jnp.float64), qj, rj)
            u = float(o["energy_kcal_mol"])
            us.append(u)
            ok &= bool(o["grad_valid"])
            res = u - ur
            dr = np.asarray(o["dE_dradii"], np.float64)
            # d(u)/d(theta_e) = sum_{i in e} (dE/dr_i) * r_i
            for e_i in range(len(elem_list)):
                m = elem_idx == e_i
                g_th[e_i] += 2.0 * res * float(np.dot(dr[m], r_vec[m]))
        us = np.array(us)
        loss = float(np.mean((us - u_ref) ** 2))
        g_th /= len(confs)
        return loss, g_th, us, ok

    loss0_tr, g0_tr, u0_tr, _ = eval_dataset(confs_train, u_fine_train, np.zeros(len(elem_list)))
    loss0_te, _, u0_te, _ = eval_dataset(confs_test, u_fine_test, np.zeros(len(elem_list)))

    # FD self-check on theta gradient
    d_th = np.array([0.5, -0.5, 0.5, -0.5])[:len(elem_list)]
    d_th /= np.linalg.norm(d_th)
    delta = 1e-4
    lp = eval_dataset(confs_train[:4], u_fine_train[:4], delta * d_th)[0]
    lm = eval_dataset(confs_train[:4], u_fine_train[:4], -delta * d_th)[0]
    _, g_chk, _, _ = eval_dataset(confs_train[:4], u_fine_train[:4], np.zeros(len(elem_list)))
    fd_rel = abs((lp - lm) / (2 * delta) - float(np.dot(g_chk, d_th))) / max(abs(float(np.dot(g_chk, d_th))), 1e-12)

    # Optimize 4 element radius scales on training frames
    def obj(th):
        loss, g, _, _ = eval_dataset(confs_train, u_fine_train, th)
        return loss, g

    res = minimize(obj, np.zeros(len(elem_list)), method="L-BFGS-B", jac=True,
                   bounds=[(-0.35, 0.35)] * len(elem_list), options={"gtol": 1e-5, "ftol": 1e-12, "maxiter": 30})
    th_opt = res.x
    loss1_tr, _, u1_tr, ok_tr = eval_dataset(confs_train, u_fine_train, th_opt)
    loss1_te, _, u1_te, ok_te = eval_dataset(confs_test, u_fine_test, th_opt)

    def gap(u_arr, labs):
        n_m = np.mean([u for u, l in zip(u_arr, labs) if l == "native"])
        e_m = np.mean([u for u, l in zip(u_arr, labs) if l == "extended"])
        return float(e_m - n_m)

    out = dict(
        elements=elem_list,
        n_train=len(confs_train),
        n_test=len(confs_test),
        h_coarse_A=h_coarse,
        h_fine_A=h_fine,
        fd_grad_rel_err=fd_rel,
        converged=bool(res.success),
        nit=int(res.nit),
        nfev=int(res.nfev),
        element_scales={e: float(np.exp(t)) for e, t in zip(elem_list, th_opt)},
        before=dict(
            train_rmse=float(np.sqrt(loss0_tr)),
            test_rmse=float(np.sqrt(loss0_te)),
            test_mae=float(np.mean(np.abs(u0_te - u_fine_test))),
            test_gap_err=gap(u0_te, labels_test) - gap(u_fine_test, labels_test),
        ),
        after=dict(
            train_rmse=float(np.sqrt(loss1_tr)),
            test_rmse=float(np.sqrt(loss1_te)),
            test_mae=float(np.mean(np.abs(u1_te - u_fine_test))),
            test_gap_err=gap(u1_te, labels_test) - gap(u_fine_test, labels_test),
            grad_valid=bool(ok_tr and ok_te),
        ),
        ref_test_gap=gap(u_fine_test, labels_test),
        test_series=dict(
            labels=labels_test,
            u_fine=u_fine_test.tolist(),
            u_coarse_before=u0_te.tolist(),
            u_coarse_after=u1_te.tolist(),
        ),
        wall_s=time.perf_counter() - t_start,
    )
    print(f"[B2:CLN025] Test RMSE: {out['before']['test_rmse']:.2f} -> {out['after']['test_rmse']:.2f} kcal/mol "
          f"| Gap err: {out['before']['test_gap_err']:+.2f} -> {out['after']['test_gap_err']:+.2f} kcal/mol "
          f"| scales={out['element_scales']}", flush=True)
    return out


def plot_param_calib(results: dict, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Continuum parameter elasticities on S4 & a6
    ax = axs[0]
    pkeys = ["dE_deps_in", "dE_dswin", "dE_dion_radius", "dE_deps_out", "dE_dionic_strength_M"]
    plabs = [r"$\varepsilon_{\mathrm{in}}$", r"$w$", r"$r_{\mathrm{ion}}$", r"$\varepsilon_{\mathrm{out}}$", r"$I$"]
    x = np.arange(len(pkeys))
    w_bar = 0.25
    for idx, s in enumerate(results["b1_sensitivity"]):
        vals = [s["param_sens"][k]["elasticity_kcal_mol"] for k in pkeys]
        ax.bar(x + (idx - 1) * w_bar, vals, width=w_bar, label=s["system"])
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(plabs)
    ax.set_ylabel(r"Elasticity $\theta\,\partial \Delta G_{\mathrm{PB}} / \partial \theta$ (kcal/mol)")
    ax.set_title("(A) Continuum parameter elasticity")
    ax.legend(fontsize=8, frameon=False)

    # Panel B: Element radius sensitivity on S4
    ax = axs[1]
    s4 = results["b1_sensitivity"][0]["elem_radius_sens"]
    els = [e for e in ("H", "C", "N", "O", "P", "S") if e in s4]
    x2 = np.arange(len(els))
    ax.bar(x2 - 0.18, [s4[e]["d_deltaG_dr_rec"] for e in els], width=0.35, label="Receptor")
    ax.bar(x2 + 0.18, [s4[e]["d_deltaG_dr_lig"] for e in els], width=0.35, label="Ligand")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(els)
    ax.set_ylabel(r"$\partial \Delta G_{\mathrm{PB}} / \partial r_{\mathrm{elem}}$ (kcal mol$^{-1}$ Å$^{-1}$)")
    ax.set_title("(B) S4 element-grouped radius sensitivity")
    ax.legend(fontsize=8, frameon=False)

    # Panel C: CLN025 held-out test calibration
    ax = axs[2]
    b2 = results["b2_cln025_calib"]
    ts = b2["test_series"]
    uf = np.array(ts["u_fine"])
    ub = np.array(ts["u_coarse_before"])
    ua = np.array(ts["u_coarse_after"])
    lo, hi = min(uf.min(), ub.min(), ua.min()) - 10, max(uf.max(), ub.max(), ua.max()) + 10
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.9)
    ax.scatter(uf, ub, s=26, alpha=0.7, color="C3", label=f"Before (RMSE {b2['before']['test_rmse']:.1f})")
    ax.scatter(uf, ua, s=26, alpha=0.85, color="C0", label=f"Calibrated (RMSE {b2['after']['test_rmse']:.2f})")
    ax.set_xlabel(r"Fine grid $U_{\mathrm{RF}}$ ($h=0.25$ Å, kcal/mol)")
    ax.set_ylabel(r"Coarse grid $U_{\mathrm{RF}}$ ($h=0.75$ Å, kcal/mol)")
    ax.set_title("(C) CLN025 held-out radius calibration (4 params)")
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_param_calib.png", dpi=180)
    fig.savefig(out_dir / "fig_param_calib.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("charge-opt", "param-calib", "all"))
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(host=platform.node(), device=str(jax.devices()[0]), jax=jax.__version__)

    s4 = load_s4()
    a6_c = load_a6("rep02", "a6_contact")
    a6_n = load_a6("rep01", "a6_nocontact")
    systems = [s4, a6_c, a6_n]

    if a.cmd in ("charge-opt", "all"):
        res_d = dict(meta=meta, systems=[run_charge_opt_system(s) for s in systems])
        (out_dir / "charge_opt.json").write_text(json.dumps(res_d, indent=1) + "\n")
        plot_charge_opt(res_d, out_dir)
        print("Saved charge_opt.json & fig_charge_opt.png", flush=True)

    if a.cmd in ("param-calib", "all"):
        b1 = [run_param_sensitivity(s) for s in systems]
        b2 = run_cln025_radius_calibration()
        res_b = dict(meta=meta, b1_sensitivity=b1, b2_cln025_calib=b2)
        (out_dir / "param_calib.json").write_text(json.dumps(res_b, indent=1) + "\n")
        plot_param_calib(res_b, out_dir)
        print("Saved param_calib.json & fig_param_calib.png", flush=True)


if __name__ == "__main__":
    main()
