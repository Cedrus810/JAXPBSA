"""BioEmu2 生成 MDM2(25–109)–肽复合物候选结构。

运行环境：180 的 /home/canna/envs/bioemu2（项目 CLAUDE.md）。
续跑：输出目录里已有 samples.xtc 就跳过该 (样本, 模式, 种子)。
输出：out/<sample>/<mode>_s<seed>/{samples.xtc, topology.cif, physicality.json,
      run_record.json, pose_vs_3eqs.csv}
pose_vs_3eqs.csv 只是描述：受体 CA 27–108 叠合到 3EQS 后，肽 1–11 位 CA 偏移（Å）。不设阈值。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REF_3EQS = PROJECT / "experiments/2026-10-10_peptide_samples/raw/mdm2_3EQS.pdb"

# 受体序列取自 prepared/PMI/v21m1/complex_dry.pdb 链 A 25–109（85 残基）
RECEPTOR_SEQ = "ETLVRPKPLLLKLLKSVGAQKDTYTMKEVLFYLGQYIMTKRLYDEKQQHIVYCSNDLLGDLFGVPSFSVKEHRKIYTMIYRNLVV"
RECEPTOR_FIRST_RESID = 25
# 肽序列取自 2026-10-11_public_data_execution_packet/pilot_measurements.csv
PEPTIDES = {
    "PMI": "TSFAEYWNLLSP",
    "PMI-L10A": "TSFAEYWNLASP",
    "T1L_L10A": "LSFAEYWNLASP",
    "A4L_L10A": "TSFLEYWNLASP",
    "N8A_L10A": "TSFAEYWALASP",
    "S11M_L10A": "TSFAEYWNLAMP",
    "P12Q_L10A": "TSFAEYWNLASQ",
    "PMI-M4": "LTFLEYWNLASP",
}

os.environ.setdefault("BIOEMU2_MSA_CACHE", str(HERE / "cache/msa"))
os.environ.setdefault("BIOEMU2_EMBEDS_CACHE", str(HERE / "cache/embeds"))
os.environ.setdefault("HF_HOME", "/home/canna/envs/bioemu2_cache/hf")  # checkpoint 已缓存在此，只读


def pose_vs_3eqs(traj, out_csv: Path) -> list[dict]:
    import mdtraj
    import numpy as np

    ref = mdtraj.load_pdb(str(REF_3EQS))
    rtop = ref.topology
    ref_ca = {}
    for a in rtop.atoms:
        if a.name == "CA" and a.residue.chain.index in (0, 1):
            ref_ca[(a.residue.chain.index, a.residue.resSeq)] = a.index

    top = traj.topology
    gen_ca = {}
    for a in top.atoms:
        if a.name != "CA":
            continue
        ch = a.residue.chain.index
        resid = a.residue.index - top.chain(ch).residue(0).index + (RECEPTOR_FIRST_RESID if ch == 0 else 1)
        gen_ca[(ch, resid)] = a.index

    fit_keys = [(0, r) for r in range(27, 109) if (0, r) in ref_ca and (0, r) in gen_ca]
    pep_keys = [(1, r) for r in range(1, 12) if (1, r) in ref_ca and (1, r) in gen_ca]
    aligned = traj.superpose(
        ref, atom_indices=[gen_ca[k] for k in fit_keys], ref_atom_indices=[ref_ca[k] for k in fit_keys]
    )
    rows = []
    for f in range(traj.n_frames):
        rec_dev = 10 * np.linalg.norm(
            aligned.xyz[f, [gen_ca[k] for k in fit_keys]] - ref.xyz[0, [ref_ca[k] for k in fit_keys]], axis=-1
        )
        pep_dev = 10 * np.linalg.norm(
            aligned.xyz[f, [gen_ca[k] for k in pep_keys]] - ref.xyz[0, [ref_ca[k] for k in pep_keys]], axis=-1
        )
        row = {"frame": f, "receptor_ca_rmsd_A": float(np.sqrt((rec_dev**2).mean()))}
        for (_, r), d in zip(pep_keys, pep_dev):
            row[f"pep{r}_ca_dev_A"] = round(float(d), 3)
        row["pep1_11_ca_rmsd_A"] = float(np.sqrt((pep_dev**2).mean()))
        rows.append(row)
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_one(sample: str, mode: str, seed: int, n: int, batch: int, model_cache: dict) -> None:
    import mdtraj
    import torch
    import bioemu2
    from bioemu2 import EmuSession, Protein, System, load_model, save_frames
    from bioemu2.sampling import check_physicality

    out = HERE / "out" / sample / f"{mode}_s{seed}"
    if (out / "samples.xtc").exists():
        print(f"[skip] {out} 已有 samples.xtc")
        return
    system = System(
        entities=[
            Protein(sequence=RECEPTOR_SEQ, asym_ids=["A"]),
            Protein(sequence=PEPTIDES[sample], asym_ids=["B"]),
        ]
    )
    t0 = time.time()
    if "model" not in model_cache:
        model_cache["model"] = load_model()
    t_load = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    sess = EmuSession(system, model=model_cache["model"], mode=mode)
    samples: mdtraj.Trajectory = sess.sample(num_samples=n, batch_size=batch, seed=seed)
    t_sample = time.time() - t1
    phys = check_physicality(samples, system=system)
    out.mkdir(parents=True, exist_ok=True)
    save_frames(samples, out, physicality=phys)
    rows = pose_vs_3eqs(samples, out / "pose_vs_3eqs.csv")
    top = samples.topology
    record = {
        "sample": sample,
        "peptide_seq": PEPTIDES[sample],
        "receptor_seq": RECEPTOR_SEQ,
        "receptor_first_resid": RECEPTOR_FIRST_RESID,
        "mode": mode,
        "seed": seed,
        "num_samples": n,
        "batch_size": batch,
        "bioemu2_version": getattr(bioemu2, "__version__", None),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "host": platform.node(),
        "msa": "default (cache BIOEMU2_MSA_CACHE)",
        "t_load_model_s": round(t_load, 1),
        "t_msa_trunk_sample_s": round(t_sample, 1),
        "peak_gpu_mem_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "n_atoms": top.n_atoms,
        "n_hydrogens": sum(1 for a in top.atoms if a.element is not None and a.element.symbol == "H"),
        "chains": [c.n_residues for c in top.chains],
        "physicality_passed": [bool(x) for x in phys.passed],
        "physicality_reasons": [None if r is None else str(r) for r in phys.reasons],
        "pep1_11_ca_rmsd_vs_3eqs_A": [round(r["pep1_11_ca_rmsd_A"], 2) for r in rows],
        "receptor_ca_rmsd_vs_3eqs_A": [round(r["receptor_ca_rmsd_A"], 2) for r in rows],
    }
    (out / "run_record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print(json.dumps({k: record[k] for k in (
        "sample", "mode", "seed", "t_load_model_s", "t_msa_trunk_sample_s", "peak_gpu_mem_GiB",
        "n_atoms", "n_hydrogens", "physicality_passed", "pep1_11_ca_rmsd_vs_3eqs_A",
        "receptor_ca_rmsd_vs_3eqs_A")}, ensure_ascii=False), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", nargs="+", default=list(PEPTIDES))
    p.add_argument("--mode", default="structure", choices=["structure", "equilibrium"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-n", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    cache: dict = {}
    for s in a.samples:
        run_one(s, a.mode, a.seed, a.n, a.batch, cache)


if __name__ == "__main__":
    main()
