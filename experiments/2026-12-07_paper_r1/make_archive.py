"""R-1 归档：小型固定输入、配置、原始输出、画图与运行入口，加 sha256 清单，打成 tar.gz。只读源目录，只写 archive/ 与 tar.gz。

archive/
  inputs/   S4 两帧 PQR 与方向向量；a6 18 帧坐标（Å）、电荷、半径、受体/配体下标、帧清单
  configs/  模型、网格、位移方向、选帧规则（JSON）
  outputs/  论文第 1–3 组的原始 JSON 与日志（APBS 目录只取 report.json、apbs.in、apbs.log、mol.pqr，不含 DX）
  entries/  运行、汇总、回填、画图脚本与作业脚本
  replay/   R-1 回放结果（若已存在）
  MANIFEST.sha256
"""
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path("/home/ruigengji/JAXPBSA")
HERE = Path(__file__).resolve().parent
AR = HERE / "archive"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/2026-12-06_paper_s4"))
sys.path.insert(0, str(ROOT / "experiments/2026-12-06_paper_a6"))


def cp(src, dst):
    src, dst = ROOT / src, AR / dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if AR.exists():
        raise SystemExit(f"{AR} 已存在；为避免覆盖，先确认再删")
    (AR / "inputs").mkdir(parents=True)
    # ---- S4 输入
    import s4_paper as S
    from jaxpbsa.formats.pqr import write_pqr
    cfg = {"model": S.MODEL, "spl4_w_nm": 0.03, "solver": "MG-PCG, DST reference", "frames": {}}
    for f in ("ligand", "complex"):
        pos, q, rad, d = S.frame(f)
        write_pqr(str(AR / f"inputs/s4_{f}.pqr"), pos, q, rad)
        np.save(AR / f"inputs/s4_{f}_direction.npy", d)
        g = S.grid_for(f, pos, 0.5)
        cfg["frames"][f] = {"n_atoms": int(len(q)), "grid_h0.5_A": {"origin_nm": list(g.origin_nm), "shape": list(g.shape),
                            "spacing_nm": g.spacing_nm}, "direction": S.__doc__.split("方向：")[1].split("\n")[0].strip()}
    # ---- a6 输入
    import a6_rf as A
    info = json.load(open(ROOT / "experiments/2026-12-06_paper_a6/frames.json"))
    q, rad, rec, lig = A.params()
    xyz = np.stack([A.coords(fr["replica"], fr["frame"]) for fr in info["frames"]])
    np.savez_compressed(AR / "inputs/a6_18frames.npz", coords_A=xyz, charges=q, radii_A=rad, receptor_idx=rec, ligand_idx=lig,
                        replica=np.array([fr["replica"] for fr in info["frames"]]), frame=np.array([fr["frame"] for fr in info["frames"]]))
    for n in ("frames.csv", "frames.json", "window_summary.csv", "frames_timegrid.csv"):
        cp(f"experiments/2026-12-06_paper_a6/{n}", f"inputs/a6_{n}")
    cfg["a6"] = {"model": A.MODEL, "h_A": 0.5, "padding_A": 20.0, "charges": "setup/system.xml NonbondedForce",
                 "radii": "mbondi2 via assign_radii(prmtop topology)", "selection": {k: info[k] for k in ("window_ps", "targets_ps", "contact_rule_A", "asp189")}}
    (AR / "configs").mkdir()
    json.dump(cfg, open(AR / "configs/settings.json", "w"), indent=1)
    # ---- 原始输出
    globs = {"experiments/2026-12-06_paper_s4/fulda_5090": ("*.json", "*.log", "*.txt", "run_all.sh"),
             "experiments/2026-12-06_paper_a6/fulda_5090": ("*.json", "*.log"),
             "experiments/2026-12-06_paper_a6/diag_nan": ("*.py", "*.log", "*.npz"),
             "experiments/2026-12-06_paper_s4/smoke_183": ("*.json", "*.log", "*.sh"),
             "experiments/2026-12-06_jaxpbsa3_physics": ("*.json", "*.log", "*.py"),
             "experiments/2026-12-06_jaxpbsa3_tails/fulda_5090": ("*.json", "*.log", "*.txt", "run_all.sh"),
             "experiments/2026-12-06_ci": ("*.txt", "*.xml")}
    for d, pats in globs.items():
        for pat in pats:
            for f in sorted((ROOT / d).glob(pat)):
                cp(f.relative_to(ROOT), "outputs/" + str(f.relative_to(ROOT)))
    for sub in ("s4complex_fixed", "s4complex_apbsspl4_salt0.15_sdh_spl4"):
        for n in ("report.json", "apbs.in", "apbs.log", "mol.pqr"):
            p = f"experiments/2026-12-06_paper_s4/apbs_183/{sub}/{n}"
            if (ROOT / p).exists():
                cp(p, "outputs/" + p)
    for p in ("experiments/2026-12-06_paper_s4/apbs_183/progress.log", "experiments/2026-12-06_paper_s4/summary.md",
              "experiments/2026-12-06_paper_s4/summary.json"):
        cp(p, "outputs/" + p)
    for f in sorted((ROOT / "docs/paper_assets").glob("v06_*")):
        cp(f.relative_to(ROOT), "outputs/" + str(f.relative_to(ROOT)))
    # ---- 入口
    for p in ("experiments/2026-12-06_paper_s4/s4_paper.py", "experiments/2026-12-06_paper_s4/summarize.py",
              "experiments/2026-12-06_paper_s4/fill_draft.py", "experiments/2026-12-06_paper_s4/apbs_183/run_apbs.sh",
              "experiments/2026-12-06_paper_a6/a6_frames.py", "experiments/2026-12-06_paper_a6/a6_rf.py",
              "scripts/apbs_compare.py", "scripts/build_paper_figs_v06.py", "scripts/benchmark_v3.py", "scripts/ci_local.sh",
              "experiments/2026-12-06_jaxpbsa3_tails/diag_total.py",
              "experiments/2026-12-07_paper_r1/replay_entry.py", "experiments/2026-12-07_paper_r1/run_replay.sh",
              "experiments/2026-12-07_paper_r1/compare_replay.py", "experiments/2026-12-07_paper_r1/make_archive.py"):
        cp(p, "entries/" + p)
    # ---- 发行快照（wheel/sdist）与回放
    for f in sorted((HERE / "release/dist").glob("jaxpbsa-*")):
        shutil.copy2(f, (AR / "release").mkdir(exist_ok=True) or AR / "release" / f.name)
    if (HERE / "replay_183").exists():
        shutil.copytree(HERE / "replay_183", AR / "replay", ignore=shutil.ignore_patterns("*.dx"))
    if (HERE / "compare_replay.json").exists():
        shutil.copy2(HERE / "compare_replay.json", AR / "replay/compare_replay.json")
    # ---- 清单与打包
    lines = []
    for f in sorted(p for p in AR.rglob("*") if p.is_file()):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(AR)}")
    (AR / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    tgz = HERE / "jaxpbsa_1.3.0_paper_v0.6_archive.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(AR, arcname="jaxpbsa_1.3.0_paper_v0.6_archive")
    size = sum(p.stat().st_size for p in AR.rglob("*") if p.is_file())
    print(f"files {len(lines)}, {size / 1e6:.1f} MB uncompressed; {tgz.name} {tgz.stat().st_size / 1e6:.1f} MB; "
          f"sha256 {hashlib.sha256(tgz.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
