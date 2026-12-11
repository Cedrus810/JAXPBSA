"""focusing 补充归档：源码快照、输入、逐相位输出、作图与运行/重放入口，加 sha256 清单，打成 tar.gz。
只读源目录，只写 archive/ 与 tar.gz（archive/ 已存在则拒绝，避免覆盖）。

archive/
  src/jaxpbsa/   运行时 jaxpbsa 源码快照（去 __pycache__；含 functional/focus.py）
  tests/         test_v3_focus.py
  inputs/        S4 复合物 PQR 与方向、a6 18 帧 NPZ 与选帧 JSON（取自 R-1 归档 inputs/，同一份文件）
  outputs/       experiments/2026-12-07_interface_focus 与 2026-12-08_focus_p1 的 JSON/日志/README；
                 docs/paper_assets/v07_fig6_focus.*
  entries/       运行、汇总、作图、作业与重放脚本
  MANIFEST.sha256
"""
import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

ROOT = Path("/home/ruigengji/JAXPBSA")
HERE = Path(__file__).resolve().parent
AR = HERE / "archive"
TAG = ""

README = """# JAXPBSA 可微 focusing 归档（{name}）

解压后在本目录（含 src/、inputs/、outputs/、entries/）执行；需要 Python 3.12、jax（x64）、numpy、scipy、matplotlib。

    sha256sum -c MANIFEST.sha256
    # 1) 重画 Figure 8（只读 outputs/；CSV 应与 outputs/docs/paper_assets/v07_fig6_focus.csv 逐字节相同）
    python entries/scripts/build_paper_fig_focus.py --data-root outputs/experiments/2026-12-08_focus_p1 --out figs
    cmp figs/v07_fig6_focus.csv outputs/docs/paper_assets/v07_fig6_focus.csv
    # 2) 重放（GPU；jaxpbsa 从 src/ 导入，只读 inputs/）
    python -I entries/experiments/2026-12-09_focus_archive/replay_focus.py s4 --archive . --hf 0.125 --phases 2 \\
        --ref outputs/experiments/2026-12-08_focus_p1/p1_fulda/hf0.125.json --out replay_s4.json
    python -I entries/experiments/2026-12-09_focus_archive/replay_focus.py a6 --archive . --replica rep01 --phases 1 \\
        --ref outputs/experiments/2026-12-08_focus_p1/a6_fulda/a6_focus.json --out replay_a6.json
    # 3) focusing 单元测试
    PYTHONPATH=src python -m pytest -q tests/test_v3_focus.py
"""
R1 = ROOT / "experiments/2026-12-07_paper_r1/archive/inputs"


def cp(src, dst):
    dst = AR / dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    global AR, TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="版本后缀（如 v2）：写到 archive_<tag>/ 与 ..._<tag>.tar.gz，不覆盖旧版")
    a = ap.parse_args()
    if a.tag:
        TAG = "_" + a.tag
        AR = HERE / f"archive{TAG}"
    if AR.exists():
        raise SystemExit(f"{AR} 已存在；为避免覆盖，先确认再删")
    shutil.copytree(ROOT / "jaxpbsa", AR / "src/jaxpbsa", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    cp(ROOT / "tests/test_v3_focus.py", "tests/test_v3_focus.py")
    for n in ("s4_complex.pqr", "s4_complex_direction.npy", "a6_18frames.npz", "a6_frames.json"):
        cp(R1 / n, f"inputs/{n}")
    for d, pats in {"experiments/2026-12-07_interface_focus": ("README.md", "*.py", "*.sh", "*.zsh"),
                    "experiments/2026-12-07_interface_focus/p0_yayoi04": ("*.json", "*.log", "*.txt"),
                    "experiments/2026-12-07_interface_focus/p0b_fulda": ("*.json", "*.log", "*.txt"),
                    "experiments/2026-12-07_interface_focus/smoke_183": ("*.json", "*.log"),
                    "experiments/2026-12-08_focus_p1": ("README.md", "*.log", "*.o*"),
                    "experiments/2026-12-08_focus_p1/smoke_183": ("*.json", "*.log"),
                    "experiments/2026-12-08_focus_p1/p1_yayoi30": ("*.json", "*.log", "*.txt"),
                    "experiments/2026-12-08_focus_p1/p1_fulda": ("*.json", "*.log", "*.txt"),
                    "experiments/2026-12-08_focus_p1/p1_fulda_hc0.35": ("*.json", "*.log", "*.txt"),
                    "experiments/2026-12-08_focus_p1/a6_fulda": ("*.json", "*.log"),
                    "experiments/2026-12-08_focus_p1/sphere": ("*.json", "*.log", "*.txt"),
                    "experiments/2026-12-08_focus_p1/item3": ("*.json", "*.log"),
                    "experiments/2026-12-08_focus_p1/single": ("*.json", "*.log", "*.txt"),
                    "experiments/2026-12-09_focus_archive/replay": ("*.json", "*.log", "*.txt")}.items():
        for pat in pats:
            for f in sorted((ROOT / d).glob(pat)):
                if f.is_file():
                    cp(f, "outputs/" + str(f.relative_to(ROOT)))
    for f in sorted((ROOT / "docs/paper_assets").glob("v07_fig6_focus.*")):
        cp(f, "outputs/" + str(f.relative_to(ROOT)))
    for f in sorted((ROOT / "experiments/2026-12-08_focus_p1").glob("*.py")) + \
            sorted((ROOT / "experiments/2026-12-08_focus_p1").glob("*.sh")) + \
            sorted((ROOT / "experiments/2026-12-08_focus_p1").glob("*.zsh")):
        cp(f, "entries/" + str(f.relative_to(ROOT)))
    for p in ("scripts/build_paper_fig_focus.py", "experiments/2026-12-09_focus_archive/replay_focus.py",
              "experiments/2026-12-09_focus_archive/make_archive_focus.py"):
        cp(ROOT / p, "entries/" + p)
    name = f"jaxpbsa_focus_2026-12-09_archive{TAG}"
    (AR / "README.md").write_text(README.format(name=name))
    lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(AR)}"
             for f in sorted(p for p in AR.rglob("*") if p.is_file())]
    (AR / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    tgz = HERE / f"{name}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(AR, arcname=name)
    size = sum(p.stat().st_size for p in AR.rglob("*") if p.is_file())
    print(f"files {len(lines)}, {size / 1e6:.1f} MB uncompressed; {tgz.name} {tgz.stat().st_size / 1e6:.1f} MB; "
          f"sha256 {hashlib.sha256(tgz.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
