#!/usr/bin/env python3
"""把 reduce 输出中受体 His73、His96 统一为 HIE（原协议 v2.1 §2.3，用户 2026-10-14 确认）。

reduce -HIS 在 BioEmu2 结构上给 His73 选了 HD1。这里：删 HD1；若无 HE2，在 NE2 上补 HE2，
方向 = NE2 处两条环键（CE1→NE2、CD2→NE2）单位向量之和，N–H 1.01 Å（ff14SB）。
reduce 原始输出另存为 reduced_<sid>.reduce_raw.pdb（只在第一次运行时保存，重跑不覆盖）。
openmm_dev python，只用 numpy。用法：fix_his_hie.py [样本 ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HIS = (73, 96)


def fix(path: Path) -> dict:
    raw = path.with_name(path.name.replace(".pdb", ".reduce_raw.pdb"))
    if not raw.exists():
        raw.write_text(path.read_text())
    lines = raw.read_text().splitlines()
    out, changes = [], []
    for r in HIS:
        pass
    by_res = {}
    for i, ln in enumerate(lines):
        if ln.startswith("ATOM") and ln[17:20] == "HIS" and ln[21] == "A" and int(ln[22:26]) in HIS:
            by_res.setdefault(int(ln[22:26]), {})[ln[12:16].strip()] = i
    drop, insert_after = set(), {}
    for r, at in by_res.items():
        if "HD1" in at:
            drop.add(at["HD1"])
            changes.append(f"A:HIS{r} remove HD1")
        if "HE2" not in at:
            x = lambda n: np.array([float(lines[at[n]][30:38]), float(lines[at[n]][38:46]), float(lines[at[n]][46:54])])
            ne2, ce1, cd2 = x("NE2"), x("CE1"), x("CD2")
            u = (ne2 - ce1) / np.linalg.norm(ne2 - ce1) + (ne2 - cd2) / np.linalg.norm(ne2 - cd2)
            h = ne2 + 1.01 * u / np.linalg.norm(u)
            src = lines[at["NE2"]]
            insert_after[at["NE2"]] = (src[:12] + " HE2" + src[16:30] + f"{h[0]:8.3f}{h[1]:8.3f}{h[2]:8.3f}"
                                       + src[54:76] + " H" + src[78:])
            changes.append(f"A:HIS{r} add HE2")
    for i, ln in enumerate(lines):
        if i in drop:
            continue
        out.append(ln)
        if i in insert_after:
            out.append(insert_after[i])
    path.write_text("\n".join(out) + "\n")
    return {"file": str(path), "raw": str(raw), "changes": changes}


def main():
    names = sys.argv[1:] or sorted(p.name for p in (HERE / "inputs/modeller_v21").iterdir() if p.is_dir())
    for name in names:
        d = HERE / "inputs/modeller_v21" / name
        rec = {}
        for sid in ("v2mb1", "v2mb2"):
            p = d / f"reduced_{sid}.pdb"
            if p.exists():
                rec[sid] = fix(p)
                print(name, sid, rec[sid]["changes"], flush=True)
        (d / "his_fix_record.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
