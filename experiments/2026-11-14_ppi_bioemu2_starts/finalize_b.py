#!/usr/bin/env python3
"""原包 finalize_allh_models.py 的 finalize() 原样运行，只把 PACKET 指向本包（同 v21mx1 的 finalize_x.py）。
检查：ff14SB 原子名、CA 手性/ω、HA 方向、重原子与导出的 heavy_v2mbN.pdb 相同（reduce 不动重原子）、非键冲突。
openmm_dev python（只用 numpy + XML）。"""
import importlib.util, json, sys
from pathlib import Path
NEW = Path(__file__).resolve().parent
SRC = NEW.parents[0] / "2026-10-11_public_data_execution_packet/scripts/finalize_allh_models.py"
spec = importlib.util.spec_from_file_location("fin", SRC); fin = importlib.util.module_from_spec(spec); spec.loader.exec_module(fin)
fin.PACKET = NEW
tmpl = fin.ff_templates()
ok = True
names = sys.argv[1:] or ["PMI", "PMI-L10A", "T1L_L10A", "A4L_L10A", "N8A_L10A", "S11M_L10A", "P12Q_L10A", "PMI-M4"]
for name in names:
    rp = NEW / "inputs/modeller_v21" / name / "finalize_record.json"
    rec = {"finalize_source": str(SRC)}
    for sid in ("v2mb1", "v2mb2"):
        r = fin.finalize(name, sid, tmpl)
        rec[sid] = r
        ok &= r["passed"]
        print(name, sid, json.dumps({k: r[k] for k in ("passed", "n_atoms", "ha_worst_deg", "max_heavy_dev_vs_start_A", "closest_nonbonded", "failures")}), flush=True)
    rp.write_text(json.dumps(rec, indent=2) + "\n")
sys.exit(0 if ok else 1)
