"""一维平滑球参考的实测脚本；函数本体在 jaxpbsa/diagnostics/radial.py。"""
import json

from jaxpbsa.diagnostics.radial import energy, kirkwood

if __name__ == "__main__":
    out = {}
    ws = [0.3, 0.2, 0.15, 0.1, 0.075, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002]
    for name, s in (("born", 0.0), ("kirkwood_s1", 1.0)):
        ana = kirkwood(1.0, 78.54, 2.0, s)
        rows = {f"{w}": energy(2.0, w, s) for w in ws}
        out[name] = {"analytic_sharp": ana, "smoothed": rows}
        print(name, "analytic", ana)
        for w, e in rows.items():
            print(f"  w={w:>6s}  E={e:.6f}  bias={e - ana:+.6f}  rel={(e - ana) / abs(ana):+.4%}")
    json.dump(out, open("radial_reference.json", "w"), indent=1)
