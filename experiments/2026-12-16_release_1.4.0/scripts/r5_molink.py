"""R5：1.4.0 的 molink 后端（export_for_molink + jaxpbsa.md.molink_adapter）与 PythonForce 后端（as_openmm_force）
在 CLN025 PBSA 偏置 MD 上的对照（设置同 experiments/2026-12-15_pbcv_speed/run_molink.py：fp32 PB 97³ h 0.5 Å、tol 1e-5、
MG、sdh、库仑参考态；平滑 SASA w 0.1 Å；偏置 lam·s，lam 0.1；起点 start_1.xml；CUDA mixed）。
    python r5_molink.py config  --out DIR          # 写 molink 适配器配置（CPU 即可）
    python r5_molink.py python  --out DIR --steps N # Engine.as_openmm_force（PythonForce + CustomCVForce "lam*s"）
    python r5_molink.py molink  --out DIR --steps N --model DIR/pbsa --module .. --pjrt ..   # JaxForce（进程内不 import jax）
    python r5_molink.py compare --out DIR
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
EXP = Path("/home/ruigengji/JAXPBSA/experiments")
sys.path.insert(0, str(EXP / "2026-12-15_pbcv_speed"))
import run_molink as RM  # noqa: E402  （不 import jax）
C = RM.C


def engine_and_system():
    import jax.numpy as jnp
    sys.path.insert(0, str(EXP / "2026-12-11_folded_pb_research"))
    import pbcv
    from jaxpbsa.engine import Engine, Grid, System
    from jaxpbsa.pb.single_state import SolveConfig
    prm, sysm, npep = RM.base()
    q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
    eng = Engine(pbcv.MODEL, Grid((-2.4,) * 3, (97,) * 3, 0.05), float(rad.max()) / 10,
                 SolveConfig(tol=1e-5, max_iter=20000, use_mg=True), dtype=jnp.float32)
    return eng, System.create(np.zeros((npep, 3), np.float32), q, rad / 10), npep, sysm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("config", "python", "molink", "compare"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--model", default=None)
    ap.add_argument("--module", default=None)
    ap.add_argument("--pjrt", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("config", "python"):
        import jaxpbsa                                         # 先从 PYTHONPATH（wheel 解包目录）导入，后面 pbcv 插入仓库根也不会换
        (out / f"jaxpbsa_file_{a.cmd}.txt").write_text(f"{jaxpbsa.__version__} {jaxpbsa.__file__}\n")
    if a.cmd == "config":
        eng, s, npep, sysm = engine_and_system()
        p = eng.export_for_molink(s, np.arange(npep), out / "config", n_total=sysm.getNumParticles(), lam=RM.LAM,
                                  quantity="pbsa", sa_w_nm=0.01)
        print(p)
    elif a.cmd == "python":
        eng, s, npep, sysm = engine_and_system()
        f = eng.as_openmm_force(s, np.arange(npep), quantity="pbsa", sa_w_nm=0.01, expression="lam*s",
                                global_parameters={"lam": RM.LAM})
        f.setForceGroup(1)
        sysm.addForce(f)
        ctx, integ = RM.context(sysm)
        from jaxpbsa.md.openmm import guard_of
        RM.run(ctx, integ, npep, a.steps, "python", out, {})
        g = guard_of(f)
        (out / "guard_python.json").write_text(json.dumps({"n_calls": g.n_calls, "n_invalid": g.n_invalid,
                                                           "n_held": g.n_held}) + "\n")
    elif a.cmd == "molink":
        from molink.jaxmlp.force import JaxForce
        prm, sysm, npep = RM.base()
        sysm.addForce(JaxForce(a.model, module=a.module, pjrt_plugin=a.pjrt, force_group=1))
        ctx, integ = RM.context(sysm)
        ctx.setParameter("lam", RM.LAM)
        RM.run(ctx, integ, npep, a.steps, "molink", out, {"model": a.model})
    else:
        Fp, Fm = np.load(out / "force0_python.npy"), np.load(out / "force0_molink.npy")
        F15 = np.load(EXP / "2026-12-15_pbcv_speed/out/force0_python.npy")
        r = {"rel_dF_molink_vs_python": float(np.linalg.norm(Fm - Fp) / np.linalg.norm(Fp)),
             "rel_dF_python_vs_1215_python": float(np.linalg.norm(Fp - F15) / np.linalg.norm(F15)),
             "cos": float((Fm * Fp).sum() / np.linalg.norm(Fm) / np.linalg.norm(Fp))}
        for t in ("python", "molink"):
            p = out / f"run_{t}.json"
            if p.exists():
                r[t] = json.loads(p.read_text())
        print(json.dumps(r, indent=1))
        (out / "molink_vs_python.json").write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
