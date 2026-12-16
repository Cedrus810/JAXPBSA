#!/usr/bin/env python3
"""可微 PB 作为 CV 进入 OpenMM 哈密顿量：冒烟（183，2026-12-11）。

用户 2026-12-11 原话："183 全都是183 。只剩折叠蛋白第 2 步的 PB 计算， 不是你理解的 我说的 pb 就是 pb可微
然后丢到 cv里面这样成为汉弥敦量"。

做法：openmm.PythonForce 每次调用用 JAX 求蛋白的 CV 值 s 与 ∇s（隐式微分），作为 CustomCVForce 的集体变量；
偏置 V = ½k(s − s0)² 由 OpenMM 按链式法则给力，于是 PB 项进入哈密顿量 H = H_ff14SB/TIP3P + V(s(R))。

CV（只用蛋白原子，溶剂与离子不进 PB）：
  urf : s = U_RF(R)，蛋白反应场能（ε 1/78.54、0.15 M 线性盐、spl4 电荷与表面 w 0.3 Å、溶剂 sdh 边界、参考库仑边界；
        单网格 h 0.5 Å，jaxpbsa.functional.focus.make_single_grid_energy），kJ/mol。
  chi : s = χ(R) = δqᵀ∇_q U_RF，δq 在 Asp189 上：OD1 −0.5 e、OD2 −0.5 e、CG +1.0 e（净零，两氧对称），kJ/mol；
        力需要电荷–坐标混合二阶导（grad of jvp，经隐式微分）。
网格跟随：坐标先减去蛋白原子几何中心再放到固定网格中心（可微平移，∇s 之和为零）；转动不去除。
网格按起始构象定尺：包围盒半长 + padding 15 Å。

检查（每个状态）：
  1. Context 里的 CV 值与直接 JAX 值；
  2. 偏置能沿随机方向的中心差分与 −F·d（只含 CustomCVForce 的力组）；
  3. 单次 s 与 ∇s 的耗时（fp64 / fp32）；
  4. 短 MD（E，fp32，urf）：每步都算 PB 偏置，记录 s、偏置能、每步耗时、求解状态。

    python pbcv.py --out pbcv_smoke/smoke.json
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

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import openmm as mm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as u  # noqa: E402
from jaxpbsa.autodiff.envelope import make_energy_force  # noqa: E402
from jaxpbsa.functional.focus import make_single_grid_energy  # noqa: E402
from jaxpbsa.functional.model import LinearSalt, PBModel  # noqa: E402
from jaxpbsa.openmm_io import assign_radii, extract_nonbonded  # noqa: E402
from jaxpbsa.pb.grid import GridSpec, make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

KJ = 4.184
MODEL = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")
CV_GROUP = 5


def load(state):
    d = HERE / "prep" / state
    prm = app.AmberPrmtopFile(str(d / "system.prmtop"))
    crd = app.AmberInpcrdFile(str(d / "system.rst7"))
    nprot = json.loads((d / "prep_record.json").read_text())["n_protein_atoms"]
    return prm, crd, nprot


def protein_params(prm, nprot):
    sysm = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    idx = np.arange(nprot)
    q = np.asarray(extract_nonbonded(sysm).charge)[idx]
    rad = np.asarray(assign_radii(prm.topology, "mbondi2", atom_indices=idx))[idx]
    atoms = list(prm.topology.atoms())
    res = [r for r in prm.topology.residues()]
    # chain B residue 189: heavy.pdb order + ACE (chain A start) + NME (chain A end)
    heavy = [ln for ln in (HERE / "modeller/E/heavy.pdb").read_text().splitlines() if ln.startswith("ATOM")]
    keys = []
    for ln in heavy:
        k = (ln[21], ln[22:27].strip())
        if not keys or keys[-1] != k:
            keys.append(k)
    ri = keys.index(("B", "189")) + 2
    asp = res[ri]
    if asp.name != "ASP":
        raise SystemExit(f"residue {ri} is {asp.name}, expected ASP")
    dq = np.zeros(nprot)
    for a in asp.atoms():
        dq[a.index] = {"OD1": -0.5, "OD2": -0.5, "CG": 1.0}.get(a.name, 0.0)
    assert abs(dq.sum()) < 1e-12 and np.count_nonzero(dq) == 3
    return sysm, q, rad, dq, dict(asp189_residue_index=ri, asp189_atoms=[int(i) for i in np.nonzero(dq)[0]],
                                  protein_charge=float(q.sum()))


class PBCV:
    def __init__(self, pos0_A, q, rad, dq, h=0.5, padding=15.0, tol=1e-8, dtype=jnp.float64, cubic=False, grid=None):
        """grid: 显式 GridSpec（2026-12-11 CLN025 提速：边长取 2^k·m+1 对多重网格友好）；给了就不按 pos0 定尺。"""
        self.dtype = dtype
        if grid is None:
            c = pos0_A - pos0_A.mean(0)
            g = make_grid(c[None], h, padding=padding, cubic=cubic)
        else:
            g = grid
        self.grid = GridSpec(tuple(g.origin), tuple(g.shape), g.h)
        self.center = np.asarray(g.origin) + 0.5 * (np.asarray(g.shape) - 1) * g.h
        cfg = SolveConfig(tol=tol, max_iter=20000, use_mg=True)
        ef = make_energy_force(MODEL, self.grid, float(rad.max()), cfg, reference_boundary="coulomb")
        E = make_single_grid_energy(MODEL, self.grid, float(rad.max()), cfg, with_info=True)
        qj, rj, dqj = (jnp.asarray(x, dtype) for x in (q, rad, dq))
        cen = jnp.asarray(self.center, dtype)

        def place(x):
            return x - jnp.mean(x, axis=0) + cen

        @jax.jit
        def urf_vg(x):
            # 包络定理（2 次前向求解，无伴随 PCG）：能量 U = ΔJ* − ΔW_out（与论文 §2.3 一致），
            # place(x) = x − mean(x) + cen 的 VJP 即减去力均值（总力为零）。
            out = ef(place(x), qj, rj)
            e = out["energy_kcal_mol"] * KJ
            g_placed = -out["force_kcal_mol_A"] * KJ
            g = g_placed - jnp.mean(g_placed, axis=0)
            info = {
                "coarse_solvent": {"status": out["status_solvent"], "relres": out["relres_solvent"],
                                   "iters": out["iters_solvent"]},
                "coarse_ref": {"status": out["status_ref"], "relres": out["relres_ref"],
                               "iters": out["iters_ref"]},
                "grad_valid": out["grad_valid"],
            }
            return (e, info), g

        def chi(x):
            def eq(qq):
                return E(place(x), qq, rj)[0]
            _, d = jax.jvp(eq, (qj,), (dqj,))
            return d * KJ, {}

        self.fns = {"urf": urf_vg, "chi": jax.jit(jax.value_and_grad(chi, has_aux=True))}

    def __call__(self, name, pos_A):
        (s, info), g = self.fns[name](jnp.asarray(pos_A, self.dtype))
        return float(s), np.asarray(g, np.float64), {k: {kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict)
                                                       else float(v) for k, v in info.items()}


_ACTIVE = {}   # PythonForce 的函数必须能 pickle（CustomCVForce 建内层 Context 时会序列化），所以用顶层函数 + 全局表


def pb_compute(state):
    a = _ACTIVE
    t = time.perf_counter()
    pos = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    s, g, info = a["cvf"](a["name"], pos[:a["nprot"]] * 10.0)
    s -= a["offset"]                               # CV 以起始值为零点：OpenMM 单/混合精度下大数值会丢有效位
    f = np.zeros((pos.shape[0], 3))
    f[:a["nprot"]] = -g * 10.0                     # kJ/mol/Å -> kJ/mol/nm
    log = a["log"]
    log["calls"] += 1
    log["seconds"] += time.perf_counter() - t
    log["last_info"] = info
    # 诊断（2026-12-12/13）：区分 NaN 与 Inf，只记录不拦截
    fin = np.isfinite(f)
    fmax = float(np.abs(f[fin]).max()) if fin.any() else None
    if not (np.isfinite(s) and fin.all() and fmax < 1e5):          # 非有限或 > 1e5 kJ/mol/nm 的力都记一笔
        x = pos[:a["nprot"]]
        print(json.dumps({"pb_nonfinite": True, "call": log["calls"], "s_finite": bool(np.isfinite(s)),
                          "n_nonfinite_force_atoms": int((~fin.all(1)).sum()),
                          "n_nan": int(np.isnan(f).sum()), "n_inf": int(np.isinf(f).sum()),
                          "fmax_finite_kJ_nm": fmax,
                          "positions_finite": bool(np.isfinite(x).all()),
                          "extent_A": (10 * (x.max(0) - x.min(0))).tolist() if np.isfinite(x).all() else None,
                          "info": info}), file=sys.stderr, flush=True)
    return s, f


_GUARD = {}


def pb_compute_guarded(state):
    """pb_compute 的带失败策略版本（2026-12-16 第一阶段任务 6）：用 jaxpbsa.md.GuardedEvaluator 包住 cvf，
    失败步默认沿用上一次有效的 s 与力（policy 由 _ACTIVE["guard_policy"] 给，缺省 "hold"），不再把 inf 力送入积分器。
    计数写进 log["n_invalid"]、log["n_held"]。原 pb_compute 不变（已有实验可复现）。用法：PythonForce(pbcv.pb_compute_guarded)。"""
    from jaxpbsa.md import GuardedEvaluator
    a = _ACTIVE
    # 复用键 = 本 context 的 log 字典（make_context 每次新建）+ cvf + name + policy；
    # 此前只看 cvf，换 context 后 hold 会沿用上一个 context 的有效值（第二阶段 T0.7，2026-12-16）
    key = (id(a.get("log")), id(a.get("cvf")), a.get("name"), a.get("guard_policy", "hold"))
    if _GUARD.get("key") != key or _GUARD.get("log") is not a.get("log"):
        _GUARD.update(key=key, log=a.get("log"), g=GuardedEvaluator(lambda x: a["cvf"](a["name"], x),
                                                                    policy=a.get("guard_policy", "hold")))
    g = _GUARD["g"]
    t = time.perf_counter()
    pos = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    s, grad, ok = g(pos[:a["nprot"]] * 10.0)
    s -= a["offset"]
    f = np.zeros((pos.shape[0], 3))
    f[:a["nprot"]] = -grad * 10.0                  # kJ/mol/Å -> kJ/mol/nm
    log = a["log"]
    log["calls"] += 1
    log["seconds"] += time.perf_counter() - t
    log["n_invalid"], log["n_held"] = g.n_invalid, g.n_held
    if not ok:
        print(json.dumps({"pb_invalid_guarded": True, "call": log["calls"], "policy": g.policy,
                          "info": {k: (v if isinstance(v, (int, float, bool, str)) else str(v))
                                   for k, v in (g.last_invalid_info or {}).items()}}), file=sys.stderr, flush=True)
    return s, f


def make_context(prm, crd, sysm, nprot, cvf, name, k, s0, dt_fs=2.0, platform_name="CUDA", precision="mixed",
                 offset=0.0):
    """s0 与 Context 里的 CV 值都是相对 offset 的差值。"""
    log = {"calls": 0, "seconds": 0.0, "last_info": None}
    _ACTIVE.clear()
    _ACTIVE.update(cvf=cvf, name=name, nprot=nprot, log=log, offset=offset)
    pyf = mm.PythonForce(pb_compute)
    cv = mm.CustomCVForce("0.5*k*(s-s0)^2")
    cv.addGlobalParameter("k", k)
    cv.addGlobalParameter("s0", s0)
    cv.addCollectiveVariable("s", pyf)
    cv.setForceGroup(CV_GROUP)
    sysm = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(sysm))
    sysm.addForce(cv)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1.0 / u.picosecond, dt_fs * u.femtosecond)
    ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName(platform_name), {"Precision": precision})
    ctx.setPositions(crd.positions)
    if crd.boxVectors is not None:
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
    return ctx, integ, cv, log


def bias_energy(ctx):
    return ctx.getState(getEnergy=True, groups={CV_GROUP}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--md-steps", type=int, default=500)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {"argv": sys.argv, "host": platform.node(), "device": str(jax.devices()[0]), "openmm": mm.__version__,
           "jax": jax.__version__, "model": "spl4/spl4 w0.3 eps1/78.54 0.15M sdh, coulomb ref, single grid h0.5, pad 15",
           "states": {}}
    rng = np.random.default_rng(7)
    cvfs = {}
    for st in ("E", "Estar"):
        prm, crd, nprot = load(st)
        sysm, q, rad, dq, meta = protein_params(prm, nprot)
        # minimise without bias first (tleap H-H contacts), then use that structure
        integ = mm.VerletIntegrator(1 * u.femtosecond)
        ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName("CUDA"))
        ctx.setPositions(crd.positions)
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 2000)
        pos_min = ctx.getState(getPositions=True).getPositions(asNumpy=True)
        del ctx, integ

        class Crd:
            positions = pos_min
            boxVectors = crd.boxVectors
        x0 = pos_min.value_in_unit(u.nanometer)[:nprot] * 10.0
        cv64 = PBCV(x0, q, rad, dq, dtype=jnp.float64, tol=1e-8)
        cv32 = PBCV(x0, q, rad, dq, dtype=jnp.float32, tol=1e-5)
        cvfs[st] = (prm, Crd, sysm, nprot, cv32)
        r = dict(meta, grid_shape=list(cv64.grid.shape), n_protein_atoms=nprot)
        for name in ("urf", "chi"):
            rr = {}
            for tag, cvf in (("fp64", cv64), ("fp32", cv32)):
                t0 = time.perf_counter()
                s, g, info = cvf(name, x0)
                first = time.perf_counter() - t0
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    cvf(name, x0)
                    ts.append(time.perf_counter() - t0)
                rr[tag] = dict(s=s, grad_norm=float(np.linalg.norm(g)), grad_sum=np.asarray(g.sum(0)).tolist(),
                               first_call_s=first, steady_s=float(np.median(ts)), info=info)
            s64 = rr["fp64"]["s"]
            # Context check (fp64 CV, double-precision Context, k = 1, s0 = -1 relative to s -> F = -grad s)
            ctx, integ, cv, log = make_context(prm, Crd, sysm, nprot, cv64, name, k=1.0, s0=-1.0, precision="double",
                                               offset=s64)
            vals = cv.getCollectiveVariableValues(ctx)
            st_ = ctx.getState(getForces=True, groups={CV_GROUP})
            F = st_.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
            d = np.zeros_like(F)
            d[:nprot] = rng.normal(size=(nprot, 3))
            d /= np.linalg.norm(d)
            fd = []
            pos = np.asarray(Crd.positions.value_in_unit(u.nanometer))
            for delta in (1e-3, 1e-4, 1e-5):
                ctx.setPositions((pos + delta * d) * u.nanometer)
                ep = bias_energy(ctx)
                ctx.setPositions((pos - delta * d) * u.nanometer)
                em = bias_energy(ctx)
                fd.append(dict(delta_nm=delta, fd=(ep - em) / (2 * delta), minus_F_dot_d=float(-(F * d).sum())))
            rr["context"] = dict(cv_value=float(vals[0]) + s64, direct=s64, bias_fd=fd)
            del ctx, integ
            r[name] = rr
            print(st, name, json.dumps({k: (v["s"], v["steady_s"]) if k.startswith("fp") else v for k, v in rr.items()}),
                  flush=True)
        res["states"][st] = r
        json.dump(res, open(out, "w"), indent=1)

    # MD smoke on E: fp32 urf CV, s0 = U_RF(E*), k gives 5 kT at start
    sE, sS = res["states"]["E"]["urf"]["fp32"]["s"], res["states"]["Estar"]["urf"]["fp32"]["s"]
    kT = 0.0083144626 * 300
    k = 2 * 5 * kT / (sE - sS) ** 2
    prm, Crd, sysm, nprot, cv32 = cvfs["E"]
    ctx, integ, cv, log = make_context(prm, Crd, sysm, nprot, cv32, "urf", k=k, s0=sS - sE, offset=sE)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 11)
    traj = []
    t0 = time.perf_counter()
    for i in range(a.md_steps // 50):
        integ.step(50)
        s = float(cv.getCollectiveVariableValues(ctx)[0]) + sE
        e = bias_energy(ctx)
        traj.append(dict(step=(i + 1) * 50, s=s, bias=e, ok=bool(np.isfinite(s) and np.isfinite(e)), info=log["last_info"]))
        print(traj[-1], flush=True)
    wall = time.perf_counter() - t0
    res["md"] = dict(state="E", cv="urf", precision="fp32", k=k, s0=sS, s_start=sE, dt_fs=2.0, steps=a.md_steps,
                     wall_s=wall, s_per_step=wall / a.md_steps, pyforce_calls=log["calls"],
                     pyforce_seconds=log["seconds"], ns_per_day=a.md_steps * 2e-6 / (wall / 86400), traj=traj)
    json.dump(res, open(out, "w"), indent=1)
    print({k2: v for k2, v in res["md"].items() if k2 != "traj"})


if __name__ == "__main__":
    main()
