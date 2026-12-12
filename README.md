# JAXPBSA

[**中文 →**](README.zh.md)

Electrostatics in JAX, on CPU or GPU. Package version **1.3.0**. Three layers share one
PB core and build on each other:

| layer | package | what it is for | units |
|---|---|---|---|
| **Differentiable engine** (3.0) | `jaxpbsa.engine` | energies, forces, HVPs and model-parameter gradients through the PB solution | nm, e, kJ/mol |
| **APBS-compatible PB core** (2.0) | `jaxpbsa.pb`, `jaxpbsa.apbs` | single-state Poisson / LPB / NPB solves and forces, checked against APBS 3.4.1 | Å, e, kT or kcal/mol |
| **MM/PBSA** (1.0) | `jaxpbsa.online`, `jaxpbsa.mm`, `jaxpbsa.sa` | offline and online ΔG_MM/PBSA on OpenMM trajectories | Å, kcal/mol |

The 2.0 and 1.0 APIs and defaults are unchanged by 3.0; the three layers differ in units
and energy definition, so their numbers are not interchangeable (see
[Migration](#moving-between-layers)).

**Status: research code.** Every measured number is in [`RESULTS.md`](./RESULTS.md) with
the machine it was measured on.

## 1. Differentiable engine (`jaxpbsa.engine`)

```python
import jax
import numpy as np
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

system = System.create(positions=np.array([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]]),   # nm
                       charges=[1.0, -0.6], radii=[0.18, 0.16])                   # e, nm
grid = Grid(origin_nm=(-0.8, -0.8, -0.8), shape=(33, 33, 33), spacing_nm=0.05)
model = pb_model(eps_in=2.0, eps_out=78.54, salt_molar=0.15, boundary="sdh")       # linear PB
# nonlinear: pb_model(2.0, ions=((1, 0.15), (-1, 0.15)), boundary="zero")
engine = Engine(model, grid, max_radius_nm=0.18, solver=SolveConfig(tol=1e-8, max_iter=20000))

out = engine.energy_and_forces(system)    # E, forces, dE/dq, dE/dradii, grad_valid, status
hv = engine.hvp(system, np.ones((2, 3)))  # Hessian-vector product; leading batch allowed
e = engine.energy(system)                 # same energy, differentiable with jax.grad
```

- **Energy** is the two-state reaction-field energy `U = ΔJ* − ΔW_out` (solvated minus
  reference state, with the exterior field energy of the boundary model included).
- **Forces** use the envelope theorem: two solves per call. `jax.grad(engine.energy)` goes
  through the implicit solution and agrees to 1e-11.
- **Model-parameter gradients** (`engine.parameter_gradients`): dE/dε_in, dE/dε_out,
  dE/d salt, dE/dw, dE/d ion radius, dE/dT (linear PB), dE/dc per ion (nonlinear PB).
- **Failure is a value, not an exception**: `grad_valid=False` plus a status code
  (`jaxpbsa.engine.result`). Call `raise_if_failed` for strict mode.
- **Diagnostics** (report only): `engine.capabilities()`, `precision()`, `hvp_report`,
  `energy_grad_report`, `eggbox_report`, `error_report`.
- When you pass your own `SolveConfig`, set `use_mg=True`; the 2.0 default is Jacobi and is
  5–6× slower on large grids.

| capability | condition |
|---|---|
| energy | all models |
| forces, parameter gradients, JVP, VJP | charge mapping and surface at least C¹ (`spl2`/`spl4`) |
| HVP | `spl4` charge mapping and `spl4` surface |
| batched | `engine.energy_and_forces_batch`, per-sample status |
| periodic PB | not implemented (use `ParticleEngine` for periodic particle electrostatics) |

Also in this layer, with the same implicit differentiation:

- `jaxpbsa.particle` — open-boundary Coulomb, Ewald reference, smooth PME, cell gradients;
  agrees with OpenMM 8.5.2 to 5e-10 in energy. Public wrapper: `ParticleEngine`.
- `jaxpbsa.polarization` — QEq and induced dipoles from one quadratic functional, with
  group charge constraints and Thole damping. Public wrapper: `PolarizationEngine`.
- `jaxpbsa.functional.focus` — two-level focusing energy (`make_focus_energy`) for
  interface derivatives at a fine grid step.
- `jaxpbsa.response`, `jaxpbsa.paths`, `jaxpbsa.inverse` — response operator, alchemical
  path derivatives, charge/radius fitting.

**Known limit: grid artefacts (egg-box).** Spurious forces come almost entirely from the
dielectric surface. At the default h = 0.05 nm, w = 0.03 nm they reach several hundred
kJ/mol/nm on a 12-atom cluster, so the default grid is for energies, not forces. Measure
them on your own system with `engine.eggbox_report`.

Full usage, energy definition and limits: [`docs/JAXPBSA_3_0_USAGE.md`](./docs/JAXPBSA_3_0_USAGE.md).

## 2. APBS-compatible PB core (`jaxpbsa.pb`, `jaxpbsa.apbs`)

Run an APBS legacy-format input file:

```bash
python -m jaxpbsa.apbs INPUT [--out DIR] [--fp32]
```

Supported and checked against APBS 3.4.1: `mg-manual`, `mg-auto`, `mg-dummy`; `lpbe`,
`npbe` with a general ion composition; `srfm mol`/`smol`/`spl2`/`spl4`; `bcfl`
zero/sdh/mdh/focus/map; `ion`; `chgm spl0`/`spl2`/`spl4`; `calcenergy comps`; `calcforce`;
`APOLAR`; `read parm flat`; `write` of `atompot`, dielectric, ion-accessibility and
derived maps (`lap`, `edens`, `ndens`, `qdens`, `smol`, `sspl`, `vdw`, `ivdw`); and the
matching `PRINT` statements. Anything outside this list is rejected with a message naming
the unsupported options. Across the validated cases the potential agrees with APBS to
about 1e-6 of its peak and energies to about 1e-3 kT; per-feature tolerances are in
RESULTS §24–§32.

From Python:

```python
from jaxpbsa.pb import PBParams, TripletSolver, make_frame_solver, make_grid

g  = make_grid(d["positions_A"][None], h=0.5, padding=20.0)
sv = make_frame_solver(g, d["radii"], PBParams(precond="auto"))
sv(coords, q, radii)                      # one frame, one species (u_prev= for warm start)

tri = TripletSolver(traj, masses, d["radii"], d["receptor_idx"], d["ligand_idx"])
tri(coords, q)                            # ΔG_PB = G_C − G_R − G_L (+ margin_A)
```

- `pb.single_state` (`PBProblem`, `SolveConfig`, `solve_state`) solves one state with
  PCG, MG-PCG, DST or Newton; `solve_state_diff` adds implicit gradients.
- `pb.forces` (`make_force_solver`) gives coordinate forces for gaussian + spl2/spl4
  surfaces; `components=True` returns the APBS qf/db/ib/bc split.
- `pb.batch` (`plan_batches`, `solve_potential_batch`) groups many molecules so that one
  compilation serves them all.
- `pb.preconditioners` offers Jacobi, geometric multigrid, Chebyshev and DST
  preconditioners.
- `formats` reads and writes PQR and ASCII OpenDX.

Feature list and acceptance: [`docs/JAXPBSA_2_0_APBS_FEATURES.md`](./docs/JAXPBSA_2_0_APBS_FEATURES.md);
state and test records: [`docs/JAXPBSA_2_0_STATE.md`](./docs/JAXPBSA_2_0_STATE.md).

## 3. MM/PBSA (`jaxpbsa.online`, `jaxpbsa.mm`, `jaxpbsa.sa`)

```
ΔG_MM/PBSA  =  ΔE_MM  +  ΔG_PB  +  ΔG_SA          (−TΔS out of scope)
                 │         │         │
       receptor–ligand   linear PB   γ·SASA + β
       Coulomb + LJ      solver
```

Scored on the binary-SES surface with asymmetric grids (complex and receptor at h = 0.5,
ligand in its own tight h = 0.25 box), every frame recentred on its mass-weighted
centroid. Validated against Amber `MMPBSA.py` on the same frames of **S4** (Src SH2 +
phosphotyrosyl peptide, 1835 atoms; 20 frames over 10 ns):

| term | MMPBSA.py | jaxpbsa | Δ |
|---|---|---|---|
| ΔE_coul (R–L) | −826.83 | −826.86 | 3.5e-5 rel |
| ΔE_LJ (R–L) | −44.66 | −44.66 | 4.4e-5 rel |
| **ΔG_PB** | **780.52** | **784.85** | **+0.55%** |
| **ΔG_SA** | −5.79 | −5.78 | 2.6e-4 rel |
| **ΔG_MM/PBSA** | **−96.75** | **−92.45** | +4.30 |

On 1YCR (MDM2–p53) the same defaults give ΔG_PB 284.25 vs 292.66 (−2.9%). The remaining
few percent are not decomposed (RESULTS §18.8); they sit in the isolated-ligand solve,
which is why the ligand gets its own grid.

**Offline.** Prepare the system once with `scripts/prep_*.py`; everything downstream
reads the pinned artifact, never a force field:

```python
from jaxpbsa.openmm_io import load_canonical

d = load_canonical()                      # verifies sha256 on load
```

**Online**: ΔG(t) while the MD runs, on the same GPU.

```python
import jaxpbsa
from jaxpbsa.online import OnlineMMPBSA, PBSAReporter

jaxpbsa.enable_compilation_cache()

az = OnlineMMPBSA(system, topology,
                  solute_idx,             # global indices into the solvated system
                  ligand_local_idx,       # local indices after the solute slice
                  ref_coords_A,           # warm-up frame (runs the self-check)
                  pilot_coords_A=pilot)   # [T,N_solute,3] Å: sizes the grid

sim.reporters.append(PBSAReporter(az, interval_steps=10000, solute_idx=solute_idx,
                                  out_csv="pbsa.csv"))
```

The grid is sized from the pilot frames (or an explicit `fluctuation_allowance=`); a
single frame under-sizes S4 by 3.79 Å. When MD and PBSA share one GPU, set
`export XLA_PYTHON_CLIENT_PREALLOCATE=false` before OpenMM creates its CUDA context.
For background analysis on the same GPU use `jaxpbsa.online_async.AsyncPBSAReporter`,
which runs the analyzer in a persistent worker; setup, backlog handling and the measured
MD overhead are in [`docs/ONLINE_SCHEDULING.md`](./docs/ONLINE_SCHEDULING.md). Design
notes: [`ONLINE_PLAN.md`](./ONLINE_PLAN.md).

## Moving between layers

- **Units.** 3.0 uses nm, e, kJ/mol. 2.0 and 1.0 use Å, e, and kT (2.0) or kcal/mol (1.0).
  `System.from_angstrom(...)` converts 2.0 inputs for the engine.
- **Energy.** 3.0 reports the two-state `U = ΔJ* − ΔW_out`; 2.0 reports APBS single-state
  quantities such as ½ρᵀu. They differ by O(h) and cannot be compared bit for bit.
- **Surfaces.** 3.0 accepts only `spl2`/`spl4`. The binary, fraction and gaussian
  surfaces, and the 1.0 scoring path, are not connected to the engine.
- **Solver defaults.** `Engine` uses MG and solves the reference state by DST; the 2.0
  `SolveConfig` default is Jacobi.

## Installation

Requires Python ≥ 3.10. Runtime dependencies are `numpy`, `jax` and `scipy`; OpenMM and
mdtraj are needed for the online mode and system prep:

```bash
pip install -e ".[openmm,traj,test]"
# JAX CUDA wheel per https://jax.readthedocs.io (e.g. pip install -U "jax[cuda]")
```

`import jaxpbsa` enables `jax_enable_x64`, because the reductions need fp64. The only
tested combination is Python 3.12.13, jax/jaxlib 0.10.2, numpy 2.4.6, scipy 1.18.1,
OpenMM 8.5.2, mdtraj 1.11.1 ([USAGE §9](./docs/JAXPBSA_3_0_USAGE.md)); other versions
are not promised.

## Tests

The full suite needs the untracked `data/prepared/`, the frozen problem sets under
`experiments/` and a local APBS 3.4.1, so it cannot run on hosted CI. Before a release:

```bash
bash scripts/ci_local.sh     # 2.0 regression (27 files) + 3.0 suite tests/test_v3_*.py
```

Last recorded: 2.0 regression 258 passed; 3.0 suite 106 passed, 1 skipped
(`experiments/2026-12-06_ci/summary.txt`).

## Performance

Differentiable engine, RTX 5090, `scripts/benchmark_v3.py` (energy + forces / HVP):

| system | grid | fp64 | fp32 | peak memory fp64 / fp32 |
|---|---|---|---|---|
| dipole | 33³ | 3.0 / 5.5 ms | 1.8 / 3.3 ms | 0.21 / 1.03 GB |
| S4 ligand (180 atoms) | 97³ | 12.4 / 30.5 ms | 3.8 / 7.6 ms | 0.69 / 1.05 GB |
| S4 complex (1835 atoms) | 161×161×193 | 114.5 / 245 ms | 19.3 / 42.4 ms | 5.24 / 2.07 GB |

fp32 differs from fp64 by ≤ 2.2e-6 in energy and ≤ 2.7e-5 in force (relative to the
largest force), which is far below the grid discretisation error.

MM/PBSA scoring path:

| measurement | number | notes |
|---|---|---|
| single-species PB solve, end-to-end | 68.3 ms (2080 Ti) / 29.0 ms (5080) | S4, h = 0.5, fp32; bit-identical results |
| full ΔG_PB (C + R + L) | ~210 ms/frame (2080 Ti) | asymmetric defaults, trajectory frames |
| online end-to-end incl. MD on one GPU | 128.7 ms/frame (5080) | RESULTS §18.15 |
| vs Amber `MMPBSA.py` | 17.9× in the online/latency regime | parity in throughput only when Amber gets all 40 cores (§13) |

The scoring path keeps fp32 arrays with fp64 reductions and gives bit-identical ΔG_PB
(+885.405), iteration counts and residuals on a 2080 Ti and a 5080 (RESULTS §0.2). Do not
quote a "26×" speedup: it compares against `MMPBSA.py` on a single core, which is not how
anyone runs it (§13).

## Layout

```
jaxpbsa/
  engine/        Engine, Grid, System, pb_model, status codes (3.0 public API)
  functional/    discretisation, energy terms, PBModel, surfaces, focusing
  autodiff/      envelope forces, implicit solve, HVP, parameter gradients
  particle/      Coulomb, Ewald reference, PME, neighbour lists, cell gradients
  polarization/  QEq, induced dipoles, periodic QEq, QEq + PB
  response/ paths/ inverse/ diagnostics/
  pb/            single-state core, surfaces, operator, PCG, multigrid, DST, forces,
                 boundary, focus, batch, energies (LPB + NPB)
  apbs/          APBS input, maps, run entry, APOLAR, derived fields
  formats/       PQR, ASCII OpenDX, flat parameter files
  mm/ sa/        receptor–ligand Coulomb + LJ cross terms; Shrake–Rupley SASA
  openmm_io/     parameter extraction, radii, load_canonical
  online.py online_async.py   online entry, sync and async reporters
scripts/
  prep_s4.py, prep_1ycr.py, prep_pdb25.py   system prep → pinned artifacts
  benchmark.py, benchmark_v3.py, profile_stages.py, profile_pb2.py   benchmarks
  apbs_compare.py, crl.py, validate_mmpbsa.py   side-by-side vs APBS / MMPBSA.py
  ci_local.sh
data/prepared/
  S4_complex.cif + S4_system.xml + S4_meta.json   pinned canonical artifact (sha256)
```

System preparation (`prep_*.py`) is a one-shot converter: broken PDB records, force
fields and hydrogen placement are its problem and nobody else's. The artifact is pinned
rather than re-derived because `Modeller.addHydrogens` is not deterministic across
OpenMM versions; two runs once differed by RMSD 0.78 Å, enough to move G_PB by
54 kcal/mol.

## Documentation

- [`RESULTS.md`](./RESULTS.md) — every measurement; machine-invariant vs machine-specific.
- [`CHANGELOG.md`](./CHANGELOG.md) — changes, bug fixes and the user decisions behind them.
- [`docs/JAXPBSA_3_0_USAGE.md`](./docs/JAXPBSA_3_0_USAGE.md) — engine usage, energy
  definition, capabilities, limits, benchmarks.
- [`docs/JAXPBSA_3_0_STATE.md`](./docs/JAXPBSA_3_0_STATE.md),
  [`docs/JAXPBSA_2_0_STATE.md`](./docs/JAXPBSA_2_0_STATE.md) — what is done, tested and open.
- [`JAXPBSA_3.0_DESIGN.md`](./JAXPBSA_3.0_DESIGN.md),
  [`docs/JAXPBSA_2_0_DESIGN.md`](./docs/JAXPBSA_2_0_DESIGN.md),
  [`DESIGN.md`](./DESIGN.md), [`ONLINE_PLAN.md`](./ONLINE_PLAN.md) — design and rationale.
- [`docs/README-2026-09.md`](./docs/README-2026-09.md),
  [`docs/archive/README-2026-11.md`](./docs/archive/README-2026-11.md) — earlier READMEs.

**Ruled out by measurement** (don't re-try without new evidence, RESULTS §10): batching
(net loss at production grid size), warm start as a headline claim (1.07×), MG
coarse-sweep tuning, decomposing the morphological ball, and GB as a validation
reference for PB (GB *is* an approximation to PB — agreeing proves nothing).

## Manuscript and reproduction

The working manuscript ([review draft v0.8](docs/ONLINE_MMPBSA_PAPER_DRAFT.md)) and its
[SI (v0.6)](docs/ONLINE_MMPBSA_PAPER_SI_DRAFT.md) cover all three layers. Nothing has
been submitted, and no public data archive has been published. What can be regenerated
locally:

```bash
# CPU report checks + the five figures of the 2026-11 closeout; no JAX, no MD
python scripts/reproduce_paper.py --out experiments/2026-11-06_paper_closeout/reproduction
python scripts/analyze_ppi_r4.py      # MDM2–PMI statistics from existing PPI CSV/JSON
```

Full MD/PBSA regeneration needs the separately retained inputs, trajectories and
per-frame records. Entry points and scope: [`docs/PAPER_REPRODUCIBILITY.md`](./docs/PAPER_REPRODUCIBILITY.md);
the 2026-11 closeout is recorded in [`docs/PAPER_CLOSEOUT_20261106.md`](./docs/PAPER_CLOSEOUT_20261106.md).

## License

[MIT](./LICENSE) © 2026 Cedrus810.
