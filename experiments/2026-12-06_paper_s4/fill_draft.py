"""把论文第 1–3 组的结果回填进 docs/ONLINE_MMPBSA_PAPER_DRAFT.md（v0.5 → v0.6）。只替换 PENDING 框、对应数字与表行；论述不改。
每处替换都要求原文恰好出现一次，否则停止。v0.5 原文备份在 docs/archive/ONLINE_MMPBSA_PAPER_DRAFT_v0.5_20261206.md。"""
from pathlib import Path

P = Path("/home/ruigengji/JAXPBSA/docs/ONLINE_MMPBSA_PAPER_DRAFT.md")
s = P.read_text()
R = []


def rep(old, new):
    global s
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"匹配 {n} 次：{old[:80]!r}")
    s = s.replace(old, new)
    R.append(old[:60])


# 头部
rep("# JAXPBSA 方法论文：审阅稿 v0.5（1.0 + 2.0 + 3.0 合稿，重构稿）",
    "# JAXPBSA 方法论文：审阅稿 v0.6（1.0 + 2.0 + 3.0 合稿，重构稿）")
rep("**本版是工作稿，不是定稿。**",
    "**v0.6（2026-12-06 晚，Claude）：** 按 v0.5 文末清单补算后回填 S4-0 – S4-4、a6-1 – a6-4、V-1；只替换 PENDING 框、对应数字与表行，论述未改；R-1 仍未完成。证据见 `experiments/2026-12-06_paper_s4/README.md`、`experiments/2026-12-06_paper_a6/README.md`、`experiments/2026-12-06_jaxpbsa3_physics/README.md`、`experiments/2026-12-06_jaxpbsa3_tails/README.md`；v0.5 原文备份 [archive/ONLINE_MMPBSA_PAPER_DRAFT_v0.5_20261206.md](archive/ONLINE_MMPBSA_PAPER_DRAFT_v0.5_20261206.md)。\n\n**本版是工作稿，不是定稿。**")

# 摘要
rep("The molecular-level measurements that decide the usable grid — directional force and curvature of a protein complex and its ligand against grid spacing and sub-grid phase, with the cost of each derivative — are reported in Section 3.2.",
    "On a 1,835-atom protein–peptide complex the agreement with APBS holds at the same level (≤8.0×10⁻⁷ of the peak potential), forces and HVPs pass multi-step central differences, and an HVP costs about as much as a central difference of the force while being one to two orders of magnitude more accurate; across sub-grid phases, however, the directional force at the interface still varies by 11% at 0.35 Å, and its curvature varies by more than its own magnitude at every spacing that fits a 32 GB GPU.")
rep("A ligand that visits two contact states across six 10 ns replicas is analyzed for whether the difference in local electrostatic response between the states exceeds the grid fluctuation of one state (Section 3.4).",
    "For a ligand that visits two contact states across six 10 ns replicas, the reaction-field energy separates the states well beyond the grid fluctuation (141 against 5 kJ/mol), the electrostatic slope along the approach to Asp189 separates them only after averaging over grid phases, and the curvature does not separate them at the default spacing (Section 3.4).")
rep("\n> **[PENDING S4-1 – S4-4, a6-1 – a6-4]** The two sentences of the abstract that describe Sections 3.2 and 3.4 state what is measured, not what was found. They are to be replaced by the outcomes once the corresponding runs exist.\n", "")

# 2.5 / 2.6
rep(" This protocol has not yet been run on the S4 frames ([PENDING S4-4]).", " Results for the S4 frames are in Section 3.2.")
rep("> **[PENDING S4-0]** The two frames and the common settings (PQR, grids, boundary, constants, displacement direction) have not yet been fixed. The existing ligand comparison and the existing GPU timings were obtained on different grids (97³ each) and are not yet documented as the same frame.",
    "Both frames come from one canonical structure; the ligand frame is the 180 ligand atoms at the coordinates of the complex, the frame of the existing APBS ligand comparison. Model: `spl4` charge mapping and surface, w = 0.03 nm, ε_in = 1, ε_out = 78.54, 0.15 M linear salt, multipole (`sdh`) solvent boundary and Coulomb reference boundary. Grids: the ligand on a 48 Å cube centred on its bounding box (97³ at 0.5 Å, the grid of the APBS ligand comparison and of the timings), the complex on a per-axis grid with 20 Å padding (161×161×193 at 0.5 Å). Directions: for the complex, a rigid translation of the ligand along the unit vector from the receptor centroid to the ligand centroid; for the ligand frame, which has no interface, a fixed-seed random atomic displacement with rigid translation and rotation removed, normalised to 1 Å. Directional derivatives are per ångström of this displacement.")
rep("> **[PENDING a6-1]** The frame list, the time window and the displacement protocol have not yet been fixed and run.",
    "The contact geometry is the minimum distance from any ligand nitrogen to the Asp189 carboxylate oxygens (Asp189 located by the DACEGDSGG motif). Within 5–10 ns, replicas are assigned by their median distance: contact (≤ 3.2 Å) for replicas 2, 3 and 6 (medians 2.79–2.91 Å), no contact (≥ 3.5 Å) for replicas 1, 4 and 5 (4.51–4.77 Å). Individual frames alternate within a replica — 35% of the replica-2 frames exceed 3.5 Å and replicas 4 and 5 reach 2.65 Å — so the assignment describes replicas, not frames. In each replica the three frames nearest 6.25, 7.5 and 8.75 ns whose distance meets the replica's threshold are used (all within 130 ps of the target); the middle one is the representative frame. The list was fixed from geometry alone. Displacement: rigid translation of the ligand along the unit vector from the ligand nitrogen nearest Asp189 to the Asp189 Cγ. Electrostatics: charges of the simulation system and mbondi2 radii, as in the scoring path; the model of the S4 frames; h = 0.5 Å with 20 Å padding, complex and receptor on one grid and the ligand on its own.")

# 3.1
rep("> **[PENDING S4-1]** The S4 complex frame has not yet been compared with APBS 3.4.1 under matched fields, boundaries and constants (potential and residual). Agreement at protein size is therefore not yet established; Table 1 covers the ligand frame only.",
    "**The complex frame agrees with APBS to the same level.** On the S4 complex (161×161×193, 0.5 Å) with fixed discretization (`spl0`, `mol`, `bcfl zero`, no salt), the potential differs from APBS 3.4.1 by at most 8.0×10⁻⁷ of the peak, the APBS potential has a relative residual of 7.5×10⁻⁷ under the JAX operator, and the single-state energy differs by −0.070 kT of 135,903 kT. With the model of the differentiable engine (`spl4` charge mapping and surface, `sdh`, 0.15 M), the self-constructed face permittivities agree with APBS to the OpenDX precision (≤ 5.1×10⁻⁷ over 1.5×10⁷ faces), ion accessibility to 1.7×10⁻⁷, boundary shell values to 4.3×10⁻⁶ of the peak, the potential to 4.6×10⁻⁷ of the peak (residual 8.0×10⁻⁷), and the energy to −0.039 kT of 74,174 kT.")
rep("**Table 1. Agreement with APBS 3.4.1 on identical inputs.** APBS constants; source-constant ratio removed. Systems: ion, dipole, S4 ligand (180 atoms); quadrupole in the boundary cases.",
    "**Table 1. Agreement with APBS 3.4.1 on identical inputs.** APBS constants; source-constant ratio removed. Systems: ion, dipole, S4 ligand (180 atoms); quadrupole in the boundary cases; the S4 complex (1,835 atoms) in its own row. The last three rows are not APBS comparisons.")
rep("| Manufactured solution, constant coefficients | 3 grids | maximum error, h 0.5 → 0.125 Å | 8.32×10⁻³ → 2.08×10⁻³ → 5.18×10⁻⁴ (ratios 4.01, 4.00) |",
    "| S4 complex (161×161×193): fixed discretization; `spl4`/`spl4`, `sdh`, 0.15 M | 2 | face dielectric, accessibility, shell values; potential; residual; energy | ≤ 5.1×10⁻⁷, 1.7×10⁻⁷, 4.3×10⁻⁶; ≤ 8.0×10⁻⁷ of peak; ≤ 8.0×10⁻⁷; ≤ 0.070 kT of 1.4×10⁵ kT |\n"
    "| Manufactured solution, constant coefficients | 3 grids | maximum error, h 0.5 → 0.125 Å | 8.32×10⁻³ → 2.08×10⁻³ → 5.18×10⁻⁴ (ratios 4.01, 4.00) |\n"
    "| Manufactured solution, variable ε and κ̄², differentiable engine (multigrid-PCG; DST for uniform ε) | 4 grids | observed order of maximum error, h 0.5 → 0.0625 Å | 2.005, 1.998, 2.000; DST 2.005, 2.001, 2.000 |\n"
    "| Dielectric slab: point charge 3 Å from a planar ε 2/80 interface, image-charge solution | 3 grids | relative error of reaction-field energy, h 0.5 → 0.125 Å | −1.6×10⁻³ → −4.1×10⁻⁴ → −1.0×10⁻⁴ (orders 1.97, 1.99) |")
rep("> **[PENDING V-1]** Two references in the validation plan are not yet available: a dielectric-slab comparison (only spherical references exist) and a manufactured-solution convergence test at the level of the differentiable engine (the second-order result in Table 1 is for the constant-coefficient scheme of the core).",
    "**Two further references.** On a manufactured solution with smoothly varying ε and κ̄² (face permittivities at face midpoints, right-hand side by automatic differentiation), solved through the engine's own dispatch, the maximum error falls with observed order 2.005, 1.998 and 2.000 from h = 0.5 to 0.0625 Å with multigrid-preconditioned CG, and 2.005, 2.001 and 2.000 for the uniform problem on the DST path. For a point charge 3 Å from a planar interface between ε = 2 and ε = 80 (interface on face midpoints, image-charge values on the box faces, reaction-field energy ½ρᵀΔu), the relative error against the image-charge solution is −1.6×10⁻³, −4.1×10⁻⁴ and −1.0×10⁻⁴ at h = 0.5, 0.25 and 0.125 Å (observed order 1.97 and 1.99). The slab tests the solver, the flux across a dielectric jump and the reaction field; the surface construction is covered by the spherical references.")

# 3.2
rep("The first two are complete for small systems and for the S4 ligand; the molecular-level grid study on the S4 frames is in progress.",
    "The first two are complete for small systems and for the S4 ligand; the molecular-level checks and grid study on the S4 frames close the section.")
rep("> **[PENDING S4-2]** Along a fixed interface-displacement direction on the smooth model, the energy slope (against the force) and the HVP (against the curvature) are to be checked by multi-step central differences on the S4 ligand frame and on the S4 complex frame. These molecular-level checks have not yet been run; the values above were obtained on the two-atom dipole, and the ligand enters only through the APBS force comparison and a four-component check of the 2.0 force path (1.4×10⁻⁹ kcal mol⁻¹ Å⁻¹).",
    "**The same checks pass on the S4 frames.** Along the displacement directions of Section 2.6 (RTX 5090, fp64, tolerance 1e-10), the central-difference error of the energy slope falls as δ² to 8×10⁻⁸ kJ mol⁻¹ Å⁻¹ for the ligand (slope −42.08) and 8×10⁻⁷ for the complex (slope −177.13), and that of the curvature — central differences of the force against the HVP — to 1×10⁻⁸ kJ mol⁻¹ Å⁻² for the ligand (curvature −17.22) and 2×10⁻⁵ for the complex (curvature 366.65), still falling at δ = 1e-5 Å. At δ = 0.1 Å the complex curvature error is 734, larger than the curvature: over a tenth of an ångström the discrete energy of the interface is far from quadratic.")
rep("> **[PENDING S4-4]** The grid study on the S4 frames — directional force and curvature at fixed smoothing width as functions of grid spacing and sub-grid phase, with a fine-grid reference for the ligand and a complex refinement level set by device memory — has not yet been run. The range of grid spacings over which molecular forces and curvatures are usable is therefore not yet established; the values above were obtained on systems of at most 12 atoms.",
    "**On the S4 frames the grid limits curvature far more than force.** At fixed w = 0.03 nm and eight random sub-grid phases per spacing (fp64): for the ligand, the phase spread (SD) of the directional force falls from 3.1 to 1.1 kJ mol⁻¹ Å⁻¹ (8% to 3% of its value) and that of the curvature from 7.5 to 2.3 kJ mol⁻¹ Å⁻² (27% to 9%) between h = 0.5 and 0.2 Å, with the mean curvature settling at −24.7, while the mean energy still drifts by 2% (−3047 to −2987 kJ/mol). For the complex along the interface direction, the force spread falls from 34% (h = 0.5 Å) to 16% (0.4 Å) and 11% (0.35 Å), but the curvature spread (SD 284–683 kJ mol⁻¹ Å⁻²) exceeds the mean and changes sign at every spacing that fits the 32 GB device; at 0.3 Å the HVP ran out of memory (peak 13.7 GiB at 0.35 Å). The single-phase curvature of the derivative check (366.6) is one sample of this distribution. At a protein–ligand interface at these spacings, directional forces are usable after averaging over phases; curvatures are not.")
rep("returns energy and forces in 168 ms (fp64) or 25.5 ms (fp32) and an HVP in 289 or 50.9 ms, with peak memory of 5.24 and 2.07 GB (Table 3).",
    "returns energy and forces in 114.5 ms (fp64) or 19.3 ms (fp32) and an HVP in 245 or 42.4 ms, with peak memory of 5.24 and 2.07 GB (Table 3).")
rep("the complex gains nothing from batching (26.5 ms per sample, 1.25 GB).",
    "the complex gains nothing from batching (26.5 ms per sample, 1.25 GB; measured before the closed-form boundary derivative).")
rep("A closed-form derivative of the Coulomb reference boundary (2026-12-06) reduced the complex energy-and-forces time on an RTX 2080 Ti in fp32 from 90.0 to 75.1 ms and the HVP from 195 to 164 ms; the RTX 5090 values above predate this change.",
    "A closed-form derivative of the Coulomb reference boundary (2026-12-06) reduced the complex energy-and-forces time on the RTX 5090 from 168 to 114.5 ms (fp64) and from 25.5 to 19.3 ms (fp32), the HVP from 289 to 245 and from 50.9 to 42.4 ms, and on an RTX 2080 Ti in fp32 from 90.0 to 75.1 ms; values are unchanged to 8.4×10⁻¹⁶ (relative, fp64). A third correction concerns values, not times: in fp32 the second derivative of the log-space product of the spline surface could be NaN where a face lies at the outer edge of the transition band (both ṡ² and s² underflow); flushing factors below √tiny to zero removed it with fp64 results unchanged bitwise. Earlier fp32 HVP timings had not checked finiteness.")
rep("> **[PENDING S4-3]** A comparison at equal protocol between the HVP and central differences of the same force implementation — error, steady-state time and memory on the S4 frames, on one code version and one device — has not yet been run. The RTX 5090 timings are to be re-measured after the closed-form derivative.",
    "**An HVP costs about as much as a central difference of the force, and is more accurate.** On one code version and the RTX 5090, one HVP and one central difference of the force (δ = 1e-3 Å, two energy-and-force evaluations) take 259 and 243 ms for the complex in fp64 (42 and 40 ms in fp32), and 33 and 27 ms for the ligand (7.6 and 7.7 ms). Against an fp64 HVP at tolerance 1e-10, the complex HVP errs by 8×10⁻⁹ (fp64) and 1.5×10⁻⁴ (fp32) relative, the central difference by 5.7×10⁻⁴ and 1.6×10⁻³. The HVP needs more memory: 5.24 against 3.26 GiB for the complex in fp64.")
rep("| Batched against separate evaluation | — | ≤ 1×10⁻¹¹ |",
    "| Energy slope and curvature against multi-step central differences along a fixed direction (RTX 5090) | S4 ligand (97³); S4 complex (161×161×193) | slope ≤ 8×10⁻⁸ / 8×10⁻⁷ kJ mol⁻¹ Å⁻¹; curvature ≤ 1×10⁻⁸ / 2×10⁻⁵ kJ mol⁻¹ Å⁻² |\n| Batched against separate evaluation | — | ≤ 1×10⁻¹¹ |")
rep("| Dipole (2; 33³) | RTX 5090 | 3.9 / 1.8 ms | 7.7 / 3.1 ms | 0.21 / 1.05 GB* |", "| Dipole (2; 33³) | RTX 5090 | 3.0 / 1.8 ms | 5.5 / 3.3 ms | 0.21 / 1.03 GB* |")
rep("| S4 ligand (180; 97³) | RTX 5090 | 14.8 / 4.0 ms | 32.4 / 7.7 ms | 0.71 / 1.05 GB* |", "| S4 ligand (180; 97³) | RTX 5090 | 12.4 / 3.8 ms | 30.5 / 7.6 ms | 0.69 / 1.05 GB* |")
rep("| S4 complex (1,835; 161×161×193) | RTX 5090 | 168 / 25.5 ms | 289 / 50.9 ms | 5.24 / 2.07 GB |", "| S4 complex (1,835; 161×161×193) | RTX 5090 | 114.5 / 19.3 ms | 245 / 42.4 ms | 5.24 / 2.07 GB |")
rep("The RTX 5090 rows predate the closed-form boundary derivative; the CPU rows were taken with an iterative reference-state solve. Re-measurement: [PENDING S4-3].",
    "The RTX 5090 rows were re-measured on 2026-12-06 after the closed-form boundary derivative (before: 168 / 25.5 ms and 289 / 50.9 ms for the complex); the CPU rows were taken with an iterative reference-state solve.")

# 3.4
rep("> **[PENDING a6-2]** The old MM/PBSA decomposition and the reaction-field energy of the differentiable engine have not yet been evaluated on the same 18 frames; the agreement or disagreement of the two energies on identical frames is not yet known.\n>\n> **[PENDING a6-3]** The slopes and curvatures of the complex-minus-receptor-minus-ligand reaction-field term along the approach direction, with the direct Coulomb term kept separate, have not yet been measured on the representative frames.\n>\n> **[PENDING a6-4]** The grid fluctuation of each geometry, and its comparison with the between-geometry response difference, have not yet been measured. No statement about the outcome is made in this version.",
    "**The two energies agree in order, not in level.** On the 18 frames, the reaction-field energy of the differentiable engine (complex minus receptor minus ligand) correlates with the PB term of the old decomposition (Pearson 0.91, Spearman 0.90) and lies below it on every frame, by 20–55 kcal/mol (mean 35), as expected from the different surface, charge mapping and energy definition. Both place the contact frames higher: 110.4 ± 20.0 against 91.4 ± 11.2 kcal/mol (old), 79.7 ± 19.1 against 51.2 ± 14.5 (engine), with within-state spreads of the same order as the difference.\n\n"
    "**At the default spacing the local response is dominated by the grid.** On the six representative frames (h = 0.5 Å, fp64; fp32 gives the same values to the reported digits), the slope of the reaction-field term along the approach direction ranges from −84 to +114 kJ mol⁻¹ Å⁻¹ and its curvature from −1546 to +1435 kJ mol⁻¹ Å⁻². The ligand-alone term, whose exact slope and curvature under rigid translation are zero, contributes up to 67 and 1021 respectively and dominates the curvature on four of the six frames. The direct Coulomb term, which carries no grid error, is more negative on the contact frames (slope −82 to −126 kJ mol⁻¹ Å⁻¹) than on the non-contact frames (+2 to −42).\n\n"
    "**Energy and phase-averaged slope separate the geometries; curvature does not.** Over eight sub-grid phases per representative frame, one evaluation spreads by 5.4 kJ/mol in the reaction-field energy, 37 kJ mol⁻¹ Å⁻¹ in the slope and 775 kJ mol⁻¹ Å⁻² in the curvature. The between-state differences of the phase-averaged values are 141 kJ/mol, 48 kJ mol⁻¹ Å⁻¹ and −114 kJ mol⁻¹ Å⁻², against replica-to-replica spreads within a state of 88–98, 14–18 and 103–270. At this configuration the differentiable solver adds a slope difference that is resolved only after averaging over grid phases (standard error 13 for eight phases), and no usable curvature; resolving the stiffness would require the grid refinement that Section 3.2 shows to be out of reach for a protein–ligand interface on one 32 GB device.")

# 讨论
rep("the comparison molecules are small, the complex frame has not yet been compared [PENDING S4-1], the surface",
    "apart from one protein–ligand frame the comparison molecules are small, the surface")
rep("For molecules the usable range is an empirical question that has to be measured per system size, which is the purpose of the grid study of Section 3.2 [PENDING S4-4] and of the comparison of the a6 analysis [PENDING a6-4].",
    "For molecules the usable range is an empirical question that has to be measured per system size: at the S4 interface, down to 0.35 Å, directional forces become usable only after averaging over grid phases and curvatures do not become usable at all (Section 3.2), and the a6 analysis meets the same limit (Section 3.4).")

# R-1
rep("The code version, the test counts on that version and the location of the archive are therefore not stated. No public archive accession or release is claimed.",
    "The code version is 1.3.0; on it the local test run (`scripts/ci_local.sh`) gives 258 passed for the 2.0 regression and 106 passed, 1 skipped for the 3.0 suite. The replay and the archive location are not yet stated. No public archive accession or release is claimed.")

# 图
rep("(C) Time and memory of force, HVP and central-difference baselines. [PENDING S4-2 – S4-4]",
    "(C) Time and memory of force, HVP and central-difference baselines. Data: `experiments/2026-12-06_paper_s4/summary.md`; figure not yet drawn.")
rep("(C) Grid fluctuation of each geometry against the between-geometry difference. [PENDING a6-2 – a6-4]",
    "(C) Grid fluctuation of each geometry against the between-geometry difference. Data: `experiments/2026-12-06_paper_s4/summary.md` (a6 sections); figure not yet drawn.")

# 表 4
rep("| 1 ligand frame, 1 complex frame [PENDING S4-0] | 3 per replica, 18 in total [PENDING a6-1] |",
    "| 1 ligand frame, 1 complex frame, from one canonical structure | 3 per replica, 18 in total, selected by contact geometry in 5–10 ns |")
rep("| Differentiable engine and MM/PBSA decomposition on the same frames [PENDING a6-2] |",
    "| Differentiable engine and MM/PBSA decomposition on the same frames |")
rep("| RTX 5090, RTX 2080 Ti, CPU | [PENDING a6-1] |", "| RTX 5090, RTX 2080 Ti, CPU | RTX 5090 (engine); CPU (frame selection) |")

P.write_text(s)
print(len(R), "处替换完成")
