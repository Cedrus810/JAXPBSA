"""Apply the v0.8 unit conversion (kJ/mol, nm -> kcal/mol, Å) to the main text of
docs/ONLINE_MMPBSA_PAPER_DRAFT.md and write unit_conversion.md.

Each entry: (line in v0.7, old substring, new substring, raw value, source).
New values were computed from the raw values by extract_raw.py (÷ 4.184; ÷ 41.84 for
kJ/mol/nm -> kcal/mol/Å; × 10 for nm -> Å) and rounded to the significant figures of the
old text value. Every old substring must occur exactly once in its line.
Run once: python3 apply_units.py  (refuses to run if the draft is not v0.7 at those lines)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "docs/ONLINE_MMPBSA_PAPER_DRAFT.md"
OUT = Path(__file__).resolve().parent / "unit_conversion.md"

S4S = "experiments/2026-12-06_paper_s4/summary.json"
FP = "experiments/2026-12-08_focus_p1/"
EGG = "experiments/2026-12-05_jaxpbsa3_eggbox/"
ERR = "experiments/2026-12-05_jaxpbsa3_error_report/error_report.json"
A6R = "experiments/2026-12-06_paper_a6/fulda_5090/response_f64.json"
KA = " kJ mol⁻¹ Å⁻¹"
KA2 = " kJ mol⁻¹ Å⁻²"
CA = " kcal mol⁻¹ Å⁻¹"
CA2 = " kcal mol⁻¹ Å⁻²"

E = [
    # ---- Abstract
    (27, "about 200 kJ mol⁻¹ nm⁻¹", "about 5 kcal mol⁻¹ Å⁻¹", "RMS 214 / 133 / 201 kJ/mol/nm (ion, dipole, cluster) -> 5.12 / 3.18 / 4.80", EGG + "eggbox_{ion,dipole,cluster}_default.json h0.05_w0.03 F_noise_rms"),
    (27, "−165 ± 50" + KA2, "−39.5 ± 12" + CA2, "−165.308 ± 50.092", FP + "p1_fulda/hf0.125.json rows (mean, sample SD)"),
    # ---- Methods
    (51, "public `Engine` API in nm, e and kJ/mol.", "public `Engine` API in nm, e and kJ/mol; values in the main text are converted to kcal/mol and Å.", "—", "statement kept; note added"),
    (95, "w = 0.03 nm,", "w = 0.3 Å,", "0.03 nm", "unit conversion (× 10)"),
    # ---- Table 1
    (149, "≤ 6.5×10⁻¹³ kJ/mol; ≤ 3.5×10⁻¹¹ kJ/mol", "≤ 1.6×10⁻¹³ kcal/mol; ≤ 8.4×10⁻¹² kcal/mol", "6.5e-13, 3.5e-11 kJ/mol (APBS 12-digit print precision)", "experiments/2026-12-01_jaxpbsa2_apbs_compare/README.md §16 table (2 significant figures only; no finer raw value)"),
    # ---- §3.2
    (166, "Engine quantities are quoted in the units of the public API (kJ/mol, nm or Å as stated per experiment; 1 kcal/mol = 4.184 kJ/mol and 1 nm = 10 Å); the cohort scores of Section 3.5 are in kcal/mol, the unit of the experimental labels. [NOTE for submission: unify the main text to kcal/mol and Å (1 kcal/mol = 4.184 kJ/mol; 1 nm = 10 Å), so that engine results can be read against the cohort scores of Section 3.5. Convert in the source tables and regenerate the text rather than converting by hand; the SI tables stay in kJ/mol as produced by the engine.]",
     "The main text uses kcal/mol and Å throughout, the units of the cohort scores of Section 3.5 and of the experimental labels. Engine results, which the public API returns in kJ/mol and nm, were converted from the run outputs (1 kcal/mol = 4.184 kJ/mol; 1 nm = 10 Å); the SI tables remain in kJ/mol as produced by the engine.",
     "—", "rewritten units sentence; [NOTE] removed"),
    (168, "to 3.3×10⁻¹⁰ kJ mol⁻¹ nm⁻¹", "to 7.9×10⁻¹² kcal mol⁻¹ Å⁻¹", "3.3177e-10 kJ/mol/nm (max match_max_abs)", "experiments/2026-12-05_jaxpbsa3_adjoint/probe_adjoint.json"),
    (168, "separate evaluation to 1×10⁻¹¹,", "separate evaluation to 3×10⁻¹³ kcal mol⁻¹ Å⁻¹ in force,", "1.184e-11 kJ/mol/nm (unit was implicit; force)", "experiments/2026-12-05_jaxpbsa3_consolidation/probe.json failure.batch.max_abs_dF_vs_single"),
    (170, "to 8×10⁻⁸" + KA + " for the ligand (slope −42.08)", "to 2×10⁻⁸" + CA + " for the ligand (slope −10.06)", "8.275e-8; −42.0826", S4S + " S4-2 ligand"),
    (170, "to 8×10⁻⁷ for the complex (slope −177.13)", "to 2×10⁻⁷ for the complex (slope −42.34)", "8.209e-7; −177.1316", S4S + " S4-2 complex"),
    (170, "to 1×10⁻⁸" + KA2 + " for the ligand (curvature −17.22)", "to 3×10⁻⁹" + CA2 + " for the ligand (curvature −4.115)", "1.295e-8; −17.2157", S4S + " S4-2 ligand"),
    (170, "to 2×10⁻⁵ for the complex (curvature 366.65)", "to 5×10⁻⁶ for the complex (curvature 87.63)", "2.096e-5; 366.6483", S4S + " S4-2 complex"),
    (170, "complex curvature error is 734,", "complex curvature error is 175,", "−734.018 (δ = 0.1 Å)", S4S + " S4-2 complex rows"),
    (174, "(1.6 nm box,", "(16 Å box,", "1.6 nm", "unit conversion (× 10)"),
    (174, "0.3–78 kJ/mol in energy and 50–1800 kJ/mol/nm in force", "0.06–19 kcal/mol in energy and 1–44 kcal mol⁻¹ Å⁻¹ in force", "|dE| 0.2714–77.56 kJ/mol; dF 43.64 (min RMS)–1820.1 (max) kJ/mol/nm", ERR + " grid_noise, grid_2h"),
    (174, "about 0.03 kJ/mol (0.03–0.3 kJ/mol/nm)", "about 0.007 kcal/mol (0.0007–0.007 kcal mol⁻¹ Å⁻¹)", "|dE| 0.0048–0.0345 kJ/mol (text 'about 0.03' = cluster); dF 0.031–0.277 kJ/mol/nm", ERR + " boundary"),
    (174, "≤ 2×10⁻³ kJ/mol", "≤ 4×10⁻⁴ kcal/mol", "max |dE| 1.880e-3 kJ/mol", ERR + " precision"),
    (174, "≤ 1×10⁻¹¹ kJ/mol", "≤ 1×10⁻¹² kcal/mol", "max |dE| 4.547e-12 kJ/mol", ERR + " residual"),
    (176, "At h = 0.05 nm and w = 0.03 nm the spurious force has an RMS of 214 kJ/mol/nm for a single ion, 133 for a dipole and 201 for a 12-atom cluster, with maxima 239, 200 and 677.",
     "At h = 0.5 Å and w = 0.3 Å the spurious force has an RMS of 5.12 kcal mol⁻¹ Å⁻¹ for a single ion, 3.18 for a dipole and 4.80 for a 12-atom cluster, with maxima 5.71, 4.78 and 16.2.",
     "RMS 214.30 / 133.04 / 200.84; max 238.71 / 199.98 / 676.6 kJ/mol/nm", EGG + "eggbox_{ion,dipole,cluster}_default.json h0.05_w0.03"),
    (176, "are 1.5–5 kJ/mol,", "are 0.37–1.2 kcal/mol,", "E_std 1.541 (ion) – 5.172 (cluster) kJ/mol", EGG + "eggbox_*_default.json h0.05_w0.03 E_std"),
    (176, "≤ 0.008 kJ/mol/nm", "≤ 2×10⁻⁴ kcal mol⁻¹ Å⁻¹", "max 0.008237 kJ/mol/nm", EGG + "eggbox_ion_ion_access.json"),
    (176, "to h = 0.0125 nm reduces the cluster RMS to 6.4 kJ/mol/nm (maximum 23)", "to h = 0.125 Å reduces the cluster RMS to 0.15 kcal mol⁻¹ Å⁻¹ (maximum 0.56)", "6.423 / 23.42 kJ/mol/nm", EGG + "eggbox_cluster_default.json h0.0125_w0.03"),
    (176, "between w = 0.03 and 0.08 nm", "between w = 0.3 and 0.8 Å", "nm", "unit conversion (× 10)"),
    (176, "between h = 0.05 and 0.0125 nm", "between h = 0.5 and 0.125 Å", "nm", "unit conversion (× 10)"),
    (178, "fixed w = 0.03 nm", "fixed w = 0.3 Å", "nm", "unit conversion (× 10)"),
    (178, "from 3.1 to 1.1" + KA, "from 0.74 to 0.26" + CA, "3.1107 (h 0.5) / 1.0674 (h 0.2)", S4S + " S4-4 ligand slope std"),
    (178, "from 7.5 to 2.3" + KA2, "from 1.8 to 0.54" + CA2, "7.5057 / 2.2687", S4S + " S4-4 ligand curvature std"),
    (178, "settles at −24.7,", "settles at −5.9,", "−24.738 (h 0.25) / −24.663 (h 0.2) -> −5.91 / −5.89; written to 2 significant figures", S4S + " S4-4 ligand curvature mean"),
    (178, "(−3047 to −2987 kJ/mol)", "(−728.1 to −713.8 kcal/mol)", "−3046.568 / −2986.621", S4S + " S4-4 ligand energy mean"),
    (178, "(SD 284–683" + KA2 + ")", "(SD 67.8–163" + CA2 + ")", "283.851 / 683.041", S4S + " S4-4 complex curvature std"),
    (178, "(366.6)", "(87.63)", "366.6483", S4S + " S4-2 complex curvature"),
    (180, "from 14.6 to 5.8 to 1.0" + KA, "from 3.48 to 1.4 to 0.25" + CA, "14.574 / 5.8195 / 1.0346", FP + "p1_yayoi30/hf0.25.json, p1_yayoi30/hf0.1875.json, p1_fulda/hf0.125.json"),
    (180, "from 200 to 224 to 50" + KA2, "from 47.8 to 53.5 to 12" + CA2, "200.02 / 223.87 / 50.092", "same files"),
    (180, "−157.6 ± 1.0" + KA, "−37.68 ± 0.25" + CA, "−157.639 ± 1.0346", FP + "p1_fulda/hf0.125.json"),
    (180, "−165 ± 50" + KA2, "−39.5 ± 12" + CA2, "−165.308 ± 50.092", FP + "p1_fulda/hf0.125.json"),
    (182, "at most 0.36" + KA2, "at most 0.086" + CA2, "0.3579", FP + "p1_fulda/hf0.125.json vs p1_fulda_hc0.35/hf0.125.json, matched phases"),
    (184, "−136.3 ± 49.8" + KA + " and the curvature −236 ± 826" + KA2, "−32.57 ± 11.9" + CA + " and the curvature −56.3 ± 197" + CA2, "−136.275 ± 49.773; −235.527 ± 826.148", FP + "single/s4_single_h0.5.json"),
    (184, "−159.4 ± 30.9 and −20 ± 456", "−38.11 ± 7.39 and −4.8 ± 109", "−159.447 ± 30.932; −19.994 ± 456.449", FP + "single/s4_single_h0.35.json"),
    (184, "−162.7 ± 22.8 and −49 ± 535", "−38.89 ± 5.45 and −12 ± 128", "−162.712 ± 22.800; −48.967 ± 535.135", FP + "single/s4_single_h0.3.json"),
    (184, "within 3" + KA2 + " of each other, and means of −186 ± 76 and −185 ± 75" + KA2, "within 0.6" + CA2 + " of each other, and means of −44.5 ± 18 and −44.2 ± 18" + CA2, "max |Δ| 2.574; −186.233 ± 75.880; −185.056 ± 75.295", FP + "item3/s4_margin3.json, item3/s4_margin7.json"),
    (184, "of the means (21) lies within the standard errors of the eight-phase means (18 and 27)", "of the means (5.0) lies within the standard errors of the eight-phase means (4.2 and 6.4)", "20.925; SE 17.710 / 26.828", FP + "p1_fulda/hf0.125.json vs item3/s4_margin3.json"),
    (184, "(284–683 for the HVP", "(67.8–163 for the HVP", "283.851 / 683.041", S4S + " S4-4 complex curvature std"),
    (186, "E = −548.66 kJ/mol, a slope of −485.21" + KA + " and a curvature of −1348.1" + KA2, "E = −131.13 kcal/mol, a slope of −115.97" + CA + " and a curvature of −322.20" + CA2, "−548.6585 / −485.2060 / −1348.0846", FP + "sphere/reference.json"),
    (186, "differ by ≤ 0.1,", "differ by ≤ 0.01,", "max |Δmean| 0.0450 (curvature; E 0.0292, slope 0.0117)", FP + "sphere/uniform_h0.25.json vs sphere/focus_hf0.25.json"),
    (186, "at most 0.035 kJ/mol, 0.060" + KA + " and 0.615" + KA2, "at most 0.0083 kcal/mol, 0.014" + CA + " and 0.147" + CA2, "0.034917 / 0.060274 / 0.614988", "same files, per phase"),
    (186, "(about 25" + KA2 + ")", "(about 6.0" + CA2 + ")", "25.038 (SD 70.818 / √8)", FP + "sphere/focus_hf0.0625.json"),
    (188, "(w = 0.03 nm)", "(w = 0.3 Å)", "nm", "unit conversion (× 10)"),
    (213, "≤ 3.3×10⁻¹⁰ kJ mol⁻¹ nm⁻¹", "≤ 7.9×10⁻¹² kcal mol⁻¹ Å⁻¹", "3.3177e-10 kJ/mol/nm", "experiments/2026-12-05_jaxpbsa3_adjoint/probe_adjoint.json"),
    (215, "slope ≤ 8×10⁻⁸ / 8×10⁻⁷" + KA + "; curvature ≤ 1×10⁻⁸ / 2×10⁻⁵" + KA2, "slope ≤ 2×10⁻⁸ / 2×10⁻⁷" + CA + "; curvature ≤ 3×10⁻⁹ / 5×10⁻⁶" + CA2, "8.275e-8 / 8.209e-7; 1.295e-8 / 2.096e-5", S4S + " S4-2"),
    (216, "| — | ≤ 1×10⁻¹¹ |", "| — | ≤ 3×10⁻¹³ kcal mol⁻¹ Å⁻¹ (force) |", "1.184e-11 kJ/mol/nm (unit was implicit)", "experiments/2026-12-05_jaxpbsa3_consolidation/probe.json failure.batch"),
    (219, "(w = 0.03 nm,", "(w = 0.3 Å,", "nm", "unit conversion (× 10)"),
    # ---- §3.4
    (264, "from −84 to +114" + KA, "from −20 to +27.3" + CA, "−84.038 / +114.192", A6R + " slope_rf_kJ_per_A"),
    (264, "from −1546 to +1435" + KA2, "from −369.5 to +343.0" + CA2, "−1546.07 / +1434.99", A6R + " curv_rf_kJ_per_A2"),
    (264, "up to 67 and 1021 respectively", "up to 16 and 244.0 respectively", "66.982 / 1021.099", A6R + " slope_parts.L, curv_parts.L"),
    (264, "(slope −82 to −126" + KA + ")", "(slope −20 to −30.1" + CA + ")", "−81.721 / −125.801", A6R + " coulomb_direct.slope_kJ_per_A"),
    (264, "(+2 to −42)", "(+0.5 to −10)", "+2.177 / −42.296", A6R + " coulomb_direct.slope_kJ_per_A"),
    (266, "by 141.3 kJ/mol", "by 33.78 kcal/mol", "141.3209", S4S + " a6-4 f64 groups.dU_rf_kJ.diff"),
    (266, "phase SD of 5.4 kJ/mol", "phase SD of 1.3 kcal/mol", "5.4387", S4S + " a6-4 f64 groups.dU_rf_kJ.phase_sd"),
    (266, "from 37.0 to 0.8" + KA, "from 8.85 to 0.2" + CA, "37.016 (mean of 6 phase SDs, uniform) / 0.7831 (focused)", S4S + " a6-4 f64 per_replica; " + FP + "a6_fulda/summary.json slope_rf.mean_phase_sd"),
    (266, "from 734.1 to 14.8" + KA2, "from 175.4 to 3.53" + CA2, "734.068 / 14.784", "same"),
    (268, "was 58.1" + KA, "was 13.9" + CA, "58.146", FP + "a6_fulda/summary.json slope_rf.diff"),
    (268, "was 14.4 and 9.6" + KA, "was 3.45 and 2.3" + CA, "14.433 / 9.605", FP + "a6_fulda/summary.json slope_rf.between_replica_sd"),
    (268, "from 49.2 to 79.9" + KA + " in the contact group and from −1.5 to 18.9" + KA, "from 11.8 to 19.1" + CA + " in the contact group and from −0.35 to 4.51" + CA, "49.185 / 79.947; −1.4626 / 18.885", FP + "a6_fulda/a6_focus.json rows (C − L slope per phase)"),
    (268, "of −114.3" + KA2 + " on the uniform grid fell to −2.7" + KA2, "of −27.31" + CA2 + " on the uniform grid fell to −0.64" + CA2, "−114.263 / −2.6616", S4S + " a6-4 f64; " + FP + "a6_fulda/summary.json curv_rf.diff"),
    (268, "SDs of 54 and 26" + KA2 + " exceeded the mean phase SD of 14.8" + KA2, "SDs of 13 and 6.3" + CA2 + " exceeded the mean phase SD of 3.53" + CA2, "53.993 / 26.303; 14.784", FP + "a6_fulda/summary.json curv_rf"),
    (270, "slopes of 53.0, 83.4 and 79.3" + KA + " in the contact group, and 23.8, 11.9 and 10.6 in the no-contact group. The contrast is 56.5, with replica SDs of 16.5 and 7.3.",
     "slopes of 12.7, 19.9 and 18.9" + CA + " in the contact group, and 5.69, 2.84 and 2.53 in the no-contact group. The contrast is 13.5, with replica SDs of 3.94 and 1.7.",
     "52.998 / 83.433 / 79.269; 23.810 / 11.897 / 10.566; 56.476; 16.501 / 7.293", FP + "item3/a6_18_summary.json slope"),
    (270, "was −7.2" + KA2 + ", against replica SDs of 21.3 and 6.9.", "was −1.7" + CA2 + ", against replica SDs of 5.08 and 1.7.", "−7.1906; 21.261 / 6.934", FP + "item3/a6_18_summary.json curv"),
    (270, "averaged 0.71" + KA + " and 18.3" + KA2, "averaged 0.17" + CA + " and 4.38" + CA2, "0.71004 / 18.330", FP + "item3/a6_18_summary.json mean_within_frame_phase_sd"),
    (270, "had a slope of 41.4,", "had a slope of 9.88,", "41.356", FP + "item3/a6_18_summary.json frames rep01/624"),
    (270, "threshold) 39.3.", "threshold) 9.40.", "39.343", FP + "item3/a6_18_summary.json frames rep02/629"),
    (270, "slope contrasts of 61.8, 58.1 and 57.9, and curvature contrasts of 2.0, −2.7 and −2.6", "slope contrasts of 14.8, 13.9 and 13.8, and curvature contrasts of 0.48, −0.64 and −0.62", "61.771 / 58.146 / 57.860; 2.0151 / −2.6616 / −2.5783", FP + "item3/a6_margin{3,7}_summary.json, a6_fulda/summary.json"),
    # ---- Discussion, availability
    (296, "about 200 kJ/mol/nm,", "about 5 kcal mol⁻¹ Å⁻¹,", "RMS 214 / 133 / 201 kJ/mol/nm", EGG + "eggbox_*_default.json h0.05_w0.03"),
    (322, "the plotted data of Figures 2, 3 and 5 byte for byte.", "the plotted data of Figures 2, 3 and 5 (v0.6, kJ/mol) byte for byte.", "—", "qualifier: the replay concerned the kJ/mol v0.6 figures"),
    (326, "reproduced its source CSV byte for byte", "reproduced its source CSV (v0.7, kJ/mol) byte for byte", "—", "qualifier: the replay concerned the kJ/mol v0.7 figure"),
    (326, "slopes to ≤ 1.8×10⁻¹¹ and curvatures to ≤ 2.3×10⁻⁸" + KA2, "slopes to ≤ 4.3×10⁻¹²" + CA + " and curvatures to ≤ 5.6×10⁻⁹" + CA2, "1.810e-11 (S4 hf0.125 phase 1) / 2.327e-8 (S4 hf0.25 phase 0)", "experiments/2026-12-09_focus_archive/replay/s4_hf0.*.json vs original runs"),
    # ---- Figures
    (330, "Figures 4, 6 and 7 show results", "Figures 3 and 5 are drawn with `--units kcal` and Figure 8 with `scripts/build_paper_fig_focus.py --units kcal` (kcal/mol and Å; engine values ÷ 4.184). Figures 4, 6 and 7 show results", "—", "figure provenance"),
    (340, "paper_assets/v06_fig3_s4.png", "paper_assets/v08_fig3_s4.png", "—", "image link"),
    (342, "fixed w = 0.03 nm", "fixed w = 0.3 Å", "nm", "unit conversion (× 10)"),
    (348, "paper_assets/v06_fig5_a6.png", "paper_assets/v08_fig5_a6.png", "—", "image link"),
    (360, "paper_assets/v07_fig6_focus.png", "paper_assets/v08_fig8_focus.png", "—", "image link"),
    # ---- Table 6
    (382, "| Slope (kJ mol⁻¹ Å⁻¹) | Curvature (kJ mol⁻¹ Å⁻²) |", "| Slope (kcal mol⁻¹ Å⁻¹) | Curvature (kcal mol⁻¹ Å⁻²) |", "—", "header"),
    (384, "| −157.3 ± 14.6 | −208 ± 200 |", "| −37.60 ± 3.48 | −49.6 ± 47.8 |", "−157.301 ± 14.574; −207.696 ± 200.024", FP + "p1_yayoi30/hf0.25.json"),
    (385, "| −155.6 ± 5.8 | −136 ± 224 |", "| −37.18 ± 1.4 | −32.5 ± 53.5 |", "−155.577 ± 5.819; −135.836 ± 223.875", FP + "p1_yayoi30/hf0.1875.json"),
    (386, "| −157.6 ± 1.0 | −165 ± 50 |", "| −37.68 ± 0.25 | −39.5 ± 12 |", "−157.639 ± 1.035; −165.308 ± 50.092", FP + "p1_fulda/hf0.125.json"),
    (387, "| −155.5 ± 5.8 | −136 ± 224 |", "| −37.16 ± 1.4 | −32.5 ± 53.5 |", "−155.470 ± 5.834; −135.789 ± 223.949", FP + "p1_fulda_hc0.35/hf0.1875.json"),
    (388, "| −157.5 ± 1.0 | −165 ± 50 |", "| −37.64 ± 0.25 | −39.5 ± 12 |", "−157.501 ± 1.042; −165.289 ± 50.061", FP + "p1_fulda_hc0.35/hf0.125.json"),
    (389, "| −136.3 ± 49.8 | −236 ± 826 |", "| −32.57 ± 11.9 | −56.3 ± 197 |", "−136.275 ± 49.773; −235.527 ± 826.148", FP + "single/s4_single_h0.5.json"),
    (390, "| −159.4 ± 30.9 | −20 ± 456 |", "| −38.11 ± 7.39 | −4.8 ± 109 |", "−159.447 ± 30.932; −19.994 ± 456.449", FP + "single/s4_single_h0.35.json"),
    (391, "| −162.7 ± 22.8 | −49 ± 535 |", "| −38.89 ± 5.45 | −12 ± 128 |", "−162.712 ± 22.800; −48.967 ± 535.135", FP + "single/s4_single_h0.3.json"),
    # ---- Table 7
    (396, "Reference E = −548.66 kJ/mol, slope −485.21" + KA + ", curvature −1348.1" + KA2 + ".", "Reference E = −131.13 kcal/mol, slope −115.97" + CA + ", curvature −322.20" + CA2 + ".", "−548.6585 / −485.2060 / −1348.0846", FP + "sphere/reference.json"),
    (396, "to ≤ 2×10⁻¹² (SI Table E5)", "to ≤ 7×10⁻¹³ (SI Table E5)", "2.73e-12 (max |Δ| over E, slope, curvature; unit was implicit kJ; v0.7 text said 2e-12)", FP + "single/sphere_single_h*.json vs sphere/uniform_h*.json"),
    (398, "| Energy bias / SD (kJ/mol) |", "| Energy bias / SD (kcal/mol) |", "—", "header"),
    (400, "| −12.6 / 18.4 | −79.8 / 393.9 | −1116 / 3214 |", "| −3.01 / 4.39 | −19.1 / 94.14 | −266.7 / 768.2 |", "−12.579 / 18.347; −79.833 / 393.868; −1115.748 / 3214.171", FP + "single/sphere_single_h0.5.json − sphere/reference.json"),
    (401, "| −6.0 / 12.1 | −7.8 / 188.7 | −18 / 4725 |", "| −1.4 / 2.89 | −1.9 / 45.10 | −4.2 / 1129 |", "−6.025 / 12.081; −7.844 / 188.702; −17.581 / 4725.160", FP + "single/sphere_single_h0.35.json"),
    (402, "| −3.4 / 4.8 | +65.1 / 87.0 | +1235 / 2206 |", "| −0.81 / 1.2 | +15.6 / 20.8 | +295.1 / 527.3 |", "−3.392 / 4.819; +65.125 / 86.950; +1234.669 / 2206.283", FP + "single/sphere_single_h0.25.json"),
    (403, "| −1.25 / 2.31 | +26.3 / 62.9 | +639 / 2225 |", "| −0.298 / 0.551 | +6.30 / 15.0 | +153 / 531.7 |", "−1.2488 / 2.3071; +26.345 / 62.900; +639.150 / 2224.762", FP + "single/sphere_single_h0.1875.json"),
    (405, "| −3.4 / 4.8 | +65.1 / 87.0 | +1235 / 2207 |", "| −0.80 / 1.2 | +15.6 / 20.8 | +295.1 / 527.4 |", "−3.362 / 4.821; +65.137 / 86.971; +1234.714 / 2206.535", FP + "sphere/focus_hf0.25.json"),
    (406, "| −0.01 / 0.59 | +1.3 / 26.8 | −363 / 1271 |", "| −0.002 / 0.14 | +0.30 / 6.40 | −86.8 / 303.7 |", "−0.00741 / 0.58537; +1.25998 / 26.794; −363.277 / 1270.669", FP + "sphere/focus_hf0.125.json"),
    (407, "| +0.03 / 0.01 | −0.43 / 1.20 | −116 / 71 |", "| +0.008 / 0.002 | −0.10 / 0.287 | −27.7 / 17 |", "+0.031697 / 0.009809; −0.43468 / 1.20016; −115.946 / 70.818", FP + "sphere/focus_hf0.0625.json"),
]


def main():
    lines = DRAFT.read_text().split("\n")
    for ln, old, new, raw, src in E:
        s = lines[ln - 1]
        n = s.count(old)
        assert n == 1, f"line {ln}: found {n}x: {old[:70]}"
        lines[ln - 1] = s.replace(old, new)
    DRAFT.write_text("\n".join(lines))
    md = ["# 正文 v0.8 单位换算记录（kJ/mol、nm → kcal/mol、Å）", "",
          "日期 2026-12-11（JST）。用户 2026-12-10 原话：\"单位同意换算成 kcal  你写一下 comment就好\"。规则见 `docs/ONLINE_MMPBSA_PAPER_V07_COMMENTS_20261210.md` §2。",
          "", "- 范围：`docs/ONLINE_MMPBSA_PAPER_DRAFT.md` 英文正文（Abstract 至 Tables）。中文文首、References 及其后的中文节、第 37 行、第 288 行未动；SI 未动（仍为 kJ/mol）。v0.7 备份：`docs/archive/ONLINE_MMPBSA_PAPER_DRAFT_v0.7_20261211.md`。",
          "- 换算：1 kcal/mol = 4.184 kJ/mol；kJ mol⁻¹ nm⁻¹ → kcal mol⁻¹ Å⁻¹ 除以 41.84；1 nm = 10 Å。相对误差、比值、kT、GiB、ms 不变。",
          "- 取值：能找到原始输出的都从原始值换算（`extract_raw.py` 打印每个原始值的 kJ 与 kcal），按正文原值的有效数字四舍五入；均值 ± SD 两个数各自按原有效数字。找不到更细原始值的标为“文本值”或注明来源只有两位。",
          "- 写入：`apply_units.py` 按下表逐条做精确替换（每条要求在该行恰好出现一次）。行号为 v0.7 行号（替换不增删行，v0.8 行号相同）。",
          "", "| 行 | 原文 | 新文 | 原始值（kJ 或 nm） | 来源 |", "|---:|---|---|---|---|"]
    esc = lambda t: t.replace("|", "\\|")
    for ln, old, new, raw, src in E:
        md.append(f"| {ln} | {esc(old)} | {esc(new)} | {esc(raw)} | {esc(src)} |")
    OUT.write_text("\n".join(md) + "\n")
    print(f"{len(E)} replacements applied")


if __name__ == "__main__":
    main()
