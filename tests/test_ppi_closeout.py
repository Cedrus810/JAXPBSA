"""Statistical pairing, undefined rank draws and production clock regressions."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


analysis = load("analyze_ppi_r4")
strip = load("strip_peptide_replica")


def test_average_ranks_and_constant_candidate_draws():
    x, y = [1, 2, 2, 4], [4, 1, 1, 3]
    assert np.isclose(analysis.rho_rows(x, y), spearmanr(x, y).statistic)
    assert np.isnan(analysis.rho_rows([1, 1, 1], [1, 2, 3]))
    assert analysis.interval([np.nan, 0.5, 1])["undefined"] == 1


def test_shared_draws_preserve_paired_offsets():
    v = np.arange(48).reshape(8, 2, 3).astype(float)
    draws = analysis.hierarchy_draws(8, 500, np.random.default_rng(3))
    assert np.allclose(analysis.resample(v + 7, draws) - analysis.resample(v, draws), 7)
    starts = np.arange(16).reshape(8, 2, 1).astype(float)
    repeated = np.repeat(starts, 3, axis=2)
    assert np.array_equal(analysis.resample(starts, draws), analysis.resample(repeated, draws))


def test_exact_small_cohort_permutation():
    assert np.isclose(analysis.exact_pvalue([1, 2, 3, 4], [1, 2, 3, 4]), 2 / 24)


def test_archived_main_and_start_endpoints_match_frozen_report():
    methods = analysis.load_methods(analysis.PACKET, analysis.R4)
    labels = {r["peptide_name"]: float(r["value_nM"])
              for r in analysis.read_csv(analysis.PACKET / "pilot_measurements.csv")}
    pkd = [9 - np.log10(labels[s]) for s in analysis.SAMPLES]
    frozen = analysis.read_csv(analysis.R4 / "stats/experiment_endpoints.csv")
    for new, old in (("MD_full", "jaxpbsa_1-20"), ("Start_score", "start_score")):
        reference = next(float(r["point"]) for r in frozen
                         if r["method"] == old and r["set"] == "all8" and r["endpoint"] == "spearman_rho")
        rho = float(analysis.rho_rows(-methods[new].mean(axis=(1, 2)), pkd))
        assert round(rho, 3) == reference


def test_clock_crosses_chunks_and_uses_recorded_interval():
    status = {"dt_ps": 0.002, "frame_steps": 5000}
    assert [strip.production_time_ps(f, status) for f in (0, 99, 100, 1999)] == [10, 1000, 1010, 20000]
    status["frame_steps"] = 2500
    assert strip.production_time_ps(100, status) == 505
