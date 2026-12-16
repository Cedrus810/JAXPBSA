"""第一阶段任务 6：MD 回调失败策略（CLN025 v1：回调报警后仍返回 inf 力，experiments/2026-12-12_cln025_pbsa/README.md）。"""
import numpy as np
import pytest

from jaxpbsa.md.guard import GuardedEvaluator


def make_fn(bad_calls):
    state = {"k": 0}

    def fn(x):
        state["k"] += 1
        if state["k"] in bad_calls:
            return 1.0, np.full_like(x, np.inf), {"grad_valid": True}   # 求解报成功但输出 inf
        return float(x.sum()), np.ones_like(x) * state["k"], {"grad_valid": True}
    return fn


def test_hold_returns_last_valid():
    g = GuardedEvaluator(make_fn({2}), policy="hold")
    x = np.zeros((2, 3))
    v1, f1, ok1 = g(x)
    v2, f2, ok2 = g(x)
    assert ok1 and not ok2
    assert np.array_equal(f2, f1) and v2 == v1
    assert (g.n_calls, g.n_invalid, g.n_held) == (2, 1, 1)


def test_zero_policy():
    g = GuardedEvaluator(make_fn({1}), policy="zero")
    v, f, ok = g(np.zeros((2, 3)))
    assert not ok and v == 0.0 and not f.any()


def test_raise_policy():
    g = GuardedEvaluator(make_fn({1}), policy="raise")
    with pytest.raises(FloatingPointError):
        g(np.zeros((2, 3)))


def test_hold_before_any_valid_falls_back_to_zero():
    g = GuardedEvaluator(make_fn({1}), policy="hold")
    v, f, ok = g(np.zeros((2, 3)))
    assert not ok and v == 0.0 and not f.any() and g.n_held == 0


def test_solver_invalid_flag_counts():
    g = GuardedEvaluator(lambda x: (1.0, np.ones_like(x), {"grad_valid": False}), policy="hold")
    g(np.zeros((1, 3)))
    assert g.n_invalid == 1


def test_max_force_threshold_optional():
    g = GuardedEvaluator(lambda x: (1.0, np.full_like(x, 50.0), {"grad_valid": True}), policy="zero", max_force=10.0)
    _, f, ok = g(np.zeros((1, 3)))
    assert not ok and not f.any()
    g2 = GuardedEvaluator(lambda x: (1.0, np.full_like(x, 50.0), {"grad_valid": True}), policy="zero")
    _, f2, ok2 = g2(np.zeros((1, 3)))
    assert ok2 and f2.max() == 50.0       # 默认不设阈值


def test_pbcv_guard_not_reused_across_contexts():
    # 第二阶段 T0.7：pb_compute_guarded 曾只按 cvf 身份复用守卫，换 context（make_context 新建 log、可换 name）后
    # hold 会沿用上一个 context 的有效值
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "experiments/2026-12-11_folded_pb_research/pbcv.py"
    spec = importlib.util.spec_from_file_location("pbcv_guard_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Pos:
        def value_in_unit(self, unit):
            return np.zeros((2, 3))

    class _State:
        def getPositions(self, asNumpy=True):
            return _Pos()

    def cvf(name, x):
        if name == "A":
            return 5.0, np.ones_like(x), {"grad_valid": True}
        return np.nan, np.full_like(x, np.nan), {"grad_valid": False}

    for name in ("A", "B"):                     # 同 make_context：清空并换新 log
        mod._ACTIVE.clear()
        mod._ACTIVE.update(cvf=cvf, name=name, nprot=2, log={"calls": 0, "seconds": 0.0, "last_info": None}, offset=0.0)
        s, f = mod.pb_compute_guarded(_State())
    assert s == 0.0 and not f.any()             # B 的第一次调用无效、本 context 无有效值 → 0，不沿用 A 的 5.0
