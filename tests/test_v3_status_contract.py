"""第一阶段任务 1：状态契约（总稿 §6.4；计划 docs/superpowers/plans/2026-12-16-phase1-numerical-reliability.md）。"""
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import result as R


def test_old_codes_unchanged():
    assert (R.CONVERGED, R.MAX_ITER, R.STAGNATED, R.NONFINITE, R.LINESEARCH_FAIL, R.UNSTABLE) == (0, 1, 2, 3, 4, 5)


def test_new_codes_unique_and_named():
    codes = [R.BREAKDOWN, R.INVALID_MODEL, R.CONSTRAINT_FAILURE]
    assert codes == [6, 7, 8]
    assert len(set(R.STATUS_NAMES)) == len(R.STATUS_NAMES) == 9
    assert R.STATUS_NAMES[8] == "CONSTRAINT_FAILURE"


def test_stage_names_cover_all_stages():
    stages = [R.STAGE_NONE, R.STAGE_INPUT, R.STAGE_FORWARD_SOLVENT, R.STAGE_FORWARD_REFERENCE, R.STAGE_OUTPUT,
              R.STAGE_ADJOINT, R.STAGE_TANGENT, R.STAGE_COARSE, R.STAGE_FINE, R.STAGE_POLARIZATION]
    assert stages == list(range(10))
    assert set(R.STAGE_NAMES) == set(stages)


def test_first_failure_picks_first_nonzero_in_order():
    pairs = [(R.STAGE_INPUT, jnp.int32(0)), (R.STAGE_FORWARD_SOLVENT, jnp.int32(R.MAX_ITER)),
             (R.STAGE_OUTPUT, jnp.int32(R.NONFINITE))]
    st, stage = jax.jit(lambda: R.first_failure(pairs))()
    assert int(st) == R.MAX_ITER and int(stage) == R.STAGE_FORWARD_SOLVENT


def test_first_failure_all_ok():
    st, stage = R.first_failure([(R.STAGE_INPUT, jnp.int32(0)), (R.STAGE_OUTPUT, jnp.int32(0))])
    assert int(st) == 0 and int(stage) == R.STAGE_NONE


@pytest.mark.parametrize("bad", [jnp.inf, -jnp.inf, jnp.nan])
def test_outputs_finite(bad):
    assert bool(R.outputs_finite(jnp.ones(3), jnp.zeros((2, 2))))
    assert not bool(R.outputs_finite(jnp.ones(3), jnp.array([0.0, bad])))
