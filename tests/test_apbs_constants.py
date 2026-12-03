"""APBS 3.4.1 的单位常数 (审查修复第 5/6 条: 用 APBS 常数直接求解以对拍 sdh/盐/mg-auto)。"""
import numpy as np
import pytest

from jaxpbsa.apbs.constants import apbs_lb, apbs_source_scale, apbs_zkappa2, apbs_zmagic


def test_zmagic_and_zkappa2_reproduce_apbs_341_logs():
    # 依据: experiments/2026-12-01_jaxpbsa2_apbs_compare/ion_fixed/io.mc "zmagic = 7042.98";
    # *_salt0.15/io.mc "zkappa2 = 1.27239" (%g, 6 位有效数字)
    assert abs(apbs_zmagic() - 7042.98) < 0.005
    assert abs(apbs_zkappa2(0.15, 78.54) - 1.27239) < 5e-6
    assert apbs_zkappa2(0.0, 78.54) == 0.0


def test_source_scale_and_bjerrum_lengths():
    from jaxpbsa.constants import BJERRUM_VAC
    np.testing.assert_allclose(apbs_source_scale(), apbs_zmagic() / (4 * np.pi * BJERRUM_VAC), rtol=1e-15)
    # SI (边界) 与 cgs (源项) 两个 Bjerrum 长度之比, 2026-12-02 实测 0.99998797
    np.testing.assert_allclose(apbs_lb() / (apbs_zmagic() / (4 * np.pi)), 0.99998797, atol=1e-8)
