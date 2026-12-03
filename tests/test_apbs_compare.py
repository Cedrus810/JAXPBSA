import importlib.util
import os

import numpy as np

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "apbs_compare.py")
_spec = importlib.util.spec_from_file_location("apbs_compare", _p)
ac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ac)


def test_compare_fields_reports_interface_separately():
    a = np.zeros((4, 4, 4)); b = np.zeros((4, 4, 4))
    b[1, 1, 1] = 2.0; b[2, 2, 2] = 0.5
    iface = np.zeros((4, 4, 4), bool); iface[1, 1, 1] = True
    r = ac.compare_fields(a, b, iface)
    assert r["max_abs"] == 2.0 and r["max_abs_interface"] == 2.0
    np.testing.assert_allclose(r["rms"], np.sqrt((4 + 0.25) / 64))


def test_parse_apbs_log():
    txt = ("Vpbe_ctor2:  zmagic = 7046.53\n"
           "  Total electrostatic energy = 1.234567890E+02 kJ/mol\n")
    r = ac.parse_apbs_log(txt)
    assert r["energy_kJ"] == 123.456789 and r["zmagic"] == 7046.53


def test_parse_apbs_log_focusing_uses_final_energy():
    txt = ("  Total electrostatic energy = 1.0 kJ/mol\n"
           "  Total electrostatic energy = 2.0 kJ/mol\n")
    assert ac.parse_apbs_log(txt)["energy_kJ"] == 2.0
