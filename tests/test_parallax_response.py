"""scripts/diagnostics/parallax_response.py: expected ortho_dtm height of a known shift and the response slope."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diagnostics"))
import parallax_response as pr  # noqa: E402


def test_expected_height_inverts_the_disparity_of_the_geometry():
    # a 20 m point at H = 1000 m, B = 400 m, gsd 0.1 m has d = B h / (g (H - h)) = 81.63 px
    d = 400 * 20 / (0.1 * 980)
    assert pr.expected_height(d - 40.0, 40.0, 0.1, 1000.0, 400.0) == pytest.approx(20.0)


def test_fit_slope_recovers_a_perfect_and_a_damped_response():
    e = np.array([5.0, 10.0, 15.0, 20.0])
    assert pr.fit_slope(e, e)[0] == pytest.approx(1.0)
    assert pr.fit_slope(e, 0.4 * e + 7)[0] == pytest.approx(0.4)
