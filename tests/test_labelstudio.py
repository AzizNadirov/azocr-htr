import numpy as np
import pytest

from azocr.labelstudio import to_quad, to_rect


@pytest.mark.parametrize("deg", [0, 3, -4])
def test_rect_round_trip_on_non_square_page(deg):
    a = np.radians(deg)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    tl = np.array([100.0, 200.0])
    quad = [tl, tl + 400 * u, tl + 400 * u + 40 * v, tl + 40 * v]
    back = to_quad(to_rect([list(q) for q in quad], 960, 1280), 960, 1280)
    assert np.allclose(back, quad)
