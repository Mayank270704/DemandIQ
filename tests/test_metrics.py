import math

import numpy as np
import pytest

from demandiq.metrics import bias, mae, rmse, smape, wape


def test_perfect_forecast_scores_zero():
    y = [3, 0, 5]
    assert mae(y, y) == 0
    assert rmse(y, y) == 0
    assert wape(y, y) == 0
    assert smape(y, y) == 0
    assert bias(y, y) == 0


def test_known_values():
    y, p = [10, 0, 10], [8, 2, 13]
    assert mae(y, p) == pytest.approx(7 / 3)
    assert wape(y, p) == pytest.approx(7 / 20)
    assert rmse(y, p) == pytest.approx(math.sqrt((4 + 4 + 9) / 3))
    assert bias(y, p) == pytest.approx(3 / 20)


def test_smape_handles_zero_zero():
    assert smape([0, 0], [0, 0]) == 0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mae(np.zeros(3), np.zeros(4))
