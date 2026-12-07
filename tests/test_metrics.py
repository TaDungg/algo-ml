import pandas as pd
import pytest
from src.metrics import win_rate, profit_factor, expectancy, avg_hold


def test_trade_metrics():
    trades = pd.DataFrame({"ret": [0.02, -0.01, 0.00, 0.03, -0.02],
                           "bars": [4, 2, 1, 6, 2]})
    assert win_rate(trades) == pytest.approx(
        0.4)   # hòa vốn không tính là thắng
    assert profit_factor(trades) == pytest.approx(0.05 / 0.03)
    assert expectancy(trades) == pytest.approx(0.004)
    assert avg_hold(trades) == pytest.approx(3.0)
