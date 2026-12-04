"""Monte Carlo cho chuỗi lệnh (W3-S3).

Mỗi chuỗi = n_trades lệnh rút ngẫu nhiên, kết quả đo bằng R:
thắng = avg_win, thua = avg_loss (số âm), hòa vốn = 0.
"""
import numpy as np
import pandas as pd

from src import journal


def simulate(win_rate, loss_rate, avg_win, avg_loss, n_trials=10000, n_trades=200, seed=42):
    rng = np.random.default_rng(seed)
    # R của lệnh thắng, thua, hòa vốn
    outcomes = [avg_win, avg_loss, 0]
    probs = [win_rate, loss_rate, 1 - win_rate -
             loss_rate]     # hòa vốn = phần còn lại
    return rng.choice(outcomes, size=(n_trials, n_trades), p=probs)


def max_drawdown_r(draw):
    # equity theo R, bắt đầu từ 0
    equity = draw.cumsum(axis=1)
    peaks = np.maximum(np.maximum.accumulate(equity, axis=1),
                       0)     # đỉnh tính cả mốc 0 ban đầu
    # số âm, đơn vị R
    return (equity - peaks).min(axis=1)


def losing_streaks(draw):
    # chuỗi thua dài nhất mỗi chuỗi
    return np.array([journal.longest_losing_streak(row) for row in draw])


def risk_table(draw, risks=(0.005, 0.01, 0.02), dd_limit=0.30):
    results = {}
    for risk in risks:
        # tài khoản, vốn đầu = 1
        account = np.cumprod(1 + risk * draw, axis=1)
        peaks = np.maximum(np.maximum.accumulate(
            account, axis=1), 1.0)  # đỉnh tính cả vốn đầu
        max_dd = (account / peaks - 1).min(axis=1)

        results[f"{risk:.1%}"] = {
            "median_max_dd_pct": np.median(max_dd) * 100,
            "p5_max_dd_pct": np.percentile(max_dd, 5) * 100,
            "prob_dd_over_limit_pct": np.mean(max_dd < -dd_limit) * 100,
            "median_final_equity": np.median(account[:, -1]),
        }

    df = pd.DataFrame.from_dict(results, orient="index")
    df.index.name = "risk_per_trade"
    return df
