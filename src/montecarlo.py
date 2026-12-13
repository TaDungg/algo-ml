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


# ---------- W6-S3: Monte Carlo cho chiến lược (lợi suất NGÀY của chuỗi walk-forward) ----------

def bootstrap(daily, n_paths=5000, block=1, seed=42):
    """Rút có hoàn lại các NGÀY của chuỗi lịch sử → ma trận (n_paths, n_days), cùng độ dài lịch sử.
    block=1: rút từng ngày độc lập. block=20: rút khối 20 ngày liền nhau (giữ cụm vol, chuỗi thua)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(daily, dtype=float)
    n_days = len(values)
    n_blocks = -(-n_days // block)                                  # làm tròn lên
    # ngày bắt đầu mỗi khối, rồi trải ra block ngày liền nhau; cắt bớt phần thừa ở cuối
    starts = rng.integers(0, n_days - block + 1, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_paths, -1)[:, :n_days]
    return values[idx]


def path_stats(draw, days_per_year=365):
    """Mỗi đường (1 hàng của draw = lợi suất ngày): max DD, CAGR, tỷ lệ năm lỗ.
    days_per_year = 365 vì wf.daily_returns dùng lịch đủ ngày (cả cuối tuần = 0)."""
    equity = np.cumprod(1 + draw, axis=1)                           # vốn đầu = 1
    peaks = np.maximum(np.maximum.accumulate(equity, axis=1), 1.0)  # đỉnh tính cả vốn đầu
    max_dd = (equity / peaks - 1).min(axis=1)                       # số âm

    years = draw.shape[1] / days_per_year
    cagr = equity[:, -1] ** (1 / years) - 1

    # cắt mỗi đường thành các khúc 365 ngày (bỏ phần lẻ cuối) → lợi suất từng năm
    n_years = draw.shape[1] // days_per_year
    yearly = draw[:, :n_years * days_per_year].reshape(len(draw), n_years, days_per_year)
    year_ret = np.prod(1 + yearly, axis=2) - 1
    losing_years = (year_ret < 0).mean(axis=1)                      # % số năm lỗ của mỗi đường

    return pd.DataFrame({"max_dd": max_dd, "cagr": cagr, "losing_years": losing_years})


def mc_summary(stats):
    """Gom phân phối của path_stats thành 1 cột số (đơn vị %).
    p95 max DD = 5% số đường tệ hơn mức này → percentile 5 của max_dd (số âm)."""
    return pd.Series({
        "max_dd_median_pct": stats["max_dd"].median() * 100,
        "max_dd_p95_pct": np.percentile(stats["max_dd"], 5) * 100,
        "cagr_median_pct": stats["cagr"].median() * 100,
        "cagr_p5_pct": np.percentile(stats["cagr"], 5) * 100,
        "prob_losing_year_pct": stats["losing_years"].mean() * 100,
    })


def equity_band(draw, pcts=(5, 50, 95)):
    """Dải Monte Carlo: percentile của equity theo từng ngày (index = số ngày từ lúc bắt đầu).
    Lưu lại để W12 so với equity demo: demo nằm dưới p5 lâu = hệ đã khác backtest."""
    equity = np.cumprod(1 + draw, axis=1)
    band = pd.DataFrame({f"p{p}": np.percentile(equity, p, axis=0) for p in pcts})
    band.index.name = "day"
    return band


def risk_table_daily(daily_r, risks=(0.0025, 0.005, 0.01, 0.02), n_paths=5000, block=20,
                     dd_limit=0.10, day_limit=0.05, seed=42):
    """Chọn % rủi ro mỗi lệnh: block bootstrap tổng R theo NGÀY (gộp mọi mã) rồi nhân với từng mức rủi ro.
    Lợi suất ngày ≈ risk × tổng R của ngày (bỏ qua lãi kép trong ngày và làm tròn lot).
    Ngày lỗ chỉ tính lệnh ĐÃ ĐÓNG — lỗ thả nổi trong ngày (prop firm có tính) không thấy ở đây."""
    draw_r = bootstrap(daily_r, n_paths, block, seed)              # cùng các đường cho mọi mức rủi ro
    rows = {}
    for risk in risks:
        draw = risk * draw_r
        stats = path_stats(draw)
        worst_day = draw.min(axis=1)                                # ngày lỗ nặng nhất mỗi đường
        rows[f"{risk:.2%}"] = {
            "max_dd_median_pct": stats["max_dd"].median() * 100,
            "max_dd_p95_pct": np.percentile(stats["max_dd"], 5) * 100,
            "prob_dd_over_limit_pct": (stats["max_dd"] < -dd_limit).mean() * 100,
            "worst_day_p95_pct": np.percentile(worst_day, 5) * 100,
            "prob_day_over_limit_pct": (worst_day < -day_limit).mean() * 100,
            "cagr_median_pct": stats["cagr"].median() * 100,
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "risk_per_trade"
    return table


def open_trades(trades):
    """Số lệnh đang mở cùng lúc (gộp mọi mã) tại mỗi thời điểm vào/ra lệnh.
    × % rủi ro = rủi ro mở tối đa nếu tất cả cùng dính stop (chưa tính gap)."""
    events = pd.concat([pd.Series(1, index=trades["entry_time"]),
                        pd.Series(-1, index=trades["exit_time"])])
    # cùng một giờ có lệnh đóng và lệnh mở → cộng gộp trước khi cộng dồn
    return events.groupby(level=0).sum().sort_index().cumsum()
