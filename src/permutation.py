import numpy as np
import pandas as pd

from src import indicators, metrics, rules
from src import walkforward as wf
from src.backtest_engine import Backtester

WEEK = 120      # 1 tuần FX ≈ 120 nến H1


def shift_signals(signals, n_bars):
    # dịch vòng cả 4 chuỗi cùng một đoạn; phần tràn cuối quay về đầu
    return [pd.Series(np.roll(s, n_bars), index=s.index) for s in signals]


def shuffle_signals(signals, seed):
    # xáo từng nến tín hiệu (cách SAI, để so sánh): phá luôn nhịp vào–ra của lệnh
    idx = np.random.default_rng(seed).permutation(len(signals[0]))
    return [pd.Series(s.to_numpy()[idx], index=s.index) for s in signals]


def run_engine(df, symbol, signals, hold=12, k=2):
    engine = Backtester(df, *signals, symbol=symbol, max_bars=hold, stop_factor=k,
                        **wf.COSTS[symbol])
    engine.run()
    return pd.DataFrame(engine.trades)


def score(trades, df):
    # thước đo chốt trước: tổng R và Sharpe ngày (tiêu chí 5.4); các cột còn lại để đọc thêm
    daily = wf.daily_returns(
        trades, df.index[0].floor("D"), df.index[-1].ceil("D"))
    return {"n": len(trades), "bars": trades["bars"].mean(),
            "sum_R": trades["R"].sum(), "sharpe": metrics.sharpe(daily),
            "e_r": trades["R"].mean(), "e_r_gross": trades["gross_R"].mean()}


def permutation_test(df, symbol, signals, n_perm=200, how="shift", seed=42, **params):
    """Chạy engine với tín hiệu thật và n_perm bộ tín hiệu giả, trên CÙNG giá thật.
    Trả (real: dict điểm thật, fakes: DataFrame 1 hàng / bộ giả)."""
    real = score(run_engine(df, symbol, signals, **params), df)

    # dịch theo bội số của 1 tuần → gần đúng giữ thứ và giờ; mỗi đoạn dịch chỉ dùng 1 lần
    weeks = np.arange(5, len(df) // WEEK - 5)
    shifts = WEEK * \
        np.random.default_rng(seed).choice(weeks, n_perm, replace=False)

    rows = []
    for i in range(n_perm):
        if how == "shift":
            fake = shift_signals(signals, shifts[i])
        else:
            fake = shuffle_signals(signals, i)
        rows.append(score(run_engine(df, symbol, fake, **params), df))
    return real, pd.DataFrame(rows)


def p_value(real, fakes, col):
    # tỷ lệ bộ giả ≥ thật; +1 vì tín hiệu thật cũng là một cách đặt hợp lệ
    return ((fakes[col] >= real[col]).sum() + 1) / (len(fakes) + 1)
