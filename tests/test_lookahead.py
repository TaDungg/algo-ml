from pathlib import Path

import numpy as np
import pandas as pd
from src.rules import trend_signals

DATA = Path(__file__).parent.parent / "data" / "clean" / "EURUSD_bid_H1.parquet"


def lookahead_bars(signal_fn, df, positions):
    """Các nến t mà tín hiệu tính trên df đầy đủ ≠ tín hiệu tính trên df cắt tới t."""
    full = signal_fn(df)
    bad = []
    for t in positions:
        cut = signal_fn(df.iloc[:t + 1])        # bỏ mọi thứ sau nến t
        for s_full, s_cut in zip(full, cut):
            if s_full.iloc[t] != s_cut.iloc[-1]:
                bad.append(t)
                break
    return bad


def positions_to_check(df, n=30):
    rng = np.random.default_rng(42)
    ny_hour = df.index.tz_convert("America/New_York").hour
    near_16 = np.where(ny_hour == 15)[0][-5:]       # nến 15h NY: nến sau mở lúc 16h → bộ lọc giờ phải chặn
    random_t = rng.integers(600, len(df) - 1, size=n)
    return list(near_16) + list(random_t) + [len(df) - 2]


def test_trend_signals_no_lookahead():
    df = pd.read_parquet(DATA)
    assert lookahead_bars(trend_signals, df, positions_to_check(df)) == []


def test_checker_catches_lookahead():
    # test của test: tín hiệu nến t dùng kết quả nến t+1 → phải bị bắt
    def cheat(df):
        return [s.shift(-1, fill_value=False) for s in trend_signals(df)]

    df = pd.read_parquet(DATA)
    assert len(lookahead_bars(cheat, df, positions_to_check(df))) > 0
