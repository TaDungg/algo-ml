import numpy as np
import pandas as pd
from src import indicators


def ewmac(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    raw = indicators.ema(df, fast) - indicators.ema(df,
                                                    slow)   # chênh 2 EMA, đơn vị giá
    # chia ATR14 (cùng thước với stop) → đơn vị: số ATR
    return raw / indicators.atr(df, 14)


def forecast_scalar(raw: pd.Series, end: str = "2015") -> float:
    # chỉ đoạn đầu → đoạn sau dùng để kiểm
    return 10 / raw.loc[:end].abs().mean()


def scale_forecast(raw: pd.Series, scalar: float, cap: float = 20) -> pd.Series:
    return (raw * scalar).clip(-cap, cap)    # |TB| ≈ 10, chặn ở ±20


def fdm(forecasts: pd.DataFrame, end: str = "2015", max_fdm: float = 2.5) -> float:
    corr = forecasts.loc[:end].corr().clip(
        lower=0).values   # tương quan âm → 0
    w = np.full(len(corr), 1 / len(corr))                     # trọng số đều
    # Carver: 1 / √(wᵀ·H·w)
    return min(1 / np.sqrt(w @ corr @ w), max_fdm)


def combine(forecasts: pd.DataFrame, mult: float, cap: float = 20) -> pd.Series:
    # TB đều × FDM rồi chặn lại
    return (forecasts.mean(axis=1) * mult).clip(-cap, cap)


def trend_signals(df: pd.DataFrame):
    """Rule trend docs/rules.md trên df bid (open/high/low/close).
    Trả 4 Series bool: entry_long, entry_short, exit_long, exit_short.
    Giá trị ở nến t chỉ dùng dữ liệu tới close nến t (kiểm bằng tests/test_lookahead.py)."""
    ema20 = indicators.ema(df, 20)
    ema50 = indicators.ema(df, 50)
    ema200 = indicators.ema(df, 200)

    entry_long = (ema20 > ema50) & (ema50 > ema200) & \
        (df["close"] > ema20) & (ema50 > ema50.shift(5))
    entry_short = (ema20 < ema50) & (ema50 < ema200) & \
        (df["close"] < ema20) & (ema50 < ema50.shift(5))
    exit_long = ema20 < ema50
    exit_short = ema20 > ema50

    # không vào lệnh nếu nến khớp (t+1) mở lúc 16–17h NY (spread rộng, rollover)
    # giờ nến t+1 lấy từ LỊCH (index + 1h), không dùng shift(-1): ở nến cuối, shift(-1) ra NaN
    next_hour = (df.index + pd.Timedelta(hours=1)
                 ).tz_convert("America/New_York").hour
    can_enter = ~np.isin(next_hour, [16, 17])
    return entry_long & can_enter, entry_short & can_enter, exit_long, exit_short


def mr_signal(df: pd.DataFrame, rsi_n: int) -> pd.Series:
    rsi = indicators.rsi(df, rsi_n)
    ema200 = indicators.ema(df, 200)
    entry_long = (df["close"] > ema200) & (
        ema200 > ema200.shift(24)) & (rsi.shift(1) <= 30) & (rsi > 30)
    entry_short = (df["close"] < ema200) & (
        ema200 < ema200.shift(24)) & (rsi.shift(1) >= 70) & (rsi < 70)
    exit_long = rsi >= 55
    exit_short = rsi <= 45

    next_hour = (df.index + pd.Timedelta(hours=1)
                 ).tz_convert("America/New_York").hour
    can_enter = ~np.isin(next_hour, [16, 17])

    return entry_long & can_enter, entry_short & can_enter, exit_long, exit_short
