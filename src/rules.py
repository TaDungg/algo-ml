import numpy as np
import pandas as pd
from src import indicators


def ewmac(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    raw = indicators.ema(df, fast) - indicators.ema(df, slow)   # chênh 2 EMA, đơn vị giá
    # chia ATR14 (cùng thước với stop) → đơn vị: số ATR
    return raw / indicators.atr(df, 14)


def forecast_scalar(raw: pd.Series, end: str = "2015") -> float:
    return 10 / raw.loc[:end].abs().mean()   # chỉ đoạn đầu → đoạn sau dùng để kiểm


def scale_forecast(raw: pd.Series, scalar: float, cap: float = 20) -> pd.Series:
    return (raw * scalar).clip(-cap, cap)    # |TB| ≈ 10, chặn ở ±20


def fdm(forecasts: pd.DataFrame, end: str = "2015", max_fdm: float = 2.5) -> float:
    corr = forecasts.loc[:end].corr().clip(lower=0).values   # tương quan âm → 0
    w = np.full(len(corr), 1 / len(corr))                     # trọng số đều
    return min(1 / np.sqrt(w @ corr @ w), max_fdm)           # Carver: 1 / √(wᵀ·H·w)


def combine(forecasts: pd.DataFrame, mult: float, cap: float = 20) -> pd.Series:
    return (forecasts.mean(axis=1) * mult).clip(-cap, cap)   # TB đều × FDM rồi chặn lại
