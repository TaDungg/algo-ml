import numpy as np
import pandas as pd


def sma(df: pd.DataFrame, periods: int) -> pd.Series:
    return df["close"].rolling(periods).mean()


def ema(df: pd.DataFrame, periods: int) -> pd.Series:
    return df["close"].ewm(span=periods, adjust=False).mean()


def rsi(df: pd.DataFrame, periods: int) -> pd.Series:
    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1/periods, adjust=False,
                        min_periods=periods).mean()
    avg_loss = loss.ewm(alpha=1/periods, adjust=False,
                        min_periods=periods).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_values = 100 - (100 / (1 + rs))

    rsi_values = np.where(avg_loss == 0, np.where(
        avg_gain > 0, 100.0, 50.0), rsi_values)
    return pd.Series(rsi_values, index=df.index)


def atr(df: pd.DataFrame, periods: int) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_values = tr.ewm(
        alpha=1 / periods, adjust=False, min_periods=periods
    ).mean()

    return atr_values


def donchian(df: pd.DataFrame, periods: int) -> pd.DataFrame:
    upper = df["high"].rolling(periods).max().shift(1)
    lower = df["low"].rolling(periods).min().shift(1)

    return pd.DataFrame({
        "upper": upper,
        "lower": lower
    }, index=df.index)


def bollinger(df: pd.DataFrame, periods: int, num_std: float = 2.0) -> pd.DataFrame:
    mid = df["close"].rolling(periods).mean()
    std = df["close"].rolling(periods).std(ddof=0)

    upper = mid + num_std * std
    lower = mid - num_std * std

    return pd.DataFrame({
        "upper": upper,
        "mid": mid,
        "lower": lower
    }, index=df.index)


def macd(
    df: pd.DataFrame,
    fast_periods: int = 12,
    slow_periods: int = 26,
    signal_periods: int = 9
) -> pd.DataFrame:

    fast_ema = ema(df, fast_periods)
    slow_ema = ema(df, slow_periods)

    macd_line = fast_ema - slow_ema

    signal_line = macd_line.ewm(
        span=signal_periods,
        adjust=False
    ).mean()

    histogram = macd_line - signal_line

    return pd.DataFrame({
        "macd": macd_line,
        "signal": signal_line,
        "histogram": histogram
    }, index=df.index)
