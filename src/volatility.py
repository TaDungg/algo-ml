"""Volatility, tương quan, hồi quy (W3-S4).

Mọi hàm nhận lợi suất (không phải giá): returns = close.pct_change().
Volatility năm = volatility mỗi kỳ × √(số kỳ một năm): D1 ≈ 252, H1 đếm từ dữ liệu.
"""
import numpy as np
import pandas as pd

NY = "America/New_York"

# phiên theo giờ NY, nhãn nến = giờ MỞ: (giờ bắt đầu, giờ kết thúc), kết thúc không tính
SESSIONS = {
    "asia": (19, 4),       # qua nửa đêm
    "london": (3, 12),
    "new_york": (8, 17),
}


def returns(close):
    return close.pct_change()


def rolling_vol(ret, window=20, periods_per_year=252):
    # mỗi ngày trong cửa sổ = 1/window, ngoài cửa sổ = 0
    return ret.rolling(window).std() * np.sqrt(periods_per_year)


def ewma_vol(ret, span=32, periods_per_year=252):
    # trọng số giảm dần × (1 − 2/(span+1)) mỗi kỳ; span 32 ≈ λ 0.94 (RiskMetrics)
    return ret.ewm(span=span).std() * np.sqrt(periods_per_year)


def bars_per_year(df):
    # số nến thực tế trung bình mỗi năm (H1 FX ≈ 6200, USA500 ≈ 5000)
    return df.groupby(df.index.year).size().mean()


def session_mask(index, session):
    start, end = SESSIONS[session]
    hour = index.tz_convert(NY).hour
    if start < end:
        return (hour >= start) & (hour < end)
    return (hour >= start) | (hour < end)     # phiên vắt qua nửa đêm


def session_vol(df):
    # std lợi suất từng phiên; các phiên chồng nhau nên dùng mask riêng, không groupby
    ret = returns(df["close"])
    rows = {}
    for session in SESSIONS:
        mask = session_mask(df.index, session)
        rows[session] = {"n": int(mask.sum()), "volatility": ret[mask].std()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["ratio"] = table["volatility"] / \
        table["volatility"].min()   # so với phiên thấp nhất
    return table


def returns_table(closes):
    # closes: {"EURUSD": series close, ...} -> bảng lợi suất, mỗi mã một cột
    return pd.concat({name: returns(close) for name, close in closes.items()}, axis=1)


def regress(x, y):
    # hồi quy y theo x (least squares), bỏ dòng thiếu ở 1 trong 2 bên
    pair = pd.concat({"x": x, "y": y}, axis=1).dropna()
    slope, intercept = np.polyfit(pair["x"], pair["y"], 1)
    resid = pair["y"] - (intercept + slope * pair["x"])
    return {
        "n": len(pair),
        "slope": slope,
        "intercept": intercept,
        "r2": 1 - resid.var() / pair["y"].var(),
        "corr": pair["x"].corr(pair["y"]),
    }
