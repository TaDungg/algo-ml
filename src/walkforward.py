from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src import indicators, metrics, rules
from src.backtest_engine import Backtester

CLEAN_DIR = Path(__file__).resolve().parent.parent / "data" / "clean"

# chi phí theo mã: commission = USD / 1 đơn vị công cụ, KHỨ HỒI (engine trừ 1 lần lúc đóng lệnh)
# broker thu mỗi chiều → ×2. FX: $2.5/lot/chiều → $5 / 100 000 = 0.00005. Chỉ số: 1 lot = 1 đơn vị.
# swap tạm = 0 (chưa có số MT5)
FX_COST = {"commission": 0.00005, "swap_long": 0.0, "swap_short": 0.0}
COSTS = {
    "EURUSD": FX_COST, "GBPUSD": FX_COST, "AUDUSD": FX_COST, "NZDUSD": FX_COST,
    "USDJPY": FX_COST, "USDCHF": FX_COST, "USDCAD": FX_COST,
    "USA500": {"commission": 0.25, "swap_long": 0.0, "swap_short": 0.0},    # $0.125/lot/chiều × 2
    "USATECH": {"commission": 0.626, "swap_long": 0.0, "swap_short": 0.0},  # $0.313/lot/chiều × 2
}


def windows(start="2012-01-01", end="2021-01-01", train_years=3, test_months=6):
    """Sinh các cửa sổ walk-forward trượt: (train_start, train_end, test_start, test_end).
    Nửa khoảng [start, end): lọc bằng entry_time >= start & entry_time < end."""
    train_start = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end, tz="UTC")
    while True:
        train_end = train_start + pd.DateOffset(years=train_years)
        test_start = train_end                                  # test nối ngay sau train
        test_end = test_start + pd.DateOffset(months=test_months)
        if test_end > end:                                      # cửa sổ test vượt IS → dừng
            break
        yield train_start, train_end, test_start, test_end
        train_start = train_start + pd.DateOffset(months=test_months)   # trượt 6 tháng


def load_symbol(symbol, clean_dir=CLEAN_DIR):
    """Bảng bid+ask H1 của 1 mã, kèm cột atr và rollover cho engine. Trả (df, bid)."""
    df_bid = pd.read_parquet(clean_dir / f"{symbol}_bid_H1.parquet")
    df_ask = pd.read_parquet(clean_dir / f"{symbol}_ask_H1.parquet")
    df = df_bid.join(df_ask, how="inner", lsuffix="_bid", rsuffix="_ask")

    # bảng bid lấy lại TỪ df → cùng index với df (engine đọc tín hiệu theo vị trí .iloc)
    bid = df[["open_bid", "high_bid", "low_bid", "close_bid"]].rename(
        columns=lambda c: c.replace("_bid", ""))
    df["atr"] = indicators.atr(bid, 14)

    # số đêm bị tính swap ở đầu nến mở 17h NY; thứ Tư ×3 (quy ước FX)
    ny = df.index.tz_convert("America/New_York")
    df["rollover"] = np.where(ny.hour == 17, np.where(ny.day_of_week == 2, 3, 1), 0)
    return df, bid


def run_grid(symbols, rsi_list=(7, 10, 14), hold_list=(6, 12, 24), k_list=(1.5, 2, 3)):
    """Chạy engine MỘT lần trên toàn IS cho mỗi tổ hợp × mỗi mã.
    Trả dict {(rsi, hold, k): bảng lệnh gộp các mã, có cột symbol}."""
    results = {}
    for symbol in symbols:
        df, bid = load_symbol(symbol)              # nạp 1 lần / mã
        for rsi in rsi_list:
            signals = rules.mr_signal(bid, rsi)    # tín hiệu chỉ phụ thuộc rsi → 3 lần / mã
            for hold, k in product(hold_list, k_list):
                engine = Backtester(df, *signals, symbol=symbol,
                                    max_bars=hold, stop_factor=k, **COSTS[symbol])
                engine.run()
                trades = pd.DataFrame(engine.trades)
                trades["symbol"] = symbol
                results.setdefault((rsi, hold, k), []).append(trades)
    # gộp các mã của cùng một tổ hợp thành 1 bảng
    return {key: pd.concat(lst, ignore_index=True) for key, lst in results.items()}


def daily_returns(trades, start, end, col="ret"):
    """Lợi suất theo NGÀY của các lệnh VÀO trong [start, end), gộp mọi mã.
    col="R": tổng R theo ngày (dùng cho Monte Carlo chọn % rủi ro).
    Lời/lỗ tính vào ngày đóng lệnh (đã chốt, không mark-to-market); ngày không có lệnh = 0."""
    start = pd.to_datetime(start, utc=True)       # nhận cả chuỗi lẫn Timestamp UTC từ windows()
    end = pd.to_datetime(end, utc=True)
    inside = (trades["entry_time"] >= start) & (trades["entry_time"] < end)
    t = trades[inside]
    daily = t.groupby(t["exit_time"].dt.floor("D"))[col].sum()
    # lịch đủ ngày: từ start tới hết ngày đóng lệnh cuối (lệnh vào sát end có thể đóng sau end)
    last = max(end, daily.index.max() + pd.Timedelta(days=1)) if len(daily) else end
    days = pd.date_range(start, last, freq="D", inclusive="left")
    return daily.reindex(days, fill_value=0.0)


def limited_test(res, start="2012-01-01", end="2014-01-01"):
    """Test giới hạn (validation_plan 3b bước 2): % tổ hợp có tổng R > 0 (sau phí) trong [start, end).
    Cổng: ≥ 70% đi tiếp · 30–70% vùng lửng · < 30% bỏ."""
    start = pd.to_datetime(start, utc=True)
    end = pd.to_datetime(end, utc=True)
    rows = []
    for (rsi, hold, k), trades in res.items():
        t = trades[(trades["entry_time"] >= start) & (trades["entry_time"] < end)]
        rows.append({"rsi": rsi, "hold": hold, "k": k, "n": len(t),
                     "sum_R": t["R"].sum(), "e_r": t["R"].mean()})
    table = pd.DataFrame(rows)
    pct = (table["sum_R"] > 0).mean()
    return table, pct


def walk_forward(res, min_trades=50, **window_args):
    """Walk-forward trên bảng lệnh của run_grid.
    Mỗi cửa sổ: tổ hợp có >= min_trades lệnh trong train → chọn Sharpe ngày cao nhất →
    lấy lệnh của tổ hợp đó VÀO trong đoạn test. Nối các đoạn test thành chuỗi lệnh OOS.
    Hạn chế: ở ranh giới cửa sổ, lệnh của tham số cũ còn mở có thể chồng lên lệnh của tham số mới."""
    rows = []
    test_trades = []
    test_dates = []                                # (đầu, cuối) mỗi đoạn test → mốc của chuỗi nối liền
    for train_start, train_end, test_start, test_end in windows(**window_args):
        test_dates.append((test_start, test_end))
        # (1) chấm 27 tổ hợp trên train
        best_key, best_sharpe, best_n = None, -np.inf, 0
        for key, trades in res.items():
            n = ((trades["entry_time"] >= train_start) & (trades["entry_time"] < train_end)).sum()
            if n < min_trades:                     # quá ít lệnh → loại
                continue
            s = metrics.sharpe(daily_returns(trades, train_start, train_end))
            if s > best_sharpe:
                best_key, best_sharpe, best_n = key, s, n

        row = {"train_start": train_start.date(), "test_start": test_start.date(),
               "rsi": None, "hold": None, "k": None, "n_train": best_n,
               "sharpe_train": None, "n_test": 0, "sharpe_test": None, "e_r_test": None}
        if best_key is None:                       # không tổ hợp nào đủ lệnh → cửa sổ trống
            rows.append(row)
            continue

        # (2) áp tổ hợp đã chọn sang đoạn test
        trades = res[best_key]
        t = trades[(trades["entry_time"] >= test_start) & (trades["entry_time"] < test_end)].copy()
        t["rsi"], t["hold"], t["k"] = best_key
        test_trades.append(t)
        row.update({"rsi": best_key[0], "hold": best_key[1], "k": best_key[2],
                    "sharpe_train": best_sharpe, "n_test": len(t),
                    "sharpe_test": metrics.sharpe(daily_returns(t, test_start, test_end)),
                    "e_r_test": t["R"].mean()})
        rows.append(row)

    table = pd.DataFrame(rows)
    oos = pd.concat(test_trades, ignore_index=True).sort_values("entry_time")
    # (3) chuỗi test nối liền: 1 chuỗi ngày từ đầu đoạn test đầu tới hết đoạn test cuối
    oos_daily = daily_returns(oos, test_dates[0][0], test_dates[-1][1])
    sharpe_oos = metrics.sharpe(oos_daily)
    train_mean = table["sharpe_train"].mean()
    # hiệu suất walk-forward; mẫu số ≤ 0 thì tỷ số vô nghĩa (âm ÷ âm ra số dương 'đẹp') → NaN
    efficiency = sharpe_oos / train_mean if train_mean > 0 else np.nan
    return table, oos, oos_daily, sharpe_oos, efficiency

