import numpy as np
import pandas as pd


def years(strat_ret: pd.Series) -> float:
    return (strat_ret.index[-1] - strat_ret.index[0]).days / 365.25


def per_year(strat_ret: pd.Series) -> float:
    return len(strat_ret) / years(strat_ret)


def cagr(strat_ret: pd.Series) -> float:
    end_equity = (1 + strat_ret).prod()
    return end_equity ** (1 / years(strat_ret)) - 1


def ann_vol(strat_ret: pd.Series) -> float:
    return strat_ret.std() * np.sqrt(per_year(strat_ret))


def sharpe(strat_ret: pd.Series) -> float:
    return strat_ret.mean() / strat_ret.std() * np.sqrt(per_year(strat_ret))


def sortino(strat_ret: pd.Series) -> float:
    downside_dev = np.sqrt((strat_ret.clip(upper=0) ** 2).mean())
    return strat_ret.mean() / downside_dev * np.sqrt(per_year(strat_ret))


def max_drawdown(strat_ret: pd.Series) -> float:
    equity = (1 + strat_ret).cumprod()
    peaks = equity.cummax().clip(lower=1)
    return (equity / peaks - 1).min()


def calmar(strat_ret: pd.Series) -> float:
    return cagr(strat_ret) / abs(max_drawdown(strat_ret))


def trades_list(bt: pd.DataFrame) -> pd.DataFrame:
    trade_id = (bt["position"] != bt["position"].shift(1)).cumsum().rename(
        "trade_id")   # mã tăng khi position đổi
    # bỏ các khoảng đứng ngoài
    in_trade = bt["position"] != 0

    trades = bt[in_trade].groupby(trade_id[in_trade]).agg(
        # lợi suất kép trong 1 lệnh
        ret=("strat_ret", lambda x: (1 + x).prod() - 1),
        bars=("strat_ret", "size"),                        # số nến giữ
    )
    return trades


def skew(strat_ret: pd.Series) -> float:
    return strat_ret.skew()


def n_trades(trades: pd.DataFrame) -> int:
    return len(trades)


def win_rate(trades: pd.DataFrame) -> float:
    # quy ước: hòa vốn (ret = 0) không tính là thắng
    return (trades["ret"] > 0).mean()


def profit_factor(trades: pd.DataFrame) -> float:
    gross_win = trades.loc[trades["ret"] > 0, "ret"].sum()
    gross_loss = trades.loc[trades["ret"] < 0, "ret"].sum()
    return gross_win / abs(gross_loss)   # không có lệnh thua → inf


def expectancy(trades: pd.DataFrame) -> float:
    return trades["ret"].mean()   # lợi suất TB mỗi lệnh


def avg_hold(trades: pd.DataFrame) -> float:
    return trades["bars"].mean()   # số nến giữ TB


def summary(bt: pd.DataFrame, name: str = "strategy", trades: pd.DataFrame = None) -> pd.DataFrame:
    r = bt["strat_ret"]
    if trades is None:
        # bản vectorized; engine lặp truyền thẳng bảng lệnh
        trades = trades_list(bt)

    row = {
        "cagr": cagr(r),
        "ann_vol": ann_vol(r),
        "sharpe": sharpe(r),
        "sortino": sortino(r),
        "max_dd": max_drawdown(r),
        "calmar": calmar(r),
        "skew": skew(r),
        "n_trades": n_trades(trades),
        "win_rate": win_rate(trades),
        "profit_factor": profit_factor(trades),
        "expectancy": expectancy(trades),
        "avg_hold": avg_hold(trades),
    }
    return pd.DataFrame(row, index=[name])
