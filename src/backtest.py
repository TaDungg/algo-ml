import pandas as pd


def backtest(signal: pd.Series, ret: pd.Series, cost: float = 0.0) -> pd.DataFrame:
    bt = pd.DataFrame(index=ret.index)
    # quyết định ở close t, ăn lợi suất nến t+1
    bt["position"] = signal.shift(1).fillna(0)
    bt["fee"] = bt["position"].diff().abs().fillna(
        0) * cost    # đảo chiều +1 → −1 = 2 lần phí
    bt["strat_ret"] = bt["position"] * ret.fillna(0) - bt["fee"]
    bt["equity"] = (1 + bt["strat_ret"]).cumprod()
    return bt
