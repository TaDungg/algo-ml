import pandas as pd
from src import sizing


class Backtester:
    def __init__(self, df, entry_long, entry_short, exit_long,
                 exit_short, stop_factor=2, max_bars=None, risk_pct=0.005, start_bars=600,
                 commission=0.000025, swap_long=0.0, swap_short=0.0,
                 symbol="EURUSD", capital=10000, max_leverage=20):
        self.df = df
        self.symbol = symbol             # đổi khi chạy mã khác (CONTRACT, đổi tiền)
        self.max_leverage = max_leverage
        self.entry_long = entry_long
        self.entry_short = entry_short
        self.exit_long = exit_long
        self.exit_short = exit_short
        self.stop_factor = stop_factor
        self.max_bars = max_bars
        self.risk_pct = risk_pct
        self.start_bars = start_bars
        # flat; khi mở: {"i", "time", "dir", "lots", "size" (đơn vị công cụ), "entry", "stop"}
        self.position = None
        self.trades = []       # mỗi lệnh đóng = 1 dict, thêm bằng append
        self.equity = capital  # vốn hiện tại (USD)
        self.skipped = 0       # số lần bỏ vào lệnh vì lot làm tròn xuống 0 (tín hiệu trạng thái có thể bị bỏ nhiều nến liền)
        self.equity_curve = []
        self.commission = commission
        self.swap_long = swap_long
        self.swap_short = swap_short

    def open_trade(self, t, direction):   # tín hiệu lúc nến t đóng → vào ở open nến t+1
        if direction == 1:
            entry = self.df["open_ask"].iloc[t + 1]   # long mua ở ask
        else:
            entry = self.df["open_bid"].iloc[t + 1]   # short bán ở bid
        stop = entry - direction * self.stop_factor * \
            self.df["atr"].iloc[t]   # long: dưới, short: trên
        # chạm stop = mất risk_pct vốn (đã làm tròn xuống 0.01 lot, có trần đòn bẩy)
        lots = sizing.stop_position(self.symbol, self.equity, self.risk_pct,
                                    entry, stop, self.max_leverage)
        if lots == 0:              # vốn không đủ cho 0.01 lot → bỏ lệnh
            self.skipped += 1
            return
        size = lots * sizing.CONTRACT[self.symbol]   # đơn vị công cụ (EUR, USD, điểm)
        self.position = {"i": t + 1, "time": self.df.index[t + 1], "dir": direction,
                         "lots": lots, "size": size, "entry": entry, "stop": stop,
                         "spread_in": self.df["open_ask"].iloc[t + 1] - self.df["open_bid"].iloc[t + 1],
                         "swap": 0.0, }

    def close_trade(self, t, price, reason):   # t = nến khớp lệnh đóng
        p = self.position
        fx = sizing.fx_rate(self.symbol, price)   # tiền định giá → USD (EURUSD: 1)
        # đã gồm spread (khớp bid/ask)
        price_pnl = p["size"] * p["dir"] * (price - p["entry"]) * fx
        spread_out = self.df["open_ask"].iloc[t] - self.df["open_bid"].iloc[t]
        # so với khớp ở giá giữa
        spread_cost = p["size"] * (p["spread_in"] + spread_out) / 2 * fx
        comm_cost = p["size"] * self.commission   # commission đã tính bằng USD
        swap = p["swap"] * fx
        pnl = price_pnl - comm_cost + swap
        # ≈ risk_pct × vốn lúc vào (nhỏ hơn chút vì làm tròn lot) — đổi ở giá stop như sizing
        risk_money = p["size"] * abs(p["entry"] - p["stop"]) * \
            sizing.fx_rate(self.symbol, p["stop"])
        self.trades.append({
            "entry_time": p["time"], "exit_time": self.df.index[t],
            "dir": p["dir"], "lots": p["lots"], "entry": p["entry"], "exit": price, "reason": reason,
            "bars": t - p["i"],
            # nếu khớp giá giữa, không phí
            "gross_R": (price_pnl + spread_cost) / risk_money,
            "spread_R": -spread_cost / risk_money,
            "comm_R": -comm_cost / risk_money,
            "swap_R": swap / risk_money,
            # ròng = gross + 3 khoản phí
            "R": pnl / risk_money,
            "ret": pnl / self.equity,
        })
        self.equity += pnl
        self.position = None

    def run(self):
        # gọi tắt self.df (vẫn là của object, không phải df của notebook)
        df = self.df
        for t in range(self.start_bars, len(df) - 1):   # luôn có nến t+1 để khớp lệnh
            just_exited = False

            # (0) swap: lệnh đã giữ qua mốc rollover (17h NY) ở đầu nến t
            p = self.position
            if p is not None and p["i"] < t and df["rollover"].iloc[t] > 0:
                rate = self.swap_long if p["dir"] == 1 else self.swap_short
                p["swap"] += p["size"] * rate * df["rollover"].iloc[t]

            # (a) stop chạm TRONG nến t → khớp ở stop, gap qua stop thì khớp ở open
            p = self.position
            if p is not None:
                if p["dir"] == 1 and df["low_bid"].iloc[t] <= p["stop"]:
                    self.close_trade(
                        t, min(df["open_bid"].iloc[t], p["stop"]), "stop")
                elif p["dir"] == -1 and df["high_ask"].iloc[t] >= p["stop"]:
                    self.close_trade(
                        t, max(df["open_ask"].iloc[t], p["stop"]), "stop")

            # (b) lúc nến t đóng: tín hiệu exit hoặc giữ đủ max_bars → thoát ở open t+1
            p = self.position
            if p is not None:
                if p["dir"] == 1:
                    hit_exit = self.exit_long.iloc[t]
                else:
                    hit_exit = self.exit_short.iloc[t]
                # nến vào lệnh = nến 1
                held = t - p["i"] + 1
                hit_max = self.max_bars is not None and held >= self.max_bars
                if hit_exit or hit_max:
                    if p["dir"] == 1:
                        # long thoát ở bid
                        price = df["open_bid"].iloc[t + 1]
                    else:
                        # short thoát ở ask
                        price = df["open_ask"].iloc[t + 1]
                    reason = "exit" if hit_exit else "max_hold"
                    self.close_trade(t + 1, price, reason)
                    # ← kết quả, dùng ở (c)
                    just_exited = True
            # (c) Mở lệnh mới nếu không có lệnh và điều kiện vào lệnh thỏa mãn
            p = self.position
            if p is None and not just_exited:
                if self.entry_long.iloc[t]:
                    self.open_trade(t, 1)
                elif self.entry_short.iloc[t]:
                    self.open_trade(t, -1)

            # (d) mark-to-market lúc nến t đóng: vốn đã chốt + lời/lỗ chưa chốt
            p = self.position
            # flat, hoặc lệnh vừa đặt sẽ vào ở open t+1 → chưa có lời/lỗ
            if p is None or p["i"] > t:
                open_pnl = 0
            else:
                if p["dir"] == 1:
                    mark = df["close_bid"].iloc[t]    # long thoát được ở bid
                else:
                    mark = df["close_ask"].iloc[t]    # short thoát được ở ask
                open_pnl = (p["size"] * p["dir"] * (mark - p["entry"]) + p["swap"]) * \
                    sizing.fx_rate(self.symbol, mark)
            self.equity_curve.append(self.equity + open_pnl)

        # hết dữ liệu mà lệnh còn mở → đóng ở close nến cuối (không còn nến t+1 để khớp open)
        if self.position is not None:
            last = len(df) - 1
            if self.position["dir"] == 1:
                price = df["close_bid"].iloc[last]    # long bán ở bid
            else:
                price = df["close_ask"].iloc[last]    # short mua lại ở ask
            self.close_trade(last, price, "end")

    def results(self):
        # đúng các nến vòng for đã đi qua
        idx = self.df.index[self.start_bars:len(self.df) - 1]
        bt = pd.DataFrame({"equity": self.equity_curve}, index=idx)
        bt["strat_ret"] = bt["equity"].pct_change().fillna(0)
        trades = pd.DataFrame(self.trades)
        return bt, trades
