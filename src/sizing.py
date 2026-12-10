import math

# kích thước 1 lot (đơn vị công cụ) — kiểm lại Specification trên MT5 của broker
CONTRACT = {
    "EURUSD": 100000, "GBPUSD": 100000, "AUDUSD": 100000, "NZDUSD": 100000,
    "USDJPY": 100000, "USDCHF": 100000, "USDCAD": 100000,
    "USA500": 1, "USATECH": 1,      # CFD chỉ số: 1 lot = 1 × chỉ số (USD)
}


def fx_rate(symbol, price):
    """Hệ số đổi tiền ĐỊNH GIÁ (đồng đứng sau) sang USD."""
    if symbol.endswith("USD") or symbol in ("USA500", "USATECH"):
        return 1.0                  # lời/lỗ đã là USD
    if symbol.startswith("USD"):
        return 1 / price            # lời/lỗ bằng JPY/CHF/CAD → chia giá
    raise ValueError(f"{symbol}: cặp chéo cần thêm giá đồng định giá/USD")


def notional_usd(symbol, lots, price):
    """Giá trị vị thế quy ra USD (để tính đòn bẩy)."""
    return lots * CONTRACT[symbol] * price * fx_rate(symbol, price)


def round_lots(lots, step=0.01):
    """Làm tròn XUỐNG theo bước lot. Ra 0 = không đủ vốn cho lot nhỏ nhất → bỏ lệnh."""
    return round(math.floor(lots / step + 1e-9) * step, 8)   # 1e-9: tránh 0.15 thành 0.1499999


def cap_leverage(symbol, lots, price, capital, max_leverage):
    """Chặn lot để notional / vốn ≤ max_leverage."""
    max_lots = max_leverage * capital / notional_usd(symbol, 1, price)
    return min(lots, max_lots)


def stop_position(symbol, capital, risk_pct, entry, stop, max_leverage=20, step=0.01):
    """Số lot để chạm stop thì mất đúng risk_pct vốn (chưa tính trượt giá)."""
    risk_money = capital * risk_pct
    # USD, đổi ở giá stop
    loss_1lot = abs(entry - stop) * CONTRACT[symbol] * fx_rate(symbol, stop)
    lots = risk_money / loss_1lot
    lots = cap_leverage(symbol, lots, entry, capital, max_leverage)
    return round_lots(lots, step)


def vol_target_position(symbol, capital, target_vol, vol, price, forecast=10, max_leverage=5, step=0.01):
    """Khung Carver: vol = vol năm của công cụ, forecast +10 = vị thế chuẩn (scalar). Âm = short."""
    notional = capital * target_vol / vol * forecast / 10           # USD
    lots = abs(notional) / notional_usd(symbol, 1, price)
    lots = cap_leverage(symbol, lots, price, capital, max_leverage)
    return math.copysign(round_lots(lots, step), forecast)
