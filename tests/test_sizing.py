import pandas as pd
import numpy as np
from src import sizing


BALANCE = 10000.0
RISK_PCT = 0.005

eurusd_lot = sizing.stop_position(
    "EURUSD", BALANCE, RISK_PCT, 1.2, 1.2 - 28.9*0.0001
)

print(eurusd_lot)
