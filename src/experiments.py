
from datetime import date
from pathlib import Path

import pandas as pd

LOG_PATH = Path(__file__).resolve().parent.parent / \
    "reports" / "experiments_log.csv"
COLUMNS = ["date", "idea", "data", "params", "n_trades",
           "e_r", "sharpe_is", "sharpe_oos", "notes"]


def log_experiment(idea, data, params, n_trades=None, e_r=None,
                   sharpe_is=None, sharpe_oos=None, notes="", path=LOG_PATH):
    row = pd.DataFrame([[date.today().isoformat(), idea, data, str(params), n_trades,
                         e_r, sharpe_is, sharpe_oos, notes]], columns=COLUMNS)
    # ghi thêm 1 dòng; tạo header nếu file chưa có
    row.to_csv(path, mode="a", header=not Path(path).exists(), index=False)


def load_log(path=LOG_PATH):
    return pd.read_csv(path)
