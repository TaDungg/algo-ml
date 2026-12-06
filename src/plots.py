from pathlib import Path
import matplotlib.pyplot as plt


def plot_equity(returns, title, path=None, benchmark=None):
    equity = (1 + returns.fillna(0)).cumprod()            # vốn bắt đầu từ 1
    drawdown = (equity / equity.cummax() - 1) * 100

    fig, (ax_eq, ax_dd) = plt.subplots(2, 1, sharex=True, figsize=(10, 6),
                                       gridspec_kw={"height_ratios": [3, 1]})
    ax_eq.plot(equity.index, equity, color="blue", label="Chiến lược")
    if benchmark is not None:                              # vd: mua và nắm giữ
        bench = (1 + benchmark.fillna(0)).cumprod()
        ax_eq.plot(bench.index, bench, color="gray", label="Mua và nắm giữ")
        ax_eq.legend()
    ax_eq.set_title(title)
    ax_eq.set_ylabel("Equity")

    ax_dd.fill_between(drawdown.index, drawdown, 0, color="red", alpha=0.3)
    ax_dd.set_ylabel("Drawdown (%)")

    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
