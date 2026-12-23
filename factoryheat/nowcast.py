"""Does heat say anything about results before they are published?"""
import numpy as np
import pandas as pd


def _predict(x, y, start):
    """Forecast each quarter from a line fitted to earlier quarters only."""
    out = np.full(len(y), np.nan)
    for t in range(start, len(y)):
        slope, base = np.polyfit(x[:t], y[:t], 1)
        out[t] = base + slope * x[t]
    return out


def evaluate(heat_yoy, revenue_yoy, start=8, shuffles=2000, seed=0):
    """Out-of-sample error against always guessing the past average.

    p_value is how often shuffled heat does at least as well as the real thing.
    """
    df = pd.concat([heat_yoy.rename("x"), revenue_yoy.rename("y")], axis=1).dropna()
    if len(df) < start + 4:
        raise ValueError(f"need at least {start + 4} matching quarters, have {len(df)}")
    x, y = df.x.to_numpy(), df.y.to_numpy()
    pred = _predict(x, y, start)
    base = np.array([y[:t].mean() if t >= start else np.nan for t in range(len(y))])
    mse = lambda p: float(np.nanmean((p - y) ** 2))
    real = mse(pred)
    rng = np.random.default_rng(seed)
    fake = np.array([mse(_predict(rng.permutation(x), y, start)) for _ in range(shuffles)])
    return {
        "quarters": len(df) - start,
        "correlation": float(np.corrcoef(x, y)[0, 1]),
        "skill": 1 - real / mse(base),  # 1 is perfect, 0 is no better than the average
        "p_value": float((1 + (fake <= real).sum()) / (1 + shuffles)),
        "table": df.assign(forecast=pred, baseline=base),
    }
