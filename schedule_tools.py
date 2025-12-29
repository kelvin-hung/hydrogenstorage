
from __future__ import annotations
import numpy as np
import pandas as pd

def build_cycle_schedule(
    total_days: int = 3650,
    dt_days: int = 10,
    inj_rate_ton_day: float = 500.0,
    inj_days: int = 180,
    shutin_days: int = 30,
    prod_rate_ton_day: float = 0.0,
    prod_days: int = 0,
    start_day: int = 0,
    normalize: bool = True,
):
    '''
    Build a simple cyclic schedule in *ton/day*.
    Returns (t_days, q_ton_day).

    Pattern: [injection] -> [shut-in] -> [production] -> repeat
    '''
    if dt_days <= 0:
        raise ValueError("dt_days must be positive")
    if total_days <= 0:
        raise ValueError("total_days must be positive")

    t = np.arange(start_day, start_day + total_days + dt_days, dt_days, dtype=np.float32)

    q = np.zeros_like(t, dtype=np.float32)
    cycle_len = max(1, inj_days + shutin_days + prod_days)

    for idx, day in enumerate(t):
        pos = int(day - start_day) % cycle_len
        if pos < inj_days:
            q[idx] = float(inj_rate_ton_day)
        elif pos < inj_days + shutin_days:
            q[idx] = 0.0
        else:
            q[idx] = -float(prod_rate_ton_day)

    if normalize:
        m = float(np.max(np.abs(q))) if q.size else 1.0
        if m > 0:
            q = (q / m).astype(np.float32)

    return t, q

def schedule_to_dataframe(t, q):
    return pd.DataFrame({"t": np.asarray(t), "q": np.asarray(q)})

def schedule_from_dataframe(df: pd.DataFrame):
    cols = [c.lower().strip() for c in df.columns]
    df = df.copy()
    df.columns = cols
    if "t" not in df.columns or "q" not in df.columns:
        raise ValueError("Schedule must contain columns: t, q")
    t = df["t"].to_numpy(dtype=np.float32)
    q = df["q"].to_numpy(dtype=np.float32)
    return t, q
