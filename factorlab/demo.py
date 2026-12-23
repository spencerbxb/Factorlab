"""Synthetic sample data for exploring FactorLab offline. Never use it in research."""
import numpy as np
import pandas as pd


def synthetic_dataset(seed: int = 2026):
    rng = np.random.default_rng(seed)
    months = pd.period_range("2015-01", "2025-12", freq="M")
    names = [f"SIM{i:02d}" for i in range(1, 31)]
    n, k = len(months), len(names)
    market = rng.normal(.007, .037, n)
    smb = rng.normal(.001, .02, n)
    hml = rng.normal(.002, .02, n)
    rmw = rng.normal(.002, .012, n)
    cma = rng.normal(.001, .012, n)
    rf = np.full(n, .0015)
    factors = pd.DataFrame({"MKT_RF": market - rf, "SMB": smb, "HML": hml,
                            "RMW": rmw, "CMA": cma, "RF": rf}, index=months)
    size = rng.uniform(7, 12, k)
    value = rng.uniform(.15, 2, k)
    profitable = rng.uniform(-.05, .30, k)
    investment = rng.uniform(-.1, .3, k)
    bsize = (11 - size) / 3
    bvalue = (value - .7)
    path = np.zeros((n, k))
    path[0] = 20 + rng.uniform(0, 80, k)
    for t in range(1, n):
        noise = rng.normal(0, .028, k)
        ret = (market[t] + bsize * smb[t] + bvalue * hml[t]
               + profitable * rmw[t] - investment * cma[t] + noise)
        path[t] = path[t - 1] * np.maximum(.02, 1 + ret)
    prices = pd.DataFrame(path, index=months, columns=names)
    fundamentals = []
    for i, period in enumerate(months):
        if i % 3 != 0:
            continue
        pub_date = period.to_timestamp(how="start") + pd.Timedelta(days=10)
        for j, name in enumerate(names):
            fundamentals.append({
                "available_date": pub_date, "ticker": name,
                "market_cap": float(np.exp(size[j]) * path[i, j] / 50),
                "book_to_market": float(np.clip(value[j] + rng.normal(0, .045), .05, 4)),
                "profitability": float(profitable[j] + rng.normal(0, .02)),
                "investment": float(investment[j] + rng.normal(0, .02))
            })
    return prices, pd.DataFrame(fundamentals), factors
