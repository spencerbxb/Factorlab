"""Framework-independent factor screening, portfolio backtesting and regression.

Conventions:
- Adjusted prices in ticker columns with a monthly DatetimeIndex or PeriodIndex.
- available_date is the date fundamentals became PUBLIC, not the fiscal year-end.
- Portfolios are formed at month-end t; returns are realized in month t+1.
- Kenneth French factor returns are monthly decimals, not percentages.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt
from typing import Optional

import numpy as np
import pandas as pd

FACTORS = {
    "Value (B/M)": ("book_to_market", 1),
    "Size (Small Cap)": ("market_cap", -1),
    "Profitability": ("profitability", 1),
    "Investment (Low)": ("investment", -1),
    "Momentum 12–2": ("momentum", 1),
}
METHODS = {
    "Equal Weight": "equal",
    "Market Cap Weight": "cap",
    "Factor Strength Weight": "strength",
}
SNAPSHOT_METRICS = {
    "P/E (Trailing)": "trailing_pe",
    "P/E (Forward)": "forward_pe",
    "Book-to-Market (1/PB)": "book_to_market",
    "Market Cap": "market_cap",
    "ROE Proxy": "roe_proxy",
}


class ResearchError(ValueError):
    """Validation error intended for direct display in the GUI."""


@dataclass(frozen=True)
class StrategyConfig:
    factor: str = "Value (B/M)"
    method: str = "equal"
    top_fraction: float = 0.4
    rebalance_months: int = 3
    transaction_cost_bps: float = 10
    max_weight: float = 1.0
    max_fundamental_age_months: int = 18

    def validate(self) -> None:
        if self.factor not in FACTORS:
            raise ResearchError(f"Unknown factor: {self.factor}")
        if self.method not in METHODS.values():
            raise ResearchError(f"Unknown weighting method: {self.method}")
        if not (0 < self.top_fraction <= 1):
            raise ResearchError("The selected fraction must be between 0 (exclusive) and 1 (inclusive).")
        if self.rebalance_months not in (1, 3, 6, 12):
            raise ResearchError("Rebalance interval must be 1, 3, 6, or 12 months.")
        if not (0 <= self.transaction_cost_bps <= 1000):
            raise ResearchError("Transaction costs must be between 0 and 1,000 basis points.")
        if not (0 < self.max_weight <= 1):
            raise ResearchError("Maximum position weight must be greater than 0 and at most 1.")
        if not (1 <= self.max_fundamental_age_months <= 60):
            raise ResearchError("Maximum fundamental age must be 1 to 60 months.")


@dataclass
class BacktestResult:
    name: str
    returns: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    warnings: list[str]


def monthly_prices(prices: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ResearchError("No price data available.")
    p = prices.copy()
    if isinstance(p.index, pd.DatetimeIndex):
        if p.index.tz is not None:
            p.index = p.index.tz_localize(None)
        p.index = p.index.to_period("M")
        p = p.groupby(level=0).last()
    elif isinstance(p.index, pd.PeriodIndex):
        p.index = p.index.asfreq("M")
        p = p.groupby(level=0).last()
    else:
        raise ResearchError("Price dates must form a DatetimeIndex or PeriodIndex.")
    p = p.sort_index()
    # Preserve missing calendar months so multi-month price changes are not treated
    # as single-month returns.
    p = p.reindex(pd.period_range(p.index.min(), p.index.max(), freq="M"))
    p.columns = [str(t).strip().upper() for t in p.columns]
    if p.columns.duplicated().any():
        raise ResearchError("Duplicate tickers in price data.")
    p = p.apply(pd.to_numeric, errors="coerce")
    p = p.where(p > 0)
    if len(p) < 3:
        raise ResearchError("At least 3 months of prices are required.")
    if p.notna().sum().sum() == 0:
        raise ResearchError("No valid positive prices were found.")
    return p


def normalize_fundamentals(frame: Optional[pd.DataFrame]) -> pd.DataFrame:
    cols = ["available_date", "ticker", "market_cap", "book_to_market", "profitability", "investment"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=cols)
    f = frame.copy()
    f.columns = [str(c).strip().lower() for c in f.columns]
    mandatory = {"available_date", "ticker"}
    if not mandatory.issubset(f.columns):
        raise ResearchError("The fundamentals CSV must include available_date and ticker.")
    f["available_date"] = pd.to_datetime(f["available_date"], errors="coerce", utc=True).dt.tz_localize(None)
    f["ticker"] = f["ticker"].astype(str).str.strip().str.upper()
    for col in cols[2:]:
        if col not in f:
            f[col] = np.nan
        f[col] = pd.to_numeric(f[col], errors="coerce")
    f = f.loc[f["available_date"].notna() & f["ticker"].ne("")].copy()
    if f.empty:
        raise ResearchError("No valid fundamental observations found.")
    if f.duplicated(["ticker", "available_date"]).any():
        raise ResearchError("Duplicate ticker/available_date pairs in fundamentals.")
    return f[cols].sort_values(["ticker", "available_date"]).reset_index(drop=True)


def fundamentals_asof(fundamentals: pd.DataFrame, formation_month: pd.Period,
                        tickers: list[str], age_limit: int = 18) -> pd.DataFrame:
    """Latest published fundamentals available by the portfolio formation date."""
    if fundamentals is None or fundamentals.empty:
        return pd.DataFrame(index=pd.Index([], name="ticker"))
    cutoff = formation_month.to_timestamp(how="end").normalize()
    candidates = fundamentals.loc[
        fundamentals["available_date"].le(cutoff)
        & fundamentals["ticker"].isin(tickers)
    ].sort_values("available_date")
    if candidates.empty:
        return pd.DataFrame(index=pd.Index([], name="ticker"))
    last = candidates.drop_duplicates("ticker", keep="last").set_index("ticker")
    # Limit the age of observations to exclude stale fundamentals.
    ages = (formation_month.year - last["available_date"].dt.year) * 12 + (
        formation_month.month - last["available_date"].dt.month
    )
    return last.loc[ages <= age_limit]


def momentum_signal(prices: pd.DataFrame, formation_idx: int) -> pd.Series:
    """P[t-2] / P[t-12] - 1: skips the two latest monthly observations."""
    if formation_idx < 12:
        return pd.Series(dtype=float)
    base = prices.iloc[formation_idx - 12]
    recent = prices.iloc[formation_idx - 2]
    result = (recent / base - 1).replace([np.inf, -np.inf], np.nan)
    return result.dropna()


def eligible_scores(prices: pd.DataFrame, fundamentals: pd.DataFrame,
                    month_idx: int, config: StrategyConfig) -> pd.DataFrame:
    period = prices.index[month_idx]
    tickers = [t for t in prices.columns if pd.notna(prices.iloc[month_idx][t])]
    key, orientation = FACTORS[config.factor]
    if key == "momentum":
        score = momentum_signal(prices, month_idx)
        rows = pd.DataFrame({"signal": score})
        if fundamentals is not None and not fundamentals.empty:
            snapshot = fundamentals_asof(
                fundamentals, period, tickers, config.max_fundamental_age_months
            )
            rows["market_cap"] = snapshot.get("market_cap")
        else:
            rows["market_cap"] = np.nan
    else:
        snapshot = fundamentals_asof(
            fundamentals, period, tickers, config.max_fundamental_age_months
        )
        if snapshot.empty:
            return pd.DataFrame(columns=["signal", "market_cap", "desirability"])
        rows = pd.DataFrame(index=snapshot.index)
        rows["signal"] = snapshot[key]
        rows["market_cap"] = snapshot["market_cap"]
        if key == "market_cap":
            rows = rows.loc[rows["signal"] > 0]
        if key == "book_to_market":
            rows = rows.loc[rows["signal"] > 0]
    rows = rows.loc[rows.index.intersection(tickers)].copy()
    rows["signal"] = pd.to_numeric(rows["signal"], errors="coerce")
    rows = rows.replace([np.inf, -np.inf], np.nan).dropna(subset=["signal"])
    rows["desirability"] = rows["signal"] * orientation
    return rows.sort_values(["desirability"], ascending=False)


def cap_weights(raw: pd.Series, maximum: float) -> pd.Series:
    """Project positive raw weights onto the simplex with a uniform cap."""
    raw = raw.astype(float)
    if raw.empty:
        raise ResearchError("No assets were selected.")
    if (raw <= 0).any() or (~np.isfinite(raw)).any():
        raise ResearchError("Raw weights must be positive and finite.")
    n = len(raw)
    if n * maximum < 1 - 1e-10:
        raise ResearchError(f"Maximum weight {maximum:.0%} is infeasible with {n} holdings.")
    weights = pd.Series(0., index=raw.index)
    free = list(raw.index)
    remaining = 1.0
    for _ in range(n + 1):
        if not free:
            break
        allocations = raw.loc[free] / raw.loc[free].sum() * remaining
        over = allocations[allocations > maximum + 1e-12]
        if over.empty:
            weights.loc[free] = allocations
            remaining = 0.0
            break
        weights.loc[over.index] = maximum
        remaining -= maximum * len(over)
        free = [x for x in free if x not in over.index]
    if abs(weights.sum() - 1) > 1e-8:
        raise ResearchError("Weight capping failed to sum to one.")
    return weights


def construct_weights(scores: pd.DataFrame, config: StrategyConfig) -> pd.Series:
    if scores.empty:
        raise ResearchError("No assets meet the factor selection criteria.")
    count = max(1, ceil(config.top_fraction * len(scores)))
    selected = scores.nlargest(count, "desirability")
    if config.method == "equal":
        raw = pd.Series(1., index=selected.index)
    elif config.method == "cap":
        caps = selected["market_cap"]
        if caps.isna().any() or (caps <= 0).any():
            raise ResearchError("Market-cap weighting requires valid historical market_cap for every selected asset.")
        raw = caps.astype(float)
    else:
        # Positive percentile ranks avoid negative weights and incomparable raw units.
        ranks = scores["desirability"].rank(pct=True, method="average")
        raw = ranks.loc[selected.index].astype(float)
    return cap_weights(raw, config.max_weight).sort_values(ascending=False)


def backtest(prices: pd.DataFrame, fundamentals: Optional[pd.DataFrame],
             config: StrategyConfig) -> BacktestResult:
    config.validate()
    p = monthly_prices(prices)
    f = normalize_fundamentals(fundamentals)
    if config.factor != "Momentum 12–2" and f.empty:
        raise ResearchError("This factor requires historical fundamentals with an available_date column.")
    returns = p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    series: dict[pd.Period, float] = {}
    rows: list[dict] = []
    trades: list[dict] = []
    warnings: list[str] = []
    weights = pd.Series(dtype=float)
    first_form_idx: int | None = None
    last_rebalance = -1000
    cost = config.transaction_cost_bps / 10000
    for j in range(1, len(p)):
        formation_idx = j - 1
        month = p.index[j]
        formation_month = p.index[formation_idx]
        rebalance = (weights.empty or (formation_idx - last_rebalance >= config.rebalance_months))
        turnover = 0.0
        if rebalance:
            scores = eligible_scores(p, f, formation_idx, config)
            if scores.empty:
                if weights.empty:
                    continue  # Pre-formation observations are outside the test sample.
                raise ResearchError(f"No factor data is available at {formation_month}.")
            new_weights = construct_weights(scores, config)
            names = weights.index.union(new_weights.index)
            turnover = (weights.reindex(names, fill_value=0) -
                        new_weights.reindex(names, fill_value=0)).abs().sum()
            # Initial setup uses one-way trading; later turnover measures buys + sells.
            weights = new_weights
            last_rebalance = formation_idx
            if first_form_idx is None:
                first_form_idx = formation_idx
            trades.append({"date": str(month), "formation_date": str(formation_month),
                           "turnover": turnover, "cost_fraction": turnover * cost,
                           "holdings": len(weights)})
            for ticker, w in weights.items():
                rows.append({"date": str(month), "formation_date": str(formation_month),
                             "ticker": ticker, "weight": float(w), "signal": float(scores.loc[ticker, "signal"])})
        observed = returns.loc[month].reindex(weights.index)
        if observed.isna().any():
            missing = ", ".join(observed.index[observed.isna()].tolist())
            raise ResearchError(f"Missing holding returns in {month}: {missing}. "
                                "Do not replace missing holding returns with zero.")
        gross = float(weights.dot(observed))
        net = gross - turnover * cost
        if net <= -1:
            raise ResearchError(f"Total loss or excessive trading costs in {month}.")
        series[month] = net
        # Let portfolio weights drift with realized returns between rebalances.
        weights = weights * (1 + observed) / (1 + gross)
    if not series:
        raise ResearchError("No returns: extend the period or supply fundamentals available at earlier dates.")
    if len(series) < 12:
        warnings.append("Fewer than 12 months in sample: summary statistics may be unreliable.")
    return BacktestResult(
        name=config.method,
        returns=pd.Series(series, name=config.method, dtype=float).sort_index(),
        weights=pd.DataFrame(rows),
        trades=pd.DataFrame(trades),
        warnings=warnings,
    )


def metrics(returns: pd.Series, rf_monthly: Optional[pd.Series] = None,
            annual_rf_fallback: float = 0.02, turnover: Optional[pd.DataFrame] = None) -> dict:
    r = returns.dropna().astype(float)
    if r.empty:
        raise ResearchError("No returns available to compute performance statistics.")
    if rf_monthly is None or rf_monthly.empty:
        rf = pd.Series((1 + annual_rf_fallback) ** (1 / 12) - 1, index=r.index)
    else:
        rf = rf_monthly.reindex(r.index)
        if rf.isna().any():
            raise ResearchError("The risk-free rate does not cover the requested period.")
    curve = (1 + r).cumprod()
    curve = pd.concat([pd.Series([1.], index=[r.index[0] - 1]), curve])
    drawdown = curve / curve.cummax() - 1
    vol = float(r.std(ddof=1) * sqrt(12)) if len(r) > 1 else np.nan
    excess_std = float((r - rf).std(ddof=1)) if len(r) > 1 else np.nan
    sharpe = float((r - rf).mean() / excess_std * sqrt(12)) if excess_std > 1e-12 else np.nan
    annual_turnover = np.nan
    if turnover is not None and not turnover.empty:
        annual_turnover = float(turnover["turnover"].sum() * 12 / len(r))
    return {
        "months": len(r),
        "annual_return": float(curve.iloc[-1] ** (12 / len(r)) - 1),
        "annual_volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "positive_months": float((r > 0).mean()),
        "annual_turnover": annual_turnover,
    }


def normalize_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Expect monthly period-indexed returns expressed as decimals."""
    if df is None or df.empty:
        raise ResearchError("No Fama-French factor data found.")
    x = df.copy()
    x.columns = [str(c).strip().replace("Mkt-RF", "MKT_RF") for c in x.columns]
    if isinstance(x.index, pd.DatetimeIndex):
        if x.index.tz is not None:
            x.index = x.index.tz_localize(None)
        x.index = x.index.to_period("M")
    elif isinstance(x.index, pd.PeriodIndex):
        x.index = x.index.asfreq("M")
    else:
        x.index = pd.PeriodIndex(x.index.astype(str), freq="M")
    needed = ["MKT_RF", "SMB", "HML", "RF"]
    if not set(needed).issubset(x.columns):
        raise ResearchError(f"Missing Fama-French columns: {set(needed) - set(x.columns)}")
    x = x.apply(pd.to_numeric, errors="coerce")
    if x.index.has_duplicates:
        raise ResearchError("Duplicate dates in factor data.")
    return x.sort_index()


def regression(portfolio: pd.Series, factors: pd.DataFrame, model: str = "FF5",
               hac_lags: int = 3, difference: bool = False) -> dict:
    import statsmodels.api as sm
    fac = normalize_factors(factors)
    columns = {
        "CAPM": ["MKT_RF"],
        "FF3": ["MKT_RF", "SMB", "HML"],
        "FF5": ["MKT_RF", "SMB", "HML", "RMW", "CMA"],
    }.get(model)
    if columns is None:
        raise ResearchError(f"Unknown regression model: {model}")
    if not set(columns).issubset(fac.columns):
        raise ResearchError(f"Missing columns for {model}: {set(columns) - set(fac.columns)}")
    dependent = portfolio.astype(float).rename("return")
    if isinstance(dependent.index, pd.DatetimeIndex):
        dependent.index = dependent.index.to_period("M")
    data = pd.concat([dependent, fac[[*columns, "RF"]]], axis=1, join="inner").dropna()
    minimum = len(columns) + 8
    if len(data) < minimum:
        raise ResearchError(f"Insufficient data for {model}: {len(data)} months (minimum {minimum}).")
    # The risk-free rate cancels when comparing two strategy returns (A - B).
    y = data["return"] if difference else data["return"] - data["RF"]
    X = sm.add_constant(data[columns], has_constant="add")
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": min(hac_lags, len(data) - 1)})
    alpha = float(fit.params["const"])
    result = {
        "model": model, "months": len(data), "monthly_alpha": alpha,
        "approx_annual_alpha": 12 * alpha, "alpha_t": float(fit.tvalues["const"]),
        "alpha_p": float(fit.pvalues["const"]), "r2": float(fit.rsquared),
        "alpha_ci_lower": float(fit.conf_int().loc["const", 0]) * 12,
        "alpha_ci_upper": float(fit.conf_int().loc["const", 1]) * 12,
    }
    for col in columns:
        result[f"beta_{col}"] = float(fit.params[col])
        result[f"p_{col}"] = float(fit.pvalues[col])
    return result


def compare_methods(results: dict[str, BacktestResult], factors: Optional[pd.DataFrame],
                    annual_rf_fallback: float = 0.02) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not results:
        raise ResearchError("No results to compare.")
    # Align portfolios to the same months before comparing statistics.
    shared = pd.concat({k: v.returns for k, v in results.items()}, axis=1).dropna()
    if shared.empty:
        raise ResearchError("The strategies have no months in common.")
    fac = normalize_factors(factors) if factors is not None and not factors.empty else None
    stats, models, differences = [], [], []
    for name, bt in results.items():
        s = metrics(shared[name], fac["RF"] if fac is not None else None,
                    annual_rf_fallback, bt.trades)
        stats.append({"method": name, **s})
        if fac is not None:
            for mod in ("CAPM", "FF3", "FF5"):
                try:
                    models.append({"method": name, **regression(shared[name], fac, mod)})
                except ResearchError:
                    pass
    if fac is not None and len(results) >= 2:
        names = list(shared.columns)
        for a_idx, name_a in enumerate(names):
            for name_b in names[a_idx + 1:]:
                delta = shared[name_a] - shared[name_b]
                for mod in ("CAPM", "FF3", "FF5"):
                    try:
                        differences.append({"comparison": f"{name_a} − {name_b}",
                                            **regression(delta, fac, mod, difference=True)})
                    except ResearchError:
                        pass
    return pd.DataFrame(stats), pd.DataFrame(models), pd.DataFrame(differences)


def _fmt_edge(val: float) -> str:
    return str(int(val)) if float(val).is_integer() else f"{val:g}"


def build_metric_buckets(
    snapshot: pd.DataFrame,
    metric_col: str,
    step: float,
    min_val: float = 0.0,
    max_val: Optional[float] = 60.0,
    weight_method: str = "equal",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group a current snapshot into fixed-width metric buckets (e.g. P/E 0–10, 10–20, ...).

    This operates on a cross-sectional snapshot only and is not a historical backtest.
    """
    if snapshot is None or snapshot.empty:
        raise ResearchError("Fetch a Yahoo snapshot first (or click Load SPX + Fetch Yahoo).")
    if metric_col not in snapshot.columns:
        raise ResearchError(f"Metric column not available in snapshot: {metric_col}")
    if not np.isfinite(step) or step <= 0:
        raise ResearchError("Bin size must be a positive number.")
    if not np.isfinite(min_val):
        raise ResearchError("Minimum bound must be a finite number.")
    if max_val is not None and (not np.isfinite(max_val) or max_val <= min_val):
        raise ResearchError("Maximum bound must be greater than minimum bound.")
    if weight_method not in ("equal", "cap"):
        raise ResearchError("Weight method must be 'equal' or 'cap'.")

    df = snapshot.copy()
    if "ticker" not in df.columns:
        raise ResearchError("Snapshot must include a ticker column.")
    df["metric_value"] = pd.to_numeric(df[metric_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if "market_cap" in df.columns:
        df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    else:
        df["market_cap"] = np.nan
    if "name" not in df.columns:
        df["name"] = ""

    valid = df["metric_value"].dropna()
    if valid.empty:
        raise ResearchError(f"No valid numeric values found for '{metric_col}'.")

    if max_val is None:
        upper_data = float(valid.max())
        if upper_data <= min_val:
            upper_edge = min_val + step
        else:
            steps = max(1, ceil((upper_data - min_val) / step))
            if steps > 50:
                raise ResearchError("Too many automatic buckets (>50). Increase bin size or set a Max bound.")
            upper_edge = min_val + steps * step
    else:
        upper_edge = float(max_val)
        if ceil((upper_edge - min_val) / step) > 200:
            raise ResearchError("Too many buckets (>200). Increase bin size or narrow Min/Max.")

    edges = []
    edge = float(min_val)
    while edge < upper_edge - 1e-12:
        edges.append(edge)
        edge += float(step)
    edges.append(upper_edge)

    labels = [f"{_fmt_edge(edges[i])}–{_fmt_edge(edges[i + 1])}" for i in range(len(edges) - 1)]
    neg_label = f"< {_fmt_edge(min_val)}"
    overflow_label = f"{_fmt_edge(upper_edge)}+"
    missing_label = "Missing"

    bucket_names = []
    for val in df["metric_value"]:
        if pd.isna(val):
            bucket_names.append(missing_label)
        elif val < min_val:
            bucket_names.append(neg_label)
        elif val >= upper_edge:
            bucket_names.append(overflow_label)
        else:
            idx = min(int((val - min_val) // step), len(labels) - 1)
            bucket_names.append(labels[idx])
    df["bucket"] = bucket_names

    order = [neg_label, *labels, overflow_label, missing_label]
    summary_rows = []
    holding_parts = []
    for bname in order:
        part = df.loc[df["bucket"] == bname].copy()
        if part.empty:
            continue
        if bname == missing_label:
            part["weight"] = np.nan
        elif weight_method == "cap":
            caps = part["market_cap"].where(part["market_cap"] > 0)
            total_cap = caps.sum(min_count=1)
            if pd.notna(total_cap) and total_cap > 0:
                part["weight"] = (caps / total_cap).fillna(0.0)
            else:
                part["weight"] = np.nan
        else:
            part["weight"] = 1.0 / len(part)
        part = part.sort_values(
            ["weight", "metric_value", "ticker"],
            ascending=[False, True, True],
            na_position="last",
        )
        preview = ", ".join(part["ticker"].astype(str).head(10).tolist())
        if len(part) > 10:
            preview += f" (+{len(part) - 10})"
        summary_rows.append({
            "bucket": bname,
            "count": int(len(part)),
            "avg_metric": float(part["metric_value"].mean()) if part["metric_value"].notna().any() else np.nan,
            "median_metric": float(part["metric_value"].median()) if part["metric_value"].notna().any() else np.nan,
            "total_market_cap": float(part["market_cap"].where(part["market_cap"] > 0).sum(min_count=1))
            if part["market_cap"].notna().any() else np.nan,
            "tickers": preview,
        })
        holding_parts.append(part)

    holdings = pd.concat(holding_parts, ignore_index=True) if holding_parts else pd.DataFrame()
    keep_cols = [
        c for c in ("bucket", "ticker", "name", "metric_value", "weight",
                    "market_cap", "trailing_pe", "forward_pe", "book_to_market", "roe_proxy")
        if c in holdings.columns
    ]
    return pd.DataFrame(summary_rows), holdings[keep_cols] if keep_cols else pd.DataFrame()

