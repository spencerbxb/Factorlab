from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import pandas as pd

from ..core import (
    FACTORS,
    METHODS,
    SNAPSHOT_METRICS,
    ResearchError,
    StrategyConfig,
    build_metric_buckets,
    construct_weights,
)
from ..demo import synthetic_dataset
from ..sources import (
    get_french_factors,
    get_sp500_tickers,
    get_yahoo_prices,
    get_yahoo_snapshot,
    read_factors_csv,
    read_fundamentals_csv,
    read_prices_csv,
)

class DataActionsMixin:
    def _load_demo(self):
        if self.busy:
            return
        self.prices, self.fundamentals, self.factors = synthetic_dataset()
        self.snapshot = None
        self.data_sources = {"prices": "SYNTHETIC", "fundamentals": "SYNTHETIC",
                             "factors": "SYNTHETIC"}
        self._invalidate_results()
        self._set_sources()
        self.tickers.delete("1.0", "end")
        self.tickers.insert("1.0", " ".join(self.prices.columns))
        self._populate_tree(self.snapshot_tree, pd.DataFrame({"ticker": list(self.prices.columns)}))
        self._log("SYNTHETIC DEMO loaded: 30 fictional SIMxx assets, 2015–2025, synthetic factors."
                  " Never use demo results as empirical evidence.")
        self.status.set("SYNTHETIC DEMO ready. Run backtests to compare three weighting methods.")

    def _import_universe(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All Files", "*.*")])
        if not path:
            return
        try:
            table = pd.read_csv(path)
            if table.empty:
                raise ResearchError("The ticker universe CSV is empty.")
            column = next((c for c in table.columns if str(c).lower() in ("ticker", "symbol", "symbole")), None)
            if column is None:
                raise ResearchError("The ticker universe CSV requires a ticker or symbol column.")
            symbols = list(dict.fromkeys(str(x).strip().upper() for x in table[column].dropna() if str(x).strip()))
            if not symbols:
                raise ResearchError("No valid tickers found in the universe.")
            self.tickers.delete("1.0", "end")
            self.tickers.insert("1.0", " ".join(symbols))
            self._log(f"Ticker universe imported: {len(symbols)} symbols from {path}.")
            self.status.set(f"Universe imported: {len(symbols)} symbols (not guaranteed historical).")
        except Exception as exc:
            self._error(exc)

    def _rank_current_snapshot(self):
        if self.snapshot is None or self.snapshot.empty:
            self._error(ResearchError("Fetch current Yahoo fundamentals first."))
            return
        try:
            factor = self.factor.get()
            method = METHODS[self.single_method.get()]
            config, _ = self._config(method)
            key, direction = FACTORS[factor]
            if key == "momentum" or key == "investment":
                raise ResearchError("The Yahoo snapshot does not provide the required signal for this factor.")
            if key == "profitability":
                key = "roe_proxy"  # ROE is NOT Fama-French operating profitability (RMW).
            data = self.snapshot.copy().set_index("ticker")
            data["signal"] = pd.to_numeric(data[key], errors="coerce")
            data["market_cap"] = pd.to_numeric(data["market_cap"], errors="coerce")
            data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["signal"])
            if key in ("book_to_market", "market_cap"):
                data = data.loc[data["signal"] > 0]
            data["desirability"] = data["signal"] * direction
            data = data.sort_values("desirability", ascending=False)
            weights = construct_weights(data[["signal", "market_cap", "desirability"]], config)
            view = data.reset_index()
            view.insert(0, "rank", range(1, len(view) + 1))
            view["weight_if_selected"] = view["ticker"].map(weights).fillna(0)
            self._populate_tree(self.snapshot_tree, view[["rank", "ticker", "signal", "weight_if_selected", "market_cap", "book_to_market", "roe_proxy"]])
            self._log(f"Snapshot ranked by {factor}, weighting {method}. NO historical backtest. "
                      "ROE is a proxy and differs from RMW.")
            self.status.set("Yahoo snapshot ranking only — not a historical backtest.")
        except Exception as exc:
            self._error(exc)

    def _download_yahoo(self):
        symbols = self._symbols()
        start, end = self.start.get().strip(), self.end.get().strip()
        self._background("Downloading Yahoo Finance prices…",
                         lambda: get_yahoo_prices(symbols, start, end),
                         self._prices_downloaded)

    def _prices_downloaded(self, prices):
        self.prices = prices
        self.data_sources["prices"] = "yfinance (adjusted prices)"
        self._invalidate_results()
        self._set_sources()
        self._log(f"Prices loaded: {len(prices)} months / {len(prices.columns)} tickers, {prices.index[0]}–{prices.index[-1]}.")
        self.status.set("Monthly prices loaded.")

    def _load_sp500(self):
        if self.busy:
            return
        self._background(
            "Loading S&P 500 (SPX) constituents…",
            get_sp500_tickers,
            self._sp500_loaded,
        )

    def _sp500_loaded(self, symbols: list[str]):
        self.tickers.delete("1.0", "end")
        self.tickers.insert("1.0", " ".join(symbols))
        self._log(f"S&P 500 constituents loaded: {len(symbols)} tickers (from datasets/s-and-p-500-companies; dots mapped to '-').")
        self.status.set(f"S&P 500 universe loaded: {len(symbols)} tickers.")

    def _download_snapshot(self):
        symbols = self._symbols()
        if not symbols:
            self._error(ResearchError("Enter at least one ticker symbol or click Load S&P 500."))
            return
        self._background(
            f"Fetching CURRENT Yahoo fundamentals for {len(symbols)} tickers…",
            lambda: get_yahoo_snapshot(
                symbols,
                progress_cb=lambda done, total: self._report_progress(
                    f"Fetching CURRENT Yahoo fundamentals: {done}/{total} tickers…"
                ),
            ),
            self._snapshot_downloaded,
        )

    def _snapshot_downloaded(self, snap):
        self.snapshot = snap
        self._populate_tree(self.snapshot_tree, snap)
        ok_count = int((snap["status"] == "ok").sum()) if "status" in snap.columns else len(snap)
        self._log(f"Yahoo snapshot loaded: {ok_count}/{len(snap)} ok. Value is 1/PB; ROE is a proxy, not RMW. Current snapshot only.")
        self.status.set(f"CURRENT Yahoo fundamentals loaded ({ok_count}/{len(snap)} tickers).")

    def _load_sp500_and_fetch_buckets(self):
        if self.busy:
            return

        def job():
            self._report_progress("Loading S&P 500 (SPX) constituents…")
            symbols = get_sp500_tickers()
            self._report_progress(f"Fetching CURRENT Yahoo fundamentals for {len(symbols)} SPX tickers…")
            snap = get_yahoo_snapshot(
                symbols,
                progress_cb=lambda done, total: self._report_progress(
                    f"Fetching SPX fundamentals: {done}/{total} tickers…"
                ),
            )
            return symbols, snap

        self._background("Loading S&P 500 and fetching current Yahoo fundamentals…", job, self._sp500_snapshot_ready)

    def _sp500_snapshot_ready(self, payload):
        symbols, snap = payload
        self._sp500_loaded(symbols)
        self._snapshot_downloaded(snap)
        self._build_buckets()

    def _build_buckets(self):
        if self.snapshot is None or self.snapshot.empty:
            self._error(ResearchError("Fetch a Yahoo snapshot first or click 'Load SPX + Fetch Yahoo'."))
            return
        try:
            metric_label = self.bucket_metric.get()
            metric_col = SNAPSHOT_METRICS[metric_label]
            step = float(self.bucket_step.get().replace(",", "."))
            min_val = float(self.bucket_min.get().replace(",", "."))
            max_text = self.bucket_max.get().strip()
            max_val = None if max_text == "" else float(max_text.replace(",", "."))
            weight_method = self.bucket_weight.get()
            summary, holdings = build_metric_buckets(
                self.snapshot,
                metric_col=metric_col,
                step=step,
                min_val=min_val,
                max_val=max_val,
                weight_method=weight_method,
            )
        except (KeyError, TypeError, ValueError) as exc:
            self._error(ResearchError(f"Invalid bucket parameter: {exc}"))
            return
        except Exception as exc:
            self._error(exc)
            return

        self.bucket_summary = summary
        self.bucket_holdings = holdings
        choices = ["All", *summary["bucket"].tolist()] if not summary.empty else ["All"]
        self.bucket_filter_combo.configure(values=choices)
        if self.bucket_filter.get() not in choices:
            self.bucket_filter.set("All")
        self._populate_tree(self.bucket_summary_tree, summary)
        self._filter_buckets()
        self._log(
            f"Buckets built for {metric_label} (step={step:g}, weight={weight_method}): "
            f"{len(summary)} tranches across {len(holdings)} tickers. Current snapshot only — not a backtest."
        )
        self.status.set(f"Built {len(summary)} {metric_label} buckets ({len(holdings)} tickers, current snapshot).")
        self.tabs.select(self.bucket_tab)

    def _filter_buckets(self):
        if self.bucket_holdings.empty:
            self._populate_tree(self.bucket_holdings_tree, pd.DataFrame())
            return
        selected = self.bucket_filter.get()
        if selected and selected != "All":
            view = self.bucket_holdings.loc[self.bucket_holdings["bucket"] == selected]
        else:
            view = self.bucket_holdings
        self._populate_tree(self.bucket_holdings_tree, view)

    def _on_bucket_selected(self, _event=None):
        sel = self.bucket_summary_tree.selection()
        if not sel:
            return
        values = self.bucket_summary_tree.item(sel[0], "values")
        if values:
            self.bucket_filter.set(str(values[0]))
            self._filter_buckets()

    def _export_buckets(self):
        if self.bucket_summary.empty or self.bucket_holdings.empty:
            self._error(ResearchError("Nothing to export. Build buckets first."))
            return
        location = filedialog.askdirectory(title="Choose Bucket Export Folder")
        if not location:
            return
        try:
            from datetime import datetime
            folder = Path(location) / ("FactorLab_buckets_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            folder.mkdir(parents=True, exist_ok=False)
            self.bucket_summary.to_csv(folder / "bucket_summary.csv", index=False)
            self.bucket_holdings.to_csv(folder / "bucket_holdings.csv", index=False)
            self._log(f"Buckets exported: {folder}")
            self.status.set(f"Buckets exported to {folder}")
            messagebox.showinfo("Export Complete", f"Bucket CSV files written to:\n{folder}")
        except Exception as exc:
            self._error(exc)

    def _download_french(self):
        model = self.model.get()
        self._background(f"Downloading Kenneth French {model} factors…",
                         lambda: get_french_factors(model),
                         lambda factors: self._factors_loaded(factors, f"French Data Library {model}"))

    def _factors_loaded(self, factors, source):
        self.factors = factors
        self.data_sources["factors"] = source
        self._invalidate_results()
        self._set_sources()
        self._log(f"Factors ({source}): {len(factors)} months, {factors.index.min()}–{factors.index.max()}.")
        self.status.set(f"Factors from {source} loaded.")

    def _import_prices(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All Files", "*.*")])
        if not path:
            return
        try:
            self.prices = read_prices_csv(path)
            self.data_sources["prices"] = str(Path(path).resolve())
            self._invalidate_results()
            self._set_sources()
            self._log(f"Prices imported: {path}")
            self.status.set("Monthly prices CSV loaded.")
        except Exception as exc:
            self._error(exc)

    def _import_fundamentals(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All Files", "*.*")])
        if not path:
            return
        try:
            self.fundamentals = read_fundamentals_csv(path)
            self.data_sources["fundamentals"] = str(Path(path).resolve())
            self._invalidate_results()
            self._set_sources()
            self._log(f"Timestamped historical fundamentals imported: {path}")
            self.status.set("Historical fundamentals loaded.")
        except Exception as exc:
            self._error(exc)

    def _import_factors(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All Files", "*.*")])
        if not path:
            return
        try:
            self._factors_loaded(read_factors_csv(path), str(Path(path).resolve()))
        except Exception as exc:
            self._error(exc)

    def _config(self, method):
        try:
            config = StrategyConfig(
                factor=self.factor.get(), method=method,
                top_fraction=float(self.percent.get().replace(",", ".")) / 100,
                rebalance_months=int(self.frequency.get()),
                transaction_cost_bps=float(self.cost.get().replace(",", ".")),
                max_weight=float(self.max_weight.get().replace(",", ".")) / 100,
                max_fundamental_age_months=int(self.max_age.get()))
            config.validate()
            annual_rf = float(self.rf.get().replace(",", ".")) / 100
            if not (-0.10 < annual_rf < 0.50):
                raise ResearchError("Invalid fallback risk-free rate.")
            return config, annual_rf
        except (TypeError, ValueError) as exc:
            raise ResearchError(f"Invalid numeric parameter: {exc}") from exc
