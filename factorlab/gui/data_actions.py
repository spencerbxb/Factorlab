from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import pandas as pd

from ..core import FACTORS, METHODS, ResearchError, StrategyConfig, construct_weights
from ..demo import synthetic_dataset
from ..sources import (get_french_factors, get_yahoo_prices, get_yahoo_snapshot,
                  read_factors_csv, read_fundamentals_csv, read_prices_csv)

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

    def _download_snapshot(self):
        symbols = self._symbols()
        if len(symbols) > 30:
            messagebox.showwarning("Limit", "Limit current Yahoo snapshot requests to 30 tickers.")
            return
        self._background("Fetching CURRENT Yahoo fundamentals…",
                         lambda: get_yahoo_snapshot(symbols), self._snapshot_downloaded)

    def _snapshot_downloaded(self, snap):
        self.snapshot = snap
        self._populate_tree(self.snapshot_tree, snap)
        self._log("Yahoo snapshot displayed. Value is approximated as 1/PB; ROE is a proxy, not RMW.")
        self.status.set("CURRENT Yahoo fundamentals loaded (not usable for historical backtests).")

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
