from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import pandas as pd

from matplotlib.figure import Figure

from ..core import METHODS, ResearchError, backtest, compare_methods
from .colors import BG, PANEL, FG, MUTED, BORDER

class AnalysisMixin:
    def _run_backtests(self):
        if self.prices is None:
            self._error(ResearchError("Load historical prices or the synthetic demo before running a backtest."))
            return
        try:
            chosen = list(METHODS.values()) if self.run_all.get() else [METHODS[self.single_method.get()]]
            configs = [self._config(method)[0] for method in chosen]
            annual_rf = self._config(chosen[0])[1]
        except Exception as exc:
            self._error(exc)
            return
        prices, fundamentals, factors = self.prices.copy(), (
            None if self.fundamentals is None else self.fundamentals.copy()), (
            None if self.factors is None else self.factors.copy())

        def job():
            good, errors = {}, {}
            for config in configs:
                try:
                    good[config.method] = backtest(prices, fundamentals, config)
                except ResearchError as exc:
                    errors[config.method] = str(exc)
            if not good:
                raise ResearchError("All weighting methods failed: " + repr(errors))
            scores, models, deltas = compare_methods(good, factors, annual_rf)
            return good, scores, models, deltas, errors
        self._background("Running backtests and regressionsâ€¦", job, self._finished)

    def _finished(self, payload):
        self.results, self.stats, self.regs, self.deltas, errors = payload
        self._populate_tree(self.stats_tree, self.stats)
        summary_cols = ["method", "model", "months", "approx_annual_alpha", "alpha_t", "alpha_p",
                        "r2", "beta_MKT_RF", "beta_SMB", "beta_HML", "beta_RMW", "beta_CMA"]
        self._populate_tree(self.regs_tree, self.regs.reindex(columns=summary_cols) if not self.regs.empty else self.regs)
        delta_cols = ["comparison", "model", "months", "approx_annual_alpha", "alpha_p", "alpha_ci_lower", "alpha_ci_upper"]
        self._populate_tree(self.deltas_tree, self.deltas.reindex(columns=delta_cols) if not self.deltas.empty else self.deltas)
        self._show_weights()
        self._draw_plot()
        for method, issue in errors.items():
            self._log(f"Weighting method {method} unavailable: {issue}")
        for method, result in self.results.items():
            self._log(f"{method}: {len(result.returns)} months, {len(result.trades)} rebalances.")
        if self.factors is None:
            self._log("Regressions unavailable: download Kenneth French factors or import factor CSV.")
        if "SYNTHETIC" in self.data_sources.values():
            self._log("SYNTHETIC RESULTS â€” not suitable for financial or scientific conclusions.")
        self.status.set(f"Backtests complete: {len(self.results)} strategies, {len(self.regs)} regressions.")
        self.tabs.select(self.result_tab)

    def _show_weights(self):
        method = self.show_weights_method.get()
        if method not in self.results:
            method = next(iter(self.results), None)
            if method:
                self.show_weights_method.set(method)
        frame = self.results[method].weights if method else pd.DataFrame()
        self._populate_tree(self.weights_tree, frame)

    def _draw_plot(self):
        self.ax1.clear()
        self.ax2.clear()
        for ax in (self.ax1, self.ax2):
            ax.set_facecolor(PANEL)
            ax.grid(alpha=.15, color="white")
            ax.tick_params(colors=MUTED, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color(BORDER)
        self.ax1.set_title("Cumulative Growth (Base 1)", color=FG, fontsize=11, loc="left")
        self.ax2.set_title("Drawdown from Peak", color=FG, fontsize=11, loc="left")
        if self.results:
            shared = pd.concat({k: v.returns for k, v in self.results.items()}, axis=1).dropna()
            colors = ["#62b6ff", "#ffb56d", "#86d6ad"]
            for (name, series), color in zip(shared.items(), colors):
                curve = (1 + series).cumprod()
                index = curve.index.to_timestamp(how="end")
                self.ax1.plot(index, curve, label=name, color=color, lw=1.9)
                drawdown = curve / curve.cummax() - 1
                self.ax2.plot(index, drawdown * 100, label=name, color=color, lw=1.6)
            self.ax1.legend(facecolor=PANEL, labelcolor=FG, loc="upper left", fontsize=9)
            self.ax2.set_ylabel("%", color=MUTED)
        else:
            self.ax1.text(.5, .5, "No results yet. Load a demo and run backtests.",
                          color=MUTED, ha="center", va="center", transform=self.ax1.transAxes)
        self.canvas.draw_idle()

    def _export(self):
        if not self.results:
            self._error(ResearchError("Nothing to export. Run a backtest first."))
            return
        location = filedialog.askdirectory(title="Choose Report Destination Folder")
        if not location:
            return
        folder = Path(location) / ("FactorLab_export_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        try:
            folder.mkdir(parents=True, exist_ok=False)
            shared = pd.concat({k: v.returns for k, v in self.results.items()}, axis=1)
            shared.to_csv(folder / "monthly_returns.csv", index_label="date")
            self.stats.to_csv(folder / "performance_statistics.csv", index=False)
            self.regs.to_csv(folder / "regressions.csv", index=False)
            self.deltas.to_csv(folder / "alpha_differences.csv", index=False)
            allweights = pd.concat([frame.weights.assign(method=key) for key, frame in self.results.items()],
                                   ignore_index=True)
            allweights.to_csv(folder / "rebalance_weights.csv", index=False)
            alltrades = pd.concat([frame.trades.assign(method=key) for key, frame in self.results.items()],
                                  ignore_index=True)
            alltrades.to_csv(folder / "trades.csv", index=False)
            if self.prices is not None:
                self.prices.to_csv(folder / "monthly_prices.csv", index_label="date")
            if self.fundamentals is not None:
                self.fundamentals.to_csv(folder / "historical_fundamentals.csv", index=False)
            if self.factors is not None:
                self.factors.to_csv(folder / "factor_returns_decimal.csv", index_label="date")
            self.fig.savefig(folder / "performance_charts.png", dpi=160, facecolor=BG)
            settings = {
                "application": "FactorLab 1.1 English", "exported_at": datetime.now().isoformat(),
                "data_sources": self.data_sources, "factor": self.factor.get(),
                "methods": list(self.results), "top_fraction": self.percent.get(),
                "rebalance_months": self.frequency.get(), "cost_bps": self.cost.get(),
                "max_weight_percent": self.max_weight.get(), "max_age_months": self.max_age.get(),
                "fallback_rf_percent_annual": self.rf.get(),
                "critical_warnings": [
                    "Yahoo prices and current snapshots are insufficient to reconstruct a historical investment universe.",
                    "Fundamentals must be point-in-time and available as of their publication dates.",
                    "Synthetic demos are not empirical research results.",
                    "Yahoo may omit delisted or missing observations; missing returns are never replaced with zero.",
                    "Momentum signal: P[t-2] / P[t-12] - 1; decisions occur at t and returns at t+1.",
                ]}
            (folder / "research_config_and_warnings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
            self._log(f"EXPORT : {folder}")
            self.status.set(f"Results exported to {folder}")
            messagebox.showinfo("Export Complete", f"Files written to:\n{folder}")
        except Exception as exc:
            self._error(exc)

    def _methodology(self):
        messagebox.showinfo("FactorLab â€” Methodology",
            "1. Factor ranking occurs at the end of month t; returns occur in month t+1.\n\n"
            "2. Fundamentals are eligible only when available_date <= the end of month t. "
            "Use the PUBLICATION date, not the accounting period-end.\n\n"
            "3. Factor-strength weighting uses percentile ranks within the selected universe, "
            "not raw valuation or profitability ratios.\n\n"
            "4. Market-cap weighting requires historical market_cap, not current market cap.\n\n"
            "5. Weights drift between rebalances; costs apply to the sum of purchases and sales "
            "(a full round trip counts twice).\n\n"
            "6. OLS regressions use monthly excess returns and HAC standard errors with 3 lags; "
            "annualized alpha â‰ˆ 12 Ã— monthly alpha. Strategy alpha differences are tested.\n\n"
            "7. Momentum = P[t-2] / P[t-12] - 1. Sufficient price history is required.\n\n"
            "8. Demo data is fully SYNTHETIC. Rigorous research requires a survivorship-bias-free universe, "
            "point-in-time fundamentals, and verification of delistings, dividends and fees.")
