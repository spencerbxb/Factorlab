"""FactorLab Tkinter application assembly and entry point."""
from __future__ import annotations

import queue
import tkinter as tk

import pandas as pd

from .colors import BG
from .ui import UiMixin
from .runtime import RuntimeMixin
from .data_actions import DataActionsMixin
from .analysis import AnalysisMixin
from ..core import BacktestResult

class FactorLabApp(UiMixin, RuntimeMixin, DataActionsMixin, AnalysisMixin):
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("FactorLab — Factor Investing Research")
        self.root.geometry("1250x850")
        self.root.minsize(1010, 720)
        self.root.configure(background=BG)
        self._style()

        self.prices = None
        self.fundamentals = None
        self.factors = None
        self.snapshot = None
        self.results: dict[str, BacktestResult] = {}
        self.stats = pd.DataFrame()
        self.regs = pd.DataFrame()
        self.deltas = pd.DataFrame()
        self.bucket_summary = pd.DataFrame()
        self.bucket_holdings = pd.DataFrame()
        self.data_sources = {"prices": "none", "fundamentals": "none", "factors": "none"}
        self.busy = False
        self.work_queue = queue.Queue()

        self.start = tk.StringVar(value="2015-01-01")
        self.end = tk.StringVar(value="2025-12-31")
        self.factor = tk.StringVar(value="Value (B/M)")
        self.model = tk.StringVar(value="FF5")
        self.percent = tk.StringVar(value="40")
        self.frequency = tk.StringVar(value="3")
        self.cost = tk.StringVar(value="10")
        self.max_weight = tk.StringVar(value="50")
        self.max_age = tk.StringVar(value="18")
        self.run_all = tk.BooleanVar(value=True)
        self.single_method = tk.StringVar(value="Equal Weight")
        self.rf = tk.StringVar(value="2.0")
        self.show_weights_method = tk.StringVar(value="equal")
        self.bucket_metric = tk.StringVar(value="P/E (Trailing)")
        self.bucket_step = tk.StringVar(value="10")
        self.bucket_min = tk.StringVar(value="0")
        self.bucket_max = tk.StringVar(value="60")
        self.bucket_weight = tk.StringVar(value="equal")
        self.bucket_filter = tk.StringVar(value="All")
        self.status = tk.StringVar(value="Load synthetic demo data or your own historical data to get started.")
        self.data_status = tk.StringVar(value="Prices: none | Fundamentals: none | Factors: none")

        self._menu()
        self._build_ui()
        self.root.after(120, self._poll_queue)
        self._log("FactorLab is ready. Open Data and select Load Synthetic Demo to try it offline.")
        self._log("WARNING: Current Yahoo fundamental snapshots are never used in historical backtests.")

def launch():
    root = tk.Tk()
    FactorLabApp(root)
    root.mainloop()
