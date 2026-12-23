from __future__ import annotations

import tkinter as tk
from tkinter import scrolledtext, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..core import FACTORS, METHODS
from .colors import BG, PANEL, FG, MUTED, ACCENT, BORDER

def compact(value, pct=False):
    if value is None or pd.isna(value):
        return "â€”"
    if pct:
        return f"{float(value):.2%}"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}"
    return str(value)


class UiMixin:
    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=FG, font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=PANEL, foreground=FG, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("PanelMuted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI", 19, "bold"))
        style.configure("Subtitle.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 7),
                        background="#e8edf0", foreground=FG, bordercolor=BORDER)
        style.map("TButton", background=[("active", "#dce5e8"), ("disabled", "#edf0f2")],
                  foreground=[("disabled", MUTED)])
        style.configure("Accent.TButton", background=ACCENT, foreground="white")
        style.map("Accent.TButton", background=[("active", "#10584f")])
        style.configure("TEntry", fieldbackground=PANEL, foreground=FG,
                        insertcolor=FG, bordercolor=BORDER, padding=6)
        style.configure("TCombobox", fieldbackground=PANEL, background="#e8edf0",
                        foreground=FG, arrowcolor=FG, bordercolor=BORDER, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)],
                  foreground=[("readonly", FG)])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED,
                        padding=(17, 10), font=("Segoe UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", PANEL)],
                  foreground=[("selected", ACCENT)])
        style.configure("TLabelframe", background=BG, foreground=ACCENT, bordercolor=BORDER)
        style.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                        font=("Segoe UI", 10, "bold"))
        style.configure("Treeview", background=PANEL, foreground=FG, fieldbackground=PANEL,
                        rowheight=27, borderwidth=0, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", background="#e8edf0", foreground=FG,
                        font=("Segoe UI", 9, "bold"), padding=6)
        style.map("Treeview", background=[("selected", "#d9ebe7")], foreground=[("selected", FG)])
        style.configure("TCheckbutton", background=BG, foreground=FG)
        style.configure("TRadiobutton", background=BG, foreground=FG)

    def _menu(self):
        menu_style = {"background": PANEL, "foreground": FG, "activebackground": "#d9ebe7",
                      "activeforeground": FG, "borderwidth": 0, "font": ("Segoe UI", 10),
                      "relief": "flat"}
        menubar = tk.Menu(self.root, **menu_style)
        filemenu = tk.Menu(menubar, tearoff=False, **menu_style)
        importmenu = tk.Menu(filemenu, tearoff=False, **menu_style)
        importmenu.add_command(label="Ticker universe...", command=self._import_universe)
        importmenu.add_command(label="Prices...", command=self._import_prices)
        importmenu.add_command(label="Fundamentals...", command=self._import_fundamentals)
        importmenu.add_command(label="Factors...", command=self._import_factors)
        filemenu.add_cascade(label="Import CSV", menu=importmenu)
        filemenu.add_command(label="Export results...", command=self._export)
        filemenu.add_separator()
        filemenu.add_command(label="Exit", command=self.root.destroy)
        menubar.add_cascade(label="File", menu=filemenu)
        runmenu = tk.Menu(menubar, tearoff=False, **menu_style)
        runmenu.add_command(label="Load offline demo", command=self._load_demo)
        runmenu.add_command(label="Run backtests", command=self._run_backtests)
        runmenu.add_command(label="Download French factors", command=self._download_french)
        menubar.add_cascade(label="Tools", menu=runmenu)
        helpmenu = tk.Menu(menubar, tearoff=False, **menu_style)
        helpmenu.add_command(label="Methodology & limits", command=self._methodology)
        menubar.add_cascade(label="Help", menu=helpmenu)
        self.root.config(menu=menubar)

    def _build_ui(self):
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=22, pady=(17, 12))
        title_group = ttk.Frame(header)
        title_group.pack(side="left", fill="x", expand=True)
        ttk.Label(title_group, text="FactorLab", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_group, text="Factor Portfolio Research Â· Reproducible Backtesting",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(2, 0))
        ttk.Button(header, text="Offline Demo", command=self._load_demo).pack(side="left", padx=5)
        ttk.Button(header, text="Run Backtests", style="Accent.TButton",
                   command=self._run_backtests).pack(side="left", padx=5)
        ttk.Button(header, text="Export", command=self._export).pack(side="left", padx=5)

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=18, pady=(0, 11))
        self.tabs = notebook
        self.data_tab = ttk.Frame(notebook, padding=14)
        self.port_tab = ttk.Frame(notebook, padding=14)
        self.result_tab = ttk.Frame(notebook, padding=14)
        self.plot_tab = ttk.Frame(notebook, padding=14)
        self.log_tab = ttk.Frame(notebook, padding=14)
        for title, tab in (("1 Â· Data", self.data_tab), ("2 Â· Portfolios", self.port_tab),
                           ("3 Â· Analysis", self.result_tab), ("4 Â· Charts", self.plot_tab),
                           ("5 Â· Logs", self.log_tab)):
            notebook.add(tab, text=title)
        self._build_data_tab()
        self._build_port_tab()
        self._build_results_tab()
        self._build_plot_tab()
        self._build_log_tab()
        footer = ttk.Frame(self.root)
        footer.pack(fill="x", padx=20, pady=(0, 12))
        ttk.Label(footer, textvariable=self.status, style="Muted.TLabel").pack(side="left")
        ttk.Label(footer, text="Educational research only Â· Not investment advice",
                  style="Muted.TLabel").pack(side="right")

    def _section(self, parent, title, subtitle=None):
        ttk.Label(parent, text=title, font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(1, 4))
        if subtitle:
            ttk.Label(parent, text=subtitle, style="Muted.TLabel", wraplength=880).pack(anchor="w", pady=(0, 11))

    def _build_data_tab(self):
        self._section(self.data_tab, "Data Sources",
                      "yfinance retrieves prices; historical fundamentals must include their public availability dates.")
        body = ttk.Frame(self.data_tab)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y", padx=(0, 16))
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(left, text="Ticker Symbols (Yahoo Finance)").pack(anchor="w")
        self.tickers = tk.Text(left, height=5, width=38, font=("Consolas", 10), wrap="word",
                               bg=PANEL, fg=FG, insertbackground=FG, relief="flat", padx=10, pady=9)
        self.tickers.pack(fill="x", pady=(6, 12))
        self.tickers.insert("1.0", "AAPL MSFT NVDA AMZN GOOGL META JPM XOM JNJ PG HD KO")
        row = ttk.Frame(left)
        row.pack(fill="x", pady=(0, 8))
        ttk.Label(row, text="Start").pack(side="left")
        ttk.Entry(row, width=14, textvariable=self.start).pack(side="left", padx=(5, 14))
        ttk.Label(row, text="End").pack(side="left")
        ttk.Entry(row, width=14, textvariable=self.end).pack(side="left", padx=5)
        ttk.Button(left, text="Import a universe of Tickers as a CSV", command=self._import_universe).pack(fill="x", pady=4)
        ttk.Button(left, text="Download Yahoo Prices", style="Accent.TButton",
                   command=self._download_yahoo).pack(fill="x", pady=4)
        ttk.Button(left, text="Import Monthly Prices CSV", command=self._import_prices).pack(fill="x", pady=4)
        ttk.Button(left, text="Import Historical Fundamentals CSV",
                   command=self._import_fundamentals).pack(fill="x", pady=4)
        ttk.Button(left, text="Import Fama-French Factors CSV", command=self._import_factors).pack(fill="x", pady=4)
        ffrow = ttk.Frame(left)
        ffrow.pack(fill="x", pady=(4, 4))
        ttk.Label(ffrow, text="Factor Model").pack(side="left", padx=(0, 8))
        ttk.Combobox(ffrow, textvariable=self.model, values=["FF5", "FF3"], width=8,
                     state="readonly").pack(side="left")
        ttk.Button(left, text="Download Kenneth French Factors", command=self._download_french).pack(fill="x", pady=4)
        ttk.Button(left, text="Fetch Current Yahoo Fundamentals (Exploratory)",
                   command=self._download_snapshot).pack(fill="x", pady=4)
        ttk.Button(left, text="Rank Current Fundamentals (Not a Backtest)",
                   command=self._rank_current_snapshot).pack(fill="x", pady=4)
        ttk.Button(left, text="Load Synthetic Demo (Offline)",
                   command=self._load_demo).pack(fill="x", pady=(14, 4))

        ttk.Label(right, textvariable=self.data_status, font=("Segoe UI", 10, "bold"),
                  wraplength=730).pack(anchor="w", pady=(0, 10))
        note = ("WARNING: Yahoo snapshots contain CURRENT fundamentals and must never be "
                "used to simulate past decisions. Value, Size, Profitability and Investment "
                "require historical, point-in-time fundamental observations.")
        ttk.Label(right, text=note, style="Muted.TLabel", wraplength=680).pack(anchor="w", pady=(0, 9))
        ttk.Label(right, text="Current Yahoo Fundamentals / Ticker Preview", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        container, self.snapshot_tree = self._tree(right, height=14)
        container.pack(fill="both", expand=True, pady=(6, 10))
        self._populate_tree(self.snapshot_tree, pd.DataFrame(columns=["ticker", "market_cap", "book_to_market", "roe_proxy", "status"]))

    def _build_port_tab(self):
        self._section(self.port_tab, "Experiment Settings",
                      "Portfolios form at the end of month t; realized returns are measured in month t+1.")
        controls = ttk.LabelFrame(self.port_tab, text="Portfolio Construction", padding=14)
        controls.pack(fill="x", pady=(0, 10))
        line = ttk.Frame(controls)
        line.pack(fill="x", pady=6)
        for label, variable, choices, width in (
            ("Factor", self.factor, list(FACTORS), 25),
            ("Rebalance (months)", self.frequency, ["1", "3", "6", "12"], 8),
        ):
            ttk.Label(line, text=label).pack(side="left", padx=(0, 7))
            ttk.Combobox(line, textvariable=variable, values=choices, width=width,
                         state="readonly").pack(side="left", padx=(0, 22))
        for label, var, width in (("Top %", self.percent, 6), ("Costs (bps)", self.cost, 6)):
            ttk.Label(line, text=label).pack(side="left", padx=(0, 7))
            ttk.Entry(line, textvariable=var, width=width).pack(side="left", padx=(0, 20))
        line2 = ttk.Frame(controls)
        line2.pack(fill="x", pady=6)
        ttk.Label(line2, text="Max Weight (%)").pack(side="left", padx=(0, 7))
        ttk.Entry(line2, textvariable=self.max_weight, width=7).pack(side="left", padx=(0, 22))
        ttk.Label(line2, text="Max Fundamentals Age (months)").pack(side="left", padx=(0, 7))
        ttk.Entry(line2, textvariable=self.max_age, width=7).pack(side="left", padx=(0, 22))
        ttk.Label(line2, text="Fallback Risk-Free Rate (% annual)").pack(side="left", padx=(0, 7))
        ttk.Entry(line2, textvariable=self.rf, width=7).pack(side="left")
        line3 = ttk.Frame(controls)
        line3.pack(fill="x", pady=(8, 2))
        ttk.Checkbutton(line3, text="Compare All 3 Weighting Methods", variable=self.run_all).pack(side="left", padx=(0, 22))
        ttk.Label(line3, text="Single Method:").pack(side="left", padx=(0, 7))
        ttk.Combobox(line3, textvariable=self.single_method, values=list(METHODS), width=24,
                     state="readonly").pack(side="left", padx=(0, 15))
        ttk.Button(line3, text="Run Portfolio Backtests", style="Accent.TButton",
                   command=self._run_backtests).pack(side="left")
        line4 = ttk.Frame(self.port_tab)
        line4.pack(fill="x", pady=7)
        ttk.Label(line4, text="Show Weights For:").pack(side="left", padx=(0, 8))
        ttk.Combobox(line4, textvariable=self.show_weights_method, values=list(METHODS.values()),
                     state="readonly", width=14).pack(side="left", padx=(0, 8))
        ttk.Button(line4, text="Refresh Table", command=self._show_weights).pack(side="left")
        ttk.Label(self.port_tab, text="Weights at each rebalance (not drifting weights between rebalances)",
                  style="Muted.TLabel").pack(anchor="w")
        container, self.weights_tree = self._tree(self.port_tab, height=11)
        container.pack(fill="both", expand=True, pady=(5, 0))

    def _build_results_tab(self):
        self._section(self.result_tab, "Performance and Statistical Tests",
                      "Regressions use OLS with HAC standard errors (Newey-West, 3 lags).")
        ttk.Label(self.result_tab, text="Strategy Performance Statistics", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        container, self.stats_tree = self._tree(self.result_tab, height=3)
        container.pack(fill="x", expand=False, pady=(5, 9))
        ttk.Label(self.result_tab, text="CAPM / FF3 / FF5 Regressions", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        container, self.regs_tree = self._tree(self.result_tab, height=5)
        container.pack(fill="x", expand=False, pady=(5, 9))
        ttk.Label(self.result_tab, text="Alpha Difference Tests (Strategy A âˆ’ B)",
                  font=("Segoe UI", 11, "bold")).pack(anchor="w")
        container, self.deltas_tree = self._tree(self.result_tab, height=4)
        container.pack(fill="both", expand=True, pady=(5, 0))

    def _build_plot_tab(self):
        self._section(self.plot_tab, "Performance Charts",
                      "All strategies are compared over the same months after transaction costs. Starting value = 1.")
        self.fig = Figure(figsize=(10, 6.1), dpi=105, facecolor=BG)
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212)
        self.fig.subplots_adjust(left=.07, right=.98, top=.95, bottom=.11, hspace=.36)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_tab)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_plot()

    def _build_log_tab(self):
        self._section(self.log_tab, "Experiment Log",
                      "Source records, diagnostics and validation messages are available here until the app closes.")
        self.log_text = scrolledtext.ScrolledText(self.log_tab, bg=PANEL, fg=FG, insertbackground=FG,
                                                 font=("Consolas", 10), borderwidth=0, padx=12, pady=12,
                                                 wrap="word")
        self.log_text.pack(fill="both", expand=True)
        ttk.Button(self.log_tab, text="Methodology and Limitations", command=self._methodology).pack(anchor="e", pady=8)

    def _tree(self, parent, height=9):
        container = ttk.Frame(parent)
        tree = ttk.Treeview(container, show="headings", height=height)
        yscroll = ttk.Scrollbar(container, orient="vertical", command=tree.yview)
        xscroll = ttk.Scrollbar(container, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)
        return container, tree

    def _populate_tree(self, tree, df: pd.DataFrame, limit: int = 1500):
        tree.delete(*tree.get_children())
        if df is None or df.empty:
            tree["columns"] = ("info",)
            tree.heading("info", text="No Results")
            tree.column("info", minwidth=220, width=700)
            return
        labels = list(df.columns)
        tree["columns"] = [str(i) for i in range(len(labels))]
        for i, column in enumerate(labels):
            tree.heading(str(i), text=str(column))
            tree.column(str(i), anchor="w", width=max(105, min(250, len(str(column)) * 12)), minwidth=90)
        for record in df.head(limit).itertuples(index=False, name=None):
            formatted = []
            for column, val in zip(labels, record):
                if isinstance(val, (float, np.floating)) and np.isfinite(val):
                    if column in ("weight", "weight_if_selected", "annual_return", "annual_volatility", "max_drawdown", "positive_months",
                                  "approx_annual_alpha", "alpha_ci_lower", "alpha_ci_upper"):
                        formatted.append(compact(val, pct=True))
                    elif column in ("market_cap",):
                        formatted.append(f"{val:,.0f}")
                    else:
                        formatted.append(compact(val))
                else:
                    formatted.append(compact(val))
            tree.insert("", "end", values=formatted)
