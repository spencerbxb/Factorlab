from __future__ import annotations

import tkinter as tk
from tkinter import scrolledtext, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..core import FACTORS, METHODS, SNAPSHOT_METRICS
from .colors import BG, PANEL, FG, MUTED, ACCENT, BORDER

def compact(value, pct=False):
    if value is None or pd.isna(value):
        return "—"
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
        style.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI", 18, "bold"))
        style.configure("Subtitle.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 9), padding=(10, 5),
                        background="#e8edf0", foreground=FG, bordercolor=BORDER)
        style.map("TButton", background=[("active", "#d8e2e6"), ("disabled", "#edf0f2")],
                  foreground=[("disabled", MUTED)])
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), padding=(10, 5),
                        background=ACCENT, foreground="white", bordercolor=ACCENT)
        style.map("Accent.TButton", background=[("active", "#10584f"), ("disabled", "#88b2ac")],
                  foreground=[("active", "white"), ("disabled", "#eef4f3")])
        style.configure("TEntry", fieldbackground=PANEL, foreground=FG,
                        insertcolor=FG, bordercolor=BORDER, padding=5)
        style.configure("TCombobox", fieldbackground=PANEL, background="#e8edf0",
                        foreground=FG, arrowcolor=FG, bordercolor=BORDER, padding=4)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)],
                  foreground=[("readonly", FG)])
        style.configure("TNotebook", background=BG, bordercolor=BORDER, borderwidth=1)
        style.configure("TNotebook.Tab", background="#e6ecf0", foreground=MUTED,
                        padding=(14, 7), font=("Segoe UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", PANEL), ("active", "#edf2f5")],
                  foreground=[("selected", ACCENT)])
        style.configure("TLabelframe", background=BG, foreground=ACCENT, bordercolor=BORDER)
        style.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                        font=("Segoe UI", 9, "bold"))
        style.configure("Treeview", background=PANEL, foreground=FG, fieldbackground=PANEL,
                        rowheight=25, borderwidth=0, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", background="#e8edf0", foreground=FG,
                        font=("Segoe UI", 9, "bold"), padding=5)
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
        runmenu.add_command(label="Load S&P 500 (SPX)", command=self._load_sp500)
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
        header.pack(side="top", fill="x", padx=20, pady=(12, 8))
        title_group = ttk.Frame(header)
        title_group.pack(side="left", fill="x", expand=True)
        ttk.Label(title_group, text="FactorLab", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_group, text="Factor Portfolio Research · Reproducible Backtesting",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(1, 0))
        ttk.Button(header, text="Offline Demo", command=self._load_demo).pack(side="left", padx=4)
        ttk.Button(header, text="Run Backtests", style="Accent.TButton",
                   command=self._run_backtests).pack(side="left", padx=4)
        ttk.Button(header, text="Export", command=self._export).pack(side="left", padx=(4, 0))

        # Pack the footer before the expanding notebook so it is never pushed off-screen.
        footer = ttk.Frame(self.root)
        footer.pack(side="bottom", fill="x", padx=20, pady=(0, 8))
        ttk.Label(footer, textvariable=self.status, style="Muted.TLabel").pack(side="left")
        ttk.Label(footer, text="Educational research only · Not investment advice",
                  style="Muted.TLabel").pack(side="right")

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=18, pady=(0, 8))
        self.tabs = notebook
        self.data_tab = ttk.Frame(notebook, padding=10)
        self.port_tab = ttk.Frame(notebook, padding=10)
        self.result_tab = ttk.Frame(notebook, padding=10)
        self.plot_tab = ttk.Frame(notebook, padding=10)
        self.log_tab = ttk.Frame(notebook, padding=10)
        self.bucket_tab = ttk.Frame(notebook, padding=10)
        for title, tab in (("1 · Data", self.data_tab), ("2 · Portfolios", self.port_tab),
                           ("3 · Analysis", self.result_tab), ("4 · Charts", self.plot_tab),
                           ("5 · Logs", self.log_tab), ("6 · Buckets", self.bucket_tab)):
            notebook.add(tab, text=title)
        self._build_data_tab()
        self._build_port_tab()
        self._build_results_tab()
        self._build_plot_tab()
        self._build_log_tab()
        self._build_bucket_tab()

    def _section(self, parent, title, subtitle=None):
        ttk.Label(parent, text=title, font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 2))
        if subtitle:
            sub = ttk.Label(parent, text=subtitle, style="Muted.TLabel", wraplength=880)
            sub.pack(anchor="w", pady=(0, 8))
            parent.bind("<Configure>", lambda e, lbl=sub: lbl.configure(wraplength=max(260, e.width - 24)), add="+")

    def _build_data_tab(self):
        self._section(self.data_tab, "Data Sources",
                      "yfinance retrieves prices; historical fundamentals must include their public availability dates.")
        body = ttk.Frame(self.data_tab)
        body.pack(fill="both", expand=True)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=0)
        body.grid_columnconfigure(1, weight=1)

        # Scrollable left rail: fits cleanly at 1010x720 with no scrolling needed,
        # and stays accessible on smaller windows or higher OS DPI scaling.
        left_outer = ttk.Frame(body)
        left_outer.grid(row=0, column=0, sticky="ns", padx=(0, 14))
        left_outer.grid_rowconfigure(0, weight=1)
        left_outer.grid_columnconfigure(0, weight=1)
        left_canvas = tk.Canvas(left_outer, background=BG, highlightthickness=0, borderwidth=0)
        left_scroll = ttk.Scrollbar(left_outer, orient="vertical", command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_canvas.grid(row=0, column=0, sticky="nsew")
        left = ttk.Frame(left_canvas)
        left_win = left_canvas.create_window((0, 0), window=left, anchor="nw")

        def _sync_left_scroll(_event=None):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))
            req_w = left.winfo_reqwidth()
            if left_canvas.winfo_width() != req_w:
                left_canvas.configure(width=req_w)
            left_canvas.itemconfigure(left_win, width=max(req_w, left_canvas.winfo_width()))
            req_h = left.winfo_reqheight()
            avail_h = left_outer.winfo_height()
            if avail_h > 1 and req_h > avail_h + 2:
                left_scroll.grid(row=0, column=1, sticky="ns")
            else:
                left_scroll.grid_remove()
                left_canvas.yview_moveto(0)

        def _on_mousewheel(event):
            if left.winfo_reqheight() > left_outer.winfo_height() + 2:
                delta = -1 if event.num == 4 or getattr(event, "delta", 0) > 0 else 1
                left_canvas.yview_scroll(delta, "units")

        left.bind("<Configure>", _sync_left_scroll)
        left_outer.bind("<Configure>", _sync_left_scroll)
        for widget in (left_canvas, left):
            widget.bind("<Enter>", lambda _e: (
                left_canvas.bind_all("<MouseWheel>", _on_mousewheel),
                left_canvas.bind_all("<Button-4>", _on_mousewheel),
                left_canvas.bind_all("<Button-5>", _on_mousewheel),
            ))
            widget.bind("<Leave>", lambda _e: (
                left_canvas.unbind_all("<MouseWheel>"),
                left_canvas.unbind_all("<Button-4>"),
                left_canvas.unbind_all("<Button-5>"),
            ))

        ttk.Label(left, text="Ticker Symbols (Yahoo Finance)").pack(anchor="w")
        self.tickers = tk.Text(left, height=3, width=42, font=("Consolas", 10), wrap="word",
                               bg=PANEL, fg=FG, insertbackground=FG, relief="flat",
                               highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
                               padx=8, pady=6)
        self.tickers.pack(fill="x", pady=(4, 6))
        self.tickers.insert("1.0", "AAPL MSFT NVDA AMZN GOOGL META JPM XOM JNJ PG HD KO")

        row = ttk.Frame(left)
        row.pack(fill="x", pady=(0, 6))
        ttk.Label(row, text="Start").pack(side="left")
        ttk.Entry(row, width=12, textvariable=self.start).pack(side="left", padx=(6, 14))
        ttk.Label(row, text="End").pack(side="left")
        ttk.Entry(row, width=12, textvariable=self.end).pack(side="left", padx=6)

        prices_box = ttk.LabelFrame(left, text="Universe & Prices", padding=(8, 5))
        prices_box.pack(fill="x", pady=(0, 4))
        prices_box.grid_columnconfigure(0, weight=1, uniform="pbtn")
        prices_box.grid_columnconfigure(1, weight=1, uniform="pbtn")
        prices_box.grid_columnconfigure(2, weight=1, uniform="pbtn")
        ttk.Button(prices_box, text="Load S&P 500",
                   command=self._load_sp500).grid(row=0, column=0, sticky="ew", padx=(0, 3), pady=(0, 3))
        ttk.Button(prices_box, text="Import Universe",
                   command=self._import_universe).grid(row=0, column=1, sticky="ew", padx=3, pady=(0, 3))
        ttk.Button(prices_box, text="Import Prices",
                   command=self._import_prices).grid(row=0, column=2, sticky="ew", padx=(3, 0), pady=(0, 3))
        ttk.Button(prices_box, text="Download Yahoo Prices", style="Accent.TButton",
                   command=self._download_yahoo).grid(row=1, column=0, columnspan=3, sticky="ew")

        hist_box = ttk.LabelFrame(left, text="Historical Fundamentals & Factors", padding=(8, 5))
        hist_box.pack(fill="x", pady=(0, 4))
        hist_box.grid_columnconfigure(0, weight=1, uniform="hbtn")
        hist_box.grid_columnconfigure(1, weight=1, uniform="hbtn")
        ttk.Button(hist_box, text="Import Fundamentals CSV",
                   command=self._import_fundamentals).grid(row=0, column=0, sticky="ew", padx=(0, 3), pady=(0, 3))
        ttk.Button(hist_box, text="Import Factors CSV",
                   command=self._import_factors).grid(row=0, column=1, sticky="ew", padx=(3, 0), pady=(0, 3))
        ffrow = ttk.Frame(hist_box)
        ffrow.grid(row=1, column=0, sticky="w", padx=(0, 3))
        ttk.Label(ffrow, text="Model").pack(side="left", padx=(0, 6))
        ttk.Combobox(ffrow, textvariable=self.model, values=["FF5", "FF3"], width=6,
                     state="readonly").pack(side="left")
        ttk.Button(hist_box, text="Download French Factors",
                   command=self._download_french).grid(row=1, column=1, sticky="ew", padx=(3, 0))

        exp_box = ttk.LabelFrame(left, text="Exploratory Screening & Demo", padding=(8, 5))
        exp_box.pack(fill="x", pady=(0, 2))
        ttk.Button(exp_box, text="Fetch Current Yahoo Fundamentals (Exploratory)",
                   command=self._download_snapshot).pack(fill="x", pady=(0, 3))
        ttk.Button(exp_box, text="Rank Current Fundamentals (Not a Backtest)",
                   command=self._rank_current_snapshot).pack(fill="x", pady=(0, 3))
        ttk.Button(exp_box, text="Load Synthetic Demo (Offline)",
                   command=self._load_demo).pack(fill="x")

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        data_status_lbl = ttk.Label(right, textvariable=self.data_status,
                                    font=("Segoe UI", 10, "bold"), wraplength=520)
        data_status_lbl.pack(anchor="w", pady=(0, 6))
        note = ("WARNING: Yahoo snapshots contain CURRENT fundamentals and must never be "
                "used to simulate past decisions. Value, Size, Profitability and Investment "
                "require historical, point-in-time fundamental observations.")
        note_lbl = ttk.Label(right, text=note, style="Muted.TLabel", wraplength=520)
        note_lbl.pack(anchor="w", pady=(0, 6))

        def _sync_right_wrap(event):
            w = max(240, event.width - 10)
            data_status_lbl.configure(wraplength=w)
            note_lbl.configure(wraplength=w)

        right.bind("<Configure>", _sync_right_wrap)

        ttk.Label(right, text="Current Yahoo Fundamentals / Ticker Preview",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        container, self.snapshot_tree = self._tree(right, height=12)
        container.pack(fill="both", expand=True, pady=(4, 0))
        self._populate_tree(self.snapshot_tree, pd.DataFrame(columns=["ticker", "market_cap", "trailing_pe", "forward_pe", "book_to_market", "roe_proxy", "status"]))

    def _build_port_tab(self):
        self._section(self.port_tab, "Experiment Settings",
                      "Portfolios form at the end of month t; realized returns are measured in month t+1.")
        controls = ttk.LabelFrame(self.port_tab, text="Portfolio Construction", padding=12)
        controls.pack(fill="x", pady=(0, 8))
        line = ttk.Frame(controls)
        line.pack(fill="x", pady=4)
        for label, variable, choices, width in (
            ("Factor", self.factor, list(FACTORS), 22),
            ("Rebalance (months)", self.frequency, ["1", "3", "6", "12"], 6),
        ):
            ttk.Label(line, text=label).pack(side="left", padx=(0, 6))
            ttk.Combobox(line, textvariable=variable, values=choices, width=width,
                         state="readonly").pack(side="left", padx=(0, 14))
        for label, var, width in (("Top %", self.percent, 6), ("Costs (bps)", self.cost, 6)):
            ttk.Label(line, text=label).pack(side="left", padx=(0, 6))
            ttk.Entry(line, textvariable=var, width=width).pack(side="left", padx=(0, 14))
        line2 = ttk.Frame(controls)
        line2.pack(fill="x", pady=4)
        ttk.Label(line2, text="Max Weight (%)").pack(side="left", padx=(0, 6))
        ttk.Entry(line2, textvariable=self.max_weight, width=6).pack(side="left", padx=(0, 14))
        ttk.Label(line2, text="Max Fundamentals Age (months)").pack(side="left", padx=(0, 6))
        ttk.Entry(line2, textvariable=self.max_age, width=6).pack(side="left", padx=(0, 14))
        ttk.Label(line2, text="Fallback Risk-Free Rate (% annual)").pack(side="left", padx=(0, 6))
        ttk.Entry(line2, textvariable=self.rf, width=6).pack(side="left")
        line3 = ttk.Frame(controls)
        line3.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(line3, text="Compare All 3 Weighting Methods", variable=self.run_all).pack(side="left", padx=(0, 16))
        ttk.Label(line3, text="Single Method:").pack(side="left", padx=(0, 6))
        ttk.Combobox(line3, textvariable=self.single_method, values=list(METHODS), width=22,
                     state="readonly").pack(side="left", padx=(0, 12))
        ttk.Button(line3, text="Run Portfolio Backtests", style="Accent.TButton",
                   command=self._run_backtests).pack(side="left")
        line4 = ttk.Frame(self.port_tab)
        line4.pack(fill="x", pady=6)
        ttk.Label(line4, text="Show Weights For:").pack(side="left", padx=(0, 8))
        weights_combo = ttk.Combobox(line4, textvariable=self.show_weights_method, values=list(METHODS.values()),
                                     state="readonly", width=14)
        weights_combo.pack(side="left", padx=(0, 8))
        weights_combo.bind("<<ComboboxSelected>>", lambda _e: self._show_weights())
        ttk.Button(line4, text="Refresh Table", command=self._show_weights).pack(side="left")
        ttk.Label(self.port_tab, text="Weights at each rebalance (not drifting weights between rebalances)",
                  style="Muted.TLabel").pack(anchor="w")
        container, self.weights_tree = self._tree(self.port_tab, height=10)
        container.pack(fill="both", expand=True, pady=(4, 0))

    def _build_results_tab(self):
        self._section(self.result_tab, "Performance and Statistical Tests",
                      "Regressions use OLS with HAC standard errors (Newey-West, 3 lags).")
        ttk.Label(self.result_tab, text="Strategy Performance Statistics", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        container, self.stats_tree = self._tree(self.result_tab, height=3)
        container.pack(fill="x", expand=False, pady=(4, 8))
        ttk.Label(self.result_tab, text="CAPM / FF3 / FF5 Regressions", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        container, self.regs_tree = self._tree(self.result_tab, height=5)
        container.pack(fill="x", expand=False, pady=(4, 8))
        ttk.Label(self.result_tab, text="Alpha Difference Tests (Strategy A − B)",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        container, self.deltas_tree = self._tree(self.result_tab, height=4)
        container.pack(fill="both", expand=True, pady=(4, 0))

    def _build_plot_tab(self):
        self._section(self.plot_tab, "Performance Charts",
                      "All strategies are compared over the same months after transaction costs. Starting value = 1.")
        self.fig = Figure(figsize=(10, 5.8), dpi=105, facecolor=BG)
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212)
        self.fig.subplots_adjust(left=.07, right=.97, top=.93, bottom=.09, hspace=.38)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_tab)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_plot()

    def _build_log_tab(self):
        self._section(self.log_tab, "Experiment Log",
                      "Source records, diagnostics and validation messages are available here until the app closes.")
        self.log_text = scrolledtext.ScrolledText(self.log_tab, bg=PANEL, fg=FG, insertbackground=FG,
                                                 font=("Consolas", 10), borderwidth=0,
                                                 highlightthickness=1, highlightbackground=BORDER,
                                                 padx=12, pady=10, wrap="word")
        self.log_text.pack(fill="both", expand=True)
        ttk.Button(self.log_tab, text="Methodology and Limitations", command=self._methodology).pack(anchor="e", pady=(8, 0))

    def _build_bucket_tab(self):
        self._section(
            self.bucket_tab,
            "Snapshot Bucket Screening (S&P 500 / Current Yahoo Fundamentals)",
            "Group current Yahoo fundamentals into configurable tranches (e.g. P/E 0–10, 10–20, 20–30). "
            "Current snapshot only — not a historical backtest.",
        )
        controls = ttk.LabelFrame(self.bucket_tab, text="Bucket Settings", padding=(10, 8))
        controls.pack(fill="x", pady=(0, 8))
        row1 = ttk.Frame(controls)
        row1.pack(fill="x", pady=(0, 6))
        ttk.Label(row1, text="Metric").pack(side="left", padx=(0, 6))
        ttk.Combobox(row1, textvariable=self.bucket_metric, values=list(SNAPSHOT_METRICS),
                     width=21, state="readonly").pack(side="left", padx=(0, 14))
        for label, var, width in (
            ("Bin Size", self.bucket_step, 6),
            ("Min", self.bucket_min, 6),
            ("Max (blank=auto)", self.bucket_max, 7),
        ):
            ttk.Label(row1, text=label).pack(side="left", padx=(0, 6))
            ttk.Entry(row1, textvariable=var, width=width).pack(side="left", padx=(0, 14))
        ttk.Label(row1, text="Weight").pack(side="left", padx=(0, 6))
        ttk.Combobox(row1, textvariable=self.bucket_weight, values=["equal", "cap"],
                     width=7, state="readonly").pack(side="left")

        row2 = ttk.Frame(controls)
        row2.pack(fill="x")
        ttk.Button(row2, text="Load SPX + Fetch Yahoo", style="Accent.TButton",
                   command=self._load_sp500_and_fetch_buckets).pack(side="left", padx=(0, 8))
        ttk.Button(row2, text="Build Buckets from Current Snapshot",
                   command=self._build_buckets).pack(side="left", padx=(0, 8))
        ttk.Button(row2, text="Export Buckets CSV",
                   command=self._export_buckets).pack(side="left", padx=(0, 14))
        ttk.Label(row2, text="Show Bucket:").pack(side="left", padx=(0, 6))
        self.bucket_filter_combo = ttk.Combobox(row2, textvariable=self.bucket_filter,
                                                values=["All"], width=14, state="readonly")
        self.bucket_filter_combo.pack(side="left")
        self.bucket_filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._filter_buckets())

        ttk.Label(self.bucket_tab, text="Bucket Summary (click a row to filter holdings)",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        container, self.bucket_summary_tree = self._tree(self.bucket_tab, height=7)
        container.pack(fill="x", expand=False, pady=(4, 8))
        self.bucket_summary_tree.bind("<<TreeviewSelect>>", self._on_bucket_selected)
        self._populate_tree(self.bucket_summary_tree, pd.DataFrame())

        ttk.Label(self.bucket_tab, text="Bucket Constituents & Weights",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        container, self.bucket_holdings_tree = self._tree(self.bucket_tab, height=9)
        container.pack(fill="both", expand=True, pady=(4, 0))
        self._populate_tree(self.bucket_holdings_tree, pd.DataFrame())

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
                    elif column in ("market_cap", "total_market_cap"):
                        formatted.append(f"{val:,.0f}")
                    else:
                        formatted.append(compact(val))
                else:
                    formatted.append(compact(val))
            tree.insert("", "end", values=formatted)
