from __future__ import annotations

from datetime import datetime
import queue
import re
import threading
import tkinter as tk
from tkinter import messagebox

import numpy as np
import pandas as pd

class RuntimeMixin:
    def _symbols(self):
        return [x.strip().upper() for x in re.split(r"[,;\s]+", self.tickers.get("1.0", "end")) if x.strip()]

    def _log(self, msg):
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{stamp}] {msg}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_sources(self):
        self.data_status.set(" | ".join((
            f"Prices: {len(self.prices)} months × {len(self.prices.columns)} assets" if self.prices is not None else "Prices: none",
            f"Fundamentals: {len(self.fundamentals)} reports" if self.fundamentals is not None else "Fundamentals: none",
            f"Factors: {len(self.factors)} months" if self.factors is not None else "Factors: none",
        )))

    def _report_progress(self, msg: str):
        self.work_queue.put(("progress", msg, None))

    def _poll_queue(self):
        try:
            while True:
                success, payload, callback = self.work_queue.get_nowait()
                if success == "progress":
                    self.status.set(payload)
                    continue
                self.busy = False
                if success:
                    try:
                        callback(payload)
                    except Exception as exc:
                        self._error(exc)
                else:
                    self._error(payload)
        except queue.Empty:
            pass
        try:
            self.root.after(120, self._poll_queue)
        except tk.TclError:
            pass

    def _background(self, label, action, on_success):
        if self.busy:
            messagebox.showwarning("FactorLab Busy", "An operation is already in progress.")
            return
        self.busy = True
        self.status.set(label)
        self._log(label)

        def worker():
            try:
                data = action()
                self.work_queue.put((True, data, on_success))
            except Exception as exc:
                self.work_queue.put((False, exc, on_success))
        threading.Thread(target=worker, daemon=True).start()

    def _error(self, exc):
        self.status.set("Error — see Logs.")
        self._log("ERROR: " + str(exc))
        messagebox.showerror("FactorLab — Error", str(exc))

    def _invalidate_results(self):
        if self.results:
            self._log("Data changed: previous results were invalidated. Run backtests again.")
        self.results = {}
        self.stats = pd.DataFrame()
        self.regs = pd.DataFrame()
        self.deltas = pd.DataFrame()
        for tree in (self.weights_tree, self.stats_tree, self.regs_tree, self.deltas_tree):
            self._populate_tree(tree, pd.DataFrame())
        self._draw_plot()
