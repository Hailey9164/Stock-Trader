"""Tkinter front end for the stock trader.  Run it with:   python gui.py

All the real work lives in pipeline.py. This file only (1) reads the input boxes, (2) runs the
pipeline on a BACKGROUND THREAD, and (3) shows the result in tabs.

Threading rules (README, Step 5):
  * The worker thread never touches a widget. It only puts messages on a queue.Queue.
  * The main thread polls that queue with root.after(100, ...) and updates the widgets.

Queue messages:  ("progress", stage, text, fraction)   ("epoch", n, train_loss, val_loss)
                 ("done", PipelineResult)              ("error", text)
"""
import os
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

try:                                                    # optional modern theme: pip install sv-ttk
    import sv_ttk
except ImportError:                                     # no theme installed: the plain Tk look still works
    sv_ttk = None

import models as M  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline as PL  # noqa: E402

POLL_MS = 100
GREEN, ROSE, MUTED = "#005030", "#B52B4C", "#6E6A61"


# ----------------------------------------------------------------------------- helpers
def _num(text, name, kind=float, minimum=None):
    """Parse one input box, or raise ValueError with a message that names the box."""
    try:
        v = kind(str(text).strip())
    except ValueError:
        raise ValueError(f"{name} must be a {'whole number' if kind is int else 'number'} (you typed {text!r}).") from None
    if minimum is not None and v < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return v


def _date(text, name):
    text = str(text).strip()
    if not text:
        return None                                        # blank = pick automatically
    try:
        return pd.Timestamp(text).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        raise ValueError(f"{name} must look like 2023-03-15 (or be left blank).") from None


def make_table(parent, columns, widths=None, height=8):
    """A ttk.Treeview with a vertical scrollbar. `columns` is a list of (heading, anchor)."""
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, columns=[c for c, _ in columns], show="headings", height=height)
    for i, (heading, anchor) in enumerate(columns):
        tree.heading(heading, text=heading)
        tree.column(heading, anchor=anchor, width=(widths[i] if widths else 100), stretch=True)
    sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.tag_configure("odd", background="#F3F3F3")        # light zebra stripes
    tree.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    return frame, tree


def fill(tree, rows):
    tree.delete(*tree.get_children())
    for i, r in enumerate(rows):
        tree.insert("", "end", values=r, tags=("odd",) if i % 2 else ())


def set_text(widget, text):
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.configure(state="disabled")


# --------------------------------------------------------------------------------- app
class App:
    def __init__(self, root):
        self.root = root
        root.title("Stock Trader — CS 4200")
        root.geometry("1100x720")
        self.q = queue.Queue()
        self.worker = None
        self.stop_flag = threading.Event()
        self.history = {"epoch": [], "train_loss": [], "val_loss": []}
        self.result = None
        self._last_draw = 0.0

        top = ttk.Frame(root, padding=(10, 8))
        top.pack(fill="x")
        style = ttk.Style()
        style.configure("Treeview", rowheight=28)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        self.run_btn = ttk.Button(top, text="▶  Run pipeline", command=self.start, style="Accent.TButton")
        self.run_btn.pack(side="left")
        self.stop_btn = ttk.Button(top, text="Stop training early", command=self.stop_flag.set, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        self.status = tk.StringVar(value="Ready. Set the inputs on the first tab and press Run.")
        ttk.Label(top, textvariable=self.status, foreground=MUTED).pack(side="left", padx=12)
        self.bar = ttk.Progressbar(root, maximum=100)
        self.bar.pack(fill="x", padx=10)

        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True, padx=10, pady=8)
        self._tab_inputs()
        self._tab_data()
        self._tab_training()
        self._tab_compare()
        self._tab_predictions()
        self._tab_portfolio()
        self._tab_explain()

    # ------------------------------------------------------------------- tab: inputs
    def _tab_inputs(self):
        f = ttk.Frame(self.nb, padding=14)
        self.nb.add(f, text="1. Inputs")
        cfg = PL.PipelineConfig()
        self.v = {
            "prices": tk.StringVar(value=cfg.prices_path), "news": tk.StringVar(value=cfg.news_path or ""),
            "val_date": tk.StringVar(), "test_date": tk.StringVar(),
            "hidden": tk.StringVar(value="32, 16"), "lr": tk.StringVar(value="0.001"),
            "epochs": tk.StringVar(value="200"), "weight": tk.StringVar(value=str(cfg.weight)),
            "top_n": tk.StringVar(value=str(cfg.top_n)), "cash": tk.StringVar(value="10000"),
            "fee": tk.StringVar(value=str(cfg.fee)), "holdings": tk.StringVar(),
            "every": tk.StringVar(value=str(cfg.every_n_days)), "llm": tk.BooleanVar(value=False),
            "model": tk.StringVar(value="ann"),
        }
        row = 0

        def label(text):
            nonlocal row
            ttk.Label(f, text=text).grid(row=row, column=0, sticky="w", pady=3)

        def entry(key, width=14, hint=""):
            nonlocal row
            ttk.Entry(f, textvariable=self.v[key], width=width).grid(row=row, column=1, sticky="w", padx=6)
            if hint:
                ttk.Label(f, text=hint, foreground=MUTED).grid(row=row, column=2, sticky="w")
            row += 1

        def file_row(title, key):
            nonlocal row
            label(title)
            ttk.Entry(f, textvariable=self.v[key], width=58).grid(row=row, column=1, columnspan=2, sticky="we", padx=6)
            ttk.Button(f, text="Browse…", command=lambda k=key: self._browse(k)).grid(row=row, column=3, padx=4)
            row += 1

        ttk.Label(f, text="Data", font=("TkDefaultFont", 11, "bold"), foreground=GREEN).grid(row=row, column=0, sticky="w", pady=(0, 4)); row += 1
        file_row("Price history (CSV)", "prices")
        file_row("News headlines (CSV)", "news")
        ttk.Label(f, text="Split (blank = automatic 70 / 15 / 15)", font=("TkDefaultFont", 11, "bold"), foreground=GREEN).grid(row=row, column=0, columnspan=2, sticky="w", pady=(12, 4)); row += 1
        label("Validation starts"); entry("val_date", hint="e.g. 2023-01-16")
        label("Test starts"); entry("test_date", hint="e.g. 2023-06-08")
        ttk.Label(f, text="Neural network", font=("TkDefaultFont", 11, "bold"), foreground=GREEN).grid(row=row, column=0, sticky="w", pady=(12, 4)); row += 1
        label("Hidden layer sizes"); entry("hidden", hint="comma separated, e.g. 32, 16")
        label("Learning rate"); entry("lr")
        label("Max epochs"); entry("epochs", hint="early stopping usually ends it sooner")
        label("Rank by"); ttk.Combobox(f, textvariable=self.v["model"], values=["ann", "forest"], width=10, state="readonly").grid(row=row, column=1, sticky="w", padx=6); row += 1
        ttk.Label(f, text="Portfolio", font=("TkDefaultFont", 11, "bold"), foreground=GREEN).grid(row=row, column=0, sticky="w", pady=(12, 4)); row += 1
        label("Sentiment weight"); entry("weight", hint="final score = predicted + weight × sentiment")
        label("Stocks to pick (N)"); entry("top_n")
        label("Cash ($)"); entry("cash")
        label("Trading fee ($ per trade)"); entry("fee")
        label("Current holdings"); entry("holdings", width=34, hint="optional, e.g. KO=100,XOM=50")
        ttk.Label(f, text="LLM", font=("TkDefaultFont", 11, "bold"), foreground=GREEN).grid(row=row, column=0, sticky="w", pady=(12, 4)); row += 1
        label("Use the LLM")
        ttk.Checkbutton(f, variable=self.v["llm"], text="on (sentiment + explanation; slow on a CPU). Off = every score 0.0 and a template explanation").grid(row=row, column=1, columnspan=3, sticky="w", padx=6); row += 1
        label("Score every N days"); entry("every", hint="bigger = faster; saved scores are reused")
        f.columnconfigure(2, weight=1)

    def _browse(self, key):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.v[key].set(path)

    # -------------------------------------------------------------- tab: data and split
    def _tab_data(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="2. Data & split")
        self.data_text = ScrolledText(f, wrap="word", font=("Consolas", 10), state="disabled")
        self.data_text.pack(fill="both", expand=True)

    # ----------------------------------------------------------------- tab: training
    def _tab_training(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="3. Training")
        self.fig = Figure(figsize=(6, 3.2), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=f)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.epoch_text = ScrolledText(f, wrap="none", height=9, font=("Consolas", 10), state="disabled")
        self.epoch_text.pack(fill="x", pady=(6, 0))
        self._draw_loss()

    def _draw_loss(self, best_epoch=None, note=None):
        self.ax.clear()
        if self.history["epoch"]:
            M.plot_loss_curves(self.ax, self.history, best_epoch)
        else:
            self.ax.set_title(note or "Loss curves appear here while the network trains")
            self.ax.set_xticks([]); self.ax.set_yticks([])
        self.fig.tight_layout()
        self.canvas.draw_idle()

    # ----------------------------------------------------------- tab: model comparison
    def _tab_compare(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="4. Model comparison")
        ttk.Label(f, text="Not built yet: this output is a TODO for a teammate (see gui.py, show_model_comparison).", foreground=ROSE).pack(anchor="w")
        cols = [("Model", "w"), ("Test MAE", "e"), ("Test RMSE", "e"), ("Direction acc.", "e"), ("R²", "e")]
        frame, self.cmp_tree = make_table(f, cols, [260, 110, 110, 120, 100], height=6)
        frame.pack(fill="x")
        self.cmp_note = ScrolledText(f, wrap="word", height=10, font=("TkDefaultFont", 10), state="disabled")
        self.cmp_note.pack(fill="both", expand=True, pady=(8, 0))

    # ---------------------------------------------------------- tab: per-stock predictions
    def _tab_predictions(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="5. Predictions")
        ttk.Label(f, text="Not built yet: this output is a TODO for a teammate (see gui.py, show_predictions).", foreground=ROSE).pack(anchor="w")
        self.pred_head = ttk.Label(f, text="", foreground=MUTED)
        self.pred_head.pack(anchor="w")
        cols = [("Rank", "center"), ("Symbol", "w"), ("Predicted return", "e"), ("Sentiment", "e"),
                ("Final score", "e"), ("Headlines", "e"), ("Reason from the LLM", "w"), ("Picked", "center")]
        frame, self.pred_tree = make_table(f, cols, [50, 70, 120, 80, 90, 80, 380, 60], height=14)
        frame.pack(fill="both", expand=True)

    # ------------------------------------------------------------ tab: portfolio and trades
    def _tab_portfolio(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="6. Portfolio & trades")
        ttk.Label(f, text="Not built yet: this output is a TODO for a teammate (see gui.py, show_goal_portfolio and show_trades).", foreground=ROSE).pack(anchor="w")
        ttk.Label(f, text="Goal portfolio", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        cols = [("Symbol", "w"), ("Shares", "e"), ("Price", "e"), ("Cost", "e")]
        frame, self.goal_tree = make_table(f, cols, [100, 90, 100, 120], height=4)
        frame.pack(fill="x")
        self.goal_note = ttk.Label(f, text="", foreground=MUTED)
        self.goal_note.pack(anchor="w", pady=(2, 8))
        ttk.Label(f, text="Planned trade sequence", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        cols = [("#", "e"), ("Trade", "w"), ("Price", "e"), ("Fee", "e"), ("Cash after", "e")]
        frame, self.trade_tree = make_table(f, cols, [50, 200, 100, 80, 130], height=10)
        frame.pack(fill="both", expand=True)
        self.trade_note = ttk.Label(f, text="", foreground=MUTED, wraplength=1000, justify="left")
        self.trade_note.pack(anchor="w", pady=(4, 0))

    # --------------------------------------------------------------- tab: explanation
    def _tab_explain(self):
        f = ttk.Frame(self.nb, padding=8)
        self.nb.add(f, text="7. Explanation")
        ttk.Label(f, text="Not built yet: this output is a TODO for a teammate (see gui.py, show_explanation).", foreground=ROSE).pack(anchor="w")
        self.expl_head = ttk.Label(f, text="", foreground=MUTED)
        self.expl_head.pack(anchor="w")
        pane = ttk.Frame(f)
        pane.pack(fill="both", expand=True)
        left, right = ttk.Frame(pane), ttk.Frame(pane)
        left.pack(side="left", fill="both", expand=True, padx=(0, 4))
        right.pack(side="left", fill="both", expand=True, padx=(4, 0))
        ttk.Label(left, text="Prompt sent to the explainer", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.prompt_box = ScrolledText(left, wrap="word", font=("Consolas", 10), state="disabled")
        self.prompt_box.pack(fill="both", expand=True)
        ttk.Label(right, text="Written explanation", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.expl_box = ScrolledText(right, wrap="word", font=("TkDefaultFont", 11), state="disabled")
        self.expl_box.pack(fill="both", expand=True)

    # =================================================================== run / threading
    def read_config(self):
        v = self.v
        hidden = M.parse_hidden(v["hidden"].get())
        ann = {"hidden": hidden, "lr": _num(v["lr"].get(), "Learning rate"),
               "epochs": _num(v["epochs"].get(), "Max epochs", int, 1)}
        if ann["lr"] <= 0:
            raise ValueError("Learning rate must be above 0.")
        prices = v["prices"].get().strip()
        if not prices or not os.path.exists(prices):
            raise ValueError("Pick a price history CSV that exists (first tab, 'Browse…').")
        news = v["news"].get().strip()
        if news and not os.path.exists(news):
            raise ValueError("The news file does not exist. Fix the path or leave it blank.")
        return PL.PipelineConfig(
            prices_path=prices, news_path=news or None, cash=_num(v["cash"].get(), "Cash", float, 0),
            holdings=PL._parse_holdings(v["holdings"].get()), top_n=_num(v["top_n"].get(), "Stocks to pick", int, 1),
            fee=_num(v["fee"].get(), "Trading fee", float, 0), weight=_num(v["weight"].get(), "Sentiment weight"),
            use_llm=bool(v["llm"].get()), every_n_days=_num(v["every"].get(), "Score every N days", int, 1),
            val_date=_date(v["val_date"].get(), "Validation start"), test_date=_date(v["test_date"].get(), "Test start"),
            model=v["model"].get(), ann_params=ann)

    def start(self):
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            cfg = self.read_config()
        except Exception as e:                              # bad input: tell the user, do not run
            messagebox.showerror("Check your inputs", str(e))
            self.nb.select(0)
            return
        self.history = {"epoch": [], "train_loss": [], "val_loss": []}
        self.stop_flag.clear()
        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.bar["value"] = 0
        self.status.set("Starting…")
        self._draw_loss()
        self.nb.select(2)                                   # watch the loss curves while it trains
        self.worker = threading.Thread(target=self._work, args=(cfg,), daemon=True)
        self.worker.start()
        self.root.after(POLL_MS, self._poll)

    def _work(self, cfg):
        """Runs on the background thread. NO widgets here: only self.q.put(...)."""
        try:
            res = PL.run_pipeline(
                cfg,
                progress=lambda stage, msg, frac: self.q.put(("progress", stage, msg, frac)),
                on_epoch=lambda n, tr, va: (self.q.put(("epoch", n, tr, va)), self.stop_flag.is_set())[1])
            self.q.put(("done", res))
        except Exception as e:                              # noqa: BLE001
            self.q.put(("error", f"{type(e).__name__}: {e}", traceback.format_exc()))

    def _poll(self):
        """Runs on the main thread every POLL_MS. Drains the queue, updates widgets."""
        new_epochs, finished = False, False
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, stage, text, frac = msg
                    self.bar["value"] = frac * 100
                    self.status.set(f"{stage}: {text}")
                elif kind == "epoch":
                    _, n, tr, va = msg
                    self.history["epoch"].append(n)
                    self.history["train_loss"].append(tr)
                    self.history["val_loss"].append(va)
                    new_epochs = True
                elif kind == "done":
                    self._show_result(msg[1])
                    finished = True
                elif kind == "error":
                    self.status.set("Failed: " + msg[1])
                    messagebox.showerror("The pipeline stopped", msg[1])
                    finished = True
        except queue.Empty:
            pass
        now = time.monotonic()
        if new_epochs and not finished and now - self._last_draw > 0.4:    # redraw the plot at most every 0.4 s
            self._draw_loss()
            self._last_draw = now
        if finished:
            self.run_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
        else:
            self.root.after(POLL_MS, self._poll)

    # ======================================================================= show result
    def _show_result(self, r):
        self.result = r
        self.bar["value"] = 100
        self.status.set(f"Done. Decision date {r.decision_date.date()}; ranked by the {r.model_used}.")
        total = sum(r.timings.values())
        # --- data & split
        notes = "\n".join("! " + n for n in r.notes + r.plan.notes)
        t = "  ".join(f"{k} {v:.1f}s" for k, v in r.timings.items())
        set_text(self.data_text, f"{r.data_text}\n\n{r.split_text}\n\nSentiment: {r.sentiment_status}\n"
                                  f"{notes}\n\nTimings: {t}  (total {total:.1f}s)")
        # --- training
        ann = r.comparison.get("ann")
        if ann is not None:
            self.history = {k: list(v) for k, v in ann.history_.items()}
            self._draw_loss(best_epoch=ann.best_epoch_)
            set_text(self.epoch_text, M.format_history(ann))
        else:
            self.history = {"epoch": [], "train_loss": [], "val_loss": []}
            self._draw_loss(note="Neural network skipped (PyTorch is not installed)")
            set_text(self.epoch_text, "The neural network was skipped. Install it with: pip install torch")
        # --- the five REQUIRED OUTPUTS (README Step 5). Each one is a stub for a teammate to build.
        self.show_model_comparison(r)
        self.show_predictions(r)
        self.show_goal_portfolio(r)
        self.show_trades(r)
        self.show_explanation(r)
        self.nb.select(1)

    # ==================================================================== required outputs
    # TODO (teammate): fill these in. Each gets the PipelineResult `r`, and the empty widgets
    # already exist on their tabs (self.cmp_tree, self.pred_tree, self.goal_tree, self.trade_tree,
    # self.prompt_box, self.expl_box). Helpers above: fill(tree, rows) and set_text(widget, text).
    # Everything runs on the main thread. Do not call the pipeline from here.

    def show_model_comparison(self, r):
        """TODO: model comparison table on tab 4 (self.cmp_tree).
        r.comparison["table"] is a DataFrame with columns model, mae, rmse, direction_acc, r2
        (baseline, forest and, if PyTorch is installed, the ANN). r.comparison["warnings"] and
        r.comparison["notes"] are lists of strings worth showing in self.cmp_note."""

    def show_predictions(self, r):
        """TODO: per-stock predictions with sentiment scores and reasons on tab 5 (self.pred_tree).
        r.ranked has symbol, predicted, sentiment, score, rank (best first); r.picks is the top N;
        r.sentiment_table has Symbol, sentiment, reason, n_headlines. self.pred_head is a one-line label."""

    def show_goal_portfolio(self, r):
        """TODO: goal portfolio on tab 6 (self.goal_tree, self.goal_note).
        r.plan.allocation.shares is {symbol: whole shares}; spent_cents, cash_cents, per_pick_cents and
        leftover_cents give the money. Prices are on r.plan.rows (row.price)."""

    def show_trades(self, r):
        """TODO: planned trade sequence with the total fee on tab 6 (self.trade_tree, self.trade_note).
        r.plan.rows has step, action, symbol, lot, price, fee, cash_after (the running cash balance);
        r.plan.total_fee, num_trades, start_cash, end_cash, method and notes summarise it."""

    def show_explanation(self, r):
        """TODO: the written explanation NEXT TO its raw prompt on tab 7 (self.expl_box, self.prompt_box).
        r.explanation, r.explain_prompt and r.explain_source ('llm' or 'template (LLM off)')."""


def main():
    root = tk.Tk()
    if sv_ttk is not None and "--plain" not in sys.argv:      # python gui.py --plain  skips the theme (faster)
        sv_ttk.set_theme("light")                       # Windows 11 style; use "dark" for dark mode
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()