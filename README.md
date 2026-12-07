# Stock Trader
CS 4200 final project

# How to Run
```
prices + news -> features -> sentiment (LLM) -> neural network -> rank & allocate -> trade planner (BFS) -> explanation
```
 
It runs fully **offline** (LLM off): sentiment is 0.0 for every stock and the explanation is a template.
Turning the LLM on adds news sentiment (Qwen3.5-0.8B) and an LLM-written explanation.
 
## 1. Install
 
Use **Python 3.12 or 3.13**. Very new versions may force pip to compile packages and fail.
 
```
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell      (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```
 
Without `torch` the app still runs (baseline + forest only). Without `transformers` the LLM is off.
Tkinter comes with Python on Windows and macOS (Linux: `sudo apt install python3-tk`).
 
## 2. Run
 
| What | Command |
|---|---|
| The GUI | `python gui.py` |
| Whole pipeline, LLM off (works anywhere) | `python pipeline.py` |
| Whole pipeline, LLM on | `python pipeline.py --llm` |
| Baseline vs forest vs ANN, with and without sentiment | `python evaluate.py` (add `--llm` for real sentiment) |
| Leakage and other checks | `python verify.py` |
| Unit tests | `python -m pytest -q` |
 
Useful options: `--cash 10000 --top 3 --fee 5 --holdings ALFA=100,GOLF=50 --weight 0.02 --lots 1,10,100 --date 2023-06-01 --model ann|forest`.
`python pipeline.py --help` lists them all. Your own data: `python pipeline.py prices.csv news.csv`.
 
**In the GUI:** set the inputs on tab 1, press **Run pipeline**, and watch tab 3 (loss curves). Tabs 4-7 show the model
comparison, per-stock predictions, goal portfolio with the trade sequence and running cash, and the explanation next to
its raw prompt. "Stop training early" ends the network's training at the next epoch.
 
### Using the LLM (`--llm` or the GUI checkbox)
- Needs `torch` and `transformers`, internet for the first model download (under 2 GB), and ideally a GPU.
- The sentiment feature needs about **2,400 model calls** on the sample data (`--every 5`), likely hours on a CPU and much less on a GPU.
  Scores are saved in `sentiment_cache.json` and reused, so the cost is paid once and an interrupted run resumes.
  `--every 10` halves it. Use the same `--every` everywhere or the cache will not be reused.
- If the model cannot load or a call fails, that stock scores `0.0` with reason `"offline"` and the app keeps running.
## 3. Data files
 
| File | Columns |
|---|---|
| prices CSV | `Date, Symbol, Close, Volume` |
| news CSV | `Timestamp, Symbol, Headline` |
 
`sample_market_A.csv` (made by `make_sample_data.py`) and `sample_news.csv` (made by `make_sample_news.py`) are **synthetic**.
Do not read finance conclusions into results on them.
 
## 4. What it does, and how it avoids leaking the future
 
- **Features** (6): 5/20-day return, price / 50-day average, 20/50-day average ratio, volume ratio, 20-day volatility.
  Each is shifted one day, so a row only sees data through the previous day. A 7th input is the LLM sentiment score.
- **Label:** the forward 20-day return `Close[t+20] / Close[t] - 1`.
- **Split:** chronological train / validation / test (about 70 / 15 / 15) with a 20-date **embargo** at both boundaries,
  so no training label overlaps validation or test. Normalization is fitted on training rows only.
- **Models:** training-mean baseline, random forest (Assignment 2 settings), and a PyTorch network (32, 16 hidden, ReLU,
  linear output, MSE, Adam 0.001, early stopping on validation, best weights restored).
- **Test set:** scored once per configuration, after everything is fitted. Nothing is tuned on it.
- **Sentiment:** the model sees only headlines published **before** the decision date; a later headline raises an
  `AssertionError` that is never swallowed. The LLM handles words only; all numbers come from our code.
- **Ranking:** final score = predicted return + weight x sentiment (default weight 0.02). Top N, equal dollars, whole shares.
- **Planner:** the Assignment 1 BFS, ported to Python with money in integer cents. If the BFS runs out of its node budget
  the plan is built directly with the same fewest-trades rule, and the app says so. Cash never goes below zero.
- **Explanation:** the prompt contains only values our code computed. If the LLM's reply has a number that is not in the
  prompt, the reply is rejected and the template is used.
`python verify.py` re-checks each of these on the real pipeline and writes `results/verification.txt`.
 
## 5. Files
 
| File | Contents |
|---|---|
| `data.py` | load prices and news, summaries, headlines strictly before a date |
| `features.py` | features, label, date split with embargo, normalization |
| `models.py` | baseline, random forest, neural network, loss history and plot helpers |
| `sentiment.py` | Qwen scorer with offline fallback, per-row sentiment with cache |
| `portfolio.py` | final score, top N, equal-dollar allocation, goal map, planner call, running cash |
| `planner.py` | Assignment 1 BFS (Python port) |
| `explain.py` | explainer prompt, template fallback, invented-number check |
| `evaluate.py` | test comparison and the with / without sentiment run |
| `pipeline.py` | runs every stage with progress callbacks (no Tkinter) |
| `views.py`, `gui.py` | what each tab shows; the Tkinter app |
| `verify.py` | leakage and end-to-end checks |
| `test_*.py` | unit tests |
| `core.py`, `app.py` | Assignment 2 originals, kept for reference, not imported |
 
## 6. Known limits
- The network barely beats the baseline on the sample data. That is expected: the sample prices are synthetic noise.
- Results use one random seed; small differences between models are within noise.
- Validation picks the network's best epoch, so validation scores are slightly optimistic. Only the test scores count.
- Sentiment is both an input to the models and added again in the final score. This double counts it on purpose
  (the project text asks for both); say so in any discussion of the ablation.

# Project Checklist

Check each box when the task is done, then initial and date it. Each step ends with a sign-off line that a second teammate initials after reviewing the work.

## Team

| Name              | Initials |
|-------------------|----------|
| Hailey Campebll   | HC       |
| Matthew Sychareun | MS       |
| Aidan Bush        | AB       |

## Module layout

| File | Contents | Origin |
|---|---|---|
| `data.py` | `load_prices`, `load_news`, `data_info` | A2 plus new |
| `features.py` | features, forward-return label, 3-way split with embargo, normalization | A2 modified |
| `models.py` | baseline, RF regressor, PyTorch ANN with per-epoch loss callback | new |
| `sentiment.py` | LLM scorer with the JSON-or-fallback-to-0 logic | new |
| `portfolio.py` | rank, combine score, allocate | A2 modified |
| `planner.py` | BFS port | A1 ported |
| `explain.py` | prompt builder, LLM call, template fallback | new |
| `pipeline.py` | runs stages in order and reports progress via callbacks | new |
| `gui.py` | Tkinter app | new |

Keep `pipeline.py` free of Tkinter code, so you can test the whole thing from the command line before the GUI exists.

---

## Step 1: Port and sanity-check (day 1-2, parallel)

- [X] Port the Java planner to `planner.py` — Initials: HC Date: 11/22
- [X] Test the planner on a small case, such as the one in the walkthrough — Initials: HC Date: 11/22
- [X] Copy `core.py` into `data.py` and `features.py` — Initials: HC Date: 11/22
- [X] Switch to the continuous forward-return label — Initials: MS Date: 11/24
- [X] Add the 3-way split with embargo — Initials: MS Date: 11/24
- [X] Add training-only normalization — Initials: MS Date: 11/24
- [X] Print the date ranges and the means and stds — Initials: HC Date: 11/24
- [X] Write the sample news file — Initials: HC Date: 11/24
- [X] Write the LLM scorer using the Qwen setup from the lab notebook — Initials: HC Date: 11/24
- [X] Return `(0.0, "offline")` on any failure — Initials: HC Date: 11/24

**Step 1 sign-off (reviewer):** Initials: HC Date: 11/24

---

## Step 2: Models (day 3-4)

- [X] Build the baseline — Initials: HC Date: 11/25
- [X] Build the forest regressor — Initials: HC Date: 11/25
- [X] Build the ANN (32,16 hidden, ReLU, linear output, MSE loss, Adam at lr 0.001, early stopping on validation) — Initials: HC Date: 11/25
- [X] Emit per-epoch train and validation loss — Initials: HC Date: 11/27
- [X] Evaluate once on test: baseline, forest, and ANN with MAE/RMSE and direction accuracy — Initials: HC Date: 11/27
- [X] Run with and without sentiment (zeroed) and keep both results for the write-up — Initials: HC Date: 11/27

**Step 2 sign-off (reviewer):** Initials: HC Date: 11/27

---

## Step 3: Rank, allocate, plan (day 4-5)

- [X] Compute the final score as predicted return plus weight × sentiment — Initials: HC Date: 11/27
- [X] Pick the top N — Initials: HC Date: 11/27
- [X] Allocate with equal dollars and whole shares — Initials: HC Date: 11/27
- [X] Build the goal map with zeros for unpicked holdings — Initials: HC Date: 11/27
- [X] Call the planner and compute the running cash balance for each trade — Initials: HC Date: 11/27
- [X] Write the explainer prompt from computed values only — Initials: HC Date: 11/27
- [X] Write the template fallback for LLM-off mode — Initials: HC Date: 11/27

**Step 3 sign-off (reviewer):** Initials: HC Date: 11/27

---

## Step 4: `pipeline.py` (day 5)

- [X] Chain every stage in order, with progress callbacks — Initials: HC Date: 11/28
- [X] Confirm `pipeline.py` has no Tkinter code — Initials: HC Date: 11/28
- [X] Test from the command line with the LLM on — Initials: MS Date: 11/28
- [X] Test from the command line with the LLM off — Initials: MS Date: 11/28

**Step 4 sign-off (reviewer):** Initials: MS Date: 11/28

---

## Step 5: Tkinter GUI (day 5-7)

**Layout**
- [X] `ttk.Notebook` tabs or panels for inputs, data and split info, training, model comparison, per-stock predictions, portfolio and trades, and explanation — Initials: MS Date: 11/28
- [X] `ttk.Treeview` for the tables — Initials: MS Date: 11/28
- [X] matplotlib `FigureCanvasTkAgg` for the loss curves — Initials: MS Date: 11/28
- [X] `ScrolledText` for the prompt and explanation side by side — Initials: MS Date: 11/28

**Threading**
- [X] Run the pipeline in a background thread — Initials: MS Date: 11/28
- [X] Worker puts progress and results on a `queue.Queue` — Initials: MS Date: 11/28
- [X] Main thread polls with `root.after(100, ...)` — Initials: MS Date: 11/28
- [X] No widgets are touched from the worker thread — Initials: MS Date: 11/28

**Required inputs**
- [X] File loaders (price history and news) — Initials: MS Date: 11/28
- [X] Split dates — Initials: MS Date: 11/28
- [X] Hidden sizes — Initials: MS Date: 11/28
- [X] Learning rate — Initials: MS Date: 11/28
- [X] Epochs — Initials: MS Date: 11/28
- [X] Sentiment weight — Initials: MS Date: 11/28
- [X] Number of stocks to pick (N) — Initials: MS Date: 11/28
- [X] Cash — Initials: MS Date: 11/28
- [X] Trading fee — Initials: MS Date: 11/28
- [X] LLM on/off toggle — Initials: MS Date: 11/28

**Required outputs**
- [X] Model comparison table — Initials: HC Date: 11/29
- [X] Per-stock predictions with sentiment scores and reasons — Initials: HC Date: 11/29
- [X] Goal portfolio — Initials: HC Date: 11/29
- [X] Planned trade sequence with total fee — Initials: HC Date: 11/29
- [X] Written explanation next to its raw prompt — Initials: HC Date: 11/29

**Step 5 sign-off (reviewer):** Initials: HC Date: 11/29

---

## Step 6: Verification and write-up (day 7+)

**Leakage checklist**
- [X] Normalization uses training rows only — Initials: HC Date: 11/29
- [X] Split is by date, not random — Initials: HC Date: 11/29
- [X] Embargo applied on both boundaries — Initials: HC Date: 11/29
- [X] No future headlines (asserted in code) — Initials: HC Date: 11/29
- [X] Test set touched only once — Initials: HC Date: 11/29

**Other checks**
- [X] Every number in the explanation appears in the displayed prompt — Initials: HC Date: 11/29
- [X] App runs end to end with the LLM off — Initials: HC Date: 11/29

**Write-up**
- [X] Model comparison — Initials: HC Date: 11/29
- [X] Sentiment ablation (with vs. zeroed) — Initials: HC Date: 11/29
- [X] Any numbers the LLM invented — Initials: HC Date: 11/29
- [X] README with run instructions — Initials: HC Date: 11/29

**Step 6 sign-off (reviewer):** Initials: HC Date: 11/29

---

## Final sign-off

All steps complete and reviewed.

| Name | Initials | Date |
|---|---|---|
| Hailey Campbell | HC | 11/29/2026 |
| | | |
| | | |
