"""Step 6 verification: checks the leakage list and the other checks on the REAL pipeline, not on toy data,
and prints the evidence for each. Writes results/verification.txt.

    python verify.py            (about 40 seconds, LLM off, uses the sample files)
    python verify.py --prices my_prices.csv --news my_news.csv

Each check recomputes the thing independently instead of trusting the code under test. Exit code 1 if any check fails.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

import evaluate as ev
import explain as ex
import features as F
import pipeline as PL
import sentiment as S
from data import load_news, load_prices

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = []                                        # (group, name, passed, evidence)


def check(group, name, fn):
    try:
        ok, evidence = fn()
    except Exception as e:                          # noqa: BLE001
        ok, evidence = False, f"{type(e).__name__}: {e}"
    RESULTS.append((group, name, bool(ok), evidence))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}\n        {evidence}", flush=True)


def fake_llm(prompt):
    if "Return JSON only" in prompt:
        return '{"score": 0.3, "reason": "stand-in model"}'
    n = re.search(r"Number of trades: (\d+)", prompt).group(1)
    fee = re.search(r"Total fees: (\S+)", prompt).group(1)
    return f"The plan makes {n} trades and costs {fee} in fees."


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices", default=os.path.join(HERE, "sample_market_A.csv"))
    ap.add_argument("--news", default=os.path.join(HERE, "sample_news.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args(argv)

    prices, news = load_prices(a.prices), load_news(a.news)
    feats = F.build_features(prices, 20)
    feats["sentiment"] = 0.0
    train, val, test, info = F.split_by_date(feats)
    cols = F.FEATURES + ["sentiment"]
    print("Running the real pipeline once (LLM off) ...", flush=True)
    r = PL.run_pipeline(PL.PipelineConfig(prices_path=a.prices, news_path=a.news, cache_path=None, every_n_days=20))
    print(f"\nLEAKAGE CHECKLIST  (prices: {os.path.basename(a.prices)})")

    # ------------------------------------------------------------ 1. normalization uses training rows only
    def c1():
        mu, sigma = r.comparison["mu"], r.comparison["sigma"]
        want_mu, want_sd = train[F.FEATURES].mean(), train[F.FEATURES].std(ddof=0)
        same = np.allclose(mu[F.FEATURES], want_mu) and np.allclose(sigma[F.FEATURES], want_sd)
        all_mu = feats[F.FEATURES].mean()
        differs = not np.allclose(mu[F.FEATURES], all_mu, rtol=1e-6, atol=0)
        worst = float(np.max(np.abs(mu[F.FEATURES] - all_mu) / (np.abs(all_mu) + 1e-12)))
        return same and differs, (f"scaler mean/std equal the TRAIN rows' mean/std (recomputed here); they differ from the "
                                  f"all-rows mean by up to {worst:.2%}, so val/test were not used")
    check("leak", "Normalization uses training rows only", c1)

    # ---------------------------------------------------------------------- 2. split is by date, not random
    def c2():
        a1, a2, a3 = train["Date"].max(), val["Date"].min(), val["Date"].max()
        b1 = test["Date"].min()
        ordered = a1 < a2 and a3 < b1
        rnd = F.split_by_date  # noqa: F841  (kept for readability)
        return ordered, (f"train ends {a1.date()} < val starts {a2.date()}; val ends {a3.date()} < test starts {b1.date()}. "
                         f"Every row of a block is on a later date than every row of the one before it (a random split would overlap)")
    check("leak", "Split is by date, not random", c2)

    # ---------------------------------------------------------------------- 3. embargo on both boundaries
    def c3():
        dates = sorted(feats["Date"].unique())
        pos = {d: i for i, d in enumerate(dates)}
        gap1 = pos[val["Date"].min()] - pos[train["Date"].max()] - 1
        gap2 = pos[test["Date"].min()] - pos[val["Date"].max()] - 1
        exact1 = train["label_date"].max() < val["Date"].min()          # last training LABEL is known before val begins
        exact2 = val["label_date"].max() < test["Date"].min()
        ok = gap1 >= 20 and gap2 >= 20 and exact1 and exact2
        return ok, (f"dates dropped between train|val = {gap1}, val|test = {gap2} (need >= 20). Latest label date used in "
                    f"train is {train['label_date'].max().date()} (< val start), in val {val['label_date'].max().date()} (< test start)")
    check("leak", "Embargo applied on both boundaries", c3)

    # ------------------------------------------------------------------ 4. no future headlines, asserted in code
    def c4():
        seen = []
        real = S.assert_before

        def spy(headlines, decision_date):
            seen.append((list(headlines), pd.Timestamp(decision_date)))
            return real(headlines, decision_date)

        S.assert_before = spy
        try:
            S.sentiment_for_rows(feats, news, fake_llm, every_n_days=40)
            S.score_all(sorted(feats["Symbol"].unique()), news, r.decision_date, generate_fn=fake_llm)
        finally:
            S.assert_before = real
        late = [(ts, d) for hl, d in seen for ts, _ in hl if pd.Timestamp(ts) >= d.normalize()]
        traps = [t for hl, d in seen for _, t in hl if "surprise takeover bid" in t]
        try:                                          # the guard itself fires, and score_sentiment does not swallow it
            S.score_sentiment("X", [(pd.Timestamp("2024-01-02 09:00"), "future news")], "2024-01-02", fake_llm)
            fires = False
        except AssertionError:
            fires = True
        ok = len(seen) > 100 and not late and not traps and fires
        return ok, (f"{len(seen)} scoring calls checked: 0 headlines on/after their decision date, 0 of the planted "
                    f"'surprise takeover bid' future headlines reached the scorer; a future headline raises AssertionError: {fires}")
    check("leak", "No future headlines (asserted in code)", c4)

    # ---------------------------------------------------------------------------- 5. test set touched only once
    def c5():
        calls, real = [], ev.compare_on_test
        ev.compare_on_test = lambda *x, **k: (calls.append(len(x[2])), real(*x, **k))[1]
        try:
            ev.run_comparison(train, val, test, cols, ann_params=dict(epochs=8))
        finally:
            ev.compare_on_test = real
        once = len(calls) == 1
        te2 = test.copy()                              # destroy the test block: nothing fitted may change
        te2[F.FEATURES] = te2[F.FEATURES] * 100 + 5
        te2["label"] = np.random.default_rng(1).normal(size=len(te2))
        x, y = ev.run_comparison(train, val, test, cols, ann_params=dict(epochs=8)), ev.run_comparison(train, val, te2, cols, ann_params=dict(epochs=8))
        probe = np.random.default_rng(0).normal(size=(40, len(cols)))
        same = (np.allclose(x["mu"], y["mu"]) and x["ann"].best_epoch_ == y["ann"].best_epoch_
                and np.allclose(x["ann"].history_["val_loss"], y["ann"].history_["val_loss"], rtol=1e-6)
                and np.allclose(x["models"]["forest"].predict(probe), y["models"]["forest"].predict(probe)))
        return once and same and not np.allclose(x["table"]["mae"], y["table"]["mae"]), (
            f"the test scorer ran {len(calls)} time(s) per comparison on {calls[0]:,} rows; replacing the test block with garbage left the "
            f"scaler, network history, best epoch and forest predictions identical (only the scores changed)")
    check("leak", "Test set touched only once", c5)

    # ------------------------------------------------------------------------------------- other checks
    print("\nOTHER CHECKS")

    def c6():
        r2 = PL.run_pipeline(PL.PipelineConfig(prices_path=a.prices, news_path=a.news, cache_path=None, every_n_days=40,
                                               ann_params=dict(epochs=5), use_llm=True), generate_fn=fake_llm)
        liar = PL.run_pipeline(PL.PipelineConfig(prices_path=a.prices, news_path=a.news, cache_path=None, every_n_days=40,
                                                 ann_params=dict(epochs=5), use_llm=True),
                               generate_fn=lambda p: fake_llm(p) if "JSON" in p else "Expect a 47% gain in 999 days.")
        e1, e2 = ex.invented_numbers(r.explain_prompt, r.explanation), ex.invented_numbers(r2.explain_prompt, r2.explanation)
        rejected = liar.explain_source.startswith("template (reply had numbers not in the prompt")
        ok = not e1 and not e2 and r2.explain_source == "llm" and rejected
        return ok, (f"template explanation: {len(ex.numbers_in(r.explanation))} numbers, 0 missing from the prompt; stand-in LLM "
                    f"explanation: 0 missing; a reply with invented numbers (47, 999) was rejected and replaced by the template. "
                    f"(The real Qwen model has not been run in this check.)")
    check("other", "Every number in the explanation appears in the displayed prompt", c6)

    def c7():
        out = subprocess.run([sys.executable, os.path.join(HERE, "pipeline.py"), a.prices, a.news, "--epochs", "5", "--every", "40"],
                             capture_output=True, text=True, timeout=600, cwd=HERE)
        text = out.stdout
        need = ["[100%]", "Held-out test scores", "Ranking by", "cash after", "Explanation [template (LLM off)]", "prompt sent to the explainer"]
        missing = [n for n in need if n not in text]
        return out.returncode == 0 and not missing, (f"`python pipeline.py` exit code {out.returncode}; every section printed"
                                                      + (f"; MISSING: {missing}" if missing else "") + (f"; stderr: {out.stderr[-200:]}" if out.returncode else ""))
    check("other", "App runs end to end with the LLM off", c7)

    # ------------------------------------------------------------------------------------------ summary
    failed = [x for x in RESULTS if not x[2]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "verification.txt"), "w", encoding="utf-8") as f:
        f.write(f"Verification run on {os.path.basename(a.prices)} / {os.path.basename(a.news)}\n\n")
        for g, n, ok, ev_ in RESULTS:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {n}\n    {ev_}\n")
        f.write(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed\n")
    print(f"saved {os.path.join(a.out, 'verification.txt')}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
