"""What the GUI shows, as plain rows of text. No Tkinter, so it can be tested without a window.
Every function takes a PipelineResult and returns strings; gui.py only puts them into widgets."""
import explain as ex


def _cents(x):
    return int(round(float(x) * 100))


def comparison_rows(r):
    """Model comparison table: [(model, MAE, RMSE, direction accuracy, R-squared)]. Scored once on the test block."""
    t = r.comparison["table"]
    return [(row.model, f"{row.mae:.5f}", f"{row.rmse:.5f}", f"{row.direction_acc * 100:.1f}%", f"{row.r2:+.4f}")
            for row in t.itertuples()]


def comparison_note(r):
    lines = [f"Scored once on the held-out test block ({r.comparison['sizes']['test']:,} rows). Nothing was tuned on it.",
             f"Sentiment input: {r.sentiment_status}"]
    if not r.llm_on:
        lines.append("With the LLM off the sentiment input is 0.0 everywhere, so this is the 'sentiment zeroed' result. "
                     "For the with / without comparison, run:  python evaluate.py --llm")
    for w in r.comparison["warnings"]:
        lines.append("WARNING: " + w)
    for n in r.comparison["notes"]:
        lines.append("Note: " + n)
    lines.append("Reading the table: lower MAE / RMSE is better. A model that barely beats the baseline is normal for "
                 "stock returns. Direction accuracy above 80% or R-squared near 1 would point to a leak, not skill.")
    return "\n\n".join(lines)


def predictions_head(r):
    return (f"Decision date {r.decision_date.date()}. Ranked by the {r.model_used}. "
            f"Final score = predicted return + {r.config.weight} x sentiment.   Sentiment: {r.sentiment_status}")


def prediction_rows(r):
    """Per-stock predictions: [(rank, symbol, predicted, sentiment, score, headlines, reason, picked)]."""
    info = r.sentiment_table.set_index("Symbol")
    picked = set(r.picks["symbol"])
    rows = []
    for x in r.ranked.itertuples():
        n = int(info.loc[x.symbol, "n_headlines"]) if x.symbol in info.index else 0
        reason = str(info.loc[x.symbol, "reason"]) if x.symbol in info.index else ""
        rows.append((x.rank, x.symbol, f"{x.predicted * 100:+.2f}%", f"{x.sentiment:+.2f}", f"{x.score:+.4f}",
                     n, reason, "YES" if x.symbol in picked else ""))
    return rows


def _price(r, sym):
    if sym in r.prices:
        return float(r.prices[sym])
    for row in r.plan.rows:
        if row.symbol == sym:
            return float(row.price)
    return None


def goal_rows(r):
    """Goal portfolio: [(symbol, shares, price, cost)] for what is held at the end, whole shares only."""
    rows = []
    for sym, q in sorted(r.plan.goal.items()):
        if q > 0:
            px = _price(r, sym)
            rows.append((sym, f"{q:,}", f"${px:,.2f}" if px is not None else "", f"${q * _cents(px) / 100:,.2f}" if px is not None else ""))
    return rows


def goal_note(r):
    a = r.plan.allocation
    parts = [f"Spent ${a.spent_cents / 100:,.2f} of ${a.cash_cents / 100:,.2f} "
             f"(equal budget ${a.per_pick_cents / 100:,.2f} per stock, ${a.leftover_cents / 100:,.2f} left over before fees)."]
    sold = sorted(s for s, q in r.plan.goal.items() if q == 0)
    if sold:
        parts.append("Sold completely: " + ", ".join(sold) + ".")
    parts += a.notes
    return " ".join(parts)


def trade_rows(r):
    """Planned trades: [(step, 'BUY 10 KO', price, fee, cash after)]. Cash after is the running balance."""
    return [(t.step, f"{t.action} {t.lot} {t.symbol}", f"${t.price:,.2f}", f"${t.fee:,.2f}", f"${t.cash_after:,.2f}")
            for t in r.plan.rows]


def trade_note(r):
    p = r.plan
    text = (f"{p.num_trades} trades, total fees ${p.total_fee:,.2f}. Cash ${p.start_cash:,.2f} -> ${p.end_cash:,.2f}. "
            f"Cash never goes below zero. Plan method: {'Assignment 1 BFS' if p.method == 'bfs' else 'direct (BFS ran out of its search budget)'}.")
    return " ".join([text] + p.notes)


def explanation_head(r):
    s = f"Written by: {r.explain_source}."
    if r.explain_source.startswith("llm"):
        bad = ex.invented_numbers(r.explain_prompt, r.explanation)
        s += " Every number in it appears in the prompt." if not bad else " Numbers not in the prompt: " + ", ".join(bad)
    return s + "  If a number shows up here that is not in the prompt, the model invented it."
