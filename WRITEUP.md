# Stock Trader: Results and Verification (DRAFT)

> Sections marked **FILL IN** need a real run with the LLM on (`python evaluate.py --llm`, `python pipeline.py --llm`).
> Nothing in those sections has been measured yet, so no numbers are given for them.

## 1. Model comparison (LLM off, sample market, test block scored once)

Split: train 2019-03-13 to 2022-06-01 (10,092 rows), validation 2022-06-30 to 2023-02-14 (1,968 rows), test 2023-03-15 to 2023-11-28 (2,220 rows), 20-date embargo at both boundaries.

| Model | Test MAE | Test RMSE | Direction accuracy | R² |
|---|---|---|---|---|
| Baseline (training mean) | 0.05502 | 0.06796 | 48.0% | -0.0012 |
| Random forest (Assignment 2 settings) | 0.05426 | 0.06694 | 55.4% | 0.0284 |
| Neural network (32, 16) | 0.05483 | 0.06814 | 52.6% | -0.0067 |

**Reading it.** The forest improves on the baseline's MAE by about 1.4% and has the highest direction accuracy; the network is about level with the baseline (R² slightly below zero). None of the numbers is near the leak warning levels (direction accuracy above 80%, R² near 1). Edges this small are what honest evaluation of stock returns looks like, and with one seed they are within noise. The sample data is synthetic, so a null result is expected here.

**Network training.** Validation loss was lowest at epoch 1 (0.00630) and did not improve for the next 10 epochs, so early stopping kept the epoch-1 weights. Training loss kept falling (0.00606 to 0.00575) while validation loss rose, which is the start of overfitting; there was little for the network to learn. Per-epoch losses: `results/loss_history_with_sentiment.csv` and the plot `results/loss_curves.png`.

## 2. Sentiment ablation (with vs. zeroed): FILL IN

Both runs use the same 7 inputs; the "zeroed" run sets the sentiment column to 0.0. With the LLM off both columns are identical, so there is no finding yet (`results/ablation_difference.csv` is all zeros).

After `python evaluate.py --llm`, copy the numbers from `results/report.txt`:

| Model | MAE with | MAE zeroed | Direction with | Direction zeroed |
|---|---|---|---|---|
| Random forest | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Neural network | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

Say plainly whether the difference is larger than run-to-run noise (single seed: usually it is not). Mention that the sample news tone was generated from past returns, so sentiment can only reflect past momentum, never the future. State that sentiment is also added in the final score, so the ranking uses it twice.

## 3. Numbers the LLM invented: FILL IN

What is guaranteed by the code: the explainer prompt contains only numbers computed by our code, and any number in the LLM's reply that is not in that prompt causes the reply to be rejected and replaced by the template (`explain.invented_numbers`). `python verify.py` shows this works with a stand-in model that invents "47%" and "999 days".

What still has to be measured: run `python pipeline.py --llm` several times (different holdings or dates) and record, for each run, the line `Explanation [...]`. If it says `template (reply had numbers not in the prompt: ...)`, copy the list of invented numbers here. If every run says `llm`, report "0 invented numbers in N runs". The real Qwen model has not been run by the people who wrote this draft's code, so this count is unknown. Spelled-out numbers ("forty dollars") are not caught by the check; read the explanations by eye.

## 4. Verification (`python verify.py`, results/verification.txt)

| Check | Result | Evidence |
|---|---|---|
| Normalization uses training rows only | PASS | scaler equals the train rows' mean/std; differs from all-rows mean by up to 3.84% |
| Split is by date, not random | PASS | each block is entirely later than the one before |
| Embargo on both boundaries | PASS | 20 dates dropped at each boundary; last train label date 2022-06-29 < val start; last val label date 2023-03-14 < test start |
| No future headlines (asserted in code) | PASS | 396 scoring calls, 0 late headlines, 0 planted "surprise takeover bid" headlines reached the scorer; a future headline raises AssertionError |
| Test set touched once | PASS | scored once per comparison; replacing the test block with garbage changed nothing that was fitted |
| Every number in the explanation is in the prompt | PASS | template and stand-in LLM: 0 missing; invented numbers rejected |
| Runs end to end with the LLM off | PASS | `python pipeline.py` exit code 0, every section printed |

The unit test suite (`python -m pytest -q`) covers the same points in isolation.

## 5. Limitations
- Synthetic sample data; no conclusion about real markets.
- One random seed; no confidence intervals.
- Validation chooses the network's best epoch, so validation scores are slightly optimistic. Test scores are the reportable ones.
- The BFS planner cannot finish on goals that need dozens of trades (lots of 1, 10, 100); the app then builds the same fewest-trades plan directly and says so. Plans of 20+ trades are normal with those lot sizes.
- The LLM path (Qwen) and the Tkinter window were tested only with stand-ins until someone runs them on a real machine.
