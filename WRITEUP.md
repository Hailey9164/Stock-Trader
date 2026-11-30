# Stock Trader: Results and Verification

## Summary

We built one pipeline: price and volume features, a neural-network return predictor (with a random forest and a training-mean baseline for comparison), LLM news sentiment, ranking and equal-dollar allocation, the Assignment 1 BFS trade planner, and a plain-English explanation. It runs fully offline with the LLM off. We checked it for look-ahead leakage and report the results as they came out:

- **No model reliably beats the baseline.** On the test block, the forest and the network are within about 0.3% of the training-mean baseline on MAE, direction accuracy is 48-51%, and every R² is below zero (section 1).
- **Sentiment shows no clear effect.** With and without the sentiment input, the forest is unchanged and the network is mixed (MAE 1.3% worse, direction accuracy 1.3 points better), which is within noise for one seed (section 2).
- **The sentiment scores are nearly constant.** The 0.8B model gave most stocks the same +0.80, which explains the null result (section 2).
- **The LLM invented no numbers in the two real explanations we checked**, though we found and fixed other problems in its writing (section 3).
- **All five leakage checks pass** (section 4).

**Data used for sections 1-3:** the team's own files, 12 symbols (AAPL, CAT, HD, JNJ, JPM, KO, MSFT, PFE, PG, VZ, WMT, XOM), 15,360 price rows from 2019-01-02 to 2023-11-28, and 1,396 news headlines. These files were generated for the course, not taken from a real market or news feed, so the results say nothing about real stocks. LLM: Qwen/Qwen3.5-0.8B, sentiment scored every 5 trading days.

## 1. Model comparison (LLM on, test block scored once)

Split: train 2019-03-13 to 2022-05-12 (9,924 rows), validation 2022-06-10 to 2023-01-20 (1,932 rows), test 2023-02-20 to 2023-10-31 (2,184 rows), 20-date embargo at both boundaries.

| Model | Test MAE | Test RMSE | Direction accuracy | R² |
|---|---|---|---|---|
| Baseline (training mean) | 0.04645 | 0.05867 | 48.0% | -0.0181 |
| Random forest (Assignment 2 settings) | 0.04659 | 0.05854 | 48.9% | -0.0136 |
| Neural network (32, 16) | 0.04655 | 0.05863 | 50.6% | -0.0167 |

**Reading it.** No model shows reliable skill. On MAE neither the forest nor the network beats the training-mean baseline (both are about 0.2-0.3% worse); on RMSE they are a hair better. Direction accuracy is 48-51%, close to a coin flip, and every R² is below zero. Nothing is near the leak warning levels (direction accuracy above 80%, R² near 1), so there is no sign of leakage. Differences this small are within noise for one seed.

**The result depends on the test window.** A second run with the decision date moved to 2023-06-01 gives a different test block (2022-09-20 to 2023-05-04) and somewhat better numbers: forest direction accuracy 55.7% and R² +0.0243, network R² +0.0208, against a baseline of 52.8% and R² -0.0183. That is the same code on a different period, which is a reminder that one window is weak evidence.

**Network training.** Validation loss was lowest at epoch 9 (0.00272) and did not improve for 10 more epochs, so early stopping ended at epoch 19 and kept the epoch-9 weights. Training loss fell slowly (0.00353 to 0.00325) while validation loss stayed flat near 0.0028, so the network learned very little. Per-epoch losses: `results/loss_history_with_sentiment.csv`; plot: `results/loss_curves.png`.

## 2. Sentiment ablation (with vs. zeroed)

Both runs use the same 7 inputs; the "zeroed" run sets the sentiment column to 0.0. Split for this run: train 2019-03-13 to 2022-05-12 (9,924 rows), validation 2022-06-10 to 2023-01-20 (1,932 rows), test 2023-02-20 to 2023-10-31 (2,184 rows), 20-date embargo at both boundaries. Test block scored once per configuration. (Source: `results/report.txt`.)

| Model | MAE with sentiment | MAE zeroed | Direction with | Direction zeroed | R² with | R² zeroed |
|---|---|---|---|---|---|---|
| Baseline (training mean) | 0.04645 | 0.04645 | 48.0% | 48.0% | -0.0181 | -0.0181 |
| Random forest | 0.04659 | 0.04665 | 48.9% | 48.9% | -0.0136 | -0.0168 |
| Neural network | 0.04655 | 0.04594 | 50.6% | 49.3% | -0.0167 | -0.0003 |

**Finding: no evidence that sentiment helps.**
- **Random forest:** essentially no change. MAE differs by 0.00006 (0.1%) and direction accuracy is identical (48.9%).
- **Neural network:** the results are mixed and the net effect is slightly negative. With sentiment, MAE is worse (0.04655 vs 0.04594, 1.3% higher), RMSE is worse, and R² is worse (-0.0167 vs -0.0003). Direction accuracy is 1.3 points higher with sentiment (50.6% vs 49.3%), but on 2,184 test rows a 1.3-point gap is about the size of the random sampling error, so it is not a reliable gain.
- **Against the baseline:** neither model with sentiment beats the baseline's MAE (0.04645). The only model that does is the network with sentiment zeroed (0.04594, about 1.1% better), so that small gain is not caused by sentiment. All direction accuracies are between 48% and 51%, close to a coin flip, and all R² values are at or below zero. Nothing is near the leak warning levels (direction above 80%, R² near 1).

**Why this is probably noise, and what it does not show.**
- Each number comes from one random seed on one split. The two network runs also stopped at different epochs (best epoch 9 with sentiment, 8 without), so a gap of about 1% in MAE is within what retraining alone can produce. We did not repeat the runs, so we cannot put a confidence interval on it.
- The news was generated, but we do not know how (for example, whether each headline's tone was tied to the stock's returns). Without that we cannot say whether sentiment could have helped on this data, so the result above is a statement about this dataset only.
- This ablation tests sentiment only as a model input. Sentiment is also added to the final ranking score (predicted return + weight x sentiment), so the ranking uses it a second time; that second use is not measured by this table.
- "Removing sentiment changes nothing" is a legitimate result. We report it as it came out.

**Why the sentiment input has so little to offer: the scores barely vary.** In the two decision-day rankings from `python pipeline.py --llm`, most stocks received the same score. On 2023-11-28, 10 of 12 stocks scored +0.80, one +0.90 and one 0.00. On 2023-06-01, 7 of 12 scored +0.80, one +0.90, two 0.00 and two negative (-0.80, -0.90). A column that is almost a constant carries almost no information, which fits the null ablation above. The scores also do not always match the model's own reason: on 2023-11-28 WMT scored +0.80 with the reason "WMT recalls product, indicating negative sentiment". Together this suggests the small 0.8B model is giving close to a default positive score instead of reading the headlines. Because most stocks get the same +0.80, the final score (predicted return + 0.02 x sentiment) adds about the same 0.016 to nearly all of them, so the ranking is decided almost entirely by the predicted return.

## 3. Numbers the LLM invented

The explainer prompt contains only numbers computed by our code, and any number in the LLM's reply that is not in the prompt makes the code reject the reply and use the template instead (`explain.invented_numbers`). We ran the real Qwen model twice and compared each reply with its displayed prompt.

| Run | Source shown | Digit numbers not in the prompt | Words (limit 90) |
|---|---|---|---|
| Decision date 2023-11-28, cash $5,000, top 2 | llm | 0 | 76 |
| Decision date 2023-06-01, cash $10,000, top 3 | llm | 0 | 104 |

**Result: 0 invented numbers in 2 runs.** Every figure in both paragraphs ($35.00, $133.26, $2,500.00, $5,000.00; 2.5%, 2.2%, 0.4%, 22 trades, $110.00, $136.34, $10,000, $3,333.33) appears in its prompt. The spelled-out numbers ("two", "seven", "three") also match the prompt, but the automatic check cannot see those, so we read them by eye. Two runs is a small sample.

**Other problems we found by reading the explanations** (none is an invented number). We then fixed the first, second-to-last and last of these in the code, but have not yet re-run the real model to see the effect, so the two runs above are from the original prompt:
- The second paragraph is 104 words and ignores the prompt's 90-word limit. The code did not enforce a length. It now keeps whole sentences up to 90 words, or falls back to the template.
- The first calls the stocks "high-performing", which the prompt does not say.
- The second says the plan gives no "percentage gains" right after quoting three predicted percentages.
- Both start with "The student project outlines...", copying the prompt's own framing. The prompt no longer says "student project" and now asks the model to start with what the plan buys.
- Reasons from the sentiment scorer were cut off at 120 characters, which is why one reason in the second prompt ends mid-word ("generally positive sent"). They are now cut at a word boundary.

A third attempt stopped before the explanation because the holdings typed (ALFA, GOLF) were not in this price data. That was an input error reported clearly by the program, not an LLM failure.

## 4. Verification (`python verify.py`, results/verification.txt)

We ran `python verify.py` on the team's own data (the same files used in sections 1-3). All 7 checks pass. Each check recomputes the property independently instead of trusting the code under test.

| Check | Result | Evidence |
|---|---|---|
| Normalization uses training rows only | PASS | the scaler's mean and standard deviation equal those of the training rows alone; they differ from the all-rows mean by up to 33.9%, so validation and test rows were not used |
| Split is by date, not random | PASS | train ends 2022-05-12, validation runs 2022-06-10 to 2023-01-20, test starts 2023-02-20; each block is entirely later than the one before |
| Embargo on both boundaries | PASS | 20 dates dropped at each boundary; the last training label date (2022-06-09) is before validation starts, and the last validation label date (2023-02-17) is before test starts |
| No future headlines (asserted in code) | PASS | 384 scoring calls checked, none with a headline dated on or after its decision date; a future headline raises an `AssertionError`. (Our news file has no planted future headlines, so the separate planted-headline test is trivially true here. It was a real test on the course sample files, where none reached the scorer.) |
| Test set touched once | PASS | the test block (2,184 rows) is scored once per comparison; replacing it with garbage left the scaler, network history, best epoch and forest predictions identical, and only the scores changed |
| Every number in the explanation is in the prompt | PASS | the template explanation (13 numbers) has none missing from the prompt, as does a stand-in LLM reply; a reply with invented numbers (47, 999) was rejected and replaced by the template. The real Qwen explanations are checked in section 3 |
| Runs end to end with the LLM off | PASS | `python pipeline.py` exits with code 0 and prints every section |

The unit test suite (`python -m pytest -q`) covers the same points in isolation. Some of its tests need the original course sample files and skip when they are not present.

## 5. Limitations
- One random seed and one split per result; no confidence intervals. The 2023-06-01 run shows results move with the test window.
- Validation chooses the network's best epoch, so validation scores are slightly optimistic. Test scores are the reportable ones.
- The sentiment scores from the 0.8B model are close to constant and sometimes contradict their own reasons (section 2). We did not tune the prompt or try a larger model.
- The explanation check catches digits only; it cannot catch unsupported adjectives or contradictions in the wording (section 3). Only two real explanations were examined, and both were produced before the prompt and word-limit fixes.
- The BFS planner cannot finish on goals that need dozens of trades (lots of 1, 10, 100); the app then builds the same fewest-trades plan directly and says so. Plans of 20+ trades are normal with those lot sizes (the second run above had 22).
- The Tkinter window (`python gui.py`) was run by a team member and works; the Qwen model was also run for real (sections 2 and 3).
