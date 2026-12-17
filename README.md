# Quant Next-Day Market Direction Prediction

Can daily price and volume data predict whether the S&P 500 (`^GSPC`) will close higher tomorrow than
today? This project tests that with four classifiers: logistic regression, an RBF-kernel SVM, random forest
and XGBoost. Each model is tuned by walk-forward validation on 2019–2022 and evaluated once on 2023–2024. The
predictions are then traded as a long/cash strategy with transaction costs, against buy-and-hold.

**Short answer: no.** None of the models predicted next-day direction better than simply guessing "up"
every day, and none beat buy-and-hold. Details are in [Results](#results).

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Method](#method)
- [Results](#results)
- [Other commands](#other-commands)
- [Project layout](#project-layout)
- [Limitations](#limitations)

## How it works

Every evening after the market closes, the project does four things:

1. **Measure the last few weeks.** It computes 18 numbers from recent prices and volume: today's move, the
   last few days' moves, distance from the 5/10/20-day averages, RSI, MACD, volatility and volume changes.
2. **Ask four models.** Each model has learned, from years of history, how these numbers related to the next
   day's move. Each one answers **UP** or **DOWN** for the next trading day.
3. **Trade on it (in the backtest).** If the answer is UP, hold the index from the next morning's open;
   otherwise stay in cash. Every buy or sell pays a transaction cost.
4. **Check honestly.** The models are scored only on days they never saw during training or tuning, and
   compared with two simple alternatives: "always say up" and "just buy and hold".

The output is a direction, not a price. The project does not try to say "tomorrow will close at 6,100".

## Quick start

You only need [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
Open a terminal in this folder.

**1. Build once** (a few minutes the first time):

```bash
docker compose build
```

**2. Ask for a prediction:**

```bash
docker compose run --rm predict
```

This downloads the latest prices and retrains the four models on all past data, which takes about 30
seconds. It then prints whether each model expects the **next trading day** to close **UP or DOWN**, and the
majority vote.

| You want | Command |
| --- | --- |
| Next trading day, S&P 500 | `docker compose run --rm predict` |
| What the models would have said on a past day, and whether they were right | `docker compose run --rm predict --date 2024-12-17` |
| Another stock, ETF or index | `docker compose run --rm predict --ticker AAPL` |
| Both | `docker compose run --rm predict --ticker MSFT --date 2025-03-10` |

Tickers are Yahoo Finance symbols: `^GSPC` (S&P 500), `SPY`, `AAPL`, `MSFT`, `NVDA` and so on.

Example output for `--date 2024-12-17`:

```text
  ^GSPC  -  prediction made after the close of Tue 17 Dec 2024
  Close: 6,050.61  (-0.39% that day)
  Models trained on 2,506 past days (2015 to 2024)

  Model                 Chance of up    Says
  Logistic Regression   54.9%           UP
  SVM                   score +0.86     UP
  Random Forest         55.0%           UP
  XGBoost               57.6%           UP

  Majority vote for the next trading day: UP  (4 of 4 say up)

  What actually happened on Wed 18 Dec 2024: 5,872.16 (-2.95%) -> DOWN
  The vote was WRONG.
```

All four models said UP, and the index fell almost 3% on a Federal Reserve announcement day. Nothing in past
prices could have anticipated that news.

The SVM gives a score rather than a probability: above 0 means up, below 0 means down.

**How much to trust it:** not much. In the 2023–2024 test the models were right on 52–56% of days, and simply
guessing "up" every day was right on 56%. The models were tuned and tested only on the S&P 500, so for other
tickers the output is untested. Treat it as a demonstration of the method, not a signal to trade on.

## Method

**Data.** Daily `^GSPC` open, high, low, close and volume from Yahoo Finance via `yfinance`, 2014–2024. 2014
is used only to warm up the indicators; the modelling sample is 2015–2024 (2,515 trading days).

**Target.** $y_t = 1$ if $C_{t+1} > C_t$, else 0 (ties count as 0). The last day has no next close, so it has
no label and is dropped.

**Features (18).** Every feature uses only data up to day $t$:
- **Returns:** today's return, and returns lagged 1, 2, 3 and 5 days.
- **Trend:** the gap between the close and its 5-, 10- and 20-day moving averages, and the 5/20 moving-average
  spread.
- **Momentum:** RSI(14), and MACD(12, 26, 9) with its signal line and histogram, each divided by the close.
- **Volatility:** 5- and 20-day annualized volatility, and their ratio.
- **Volume:** the daily log change in volume, and volume relative to its 20-day average.

**Validation.** The data is split by time and never shuffled.

| Period | Years | Used for |
| --- | --- | --- |
| Initial training | 2015–2018 | First training window |
| Validation | 2019–2022 | Eight half-year walk-forward folds with an expanding training window, for tuning |
| Test | 2023–2024 | Run once at the end, with hyperparameters frozen and models refitted every 63 trading days |

- **Purging.** The row just before each evaluation window is dropped from training, because its label
  depends on a price inside that window.
- **Scaling.** Scalers are fitted on training rows only.
- **Selection.** Hyperparameters are chosen by mean validation ROC-AUC, with near-ties broken toward the more
  regularized model.
- **Search size.** 56 configurations were tried in total.

**Backtest.** Long when the model predicts up, cash otherwise.
- **Execution.** The signal uses day $t$'s close, so the trade happens at day $t+1$'s open. Trading at the
  same close is reported only as an idealized comparison.
- **Costs.** 5 bps per trade, with 0–20 bps tested for sensitivity.
- **Benchmark.** Buy-and-hold over the same dates.

**Checks.** A test suite verifies the main leakage and alignment risks:
- No feature changes when future data is removed.
- The label definition is correct.
- Training never contains a label realized inside its evaluation window.
- Scalers see only training rows.
- The backtest never multiplies a position by the return that produced it.

## Results

All numbers come from `python -m src.pipeline` on the frozen data snapshot (checksum in
`data/raw/metadata.json`). Re-running the pipeline reproduces them exactly. The development sample has 2,014
days (2015–2022) and the test set 501 days (2023–2024).

### Classification, test period 2023–2024

The market rose on 55.9% of test days, so "always up" is 55.9% accurate.

| Model | Accuracy [95% CI] | ROC-AUC [95% CI] | p (accuracy > base rate) |
| --- | --- | --- | --- |
| Logistic Regression | 0.561 [0.523, 0.599] | 0.465 [0.424, 0.507] | 0.48 |
| SVM (RBF) | 0.525 [0.485, 0.565] | 0.489 [0.439, 0.541] | 0.94 |
| Random Forest | 0.539 [0.497, 0.583] | 0.482 [0.442, 0.525] | 0.83 |
| XGBoost | 0.525 [0.483, 0.567] | 0.484 [0.437, 0.533] | 0.94 |
| Always up | 0.559 | 0.500 | — |
| Persistence (yesterday's direction) | 0.489 | 0.517 | 1.00 |

Confidence intervals come from a stationary block bootstrap (mean block length 10 days, 5,000 resamples). The
p-value is from a one-sided binomial test against the base rate.

- **No ranking skill.** Every model's test ROC-AUC is below 0.5, and every confidence interval includes or
  sits just below 0.5.
- **The best accuracy is not skill.** Logistic regression's 56.1% comes from tuning, which chose the strongest
  regularization in the grid (C = 0.001). The model predicted "up" on almost every day, so it is effectively
  the always-up rule.
- **The validation edge was already noise.** The selected models' mean validation AUCs were only 0.503–0.530,
  while individual folds ranged from about 0.39 to 0.62.

![ROC curves, test period](results/figures/roc_test.png)

### Why the models scored below 0.5 on the test set

Over 2015–2024, the correlation between one day's return and the next (lag-1 autocorrelation) is −0.14.
Almost all of that comes from 2020 (−0.35); without 2020 it is −0.007.

The development years leaned toward reversal: 2016, 2017, 2019 and 2021 were all negative. 2023 and 2024 were
slightly positive (+0.03 and +0.04). The models learned a short-term reversal pattern: the logistic
coefficients on today's return and the moving-average gaps are negative, and return and trend features
dominate permutation importance. That pattern did not hold in the test period.

Persistence, the opposite bet, was the only rule with a test AUC above 0.5, and its accuracy was still far
below the base rate. Relationships like this one appear and disappear over time, which is what the Adaptive
Markets Hypothesis (Lo, 2004) describes.

### Trading, test period, next-open execution, 5 bps per trade

| Strategy | Annual return | Sharpe [95% CI] | Max drawdown | Time invested | Trades | Break-even cost |
| --- | --- | --- | --- | --- | --- | --- |
| Buy-and-hold | 24.3% | 1.81 [0.47, 3.23] | 10.0% | 100% | 1 | — |
| Logistic Regression | 24.9% | 1.85 [0.49, 3.27] | 10.0% | 99.4% | 7 | 19.5 bps |
| Random Forest | 21.8% | 1.67 [0.34, 3.14] | 10.0% | 93.2% | 47 | 0 (behind at zero cost) |
| SVM (RBF) | 15.1% | 1.31 [−0.00, 2.65] | 8.7% | 83.2% | 117 | 0 (behind at zero cost) |
| XGBoost | 13.9% | 1.24 [−0.05, 2.58] | 10.2% | 79.0% | 142 | 0 (behind at zero cost) |

![Equity and drawdown, test period](results/figures/equity_test.png)

- **Behind even without costs.** SVM, random forest and XGBoost trail buy-and-hold even with zero transaction
  costs (18.5%, 23.2% and 18.0% a year vs. 24.4%). At 20 bps, XGBoost falls to 2.3% a year.
- **Logistic regression's lead is meaningless.** It comes from being out of the market on 3 of about 500
  days, and its Sharpe interval overlaps almost entirely with buy-and-hold's.
- **Execution timing doesn't change the picture.** The idealized same-close backtest gives the same result.
- **Validation agrees.** In 2019–2022, used only as a diagnostic, all four strategies also trailed buy-and-hold
  (3.3%–9.6% vs. 11.4% a year).
- **Two years is too short to separate strategies.** The Sharpe intervals are about ±1.4 wide.

### Findings

| Question | Finding |
| --- | --- |
| Can machine learning find predictive patterns in historical S&P 500 data? | Not out of sample. Test AUCs were 0.47–0.49, and no model's accuracy beat the base rate. |
| Which model performs best on unseen data? | No meaningful winner; all confidence intervals overlap. Logistic regression leads on accuracy only because it nearly always predicts up. |
| Does nonlinear modelling help? | No. XGBoost had the highest validation AUC (0.530) but did no better on the test set. The extra flexibility mainly added trading. |
| Which features matter most? | Recent returns and short moving-average gaps (reversal signals) on validation, but that relationship reversed in the test period. Volume and MACD added nothing measurable. |
| Does better accuracy mean better trading results? | Mostly through time in the market. In a strong bull market, the models that stayed invested longest did best. |
| How sensitive are results to costs, execution and market conditions? | Costs hurt in proportion to how often a model trades. Execution timing barely matters. Results vary by year and volatility regime with no stable pattern. |

## Other commands

```bash
docker compose run --rm tests        # unit and leakage tests (~1 second)
docker compose run --rm pipeline     # re-run the full study (~4 minutes)
docker compose run --rm pipeline python -m src.pipeline --refresh-data   # same, re-downloading the data
docker compose run --rm notebooks    # re-run the four notebooks in place
docker compose up jupyter            # Jupyter Lab on http://localhost:8888 (open the link printed in the terminal)
```

The project folder is mounted into the container, so everything is written to your machine:
- data goes to `data/`
- tables go to `results/tables/`
- figures go to `results/figures/`

The study reads a frozen copy of the 2014–2024 data in `data/raw/`. Its SHA-256 checksum is stored in
`metadata.json`, and the pipeline refuses to run if the file has changed.

`--refresh-data` downloads the data again. Yahoo sometimes revises history, so the numbers may shift slightly.
The `predict` command always downloads fresh data and never touches the frozen copy.

To change the study, edit `src/config.py` (dates, costs, hyperparameter grids) and re-run the pipeline. Each
re-check of the 2023–2024 results after a change makes that period less trustworthy as a true out-of-sample
test.

## Project layout

```text
├── data/
│   ├── raw/            frozen 2014–2024 download + metadata.json (checksum)
│   └── processed/      cleaned prices, feature/label dataset
├── notebooks/          01 data & EDA, 02 features, 03 models & validation, 04 test & backtest
├── results/
│   ├── figures/        ROC, confusion matrices, equity/drawdown, rolling accuracy, importance, costs, EDA
│   └── tables/         all metrics, tuning log, predictions, run metadata
├── src/
│   ├── config.py       every fixed setting: dates, windows, grids, costs, seeds
│   ├── data.py         download, frozen snapshot, data checks, cleaning
│   ├── target.py       next-day up/down label (the only forward-looking code)
│   ├── features.py     the 18 features
│   ├── splits.py       walk-forward folds, purging, test refit blocks
│   ├── models.py       the four models, reference rules, tuning
│   ├── evaluation.py   metrics, binomial test, block bootstrap, permutation importance
│   ├── backtest.py     long/cash strategy, costs, benchmark, performance metrics
│   ├── plots.py        figures
│   ├── pipeline.py     runs the whole study in order
│   └── predict.py      next-day prediction for any date or ticker
├── tests/              data, label, feature look-ahead, split, model and backtest tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt    pinned package versions
```

## Limitations

This is one asset, one horizon, one feature set and a two-year test period that was an unusually strong bull
market. A null result here does not prove that daily direction is unpredictable in general. It shows only that
these features and models, validated honestly, found nothing that survived out of sample.

- **No dividends.** `^GSPC` is a price index, so dividends are excluded from both the strategy and the
  benchmark.
- **Not directly tradable.** In practice you would trade an ETF or futures contract, which adds tracking error
  and fees.
- **Simplified execution.** Fills are assumed at the official open price.
- **Data quality.** Yahoo's index volume figures are of uncertain quality.
- **Short test period.** Two years of test data give wide confidence intervals.
- **Untested elsewhere.** The `predict` command works for any ticker, but the models were tuned and evaluated
  only on the S&P 500.

This is not investment advice.
