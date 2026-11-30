# Research status

This file records what is implemented, one real-data run, and what is not built.
It does not claim a 90% hit rate or a tradable edge.

## Architecture

The repository already had Yahoo downloads, a composite top-5 screener, a
next-open backtest, and walk-forward momentum. This branch adds safer
valuation when prices are missing, and a separate research path that labels
21-, 42-, and 63-session open-to-open returns without using those labels as
features.

There is no order router. `python -m src.research` only prints a report.

## Audit

`_mark()` used to ignore a holding when that session had no price. The position
disappeared from equity for the day and, if a rebalance ran, its value could be
treated as if it were not capital. The engine now:

- marks a missing print at the last positive price and logs `stale_mark`
- writes the shares off at zero after `delist_after` sessions (default 10) with
  neither an open nor a close, and logs `delisted` with the loss
- refuses to sell a name that has no open, and does not spend that locked value
  on names that are trading

On the downloaded panel below, every name had a price every session, so this
run recorded zero stale marks and zero delistings. The synthetic tests cover
the hole and the write-off.

Other limits that are still true:

- Theme lists are today's survivors. Delisted names are absent.
- Yahoo returned XYZ history back to 2016. That is the vendor series, not a
  point-in-time membership file, and it may stitch the old SQ history.
- Adjusted OHLC follows Yahoo's corporate-action adjustment. There is no
  separate dividend or split ledger.
- `quality_screen` and the live screener still read the current `.info`
  snapshot. The research model does not.
- Portfolio `hit_rate` is the fraction of up days. Recommendation precision is
  a different number and is labeled `precision_profitable`.
- Costs are a flat 1 bp commission plus 5 bp slippage. There is no spread model
  and no capacity limit.
- `bench_*` features are identical for every name on a given day, so a
  cross-sectional rank correlation for them is undefined.

## What was run

Command:

```bash
python -m src.research \
  --themes tech,finance,healthcare \
  --start 2016-01-01 \
  --end 2026-11-21 \
  --holdout-days 126
```

Data: yfinance adjusted daily OHLC, requested 2016-01-01 through 2026-11-21.
Last session in the file was 2026-11-20. No ticker was skipped. Seventeen
symbols (the three themes, SPY, XLK, XLF, XLV). Missing opens: 0. Missing
closes: 0.

Strategy baseline: monthly rebalance, $100,000, 1 bp commission, 5 bp slippage,
walk-forward of 504 train sessions and 126 test sessions. Momentum's lookback
was chosen only on the preceding train window. Reported path: 2018-01-31
through 2026-11-20, sample `out_of_sample`.

| strategy | CAGR | Sharpe | max drawdown | ann. turnover | costs | ending equity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| top_n | 10.63% | 0.59 | -35.1% | 8.38x | $7,717 | $242,837 |
| momentum_equal | 18.36% | 0.83 | -33.0% | 6.30x | $8,471 | $439,766 |
| momentum_vol | 11.81% | 0.72 | -26.6% | 5.83x | $5,253 | $266,690 |
| buy_hold_SPY | 12.44% | 0.71 | -33.7% | 0.11x | $60 | $280,082 |
| buy_hold_XLK | 19.39% | 0.79 | -33.6% | 0.11x | $60 | $474,340 |
| buy_hold_XLF | 9.18% | 0.50 | -42.9% | 0.11x | $60 | $216,316 |
| buy_hold_XLV | 10.16% | 0.64 | -28.4% | 0.11x | $60 | $233,969 |

Sharpe uses a zero risk-free rate and 252 trading days. Over this survivor
universe, equal-weight momentum beat SPY and the top-5 composite did not.
XLK beat every active rule. That is not a claim of alpha: the stock list is
small, partly technology, and missing every name that no longer trades.

The last 126 sessions (2026-05-26 through 2026-11-20) are a short slice of that
same walk-forward equity curve. Total return, not the annualized rate:

| strategy | total return |
| --- | ---: |
| top_n | +0.4% |
| momentum_equal | +16.5% |
| momentum_vol | +16.5% |
| buy_hold_SPY | -7.6% |
| buy_hold_XLK | -19.3% |
| buy_hold_XLF | +6.0% |
| buy_hold_XLV | +20.3% |

Annualized Sharpe on this slice is not comparable to the eight-year figure.

## 21 / 42 / 63 session models

Features are trailing momentum (1, 3, 6, and 12-minus-1 months), distance from
the 50- and 200-day averages, 21- and 63-day volatility, 63-day drawdown,
21-day volume versus its average, and 63-day strength versus SPY. The label is
`open[t+1+horizon] / open[t+1] - 1`, minus 12 bp for a round trip (the same
6 bp per side as the backtest). Rows whose exit open is not in the file are
unlabeled.

Model choice uses only dates before 2026-05-26. Overlapping labels that reach
the test window are purged. Seventeen purged folds, 27,846 labeled rows each
horizon. The selected score is the one with the highest mean daily Spearman
correlation on those folds. Ties would prefer the simpler score. The holdout
starts 2026-05-26 and was not used for that choice or for the logistic
threshold.

Validation mean daily IC:

| horizon | momentum | ridge | boosted tree |
| --- | ---: | ---: | ---: |
| 21 | 0.030 | 0.009 | -0.028 |
| 42 | 0.051 | 0.047 | -0.001 |
| 63 | 0.067 | 0.051 | -0.016 |

Momentum was selected at every horizon. The tree model was not.

Development-sample feature IC (pre-holdout, labels still overlap each other so
the days are not independent draws) was small. The largest positive values were
63-day volatility (0.060 / 0.070 / 0.087 at 21 / 42 / 63 sessions) and distance
above the 200-day average (0.032 / 0.054 / 0.074). One-month momentum was about
zero. On the holdout those same features' rank correlations were negative,
except 21-day volume ratio at the 63-session horizon (+0.03). Market-wide
features do not vary across names inside a day, so their cross-sectional IC is
undefined.

Holdout recommendation precision is the fraction of picks with a positive net
holding-period return. Momentum recommends at most one name per day, and only
when 12-1 momentum is positive and the close is above the 200-day average.
The logistic threshold 0.70 was the validation grid point with the highest
precision among thresholds that produced at least 30 validation picks
(validation precision about 0.64 to 0.65). That validation precision is not
the holdout result.

| horizon | momentum picks | momentum precision | momentum mean net | all-names base rate | logistic picks | logistic precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21 | 104 | 50.0% | +0.7% | 64.4% | 4 | 0% |
| 42 | 83 | 44.6% | +1.0% | 68.4% | 4 | 0% |
| 63 | 62 | 17.7% | -4.8% | 70.2% | 51 | 51.0% |

Holdout momentum rank IC was -0.18, -0.34, and -0.41. The 90% precision target
was not met. Picks were less often profitable than the average name in the
same holdout. `rank_latest` returns an empty table when no name clears the bar.

## References used for the design

- Jegadeesh and Titman, "Returns to Buying Winners and Selling Losers," Journal
  of Finance, 1993. Past medium-term winners tend to keep outperforming over
  the next several months. That is why 3-, 6-, and 12-month momentum are
  features, and why the baseline strategy is allowed to hold cash when
  momentum is negative.
- Novy-Marx, "Is Momentum Really Momentum?," Journal of Financial Economics,
  2012. Skipping the most recent month is the 12-1 feature and the default
  momentum strategy.
- Lopez de Prado, Advances in Financial Machine Learning, Wiley, 2018. Training
  labels that overlap the test window are removed. That is the purge in
  `src/research/splits.py`.

Fundamental ratios were not added. A current Yahoo snapshot would use numbers
that were not known on the decision date, and this project does not have
filing dates.

## Prediction ledger

`PredictionLedger` appends a forecast line and, later, a settlement line.
Loading the file replays both. A second write cannot change the forecast, and
settlement is rejected until `horizon` sessions have elapsed. Failed outcomes
are tagged only from the numbers: forecast above the realized net return,
negative benchmark return, negative sector return. Those tags can stack. They
are not a narrative of why the stock moved.

No live prediction file is checked in. The ledger is the mechanism; it has not
been run as a production journal.

## Point-in-time S&P sector study (2026-11-30)

Command:

```bash
python -m src.research --pit-sectors --start 2016-01-01 --end 2026-11-21 --holdout-days 126
```

Membership cache: `data/universe/sp500_membership.csv`, fetched 2026-11-30 from the Wikipedia current constituent list and the historical changes table. Reconstructed membership is about 496–502 names on quarter-ends from 2016 through 2026. The index has about 500 companies and a few extra share classes, so that range is the right order of magnitude. 252 intervals have an unknown start because the changes table records the removal but not the original addition. Those names are members until their removal date; they are not a second hidden index.

The model and momentum book use a subset: point-in-time members whose **current** Wikipedia GICS sector is Information Technology, Financials, or Health Care. That is 212 tickers. **360 historical tickers have a blank sector** because the changes table does not give GICS, so removed companies are in the membership file and out of this run. On 2016-01-04 the full reconstruction has 496 members and the sector subset has 133. The subset grows toward 212 as names that are still in the index today are added. That is a survivor bias inside the sector cut, and it is why this is not a full S&P 500 test.

Prices: yfinance adjusted daily bars. 0 tickers failed to download. 15,637 missing close/open cells are names aligned to the SPY calendar before their first bar (13 names start after 2016-01-04). The momentum and buy-and-hold books recorded 0 stale marks and 0 delistings. SEC companyfacts: 212 CIKs cached, 3,990 filing snapshots. Truist (`TFC`) produced no annual 10-K in the parser. Raw JSON is gitignored.

Costs are 1 bp commission and 5 bp slippage. Sharpe uses a zero risk-free rate.

Momentum is the 12-1 rule, top 20 equal weight, long only when momentum is positive and the close is above the 200-day average, and only if the name was a member that day. Window **2017-01-31 through 2026-11-20** (the strategy needs a year of history). SPY and XLK over that same window:

| strategy | CAGR | Sharpe | max DD | ending equity |
| --- | ---: | ---: | ---: | ---: |
| momentum top 20, PIT sector subset | 15.23% | 0.61 | -36.5% | $400,420 |
| SPY | 13.75% | 0.80 | -33.7% | $352,714 |
| XLK | 21.08% | 0.87 | -33.6% | $649,860 |

Momentum's CAGR was higher than SPY's and its Sharpe was worse. XLK beat both. The last 126 sessions (2026-05-26 through 2026-11-20) lost 24.6% in the momentum book, versus 7.6% for SPY and 19.3% for XLK. That holdout does not show an edge.

Models use the same purged walk-forward and the same holdout start, 2026-05-26. Ridge had the highest validation IC in every feature set and horizon, so it was selected. Adding filing-dated fundamentals did not raise that validation IC.

| horizon | features | validation IC ridge | holdout IC | holdout picks | precision | base rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 21 | price only | 0.027 | -0.086 | 104 | 56.7% | 58.3% |
| 21 | price + filings | 0.026 | -0.083 | 104 | 56.7% | 58.3% |
| 42 | price only | 0.024 | -0.121 | 83 | 69.9% | 58.9% |
| 42 | price + filings | 0.022 | -0.113 | 83 | 68.7% | 58.9% |
| 63 | price only | 0.025 | -0.063 | 62 | 62.9% | 60.1% |
| 63 | price + filings | 0.020 | -0.061 | 62 | 62.9% | 60.1% |

Development-sample daily IC for the filing features was small (earnings yield about 0.02 to 0.04, revenue growth about 0.02 to 0.03). On the holdout, earnings yield and gross margin stayed positive (earnings yield 0.08 / 0.07 / 0.12; gross margin 0.09 / 0.13 / 0.17) while revenue growth turned negative. These daily correlations overlap and are not independent bets.

A monthly top-20 book built from the out-of-fold ridge scores, costs on, from 2017-07-31 through 2026-11-20:

| book | CAGR | Sharpe | max DD |
| --- | ---: | ---: | ---: |
| ridge, price only, 21-day label | 18.74% | 0.71 | -39.3% |
| ridge, price + filings, 21-day label | 16.98% | 0.66 | -37.8% |
| SPY over the same dates | 13.39% | 0.77 | -33.7% |
| XLK over the same dates | 20.54% | 0.84 | -33.6% |

The 21-day price-only ridge book beat SPY on CAGR and lost to XLK. Adding fundamentals lowered the CAGR. Every one of these ridge books lost money in the untouched holdout (about -15% to -25%). That is the result that matters for a claim of an edge, and it is not an edge. Precision never approached 90%. Logistic probabilities on the holdout were higher than the base rate at 21 and 63 days (71% on 77 picks; 74% on 62 picks) and the picks overlap, so those percentages are not 77 or 62 independent trials.

## Desk signal (RohOnChain, 3 Nov 2026)

The rule was published in an X post and came with no backtest. Implemented on daily bars:

- Enter when the close is above the prior 20-session high, volume is at least 1.5 times the prior 20-session average, and RSI(14) is above 50.
- Do not enter when ATR(14) is in the top 10 percent of its last 100 values.
- Exit when the close is below the prior 20-session low and RSI(14) is below 50, or after N sessions.
- N was chosen from {10, 20, 40} by Sharpe on data through **2026-05-22**, the session before the holdout. Training Sharpes were 0.556, 0.889, and 0.889. **N = 40** was the maximum, ahead of 20 by a negligible margin. The holdout was not used for that choice.

Same sector subset, point-in-time membership, 1 bp commission, 5 bp slippage. Each book starts in cash at the holdout, so this is not a continuation of the earlier equity curve. Momentum stays monthly. The desk rule is daily.

| strategy | window | total return | Sharpe | max DD | costs |
| --- | --- | ---: | ---: | ---: | ---: |
| desk signal, N=40 | 2026-05-26 to 2026-11-20 | -11.5% | -1.18 | -15.1% | $971 |
| momentum top 20 | 2026-05-29 to 2026-11-20 | -22.8% | -0.49 | -35.5% | $246 |
| SPY | 2026-05-26 to 2026-11-20 | -7.7% | -0.97 | -11.5% | $60 |
| XLK | 2026-05-26 to 2026-11-20 | -19.8% | -1.12 | -26.2% | $60 |

The desk book lost money and lost to SPY. It lost less than XLK and the momentum book in this one down window. That is not evidence of an edge.

## Not done

- Scheduled retraining, a promotion gate, and rollback of a model artifact.
- Point-in-time fundamentals and a historical membership list.
- Confidence intervals, performance by regime, and liquidity caps beyond the
  volume feature.
- GitHub Actions, secret handling, and any broker or paper-trading connection.
- Automatic real-money orders. Those are out of scope on purpose.

## Tests

`python3 -m pytest tests/ -q` on this branch: 45 passed, 0 failed, 0 skipped.
Synthetic tests do not show that the book makes money.
