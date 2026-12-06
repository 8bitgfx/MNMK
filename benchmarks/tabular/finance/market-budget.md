# Does bounded adaptation improve financial forecasts?

On eight instruments, a constant probability equal to the training-period up frequency beat budgeted RMA on **all eight directional forecasts**. Large price moves were more predictable. On six non-FX instruments the frozen tree beat both simple large-move baselines and the budgeted adapter. The clearest incremental gain from adaptation occurred on EUR/USD, where the rolling event rate still scored better.

![Instrument-level improvements over frozen, with 95% paired moving-block intervals](../../../assets/benchmarks/market_budget_transfer.png)

## What was predicted?

At each observed close or FX fixing we predicted whether the price would rise over the next five bars and whether the absolute five-bar log return would exceed the settled training median for that instrument. Each task had its own frozen LightGBM, default RMA and independent ln 2 budget. Each used only trailing returns and volatility. Predictions used the latest completed bar. The adapter updated every five observations from completely matured batches, with up to ten outstanding tickets. The first 60% determined the chronological split with five rows purged before test. There were 21,098 instrument-times and 42,196 scored binary forecasts.

## Who won?

Equal-weight averages over two instruments in each class. Lower mean log loss is better. The rolling comparator uses the last 100 released labels. The additional simple challenger uses the training up frequency for direction. For large moves, it scales the empirical distribution of historical moves by current trailing 20-bar volatility.

| Class | Target | Frozen | Budgeted | Rolling | Simple challenger |
| --- | --- | ---: | ---: | ---: | ---: |
| BTC, ETH | Direction | .6981 | .6982 | .7106 | **.6932** |
| SPY, TLT | Direction | .6882 | .6885 | .6986 | **.6831** |
| AAPL, JPM | Direction | .6894 | .6897 | .7065 | **.6807** |
| EUR/USD, USD/JPY | Direction | .7008 | .7004 | .7019 | **.6925** |
| BTC, ETH | Large move | **.6646** | .6648 | .6933 | .6869 |
| SPY, TLT | Large move | **.6623** | .6626 | .6888 | .6752 |
| AAPL, JPM | Large move | **.6800** | .6803 | .7019 | .6927 |
| EUR/USD, USD/JPY | Large move | .6595 | .6521 | **.6493** | .6497 |

The table excludes the fixed 50% reference (0.69315 for every stream). Raw RMA, both references, thresholds, individual dates and all point estimates appear in the [full results](market_budget_results.json).

**What explains the apparent FX win?** On EUR/USD large moves, frozen scored 0.66388, raw RMA 0.64630, and budgeted RMA 0.64952. The latter improved on frozen by 0.01436 nats per forecast, a 2.16% reduction (paired 95% interval for the absolute gain [0.00593, 0.02386]). The rolling rate scored 0.64147. On USD/JPY large moves, budgeted RMA improved on frozen by just 0.00033 and the interval crossed zero. The simple volatility challenger scored 0.64684 versus budgeted RMA's 0.65474.

**Did the safety contract matter?** The largest observed cumulative excess on any prefix of any of the 16 streams was 0.693147162 nats versus a limit of ln 2 (0.693147181). The limit applies separately to each stream. On AAPL large moves, raw RMA scored 0.6976 versus frozen at 0.6859. The ledger cut that degradation to approximately 0.00035 nats per forecast. A protected forecast can still lose to a simpler baseline.

**What would change the conclusion?** Before claiming an FX risk advantage, use new currency pairs and a prospective time window, and require a win against both rolling frequency and volatility-scaled historical moves. The recipe and primary comparisons were committed locally before scoring. The simple challengers are sensitivity checks. Intervals use 4,000 paired circular block-bootstrap draws of length 50 and are descriptive across 16 related tasks, with no multiplicity correction. These are historical probability scores, with no positions, execution, spreads or P&L.

## Data and reproduction

Stock and ETF inputs are the repository's Yahoo adjusted closes. Crypto inputs are Binance hourly BTC/USDT and ETH/USDT. FX inputs are Federal Reserve noon spot rates in their reported quotation directions. We score the price sequence at observation time, assuming the trader could see a corresponding price then. FRED publishes on a different schedule. The FX replay does not simulate trading on FRED updates. US and FX test forecasts begin around January 2019, crypto in May 2026. Prices end November 20, 2026. The two liquid examples per class and unequal calendar histories limit cross-class comparisons. [EUR/USD source](https://fred.stlouisfed.org/series/DEXUSEU) · [USD/JPY source](https://fred.stlouisfed.org/series/DEXJPUS).

From the repository root run:

```sh
python -m pip install -e ".[dev]" matplotlib
python benchmarks/tabular/finance/run_market_budget.py
python benchmarks/tabular/finance/plot_market_budget.py
```

Use `--cache` to point at an existing trusted repository data cache. Per-series input hashes in the results identify vendor changes or adjusted-price revisions. The original primary scores reproduced exactly on rerun. [Protocol](market-budget-protocol.md).
