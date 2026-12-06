# Backtesting

```bash
python scripts/run_backtest.py --granularity D            # strategy only, fast
python scripts/run_backtest.py --granularity D --pipeline # every agent, slower
```

How it avoids flattering results:

- Decisions use closed candles only; entry is at the **next candle's open**.
- If a candle touches both the stop and the target, the **stop** is assumed first.
- Gaps through a stop fill at the gap price, not the stop.
- Costs: spread $0.35 and slippage $0.10 per ounce by default; the report repeats the test at **double costs**.
- Position size comes from the same fixed-dollar risk as live trading.
- `anti_leakage.assert_no_lookahead` re-runs the decisions on shorter histories and fails if any past decision changes.
- Walk-forward: parameters are chosen on one window and scored only on the next, unseen window.

The verdict rule is fixed in advance: at least 30 trades, profit after costs, and profit in both halves of the period
(`PASSES`); otherwise `MIXED`, `LOSES` or `NOT ENOUGH TRADES`. It describes the past only.
