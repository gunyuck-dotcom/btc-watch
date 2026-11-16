# BTC divergence watch (cloud)

Runs every hour on GitHub Actions — no PC needed.
- New RSI divergence on BTCUSDT 4H / 1D / 1W → push to the ntfy app (entry, SL, 2R target, size)
- First run of every week → chart + structure analysis (channel, retest, Long/Short plans)
- Every signal is tracked as a paper trade; 90-day study report at the end

Setup: add repository secret `NTFY_TOPIC` (Settings → Secrets and variables → Actions).
Test: Actions → BTC divergence watch → Run workflow (also sends the weekly analysis immediately).
Educational analysis only — not financial advice. Nothing here places orders.
