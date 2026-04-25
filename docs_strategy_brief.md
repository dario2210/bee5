# bee5 Strategy Brief

Source: `/home/darek/apps/infra/bee5/eth_algo_strategy_brief.pdf` on Contabo.

## Objective

Build an ETH/USDT 1H bot that dynamically selects one of three strategies:

- `TREND`: Trend + Pullback
- `RANGE`: Mean Reversion
- `BREAKOUT`: Breakout

Priorities:

- stability
- drawdown control
- walk-forward optimization
- no overfitting

## Data

- Instrument: `ETH/USDT`
- Timeframe: `1H`
- Data: OHLCV
- History: minimum 2-3 years

## Indicators

- EMA 50, EMA 200
- ADX 14
- ATR 14
- RSI 14
- Bollinger Bands 20,2
- Volume SMA 20
- Donchian Channel 24/48

## Regimes

`TREND`:

- ADX > 25
- EMA50 > EMA200
- price > EMA200

`RANGE`:

- ADX < 20
- flat EMA50
- low BB width

`BREAKOUT`:

- prior compression
- Donchian breakout
- volume spike

## Strategy Rules

Trend:

- entry: pullback to EMA50, RSI 40-55, bounce
- stop: below swing low minus 0.5 ATR
- target: 1R / 2R plus ATR trailing

Range:

- entry: lower BB and RSI < 30 for long, upper BB and RSI > 70 for short
- target: middle BB / opposite band
- stop: about 1.2 ATR

Breakout:

- entry: Donchian breakout and volume spike
- target: 1.5R / 3R plus trailing
- stop: 1 ATR from breakout level

## Risk Management

- Risk: 0.5-1% per trade
- Max DD: 10-15%
- Max daily loss: 3%
- Max weekly loss: 6%
- Pause after 4 losses for 24h
- Disable strategy after 6 losses

## WFO

- Train: 3 months
- Test: 1 month
- Rolling: 1 month
- Requirements: PF > 1.3, DD < 20%, minimum 30 trades

## Metrics and Logs

- Profit Factor
- Max Drawdown
- Sharpe / Sortino
- Stability score
- Equity smoothness
- entry, exit, SL, TP
- regime, strategy
- ATR, RSI, ADX
- PnL, R-multiple
