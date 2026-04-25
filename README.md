# bee5

`bee5` is a standalone ETH/USDT 1H trading bot and dashboard based on the bee5 Contabo brief and the bee4 dashboard style.

The bot switches between three regimes:

- `TREND` -> Trend Pullback around EMA50 with RSI confirmation
- `RANGE` -> Bollinger Band mean reversion with RSI extremes
- `BREAKOUT` -> Donchian breakout after Bollinger compression and volume spike

## Core rules

- Instrument: `ETHUSDT`
- Timeframe: `1h`
- Data: Binance public OHLCV, spot by default
- Indicators: EMA50, EMA200, ADX14, ATR14, RSI14, Bollinger Bands 20/2, Volume SMA20, Donchian 24/48
- Risk: default `0.75%` per trade, max daily loss `3%`, max weekly loss `6%`, max drawdown `15%`
- Safety: strategy pause after 4 consecutive losses, strategy disable after 6 consecutive losses
- WFO: 90 day train, 30 day test, rolling 30 days

## Run locally

```bash
python bee5_dashboard.py --host 0.0.0.0 --port 8065
```

```bash
python bee5_main.py --mode backtest --update-data
```

```bash
python bee5_main.py --mode wfo --update-data
```

## Docker

The compose file is prepared for Contabo path `/home/darek/apps/infra/bee5` and exposes a separate local dashboard on port `8065`.

```bash
docker compose up -d --build
```

Dashboard:

```text
http://SERVER_IP:8065
```

When used behind a reverse proxy, point the proxy at `127.0.0.1:8065`.
