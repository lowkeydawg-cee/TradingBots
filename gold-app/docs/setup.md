# Setup

## Ubuntu laptop, no Docker

On Saint's laptop `bash pairs-bot/linux/setup.sh` does all of this and runs the app as two services (see
operations.md). By hand:

```bash
cd gold-app
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# edit .env: DATABASE_URL=sqlite:///./data/gold.db  (no Postgres needed)
make check
```

## With PostgreSQL

Docker: `docker compose up -d --build`. Without Docker, install PostgreSQL 16, create user and database `gold`, set
`DATABASE_URL=postgresql+psycopg://gold:<password>@localhost:5432/gold`, then `alembic upgrade head`.

## Paper trading

In `.env`: `TRADING_MODE=paper`, `DEMO_TRADING=true`, `TRADING_ENABLED=true`. The default executor simulates fills
inside the app at the bid/ask. To use an OANDA practice account instead (where OANDA is available), set
`EXECUTOR=oanda_practice`, `OANDA_DEMO_TOKEN` and `OANDA_DEMO_ACCOUNT_ID`.

## Data sources

- `yahoo` (default): free COMEX gold futures (GC=F), delayed. Futures sit a few dollars away from spot, and the
  spread is an assumption (`config/instruments.yaml`), so quotes are marked as assumed and checked conservatively.
- `oanda`: OANDA practice pricing with a real bid/ask.
- `stooq` spot gold (daily only), used by the dashboard's past-prices test when "Spot gold" is picked.
- `csv`: a file with `time,open,high,low,close[,volume]` (UTC). `scripts/seed_demo_data.py` writes a made-up one.
