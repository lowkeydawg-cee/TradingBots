"""Builds the application's parts from Settings in one place, so the API, workers and scripts agree.

Order code (executors) is only constructed in paper mode; in research mode `executor` is None.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from app.domain.enums import TradingMode
from app.execution.base import Executor
from app.market_data.base import CsvProvider, MarketDataProvider
from app.market_data.candle_service import CandleService
from app.notify import Notifier
from app.risk.limits import Instrument, RiskLimits, load_instrument, load_limits
from app.risk.news_blackout import NewsBlackout
from app.risk.risk_engine import RiskEngine
from app.settings import ROOT, Settings, validate_startup
from app.storage.database import create_all, get_engine, session_factory
from app.strategy.signal_engine import SignalEngine


@dataclass
class Container:
    settings: Settings
    sessions: sessionmaker[Session]
    limits: RiskLimits
    instrument: Instrument
    blackout: NewsBlackout
    provider: MarketDataProvider
    candles: CandleService
    signals: SignalEngine
    risk: RiskEngine
    executor: Executor | None
    notifier: Notifier


def build_provider(s: Settings, instrument: Instrument) -> MarketDataProvider:
    if s.market_data_source == "csv":
        return CsvProvider(s.market_data_csv, instrument.assumed_spread_usd, s.granularity)
    if s.market_data_source == "oanda":
        from app.market_data.oanda_adapter import OandaPracticeData

        return OandaPracticeData(s.oanda_practice_api_url, s.oanda_demo_token.get_secret_value(),
                                 s.oanda_demo_account_id)
    from app.market_data.yahoo_adapter import YahooGold

    return YahooGold(instrument.yahoo_symbol, instrument.assumed_spread_usd)


def build_executor(s: Settings, sessions: sessionmaker[Session]) -> Executor | None:
    if s.mode is not TradingMode.PAPER:
        return None
    if s.executor == "oanda_practice":
        from app.execution.oanda_practice_executor import OandaPracticeExecutor

        return OandaPracticeExecutor(s, sessions)
    from app.execution.paper_executor import PaperExecutor

    return PaperExecutor(s, sessions)


def build(settings: Settings, provider: MarketDataProvider | None = None, create_tables: bool = False) -> Container:
    s = validate_startup(settings)
    engine = get_engine(s.database_url)
    if create_tables:
        create_all(engine)
    sessions = session_factory(engine)
    limits, instrument = load_limits(s.risk_config), load_instrument(s.instruments_config)
    blackout = NewsBlackout.from_files(s.news_blackouts_config, ROOT / "data" / "raw" / "calendar.csv")
    provider = provider or build_provider(s, instrument)
    return Container(s, sessions, limits, instrument, blackout, provider, CandleService(provider, sessions),
                     SignalEngine(limits, blackout), RiskEngine(limits, instrument, blackout),
                     build_executor(s, sessions), Notifier(s))
