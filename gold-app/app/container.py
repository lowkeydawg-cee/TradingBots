"""Builds the application's parts from Settings in one place, so the API, workers and scripts agree.

Order code (executors) is only constructed in paper mode; in research mode `executor` is None.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
    references: list[Any] = field(default_factory=list)      # reference price sources: verification only

    @property
    def secondary_name(self) -> str | None:
        sec = self.candles.secondary
        return sec.name if sec is not None else None


def build_provider(s: Settings, instrument: Instrument) -> MarketDataProvider:
    if s.market_data_source == "csv":
        return CsvProvider(s.market_data_csv, instrument.assumed_spread_usd, s.granularity)
    if s.market_data_source == "twelvedata":
        from app.market_data.twelvedata_adapter import TwelveDataGold

        return TwelveDataGold(s.twelvedata_api_key.get_secret_value(), instrument.assumed_spread_usd)
    if s.market_data_source == "deriv":
        from app.market_data.deriv_adapter import DerivGold

        return DerivGold(s.deriv_app_id)
    if s.market_data_source == "oanda":
        from app.market_data.oanda_adapter import OandaPracticeData

        return OandaPracticeData(s.oanda_practice_api_url, s.oanda_demo_token.get_secret_value(),
                                 s.oanda_demo_account_id)
    from app.market_data.yahoo_adapter import YahooGold

    return YahooGold(instrument.yahoo_symbol, instrument.assumed_spread_usd)


def build_secondary(s: Settings, instrument: Instrument) -> MarketDataProvider | None:
    """The optional cross-check source. The strategies never see it; only the data-quality service does."""
    if s.secondary_market_data_source == "twelvedata":
        from app.market_data.twelvedata_adapter import TwelveDataGold

        return TwelveDataGold(s.twelvedata_api_key.get_secret_value(), instrument.assumed_spread_usd)
    if s.secondary_market_data_source == "stooq":
        from app.market_data.stooq_adapter import StooqSpotGold

        return StooqSpotGold(instrument.assumed_spread_usd)
    if s.secondary_market_data_source == "csv":
        return CsvProvider(s.secondary_market_data_csv, instrument.assumed_spread_usd, s.granularity)
    return None


def build_executor(s: Settings, sessions: sessionmaker[Session]) -> Executor | None:
    if s.mode is not TradingMode.PAPER:
        return None
    if s.executor == "oanda_practice":
        from app.execution.oanda_practice_executor import OandaPracticeExecutor

        return OandaPracticeExecutor(s, sessions)
    from app.execution.paper_executor import PaperExecutor

    return PaperExecutor(s, sessions)


def build_references(s: Settings) -> list[Any]:
    from app.context.sources import build_references as _refs
    return _refs(s)


def build(settings: Settings, provider: MarketDataProvider | None = None, create_tables: bool = False,
          secondary: MarketDataProvider | None = None) -> Container:
    s = validate_startup(settings)
    engine = get_engine(s.database_url)
    if create_tables:
        create_all(engine)
    sessions = session_factory(engine)
    limits, instrument = load_limits(s.risk_config), load_instrument(s.instruments_config)
    blackout = NewsBlackout.from_files(s.news_blackouts_config, ROOT / "data" / "raw" / "calendar.csv")
    provider = provider or build_provider(s, instrument)
    secondary = secondary or build_secondary(s, instrument)
    return Container(s, sessions, limits, instrument, blackout, provider, CandleService(provider, sessions, secondary),
                     SignalEngine(limits, blackout), RiskEngine(limits, instrument, blackout),
                     build_executor(s, sessions), Notifier(s), build_references(s))
