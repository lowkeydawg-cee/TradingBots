from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.domain.enums import Decision, Granularity
from app.domain.errors import OrderRejectedError
from app.domain.schemas import Candle, Quote, TradeProposal
from app.risk.limits import load_instrument, load_limits
from app.risk.news_blackout import NewsBlackout
from app.risk.position_sizing import size_units
from app.settings import ROOT

L = load_limits(ROOT / "config" / "risk.yaml")
I = load_instrument(ROOT / "config" / "instruments.yaml")  # noqa: E741


def test_size_rounds_down_and_never_exceeds_risk() -> None:
    u = size_units(2000, 1985, 50, L, I, spread=0.35)
    assert u == round(u, 2) and u * (15 + 0.35) <= 50 and u == 3.25


def test_wide_stop_gets_a_fractional_size_with_the_same_risk() -> None:
    u = size_units(3783, 3783 - 235.5, 50, L, I, spread=0.35)      # December 2026: 2 ATR is about $235
    assert u == 0.21 and u * (235.5 + 0.35) <= 50


def test_size_rejects_a_stop_too_wide_even_for_the_smallest_size() -> None:
    with pytest.raises(OrderRejectedError, match="stop too wide"):
        size_units(4000, 0.5, 20, L, I)                              # 0.01 oz would still risk $40


@pytest.mark.parametrize("entry,stop,risk", [(float("nan"), 1990, 50), (2000, 2000, 50), (2000, 1990, 0),
                                             (2000, 1990, -5), (-1, 1990, 50)])
def test_size_rejects_invalid_inputs(entry: float, stop: float, risk: float) -> None:
    with pytest.raises(OrderRejectedError):
        size_units(entry, stop, risk, L, I)


def test_size_is_capped_by_max_units() -> None:
    assert size_units(2000, 1999.9, 10_000, L, I) <= L.max_units


def test_quote_and_candle_validation() -> None:
    t = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError):
        Quote(time=t, bid=2001, ask=2000)
    with pytest.raises(ValueError):
        Candle(time=t, open=2000, high=1990, low=1980, close=1985)
    assert Quote(time=t, bid=1999.8, ask=2000.2).spread == pytest.approx(0.4)


def test_proposal_requires_aware_times_and_correct_geometry() -> None:
    kw = dict(proposal_id="D-20260101-abc", granularity=Granularity.D, strategy="t")
    with pytest.raises(ValueError):
        TradeProposal(decision=Decision.NO_TRADE, data_time=datetime(2026, 1, 1), **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TradeProposal(decision=Decision.SELL, entry=2000, stop_loss=1990, take_profit=1980,
                      data_time=datetime(2026, 1, 1, tzinfo=UTC), **kw)  # type: ignore[arg-type]
    p = TradeProposal(decision=Decision.SELL, entry=2000, stop_loss=2010, take_profit=1980,
                      data_time=datetime(2026, 1, 1, tzinfo=UTC), **kw)  # type: ignore[arg-type]
    assert p.reward_risk == pytest.approx(2.0)


def test_proposals_are_immutable_and_strict() -> None:
    p = TradeProposal(proposal_id="D-20260101-abc", granularity=Granularity.D, decision=Decision.NO_TRADE,
                      strategy="t", data_time=datetime(2026, 1, 1, tzinfo=UTC))
    with pytest.raises(ValueError):
        p.score = 1.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        TradeProposal.model_validate({**p.model_dump(), "leverage": 10})


def test_granularity_default_is_daily(make_settings) -> None:  # type: ignore[no-untyped-def]
    assert make_settings().granularity is Granularity.D


def test_recurring_blackouts_from_config() -> None:
    bo = NewsBlackout.from_files(ROOT / "config" / "news_blackouts.yaml")
    nfp = datetime(2026, 3, 6, 13, 35, tzinfo=UTC)        # first Friday of March 2026, 08:35 New York
    assert bo.active(nfp) is not None and "NFP" in bo.active(nfp).name.upper()  # type: ignore[union-attr]
    assert bo.active(datetime(2026, 3, 10, 14, 0, tzinfo=UTC)) is None
    assert bo.upcoming(datetime(2026, 3, 5, 0, 0, tzinfo=UTC), 48)


def test_calendar_csv_events(tmp_path) -> None:  # type: ignore[no-untyped-def]
    csv = tmp_path / "cal.csv"
    csv.write_text("time_utc,title,minutes_before,minutes_after\n2026-03-18T18:00:00Z,FOMC,30,60\n")
    bo = NewsBlackout.from_files(ROOT / "config" / "news_blackouts.yaml", csv)
    t = datetime(2026, 3, 18, 18, 0, tzinfo=UTC)
    assert bo.active(t) is not None
    assert bo.active(t + timedelta(hours=2)) is None
