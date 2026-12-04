"""Gold desk: today's gold advice with its score and reasons, the chart, the track record, news and big events.

Opens from the dashboard's sidebar (streamlit run app.py). Reads gold.db, written by gold_watch.py. The only
thing it writes is a "resume" request for a timeframe paused after 4 losses in a row.
"""

from __future__ import annotations

import hmac
import json
import os
import sqlite3
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import gold as g
import mt5_gold

st.set_page_config(page_title="Gold desk", page_icon="🥇", layout="wide")

_password = os.environ.get("DASHBOARD_PASSWORD", "")
if _password and not st.session_state.get("authed"):
    st.title("Gold desk")
    entered = st.text_input("Password", type="password")
    if entered and hmac.compare_digest(entered.encode(), _password.encode()):
        st.session_state["authed"] = True
        st.rerun()
    elif entered:
        st.error("Wrong password")
    st.stop()

HERE = Path(__file__).resolve().parents[1]
DB = os.environ.get("GOLD_DB_PATH") or str(HERE / "gold.db")

st.markdown("""
<style>
:root { --sage:#eef3ea; --leaf:#3f5f3a; --leaf-ink:#22341f; --mint:#cfe6c3; --card:#ffffff; --muted:#6a7a66;
        --buy:#1f7a46; --sell:#b23a2e; --wait:#8a7a3a; }
@media (prefers-color-scheme: dark) { :root { --sage:#121a12; --card:#1a241a; --leaf-ink:#e3eedf; --muted:#9db098;
        --mint:#2c4428; } }
.gd-head { background: var(--leaf); color: #f2f7ef; border-radius: 16px; padding: 18px 22px; margin-bottom: 14px; }
.gd-head h1 { color: #f2f7ef; margin: 0; font-size: 1.6rem; }
.gd-head p { margin: 4px 0 0; color: #d4e3cd; font-size: .9rem; }
.gd-card { background: var(--card); border: 1px solid rgba(63,95,58,.18); border-radius: 14px; padding: 14px 16px;
           height: 100%; }
.gd-k { font-size: .72rem; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
.gd-v { font-size: 1.7rem; font-weight: 600; color: var(--leaf-ink); font-variant-numeric: tabular-nums; }
.gd-s { font-size: .85rem; color: var(--muted); }
.gd-pill { display: inline-block; padding: 3px 12px; border-radius: 99px; color: #fff; font-weight: 600; font-size: .95rem; }
.gd-buy { background: var(--buy); } .gd-sell { background: var(--sell); } .gd-wait { background: var(--wait); }
.gd-bar { height: 8px; border-radius: 4px; background: var(--mint); overflow: hidden; margin-top: 6px; }
.gd-bar i { display: block; height: 100%; background: var(--leaf); }
</style>
""", unsafe_allow_html=True)


def rows(sql: str, params: tuple = ()) -> pd.DataFrame:
    if not Path(DB).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(f"file:{Path(DB).as_posix()}?mode=ro", uri=True)
    try:
        return pd.read_sql(sql, conn, params=params)
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


beat = rows("SELECT ts, source FROM gold_heartbeat WHERE id = 1")
source = beat["source"].iat[0] if not beat.empty else "none"
SOURCE_NAME = {"oanda": "spot gold XAU/USD (OANDA)", "yahoo": "gold futures GC=F (Yahoo, free, advice only)", "alpaca": "GLD gold fund (Alpaca, US hours)",
               "mt5": "XAUUSD from your MetaTrader 5 demo account",
               "sim": "SIMULATED prices", "none": "no prices yet"}
updated = f"updated {time.strftime('%d %b %H:%M', time.localtime(beat['ts'].iat[0]))}" if not beat.empty else "not started"
st.markdown(f'<div class="gd-head"><h1>Gold desk</h1><p>{SOURCE_NAME.get(source, source)} · {updated} · '
            'demo money only, not financial advice</p></div>', unsafe_allow_html=True)

if beat.empty:
    st.info("The gold desk hasn't run yet. Start it with `python gold_watch.py` (start-trading.bat does this), "
            "or try it offline with `python gold_watch.py --source sim --once`.")
    st.stop()
market_open, session = mt5_gold.gold_session()
if time.time() - beat["ts"].iat[0] > 15 * 60:
    st.warning("NOT LIVE: the gold desk hasn't checked prices for over 15 minutes. Is gold_watch.py running, "
               "and is the computer awake?")
if source == "sim":
    st.warning("These are SIMULATED prices, for trying the page out. Set GOLD_SOURCE=mt5 (MetaTrader 5) or OANDA_TOKEN "
               "in .env for real gold.")
nxt = rows("SELECT ts, title FROM gold_events WHERE impact = 'High' AND ts >= ? ORDER BY ts LIMIT 1", (time.time(),))
if not nxt.empty:
    mins = int((nxt["ts"].iat[0] - time.time()) // 60)
    when = f"in {mins} min" if mins < 120 else f"in {mins // 60} h" if mins < 48 * 60 else f"in {mins // 1440} days"
    (st.warning if mins < 120 else st.caption)(f"Next big US announcement: **{nxt['title'].iat[0]}** {when}. "
                                               "The bot stands aside around it.")

tf = st.radio("Timeframe", list(g.TIMEFRAMES), index=2, horizontal=True,
              help="Shorter timeframes trade more often, so costs take a bigger share of each target.")

adv = rows("SELECT * FROM gold_advice WHERE tf = ? ORDER BY ts DESC LIMIT 1", (tf,))
bars = rows("SELECT ts, open, high, low, close, volume FROM gold_bars WHERE tf = ? AND source = ? ORDER BY ts",
            (tf, source))
state = rows("SELECT paused, streak, note FROM gold_state WHERE tf = ?", (tf,))
paused = bool(state["paused"].iat[0]) if not state.empty else False
streak = int(state["streak"].iat[0]) if not state.empty and pd.notna(state["streak"].iat[0]) else 0

if adv.empty or bars.empty:
    st.info(f"No {tf} advice yet. It appears after the next {tf} candle closes.")
    st.stop()

a = adv.iloc[0]
reasons = json.loads(a["reasons"] or "[]")
last, first24 = bars["close"].iat[-1], None
day_ago = bars[bars["ts"] <= bars["ts"].iat[-1] - 86400]
change = (last / day_ago["close"].iat[-1] - 1) if not day_ago.empty else None
action = a["action"]
pill = {"BUY": "gd-buy", "SELL": "gd-sell"}.get(action, "gd-wait")
conf = "high confidence" if action != "WAIT" and a["score"] >= g.HIGH_SCORE else ("moderate" if action != "WAIT" else "no trade now")

c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="gd-card"><div class="gd-k">Gold now</div><div class="gd-v">{last:,.2f}</div>'
            f'<div class="gd-s">{"" if change is None else f"{change:+.2%} in 24 hours"}</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="gd-card"><div class="gd-k">Advice ({tf})</div><div style="margin:6px 0">'
            f'<span class="gd-pill {pill}">{action}</span></div><div class="gd-s">{conf}</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="gd-card"><div class="gd-k">Score</div><div class="gd-v">{int(a["score"])}<span class="gd-s"> / 100</span></div>'
            f'<div class="gd-bar"><i style="width:{int(a["score"])}%"></i></div>'
            f'<div class="gd-s">BUY or SELL needs {g.MIN_SCORE}+, alerts at {g.HIGH_SCORE}+</div></div>', unsafe_allow_html=True)
status = (f"Paused: {state['note'].iat[0]}" if paused else
          f"{streak} loss{'es' if streak != 1 else ''} in a row (pauses at {g.LOSS_STREAK})")
c4.markdown(f'<div class="gd-card"><div class="gd-k">Loss streak</div><div class="gd-v">{"⏸" if paused else streak}</div>'
            f'<div class="gd-s">{status}</div></div>', unsafe_allow_html=True)

# Market now ---------------------------------------------------------------------------------------
mkt = g.market_read(bars.assign(time=pd.to_datetime(bars["ts"], unit="s", utc=True)).set_index("time"), g.TIMEFRAMES[tf])
acct = rows("SELECT * FROM gold_account WHERE id = 1")
if not acct.empty and pd.notna(acct["spread"].iat[0]):
    spread = float(acct["spread"].iat[0])
    spread_note = f"live from {acct['company'].iat[0] or 'the broker'}"
else:
    spread = 2 * g.SPREAD_BPS.get(source, 2.0) / 1e4 * last
    spread_note = "estimate"
st.markdown("#### Market now")
m1, m2, m3, m4 = st.columns(4)
m1.markdown(f'<div class="gd-card"><div class="gd-k">Buyers vs sellers</div><div class="gd-v">{mkt["pressure"]:.0%}'
            f'<span class="gd-s"> buyers</span></div><div class="gd-bar"><i style="width:{mkt["pressure"]:.0%}"></i></div>'
            f'<div class="gd-s">{mkt["pressure_words"]} (last 20 {tf} candles)</div></div>', unsafe_allow_html=True)
m2.markdown(f'<div class="gd-card"><div class="gd-k">Momentum</div><div class="gd-v">{mkt["rsi"]:.0f}'
            f'<span class="gd-s"> RSI</span></div><div class="gd-s">{mkt["momentum"]}</div></div>', unsafe_allow_html=True)
m3.markdown(f'<div class="gd-card"><div class="gd-k">Volatility</div><div class="gd-v">${mkt["day_range"]:,.0f}'
            f'<span class="gd-s"> a day</span></div><div class="gd-s">{mkt["volatility"]}; gold moves about this much '
            f'in a normal day</div></div>', unsafe_allow_html=True)
m4.markdown(f'<div class="gd-card"><div class="gd-k">Session</div><div class="gd-v" style="font-size:1.2rem">'
            f'{"Open" if market_open else "Closed"}</div><div class="gd-s">{session}</div></div>', unsafe_allow_html=True)
risk_now = g.STOP_ATR * float(g.indicators(bars.set_index("ts")).iloc[-1]["atr"])
st.markdown(f"**Key levels ({tf}):** resistance **{mkt['resistance']:,.2f}**, support **{mkt['support']:,.2f}**; "
            f"last 24 hours high **{mkt['day_high']:,.2f}**, low **{mkt['day_low']:,.2f}**.  \n"
            f"**Cost per trade:** spread {spread:,.2f} ({spread_note}), which is {spread / risk_now:.0%} of a "
            f"{tf} stop distance. On short timeframes that share is bigger, so the bot needs stronger setups there.")

if action != "WAIT":
    risk, reward = abs(a["entry"] - a["stop"]), abs(a["target"] - a["entry"])
    st.markdown(f"**Plan:** {action.lower()} near **{a['entry']:,.2f}**, stop **{a['stop']:,.2f}**, target "
                f"**{a['target']:,.2f}** (reward {reward / risk:.1f}× the risk). Demo size risks ${g.RISK_USD:,.0f}.")
st.markdown("**Why:**\n" + "\n".join(f"- {r}" for r in reasons))
if paused and st.button(f"Resume {tf} now"):
    conn = g.connect(DB)
    g.request_resume(conn, tf)
    conn.commit()
    conn.close()
    st.success(f"{tf} resumes on the next pass of the gold desk.")

# Demo trading account ---------------------------------------------------------------------------
st.markdown("#### Demo trading account")
trades = rows("SELECT * FROM gold_trades ORDER BY opened_ts DESC")
opened = trades[trades["status"] == "open"] if not trades.empty else trades
if acct.empty:
    st.caption("Not connected. To place demo trades on Linux: open a free OANDA practice account, put its token in "
               "OANDA_TOKEN and set GOLD_SOURCE=oanda-demo in .env, then restart the bots. On Windows you can use a "
               "MetaTrader 5 demo account instead (GOLD_SOURCE=mt5). Real-money accounts are always refused.")
else:
    ac = acct.iloc[0]
    cur = ac["currency"] or "USD"
    opened = trades[trades["status"] == "open"] if not trades.empty else trades
    done = trades[trades["status"] == "closed"] if not trades.empty else trades
    _ro = sqlite3.connect(f"file:{Path(DB).as_posix()}?mode=ro", uri=True)
    today = mt5_gold.today_profit(_ro)
    _ro.close()
    if not int(ac["demo"]):
        st.error("This account is NOT a demo account, so the bot is not trading. Use a demo (practice) account.")
    if time.time() - float(ac["ts"]) > 15 * 60:
        st.warning("These account numbers are over 15 minutes old: is gold_watch.py running (and MetaTrader open, if you use it)?")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Balance", f"{ac['balance']:,.2f} {cur}")
    a2.metric("Equity", f"{ac['equity']:,.2f} {cur}", f"{ac['profit']:+,.2f} open")
    a3.metric("Closed today", f"{today:+,.2f} {cur}")
    if done.empty:
        a4.metric("Closed trades", "0")
    else:
        a4.metric("Closed trades", f"{len(done)}",
                  f"{(done['profit'] > 0).mean():.0%} won, {done['profit'].sum():+,.2f} total")
    st.caption(f"Account {ac['login']} on {ac['server']} · {'demo' if int(ac['demo']) else 'REAL'} · {ac['note']} · "
               f"leverage 1:{int(ac['leverage'] or 0)} · {ac['symbol']} bid {ac['bid']:,.2f} ask {ac['ask']:,.2f}")
    if not opened.empty:
        st.markdown("**Open trades**")
        st.dataframe(opened[["tf", "side", "volume", "open_price", "sl", "tp", "profit", "score"]].round(2).rename(
            columns={"open_price": "opened at", "sl": "stop", "tp": "target", "profit": f"profit {cur}"}),
            hide_index=True, width="stretch")
    if not done.empty:
        show = done.head(30).copy()
        show["closed"] = (pd.to_datetime(show["closed_ts"], unit="s", utc=True)
                          .dt.tz_convert("Africa/Kigali").dt.strftime("%d %b %H:%M"))
        st.markdown("**Closed trades**")
        st.dataframe(show[["closed", "tf", "side", "volume", "open_price", "close_price", "profit", "score"]].round(2).rename(
            columns={"closed": "closed (Kigali)", "open_price": "opened at", "close_price": "closed at",
                     "profit": f"profit {cur}"}), hide_index=True, width="stretch")

# Bot controls ------------------------------------------------------------------------------------
def _write_conn():
    conn = g.connect(DB)
    mt5_gold.ensure_schema(conn)
    return conn


_c = _write_conn()
cfg = mt5_gold.load_settings(_c, mt5_gold.trade_settings())
_c.close()
st.markdown("#### Bot controls")
running = bool(cfg["trade"])
b1, b2 = st.columns([1, 3])
with b1:
    if st.button("Stop trading" if running else "Start trading", type="primary" if not running else "secondary",
                 key="startstop", width="stretch"):
        _c = _write_conn()
        mt5_gold.save_settings(_c, trade=not running)
        _c.commit()
        _c.close()
        st.rerun()
with b2:
    mt5_live = (not acct.empty and int(acct["demo"].iat[0]) == 1 and time.time() - float(acct["ts"].iat[0]) < 15 * 60)
    state_txt = ("Stopped: advice only, no new trades" if not running else
                 "Running, placing demo trades" if mt5_live else
                 "On, but no demo account is connected, so no trades are placed: advice only")
    st.markdown(f"**Engine: {state_txt}.** "
                "Stopping never closes open trades; their stop and target stay with the broker.")
with st.form("gold_settings"):
    f1, f2, f3 = st.columns(3)
    risk = f1.number_input("Dollars lost if a trade hits its stop", min_value=1.0, max_value=1_000.0,
                           value=float(cfg["risk_usd"]), step=10.0,
                           help="The bot sizes every trade from this. $100 on a $10,000 demo account is 1%.")
    max_open = f2.number_input("Most trades open at once", min_value=1, max_value=5, value=int(cfg["max_open"]))
    cooldown = f3.number_input("Minutes to wait between new trades", min_value=0, max_value=1_440,
                               value=int(cfg["cooldown_min"]), step=5)
    daily = st.number_input("Stop for the day after losing this many dollars", min_value=1.0, max_value=5_000.0,
                            value=float(cfg["daily_loss_usd"]), step=50.0,
                            help="Counts trades closed today plus open ones. Resets at midnight UTC (2 AM Kigali).")
    f4, f5 = st.columns([2, 1])
    tfs = f4.multiselect("Timeframes it trades", list(g.TIMEFRAMES),
                         default=[t for t in cfg["timeframes"] if t in g.TIMEFRAMES],
                         help="5m and 15m are scalping: more trades, and costs take a bigger bite of each one.")
    min_score = f5.number_input("Lowest score it trades", min_value=g.MIN_SCORE, max_value=100,
                                value=int(cfg["min_score"]))
    if st.form_submit_button("Save settings"):
        _c = _write_conn()
        mt5_gold.save_settings(_c, risk_usd=risk, max_open=int(max_open), cooldown_min=int(cooldown),
                               timeframes=tuple(tfs), min_score=int(min_score), daily_loss_usd=daily)
        _c.commit()
        _c.close()
        st.success("Saved. The bot uses them from its next check, within a minute.")
st.caption("Stop and target are set by each trade's setup (1.5 and 2.5 times gold's recent swing), not one fixed "
           "distance, so they fit quiet and busy markets. The bot only ever trades a DEMO account.")
if not acct.empty and not opened.empty:
    sure = st.checkbox("I want to close every open demo trade now")
    if st.button("Close all demo trades", disabled=not sure, type="secondary"):
        _c = _write_conn()
        mt5_gold.request(_c, "close_all")
        _c.commit()
        _c.close()
        st.success("Asked the bot to close them. It does it on its next check, within a minute.")

# Chart --------------------------------------------------------------------------------------------
view = g.indicators(bars.assign(time=pd.to_datetime(bars["ts"], unit="s", utc=True)).set_index("time")).tail(150)
fig = go.Figure(go.Candlestick(x=view.index, open=view["open"], high=view["high"], low=view["low"], close=view["close"],
                               name="gold", increasing_line_color="#1f7a46", decreasing_line_color="#b23a2e"))
for col, color in (("ema20", "#8fbf7f"), ("ema50", "#4f7f45"), ("ema200", "#a08a3a")):
    fig.add_trace(go.Scatter(x=view.index, y=view[col], name=col.replace("ema", "average "), line=dict(width=1.3, color=color)))
if action != "WAIT":
    for y, name, color in ((a["entry"], "entry", "#3f5f3a"), (a["stop"], "stop", "#b23a2e"), (a["target"], "target", "#1f7a46")):
        fig.add_hline(y=y, line_dash="dot", line_color=color, annotation_text=name, annotation_position="right")
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                  legend=dict(orientation="h", y=-0.12))
st.plotly_chart(fig, width="stretch")

# Track record, events, news ----------------------------------------------------------------------
t_track, t_tested, t_events, t_news, t_all = st.tabs(["Track record", "Tested on past gold", "Big events", "Gold news",
                                                     "All timeframes"])

with t_tested:
    val = rows("SELECT * FROM gold_validation ORDER BY tf")
    if val.empty:
        st.caption("Not tested yet. Run `python gold_validate.py` on the computer that runs the bots: it replays the advice "
                   "over past gold, after costs, and shows here whether higher scores really win more.")
    else:
        st.caption("The same advice, stop, target and 4-loss pause, replayed over past gold candles using only what was "
                   f"known at each moment, after costs, risking ${g.RISK_USD:,.0f} a trade. Past results don't promise "
                   "future ones.")
        out = []
        for _, v in val.iterrows():
            b = json.loads(v["bands"])
            band = lambda x: "-" if not x["trades"] else f"{x['trades']} · {x['win_rate']:.0%} won · ${x['usd']:+,.0f}"
            out.append({"timeframe": v["tf"], "verdict": v["verdict"], "trades": int(v["trades"]),
                        "won": f"{v['win_rate']:.0%}", "demo $": round(v["usd"]), "worst drop $": round(v["max_dd_usd"]),
                        "score 60-74": band(b["60-74"]), "score 75+": band(b["75+"]),
                        "days": round((v["end"] - v["start"]) / 86400), "prices": v["source"], "why": v["reason"]})
        out = pd.DataFrame(out)
        out["timeframe"] = pd.Categorical(out["timeframe"], list(g.TIMEFRAMES), ordered=True)
        st.dataframe(out.sort_values("timeframe"), hide_index=True, width="stretch")
        if (val["source"] == "sim").any():
            st.warning("Some rows were tested on SIMULATED prices, which prove nothing. Run it on real gold.")
        st.caption("PASSES: made money after costs in both halves of the period. PASSES*: same, but 75+ scores were no "
                   "better than 60-74. MIXED: lost in one half. LOSES: lost overall. TOO FEW: under 30 trades. Turn off "
                   "timeframes that don't pass in Bot controls.")

with t_track:
    conn = sqlite3.connect(f"file:{Path(DB).as_posix()}?mode=ro", uri=True)
    summary = g.track_summary(conn, tf)
    conn.close()
    if summary.empty:
        st.caption("No advice has finished yet. Each BUY or SELL is checked against what gold did next: right if the "
                   "target came first, wrong if the stop did.")
    else:
        st.caption("Every BUY or SELL, checked afterwards. R is the result measured in stop-distances; "
                   f"demo $ risks ${g.RISK_USD:,.0f} a trade, after costs.")
        st.dataframe(summary.assign(right=summary["right"] * 100), hide_index=True, width="stretch",
                     column_config={"right": st.column_config.NumberColumn("right", format="%.0f%%")})
    past = rows("SELECT ts, action, score, entry, stop, target, result, r, usd FROM gold_advice "
                "WHERE tf = ? AND action != 'WAIT' ORDER BY ts DESC LIMIT 20", (tf,))
    if not past.empty:
        past["ts"] = (pd.to_datetime(past["ts"], unit="s", utc=True).dt.tz_convert("Africa/Kigali")
                      .dt.strftime("%d %b %H:%M"))
        past = past.round(2).astype(object).where(past.notna(), "")
        st.dataframe(past.rename(columns={"ts": "when (Kigali)", "usd": "demo $", "r": "R"}), hide_index=True,
                     width="stretch")

with t_events:
    ev = rows("SELECT ts, title, impact, forecast, previous FROM gold_events WHERE ts >= ? ORDER BY ts LIMIT 30",
              (time.time() - 3600,))
    if ev.empty:
        st.caption("No calendar yet. The desk reads this week's US economic calendar every 30 minutes.")
    else:
        st.caption("US announcements that move gold. Around the High ones the bot says WAIT.")
        ev["ts"] = pd.to_datetime(ev["ts"], unit="s", utc=True).dt.tz_convert("Africa/Kigali").dt.strftime("%a %d %b %H:%M")
        st.dataframe(ev.rename(columns={"ts": "when (Kigali)"}), hide_index=True, width="stretch")

with t_news:
    nw = rows("SELECT ts, title, mood, link FROM gold_news ORDER BY ts DESC LIMIT 30")
    if nw.empty:
        st.caption("No headlines yet. The desk reads gold news every 15 minutes.")
    else:
        mood = g.news_mood(nw.to_dict("records"), time.time())
        st.caption(f"Headline mood for gold over the last 12 hours: {mood:+.2f} (from -1 to +1). A rough read of the "
                   "words in headlines, used only as a small part of the score on 1h and slower.")
        nw["ts"] = pd.to_datetime(nw["ts"], unit="s", utc=True).dt.tz_convert("Africa/Kigali").dt.strftime("%d %b %H:%M")
        st.dataframe(nw.rename(columns={"ts": "when (Kigali)"}), hide_index=True, width="stretch",
                     column_config={"link": st.column_config.LinkColumn("link", display_text="open")})

with t_all:
    allv = rows("SELECT a.tf, a.action, a.score, a.price, a.stop, a.target FROM gold_advice a JOIN "
                "(SELECT tf, MAX(ts) AS ts FROM gold_advice GROUP BY tf) m ON a.tf = m.tf AND a.ts = m.ts")
    if not allv.empty:
        allv["tf"] = pd.Categorical(allv["tf"], list(g.TIMEFRAMES), ordered=True)
        st.dataframe(allv.sort_values("tf").round(2), hide_index=True, width="stretch")

st.caption("Scores come from how strongly the signals agree and how often the same setup worked before on this "
           "timeframe. No trade is ever guaranteed. Demo money, not financial advice.")
