"""Progress: every bot on one ladder from "built" to real money, with its alive light, expected vs actual,
one money view across all bots and the change log with results.

Opens from the dashboard's sidebar (streamlit run app.py). Reads gold.db and pairs_bot.db (see progress.py).
Writes nothing. Past results don't promise future ones.
"""

from __future__ import annotations

import hmac
import html
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import progress as pg

st.set_page_config(page_title="Progress", page_icon="🪜", layout="wide")

_password = os.environ.get("DASHBOARD_PASSWORD", "")
if _password and not st.session_state.get("authed"):
    st.title("Progress")
    entered = st.text_input("Password", type="password")
    if entered and hmac.compare_digest(entered.encode(), _password.encode()):
        st.session_state["authed"] = True
        st.rerun()
    elif entered:
        st.error("Wrong password")
    st.stop()

st.markdown("""
<style>
:root { --pg-on:#0f7a63; --pg-part:#a86a00; --pg-bad:#b3362a; --pg-off:rgba(120,130,125,.25); --pg-muted:#5b6662;
        --pg-card:#ffffff; --pg-line:rgba(20,40,30,.14); }
@media (prefers-color-scheme: dark) { :root { --pg-on:#4cc9a6; --pg-part:#e3a943; --pg-bad:#f07a6c; --pg-muted:#97a39e;
        --pg-card:#161e1b; --pg-line:rgba(220,235,228,.14); } }
.pg-row { display:grid; grid-template-columns:minmax(110px,170px) repeat(5,minmax(0,1fr)); gap:6px; align-items:center;
          margin-bottom:4px; }
.pg-row.h span { font-size:.72rem; color:var(--pg-muted); line-height:1.2; }
.pg-name { font-weight:600; }
.pg-cell { height:28px; border-radius:5px; background:var(--pg-off); }
.pg-cell.on { background:var(--pg-on); } .pg-cell.bad { background:var(--pg-bad); }
.pg-why { grid-column:2 / -1; font-size:.85rem; color:var(--pg-muted); margin:0 0 10px; }
.pg-dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; background:var(--pg-bad); }
.pg-dot.on { background:var(--pg-on); }
.pg-seen { display:block; font-size:.75rem; color:var(--pg-muted); font-weight:400; }
@media (max-width:640px) { .pg-row { grid-template-columns:92px repeat(5,minmax(0,1fr)); gap:3px; }
  .pg-row.h span { font-size:.6rem; } }
</style>
""", unsafe_allow_html=True)


def ago(ts: float | None, now: float) -> str:
    if ts is None:
        return "never seen running"
    mins = (now - ts) / 60
    if mins < 90:
        return f"seen {mins:.0f} min ago"
    when = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert("Africa/Kigali").strftime("%a %d %b %H:%M")
    return f"silent since {when}"


now = time.time()
bots = pg.board()
m = pg.money(bots, now)
running = [b for b in bots if b.alive]
top = max(bots, key=lambda b: b.step)

st.title("Progress")
st.caption(f"{len(running)} of {len(bots)} bots running now. Furthest along: {top.name}, step {top.step} of 5 "
           f"({pg.STEPS[top.step - 1].lower()}). Demo money only.")

# 1 + 2: the ladder with pass rules, and the alive light per bot
st.subheader("The ladder")
rows = ['<div class="pg-row h"><span></span>' + "".join(f"<span>{i + 1} {s}</span>" for i, s in enumerate(pg.STEPS))
        + "</div>"]
for b in bots:
    cells = []
    for step in range(1, 6):
        cls = "on" if step <= b.step else ("bad" if step == 2 and b.tested_lost else "")
        cells.append(f'<i class="pg-cell {cls}"></i>')
    dot = "on" if b.alive else ""
    rows.append(f'<div class="pg-row"><span class="pg-name"><i class="pg-dot {dot}"></i>{html.escape(b.name)}'
                f'<span class="pg-seen">{html.escape(ago(b.last_seen, now))}</span></span>{"".join(cells)}'
                f'<p class="pg-why">{html.escape(b.why_not)}</p></div>')
st.markdown("".join(rows), unsafe_allow_html=True)
st.caption("Green square: step passed. Red: tested on past prices and lost money. Green dot: running now. "
           "Red dot: not running, so it isn't learning anything.")
with st.expander("The pass rule for each step"):
    for i, (step, rule) in enumerate(zip(pg.STEPS, pg.RULE_TEXT)):
        st.markdown(f"**{i + 1}. {step}.** {rule}")

# 3: expected vs actual
st.subheader("Expected vs actual")
table = []
for b in bots:
    ref = next((t for t in b.tests if t.passes), b.tests[-1] if b.tests else None)
    live = b.trades
    table.append({
        "bot": b.name,
        "past test": ref.label if ref else "none yet",
        "past $ a trade": round(ref.usd / ref.trades, 2) if ref and ref.trades else None,
        "past win rate": f"{ref.win_rate:.0%}" if ref and ref.win_rate is not None else "",
        "live trades": live.n,
        "live $ a trade": round(live.total / live.n, 2) if live.n else None,
        "live win rate": f"{live.win_rate:.0%}" if live.win_rate is not None else "",
        "check": b.drift or (f"Judged after {pg.RULES['drift_min_trades']} live trades"
                             if live.n < pg.RULES["drift_min_trades"] else "In line with the past test"),
    })
st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
st.caption(f"Live gold: {next(b for b in bots if b.key == 'gold').trades.source}. Timeframes that lost money on "
           "past prices stay on the Gold desk page as information but don't count here.")

# 4: one money view
st.subheader("All bots together, demo money")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total after costs", f"${m['total']:+,.0f}")
c2.metric("Today", f"${m['today']:+,.0f}")
c3.metric("Worst drop", f"${m['worst_drop']:,.0f}", help="Biggest fall from a high point, all bots together")
c4.metric("Finished trades", f"{m['trades']:,}")
if m["curve"]:
    xs = pd.to_datetime([t for t, _ in m["curve"]], unit="s", utc=True).tz_convert("Africa/Kigali")
    fig = go.Figure(go.Scatter(x=xs, y=[v for _, v in m["curve"]], mode="lines", line=dict(color="#0f7a63", width=2)))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="demo $")
    st.plotly_chart(fig, width="stretch")
st.caption(" · ".join(f"{pg.NAMES[k]} ${v:+,.0f}" for k, v in m["by_bot"].items()))

# 5: change log with results
st.subheader("Changes and whether they helped")
log = pg.change_log(pg.merges(), bots)
if log:
    df = pd.DataFrame(log)
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert("Africa/Kigali").dt.strftime("%d %b")
    df = df.rename(columns={"ts": "merged", "title": "change", "before": "week before $", "after": "week after $",
                            "n_before": "trades before", "n_after": "trades after", "verdict": "result"})
    st.dataframe(df.round(2), hide_index=True, width="stretch")
    st.caption("All bots' demo dollars in the 7 days before and after each change. A guide, not proof: "
               "the market changes too.")
else:
    st.info("No change history here: this needs git on the laptop.")
