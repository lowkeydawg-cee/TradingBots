"""Gold: points to the gold app (gold-app/ in this repo), which replaced the old gold desk (gold_watch.py) on
2026-12-06. The old desk's code stays in this folder for its history and tests, but no service runs it now."""

from __future__ import annotations

import socket

import streamlit as st

st.set_page_config(page_title="Gold", page_icon="🥇", layout="centered")
host = socket.gethostname()
st.title("Gold has moved to the gold app")
st.markdown(
    "The old gold desk is retired. Gold advice, the chart, the 4-losses pause, past-prices tests and the finish line "
    "now live in the **gold app**, its own dashboard on port 8010.")
st.link_button("Open the gold app (on this laptop)", "http://localhost:8010/")
st.markdown(f"On your phone, with Tailscale on: **http://{host}:8010/** (it asks for the dashboard password).")
st.caption("Demo money only. No trade is ever guaranteed.")
