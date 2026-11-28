"""Streamlit tab: volatility screener (IV/HV and forward volatility factor) on free yfinance option chains.
Needs vol_screener.py next to it. Self-contained like gamma_tab.py (no option CSVs needed). Call render() inside a tab."""
import datetime as dt

import pandas as pd
import streamlit as st

import screener_tab as dtab  # universe list, parse_tickers and the cached S&P 500 list

SHOW = ["ticker", "strategy", "strategy_hint", "signal", "ff_pair", "iv_diff_pts", "front_exp", "back_exp", "front_iv", "back_iv", "ff",
        "iv30", "iv60", "fwd_vol", "fwd_var_neg", "hv20", "hv30", "iv_hv", "earnings", "earn_date", "atm_spread_pct", "atm_oi",
        "iv_source", "spot"]
STRATEGIES = ["Calendar", "Calendar (weak)", "Calendar risky", "Short premium", "Long gamma", "Long vol",
              "Earnings", "Event check", "Stay out", "No data"]
SIGNALS = ["Calendar", "Calendar (earnings!)", "Premium rich", "Premium cheap", "Contango steep"]


def render():
    try:
        import vol_screener as vs
    except ImportError:
        st.error("vol_screener.py is missing. Copy it into the same folder as app.py and reboot the app.")
        return

    st.subheader("Vol screener")
    st.caption("IV/HV and the forward volatility factor from Yahoo Finance option chains. ATM IV is re-solved from the "
               "bid/ask mid. FF = (front IV - forward IV) / forward IV; high FF = front rich vs the forward period "
               "(calendar setup). Sorted by the tradeable-pair FF. Candidate list for review, not trade signals.")
    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
    universe = c1.radio("Universe", dtab.UNIVERSES, horizontal=True, key="vol_universe")
    front = c2.number_input("Front DTE", 7, 90, 30, key="vol_front", help="Target days for the short (front) leg.")
    back = c3.number_input("Back DTE", 14, 180, 60, key="vol_back", help="Target days for the long (back) leg.")
    cap = c4.number_input("Max tickers", 10, 500, 100, key="vol_cap", help="Caps the S&P 500 scan (each ticker is ~4 Yahoo calls).")
    c5.write("")
    run_it = c5.button("Run screener", key="vol_run")
    with st.expander("Thresholds"):
        t1, t2, t3, t4 = st.columns(4)
        ff_min = t1.number_input("Calendar FF min", 0.0, 2.0, 0.20, 0.05, key="vol_ffmin",
                                 help="0.20 = front IV 20% above the forward vol.")
        rich = t2.number_input("IV/HV rich at", 1.0, 3.0, 1.30, 0.05, key="vol_rich")
        cheap = t3.number_input("IV/HV cheap at", 0.3, 1.0, 0.80, 0.05, key="vol_cheap")
        max_spread = t4.number_input("Max ATM spread % of mid", 5, 100, 25, 5, key="vol_spread",
                                     help="Quotes wider than this are ignored when solving IV.") / 100.0
    custom = ""
    if universe == "My tickers":
        custom = st.text_area("Tickers (comma, space or newline separated)", value="SPY, QQQ, NVDA, TSLA", key="vol_tickers")

    if run_it:
        if int(back) <= int(front):
            st.error("Back DTE must be larger than Front DTE.")
            return
        try:
            tickers = dtab.universe_tickers(universe, custom)
            if universe == "S&P 500":
                tickers = tickers[:int(cap)]
        except Exception as e:
            st.error(f"Could not load the S&P 500 list ({e}). Use 'Liquid list' or 'My tickers' instead.")
            tickers = []
        if not tickers:
            st.warning("No tickers to scan.")
        else:
            bar = st.progress(0.0, text="Downloading option chains...")

            def cb(done, total):
                bar.progress(min(done / max(total, 1), 1.0), text=f"{done}/{total} tickers")

            try:
                res, terms, failed = vs.run(tickers, front=int(front), back=int(back), max_spread=float(max_spread),
                                            ff_min=float(ff_min), rich=float(rich), cheap=float(cheap), progress=cb)
                st.session_state.update(vol_res=res, vol_terms=terms, vol_failed=failed,
                                        vol_when=dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
            except ImportError as e:
                st.error(f"Missing package: {e}. Add yfinance to requirements.txt and reboot the app.")
            except Exception as e:
                st.error(f"Screener failed: {e}")
            bar.empty()

    res = st.session_state.get("vol_res")
    if res is None:
        st.info("Choose a universe and press Run screener. Run it during market hours: outside them Yahoo's bid/ask "
                "is often zero and the IVs fall back to Yahoo's stale numbers.")
        _notes()
        return
    failed = st.session_state.get("vol_failed", {})
    st.caption(f"Scanned at {st.session_state.get('vol_when', '')} | usable: {len(res)} | failed: {len(failed)}")
    if failed:
        st.caption("Failed: " + ", ".join(f"{k} ({v})" for k, v in list(failed.items())[:8]) + (" ..." if len(failed) > 8 else ""))
    if res.empty:
        st.info("No usable chains returned.")
        _notes()
        return
    if (res["iv_source"] == "yahoo").mean() > 0.5:
        st.warning("Most names fell back to Yahoo's own IV (no live bid/ask). Re-run during market hours for reliable numbers.")

    st.caption("Strategy = forward factor x IV/HV: high FF + rich/fair -> Calendar; high FF + cheap -> Calendar risky; "
               "flat or contango FF + rich -> Short premium; flat + cheap -> Long gamma; contango + cheap -> Long vol; "
               "earnings in window -> Earnings. Calendar (weak) = front-back IV below 4 pts (1 pt for index ETFs).")
    sig = res["signal"].fillna("")
    cols = st.columns(4)
    for col, k in zip(cols, ("Calendar", "Premium rich", "Premium cheap", "Calendar (earnings!)")):
        n = int(sig.str.split(", ").apply(lambda x: k in x).sum())
        col.metric(k, n)

    strat = st.multiselect("Strategy", STRATEGIES, default=[], key="vol_f_strat", help="Empty = show all.")
    f1, f2, f3, f4 = st.columns(4)
    pick = f1.multiselect("Signal", SIGNALS, default=[], key="vol_f_sig", help="Empty = show all.")
    no_earn = f2.checkbox("Exclude earnings in window", value=True, key="vol_f_earn")
    min_oi = f3.number_input("Min ATM OI", 0, 10_000_000, 500, key="vol_f_oi")
    min_diff = f4.number_input("Min front-back IV (pts)", -50.0, 50.0, -50.0, 0.5, key="vol_f_diff",
                               help="Your calendar rule: 4 for single stocks, 1-1.5 for index ETFs.")
    view = res[(res["atm_oi"] >= int(min_oi)) & (res["iv_diff_pts"].fillna(-1e9) >= float(min_diff))]
    if no_earn:
        view = view[view["earnings"].fillna("") == ""]
    if strat:
        view = view[view["strategy"].isin(strat)]
    if pick:
        view = view[view["signal"].fillna("").str.split(", ").apply(lambda x: any(p in x for p in pick))]
    if view.empty:
        st.info("Nothing matches these filters.")
        _notes()
        return
    st.dataframe(view[SHOW], hide_index=True)
    st.download_button("Download CSV", view[SHOW].to_csv(index=False).encode("utf-8"),
                       file_name=f"vol_screen_{dt.date.today().isoformat()}.csv", mime="text/csv", key="vol_dl")
    st.caption("ff_pair / iv_diff_pts / front_iv / back_iv use the listed expiries nearest your targets (the calendar you "
               "would actually trade); ff / iv30 / iv60 / fwd_vol are constant-maturity. IVs are decimals (0.35 = 35%). "
               "FF is capped at 5.0 when the forward variance is negative (fwd_var_neg = True), which almost always "
               "means an event in the front month. "
               "Download the CSV daily to build your own IV / FF history.")

    st.subheader("Term structure")
    choice = st.selectbox("Ticker", list(view["ticker"]), key="vol_pick")
    term = st.session_state.get("vol_terms", {}).get(choice)
    if term is not None and not term.empty:
        t = term.dropna(subset=["iv"])
        if len(t) >= 2:
            st.line_chart(t.set_index("dte")[["iv"]], height=250)
        st.dataframe(term, hide_index=True)
        row = view[view["ticker"] == choice].iloc[0]
        if row["earnings"]:
            st.warning(f"{choice}: earnings {row['earn_date']} falls {row['earnings']} expiry; front IV includes the event.")
    _notes()


def _notes():
    with st.expander("How this is computed and what to trust"):
        st.markdown("**Method.** HV = stdev of daily log returns x sqrt(252). For each expiry fetched, call and put IV are "
                    "solved from the bid/ask mid (Black-Scholes, zero rates) at the strikes either side of spot and "
                    "interpolated to spot. Constant-maturity IV interpolates total variance (IV^2 x T). "
                    "Forward vol = sqrt((IV2^2 T2 - IV1^2 T1) / (T2 - T1)); FF = IV1 / forward vol - 1. "
                    "Only the expiries that bracket the two targets are downloaded (~2-4 chains per ticker).")
        st.markdown("**Caveats.** Snapshot only: yfinance has no IV history, so there is no IV rank here (download the CSV "
                    "daily to build one). Earnings between the expiries inflate the front IV and fake a high FF; they are "
                    "flagged and excluded by default, but Yahoo's earnings dates can be missing or wrong. Wide or zero quotes "
                    "outside market hours fall back to Yahoo's IV (iv_source = yahoo). Large scans can hit Yahoo rate limits.")
