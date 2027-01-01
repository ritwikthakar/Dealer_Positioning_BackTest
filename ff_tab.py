"""Streamlit tab: forward factor calculator for one ticker. Needs ff_core.py next to it. Call render() inside a tab."""
import pandas as pd
import streamlit as st

TYPES = ["Both", "Call", "Put"]


def render():
    try:
        import ff_core as ff
    except ImportError:
        st.error("ff_core.py is missing. Copy it into the same folder as app.py and reboot the app.")
        return

    scan_tab, asset_tab, spread_tab, debit_tab = st.tabs(["Pair scanner", "Asset scanner", "Debit spread scanner",
                                                          "Debit calculator"])
    with scan_tab:
        _scanner(ff)
    with asset_tab:
        try:
            import ff_assets
            ff_assets.render()
        except ImportError:
            st.error("ff_assets.py is missing. Copy it into the same folder as app.py and reboot the app.")
    with spread_tab:
        try:
            import spread_scanner
            spread_scanner.render()
        except ImportError:
            st.error("spread_scanner.py is missing. Copy it into the same folder as app.py and reboot the app.")
    with debit_tab:
        st.subheader("Debit calculator")
        try:
            import ff_debit
        except ImportError:
            st.error("ff_debit.py is missing. Copy it into the same folder as app.py and reboot the app.")
            return
        ff_debit.render()


def _scanner(ff):
    st.subheader("Forward factor calculator")
    st.caption("Scans every expiry pair of one ticker. Forward factor = front IV / forward vol - 1. "
               "Positive = front rich vs the forward period (long calendar: sell front, buy back). Highest first.")
    # a form, so that pressing Enter in the search box runs the scan
    with st.form("ff_form"):
        c1, c2 = st.columns([2, 2])
        ticker = c1.text_input("Search ticker", key="ff_ticker", placeholder="e.g. TSM").strip().upper()
        kind = c2.radio("Option type", TYPES, horizontal=True, key="ff_type")
        d1, d2, d3, d4 = st.columns(4)
        min_front = d1.number_input("Min front DTE", 1, 90, 4, key="ff_minfront")
        max_back = d2.number_input("Max back DTE", 7, 730, 120, key="ff_maxback",
                                   help="Each expiry is one Yahoo request, so larger values scan more slowly.")
        max_ratio = d3.number_input("Max DTE ratio (back / front)", 1.1, 20.0, 3.0, 0.5, key="ff_ratio")
        max_spread = d4.number_input("Max ATM spread % of mid", 5, 100, 25, 5, key="ff_spread",
                                     help="Wider quotes are ignored when solving IV.")
        go = st.form_submit_button("Scan")

    if go:
        st.session_state.pop("ff_res", None)
        if not ticker:
            st.warning("Type a ticker first.")
        else:
            bar = st.progress(0.0, text=f"Downloading {ticker} option chains...")

            def cb(done, total):
                bar.progress(min(done / max(total, 1), 1.0), text=f"{done}/{total} expiries")

            try:
                today = ff.market_today()
                spot, closes, chain, earn, skipped = ff.yf_data(ticker, int(max_back), today, cb)
                term = ff.term_table(chain, spot, max_spread / 100.0)
                res = ff.pairs(term, today, earn, int(min_front), float(max_ratio))
                st.session_state["ff_res"] = dict(
                    ticker=ticker, spot=spot, term=term, pairs=res, earn=earn, skipped=skipped, today=today,
                    hv20=ff.realized_vol(closes, 20), hv30=ff.realized_vol(closes, 30))
            except ImportError as e:
                st.error(f"Missing package: {e}. Add yfinance to requirements.txt and reboot the app.")
            except Exception as e:
                st.error(f"Scan failed: {e}")
            bar.empty()

    s = st.session_state.get("ff_res")
    if s is None:
        st.info("Type a ticker and press Scan. Run it during market hours for live bid/ask quotes.")
        _notes()
        return
    _results(s, kind)
    _notes()


def _results(s, kind):
    pct = lambda x: "n/a" if x is None else f"{x:.1%}"
    m = st.columns(4)
    m[0].metric(s["ticker"], f"{s['spot']:.2f}")
    m[1].metric("HV20", pct(s["hv20"]))
    m[2].metric("HV30", pct(s["hv30"]))
    m[3].metric("Next earnings", str(s["earn"] or "unknown"))
    st.caption(f"DTE counted from {s['today']} (New York).")
    if s["skipped"]:
        st.caption("Expiries Yahoo did not return: " + ", ".join(map(str, s["skipped"])))

    res = s["pairs"]
    if kind != "Both":
        res = res[res["type"] == kind.upper()]
    if res.empty:
        st.info("No expiry pairs match. Raise Max back DTE or Max DTE ratio, or widen the spread limit.")
        return

    f1, f2, f3, f4 = st.columns(4)
    ff_min = f1.number_input("Min forward factor", -1.0, 5.0, 0.20, 0.05, key="ff_min",
                             help="0.20 = front IV at least 20% above the forward vol.")
    min_oi = f2.number_input("Min ATM OI per leg", 0, 1_000_000, 100, 50, key="ff_oi")
    no_earn = f3.checkbox("Hide pairs with earnings", value=True, key="ff_noearn",
                          help="Earnings on or before the back expiry distort the forward factor.")
    show_all = f4.checkbox("Show all pairs", value=False, key="ff_all", help="Ignore the minimum forward factor.")

    view = res[res["min_oi"] >= min_oi]
    if no_earn:
        hidden = int((view["earnings"] != "").sum())
        view = view[view["earnings"] == ""]
        if hidden:
            st.caption(f"{hidden} pair(s) hidden because earnings fall on or before the back expiry.")
    neg = int(view["fwd_var_neg"].sum())
    if neg:
        st.caption(f"{neg} pair(s) have negative forward variance (no forward factor). Usually a priced event or a bad "
                   "quote; tick 'Show all pairs' to see them at the bottom.")
    if not show_all:
        view = view[view["ff"] >= ff_min]
    if view.empty:
        st.info("No forward volatility edge at these settings.")
        return
    if (view["iv_source"] == "yahoo").any():
        st.warning("Rows with iv_source = yahoo had no usable bid/ask and use Yahoo's own, often stale, IV. "
                   "Verify them during market hours.")

    ranked = view.dropna(subset=["ff"])
    if not ranked.empty:
        b = ranked.iloc[0]
        text = (f"Best pair: sell {b['front_exp']} ({b['front_dte']} DTE) / buy {b['back_exp']} ({b['back_dte']} DTE) "
                f"{b['type']}. FF {b['ff']:+.1%}; front IV {b['front_iv']:.1%}, back IV {b['back_iv']:.1%}, "
                f"forward vol {b['fwd_vol']:.1%}.")
        (st.success if b["ff"] >= ff_min else st.info)(text)

    show = view.copy()
    for c in ("front_iv", "back_iv", "fwd_vol", "ff"):
        show[c] = (100 * show[c]).round(2)
    show["iv_diff_pts"] = show["iv_diff_pts"].round(2)
    show["max_spread_pct"] = show["max_spread_pct"].round(1)
    show = show.rename(columns={
        "front_exp": "Front expiry", "front_dte": "Front DTE", "back_exp": "Back expiry", "back_dte": "Back DTE",
        "type": "Type", "front_iv": "Front IV %", "back_iv": "Back IV %", "iv_diff_pts": "Front - back (pts)",
        "fwd_vol": "Forward vol %", "ff": "Forward factor %", "fwd_var_neg": "Negative fwd var",
        "earnings": "Earnings", "min_oi": "Min leg OI", "max_spread_pct": "Max spread %", "iv_source": "IV source"})
    st.dataframe(show, hide_index=True)
    st.download_button("Download CSV", show.to_csv(index=False).encode("utf-8"),
                       file_name=f"forward_factor_{s['ticker']}_{s['today']}.csv", mime="text/csv", key="ff_dl")

    st.subheader("Term structure (ATM IV %)")
    term = s["term"]
    curve = term.pivot_table(index="dte", columns="type", values="iv") * 100
    if kind != "Both":
        curve = curve[[c for c in curve.columns if c == kind.upper()]]
    if len(curve) >= 2:
        st.line_chart(curve, height=260)


def _notes():
    with st.expander("How this is computed and what to trust"):
        st.markdown("**Method.** ATM IV is solved from the bid/ask mid at the strikes either side of spot, using the "
                    "forward price implied by put-call parity. Forward vol = sqrt((IV2^2 T2 - IV1^2 T1) / (T2 - T1)), "
                    "with T in calendar days. Forward factor = IV1 / forward vol - 1.")
        st.markdown("**Caveats.** A high forward factor is not proof of an edge: FOMC, peer earnings or monthly sales "
                    "before the front expiry can justify a rich front, and only the company's own earnings date is "
                    "checked (Yahoo's can be missing or wrong). IVs are at the money, so skew at your actual strikes "
                    "(for example a double calendar) can differ. Candidate list for review, not trade signals.")
