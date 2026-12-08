"""Forward factor asset scanner: ranks many tickers by the forward factor of one tenor pair (Yahoo option chains).
Logic plus the Streamlit section; layout follows the Gamma screener tab.

For each ticker the listed expiry nearest each target is used, so the result is a calendar you can actually trade.
ATM IV is the average of the call and put IV (ff_core.atm_iv).
"""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st

import ff_core as ff

PAIRS = {"20d / 30d": (20, 30), "30d / 60d": (30, 60)}
COLS = ["ticker", "spot", "ff", "front_exp", "front_dte", "back_exp", "back_dte", "front_iv", "back_iv", "fwd_vol",
        "iv_diff_pts", "fwd_var_neg", "earnings", "earn_date", "min_oi", "max_spread_pct", "iv_source"]


def tolerance(target):
    """How far (days) a listed expiry may be from its target before the ticker is rejected."""
    return max(7, round(target * 0.25))


def pick_expiries(expiries, today, front, back):
    """(front expiry, back expiry) nearest the targets, back strictly after front; None if nothing is close enough."""
    def nearest(target, after):
        ok = [e for e in expiries if e > after and abs((e - today).days - target) <= tolerance(target)]
        return min(ok, key=lambda e: (abs((e - today).days - target), e)) if ok else None

    f = nearest(front, today)
    b = None if f is None else nearest(back, f)
    return None if b is None else (f, b)


def leg(chain, spot, dte, max_spread):
    """ATM IV of one expiry (call and put averaged) or None. chain columns: strike, cp, bid, ask, oi, yiv."""
    fwd_price = ff.parity_forward(chain, spot)
    sides = [a for a in (ff.atm_iv(chain, spot, fwd_price, dte / 365.0, cp, max_spread) for cp in ("C", "P")) if a]
    if not sides:
        return None
    spreads = [a["spread_pct"] for a in sides if a["spread_pct"] is not None]
    return {"iv": float(np.mean([a["iv"] for a in sides])), "oi": int(sum(a["oi"] for a in sides)),
            "spread": max(spreads) if spreads else np.nan,
            "source": "yahoo" if any(a["source"] == "yahoo" for a in sides) else "mid"}


def yf_load(ticker, front, back, today):
    """(spot, {expiry: chain} for the two chosen expiries, earnings date)."""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    hist = tk.history(period="5d", auto_adjust=False)
    closes = None if hist is None or hist.empty else hist["Close"].dropna()
    if closes is None or closes.empty:
        raise ValueError("no price history")
    pair = pick_expiries([dt.date.fromisoformat(e) for e in (tk.options or [])], today, front, back)
    if pair is None:
        raise ValueError(f"no expiries near {front}d / {back}d")
    chains = {}
    for e in pair:
        oc = tk.option_chain(e.isoformat())
        frames = []
        for cp, df in (("C", oc.calls), ("P", oc.puts)):
            if df is None or df.empty:
                continue
            num = lambda col: pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df else 0.0
            frames.append(pd.DataFrame({"strike": df["strike"].astype(float), "cp": cp, "bid": num("bid"),
                                        "ask": num("ask"), "oi": num("openInterest"), "yiv": num("impliedVolatility")}))
        if not frames:
            raise ValueError("empty option chain")
        chains[e] = pd.concat(frames, ignore_index=True)
    return float(closes.iloc[-1]), chains, ff._earnings_date(tk, today)


def scan(ticker, spot, chains, earn, today, max_spread=0.25):
    (f_exp, f_chain), (b_exp, b_chain) = sorted(chains.items())
    t1, t2 = (f_exp - today).days, (b_exp - today).days
    f, b = leg(f_chain, spot, t1, max_spread), leg(b_chain, spot, t2, max_spread)
    if f is None or b is None:
        raise ValueError("no usable ATM quotes")
    fwd = ff.forward_vol(f["iv"], t1, b["iv"], t2)
    spreads = [x for x in (f["spread"], b["spread"]) if pd.notna(x)]
    return {"ticker": ticker, "spot": round(spot, 2), "ff": np.nan if fwd is None else f["iv"] / fwd - 1,
            "front_exp": f_exp, "front_dte": t1, "back_exp": b_exp, "back_dte": t2, "front_iv": f["iv"],
            "back_iv": b["iv"], "fwd_vol": np.nan if fwd is None else fwd, "iv_diff_pts": 100 * (f["iv"] - b["iv"]),
            "fwd_var_neg": fwd is None, "earnings": ff.earnings_flag(earn, today, f_exp, b_exp),
            "earn_date": "" if earn is None else str(earn), "min_oi": min(f["oi"], b["oi"]),
            "max_spread_pct": max(spreads) if spreads else np.nan,
            "iv_source": "yahoo" if "yahoo" in (f["source"], b["source"]) else "mid"}


def run(tickers, front, back, max_spread=0.25, loader=None, progress=None, workers=6, today=None):
    """(results sorted by forward factor, highest first; {ticker: error})."""
    loader = loader or yf_load
    today = today or ff.market_today()
    rows, failed = [], {}

    def one(t):
        spot, chains, earn = loader(t, front, back, today)
        return scan(t, spot, chains, earn, today, max_spread)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {t: ex.submit(one, t) for t in tickers}
        for done, (t, fut) in enumerate(futs.items(), 1):
            try:
                rows.append(fut.result())
            except Exception as e:
                failed[t] = str(e)[:120]
            if progress:
                progress(done, len(tickers))
    df = pd.DataFrame(rows, columns=COLS)
    return df.sort_values("ff", ascending=False, na_position="last").reset_index(drop=True), failed


def render():
    import screener_tab as dtab  # universe list and ticker parsing, shared with the other screeners

    st.subheader("Asset scanner")
    st.caption("Hunts for the highest forward factor across many tickers using Yahoo Finance option chains. Forward "
               "factor = front IV / forward vol - 1, at the money. Highest first. Candidate list for review, not trade "
               "signals.")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    universe = c1.radio("Universe", dtab.UNIVERSES, horizontal=True, key="ffa_universe")
    pair = c2.selectbox("Expiry pair", list(PAIRS), key="ffa_pair",
                        help="Front / back days. The nearest listed expiries are used.")
    cap = c3.number_input("Max tickers", 10, 500, 100, key="ffa_cap", help="Caps the S&P 500 scan.")
    c4.write("")
    run_it = c4.button("Run screener", key="ffa_run")
    custom = ""
    if universe == "My tickers":
        custom = st.text_area("Tickers (comma, space or newline separated)", value="SPY, QQQ, NVDA, TSLA",
                              key="ffa_tickers")

    if run_it:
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
                res, failed = run(tickers, *PAIRS[pair], progress=cb)
                st.session_state["ffa"] = dict(res=res, failed=failed, pair=pair,
                                               when=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
            except Exception as e:
                st.error(f"Screener failed: {e}")
            bar.empty()

    s = st.session_state.get("ffa")
    if s is None:
        st.info("Choose a universe and an expiry pair, then press Run screener. Run it during market hours for live "
                "bid/ask quotes.")
        _notes()
        return
    res, failed = s["res"], s["failed"]
    st.caption(f"{s['pair']} scanned at {s['when']} | usable: {len(res)} | failed: {len(failed)}")
    if s["pair"] != pair:
        st.warning(f"These results are for {s['pair']}. Press Run screener to scan {pair}.")
    if failed:
        st.caption("Failed: " + ", ".join(f"{k} ({v})" for k, v in list(failed.items())[:8])
                   + (" ..." if len(failed) > 8 else ""))
    if res.empty:
        st.info("No usable chains returned.")
        _notes()
        return
    if (res["iv_source"] == "yahoo").mean() > 0.5:
        st.warning("Most names had no live bid/ask and use Yahoo's own, often stale, IV. Re-run during market hours.")

    cols = st.columns(3)
    cols[0].metric("FF 20% or more", int((res["ff"] >= 0.20).sum()))
    cols[1].metric("FF 0% to 20%", int(((res["ff"] >= 0) & (res["ff"] < 0.20)).sum()))
    cols[2].metric("FF below 0%", int((res["ff"] < 0).sum()))

    f1, f2, f3 = st.columns(3)
    ff_min = f1.number_input("Min forward factor %", -100, 500, 20, 5, key="ffa_min") / 100.0
    min_oi = f2.number_input("Min ATM OI per leg", 0, 1_000_000, 500, 100, key="ffa_oi")
    no_earn = f3.checkbox("Hide names with earnings", value=True, key="ffa_noearn",
                          help="Earnings on or before the back expiry distort the forward factor.")
    view = res[(res["ff"] >= ff_min) & (res["min_oi"] >= min_oi)]
    if no_earn:
        view = view[view["earnings"] == ""]
    if view.empty:
        st.info("Nothing matches these filters.")
        _notes()
        return
    show = view.drop(columns="fwd_var_neg").copy()
    for c in ("ff", "front_iv", "back_iv", "fwd_vol"):
        show[c] = (100 * show[c]).round(2)
    show["iv_diff_pts"] = show["iv_diff_pts"].round(2)
    show["max_spread_pct"] = show["max_spread_pct"].round(1)
    show = show.rename(columns={"ff": "ff_pct", "front_iv": "front_iv_pct", "back_iv": "back_iv_pct",
                                "fwd_vol": "fwd_vol_pct"})
    st.dataframe(show, hide_index=True)
    st.download_button("Download CSV", show.to_csv(index=False).encode("utf-8"),
                       file_name=f"ff_scan_{s['pair'].replace(' / ', '_')}.csv", mime="text/csv", key="ffa_dl")
    st.caption("Check a name in the Pair scanner, then price your strike in the Debit calculator. Look at events before "
               "the front expiry: they can justify a rich front.")
    _notes()


def _notes():
    with st.expander("How this is computed and what to trust"):
        st.markdown("**Method.** For each ticker the listed expiries nearest the two targets are used (within 7 days for "
                    "20d and 30d fronts, 8 days for a 30d back, 15 days for a 60d back). ATM IV is solved from the bid/ask "
                    "mid and averaged across call and put. Forward vol = sqrt((IV2^2 T2 - IV1^2 T1) / (T2 - T1)).")
        st.markdown("**Caveats.** Not ex-earnings IV; Yahoo earnings dates can be missing or wrong. Names with only "
                    "monthly expiries may fail for lack of a close enough date. Pairs with negative forward variance "
                    "have no forward factor and are not listed. Large scans can hit Yahoo rate limits.")
