"""Debit spread scanner: convex call / put verticals across many tickers (Yahoo option chains via yfinance).
Logic plus the Streamlit section; layout follows the Forward factor asset scanner.

Hard rule: debit <= 40% of the strike width, so maximum profit is at least 1.5x the money at risk.
Long leg is bought, short leg is sold further out of the money, same expiry.

value_vs_debit is the spread's expected payoff if the stock moves at its 30-day realised vol (zero drift), divided
by the debit. Above 1 means the market charges less than recent movement would justify. It looks backwards.
"""
import datetime as dt
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st

import ff_core as ff

MAX_DEBIT = 0.40
MIN_DEBIT = 0.10                # $ per share; cheaper spreads are mostly quote noise after commissions
TARGETS = {"30 days": 30, "45 days": 45, "60 days": 60, "90 days": 90}
SIDES = {"Both": ("C", "P"), "Call (bullish)": ("C",), "Put (bearish)": ("P",)}
RANKS = {"Value vs debit (realised vol)": ("value_vs_debit", False),
         "Reward / risk": ("reward_risk", False),
         "Chance of profit": ("pop", False),
         "Smallest breakeven move": ("be_sigmas", True)}
COLS = ["ticker", "side", "spot", "expiry", "dte", "long_strike", "short_strike", "width", "debit", "debit_pct",
        "natural_debit", "natural_pct", "max_profit", "max_loss", "reward_risk", "breakeven", "be_move_pct",
        "be_sigmas", "long_delta", "net_delta", "pop", "p_max", "value_vs_debit", "net_gamma", "theta_day",
        "net_vega", "long_iv", "short_iv", "hv30", "trend", "earnings", "min_oi", "max_leg_spread_pct", "price_source"]


def pick_expiry(expiries, today, target):
    """Listed expiry nearest the target DTE (within 25%, at least 7 days), else None."""
    tol = max(7, round(target * 0.25))
    ok = [e for e in expiries if e > today and abs((e - today).days - target) <= tol]
    return min(ok, key=lambda e: (abs((e - today).days - target), e)) if ok else None


def legs(chain, spot, fwd, t, cp, use_last=False):
    """Priced strikes of one side with IV and Greeks. chain columns: strike, cp, bid, ask, oi, last.

    Price is the bid/ask mid. With use_last, a strike with no two-sided quote takes its last trade (stale)."""
    c = chain[chain["cp"] == cp].copy()
    quoted = (c["bid"] > 0) & (c["ask"] > c["bid"])
    c["mid"] = np.where(quoted, (c["bid"] + c["ask"]) / 2.0, np.nan)
    c["source"] = np.where(quoted, "mid", "last")
    if use_last:
        c.loc[~quoted, "mid"] = c.loc[~quoted, "last"].where(c.loc[~quoted, "last"] > 0)
    c["leg_spread"] = np.where(quoted, 100 * (c["ask"] - c["bid"]) / c["mid"], np.nan)
    c = c[c["mid"].notna() & c["strike"].between(spot * 0.75, spot * 1.25)]
    if c.empty:
        return c
    c["iv"] = ff.implied_vol(c["mid"].to_numpy(), fwd, c["strike"].to_numpy(), t, cp)
    c = c[c["iv"].notna()].sort_values("strike").drop_duplicates("strike").reset_index(drop=True)
    if c.empty:
        return c
    k, iv = c["strike"].to_numpy(), c["iv"].to_numpy()
    sd = iv * math.sqrt(t)
    d1 = (np.log(fwd / k) + 0.5 * sd * sd) / sd
    pdf = np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    c["delta"] = ff.norm_cdf(d1) - (0.0 if cp == "C" else 1.0)
    c["gamma"] = pdf / (fwd * sd)
    c["vega"] = fwd * pdf * math.sqrt(t) / 100.0              # $ per share per vol point
    c["theta"] = -fwd * pdf * iv / (2 * math.sqrt(t)) / 365.0  # $ per share per day
    return c


def prob_above(fwd, level, iv, t):
    """Lognormal chance of finishing above level."""
    sd = iv * math.sqrt(t)
    return float(ff.norm_cdf((math.log(fwd / level) - 0.5 * sd * sd) / sd))


def spreads(ticker, spot, chain, expiry, today, hv, sma, earn, sides=("C", "P"), use_last=False):
    """Every vertical of one expiry that passes the 40% rule on its mid debit."""
    dte = (expiry - today).days
    t = dte / 365.0
    fwd = ff.parity_forward(chain, spot)
    trend = "n/a" if sma is None else ("up" if spot >= sma else "down")
    rows = []
    for cp in sides:
        c = legs(chain, spot, fwd, t, cp, use_last)
        if len(c) < 2:
            continue
        recs = c.to_dict("records")
        if cp == "P":
            recs = recs[::-1]                                  # short leg always further OTM than the long leg
        for i, lg in enumerate(recs):
            if not 0.20 <= abs(lg["delta"]) <= 0.70:
                continue
            for sh in recs[i + 1:]:
                width = abs(sh["strike"] - lg["strike"])
                if width > 0.20 * spot:
                    break
                debit = lg["mid"] - sh["mid"]
                if debit < MIN_DEBIT or debit > MAX_DEBIT * width + 1e-9:
                    continue
                source = "last" if "last" in (lg["source"], sh["source"]) else "mid"
                natural = lg["ask"] - sh["bid"] if source == "mid" else np.nan
                sign = 1 if cp == "C" else -1
                be = lg["strike"] + sign * debit
                iv = (lg["iv"] + sh["iv"]) / 2.0
                above_be = prob_above(fwd, be, iv, t)
                above_max = prob_above(fwd, sh["strike"], iv, t)
                value = np.nan
                if hv:
                    value = float(ff.bs_price(spot, lg["strike"], t, hv, cp)
                                  - ff.bs_price(spot, sh["strike"], t, hv, cp)) / debit
                flag = ff.earnings_flag(earn, today, expiry, None)
                leg_spreads = [x for x in (lg["leg_spread"], sh["leg_spread"]) if pd.notna(x)]
                rows.append({
                    "ticker": ticker, "side": "Call" if cp == "C" else "Put", "spot": round(spot, 2),
                    "expiry": expiry, "dte": dte, "long_strike": lg["strike"], "short_strike": sh["strike"],
                    "width": width, "debit": debit, "debit_pct": 100 * debit / width, "natural_debit": natural,
                    "natural_pct": 100 * natural / width, "max_profit": 100 * (width - debit),
                    "max_loss": 100 * debit, "reward_risk": (width - debit) / debit, "breakeven": be,
                    "be_move_pct": 100 * (be / spot - 1), "be_sigmas": sign * math.log(be / fwd) / (iv * math.sqrt(t)),
                    "long_delta": lg["delta"], "net_delta": lg["delta"] - sh["delta"],
                    "pop": 100 * (above_be if cp == "C" else 1 - above_be),
                    "p_max": 100 * (above_max if cp == "C" else 1 - above_max), "value_vs_debit": value,
                    "net_gamma": lg["gamma"] - sh["gamma"], "theta_day": 100 * (lg["theta"] - sh["theta"]),
                    "net_vega": 100 * (lg["vega"] - sh["vega"]), "long_iv": 100 * lg["iv"],
                    "short_iv": 100 * sh["iv"], "hv30": np.nan if not hv else 100 * hv, "trend": trend,
                    "earnings": "yes" if flag else "", "min_oi": int(min(lg["oi"], sh["oi"])),
                    "max_leg_spread_pct": max(leg_spreads) if leg_spreads else np.nan, "price_source": source})
    return rows


def yf_load(ticker, target, today):
    """(spot, closes, expiry, chain, earnings date) for the expiry nearest the target DTE."""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    hist = tk.history(period="4mo", auto_adjust=False)
    closes = None if hist is None or hist.empty else hist["Close"].astype(float).dropna()
    if closes is None or closes.empty:
        raise ValueError("no price history")
    expiry = pick_expiry([dt.date.fromisoformat(e) for e in (tk.options or [])], today, target)
    if expiry is None:
        raise ValueError(f"no expiry near {target}d")
    oc = tk.option_chain(expiry.isoformat())
    frames = []
    for cp, df in (("C", oc.calls), ("P", oc.puts)):
        if df is None or df.empty:
            continue
        num = lambda col: pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df else 0.0
        frames.append(pd.DataFrame({"strike": df["strike"].astype(float), "cp": cp, "bid": num("bid"),
                                    "ask": num("ask"), "oi": num("openInterest"), "last": num("lastPrice")}))
    if not frames:
        raise ValueError("empty option chain")
    return float(closes.iloc[-1]), closes, expiry, pd.concat(frames, ignore_index=True), ff._earnings_date(tk, today)


def run(tickers, target, sides=("C", "P"), use_last=False, loader=None, progress=None, workers=6, today=None):
    """(all qualifying spreads, {ticker: error}, number of tickers loaded)."""
    loader = loader or yf_load
    today = today or ff.market_today()
    rows, failed, loaded = [], {}, 0

    def one(t):
        spot, closes, expiry, chain, earn = loader(t, target, today)
        sma = float(closes.tail(50).mean()) if len(closes) >= 50 else None
        return spreads(t, spot, chain, expiry, today, ff.realized_vol(closes, 30), sma, earn, sides, use_last)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {t: ex.submit(one, t) for t in tickers}
        for done, (t, fut) in enumerate(futs.items(), 1):
            try:
                rows.extend(fut.result())
                loaded += 1
            except Exception as e:
                failed[t] = str(e)[:120]
            if progress:
                progress(done, len(tickers))
    return pd.DataFrame(rows, columns=COLS), failed, loaded


def select(res, max_debit_pct=40, natural=False, delta=(0.35, 0.60), width_pct=(2.0, 10.0), min_oi=500,
           max_leg_spread=15, no_earn=True, with_trend=False, rank="Value vs debit (realised vol)", per_ticker=1):
    """Apply the filters, keep the best per_ticker spreads of each ticker and side, and rank them."""
    v = res
    cost = v["natural_pct"] if natural else v["debit_pct"]
    w = 100 * v["width"] / v["spot"]
    d = v["long_delta"].abs()
    keep = ((cost <= min(max_debit_pct, 100 * MAX_DEBIT) + 1e-9) & d.between(*delta) & w.between(*width_pct)
            & (v["min_oi"] >= min_oi))
    # rows priced off the last trade have no quote to measure
    keep &= (v["max_leg_spread_pct"] <= max_leg_spread) | (v["price_source"] == "last")
    if no_earn:
        keep &= v["earnings"] == ""
    if with_trend:
        keep &= ((v["side"] == "Call") & (v["trend"] == "up")) | ((v["side"] == "Put") & (v["trend"] == "down"))
    col, ascending = RANKS[rank]
    v = v[keep].sort_values(col, ascending=ascending, na_position="last", kind="stable")
    return v.groupby(["ticker", "side"], sort=False).head(int(per_ticker)).reset_index(drop=True)


def render():
    import screener_tab as dtab  # universe list and ticker parsing, shared with the other screeners

    st.subheader("Debit spread scanner")
    st.caption("Looks for convex call and put debit spreads using Yahoo Finance option chains. Rule: the debit is at "
               "most 40% of the spread width, so maximum profit is at least 1.5x the debit. Candidate list for review, "
               "not trade signals.")
    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
    universe = c1.radio("Universe", dtab.UNIVERSES, horizontal=True, key="ds_universe")
    target = c2.selectbox("Expiry", list(TARGETS), index=1, key="ds_target",
                          help="The listed expiry nearest this many days is used.")
    side = c3.selectbox("Direction", list(SIDES), key="ds_side")
    cap = c4.number_input("Max tickers", 10, 500, 100, key="ds_cap", help="Caps the S&P 500 scan.")
    c5.write("")
    run_it = c5.button("Run screener", key="ds_run")
    use_last = st.checkbox("Use last trade price when there is no bid/ask (after hours, unreliable)", value=False,
                           key="ds_last")
    custom = ""
    if universe == "My tickers":
        custom = st.text_area("Tickers (comma, space or newline separated)", value="SPY, QQQ, NVDA, TSLA",
                              key="ds_tickers")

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
                res, failed, loaded = run(tickers, TARGETS[target], SIDES[side], use_last, progress=cb)
                st.session_state["ds"] = dict(res=res, failed=failed, loaded=loaded, target=target, side=side,
                                              when=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
            except Exception as e:
                st.error(f"Screener failed: {e}")
            bar.empty()

    s = st.session_state.get("ds")
    if s is None:
        st.info("Choose a universe and an expiry, then press Run screener. Run it during market hours for live "
                "bid/ask quotes.")
        _notes()
        return
    res, failed = s["res"], s["failed"]
    st.caption(f"{s['side']}, {s['target']} scanned at {s['when']} | tickers loaded: {s['loaded']} | "
               f"failed: {len(failed)} | spreads passing the 40% rule: {len(res)}")
    if (s["target"], s["side"]) != (target, side):
        st.warning(f"These results are for {s['side']}, {s['target']}. Press Run screener to rescan.")
    if failed:
        st.caption("Failed: " + ", ".join(f"{k} ({v})" for k, v in list(failed.items())[:8])
                   + (" ..." if len(failed) > 8 else ""))
    if res.empty:
        st.info("No spreads found. Outside market hours Yahoo usually returns no bid/ask: run again when the market "
                "is open, or tick the last trade price box.")
        _notes()
        return
    if (res["price_source"] == "last").any():
        st.warning("Rows with price_source = last use old trades. The two legs may have traded hours apart, so the "
                   "debit can be far from what you would pay. Verify before acting.")

    f1, f2, f3, f4 = st.columns(4)
    max_debit = f1.number_input("Max debit % of width", 5, 40, 40, 5, key="ds_maxdebit")
    basis = f2.selectbox("Debit measured at", ["Mid", "Natural (ask - bid)"], key="ds_basis",
                         help="Natural is what you pay crossing both markets.")
    rank = f3.selectbox("Rank by", list(RANKS), key="ds_rank")
    per = f4.number_input("Spreads per ticker and side", 1, 10, 1, key="ds_per")
    g1, g2, g3, g4 = st.columns(4)
    delta = g1.slider("Long leg delta", 0.20, 0.70, (0.35, 0.60), 0.05, key="ds_delta",
                      help="Lower values are cheaper, further out of the money and less likely to pay.")
    width = g2.slider("Width % of spot", 0.5, 20.0, (2.0, 10.0), 0.5, key="ds_width")
    min_oi = g3.number_input("Min OI per leg", 0, 1_000_000, 500, 100, key="ds_oi")
    leg_spread = g4.number_input("Max leg bid/ask % of mid", 1, 100, 15, 1, key="ds_legspread")
    h1, h2 = st.columns(2)
    no_earn = h1.checkbox("Hide spreads with earnings before expiry", value=True, key="ds_noearn")
    with_trend = h2.checkbox("Only with the trend (calls above 50-day average, puts below)", value=False,
                             key="ds_trend")

    view = select(res, max_debit, basis != "Mid", delta, width, min_oi, leg_spread, no_earn, with_trend, rank, per)
    if view.empty:
        st.info("Nothing matches these filters.")
        _notes()
        return
    show = view.copy()
    for c in ("debit", "natural_debit", "breakeven", "reward_risk", "be_sigmas", "long_delta", "net_delta",
              "value_vs_debit"):
        show[c] = show[c].round(2)
    for c in ("debit_pct", "natural_pct", "max_profit", "max_loss", "be_move_pct", "pop", "p_max", "theta_day",
              "net_vega", "long_iv", "short_iv", "hv30", "max_leg_spread_pct"):
        show[c] = show[c].round(1)
    show["net_gamma"] = show["net_gamma"].round(4)
    show = show.rename(columns={"max_profit": "max_profit_$", "max_loss": "max_loss_$", "theta_day": "theta_$_day",
                                "net_vega": "vega_$_pt", "pop": "pop_pct", "p_max": "p_max_pct"})
    st.dataframe(show, hide_index=True)
    st.download_button("Download CSV", show.to_csv(index=False).encode("utf-8"),
                       file_name=f"debit_spreads_{s['target'].replace(' ', '')}.csv", mime="text/csv", key="ds_dl")
    _notes()


def _notes():
    with st.expander("How this is computed and what to trust"):
        st.markdown("**Method.** One expiry per ticker. Every vertical up to 20% of spot wide with a long leg delta of "
                    "0.20 to 0.70 and a mid debit of at least 0.10 and at most 40% of width is collected, then "
                    "filtered. Dollar columns are per contract.")
        st.markdown("**Columns.** reward_risk = (width - debit) / debit. pop_pct and p_max_pct are the market-implied "
                    "(lognormal) chances of finishing past the breakeven and past the short strike. value_vs_debit = "
                    "expected payoff at 30-day realised vol with no drift, divided by the debit: above 1 suggests "
                    "cheap convexity. be_sigmas = breakeven distance in implied standard deviations.")
        st.markdown("**Caveats.** A high reward/risk usually means a low chance of payment. Realised vol looks "
                    "backwards and can be inflated by one past gap. Check live quotes before trading; Yahoo data can "
                    "be delayed or wrong.")
