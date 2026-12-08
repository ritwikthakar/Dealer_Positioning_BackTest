"""Forward factor from the debit paid for one calendar (same strike and type), with its Streamlit UI.

  back price = front mark + debit
  front IV and back IV are solved from those two prices (Black-Scholes with a risk-free rate, no dividends)
  forward vol = sqrt((back IV^2 T2 - front IV^2 T1) / (T2 - T1));  forward factor = front IV / forward vol - 1
"""
import datetime as dt
import math

import numpy as np
import pandas as pd
import streamlit as st

import ff_core as ff


def solve_iv(price, spot, strike, dte, cp, rate):
    """IV of one option price, or None if no volatility between 1% and 500% gives that price."""
    t = dte / 365.0
    grow = math.exp(rate * t)
    iv = ff.implied_vol(np.array([price * grow]), spot * grow, strike, t, cp)[0]
    return None if np.isnan(iv) else float(iv)


def from_debit(debit, front_mark, spot, strike, front_dte, back_dte, cp, rate=0.04):
    """dict(back_price, front_iv, back_iv, fwd_vol, ff, error). cp: 'C' or 'P'. Values are None when unsolvable."""
    out = dict(back_price=front_mark + debit, front_iv=None, back_iv=None, fwd_vol=None, ff=None, error=None)
    if back_dte <= front_dte or front_dte <= 0:
        out["error"] = "The back expiry must be after the front expiry, and the front must not be today."
        return out
    out["front_iv"] = solve_iv(front_mark, spot, strike, front_dte, cp, rate)
    out["back_iv"] = solve_iv(out["back_price"], spot, strike, back_dte, cp, rate)
    if out["front_iv"] is None:
        out["error"] = ("No IV fits the front mark. It is probably at or below intrinsic value, or spot and the option "
                        "quote are from different times.")
    elif out["back_iv"] is None:
        out["error"] = "No IV fits the back price (front mark + debit). Check the debit."
    else:
        out["fwd_vol"] = ff.forward_vol(out["front_iv"], front_dte, out["back_iv"], back_dte)
        if out["fwd_vol"] is None:
            out["error"] = "Negative forward variance at this debit: forward vol and forward factor are undefined."
        else:
            out["ff"] = out["front_iv"] / out["fwd_vol"] - 1
    return out


def max_debit(target_ff, front_mark, spot, strike, front_dte, back_dte, cp, rate=0.04):
    """Highest debit (rounded down to the cent) that still gives forward factor >= target_ff, or None if unsolvable.
    Inverts the formulas: forward vol = front IV / (1 + target), then the back IV and back price that go with it."""
    if back_dte <= front_dte or front_dte <= 0 or target_ff <= -1:
        return None
    iv1 = solve_iv(front_mark, spot, strike, front_dte, cp, rate)
    if iv1 is None:
        return None
    fwd = iv1 / (1 + target_ff)
    iv2 = math.sqrt((fwd * fwd * (back_dte - front_dte) + iv1 * iv1 * front_dte) / back_dte)
    t = back_dte / 365.0
    grow = math.exp(rate * t)
    back_price = float(ff.bs_price(spot * grow, strike, t, iv2, cp)) / grow
    return math.floor((back_price - front_mark) * 100 + 1e-6) / 100


def yf_earnings(ticker, today):
    """Next earnings date, or None when unknown."""
    try:
        import yfinance as yf
        return ff._earnings_date(yf.Ticker(ticker), today)
    except Exception:
        return None


def quote(chain, cp, strike):
    """(mark, source) for one contract: bid/ask mid, else last trade, else (None, 'none')."""
    row = chain[(chain["cp"] == cp) & (chain["strike"] == strike)]
    if row.empty:
        return None, "none"
    r = row.iloc[0]
    if r["bid"] > 0 and r["ask"] >= r["bid"]:
        return float((r["bid"] + r["ask"]) / 2), "mid"
    if r["last"] > 0:
        return float(r["last"]), "last trade"
    return None, "none"


def yf_expiries(ticker, today):
    """(spot, future expiry dates)."""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    hist = tk.history(period="5d", auto_adjust=False)
    closes = None if hist is None or hist.empty else hist["Close"].dropna()
    if closes is None or closes.empty:
        raise ValueError(f"no price history for '{ticker}'. Check the symbol.")
    exps = [e for e in (dt.date.fromisoformat(x) for x in (tk.options or [])) if e > today]
    if len(exps) < 2:
        raise ValueError(f"'{ticker}' needs at least two listed expiries")
    return float(closes.iloc[-1]), exps


def yf_chain(ticker, expiry):
    """Columns: strike, cp, bid, ask, last."""
    import yfinance as yf
    oc = yf.Ticker(ticker).option_chain(expiry.isoformat())
    frames = []
    for cp, df in (("C", oc.calls), ("P", oc.puts)):
        if df is None or df.empty:
            continue
        num = lambda col: pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df else 0.0
        frames.append(pd.DataFrame({"strike": df["strike"].astype(float), "cp": cp, "bid": num("bid"),
                                    "ask": num("ask"), "last": num("lastPrice")}))
    if not frames:
        raise ValueError(f"Yahoo returned no chain for {expiry}")
    return pd.concat(frames, ignore_index=True)


def _max_debit_ui(target, limit, market, debit, earn, back):
    st.metric(f"Max debit for forward factor >= {target:.0%}", "n/a" if limit is None else f"{limit:.2f}")
    if earn is not None and earn <= back:
        st.warning(f"Earnings {earn} falls on or before the back expiry. These IVs are not ex-earnings, so do not rely "
                   "on this max debit.")
    elif earn is None:
        st.caption("Next earnings date unknown (normal for ETFs). Check it before relying on the max debit.")
    if limit is None:
        st.warning("Max debit cannot be calculated: no IV fits the front mark.")
        return
    if limit <= 0:
        st.error("No positive debit reaches the target forward factor for this calendar.")
        return
    for name, value in (("Your debit", debit), ("Yahoo's current debit", market)):
        if value is None or value == 0:
            continue
        if value <= limit + 1e-9:
            st.success(f"{name} {value:.2f} is within the max debit ({limit:.2f}).")
        else:
            st.error(f"{name} {value:.2f} is above the max debit ({limit:.2f}) by {value - limit:.2f}.")


def render():
    st.caption("Pick one calendar and enter the debit you paid (or plan to pay). The back option is valued at front mark "
               "+ debit, which gives the back IV, forward vol and forward factor that the debit implies.")
    with st.form("ffd_form"):
        ticker = st.text_input("Search ticker", key="ffd_ticker", placeholder="e.g. TSM").strip().upper()
        load = st.form_submit_button("Load expiries / refresh quotes")
    today = ff.market_today()
    if load:
        n = st.session_state.get("ffd", {}).get("n", 0) + 1
        st.session_state.pop("ffd", None)
        if not ticker:
            st.warning("Type a ticker first.")
            return
        try:
            spot, exps = yf_expiries(ticker, today)
            st.session_state["ffd"] = dict(ticker=ticker, spot=spot, exps=exps, chains={}, n=n,
                                           earn=yf_earnings(ticker, today))
        except Exception as e:
            st.error(f"Could not load {ticker}: {e}")
            return
    s = st.session_state.get("ffd")
    if s is None:
        st.info("Type a ticker and load its expiries.")
        return

    label = lambda e: f"{e:%b %d, %Y} ({(e - today).days} DTE)"
    # keys carry the ticker and load number so that every default resets on a new load
    k = f"ffd_{s['ticker']}_{s['n']}"
    c1, c2 = st.columns(2)
    exps = [e for e in s["exps"] if e > today]
    front = c1.selectbox("Front expiry", exps[:-1], format_func=label, key=f"{k}_front")
    later = [e for e in exps if e > front]
    back = c2.selectbox("Back expiry", later, format_func=label, key=f"{k}_back_{front}")
    try:
        for e in (front, back):
            if e not in s["chains"]:
                s["chains"][e] = yf_chain(s["ticker"], e)
    except Exception as e:
        st.error(f"Could not load the option chain: {e}")
        return
    fc, bc = s["chains"][front], s["chains"][back]

    c3, c4 = st.columns(2)
    kind = c4.radio("Option type", ["Call", "Put"], horizontal=True, key=f"{k}_type")
    cp = kind[0]
    strikes = sorted(set(fc[fc["cp"] == cp]["strike"]) & set(bc[bc["cp"] == cp]["strike"]))
    if not strikes:
        st.warning("These two expiries share no strikes.")
        return
    atm = min(range(len(strikes)), key=lambda i: abs(strikes[i] - s["spot"]))
    strike = c3.selectbox("Strike (common to both expiries)", strikes, index=atm,
                          format_func=lambda x: f"${x:g}", key=f"{k}_strike_{front}_{back}_{cp}")

    f_mark, f_src = quote(fc, cp, strike)
    b_mark, b_src = quote(bc, cp, strike)
    market = None if f_mark is None or b_mark is None else round(b_mark - f_mark, 2)
    pick = f"{k}_{front}_{back}_{cp}_{strike}"
    d1, d2, d3, d4 = st.columns(4)
    debit = d1.number_input("Debit paid (per share)", -1000.0, 100000.0, market or 0.0, 0.05, format="%.2f",
                            key=f"{pick}_debit", help="3.80 means $380 per one-lot calendar.")
    front_mark = d2.number_input("Front mark", 0.0, 100000.0, round(f_mark or 0.0, 2), 0.05, format="%.2f",
                                 key=f"{pick}_fmark", help="Override with your broker's price if Yahoo is stale.")
    spot = d3.number_input("Stock price", 0.01, 1000000.0, round(s["spot"], 2), 0.05, format="%.2f", key=f"{k}_spot")
    rate = d4.number_input("Risk-free rate %", 0.0, 20.0, 4.0, 0.25, key="ffd_rate") / 100.0
    target = st.number_input("Target forward factor % (for max debit)", -50.0, 500.0, 20.0, 1.0,
                             key="ffd_target") / 100.0

    if market is not None:
        st.caption(f"Yahoo now: front {f_mark:.2f} ({f_src}), back {b_mark:.2f} ({b_src}), debit {market:.2f}.")
    if "mid" != f_src or "mid" != b_src:
        st.warning("No live bid/ask for at least one leg, so a quote may be stale or missing. Check the front mark.")
    if front_mark <= 0:
        st.info("Enter the front mark.")
        return
    legs = (front_mark, spot, strike, (front - today).days, (back - today).days, cp, rate)
    _max_debit_ui(target, max_debit(target, *legs), market, debit, s.get("earn"), back)
    if debit == 0:
        st.info("Enter the debit paid to see its forward volatility and forward factor.")
        return

    r = from_debit(debit, front_mark, spot, strike, (front - today).days, (back - today).days, cp, rate)
    pct = lambda x: "n/a" if x is None else f"{x:.2%}"
    st.markdown(f"**{s['ticker']} {front:%b %d} / {back:%b %d} ${strike:g} {kind.lower()} calendar, "
                f"debit {debit:.2f}**")
    a = st.columns(4)
    a[0].metric("Front IV", pct(r["front_iv"]))
    a[1].metric("Back IV (implied)", pct(r["back_iv"]))
    a[2].metric("Front mark", f"{front_mark:.2f}")
    a[3].metric("Back theoretical", f"{r['back_price']:.2f}")
    b = st.columns(2)
    b[0].metric("Forward volatility", pct(r["fwd_vol"]))
    b[1].metric("Forward factor", "n/a" if r["ff"] is None else f"{r['ff']:+.2%}")
    if r["error"]:
        st.warning(r["error"])
    st.caption("A lower debit means a lower back IV and forward vol, so a higher forward factor. Deep in-the-money "
               "options are sensitive to small price errors; dividends and early exercise are ignored.")
