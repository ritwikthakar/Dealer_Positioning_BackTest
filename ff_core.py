"""Forward factor calculator: every calendar expiry pair of one ticker, ranked by forward factor.
Free yfinance data, numpy/pandas only (no scipy).

  * ATM IV per expiry and option type, solved from the bid/ask MID at the strikes either side of spot. The forward
    price is taken from put-call parity, so rates and dividends do not push call and put IV apart. Falls back to
    Yahoo's own IV when there is no usable mid (flagged in iv_source).
  * Time is in calendar days (DTE / 365).
  * Forward vol = sqrt((IV2^2 T2 - IV1^2 T1) / (T2 - T1)).
  * Forward factor FF = front IV / forward vol - 1. Positive = the front is rich against the forward period
    (sell front, buy back).
  * Negative forward variance has no forward vol and no FF: those pairs are flagged and ranked last, not first.
"""
import datetime as dt
import math

import numpy as np
import pandas as pd

_erf = np.vectorize(math.erf, otypes=[float])
SQRT2 = math.sqrt(2.0)


def norm_cdf(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, float) / SQRT2))


def bs_price(spot, strike, t, iv, cp):
    """Black-Scholes price, zero rates/dividends, vectorised. cp: 'C' or 'P' (scalar or array)."""
    spot, strike = np.asarray(spot, float), np.asarray(strike, float)
    t = np.maximum(np.asarray(t, float), 1e-6)
    iv = np.maximum(np.asarray(iv, float), 1e-6)
    sd = iv * np.sqrt(t)
    d1 = (np.log(spot / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    call = spot * norm_cdf(d1) - strike * norm_cdf(d2)
    put = call - spot + strike
    return np.where(np.asarray(cp) == "C", call, put)


def implied_vol(price, spot, strike, t, cp, lo=0.01, hi=5.0, iters=60):
    """Vectorised bisection. NaN where the price is outside the no-arbitrage range for [lo, hi]."""
    price = np.asarray(price, float)
    n = price.shape
    spot_a, strike_a = np.broadcast_to(spot, n).astype(float), np.broadcast_to(strike, n).astype(float)
    t_a, cp_a = np.broadcast_to(t, n).astype(float), np.broadcast_to(cp, n)
    a, b = np.full(n, lo), np.full(n, hi)
    p_lo, p_hi = bs_price(spot_a, strike_a, t_a, a, cp_a), bs_price(spot_a, strike_a, t_a, b, cp_a)
    ok = np.isfinite(price) & (price >= p_lo) & (price <= p_hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        pm = bs_price(spot_a, strike_a, t_a, m, cp_a)
        up = pm < price
        a, b = np.where(up, m, a), np.where(up, b, m)
    return np.where(ok, 0.5 * (a + b), np.nan)


def realized_vol(closes, n):
    """Annualised close-to-close vol over the last n returns. None if not enough data."""
    c = pd.Series(closes, dtype=float).dropna()
    if len(c) < n + 1:
        return None
    r = np.log(c / c.shift(1)).dropna().tail(n)
    return float(r.std(ddof=1) * math.sqrt(252.0))


def forward_vol(iv1, t1, iv2, t2):
    """Forward vol between t1 and t2 (any time unit). None when the forward variance is negative or inputs missing."""
    if iv1 is None or iv2 is None or t2 <= t1:
        return None
    fv = (iv2 * iv2 * t2 - iv1 * iv1 * t1) / (t2 - t1)
    return None if fv <= 0 else float(math.sqrt(fv))


def earnings_flag(earn_date, today, front_exp, back_exp):
    """'' (none known in window), 'before front' or 'between' (front and back expiries)."""
    if earn_date is None or earn_date < today:
        return ""
    if front_exp is not None and earn_date <= front_exp:
        return "before front"
    if back_exp is not None and earn_date <= back_exp:
        return "between"
    return ""


def parity_forward(chain, spot):
    """Forward price of one expiry from C - P = F - K (discounting ignored) at the strikes nearest spot.
    Returns spot when there are no two-sided call and put quotes, or the answer is implausible."""
    q = chain[(chain["bid"] > 0) & (chain["ask"] > chain["bid"])]
    mid = q.assign(mid=(q["bid"] + q["ask"]) / 2.0).pivot_table(index="strike", columns="cp", values="mid")
    if "C" not in mid or "P" not in mid:
        return float(spot)
    mid = mid.dropna(subset=["C", "P"])
    if mid.empty:
        return float(spot)
    near = mid.iloc[np.argsort(np.abs(mid.index.to_numpy() - spot))[:2]]
    f = float(np.mean(near.index.to_numpy() + near["C"].to_numpy() - near["P"].to_numpy()))
    return f if abs(f / spot - 1) <= 0.05 else float(spot)


def atm_iv(chain, spot, fwd_price, t, cp, max_spread=0.25):
    """ATM IV for one expiry and option type: dict(iv, source, spread_pct, oi) or None.
    chain columns: strike, cp, bid, ask, oi, yiv."""
    c = chain[chain["cp"] == cp]
    strikes = np.sort(c["strike"].unique())
    if len(strikes) == 0:
        return None
    below, above = strikes[strikes <= spot], strikes[strikes >= spot]
    pick = sorted(set(([below[-1]] if len(below) else []) + ([above[0]] if len(above) else [])))
    c = c[c["strike"].isin(pick)].sort_values("strike").copy()
    mid = (c["bid"] + c["ask"]) / 2.0
    spread = (c["ask"] - c["bid"]) / mid.where(mid > 0)
    good = (c["bid"] > 0) & (c["ask"] > c["bid"]) & (spread <= max_spread)
    c["iv"] = np.nan
    if good.any():
        c.loc[good, "iv"] = implied_vol(mid[good].to_numpy(), fwd_price, c.loc[good, "strike"].to_numpy(), t,
                                        c.loc[good, "cp"].to_numpy())
    source = "mid"
    if c["iv"].notna().sum() == 0:
        c["iv"], source = c["yiv"].where(c["yiv"].between(0.03, 3.0)), "yahoo"
    per = c.dropna(subset=["iv"]).groupby("strike")["iv"].mean()
    if per.empty:
        return None
    iv = float(np.interp(spot, per.index.to_numpy(), per.to_numpy()))
    sp = spread[good]
    return {"iv": iv, "source": source, "spread_pct": None if sp.empty else float(100 * sp.mean()),
            "oi": int(c["oi"].sum())}


def term_table(chain, spot, max_spread=0.25):
    """One row per (expiry, option type). chain columns: expiry, dte, strike, cp, bid, ask, oi, yiv."""
    rows = []
    for (exp, dte), g in chain.groupby(["expiry", "dte"]):
        f = parity_forward(g, spot)
        for cp in ("C", "P"):
            a = atm_iv(g, spot, f, dte / 365.0, cp, max_spread)
            if a:
                rows.append({"expiry": exp, "dte": int(dte), "type": "CALL" if cp == "C" else "PUT", **a})
    cols = ["expiry", "dte", "type", "iv", "source", "spread_pct", "oi"]
    return pd.DataFrame(rows, columns=cols).sort_values(["dte", "type"]).reset_index(drop=True)


PAIR_COLS = ["front_exp", "front_dte", "back_exp", "back_dte", "type", "front_iv", "back_iv", "iv_diff_pts",
             "fwd_vol", "ff", "fwd_var_neg", "earnings", "min_oi", "max_spread_pct", "iv_source"]


def pairs(term, today, earn_date=None, min_front=4, max_ratio=3.0, min_gap=1):
    """Every front/back pair of the same option type, highest forward factor first."""
    rows = []
    for typ, g in term.groupby("type"):
        legs = g.sort_values("dte").to_dict("records")
        for i, f in enumerate(legs):
            if f["dte"] < max(min_front, 1):
                continue
            for b in legs[i + 1:]:
                if b["dte"] - f["dte"] < min_gap or b["dte"] / f["dte"] > max_ratio + 1e-9:
                    continue
                fwd = forward_vol(f["iv"], f["dte"], b["iv"], b["dte"])
                spreads = [x for x in (f["spread_pct"], b["spread_pct"]) if pd.notna(x)]
                rows.append({
                    "front_exp": f["expiry"], "front_dte": f["dte"], "back_exp": b["expiry"], "back_dte": b["dte"],
                    "type": typ, "front_iv": f["iv"], "back_iv": b["iv"], "iv_diff_pts": 100 * (f["iv"] - b["iv"]),
                    "fwd_vol": np.nan if fwd is None else fwd, "ff": np.nan if fwd is None else f["iv"] / fwd - 1,
                    "fwd_var_neg": fwd is None,
                    "earnings": earnings_flag(earn_date, today, f["expiry"], b["expiry"]),
                    "min_oi": min(f["oi"], b["oi"]), "max_spread_pct": max(spreads) if spreads else np.nan,
                    "iv_source": "yahoo" if "yahoo" in (f["source"], b["source"]) else "mid",
                })
    df = pd.DataFrame(rows, columns=PAIR_COLS)
    return df.sort_values("ff", ascending=False, na_position="last", kind="stable").reset_index(drop=True)


def market_today():
    """Date in New York: hosted servers run on UTC, which would shift every DTE by one in the evening."""
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo("America/New_York")).date()
    except Exception:
        return dt.date.today()


def _earnings_date(tk, today):
    """Next earnings date from yfinance (None for ETFs or when unknown)."""
    try:
        cal = tk.calendar
        vals = cal.get("Earnings Date") if isinstance(cal, dict) else (
            cal.loc["Earnings Date"].tolist() if cal is not None and "Earnings Date" in getattr(cal, "index", []) else None)
        if not vals:
            return None
        vals = vals if isinstance(vals, (list, tuple)) else [vals]
        ds = sorted(pd.Timestamp(v).date() for v in vals if v is not None)
        ds = [d for d in ds if d >= today]
        return ds[0] if ds else None
    except Exception:
        return None


def yf_data(ticker, max_dte=120, today=None, progress=None):
    """(spot, closes, chain, earnings date, skipped expiries) for all listed expiries up to max_dte."""
    import yfinance as yf
    today = today or market_today()
    tk = yf.Ticker(ticker)
    hist = tk.history(period="3mo", auto_adjust=False)
    closes = None if hist is None or hist.empty else hist["Close"].astype(float).dropna()
    if closes is None or closes.empty:
        raise ValueError(f"no price history for '{ticker}'. Check the symbol.")
    exps = [dt.date.fromisoformat(e) for e in (tk.options or [])]
    exps = [e for e in exps if 0 < (e - today).days <= max_dte]
    if not exps:
        raise ValueError(f"no listed options for '{ticker}' within {max_dte} days")
    frames, skipped = [], []
    for i, e in enumerate(exps):
        try:
            oc = tk.option_chain(e.isoformat())
            for cp, df in (("C", oc.calls), ("P", oc.puts)):
                if df is None or df.empty:
                    continue
                num = lambda col: pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df else 0.0
                frames.append(pd.DataFrame({
                    "expiry": e, "dte": (e - today).days, "strike": df["strike"].astype(float), "cp": cp,
                    "bid": num("bid"), "ask": num("ask"), "oi": num("openInterest"), "yiv": num("impliedVolatility")}))
        except Exception:
            skipped.append(e)
        if progress:
            progress(i + 1, len(exps))
    if not frames:
        raise ValueError("Yahoo returned no option chains (often a rate limit). Try again in a minute.")
    return float(closes.iloc[-1]), closes, pd.concat(frames, ignore_index=True), _earnings_date(tk, today), skipped
