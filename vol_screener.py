"""Volatility screener on free yfinance data: IV/HV and the forward volatility factor. numpy/pandas only (no scipy).

Per ticker:
  * HV20 / HV30: close-to-close realized vol (log returns, annualised with sqrt(252)).
  * ATM IV per expiry: re-solved from the bid/ask MID with Black-Scholes (Yahoo's own impliedVolatility is stale or
    ~0 outside market hours). Call and put IV are averaged at the two strikes around spot and interpolated to spot.
    Falls back to Yahoo's IV only when no usable mid exists (flagged in iv_source).
  * Constant-maturity IV at the front / back targets (default 30 and 60 days), interpolated in total variance.
  * IV/HV = IV30 / HV30.
  * Forward vol between the two tenors: sigma_fwd = sqrt((s2^2*T2 - s1^2*T1) / (T2 - T1)).
  * Forward factor FF = (s1 - sigma_fwd) / sigma_fwd. High positive FF = the front is rich against the forward period,
    the inverted-term-structure setup that suits calendars (sell front, buy back).
  * The same numbers for the tradeable expiry pair (listed expiries nearest the targets), plus front-minus-back IV in
    vol points, so the result maps onto a real calendar and onto the 4-point / 1-1.5-point rules.
  * Earnings flag: an earnings date on or before the back expiry inflates front IV and fakes a high FF.

Rates and dividends are taken as zero; averaging call and put IV at the money cancels most of that error.
"""
import datetime as dt
import math
from concurrent.futures import ThreadPoolExecutor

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


def atm_iv(exp_chain, spot, t, max_spread=0.25):
    """(atm iv, source, avg ATM spread %, ATM OI) for one expiry.
    exp_chain columns: strike, cp, bid, ask, oi, yiv. Uses the strikes just below and just above spot."""
    c = exp_chain.copy()
    strikes = np.sort(c["strike"].unique())
    if len(strikes) == 0:
        return None, "none", None, 0
    below, above = strikes[strikes <= spot], strikes[strikes >= spot]
    pick = sorted(set(([below[-1]] if len(below) else []) + ([above[0]] if len(above) else [])))
    c = c[c["strike"].isin(pick)].copy()
    mid = (c["bid"] + c["ask"]) / 2.0
    spread = (c["ask"] - c["bid"]) / mid.where(mid > 0)
    good = (c["bid"] > 0) & (c["ask"] > c["bid"]) & (spread <= max_spread)
    c["iv"] = np.nan
    if good.any():
        c.loc[good, "iv"] = implied_vol(mid[good].to_numpy(), spot, c.loc[good, "strike"].to_numpy(), t,
                                        c.loc[good, "cp"].to_numpy())
    source = "mid"
    if c["iv"].notna().sum() == 0:
        yiv = c["yiv"].where(c["yiv"].between(0.03, 3.0))
        if yiv.notna().sum() == 0:
            return None, "none", None, int(c["oi"].sum())
        c["iv"], source = yiv, "yahoo"
    per = c.groupby("strike")["iv"].mean().dropna()
    if per.empty:
        return None, "none", None, int(c["oi"].sum())
    if len(per) == 1 or per.index[0] == per.index[-1]:
        iv = float(per.iloc[0])
    else:
        k0, k1 = per.index[0], per.index[-1]
        w = (spot - k0) / (k1 - k0)
        iv = float(per.iloc[0] * (1 - w) + per.iloc[-1] * w)
    sp = spread[good]
    return iv, source, (None if sp.empty else float(100.0 * sp.mean())), int(c["oi"].sum())


def interp_iv(term, target_dte):
    """Constant-maturity IV at target_dte by linear interpolation in total variance between the bracketing expiries.
    term: DataFrame with dte, iv (sorted). Exact match allowed. None when the target is not bracketed."""
    t = term.dropna(subset=["iv"]).sort_values("dte")
    if t.empty:
        return None
    exact = t[t["dte"] == target_dte]
    if not exact.empty:
        return float(exact["iv"].iloc[0])
    lo, hi = t[t["dte"] < target_dte], t[t["dte"] > target_dte]
    if lo.empty or hi.empty:
        return None
    d1, v1 = float(lo["dte"].iloc[-1]), float(lo["iv"].iloc[-1])
    d2, v2 = float(hi["dte"].iloc[0]), float(hi["iv"].iloc[0])
    w1, w2 = v1 * v1 * d1, v2 * v2 * d2
    w = w1 + (w2 - w1) * (target_dte - d1) / (d2 - d1)
    return float(math.sqrt(max(w, 0.0) / target_dte))


def forward_vol(iv1, t1, iv2, t2):
    """Forward vol between t1 and t2 (any time unit). None when the forward variance is negative or inputs missing."""
    if iv1 is None or iv2 is None or t2 <= t1:
        return None
    fv = (iv2 * iv2 * t2 - iv1 * iv1 * t1) / (t2 - t1)
    return None if fv <= 0 else float(math.sqrt(fv))


FF_CAP = 5.0   # reported when the forward variance is negative (front so rich the implied forward is below zero)


def forward_factor(iv1, fwd, iv2=None):
    """(iv1 - fwd) / fwd. If fwd is None but the curve is inverted (iv1 > iv2), the forward variance is negative:
    return FF_CAP, the extreme end of the signal (nearly always an event such as earnings in the front month)."""
    if iv1 is None:
        return None
    if fwd is None or fwd <= 0:
        return FF_CAP if (iv2 is not None and iv1 > iv2) else None
    return float(min((iv1 - fwd) / fwd, FF_CAP))


def needed_expiries(dtes, targets, min_dte=5):
    """Smallest set of listed expiries that brackets each target (and contains the nearest one to it)."""
    d = sorted(x for x in dtes if x >= min_dte)
    keep = set()
    for tg in targets:
        lo = [x for x in d if x <= tg]
        hi = [x for x in d if x >= tg]
        if lo:
            keep.add(lo[-1])
        if hi:
            keep.add(hi[0])
    return sorted(keep)


def nearest(term, target):
    t = term.dropna(subset=["iv"])
    if t.empty:
        return None
    return t.iloc[(t["dte"] - target).abs().argsort().iloc[0]]


def earnings_flag(earn_date, today, front_exp, back_exp):
    """'' (none known in window), 'before front' or 'between' (front and back expiries)."""
    if earn_date is None or earn_date < today:
        return ""
    if front_exp is not None and earn_date <= front_exp:
        return "before front"
    if back_exp is not None and earn_date <= back_exp:
        return "between"
    return ""


def signals(row, ff_min=0.20, rich=1.30, cheap=0.80):
    out = []
    ff = row.get("ff_pair") if row.get("ff_pair") is not None else row.get("ff")
    if ff is not None and ff >= ff_min:
        out.append("Calendar (earnings!)" if row.get("earnings") else "Calendar")
    ih = row.get("iv_hv")
    if ih is not None:
        if ih >= rich:
            out.append("Premium rich")
        elif ih <= cheap:
            out.append("Premium cheap")
    if ff is not None and ff <= -ff_min:
        out.append("Contango steep")
    return ", ".join(out)


# Index / broad ETFs use the looser calendar rule (front-minus-back IV >= 1 pt instead of 4 pts for single stocks).
INDEX_ETFS = set("SPY QQQ IWM DIA TLT GLD SLV XLF XLE XLK XLV XLY XLP XLI XLU SMH ARKK SPX XSP NDX RUT VXX".split())


def strategy_hint(row, ff_min=0.20, rich=1.30, cheap=0.80, diff_stock=4.0, diff_index=1.0):
    """(strategy, hint) from the forward factor x IV/HV grid, with earnings / event overrides.
    FF high = front rich vs forward; flat = |FF| < ff_min; contango = FF <= -ff_min."""
    if row.get("earnings"):
        return "Earnings", f"Earnings {row['earnings']} expiry: front IV holds the event. Treat as an earnings trade, not a core calendar."
    ff = row.get("ff_pair") if row.get("ff_pair") is not None else row.get("ff")
    ih = row.get("iv_hv")
    if ff is None or ih is None:
        return "No data", "Missing forward factor or IV/HV."
    vol = "rich" if ih >= rich else ("cheap" if ih <= cheap else "fair")
    curve = "high" if ff >= ff_min else ("contango" if ff <= -ff_min else "flat")
    if curve == "high" and row.get("fwd_var_neg"):
        return "Event check", "Negative forward variance: an event is priced into the front. Check news before any calendar."
    if curve == "high":
        need = diff_index if row.get("ticker") in INDEX_ETFS else diff_stock
        d = row.get("iv_diff_pts")
        rule = "" if d is None or d >= need else f" Front-back IV {d:.1f} pts is below your {need:g}-pt rule."
        if vol == "cheap":
            return "Calendar risky", ("Front rich vs back, but the stock is moving more than options price; the short front "
                                      "leg is exposed. Skip, or go small / double calendar." + rule)
        best = " (best case: front rich in absolute terms too)" if vol == "rich" else ""
        return ("Calendar" if not rule else "Calendar (weak)"), f"Sell rich front / buy back{best}." + rule
    if curve == "flat":
        if vol == "rich":
            return "Short premium", "Iron condor / credit spreads (defined risk); watch for realized vol catching up."
        if vol == "cheap":
            return "Long gamma", "Long options / debit spreads ahead of a move."
        return "Stay out", "No volatility edge."
    if vol == "rich":
        return "Short premium", "Contango + rich IV: sell front-month premium (condor / credit spreads)."
    if vol == "cheap":
        return "Long vol", "Long options / debit spreads; a vega calendar only if IV rank is also low (check OptionCharts)."
    return "Stay out", "Contango with fair IV: vega calendar only if IV rank is low; otherwise no edge."


def scan(ticker, spot, closes, chain, today, earn_date=None, front=30, back=60, max_spread=0.25,
         ff_min=0.20, rich=1.30, cheap=0.80):
    """One result row plus the per-expiry term table. chain columns: expiry (date), dte, strike, cp, bid, ask, oi, yiv."""
    rows = []
    for (exp, dte), g in chain.groupby(["expiry", "dte"]):
        iv, src, spr, oi = atm_iv(g, spot, dte / 365.0, max_spread)
        rows.append({"expiry": exp, "dte": int(dte), "iv": iv, "iv_source": src, "spread_pct": spr, "atm_oi": oi})
    term = pd.DataFrame(rows).sort_values("dte").reset_index(drop=True)
    if term.empty or term["iv"].notna().sum() == 0:
        raise ValueError("no usable ATM quotes")
    hv20, hv30 = realized_vol(closes, 20), realized_vol(closes, 30)
    iv1, iv2 = interp_iv(term, front), interp_iv(term, back)
    fwd = forward_vol(iv1, front, iv2, back)
    ff = forward_factor(iv1, fwd, iv2)
    f_row, b_row = nearest(term, front), nearest(term, back)
    ff_pair = fwd_pair = diff_pts = None
    if f_row is not None and b_row is not None and b_row["dte"] > f_row["dte"]:
        fwd_pair = forward_vol(f_row["iv"], f_row["dte"], b_row["iv"], b_row["dte"])
        ff_pair = forward_factor(f_row["iv"], fwd_pair, b_row["iv"])
        diff_pts = 100.0 * (f_row["iv"] - b_row["iv"])
    else:
        b_row = None                     # front and back resolved to the same expiry: no tradeable pair
    used = term.dropna(subset=["iv"])
    r = lambda x, n=3: None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)
    row = {
        "ticker": ticker, "spot": round(float(spot), 2),
        "hv20": r(hv20), "hv30": r(hv30), "iv30": r(iv1), "iv60": r(iv2),
        "iv_hv": r(iv1 / hv30) if iv1 and hv30 else None,
        "fwd_vol": r(fwd), "ff": r(ff),
        "fwd_var_neg": bool(ff == FF_CAP or ff_pair == FF_CAP),
        "front_exp": None if f_row is None else str(f_row["expiry"]),
        "back_exp": None if b_row is None else str(b_row["expiry"]),
        "front_iv": None if f_row is None else r(f_row["iv"]),
        "back_iv": None if b_row is None else r(b_row["iv"]),
        "iv_diff_pts": r(diff_pts, 2), "ff_pair": r(ff_pair),
        "earnings": earnings_flag(earn_date, today, None if f_row is None else f_row["expiry"],
                                  None if b_row is None else b_row["expiry"]),
        "earn_date": None if earn_date is None else str(earn_date),
        "atm_spread_pct": r(used["spread_pct"].dropna().mean(), 1) if used["spread_pct"].notna().any() else None,
        "atm_oi": int(used["atm_oi"].sum()),
        "iv_source": "yahoo" if (used["iv_source"] == "yahoo").any() else "mid",
    }
    row["signal"] = signals(row, ff_min, rich, cheap)
    row["strategy"], row["strategy_hint"] = strategy_hint(row, ff_min, rich, cheap)
    return row, term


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


def yf_data(ticker, front=30, back=60, today=None, min_dte=5):
    """(spot, closes, chain, earnings date) from yfinance, fetching only the expiries that bracket the targets."""
    import yfinance as yf
    today = today or dt.date.today()
    tk = yf.Ticker(ticker)
    hist = tk.history(period="3mo", auto_adjust=False)
    if hist is None or hist.empty:
        raise ValueError("no price history")
    closes = hist["Close"].astype(float)
    spot = float(closes.iloc[-1])
    exps = {(dt.date.fromisoformat(e) - today).days: dt.date.fromisoformat(e) for e in (tk.options or [])}
    keep = needed_expiries(exps.keys(), [front, back], min_dte)
    if not keep:
        raise ValueError("no listed options")
    frames = []
    for dte in keep:
        e = exps[dte]
        oc = tk.option_chain(e.isoformat())
        for cp, df in (("C", oc.calls), ("P", oc.puts)):
            if df is None or df.empty:
                continue
            num = lambda col: pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df else 0.0
            frames.append(pd.DataFrame({"expiry": e, "dte": dte, "strike": df["strike"].astype(float), "cp": cp,
                                        "bid": num("bid"), "ask": num("ask"), "oi": num("openInterest"),
                                        "yiv": num("impliedVolatility")}))
    if not frames:
        raise ValueError("empty option chains")
    return spot, closes, pd.concat(frames, ignore_index=True), _earnings_date(tk, today)


def run(tickers, front=30, back=60, max_spread=0.25, ff_min=0.20, rich=1.30, cheap=0.80,
        loader=None, progress=None, workers=4, today=None):
    """Scan tickers. Returns (results sorted by forward factor descending, {ticker: term table}, {ticker: error})."""
    loader = loader or yf_data
    today = today or dt.date.today()
    rows, terms, failed = [], {}, {}

    def one(t):
        spot, closes, chain, earn = loader(t, front, back, today)
        return scan(t, spot, closes, chain, today, earn, front, back, max_spread, ff_min, rich, cheap)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {t: ex.submit(one, t) for t in tickers}
        for t, f in futs.items():
            try:
                row, term = f.result()
                rows.append(row)
                terms[t] = term
            except Exception as e:
                failed[t] = str(e)[:120]
            done += 1
            if progress:
                progress(done, len(tickers))
    df = pd.DataFrame(rows)
    if not df.empty:
        key = df["ff_pair"].where(df["ff_pair"].notna(), df["ff"])
        df = df.assign(_k=key).sort_values("_k", ascending=False, na_position="last").drop(columns="_k").reset_index(drop=True)
    return df, terms, failed
