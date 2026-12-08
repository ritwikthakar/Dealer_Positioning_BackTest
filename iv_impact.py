"""Portfolio tab: how front-expiry and back-expiry IV changes affect one trade. Maths plus Streamlit section.

"Front" = option legs at the trade's first expiry, "back" = legs expiring later. Shifts are in vol points (0.05 = 5 pts).
"""
import math

import numpy as np
import pandas as pd
import streamlit as st

import portfolio_core as pc

TODAY_SCENARIOS = [(5, 0), (0, 5), (5, 2), (5, 5), (-5, 0), (0, -5), (-5, -5), (10, 3)]   # (front pts, back pts)
BACK_SHIFTS = [5, 0, -5, -10]


def shifted(legs, first_exp, front=0.0, back=0.0):
    d = legs.copy()
    opt = d["type"].isin(["C", "P"])
    is_front = opt & (d["expiry"] == first_exp)
    d.loc[is_front, "iv"] = np.maximum(d.loc[is_front, "iv"].astype(float) + front, 0.01)
    d.loc[opt & ~is_front, "iv"] = np.maximum(d.loc[opt & ~is_front, "iv"].astype(float) + back, 0.01)
    return d


def change_today(legs, spot, today, first_exp, front, back, r=0.0, q=0.0):
    """$ change in today's model value from shifting the IVs, stock unchanged."""
    base = pc.trade_value(legs, [spot], today, r, q)[0]
    return float(pc.trade_value(shifted(legs, first_exp, front, back), [spot], today, r, q)[0] - base)


def pnl_at_first(legs, cost, grid, first_exp, back=0.0, r=0.0, q=0.0):
    """P&L at the first expiry. Front legs are at intrinsic there, so only the back IV matters."""
    return pc.trade_value(shifted(legs, first_exp, back=back), grid, first_exp, r, q) - cost


def spot_levels(legs, spot):
    """Columns of the grid: the strikes, today's spot and about 10% either side."""
    ks = [float(k) for k in legs.loc[legs["type"].isin(["C", "P"]), "strike"]]
    return sorted(set(round(x, 2) for x in ks + [spot, round(spot * 0.9), round(spot * 1.1)]))


def cushion(legs, cost, spot, first_exp, r=0.0, q=0.0):
    """Back IV shift at which P&L at the first expiry is zero with the stock unchanged.
    (shift, None), or (None, reason). Only defined when every later-expiry leg is long."""
    later = legs[legs["type"].isin(["C", "P"]) & (legs["expiry"] != first_exp)]
    if later.empty:
        return None, "single expiry"
    if (later["qty"] <= 0).any():
        return None, "short back-month legs"
    f = lambda s: float(pnl_at_first(legs, cost, [spot], first_exp, s, r, q)[0])
    lo, hi = 0.01 - float(later["iv"].max()), 3.0
    if f(lo) > 0:
        return None, "always profitable"
    if f(hi) < 0:
        return None, "never profitable"
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if f(mid) > 0 else (mid, hi)
    return (lo + hi) / 2, None


def forward_factors(legs, first_exp, today):
    """One row per calendar (same type and strike: short at the first expiry, long later)."""
    rows = []
    opt = legs[legs["type"].isin(["C", "P"])]
    t1 = (first_exp - pc._date(today)).days
    for f in opt[(opt["expiry"] == first_exp) & (opt["qty"] < 0)].itertuples():
        backs = opt[(opt["type"] == f.type) & (opt["strike"] == f.strike) & (opt["expiry"] > first_exp) & (opt["qty"] > 0)]
        for b in backs.itertuples():
            t2 = (b.expiry - pc._date(today)).days
            var = (b.iv ** 2 * t2 - f.iv ** 2 * t1) / (t2 - t1)
            fwd = math.sqrt(var) if var > 0 else None
            rows.append({"Calendar": f"{f.strike:g} {'call' if f.type == 'C' else 'put'}",
                         "Front IV %": round(100 * f.iv, 1), "Back IV %": round(100 * b.iv, 1),
                         "Forward vol %": None if fwd is None or t1 <= 0 else round(100 * fwd, 1),
                         "Forward factor %": None if fwd is None or t1 <= 0 else round(100 * (f.iv / fwd - 1), 1)})
    return pd.DataFrame(rows)


def render(legs, m, today, r=0.0, q=0.0, key="iv"):
    """legs: resolved legs of ONE trade; m: its analyze_trade() result."""
    first, spot, cost = m["first_exp"], m["spot"], m["cost"]
    if first is None:
        return
    opt = legs[legs["type"].isin(["C", "P"])]
    multi = bool((opt["expiry"] != first).any())
    st.subheader("Impact of IV changes")
    ivs = ", ".join(f"{x.expiry:%d %b} {x.strike:g}{x.type} {x.iv:.1%}" for x in opt.itertuples())
    st.caption(f"Starting IVs: {ivs}. Check these are current; stale IVs make every number below wrong.")

    ff = forward_factors(legs, first, today) if multi else pd.DataFrame()
    if not ff.empty:
        st.markdown("**Forward factor now**")
        st.dataframe(ff, hide_index=True)

    st.markdown("**Today: change in value if IV moves now (stock unchanged)**")
    c1, c2 = st.columns(2)
    front = c1.slider("Front IV change (pts)" if multi else "IV change (pts)", -20, 20, 0, key=f"{key}_front")
    back = c2.slider("Back IV change (pts)", -20, 20, 0, key=f"{key}_back") if multi else 0
    delta = change_today(legs, spot, today, first, front / 100, back / 100, r, q)
    a, b = st.columns(2)
    a.metric("Change from your IV scenario", f"{delta:+,.0f}")
    b.metric("Estimated P&L after it", f"{m['pnl_now'] + delta:+,.0f}")
    scen = TODAY_SCENARIOS if multi else [(5, 0), (-5, 0), (10, 0), (-10, 0)]
    rows = []
    for f, k in scen:
        d = change_today(legs, spot, today, first, f / 100, k / 100, r, q)
        row = {"Front IV pts": f, "Back IV pts": k} if multi else {"IV pts": f}
        rows.append({**row, "Change $": round(d), "Estimated P&L $": round(m["pnl_now"] + d)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    if not multi:
        st.caption("All legs expire together, so IV changes affect today's value but not the P&L at expiry.")
        return
    st.markdown(f"**P&L at {first:%d %b} by stock price and back IV change**")
    levels = spot_levels(legs, spot)
    shifts = sorted(set(BACK_SHIFTS + [back]), reverse=True)
    wide = np.linspace(spot * 0.6, spot * 1.4, 1601)
    grid, bes = [], []
    for s in shifts:
        label = "unchanged" if s == 0 else f"{s:+d} pts"
        pnl = pnl_at_first(legs, cost, levels, first, s / 100, r, q)
        grid.append({"Back IV": label, **{f"${x:g}": int(round(v)) for x, v in zip(levels, pnl)}})
        be = pc.breakevens(wide, pnl_at_first(legs, cost, wide, first, s / 100, r, q))
        bes.append({"Back IV": label, "Breakevens": ", ".join(f"{x:.2f}" for x in be) or "none in +/-40% range"})
    st.dataframe(pd.DataFrame(grid), hide_index=True)
    st.dataframe(pd.DataFrame(bes), hide_index=True)

    shift, why = cushion(legs, cost, spot, first, r, q)
    if shift is not None:
        later = opt[opt["expiry"] != first]
        levels_txt = ", ".join(f"{x.strike:g}{x.type} {max(x.iv + shift, 0.01):.1%}" for x in later.itertuples())
        if shift <= 0:
            st.success(f"Cushion at {spot:.2f}: back IV can fall about {-100 * shift:.1f} pts (to {levels_txt}) "
                       f"before the {first:%d %b} result turns into a loss.")
        else:
            st.warning(f"At {spot:.2f}, back IV must rise about {100 * shift:.1f} pts (to {levels_txt}) to break even "
                       f"on {first:%d %b}.")
    elif why == "always profitable":
        st.success(f"At {spot:.2f} the {first:%d %b} result is positive at any back IV.")
    elif why == "never profitable":
        st.warning(f"At {spot:.2f} the {first:%d %b} result is negative at any plausible back IV.")
    st.caption("Model estimates (Black-Scholes, your rate and dividend yield, no early exercise or bid/ask). On the "
               f"{first:%d %b} expiry the front legs are worth intrinsic value, so only back IV and the stock price "
               "matter. Back IVs are shifted by the same number of points.")
