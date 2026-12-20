"""Portfolio tab: is the selected trade being hurt by delta or by vega, and what are the ways to hedge it.

diagnose() stress-tests the trade today (full repricing, no Greek approximation):
  * delta side: the spot moves up / down by a fraction of the first-expiry expected move (default 1/3, the same
    "re-check" distance the advisor uses). Gamma is included because the trade is repriced, not extrapolated.
  * vega side: parallel IV shifts of +/- N points and, for multi-expiry trades, front-up / back-down shifts.
Whichever side loses more (in $) is the bigger threat; within 25% of each other counts as both.

delta_hedges() / vega_hedges() then size 4-5 alternatives each with Black-Scholes (flat IV per expiry, no skew,
mid prices, American exercise ignored). They are a menu to price against real quotes, not an order ticket.

Conventions match portfolio_core: qty signed contracts, 100 shares per contract, delta in shares, vega $ per vol
point, theta $ per calendar day, cost > 0 is a debit you pay and cost < 0 is a credit you receive.
"""
import math

import numpy as np
import pandas as pd

import iv_impact as ivi
import portfolio_core as pc

MULT = pc.MULT
MOVE_FRAC = 1.0 / 3.0       # spot stress = this fraction of the first-expiry expected move
IV_PTS = 5.0                # IV stress in vol points
DOMINANCE = 1.25            # one side "wins" when its worst loss is this many times the other's
MATERIAL = 0.05             # both worst losses under this share of the amount at risk = neither matters
N_MAX = 25                  # most contracts a single hedge line may use
INDEX_UNDERLYINGS = {"SPY", "QQQ", "IWM", "DIA", "SPX", "NDX", "XSP", "RUT"}


# ------------------------------------------------------------------------------------------------ diagnosis
def diagnose(legs, m, today, r=0.0, q=0.0, move_frac=MOVE_FRAC, iv_pts=IV_PTS):
    """legs: resolved legs of ONE trade; m: its analyze_trade() / evaluate_trade() result."""
    spot, first = m["spot"], m["first_exp"]
    em = m["em_first"] or 0.0
    move = max(move_frac * em, 0.002 * spot)
    v = pc.trade_value(legs, [spot - move, spot, spot + move], today, r, q)
    d_dn, d_up = float(v[0] - v[1]), float(v[2] - v[1])
    delta_risk = max(0.0, -min(d_dn, d_up))

    multi = False
    if first is not None:
        opt = legs[legs["type"].isin(["C", "P"])]
        multi = bool((opt["expiry"] != first).any())
    pts = iv_pts / 100.0
    scen = [("IV +%g pts (all expiries)" % iv_pts, pts, pts), ("IV -%g pts (all expiries)" % iv_pts, -pts, -pts)]
    if multi:
        scen += [("Front IV +%g pts only" % iv_pts, pts, 0.0), ("Back IV -%g pts only" % iv_pts, 0.0, -pts)]
    vol = []
    for label, f, b in scen:
        vol.append((label, ivi.change_today(legs, spot, today, first, f, b, r, q) if first is not None else 0.0))
    worst_vol = min(vol, key=lambda x: x[1])
    vega_risk = max(0.0, -worst_vol[1])

    risk = max(float(m["risk"]), 1.0)
    mx = max(delta_risk, vega_risk)
    if mx < MATERIAL * risk:
        primary = "neither"
    elif delta_risk >= DOMINANCE * vega_risk:
        primary = "delta"
    elif vega_risk >= DOMINANCE * delta_risk:
        primary = "vega"
    else:
        primary = "both"

    pnl_first = m.get("pnl_first")
    in_profit = (float(np.interp(spot, m["grid"], pnl_first)) > 0) if pnl_first is not None else None
    hurt_now = m["pnl_now"] < 0 or in_profit is False
    gk = m["greeks"]
    worst_dir = "down" if d_dn < d_up else "up"
    return {
        "primary": primary, "hurt_now": hurt_now, "in_profit": in_profit, "multi": multi,
        "delta_sh": gk["delta"], "dollar_delta": m["dollar_delta"], "vega": gk["vega"], "theta": gk["theta"], "gamma": gk["gamma"],
        "move": move, "move_frac": move_frac, "d_dn": d_dn, "d_up": d_up, "worst_dir": worst_dir, "delta_risk": delta_risk,
        "vol": vol, "worst_vol": worst_vol, "vega_risk": vega_risk, "risk": risk,
        "delta_pct": 100.0 * delta_risk / risk, "vega_pct": 100.0 * vega_risk / risk,
    }


def explain(d, und="the stock"):
    """Plain-English lines for the diagnosis."""
    out = []
    side = "short" if d["delta_sh"] < 0 else "long"
    hurts = "rising" if d["delta_sh"] < 0 else "falling"
    out.append(f"Delta: net {side} {abs(d['delta_sh']):,.1f} shares, so {und} {hurts} costs about "
               f"${abs(d['dollar_delta']) / 100:,.0f} per 1% (before gamma). A ${d['move']:,.2f} move {d['worst_dir']} "
               f"({d['move_frac']:.0%} of the expected move) is worth {_m(d['d_dn'] if d['worst_dir'] == 'down' else d['d_up'])} "
               f"({d['delta_pct']:.0f}% of the amount at risk).")
    vside = "long" if d["vega"] > 0 else "short"
    vh = "falls" if d["vega"] > 0 else "rises"
    out.append(f"Vega: net {vside} {abs(d['vega']):,.1f} $/vol pt, so it loses when IV {vh}. Worst case tested: "
               f"{d['worst_vol'][0]} = {_m(d['worst_vol'][1])} ({d['vega_pct']:.0f}% of the amount at risk).")
    if d["hurt_now"]:
        why = "P&L is negative" if d["in_profit"] is not False else "spot is outside the profit range at the first expiry"
        out.append(f"Status: already under pressure ({why}); the larger exposure is the one to hedge first.")
    else:
        out.append("Status: not losing yet; these are exposures to hedge before they bite, not damage already done.")
    return out


def _m(x):
    return "$0" if round(x) == 0 else (f"-${abs(x):,.0f}" if x < 0 else f"+${x:,.0f}")


# --------------------------------------------------------------------------------------------- pricing helpers
def _iv_for(legs, expiry):
    opt = legs[legs["type"].isin(["C", "P"])]
    if opt.empty:
        return 0.25
    same = opt[opt["expiry"] == expiry]
    if not same.empty:
        return float(same["iv"].mean())
    i = opt["expiry"].map(lambda e: abs((e - expiry).days)).idxmin()
    return float(opt.loc[i, "iv"])


def _combo(spec, spot, today, iv_of, r, q):
    """Greeks and cost of ONE set of (qty, kind, strike, expiry) legs, all x100 shares."""
    out = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "cost": 0.0}
    for qty, kind, strike, exp in spec:
        t, iv = pc.years(exp, today), iv_of(exp)
        g = pc.bs_greeks(kind, spot, strike, t, iv, r, q)
        for k in ("delta", "gamma", "theta", "vega"):
            out[k] += qty * MULT * g[k]
        out["cost"] += qty * MULT * float(pc.option_value(kind, spot, strike, t, iv, r, q))
    return out


def _greeks(df, spot, today, r, q):
    g = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    for row in df.itertuples():
        t = pc.years(row.expiry, today) if row.type != "S" else 0.0
        x = pc.bs_greeks(row.type, spot, row.strike, t, row.iv, r, q)
        for k in g:
            g[k] += row.qty * row.mult * x[k]
    return g


def _pick(cands, key, target, n_max=N_MAX):
    """Best (spec, combo, n): n sets of a candidate whose `key` Greek lands closest to `target` (signed).
    Closeness is bucketed to 10% so that, among near-equal fits, fewer contracts and a smaller outlay win."""
    best = None
    for spec in cands:
        c = spec[1]
        per = c[key]
        if abs(per) < 1e-6 or per * target <= 0:
            continue
        n = int(min(max(round(target / per), 1), n_max))
        resid = abs(n * per - target) / abs(target)
        score = (round(resid, 1), n, abs(c["cost"]))
        if best is None or score < best[0]:
            best = (score, spec[0], c, n)
    return None if best is None else (best[1], best[2], best[3])


def _text(spec, n):
    return " / ".join(f"{'Buy' if qty > 0 else 'Sell'} {int(round(n * abs(qty)))} {exp:%d %b} {strike:g}{kind}"
                      for qty, kind, strike, exp in spec)


def _row(name, trade, n, c, base, max_risk, note):
    after = {k: base[k] + n * c[k] for k in ("delta", "vega", "theta")}
    flips = [lab for k, lab in (("delta", "delta"), ("vega", "vega")) if base[k] * after[k] < 0 and abs(after[k]) >= 0.25 * abs(base[k])]
    if flips:                                # the smallest size available is bigger than the exposure
        note += f" Overshoots: one set is bigger than the exposure, so net {' and '.join(flips)} flips sign."
    return {"Option": name, "Trade": trade, "Sets": n,
            "Delta after (sh)": round(after["delta"], 1), "Vega after ($/pt)": round(after["vega"], 1),
            "Theta after ($/day)": round(after["theta"], 2),
            "Cost $": round(n * c["cost"]), "Max risk $": max_risk, "Note": note}


def _strikes(spot, step, lo=0.88, hi=1.12):
    a, b = pc.round_strike(spot * lo, step), pc.round_strike(spot * hi, step)
    return [round(a + i * step, 4) for i in range(int(round((b - a) / step)) + 1)]


def _width(spot, step):
    return max(step, pc.round_strike(spot * 0.012, step))


def default_hedge_expiry(m):
    return m["first_exp"] if (m["dte_first"] or 0) >= 5 else m["last_exp"]


def long_dated_expiry(m):
    return pc.next_weekday(m["last_exp"], 4, 14)


def _em_to(spot, iv, exp, today):
    return spot * iv * math.sqrt(max(pc.years(exp, today), 1 / 365.0))


def _units(legs):
    opt = legs[legs["type"].isin(["C", "P"])]
    return float(opt["qty"].abs().max()) if not opt.empty else 1.0


def _cands(specs, spot, today, iv_of, r, q):
    return [(s, _combo(s, spot, today, iv_of, r, q)) for s in specs]


def _recenter(legs, m, today, r, q, step, base):
    """Slide every option strike so the short strikes sit at the money: close at the marks, re-open at model prices."""
    opt = legs[legs["type"].isin(["C", "P"])]
    if opt.empty:
        return None
    spot = m["spot"]
    shorts = opt[(opt["qty"] < 0) & (opt["expiry"] == m["first_exp"])]
    anchor = float((shorts if not shorts.empty else opt)["strike"].mean())
    shift = pc.round_strike(spot, step) - anchor
    if abs(shift) < step:
        return None
    new = legs.copy()
    o = new["type"].isin(["C", "P"])
    new.loc[o, "strike"] = [pc.round_strike(k + shift, step) for k in new.loc[o, "strike"]]
    cost = 0.0
    for a, b in zip(legs[o].itertuples(), new[o].itertuples()):
        px = float(pc.option_value(b.type, spot, b.strike, pc.years(b.expiry, today), b.iv, r, q))
        cost += b.qty * b.mult * (px - a.mark_eff)
    g = _greeks(new, spot, today, r, q)
    ks = ", ".join(f"{k:g}" for k in sorted(set(new.loc[o, "strike"])))
    return _row("Re-centre the structure", f"Close all legs, re-open the same expiries at strikes {ks} (shift {shift:+g})", 1,
                {**{k: g[k] - base[k] for k in ("delta", "gamma", "theta", "vega")}, "cost": cost}, base,
                "debit paid", "Resets delta by moving the profit zone to spot; costs the roll debit and any bid/ask on 2x the legs.")


def _roll_long_nearer(legs, m, today, r, q, base):
    opt = legs[legs["type"].isin(["C", "P"])]
    first, last = m["first_exp"], m["last_exp"]
    if opt.empty or (last - first).days < 4:
        return None
    new_exp = pc.next_weekday(first, 4, max(2, (last - first).days // 2))
    if not (first < new_exp < last):
        return None
    mask = legs["type"].isin(["C", "P"]) & (legs["qty"] > 0) & (legs["expiry"] > first)
    if not mask.any():
        return None
    new = legs.copy()
    new.loc[mask, "expiry"] = new_exp
    iv_new = _iv_for(legs, new_exp)
    new.loc[mask, "iv"] = iv_new
    cost = 0.0
    for a, b in zip(legs[mask].itertuples(), new[mask].itertuples()):
        px = float(pc.option_value(b.type, m["spot"], b.strike, pc.years(new_exp, today), iv_new, r, q))
        cost += b.qty * b.mult * (px - a.mark_eff)
    g = _greeks(new, m["spot"], today, r, q)
    return _row("Roll the long leg nearer", f"Sell the {last:%d %b} long leg(s), buy the same strike(s) at {new_exp:%d %b}", 1,
                {**{k: g[k] - base[k] for k in ("delta", "gamma", "theta", "vega")}, "cost": cost}, base, "debit paid",
                "Vega scales with the square root of time, so a nearer long leg cuts vega (and costs theta / time value).")


def _trim(legs, m, frac, base):
    units = _units(legs)
    k = max(1, int(round(frac * units))) if units >= 2 else 1
    f = max(units - k, 0.0) / units
    c = {key: -(1 - f) * base[key] for key in ("delta", "gamma", "theta", "vega")}
    c["cost"] = -(1 - f) * m["value_now"]
    note = ("Scales every Greek down together and locks the current P&L on that share." if units >= 2 else
            "Only 1 set is open, so trimming means closing it: that is the BOOK PROFIT / CUT LOSS call, not a hedge.")
    return _row("Trim the position", f"Close {k} of {units:g} set(s)", 1, c, base, "n/a", note)


# --------------------------------------------------------------------------------------------- delta hedges
def delta_hedges(legs, m, today, r=0.0, q=0.0, frac=1.0, h_exp=None, step=None):
    """Up to five ways to take `frac` of the trade's net delta out. Returns a list of row dicts."""
    spot, base = m["spot"], m["greeks"]
    step = step or pc.default_step(spot)
    target = -frac * base["delta"]
    if abs(target) < 0.5:
        return []
    h_exp = h_exp or default_hedge_expiry(m)
    iv_of = lambda e: _iv_for(legs, e)
    s, w, ks = (1 if target > 0 else -1), _width(spot, step), _strikes(spot, step)
    rows = []

    n_sh = int(round(target))
    if n_sh:
        c = {"delta": 1.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "cost": spot}
        row = _row("Buy shares" if n_sh > 0 else "Short shares", f"{'Buy' if n_sh > 0 else 'Short'} {abs(n_sh)} shares", n_sh, c, base,
                   "stock risk", "Zero vega and no decay, but it ties up capital" + (" and needs margin to short" if n_sh < 0 else "") +
                   " and the hedge goes stale: this trade's delta changes with the stock, so re-hedge after moves.")
        rows.append(row)

    kind = "C" if s > 0 else "P"
    single = _pick(_cands([[(1, kind, k, h_exp)] for k in ks], spot, today, iv_of, r, q), "delta", target)
    if single:
        spec, c, n = single
        rows.append(_row(f"Buy a {'call' if s > 0 else 'put'}", _text(spec, n), n, c, base, round(n * c["cost"]),
                         "Defined risk and cheap per delta point, but it adds long vega and theta decay; re-hedge as the delta drifts."))

    if s > 0:
        deb = [[(1, "C", k, h_exp), (-1, "C", k + w, h_exp)] for k in ks]
        cred = [[(-1, "P", k + w, h_exp), (1, "P", k, h_exp)] for k in ks]
        dn, cn = "Bull call spread (debit)", "Bull put spread (credit)"
    else:
        deb = [[(1, "P", k, h_exp), (-1, "P", k - w, h_exp)] for k in ks]
        cred = [[(-1, "C", k, h_exp), (1, "C", k + w, h_exp)] for k in ks]
        dn, cn = "Bear put spread (debit)", "Bear call spread (credit)"
    pick = _pick(_cands(deb, spot, today, iv_of, r, q), "delta", target)
    if pick:
        spec, c, n = pick
        rows.append(_row(dn, _text(spec, n), n, c, base, round(n * c["cost"]),
                         f"Defined risk with almost no vega change (the legs offset), so it fixes delta without adding vol risk. ${w:g} wide."))
    pick = _pick(_cands(cred, spot, today, iv_of, r, q), "delta", target)
    if pick:
        spec, c, n = pick
        rows.append(_row(cn, _text(spec, n), n, c, base, round(n * (w * MULT + c["cost"])),
                         "Collects premium and is short vega, which helps if the trade is long vega (calendars). Max risk is the width minus the credit."))

    rc = _recenter(legs, m, today, r, q, step, base)
    if rc:
        rows.append(rc)
    return rows[:5]


# ---------------------------------------------------------------------------------------------- vega hedges
def vega_hedges(legs, m, today, r=0.0, q=0.0, frac=0.5, h_exp=None, step=None):
    """Up to five ways to take `frac` of the trade's net vega out (long vega) or to add vega back (short vega)."""
    spot, base = m["spot"], m["greeks"]
    step = step or pc.default_step(spot)
    V = base["vega"]
    if abs(V) < 0.5:
        return []
    target = -frac * V
    h_exp = h_exp or default_hedge_expiry(m)
    iv_of = lambda e: _iv_for(legs, e)
    w, ks = _width(spot, step), _strikes(spot, step)
    near = [k for k in ks if abs(k / spot - 1) <= 0.06]
    atm = [k for k in ks if abs(k / spot - 1) <= 0.005] or [pc.round_strike(spot, step)]   # straddles / calendars stay at the money
    rows = []

    if V > 0:                                      # long vega: sell volatility
        em = _em_to(spot, iv_of(h_exp), h_exp, today)
        put_side = base["delta"] <= 0              # net short delta: a put credit spread also adds the delta you want
        if put_side:
            specs = [[(-1, "P", k + w, h_exp), (1, "P", k, h_exp)] for k in ks]
            name = "Bull put spread (credit)"
        else:
            specs = [[(-1, "C", k, h_exp), (1, "C", k + w, h_exp)] for k in ks]
            name = "Bear call spread (credit)"
        pick = _pick(_cands(specs, spot, today, iv_of, r, q), "vega", target)
        if pick:
            spec, c, n = pick
            rows.append(_row(name, _text(spec, n), n, c, base, round(n * (w * MULT + c["cost"])),
                             "Short vega with defined risk, on the side that also pushes delta toward flat. Adds short gamma near the strikes."))
        ic = []
        for mult in (0.6, 0.8, 1.0, 1.3):
            kp, kc = pc.round_strike(spot - mult * em, step), pc.round_strike(spot + mult * em, step)
            ic.append([(-1, "P", kp, h_exp), (1, "P", kp - w, h_exp), (-1, "C", kc, h_exp), (1, "C", kc + w, h_exp)])
        pick = _pick(_cands(ic, spot, today, iv_of, r, q), "vega", target)
        if pick:
            spec, c, n = pick
            rows.append(_row("Iron condor (credit)", _text(spec, n), n, c, base, round(n * (w * MULT + c["cost"])),
                             "Short vega and roughly delta-neutral, defined risk. Short strikes sit about 0.6-1.3 expected moves out."))
        rl = _roll_long_nearer(legs, m, today, r, q, base)
        if rl:
            rows.append(rl)
        rows.append(_trim(legs, m, frac, base))
        sg = [[(-1, "P", pc.round_strike(spot - mult * em, step), h_exp), (-1, "C", pc.round_strike(spot + mult * em, step), h_exp)]
              for mult in (0.8, 1.0, 1.3)]
        pick = _pick(_cands(sg, spot, today, iv_of, r, q), "vega", target)
        if pick:
            spec, c, n = pick
            rows.append(_row("Short strangle (advanced)", _text(spec, n), n, c, base, "undefined",
                             "Most vega per contract, but undefined risk and margin heavy. Skip it on a small account; prefer the defined-risk lines."))
    else:                                          # short vega: buy volatility
        v_exp = long_dated_expiry(m)
        iv_v = iv_of(v_exp)
        em = _em_to(spot, iv_v, v_exp, today)
        kind = "C" if base["delta"] <= 0 else "P"  # the side that also pushes delta toward flat
        pick = _pick(_cands([[(1, kind, k, v_exp)] for k in near], spot, today, iv_of, r, q), "vega", target)
        if pick:
            spec, c, n = pick
            rows.append(_row(f"Buy a long-dated {'call' if kind == 'C' else 'put'}", _text(spec, n), n, c, base, round(n * c["cost"]),
                             "Long-dated options carry the most vega per dollar and decay slowly. Near-the-money gives the most vega but also some delta."))
        pick = _pick(_cands([[(1, "C", k, v_exp), (1, "P", k, v_exp)] for k in atm], spot, today, iv_of, r, q), "vega", target)
        if pick:
            spec, c, n = pick
            rows.append(_row("Buy a long-dated straddle", _text(spec, n), n, c, base, round(n * c["cost"]),
                             "Roughly delta-neutral vega. Expensive and it bleeds theta, so size it to the vega you actually need."))
        front = m["first_exp"]
        cal = [[(-1, kd, k, front), (1, kd, k, v_exp)] for kd in ("C", "P") for k in atm]
        pick = _pick(_cands(cal, spot, today, iv_of, r, q), "vega", target)
        if pick:
            spec, c, n = pick
            rows.append(_row("Add an at-the-money calendar", _text(spec, n), n, c, base, round(n * c["cost"]),
                             "Long vega with positive theta and a small debit, but it is short the front month: needs spot to stay near the strike."))
        rows.append(_trim(legs, m, frac, base))
        wing = [[(1, "P", pc.round_strike(spot - mult * em, step), v_exp), (1, "C", pc.round_strike(spot + mult * em, step), v_exp)]
                for mult in (0.8, 1.0, 1.5)]
        pick = _pick(_cands(wing, spot, today, iv_of, r, q), "vega", target)
        if pick:
            spec, c, n = pick
            rows.append(_row("Buy a long-dated strangle", _text(spec, n), n, c, base, round(n * c["cost"]),
                             "Cheaper than a straddle with convex payoff in a vol spike, but less vega per contract and some decay."))
    return rows[:5]


def index_note(und, vega):
    if und not in INDEX_UNDERLYINGS:
        return None
    side = "Buying VIX puts or shorting a VIX future" if vega > 0 else "Buying VIX calls or a VIX call spread"
    return (f"{side} is another way to offset index vega. It is not in the table because VIX options price off VIX futures, "
            f"so the hedge has basis risk against {und} IV and cannot be sized from this model.")


# ------------------------------------------------------------------------------------------------- Streamlit
def render(legs, m, S, key="pf_hg", und="the stock"):
    import streamlit as st
    today, r, q = S["today"], S["r"], S["q"]
    if m["first_exp"] is None:
        return
    d = diagnose(legs, m, today, r, q)
    st.subheader("Delta or vega: what is hurting this trade?")
    title = {"delta": "DELTA is the bigger threat", "vega": "VEGA is the bigger threat",
             "both": "DELTA and VEGA are about equally exposed", "neither": "Neither delta nor vega is material right now"}[d["primary"]]
    {"delta": st.warning, "vega": st.warning, "both": st.warning, "neither": st.success}[d["primary"]](
        f"**{title}.** Worst delta stress {_m(-d['delta_risk'])} vs worst vega stress {_m(-d['vega_risk'])} "
        f"(amount at risk {_m(d['risk']).lstrip('+')}).")
    for line in explain(d, und):
        st.markdown(f"- {line}")

    c = st.columns(4)
    c[0].metric("Net delta (shares)", f"{d['delta_sh']:+,.1f}")
    c[1].metric(f"Worst {d['move_frac']:.0%}-of-EM move", _m(-d["delta_risk"]), help=f"Spot +/- ${d['move']:,.2f}, full repricing today, IVs unchanged.")
    c[2].metric("Vega $/vol pt", f"{d['vega']:+,.1f}")
    c[3].metric("Worst IV scenario", _m(-d["vega_risk"]), help=d["worst_vol"][0])
    st.dataframe(pd.DataFrame(
        [{"Stress": f"Spot {'-' if x < 0 else '+'}${d['move']:,.2f}", "Change in value $": round(v)} for x, v in ((-1, d["d_dn"]), (1, d["d_up"]))]
        + [{"Stress": lab, "Change in value $": round(v)} for lab, v in d["vol"]]), hide_index=True)

    k1, k2, k3 = st.columns(3)
    dfrac = k1.slider("Delta to hedge (%)", 25, 100, 100, 25, key=f"{key}_dfrac",
                      help="100% takes the position to flat delta. Partial hedges keep some directional view.") / 100.0
    vfrac = k2.slider("Vega to hedge (%)", 25, 100, 50, 25, key=f"{key}_vfrac",
                      help="Vega is what a calendar earns from, so hedging all of it removes the thesis. Start at 50%.") / 100.0
    opt = legs[legs["type"].isin(["C", "P"])]
    exps = sorted(set(opt["expiry"]))
    h_exp = k3.selectbox("Hedge expiry", exps, index=exps.index(default_hedge_expiry(m)), format_func=lambda e: f"{e:%d %b %Y}", key=f"{key}_exp")

    def show(kind):
        fn, frac, label = (delta_hedges, dfrac, "delta") if kind == "delta" else (vega_hedges, vfrac, "vega")
        rows = fn(legs, m, today, r, q, frac, h_exp)
        if not rows:
            st.info(f"The trade's net {label} is close to zero, so there is nothing to hedge.")
            return
        st.markdown(f"**{label.capitalize()} hedge options** (each line is an alternative, not a stack)")
        st.dataframe(pd.DataFrame(rows).drop(columns=["Note"]), hide_index=True)
        for rw in rows:
            st.markdown(f"- **{rw['Option']}:** {rw['Note']}")

    first, second = ("delta", "vega") if d["primary"] in ("delta", "both") else ("vega", "delta")
    if d["primary"] != "neither":
        show(first)
        if d["primary"] == "both":
            show(second)
        else:
            with st.expander(f"Also show the {second} hedges"):
                show(second)
    else:
        st.caption("Both stresses are under 5% of the amount at risk. The tables are still available if you want to hedge anyway.")
        for kind in ("delta", "vega"):
            with st.expander(f"Show {kind} hedges"):
                show(kind)
    note = index_note(und, d["vega"])
    if note:
        st.caption(note)
    st.caption("Black-Scholes with one flat IV per expiry (no skew), mid prices and no early exercise, so real quotes and fills will differ. "
               "Cost is positive for a debit you pay and negative for a credit you receive. 'After' columns show the whole trade plus the hedge. "
               "Check each line against live quotes and your broker's margin before trading.")
