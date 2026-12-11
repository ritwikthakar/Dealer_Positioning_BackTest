"""Gamma flip and wall levels: features, zone classification, history statistics and level-anchored candidates.

Pure functions (no Streamlit). Inputs are numbers the app already computes: spot, the all-expiry gamma flip, the put
wall / call wall from the GEX-by-strike file and the expected-move band. Nothing here changes the direction score
or the strategy matrix. It adds (1) a levels read, (2) candidates whose short strikes are anchored to the walls,
(3) notes on the matrix strategies, and (4) a history test of how often the walls held.

Everything is a model estimate built on standard dealer-position conventions. Research tool, not financial advice.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAN = float("nan")
AT_WALL_PCT = 0.0025      # within 0.25% of a wall counts as "at" it
NEAR_FLIP_PCT = 0.005     # within 0.5% of the flip counts as "near" it
LEVEL_COLS = ["flip", "put_wall", "call_wall"]

# Column names recognised in a snapshot log or in an option-history file (compared lower-case, "_" as space).
_ALIASES = {
    "date": ("date", "asof"),
    "spot": ("spot", "close price", "close"),
    "flip": ("agg flip", "gamma flip", "gex flip", "flip"),
    "put_wall": ("put wall", "gex put wall"),
    "call_wall": ("call wall", "gex call wall"),
    "put_wall_gex": ("put wall gex",),
    "call_wall_gex": ("call wall gex",),
}


def _norm(c) -> str:
    return str(c).strip().lower().replace("_", " ")


def _fnum(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return NAN
    return v


def _fmt(x, nd: int = 1) -> str:
    return "n/a" if pd.isna(x) else f"{x:.{nd}f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- input normalisation
def level_frame(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Standardise a snapshot log or a history file into date / spot / flip / put_wall / call_wall (+ optional wall GEX).

    Accepts either `agg_flip, put_wall, call_wall` (the app's snapshot log) or `Gamma Flip, GEX Put Wall,
    GEX Call Wall` style columns in the option-history file. Returns None when there is no usable level data.
    """
    if df is None or len(df) == 0:
        return None
    cols = {_norm(c): c for c in df.columns}

    def pick(key):
        for a in _ALIASES[key]:
            if a in cols:
                return cols[a]
        return None

    src = {k: pick(k) for k in _ALIASES}
    if src["date"] is None or src["spot"] is None:
        return None
    out = pd.DataFrame({"date": pd.to_datetime(df[src["date"]], errors="coerce"),
                        "spot": pd.to_numeric(df[src["spot"]], errors="coerce")})
    for k in LEVEL_COLS + ["put_wall_gex", "call_wall_gex"]:
        out[k] = pd.to_numeric(df[src[k]], errors="coerce") if src[k] is not None else NAN
    out = out.dropna(subset=["date", "spot"]).dropna(subset=LEVEL_COLS, how="all")
    if out.empty:
        return None
    return out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


# --------------------------------------------------------------------------- classification
def wall_state(spot: float, put_wall: float, call_wall: float, at_pct: float = AT_WALL_PCT) -> str:
    has_p, has_c = pd.notna(put_wall), pd.notna(call_wall)
    if not has_p and not has_c:
        return "n/a"
    if has_p and spot < put_wall * (1 - at_pct):
        return "below put wall"
    if has_c and spot > call_wall * (1 + at_pct):
        return "above call wall"
    d_p = abs(spot - put_wall) / spot if has_p else np.inf
    d_c = abs(spot - call_wall) / spot if has_c else np.inf
    if min(d_p, d_c) <= at_pct:
        return "at put wall" if d_p <= d_c else "at call wall"
    return "inside walls"


def flip_state(spot: float, flip: float, near_pct: float = NEAR_FLIP_PCT) -> str:
    if pd.isna(flip):
        return "n/a"
    d = (spot - flip) / spot
    if abs(d) <= near_pct:
        return "near flip"
    return "above flip" if d > 0 else "below flip"


def level_features(spot: float, flip: float = NAN, put_wall: float = NAN, call_wall: float = NAN,
                   put_gex: float = NAN, call_gex: float = NAN, em_lo: float = NAN, em_hi: float = NAN) -> dict:
    """Distances, position inside the wall range and the zone label. Distances are fractions of spot."""
    spot = float(spot)
    flip, put_wall, call_wall = _fnum(flip), _fnum(put_wall), _fnum(call_wall)
    f = {"spot": spot, "flip": flip, "put_wall": put_wall, "call_wall": call_wall, "em_lo": _fnum(em_lo),
         "em_hi": _fnum(em_hi)}
    f["flip_dist_pct"] = (spot - flip) / spot if pd.notna(flip) else NAN           # + = above the flip
    f["put_dist_pct"] = (spot - put_wall) / spot if pd.notna(put_wall) else NAN    # + = above the put wall
    f["call_dist_pct"] = (call_wall - spot) / spot if pd.notna(call_wall) else NAN  # + = below the call wall
    ok = pd.notna(put_wall) and pd.notna(call_wall) and call_wall > put_wall
    f["range_pos"] = (spot - put_wall) / (call_wall - put_wall) if ok else NAN      # 0 = put wall, 1 = call wall
    f["wall_gap_pct"] = (call_wall - put_wall) / spot if ok else NAN
    pg, cg = abs(_fnum(put_gex)), abs(_fnum(call_gex))
    f["wall_ratio"] = cg / pg if (pd.notna(pg) and pd.notna(cg) and pg > 0) else NAN  # >1: call wall is the heavier
    f["walls_inside_em"] = bool(ok and pd.notna(f["em_lo"]) and pd.notna(f["em_hi"])
                                and put_wall > f["em_lo"] and call_wall < f["em_hi"])
    f["wall_state"] = wall_state(spot, put_wall, call_wall)
    f["flip_state"] = flip_state(spot, flip)
    f["zone"] = f"{f['wall_state']} | {f['flip_state']}"
    return f


def level_bias(f: dict, band: str = "Neutral") -> dict:
    """Plain-language stance, the candidate builders worth showing and concrete invalidation levels."""
    ws, fs = f["wall_state"], f["flip_state"]
    pw, cw, fl = f["put_wall"], f["call_wall"], f["flip"]
    bull, bear = band in ("Bullish", "Mild Bullish"), band in ("Bearish", "Mild Bearish")
    notes: list[str] = []
    if ws == "n/a" and fs == "n/a":
        return {"stance": "No levels available", "builders": [], "notes": [
            "Add the GEX-by-strike file (walls and profile flip) or the GEX-by-expiration file (flip)."]}

    def order(put_first_if_bear: bool):
        both = ["put_debit", "call_debit"]
        return both if (bear or (put_first_if_bear and not bull)) else both[::-1]

    if ws == "below put wall":
        stance = "Support broken: downside momentum"
        builders = ["put_debit"]
        notes.append(f"Spot is {abs(f['put_dist_pct']):.1%} below the put wall {_fmt(pw)}. Dealers short puts there now "
                     "sell into weakness. Selling puts under the old wall has no buffer.")
        if pd.notna(fl) and fl < pw:
            notes.append(f"Next reference: the gamma flip at {_fmt(fl)}.")
    elif ws == "above call wall":
        stance = "Resistance broken: upside momentum / squeeze risk"
        builders = ["call_debit"]
        notes.append(f"Spot is {abs(f['call_dist_pct']):.1%} above the call wall {_fmt(cw)}. Selling calls through the old "
                     "wall carries squeeze risk. Debit structures keep risk defined.")
    elif fs == "below flip":
        stance = "Negative-gamma side: moves can run"
        builders = order(True)
        notes.append(f"Spot is {abs(f['flip_dist_pct']):.1%} below the gamma flip {_fmt(fl)}. Dealer hedging tends to "
                     "amplify moves here, so short strikes inside the expected move are exposed.")
        if pd.notna(pw) and ws != "n/a":
            notes.append(f"Put wall {_fmt(pw)} is the first support. A close back above {_fmt(fl)} would re-open "
                         "range-selling structures.")
    elif fs == "near flip":
        stance = "At the flip: regime can switch either way"
        builders = [] if not (bull or bear) else (["call_debit"] if bull else ["put_debit"])
        notes.append(f"Spot is within {NEAR_FLIP_PCT:.1%} of the flip {_fmt(fl)}. Wait for a close away from it, or use "
                     "small defined-risk debit spreads in the direction of the score.")
    else:   # above the flip (or flip unknown) and inside / at the walls
        stance = "Positive-gamma range: walls act as pins" if fs == "above flip" else "Inside walls (flip unavailable)"
        if ws == "at put wall":
            builders = ["put_credit", "condor"]
            notes.append(f"Spot is at the put wall {_fmt(pw)} ({abs(f['put_dist_pct']):.1%} away). A short put strike "
                         "just below the wall uses it as a buffer.")
            if pd.notna(fl):
                notes.append(f"Invalidation: a close below {_fmt(pw)}, then below the flip {_fmt(fl)}.")
        elif ws == "at call wall":
            builders = ["call_credit", "condor"]
            notes.append(f"Spot is at the call wall {_fmt(cw)} ({abs(f['call_dist_pct']):.1%} away). A short call strike "
                         "just above the wall uses it as a cap.")
        else:
            builders = ["put_credit", "condor"] if bull else (["call_credit", "condor"] if bear else
                                                              ["condor", "put_credit", "call_credit"])
            if pd.notna(f["range_pos"]):
                notes.append(f"Spot sits {f['range_pos']:.0%} of the way from the put wall {_fmt(pw)} to the call wall "
                             f"{_fmt(cw)} ({f['wall_gap_pct']:.1%} wide).")
        if pd.notna(f["wall_ratio"]):
            heavier = "call" if f["wall_ratio"] > 1 else "put"
            notes.append(f"The {heavier} wall carries {max(f['wall_ratio'], 1 / f['wall_ratio']):.1f}x the GEX of the other "
                         "side, so that side is the firmer level.")
        if f["walls_inside_em"]:
            notes.append("Both walls sit inside the expected-move band: a range trade has support from the levels.")
        elif pd.notna(f["wall_gap_pct"]) and pd.notna(f["em_lo"]):
            notes.append("A wall sits outside the expected-move band: the band, not the wall, is the nearer risk.")
    return {"stance": stance, "builders": builders, "notes": notes}


# --------------------------------------------------------------------------- level-anchored candidates
def _step(b, exp) -> float:
    """Typical strike spacing near spot for one expiry (falls back to 5)."""
    ks = np.sort(b.ch.loc[b.ch["exp"] == exp, "strike"].unique())
    near = ks[(ks >= b.spot * 0.95) & (ks <= b.spot * 1.05)]
    d = np.diff(near)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 5.0


def _tag(s, source: str, *warns: str):
    if s is None:
        return None
    s.source = source
    s.warnings.extend(w for w in warns if w)
    return s


def put_credit(b, f):
    pw = f["put_wall"]
    if pd.isna(pw):
        return None
    e = b.pick_exp(b.p["vert_dte"])
    step = _step(b, e)
    lo, _ = b.em_for(e)
    target = min(pw - step if pw < b.spot else lo, b.spot - step)
    short = b.snap(e, "P", target, step=0)
    if short is None:
        return None
    long = b.snap(e, "P", short - b.p["width"], step=0)
    if not b.width_ok(long, short) or long >= short:
        return None
    s = b.finish("Put credit under put wall", [b.leg(e, "P", short, -1), b.leg(e, "P", long, 1)])
    thin = "IV rank < 40: premium is thin for a credit trade" if (s and b.iv_rank is not None and b.iv_rank < 40) else ""
    where = (f"Short {short:g}P is below the put wall {pw:g}: the wall sits between spot and the short strike."
             if short < pw else f"Short {short:g}P is at/above the put wall {pw:g}: no wall buffer.")
    return _tag(s, "level-based: put wall", where, thin)


def call_credit(b, f):
    cw = f["call_wall"]
    if pd.isna(cw):
        return None
    e = b.pick_exp(b.p["vert_dte"])
    step = _step(b, e)
    _, hi = b.em_for(e)
    target = max(cw + step if cw > b.spot else hi, b.spot + step)
    short = b.snap(e, "C", target, step=0)
    if short is None:
        return None
    long = b.snap(e, "C", short + b.p["width"], step=0)
    if not b.width_ok(long, short) or long <= short:
        return None
    s = b.finish("Call credit over call wall", [b.leg(e, "C", short, -1), b.leg(e, "C", long, 1)])
    thin = "IV rank < 40: premium is thin for a credit trade" if (s and b.iv_rank is not None and b.iv_rank < 40) else ""
    where = (f"Short {short:g}C is above the call wall {cw:g}: the wall sits between spot and the short strike."
             if short > cw else f"Short {short:g}C is at/below the call wall {cw:g}: no wall buffer.")
    return _tag(s, "level-based: call wall", where, thin)


def condor(b, f):
    pw, cw = f["put_wall"], f["call_wall"]
    if pd.isna(pw) or pd.isna(cw):
        return None
    e = b.pick_exp(b.p["vert_dte"])
    step = _step(b, e)
    lo, hi = b.em_for(e)
    tp = min(pw - step if pw < b.spot else lo, b.spot - step)
    tc = max(cw + step if cw > b.spot else hi, b.spot + step)
    sp, sc = b.snap(e, "P", tp, step=0), b.snap(e, "C", tc, step=0)
    if sp is None or sc is None:
        return None
    lp = b.snap(e, "P", sp - b.p["width"], step=0)
    lc = b.snap(e, "C", sc + b.p["width"], step=0)
    if not (b.width_ok(lp, sp) and b.width_ok(lc, sc)) or lp >= sp or lc <= sc:
        return None
    legs = [b.leg(e, "P", sp, -1), b.leg(e, "P", lp, 1), b.leg(e, "C", sc, -1), b.leg(e, "C", lc, 1)]
    reasons = []
    if b.iv_rank is not None and b.iv_rank < 40:
        reasons.append(f"IV rank {b.iv_rank:.0f} < 40: condor needs reasonable premium")
    if f["flip_state"] == "below flip":
        reasons.append("spot is below the gamma flip: dealers amplify moves")
    s = b.finish("Condor on the walls", legs, eligible=not reasons, reason="; ".join(reasons))
    return _tag(s, "level-based: both walls",
                f"Short strikes {sp:g}P / {sc:g}C sit outside the put wall {pw:g} and call wall {cw:g}.")


def put_debit(b, f):
    e = b.pick_exp(b.p["vert_dte"])
    step = _step(b, e)
    lo, _ = b.em_for(e)
    pw = f["put_wall"]
    use_wall = pd.notna(pw) and pw < b.spot - step
    long = b.snap(e, "P", b.spot)
    short = b.snap(e, "P", pw if use_wall else lo, step=0)
    if not b.width_ok(long, short) or short >= long:
        return None
    s = b.finish("Put debit to put wall" if use_wall else "Put debit to expected-move low",
                 [b.leg(e, "P", long, 1), b.leg(e, "P", short, -1)])
    warn = "IV rank >= 80: long premium is expensive" if (s and b.iv_rank is not None and b.iv_rank >= 80) else ""
    return _tag(s, "level-based: put side", f"Short leg {short:g}P is the {'put wall' if use_wall else 'expected-move low'}: "
               "profit is capped where support is expected.", warn)


def call_debit(b, f):
    e = b.pick_exp(b.p["vert_dte"])
    step = _step(b, e)
    _, hi = b.em_for(e)
    cw = f["call_wall"]
    use_wall = pd.notna(cw) and cw > b.spot + step
    long = b.snap(e, "C", b.spot)
    short = b.snap(e, "C", cw if use_wall else hi, step=0)
    if not b.width_ok(long, short) or short <= long:
        return None
    s = b.finish("Call debit to call wall" if use_wall else "Call debit to expected-move high",
                 [b.leg(e, "C", long, 1), b.leg(e, "C", short, -1)])
    warn = "IV rank >= 80: long premium is expensive" if (s and b.iv_rank is not None and b.iv_rank >= 80) else ""
    return _tag(s, "level-based: call side", f"Short leg {short:g}C is the {'call wall' if use_wall else 'expected-move high'}: "
               "profit is capped where resistance is expected.", warn)


BUILDERS = {"put_credit": put_credit, "call_credit": call_credit, "condor": condor,
            "put_debit": put_debit, "call_debit": call_debit}


def analyse_levels(R: dict) -> dict:
    """Features, bias and level-anchored candidates from the app's analysis dict `R` (core.analyse output)."""
    spot = float(R["spot"])
    af, w, g = R.get("agg_flip"), R.get("walls") or {}, R["regime"]
    if af and pd.notna(af.get("flip")):
        flip, src = float(af["flip"]), "all-expiry GEX profile zero-crossing"
    elif pd.notna(g.get("flip")):
        flip, src = float(g["flip"]), "gamma-weighted flip across trade-window expiries"
    else:
        flip, src = NAN, "unavailable"
    b = R["builder"]
    try:
        em_lo, em_hi = b.em_for(b.pick_exp(b.p["vert_dte"]))
    except Exception:  # noqa: BLE001 - no expected move / expiry: the band is just left out
        em_lo, em_hi = NAN, NAN
    f = level_features(spot, flip, w.get("put_wall", NAN), w.get("call_wall", NAN), w.get("put_wall_gex", NAN),
                       w.get("call_wall_gex", NAN), em_lo, em_hi)
    bias = level_bias(f, R["direction"]["band"])
    strategies = []
    for name in bias["builders"]:
        try:
            s = BUILDERS[name](b, f)
        except Exception:  # noqa: BLE001 - one builder failing must not hide the others
            s = None
        if s is not None:
            strategies.append(s)
    return {"features": f, "bias": bias, "strategies": strategies, "flip_source": src}


def annotate(strategies: list, f: dict) -> None:
    """Add 'Level:' notes about the short strikes of existing strategies. Safe to call twice."""
    pw, cw, fl, spot = f["put_wall"], f["call_wall"], f["flip"], f["spot"]
    for s in strategies:
        if any(str(x).startswith("Level:") for x in s.warnings):
            continue
        front = min(l.exp for l in s.legs)
        for l in s.legs:
            if l.qty >= 0 or l.exp != front:
                continue
            k = l.strike
            if l.cp == "P" and pd.notna(pw):
                if k < pw:
                    s.warnings.append(f"Level: short {k:g}P is below the put wall {pw:g} (wall buffer).")
                else:
                    s.warnings.append(f"Level: short {k:g}P is at/above the put wall {pw:g}: no wall buffer.")
                if pd.notna(fl) and k > fl:
                    s.warnings.append(f"Level: short {k:g}P is above the gamma flip {fl:g} (negative-gamma side).")
            elif l.cp == "C" and pd.notna(cw):
                if k > cw:
                    s.warnings.append(f"Level: short {k:g}C is above the call wall {cw:g} (wall buffer).")
                else:
                    s.warnings.append(f"Level: short {k:g}C is at/below the call wall {cw:g}: no wall buffer.")
            for name, wl in (("put wall", pw), ("call wall", cw)):
                if pd.notna(wl) and abs(k - wl) / spot <= 0.01 and ((name == "put wall") == (l.cp == "P")):
                    s.warnings.append(f"Level: short {k:g}{l.cp} sits on the {name} {wl:g}: the pin zone favours it "
                                      "while spot stays on the right side of the flip.")


# --------------------------------------------------------------------------- history
def level_history(lf: pd.DataFrame, horizons=(1, 5)) -> pd.DataFrame:
    """Per-day level features plus what happened next, using each day's own levels against later closes.

    Forward values need a close on a later row within a plausible calendar gap, so missing days in a snapshot log do
    not silently stretch a 1-session horizon. Closes only: no intraday highs / lows, so a wall touched and reclaimed
    inside a day is not seen.
    """
    d = lf.sort_values("date").reset_index(drop=True).copy()
    d["flip_dist_pct"] = (d["spot"] - d["flip"]) / d["spot"]
    rng = d["call_wall"] - d["put_wall"]
    d["range_pos"] = ((d["spot"] - d["put_wall"]) / rng).where(rng > 0)
    d["wall_state"] = [wall_state(s, p, c) for s, p, c in zip(d["spot"], d["put_wall"], d["call_wall"])]
    d["flip_state"] = [flip_state(s, fl) for s, fl in zip(d["spot"], d["flip"])]
    d["zone"] = d["wall_state"] + " | " + d["flip_state"]
    for k in LEVEL_COLS:
        d[f"{k}_chg_5d"] = d[k].diff(5)
    pg, cg = d["put_wall_gex"].abs(), d["call_wall_gex"].abs()
    d["wall_ratio"] = (cg / pg).where(pg > 0)
    for h in horizons:
        fut = d["spot"].shift(-h)
        days = (d["date"].shift(-h) - d["date"]).dt.days
        valid = days.notna() & (days <= math.ceil(h * 7 / 5) + 3)
        d[f"ret_{h}d"] = (fut / d["spot"] - 1).where(valid)
        both = valid & d["put_wall"].notna() & d["call_wall"].notna()
        d[f"inside_{h}d"] = ((fut >= d["put_wall"]) & (fut <= d["call_wall"])).astype(float).where(both)
        d[f"broke_put_{h}d"] = (fut < d["put_wall"]).astype(float).where(valid & d["put_wall"].notna())
        d[f"broke_call_{h}d"] = (fut > d["call_wall"]).astype(float).where(valid & d["call_wall"].notna())
    return d


def wall_stats(lh: pd.DataFrame, h: int = 1, by: str = "zone", min_n: int = 20) -> pd.DataFrame:
    """Forward-move statistics by zone. `reliable` is False below `min_n` observations: read those rows as anecdotes."""
    cols = ["group", "n", "avg_abs_move", "avg_move", "inside_walls", "broke_put_wall", "broke_call_wall", "reliable"]
    col = f"ret_{h}d"
    if col not in lh:
        return pd.DataFrame(columns=cols)
    d = lh.dropna(subset=[col])
    if d.empty:
        return pd.DataFrame(columns=cols)

    def row(name, x):
        return {"group": name, "n": int(len(x)), "avg_abs_move": float(x[col].abs().mean()),
                "avg_move": float(x[col].mean()), "inside_walls": float(x[f"inside_{h}d"].mean()),
                "broke_put_wall": float(x[f"broke_put_{h}d"].mean()),
                "broke_call_wall": float(x[f"broke_call_{h}d"].mean()), "reliable": bool(len(x) >= min_n)}

    rows = [row(k, x) for k, x in d.groupby(by)]
    rows.sort(key=lambda r: -r["n"])
    rows.append(row("All", d))
    return pd.DataFrame(rows, columns=cols)
