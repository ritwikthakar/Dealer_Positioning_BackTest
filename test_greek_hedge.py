"""Tests for greek_hedge.py (no network, no real Streamlit)."""
import datetime as dt, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd

LOG = {"frames": [], "md": [], "metrics": {}, "banner": []}
class Col:
    def slider(self, label, lo, hi, val, step=None, **k): return val
    def selectbox(self, label, opts, index=0, **k): return opts[index]
    def metric(self, label, value, *a, **k): LOG["metrics"][label] = value
class Exp:
    def __enter__(self): return self
    def __exit__(self, *a): return False
st = types.ModuleType("streamlit")
st.subheader = st.caption = st.info = lambda *a, **k: None
st.markdown = lambda t, **k: LOG["md"].append(t)
st.warning = st.success = lambda t: LOG["banner"].append(t)
st.columns = lambda n: [Col() for _ in range(n)]
st.expander = lambda *a, **k: Exp()
st.dataframe = lambda df, **k: LOG["frames"].append(df)
sys.modules["streamlit"] = st
import portfolio_core as pc
import greek_hedge as gh

TODAY, E1, E2 = dt.date(2026, 12, 19), dt.date(2027, 1, 1), dt.date(2027, 1, 23)
SPOT, R, Q = 426.55, 0.04, 0.005


def trade(rows, und="QQQ"):
    df, issues = pc.normalize_positions(pd.DataFrame(
        [{"trade": "t", "underlying": und, "type": t, "strike": k, "expiry": e, "qty": qty, "entry_price": p, "iv_pct": v, "mark": None}
         for t, k, e, qty, p, v in rows], columns=pc.POSITION_COLS))
    assert not issues, issues
    legs = pc.resolve_legs(df, {und: SPOT}, {und: 0.2}, TODAY, R, Q)
    return legs, pc.evaluate_trade(legs, SPOT, TODAY, None, R, Q)


# Put calendar above its strike: net short delta, long vega (the screenshot's shape)
legs, m = trade([("P", 415, E1, -1, 1.30, 19.0), ("P", 415, E2, 1, 3.10, 18.0)])
g = m["greeks"]
assert g["delta"] < -5 and g["vega"] > 5, g

d = gh.diagnose(legs, m, TODAY, R, Q)
assert d["delta_risk"] > 0 and d["vega_risk"] > 0
assert d["primary"] in ("delta", "vega", "both")
assert d["d_up"] < d["d_dn"], "short delta loses when spot rises"                 # direction of the delta loss
assert d["worst_vol"][1] < 0 and "IV -" in d["worst_vol"][0] or "Back IV -" in d["worst_vol"][0]   # long vega loses when IV falls
assert len(d["vol"]) == 4 and d["multi"]
lines = gh.explain(d, "QQQ")
assert "short" in lines[0] and "rising" in lines[0] and "long" in lines[1] and "falls" in lines[1]

# stress scales with position size, and a zero stress is classed as "neither"
legs3 = legs.copy(); legs3["qty"] = legs3["qty"] * 3
m3 = pc.evaluate_trade(legs3, SPOT, TODAY, None, R, Q)
d3 = gh.diagnose(legs3, m3, TODAY, R, Q)
assert abs(d3["delta_risk"] / d["delta_risk"] - 3) < 0.15 and abs(d3["vega_risk"] / d["vega_risk"] - 3) < 0.05
assert gh.diagnose(legs, m, TODAY, R, Q, move_frac=1e-9, iv_pts=0.0)["primary"] == "neither"

# ------------------------------------------------------------------ delta hedges: net delta really lands near flat
rows = gh.delta_hedges(legs, m, TODAY, R, Q, frac=1.0)
assert 4 <= len(rows) <= 5, [r["Option"] for r in rows]
names = [r["Option"] for r in rows]
assert names[0] == "Buy shares" and any("call" in n for n in names) and any("spread" in n for n in names)
for r in rows:
    assert abs(r["Delta after (sh)"]) < abs(g["delta"]), r                       # every line cuts |delta|
sh = rows[0]
assert abs(sh["Delta after (sh)"]) <= 0.5 and sh["Vega after ($/pt)"] == round(g["vega"], 1)   # shares: no vega change
deb = next(r for r in rows if "debit" in r["Option"])
assert abs(deb["Vega after ($/pt)"] - g["vega"]) < abs(g["vega"]) * 0.35         # a vertical barely moves vega
cr = next(r for r in rows if "credit" in r["Option"])
assert cr["Cost $"] < 0 and cr["Vega after ($/pt)"] < g["vega"]                  # credit spread: receives premium, shorts vega
half = gh.delta_hedges(legs, m, TODAY, R, Q, frac=0.5)
assert abs(half[0]["Delta after (sh)"] - g["delta"] / 2) <= 0.6

# net long delta flips every side of the menu
legs_c, m_c = trade([("C", 440, E1, -1, 1.10, 19.0), ("C", 440, E2, 1, 3.40, 18.0)])
assert m_c["greeks"]["delta"] > 5
rc = gh.delta_hedges(legs_c, m_c, TODAY, R, Q)
assert rc[0]["Option"] == "Short shares" and any("put" in r["Option"].lower() for r in rc)
assert all(abs(r["Delta after (sh)"]) < abs(m_c["greeks"]["delta"]) for r in rc)

# a hedge target under half a share is not worth a line
assert gh.delta_hedges(legs, m, TODAY, R, Q, frac=0.01) == []

# no line may overshoot: the hedged trade never ends up with more than double the targeted vega change / flips delta sign
for r in gh.delta_hedges(legs, m, TODAY, R, Q) + rc[:0]:
    assert r["Delta after (sh)"] * g["delta"] <= 1.0 or abs(r["Delta after (sh)"]) < abs(g["delta"])

# ------------------------------------------------------------------ vega hedges: long vega -> |vega| falls
vr = gh.vega_hedges(legs, m, TODAY, R, Q, frac=0.5)
assert 4 <= len(vr) <= 5, [r["Option"] for r in vr]
for r in vr:
    assert r["Vega after ($/pt)"] < g["vega"] + 1e-9, r
trim = next(r for r in vr if r["Option"] == "Trim the position")
assert trim["Vega after ($/pt)"] == 0.0 and "closing it" in trim["Note"]       # 1 set: trimming = closing
assert any("condor" in r["Option"] for r in vr) and any("Roll" in r["Option"] for r in vr)
ic = next(r for r in vr if "condor" in r["Option"])
assert abs(ic["Delta after (sh)"] - g["delta"]) < 8                              # condor is roughly delta neutral
roll = next(r for r in vr if "Roll" in r["Option"])
assert 0 < roll["Vega after ($/pt)"] < g["vega"]

big = legs.copy(); big["qty"] = big["qty"] * 4
mb = pc.evaluate_trade(big, SPOT, TODAY, None, R, Q)
tr = next(r for r in gh.vega_hedges(big, mb, TODAY, R, Q, frac=0.5) if r["Option"] == "Trim the position")
assert abs(tr["Vega after ($/pt)"] - mb["greeks"]["vega"] / 2) < 0.1 and "2 of 4" in tr["Trade"]

# short vega (credit spread): hedges ADD vega
lc, mc = trade([("P", 415, E1, -1, 3.0, 19.0), ("P", 410, E1, 1, 2.2, 19.5)])
assert mc["greeks"]["vega"] < -1
sv = gh.vega_hedges(lc, mc, TODAY, R, Q, frac=0.5)
assert 3 <= len(sv) <= 5 and any("long-dated" in r["Option"].lower() for r in sv)
for r in sv:
    if r["Option"] != "Trim the position":
        assert r["Vega after ($/pt)"] > mc["greeks"]["vega"], r
strad = next(r for r in sv if "straddle" in r["Option"])
assert abs(strad["Delta after (sh)"] - mc["greeks"]["delta"]) < 15, strad        # at the money: adds vega, not direction
cal = next(r for r in sv if "calendar" in r["Option"])
assert cal["Theta after ($/day)"] > mc["greeks"]["theta"] - 1
for rows_, base_v in ((vr, g["vega"]), (sv, mc["greeks"]["vega"])):                 # a sign flip must always carry the warning
    for r in rows_:
        flipped = base_v * r["Vega after ($/pt)"] < 0 and abs(r["Vega after ($/pt)"]) >= 0.25 * abs(base_v)
        assert flipped == ("Overshoots" in r["Note"] and "vega" in r["Note"].split("Overshoots")[1]), r
ov = [r for r in sv if "Overshoots" in r["Note"]]
assert ov, "this sample's vega is tiny, so one long-dated contract must overshoot and say so"
assert gh.index_note("QQQ", 5) and gh.index_note("TSM", 5) is None

# --------------------------------------------------------------------- render: diagnosis, tables, and one side at a time
S = {"today": TODAY, "r": R, "q": Q}
gh.render(legs, m, S, und="QQQ")
assert LOG["banner"] and "bigger threat" in LOG["banner"][0] or "equally" in LOG["banner"][0]
assert len(LOG["frames"]) >= 2 and "Delta after (sh)" in LOG["frames"][1].columns or "Delta after (sh)" in LOG["frames"][-1].columns
assert "Note" not in LOG["frames"][-1].columns
print("all greek hedge tests passed")
