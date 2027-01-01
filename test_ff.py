"""Tests for ff_core.py and ff_tab.py (no network, no scipy, no real Streamlit)."""
import datetime as dt, math, os, sys, types
sys.modules["scipy"] = None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import ff_core as ff

TODAY = dt.date(2026, 12, 7)

# 1. forward vol / FF against the TSM Dec 18 / Dec 31 example
fwd = ff.forward_vol(0.6203, 11, 0.5142, 24)
assert abs(fwd - 0.4033) < 5e-4 and abs(0.6203 / fwd - 1 - 0.5383) < 2e-3
assert ff.forward_vol(0.6, 30, 0.3, 60) is None
print("1 forward vol")

def mk(spot, term, fwd_ratio=1.0, spread=0.02):
    strikes = np.arange(round(spot * 0.8), round(spot * 1.2) + 1, 5.0)
    rows = []
    for dte, iv in term.items():
        for c in ("C", "P"):
            px = ff.bs_price(spot * fwd_ratio, strikes, dte / 365, iv, c)
            for k, p in zip(strikes, px):
                rows.append({"expiry": TODAY + dt.timedelta(days=dte), "dte": dte, "strike": float(k), "cp": c,
                             "bid": p * (1 - spread / 2), "ask": p * (1 + spread / 2), "oi": 1000.0, "yiv": iv})
    return pd.DataFrame(rows)

IV = {4: 0.70, 11: 0.62, 17: 0.55, 24: 0.51, 80: 0.50}

# 2. IVs recovered from mids, with a forward away from spot (call and put stay equal)
term = ff.term_table(mk(341.0, IV, fwd_ratio=1.01), 341.0)
for r in term.itertuples():
    assert abs(r.iv - IV[r.dte]) < 2e-3 and r.source == "mid", r
print("2 ATM IV")

# 3. pairs: sorted high to low, ratio and min front respected, both types
p = ff.pairs(term, TODAY, min_front=4, max_ratio=3.0)
assert p["ff"].dropna().is_monotonic_decreasing and set(p["type"]) == {"CALL", "PUT"}
assert (p["back_dte"] / p["front_dte"] <= 3).all() and (p["back_dte"] > p["front_dte"]).all()
assert not ((p["front_dte"] == 4) & (p["back_dte"] > 12)).any()
assert ff.pairs(term, TODAY, min_front=11)["front_dte"].min() == 11
print("3 pairs")

# 4. negative forward variance goes last, not first
p = ff.pairs(ff.term_table(mk(100.0, {10: 1.2, 20: 0.4, 30: 0.38}), 100.0), TODAY)
assert p.iloc[-1]["fwd_var_neg"] and math.isnan(p.iloc[-1]["ff"]) and not p.iloc[0]["fwd_var_neg"]
print("4 negative forward variance")

# 5. earnings flags
p = ff.pairs(term, TODAY, earn_date=TODAY + dt.timedelta(days=20))
assert set(p[p["back_dte"] < 20]["earnings"]) == {""}
assert set(p[(p["front_dte"] < 20) & (p["back_dte"] >= 20)]["earnings"]) == {"between"}
print("5 earnings")

# 6. no live quotes: Yahoo IV fallback, flagged; empty input is safe
ch = mk(100.0, {11: 0.6, 24: 0.5}); ch["bid"] = 0.0
assert set(ff.term_table(ch, 100.0)["source"]) == {"yahoo"}
ch["yiv"] = 0.0
assert ff.pairs(ff.term_table(ch, 100.0), TODAY).empty
print("6 fallback")

# 7. tab: scan through a fake yfinance loader with a stand-in streamlit
LOG = {"errors": [], "frames": [], "success": []}
class Ctx:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, n): return getattr(st, n)
class Bar:
    def progress(self, *a, **k): pass
    def empty(self): pass
st = types.ModuleType("streamlit")
st.session_state = {}
noop = lambda *a, **k: None
for n in ("subheader", "caption", "markdown", "info", "warning", "line_chart", "download_button", "metric"):
    setattr(st, n, noop)
st.error = lambda m: LOG["errors"].append(m)
st.success = lambda m: LOG["success"].append(m)
st.columns = lambda n, *a, **k: [Ctx() for _ in range(n if isinstance(n, int) else len(n))]
st.expander = st.form = lambda *a, **k: Ctx()
st.tabs = lambda names: [Ctx() for _ in names]
st.text_input = lambda *a, **k: " tsm "
st.radio = lambda label, opts, **k: opts[0]
st.number_input = lambda label, lo, hi, val, *a, **k: val
st.checkbox = lambda label, value=False, **k: value
st.form_submit_button = lambda *a, **k: True
st.progress = lambda *a, **k: Bar()
st.dataframe = lambda df, **k: LOG["frames"].append(df)
sys.modules["streamlit"] = st
closes = pd.Series(341 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, 60))))
ff.market_today = lambda: TODAY
ff.yf_data = lambda t, *a: (341.0, closes, mk(341.0, IV), None, [])
import ff_tab
import ff_assets
ff_assets.render = lambda: None          # tested in test_ff_assets.py
import spread_scanner
spread_scanner.render = lambda: None     # tested in test_spread_scanner.py
import ff_debit
ff_debit.render = lambda: None          # tested separately below
ff_tab.render()
assert not LOG["errors"], LOG["errors"]
assert st.session_state["ff_res"]["ticker"] == "TSM" and "Best pair" in LOG["success"][0]
col = LOG["frames"][0]["Forward factor %"]
assert col.is_monotonic_decreasing and (col >= 20).all()
print("7 tab")

# 8. debit calculator: reference TSM 370 put (front 32.97, debit 3.80); the reference tool shows 55.31 / 50.46 / 20.15
import importlib
importlib.reload(ff_debit)
r = ff_debit.from_debit(3.80, 32.97, 341.34, 370.0, 11, 24, "P", 0.04)
assert abs(r["back_price"] - 36.77) < 1e-9 and r["error"] is None
assert abs(r["front_iv"] - 0.6062) < 0.01 and abs(r["back_iv"] - 0.5531) < 0.01
assert abs(r["fwd_vol"] - 0.5046) < 0.01 and abs(r["ff"] - 0.2015) < 0.015
assert ff_debit.from_debit(3.0, 32.97, 341.34, 370.0, 11, 24, "P")["ff"] > r["ff"]
assert ff_debit.from_debit(3.80, 20.0, 341.34, 370.0, 11, 24, "P")["error"]          # below intrinsic
assert "Negative" in ff_debit.from_debit(-3.0, 32.97, 341.34, 370.0, 11, 24, "P")["error"]
assert ff_debit.from_debit(1.0, 5.0, 100.0, 100.0, 20, 20, "C")["error"]
print("8 debit maths")

# 9. debit calculator UI with a fake loader
exps = [TODAY + dt.timedelta(days=d) for d in (11, 24)]
def chain(t, e):
    mid = 32.97 if e == exps[0] else 36.77
    return pd.DataFrame([{"strike": 370.0, "cp": c, "bid": mid - 0.1, "ask": mid + 0.1, "last": mid} for c in "CP"])
ff_debit.yf_expiries = lambda t, d: (341.34, exps)
ff_debit.yf_chain = chain
ff_debit.yf_earnings = lambda t, d: None
shown = {}
st.session_state.clear(); LOG["errors"].clear()
st.metric = lambda label, value: shown.__setitem__(label, value)
LOG["success"].clear()
st.selectbox = lambda label, opts, index=0, **k: opts[index]
st.radio = lambda label, opts, **k: "Put"
ff_debit.render()
assert all("above the max debit" in x for x in LOG["errors"]), LOG["errors"]
assert shown["Back theoretical"] == "36.77" and shown["Forward factor"].startswith("+")
print("9 debit UI", shown["Back IV (implied)"], shown["Forward volatility"], shown["Forward factor"])

# 10. max debit: paying it gives exactly the target; one cent more falls short
legs = (32.97, 341.34, 370.0, 11, 24, "P", 0.04)
for tgt in (0.0, 0.2, 0.5):
    m = ff_debit.max_debit(tgt, *legs)
    assert ff_debit.from_debit(m, *legs)["ff"] >= tgt - 1e-9
    assert ff_debit.from_debit(m + 0.011, *legs)["ff"] < tgt
assert ff_debit.max_debit(0.5, *legs) < ff_debit.max_debit(0.2, *legs)
assert ff_debit.max_debit(0.2, 20.0, *legs[1:]) is None
m = ff_debit.max_debit(0.2, *legs)
assert shown["Max debit for forward factor >= 20%"] == f"{m:.2f}"
assert m == 3.77 and len(LOG["errors"]) == 2          # 3.80 gives 19.54%, just short of 20%
LOG["errors"].clear()
ff_debit._max_debit_ui(0.2, 3.0, 3.5, 2.5, TODAY, TODAY + dt.timedelta(days=24))
assert "above" in LOG["errors"][0] and "2.50" in LOG["success"][-1]
print("10 max debit", m)
print("all forward factor tests passed")
