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
ff_tab.render()
assert not LOG["errors"], LOG["errors"]
assert st.session_state["ff_res"]["ticker"] == "TSM" and "Best pair" in LOG["success"][0]
col = LOG["frames"][0]["Forward factor %"]
assert col.is_monotonic_decreasing and (col >= 20).all()
print("7 tab")
print("all forward factor tests passed")
