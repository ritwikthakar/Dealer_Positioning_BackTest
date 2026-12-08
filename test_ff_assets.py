"""Tests for ff_assets.py (no network, no real Streamlit)."""
import datetime as dt, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

LOG = {"frames": [], "errors": [], "warnings": [], "pair": "20d / 30d", "click": True}
class C:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, n): return getattr(st, n)
class Bar:
    def progress(self, *a, **k): pass
    def empty(self): pass
st = types.ModuleType("streamlit")
st.session_state = {}
for n in ("subheader", "caption", "write", "info", "markdown", "metric", "download_button"):
    setattr(st, n, lambda *a, **k: None)
st.error = lambda m: LOG["errors"].append(m)
st.warning = lambda m: LOG["warnings"].append(m)
st.columns = lambda n: [C() for _ in range(n if isinstance(n, int) else len(n))]
st.expander = lambda *a, **k: C()
st.radio = lambda label, opts, **k: "My tickers"
st.selectbox = lambda label, opts, **k: LOG["pair"]
st.number_input = lambda label, lo, hi, val, *a, **k: val
st.checkbox = lambda label, value=False, **k: value
st.button = lambda *a, **k: LOG["click"]
st.text_area = lambda *a, **k: "HOT, FLAT, ERN, BAD"
st.progress = lambda *a, **k: Bar()
st.dataframe = lambda df, **k: LOG["frames"].append(df)
st.cache_data = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
sys.modules["streamlit"] = st
import ff_core as ff
import ff_assets as fa

TODAY = dt.date(2026, 12, 8)
day = lambda n: TODAY + dt.timedelta(days=n)
weekly = [day(n) for n in (3, 10, 16, 23, 31, 38, 45, 52, 66, 73, 101)]
assert fa.pick_expiries(weekly, TODAY, 20, 30) == (day(23), day(31))
assert fa.pick_expiries(weekly, TODAY, 30, 60) == (day(31), day(66))
assert fa.pick_expiries([day(10), day(38), day(73)], TODAY, 20, 30) is None      # monthlies too far for 20d
assert fa.pick_expiries([day(24)], TODAY, 20, 30) is None                        # never the same expiry twice
print("1 expiry selection")

def chain(spot, dte, iv):
    ks = np.arange(80, 121, 5.0)
    rows = []
    for c in "CP":
        for k, p in zip(ks, ff.bs_price(spot, ks, dte / 365, iv, c)):
            rows.append({"strike": k, "cp": c, "bid": p * 0.99, "ask": p * 1.01, "oi": 1000.0, "yiv": iv})
    return pd.DataFrame(rows)

IVS = {"HOT": (0.60, 0.50), "FLAT": (0.40, 0.40), "ERN": (0.80, 0.60)}
def loader(t, front, back, today):
    if t == "BAD":
        raise ValueError("no expiries near target")
    a, b = IVS[t]
    f, k = (23, 31) if front == 20 else (31, 66)
    return 100.0, {day(f): chain(100, f, a), day(k): chain(100, k, b)}, (day(20) if t == "ERN" else None)

res, failed = fa.run(["FLAT", "BAD", "HOT", "ERN"], 20, 30, loader=loader, today=TODAY)
assert res["ff"].dropna().is_monotonic_decreasing and res["ff"].isna().iloc[-1] and list(failed) == ["BAD"]
hot = res[res["ticker"] == "HOT"].iloc[0]
fwd = ff.forward_vol(0.60, 23, 0.50, 31)
if fwd is None:
    assert hot["fwd_var_neg"]
else:
    assert abs(hot["ff"] - (0.60 / fwd - 1)) < 0.01
assert abs(res[res["ticker"] == "FLAT"].iloc[0]["ff"]) < 0.01
assert res[res["ticker"] == "ERN"].iloc[0]["earnings"] == "before front"
print("2 run and ranking")

IVS.update(HOT=(0.55, 0.50), ERN=(0.60, 0.52))
ff.market_today = lambda: TODAY
fa.yf_load = loader
fa.render()
assert not LOG["errors"], LOG["errors"]
view = LOG["frames"][-1]
assert list(view["ticker"]) == ["HOT"] and view["ff_pct"].iloc[0] >= 20           # FLAT below 20%, ERN hidden
LOG.update(pair="30d / 60d", click=False)
fa.render()
assert any("Press Run screener to scan 30d / 60d" in w for w in LOG["warnings"])
LOG["click"] = True
fa.render()
assert st.session_state["ffa"]["pair"] == "30d / 60d"
assert set(st.session_state["ffa"]["res"]["front_dte"]) == {31}
print("3 tab renders")
print("all asset scanner tests passed")
