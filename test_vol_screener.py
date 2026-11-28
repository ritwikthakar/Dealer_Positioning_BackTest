"""Tests for vol_screener.py and vol_tab.py (no network, no scipy, no real Streamlit)."""
import datetime as dt, math, os, sys, types
sys.modules["scipy"] = None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import vol_screener as vs

TODAY = dt.date(2026, 11, 27)

# ---- 1. IV solver recovers known vols for calls and puts
K = np.array([80, 95, 100, 105, 120.0]); cp = np.array(["C", "P", "C", "P", "C"]); ivs = np.array([0.6, 0.25, 0.3, 0.45, 0.9])
px = vs.bs_price(100.0, K, 45 / 365, ivs, cp)
got = vs.implied_vol(px, 100.0, K, 45 / 365, cp)
assert np.allclose(got, ivs, atol=1e-6), got
assert np.isnan(vs.implied_vol(np.array([0.0001]), 100.0, np.array([100.0]), 0.1, np.array(["C"])))[0]
print("1 implied vol round trip")

# ---- 2. realized vol: constant daily log return of sd s -> s*sqrt(252)
rng = np.random.default_rng(1)
r = rng.normal(0, 0.02, 60); closes = 100 * np.exp(np.cumsum(r))
hv = vs.realized_vol(closes, 30)
assert abs(hv - np.std(r[-30:], ddof=1) * math.sqrt(252)) < 1e-9
assert vs.realized_vol(closes[:10], 30) is None
print("2 realized vol")

# ---- 3. forward vol and FF formulas
fwd = vs.forward_vol(0.40, 30, 0.30, 60)
assert abs(fwd - math.sqrt((0.09 * 60 - 0.16 * 30) / 30)) < 1e-12
assert abs(vs.forward_factor(0.40, fwd) - (0.40 / fwd - 1)) < 1e-12
assert vs.forward_vol(0.60, 30, 0.30, 60) is None          # negative forward variance
assert abs(vs.forward_factor(0.3, vs.forward_vol(0.3, 30, 0.3, 60))) < 1e-12   # flat curve -> FF 0
assert vs.forward_factor(0.60, None, 0.30) == vs.FF_CAP and vs.forward_factor(0.2, None, 0.3) is None
print("3 forward vol / FF")

# ---- 4. total-variance interpolation
term = pd.DataFrame({"dte": [20, 45], "iv": [0.5, 0.3]})
w = 0.25 * 20 + (0.09 * 45 - 0.25 * 20) * (30 - 20) / 25
assert abs(vs.interp_iv(term, 30) - math.sqrt(w / 30)) < 1e-12
assert vs.interp_iv(term, 10) is None and vs.interp_iv(term, 60) is None
assert vs.interp_iv(term, 45) == 0.3
print("4 interpolation")

# ---- 5. expiry selection fetches only what brackets the targets
assert vs.needed_expiries([2, 7, 14, 28, 35, 49, 63, 91], [30, 60]) == [28, 35, 49, 63]
assert vs.needed_expiries([2, 3], [30, 60]) == []
print("5 needed expiries")


def mk_chain(spot, term_iv, today=TODAY, spread=0.02, strikes=None):
    """Synthetic chain priced at a flat-smile IV per expiry; bid/ask = price -/+ spread/2 * price."""
    strikes = strikes if strikes is not None else np.arange(round(spot * 0.8), round(spot * 1.2) + 1, 5.0)
    rows = []
    for dte, iv in term_iv.items():
        e = today + dt.timedelta(days=dte)
        for c in ("C", "P"):
            p = vs.bs_price(spot, strikes, dte / 365, iv, c)
            for k, pr in zip(strikes, p):
                rows.append({"expiry": e, "dte": dte, "strike": float(k), "cp": c, "bid": pr * (1 - spread / 2),
                             "ask": pr * (1 + spread / 2), "oi": 1000.0, "yiv": iv})
    return pd.DataFrame(rows)


# ---- 6. scan: inverted term structure -> high FF, Calendar signal; ATM IV recovered from mids
closes = 100 * np.exp(np.cumsum(np.r_[0, rng.normal(0, 0.012, 70)]))
spot = float(closes[-1])
inv = {28: 0.46, 35: 0.44, 56: 0.37, 63: 0.36}
row, term = vs.scan("INV", spot, closes, mk_chain(spot, inv), TODAY)
assert all(abs(a - b) < 2e-3 for a, b in zip(term["iv"], inv.values())), term
assert row["front_exp"] == str(TODAY + dt.timedelta(days=28)) and row["back_exp"] == str(TODAY + dt.timedelta(days=63))
assert abs(row["iv_diff_pts"] - 10.0) < 0.3 and not row["fwd_var_neg"]
assert row["ff"] > 0.2 and row["ff_pair"] > 0.2 and "Calendar" in row["signal"].split(", ")
assert row["iv_source"] == "mid" and row["earnings"] == ""
assert row["iv_hv"] > 1.3 and "Premium rich" in row["signal"]
print("6 inverted curve:", row["signal"], "ff_pair", row["ff_pair"])

# ---- 7. contango curve -> negative FF, no calendar
con = {28: 0.20, 35: 0.22, 56: 0.27, 63: 0.28}
row2, _ = vs.scan("CON", spot, closes, mk_chain(spot, con), TODAY)
assert row2["ff"] < 0 and "Calendar" not in row2["signal"]
print("7 contango:", row2["signal"], "ff", row2["ff"])
row5, _ = vs.scan("EVT", spot, closes, mk_chain(spot, {28: 0.70, 35: 0.62, 56: 0.33, 63: 0.32}), TODAY)
assert row5["ff_pair"] == vs.FF_CAP and row5["fwd_var_neg"] and "Calendar" in row5["signal"]
print("7b negative forward variance -> capped FF")

# ---- 8. earnings flags
assert vs.earnings_flag(TODAY + dt.timedelta(days=10), TODAY, TODAY + dt.timedelta(days=28), TODAY + dt.timedelta(days=63)) == "before front"
assert vs.earnings_flag(TODAY + dt.timedelta(days=40), TODAY, TODAY + dt.timedelta(days=28), TODAY + dt.timedelta(days=63)) == "between"
assert vs.earnings_flag(TODAY + dt.timedelta(days=90), TODAY, TODAY + dt.timedelta(days=28), TODAY + dt.timedelta(days=63)) == ""
row3, _ = vs.scan("ERN", spot, closes, mk_chain(spot, inv), TODAY, earn_date=TODAY + dt.timedelta(days=20))
assert row3["earnings"] == "before front" and "Calendar (earnings!)" in row3["signal"]
print("8 earnings flags")

# ---- 9. zero bids (after hours) -> falls back to Yahoo IV and says so; nothing usable -> error
ch = mk_chain(spot, inv); ch["bid"] = 0.0
row4, _ = vs.scan("AH", spot, closes, ch, TODAY)
assert row4["iv_source"] == "yahoo" and abs(row4["front_iv"] - 0.46) < 1e-9
ch["yiv"] = 0.00001
try:
    vs.scan("BAD", spot, closes, ch, TODAY); raise AssertionError("should fail")
except ValueError:
    pass
print("9 after-hours fallback")

# ---- 9b. strategy hints across the grid
H = lambda **k: vs.strategy_hint({"ticker": "XYZ", "earnings": "", "fwd_var_neg": False, "iv_diff_pts": 6.0, **k})[0]
assert H(ff_pair=0.5, iv_hv=1.5) == "Calendar" and H(ff_pair=0.5, iv_hv=1.0) == "Calendar"
assert H(ff_pair=0.5, iv_hv=1.5, iv_diff_pts=2.0) == "Calendar (weak)"
assert vs.strategy_hint({"ticker": "SPY", "ff_pair": 0.5, "iv_hv": 1.5, "iv_diff_pts": 2.0, "earnings": ""})[0] == "Calendar"
assert H(ff_pair=0.5, iv_hv=0.6) == "Calendar risky"
assert H(ff_pair=0.0, iv_hv=1.5) == "Short premium" and H(ff_pair=0.0, iv_hv=0.6) == "Long gamma"
assert H(ff_pair=0.0, iv_hv=1.0) == "Stay out"
assert H(ff_pair=-0.4, iv_hv=1.5) == "Short premium" and H(ff_pair=-0.4, iv_hv=0.6) == "Long vol"
assert H(ff_pair=5.0, iv_hv=1.5, fwd_var_neg=True) == "Event check"
assert H(ff_pair=0.5, iv_hv=1.5, earnings="between") == "Earnings"
assert H(ff_pair=None, ff=None, iv_hv=1.0) == "No data"
assert row["strategy"] == "Calendar" and row2["strategy"] == "Stay out" and row3["strategy"] == "Earnings"
print("9b strategy hints")

# ---- 10. run() with a fake loader: sorting, failures
def loader(t, front, back, today):
    if t == "ERR":
        raise ValueError("no listed options")
    return spot, closes, mk_chain(spot, inv if t == "INV" else con), None
res, terms, failed = vs.run(["CON", "INV", "ERR"], loader=loader, today=TODAY)
assert list(res["ticker"]) == ["INV", "CON"] and set(terms) == {"INV", "CON"} and "ERR" in failed
print("10 run()")

# ---- 11. vol_tab renders with a stand-in streamlit (results present)
LOG = {"errors": [], "frames": [], "warnings": []}
class Ctx:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, n): return getattr(st, n)
st = types.ModuleType("streamlit")
st.session_state = {}
st.cache_data = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
noop = lambda *a, **k: None
for n in ("subheader", "caption", "write", "markdown", "info", "line_chart", "download_button"):
    setattr(st, n, noop)
st.error = lambda m, *a, **k: LOG["errors"].append(m)
st.warning = lambda m, *a, **k: LOG["warnings"].append(m)
st.columns = lambda n, *a, **k: [Ctx() for _ in range(n if isinstance(n, int) else len(n))]
st.expander = lambda *a, **k: Ctx()
st.metric = noop
st.radio = lambda label, opts, **k: opts[0]
st.number_input = lambda label, lo, hi, val, *a, **k: val
st.checkbox = lambda label, value=False, **k: value
st.multiselect = lambda label, opts, default=None, **k: default or []
st.selectbox = lambda label, opts, **k: opts[0]
st.text_area = lambda *a, **k: k.get("value", "")
st.button = lambda *a, **k: False
st.dataframe = lambda df, *a, **k: LOG["frames"].append(df)
sys.modules["streamlit"] = st
import vol_tab
vol_tab.render()                                   # nothing scanned yet
st.session_state.update(vol_res=res, vol_terms=terms, vol_failed=failed, vol_when="now")
vol_tab.render()
assert not LOG["errors"], LOG["errors"]
assert LOG["frames"] and list(LOG["frames"][0]["ticker"])[0] == "INV"
print("11 tab renders")
print("all vol screener tests passed")
