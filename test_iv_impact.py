"""Tests for iv_impact.py (no network, no real Streamlit)."""
import datetime as dt, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd

LOG = {"frames": [], "success": [], "metrics": {}}
class Col:
    def slider(self, label, lo, hi, val, **k): return val
    def metric(self, label, value): LOG["metrics"][label] = value
st = types.ModuleType("streamlit")
st.subheader = st.caption = st.markdown = st.warning = lambda *a, **k: None
st.success = lambda m: LOG["success"].append(m)
st.columns = lambda n: [Col() for _ in range(n)]
st.dataframe = lambda df, **k: LOG["frames"].append(df)
sys.modules["streamlit"] = st
import portfolio_core as pc
import iv_impact as iv

TODAY, E1, E2 = dt.date(2026, 12, 8), dt.date(2026, 12, 18), dt.date(2026, 12, 31)
rows = [(365, E1, -1, 19.46, 62.0), (365, E2, 1, 22.17, 49.9), (320, E1, -1, 6.59, 65.0), (320, E2, 1, 9.61, 54.0)]
df, issues = pc.normalize_positions(pd.DataFrame(
    [{"trade": "t", "underlying": "TSM", "type": "P", "strike": k, "expiry": e, "qty": q, "entry_price": p,
      "iv_pct": v, "mark": None} for k, e, q, p, v in rows], columns=pc.POSITION_COLS))
assert not issues
legs = pc.resolve_legs(df, {"TSM": 338.32}, {"TSM": 0.55}, TODAY, 0.04)
m = pc.analyze_trade(legs, 338.32, TODAY, 0.04)
assert abs(m["cost"] - 573) < 1e-6

ff = iv.forward_factors(legs, E1, TODAY)
assert list(ff["Forward factor %"]) == [62.9, 48.8], ff
pnl = lambda s: iv.pnl_at_first(legs, m["cost"], [338.32], E1, s, 0.04)[0]
assert abs(pnl(0) - 381) < 3 and abs(pnl(-0.05) - 184) < 3
c, why = iv.cushion(legs, m["cost"], 338.32, E1, 0.04)
assert why is None and abs(c + 0.099) < 0.003 and abs(pnl(c)) < 0.5
ch = lambda f, b: iv.change_today(legs, 338.32, TODAY, E1, f, b, 0.04)
assert ch(0.05, 0) < 0 < ch(0, 0.05) and abs(ch(0, 0)) < 1e-9
assert float(legs["iv"].iloc[0]) == 0.62                      # shifting never mutates the input

iv.render(legs, m, TODAY, 0.04)
assert len(LOG["frames"]) == 4 and "9.9 pts" in LOG["success"][0]
assert list(LOG["frames"][2]["Back IV"]) == ["+5 pts", "unchanged", "-5 pts", "-10 pts"]

one = legs[legs["expiry"] == E1].reset_index(drop=True)       # single expiry: today's impact only
LOG["frames"].clear()
iv.render(one, pc.analyze_trade(one, 338.32, TODAY, 0.04), TODAY, 0.04)
assert len(LOG["frames"]) == 1 and "IV pts" in LOG["frames"][0]
assert iv.cushion(one, 0, 338.32, E1)[1] == "single expiry"
print("all IV impact tests passed")
