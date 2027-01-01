"""Tests for spread_scanner.py (no network). Run: python3 test_spread_scanner.py"""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import ff_core as ff
import spread_scanner as ds

TODAY = dt.date(2026, 12, 8)
EXP = TODAY + dt.timedelta(days=45)


def chain(spot=100.0, iv=0.30, quoted=True):
    ks = np.arange(70, 131, 2.5)
    rows = []
    for cp in "CP":
        for k, p in zip(ks, ff.bs_price(spot, ks, 45 / 365, iv, cp)):
            rows.append({"strike": k, "cp": cp, "bid": p * 0.98 if quoted else 0.0,
                         "ask": p * 1.02 if quoted else 0.0, "oi": 1000.0, "last": p})
    return pd.DataFrame(rows)


def loader(t, target, today):
    if t == "BAD":
        raise ValueError("no expiry near 45d")
    closes = pd.Series(100 * np.exp(np.cumsum(np.tile([0.025, -0.025], 40))))
    return 100.0, closes, EXP, chain(quoted=t != "SHUT"), (TODAY + dt.timedelta(days=10) if t == "ERN" else None)


assert ds.pick_expiry([TODAY + dt.timedelta(days=n) for n in (17, 38, 52, 101)], TODAY, 45) == TODAY + dt.timedelta(38)
assert ds.pick_expiry([TODAY + dt.timedelta(days=101)], TODAY, 45) is None
print("1 expiry selection")

res, failed, loaded = ds.run(["AAA", "BAD", "ERN", "SHUT"], 45, loader=loader, today=TODAY)
assert list(failed) == ["BAD"] and loaded == 3 and set(res["ticker"]) == {"AAA", "ERN"}
assert (res["debit"] <= 0.40 * res["width"] + 1e-9).all() and (res["reward_risk"] >= 1.5 - 1e-9).all()
calls, puts = res[res["side"] == "Call"], res[res["side"] == "Put"]
assert (calls["short_strike"] > calls["long_strike"]).all() and (puts["short_strike"] < puts["long_strike"]).all()
assert (calls["breakeven"] > calls["long_strike"]).all() and (puts["breakeven"] < puts["long_strike"]).all()
assert (res["natural_debit"] > res["debit"]).all() and (res["pop"] > res["p_max"]).all()
assert (res["value_vs_debit"] > 1).mean() > 0.9          # realised vol about 40% vs implied 30%
print("2 the 40% rule and spread shape")

view = ds.select(res)
assert set(view["ticker"]) == {"AAA"} and len(view) == 2          # earnings hidden, one per side
assert view["value_vs_debit"].is_monotonic_decreasing
assert (view["long_delta"].abs().between(0.35, 0.60)).all()
assert (ds.select(res, max_debit_pct=90)["debit_pct"] <= 40 + 1e-9).all()     # cannot be loosened
assert (ds.select(res, natural=True)["natural_pct"] <= 40 + 1e-9).all()
assert "ERN" in set(ds.select(res, no_earn=False)["ticker"])
print("3 filters")

late, _, _ = ds.run(["SHUT"], 45, use_last=True, loader=loader, today=TODAY)
assert len(late) and (late["price_source"] == "last").all() and late["natural_debit"].isna().all()
assert len(ds.select(late))
print("4 after-hours fallback")
print("all debit spread scanner tests passed")
