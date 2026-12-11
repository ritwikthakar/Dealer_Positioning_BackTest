"""Tests for levels.py (flip / wall features, zones, history stats, level-anchored candidates).
Usage: python3 -I test_levels.py [folder_with_the_8_csvs]   (the folder run is skipped when it has no option files)"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
import core  # noqa: E402
import levels  # noqa: E402

# ---- zones
assert levels.wall_state(340.5, 340.0, 350.0) == "at put wall"          # 0.15% above the put wall
assert levels.wall_state(345.0, 340.0, 350.0) == "inside walls"
assert levels.wall_state(338.0, 340.0, 350.0) == "below put wall"
assert levels.wall_state(352.0, 340.0, 350.0) == "above call wall"
assert levels.wall_state(349.9, 340.0, 350.0) == "at call wall"
assert levels.wall_state(345.0, float("nan"), float("nan")) == "n/a"
assert levels.flip_state(340.5, 338.5) == "above flip"
assert levels.flip_state(338.0, 338.5) == "near flip"
assert levels.flip_state(330.0, 338.5) == "below flip"
assert levels.flip_state(330.0, float("nan")) == "n/a"

# ---- features on today's AAPL levels
f = levels.level_features(340.5, 338.5, 340.0, 350.0, put_gex=-347e6, call_gex=288e6, em_lo=332.6, em_hi=348.5)
assert abs(f["flip_dist_pct"] - 2.0 / 340.5) < 1e-9
assert abs(f["range_pos"] - 0.05) < 1e-9 and abs(f["wall_gap_pct"] - 10 / 340.5) < 1e-9
assert f["zone"] == "at put wall | above flip" and f["walls_inside_em"] is False
assert abs(f["wall_ratio"] - 288 / 347) < 1e-9

# ---- bias
b = levels.level_bias(f, "Neutral")
assert b["builders"][0] == "put_credit" and "condor" in b["builders"] and b["notes"]
assert levels.level_bias(levels.level_features(330, 338.5, 340, 350), "Neutral")["builders"] == ["put_debit"]      # below put wall
assert levels.level_bias(levels.level_features(355, 338.5, 340, 350), "Neutral")["builders"] == ["call_debit"]     # above call wall
bf = levels.level_bias(levels.level_features(344, 348, 340, 350), "Mild Bearish")                                   # below flip
assert bf["builders"] == ["put_debit", "call_debit"] and "Negative-gamma" in bf["stance"]
assert "condor" not in bf["builders"]
assert levels.level_bias(levels.level_features(345, float("nan"), float("nan"), float("nan")))["builders"] == []

# ---- level_frame: snapshot-log names and history-file names
log = pd.DataFrame({"asof": ["2026-12-01", "2026-12-02"], "spot": [1.0, 2.0], "agg_flip": [0.9, 1.9],
                    "put_wall": [0.8, 1.8], "call_wall": [1.2, 2.2]})
lf = levels.level_frame(log)
assert list(lf.columns[:5]) == ["date", "spot", "flip", "put_wall", "call_wall"] and len(lf) == 2
hist = pd.DataFrame({"Date": ["2026-12-01"], "Close Price": [10.0], "Gamma Flip": [9.5], "GEX Put Wall": [9.0],
                     "GEX Call Wall": [11.0]})
assert levels.level_frame(hist).loc[0, "put_wall"] == 9.0
assert levels.level_frame(pd.DataFrame({"Date": ["2026-12-01"], "Close Price": [10.0]})) is None   # no level columns
assert levels.level_frame(None) is None

# ---- history: forward stats on a constructed series
dates = pd.bdate_range("2026-01-05", periods=40)
spot = 100 + np.sin(np.arange(40) / 3) * 2
df = pd.DataFrame({"date": dates, "spot": spot, "flip": 99.0, "put_wall": 97.0, "call_wall": 103.0,
                   "put_wall_gex": -2e6, "call_wall_gex": 1e6})
lh = levels.level_history(df)
assert lh["zone"].iloc[0] == "inside walls | above flip"
assert lh["ret_1d"].iloc[-1] != lh["ret_1d"].iloc[-1]          # last row has no forward close (NaN)
assert lh["inside_1d"].dropna().eq(1.0).all()                  # the series never leaves 97-103
assert abs(lh["wall_ratio"].iloc[0] - 0.5) < 1e-9
st = levels.wall_stats(lh, 1, "zone")
assert st.iloc[-1]["group"] == "All" and st.iloc[-1]["n"] == 39 and st.iloc[-1]["inside_walls"] == 1.0
assert st.iloc[-1]["reliable"] is True or st.iloc[-1]["reliable"] == True  # noqa: E712
assert levels.wall_stats(lh.head(3), 1, "zone", min_n=20).iloc[-1]["reliable"] == False  # noqa: E712

# a gap in the snapshot log must not stretch a 1-session horizon
gap = df.iloc[[0, 1, 2, 20, 21]].reset_index(drop=True)
lg = levels.level_history(gap, horizons=(1,))
assert pd.isna(lg["ret_1d"].iloc[2]) and not pd.isna(lg["ret_1d"].iloc[0])

# a break of the put wall is counted
brk = df.copy()
brk.loc[10, "spot"] = 95.0
lb = levels.level_history(brk)
assert lb["broke_put_1d"].iloc[9] == 1.0 and lb["inside_1d"].iloc[9] == 0.0

# ---- snapshot log carries the wall GEX sizes
assert core.SNAP_COLS[-2:] == ["put_wall_gex", "call_wall_gex"]
assert re.search(rf'EXPECTED_CORE = "{re.escape(core.CORE_VERSION)}"', open("app.py", encoding="utf-8").read())

# ---- end to end on the real files, when a folder with them is available
folder = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads"
data = core.load_folder(folder) if os.path.isdir(folder) else {}
if {"history", "chain", "gex_strike"} <= set(data):
    opts = {"flow_contrarian": False, "flow_min_dte": 1, "t_mild": 0.10, "t_strong": 0.30, "reg_min_dte": 1,
            "reg_max_dte": 45, "flip_buffer": 0.01, "edge_threshold": 1.5, "top_n": 5,
            "structure": {"vert_dte": 18, "em_fraction": 0.75, "width": 10, "cal_front_dte": 10, "cal_gap": 30,
                          "diag_front_dte": 5, "diag_gap": 7}}
    R = core.analyse(data, core.DEFAULT_WEIGHTS, opts)
    L = levels.analyse_levels(R)
    levels.annotate(R["strategies"], L["features"])
    levels.annotate(R["strategies"], L["features"])                 # idempotent
    for s in R["strategies"]:
        assert sum(str(w).startswith("Level:") for w in s.warnings) <= 4
    F = L["features"]
    print("zone:", F["zone"], "| stance:", L["bias"]["stance"])
    print("flip", F["flip"], "put wall", F["put_wall"], "call wall", F["call_wall"], "spot", round(F["spot"], 2),
          "range_pos", round(F["range_pos"], 2), "ratio", F["wall_ratio"])
    for n in L["bias"]["notes"]:
        print("  note:", n)
    assert L["strategies"], "expected at least one level-anchored candidate"
    for s in L["strategies"]:
        legs = " | ".join(f"{'+' if l.qty > 0 else '-'}{abs(l.qty)} {str(l.exp.date())[5:]} {l.strike:g}{l.cp}" for l in s.legs)
        print(f"- {s.name:32s} {legs:50s} debit {s.debit_nat:6.2f} maxP {s.max_profit:7.0f} maxL {s.max_loss:7.0f} "
              f"elig {s.eligible} [{s.source}]")
        for w in s.warnings:
            print("     ", w)
    row = core.snapshot_row(R)
    assert row["put_wall_gex"] < 0 < row["call_wall_gex"] and list(row) == core.SNAP_COLS
else:
    print("(no option files found: skipped the end-to-end run)")

print("levels tests passed")
