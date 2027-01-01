# Regime & Strategy Selector

Layered scorer for QQQ-style option data (OptionCharts + Barchart exports).

    pip install -r requirements.txt
    set QQQ_DATA_DIR=C:\path\to\csvs      (or paste the folder in the sidebar, or upload the files)
    streamlit run app.py

Files are recognised by their columns, so names don't matter. Required: option history + option chain.
Optional (used when present): flow, unusual activity, DEX/GEX by expiration, GEX by strike, expected move.

Layers: direction score (price 60 / flow 25 / DEX 15, editable) -> gates (IV rank, front-back IV edge)
-> gamma regime (sign of net GEX over the trade's expiry window, near-flip buffer) -> matrix -> strikes
from expected-move bands and GEX walls. Calendars and condors are blocked when their gate fails.

Price chart: candlesticks need open/high/low. The history file only has closes, so by default the app draws
close-to-close candles (no wicks) and says so. Add a daily QQQ OHLC export (TradingView, Yahoo or Barchart CSV) to
the same folder / uploader for true candles; it is detected automatically.

Dealer cards: GEX and DEX trend (strengthening / weakening / steady, from the history file), and the aggregate gamma
flip (zero-crossing of the GEX-by-strike profile, plus the gamma-weighted per-expiry flip used for the near-flip check).

GEX intensity gauge: today's net GEX scored -100..+100 against its own range in a selectable lookback (positive and
negative sides scaled separately; 0 = zero-gamma line). Display only; it does not feed the score.

Empirical vanna (Vanna & charm section): a rolling regression of daily DEX changes on 30d IV changes (controlling for
price and gamma) gives a vanna estimate and a history from the history file alone, so no stack of daily chain files is
needed. It is noisy and backward-looking; the card shows its t-stat and cross-checks it against the chain-based number.
Replace it with real historical vanna if a data source (e.g. OptionCharts) provides one.

Open-interest change (display only, never in the score): the chain's oi_chg column is parsed ('+9 (+40.91%)'; a dash
means unknown, not zero). The Score tab shows net call/put OI change, put share of adds, one-day turnover and a
build / erode tag on the put and call walls. The Dealer map tab has the change by strike, by expiration and by
contract, with d GEX in the same units as the GEX file. The Strategies tab shows OI, change and trend for every leg.
A daily snapshot log (one row per as-of date) can be saved or downloaded so the signal can be tested once there is
enough history; one day of data cannot be backtested.

Vanna & charm and the squeeze alert (Score & regime tab): `vanna_charm.py` turns the chain's vanna and charm columns
into dealer hedge flow in shares (positive = dealers buy). Headline = OTM puts only, assuming dealers are short them; the
OTM-call side is shown as a +/- range because open interest does not say who is long. A checklist (price stretched, DEX
washout, IV rank, negative gamma, put-side vanna/charm support, 30d IV falling two sessions in a row, price stabilising)
drives a none / watch / armed / alert banner. Thresholds are judgment calls (sidebar expander), and the tab shows how often
the same trigger fired in the history file; that sample is small. The squeeze here means a dealer-driven relief rally, not
a stock short-interest squeeze. Tests: `python3 test_vanna_charm.py [folder]`.

Tests (no Streamlit needed):  python3 test_core.py <folder>, python3 test_features.py <folder>, python3 test_oi.py <folder>
(test_features blocks scipy on purpose: the app must run without it.)
`backtest_standalone.py` is the corrected standalone backtest (fixes a vol-score scaling bug in the earlier copy).

Caveats: backtest covers ~19 months in one bull regime; GEX/DEX/walls are model estimates; multi-expiry P&L is
Black-Scholes with flat IV; POP is a lognormal estimate; this is a research tool, not financial advice.

Updating: always replace app.py AND core.py together (they are versioned as a pair; app.py stops with a clear
message if core.py is out of date). On Streamlit Cloud, commit both files, then use Manage app -> Reboot.

## Gamma flip and wall levels (levels.py)
Adds a levels read on top of the existing score; it does not change the direction score, the strategy matrix or the
stay-out gate.
- **Dealer map tab, "Gamma flip and walls":** flip (all-expiry GEX-profile crossing), put wall, call wall, spot vs flip,
  position inside the wall range (0% = put wall, 100% = call wall) and a zone label such as
  `at put wall | above flip`, with the stance that follows and invalidation levels.
- **Strategies tab, "Level-anchored candidates":** short strikes placed against the walls instead of the expected-move
  edge (put credit under the put wall, call credit over the call wall, condor on the walls, or debit spreads that
  target a wall when spot is below the flip or has broken a wall). The matrix strategies also get "Level:" notes
  saying whether each short strike has a wall buffer.
- **Dealer map tab, "Flip / wall history test":** forward 1 / 5 session moves and how often the walls held, by zone.
  It reads levels from the daily snapshot log (which now also stores the wall GEX sizes), or from the option-history
  file if it has `Gamma Flip`, `GEX Put Wall` and `GEX Call Wall` columns. Closes only, so intraday touches are not
  seen; rows with fewer than 20 observations are flagged as anecdotes.
Tests: `python3 -I test_levels.py <folder_with_the_csvs>`.


## Donchian screener tab
Seventh tab ("Donchian screener"); it also appears before any option files are loaded. It scans the S&P 500 (or your own
tickers) for breakout, pullback, squeeze and failed-breakout setups, grades them with ADX and ATR, and charts any hit.
Files: `screener_tab.py` (UI) and `donchian_screener.py` (logic, also runnable alone: `python3 donchian_screener.py AAPL MSFT`).
Needs `yfinance` and `lxml` (see requirements.txt) and internet access from wherever the app runs.
Tests: `python3 test_screener_tab.py` (tab, stand-in Streamlit) and `python3 test_screener.py` (screener logic).

## Portfolio tab
"Portfolio" tab (after Gamma screener; also available before any option files are loaded). Three sections:
- **Positions & advice**: one row per leg (trade name groups legs into a calendar, spread, condor...). Shows cash, open P&L,
  equity, portfolio return, capital at risk, and for each trade a BOOK PROFIT / HOLD / CUT LOSS / ADJUST call with the reasons,
  breakevens at the first expiry, probability of profit, Greeks, a payoff chart (today vs first expiry) and an IV what-if slider.
  "Fetch live prices & marks" pulls spot and mid prices from Yahoo (delayed); marks you type win over model prices.
- **Evaluate a trade**: pick a structure (long call/put, verticals, straddle/strangle, iron condor, calendars, double calendar,
  diagonals), set strikes and expiries, and see cost, max profit / loss, breakevens, probability of profit, expected value,
  sizing against your per-trade risk budget and cash, then add it to the portfolio.
- **Closed trades & return**: realised P&L, win rate, profit factor, and the total portfolio return.

Rules (stop-loss, targets, time exits, "tested" distance) are editable under "Account, model and rules". Calendars and diagonals are
valued at the first expiry with each leg's IV held fixed; there is no payoff curve at the later expiry because the long leg's result
depends on what you do next. Positions live in the browser session: use the download buttons to keep them and import them later.
Files: `portfolio_tab.py` (UI) and `portfolio_core.py` (pricing, breakevens, advisor, portfolio maths; no scipy).
Tests: `python3 -m pytest test_portfolio_core.py -q`.

## Link
https://dealerpositioningbacktest-vydwrk6jfuj4ysbptutjxa.streamlit.app/


## Forward factor tab
Replaces the old Vol screener (also available before any option files are loaded). Search a ticker and every
front/back expiry pair is ranked by forward factor, highest first, with free yfinance option chains.
Files: `ff_tab.py` (UI) and `ff_core.py` (logic, numpy/pandas only). Tests: `python3 test_ff.py`.

- Forward vol = sqrt((IV2^2 T2 - IV1^2 T1) / (T2 - T1)); forward factor = IV1 / forward vol - 1. T in calendar days.
- Calls and puts are ranked separately, using ATM IV solved from the bid/ask mid.
- Defaults: front >= 4 DTE, back <= 120 DTE, back / front <= 3, forward factor >= 0.20, leg OI >= 100.
- Pairs with the company's earnings on or before the back expiry are hidden by default.
- Negative forward variance has no forward factor; those pairs sit at the bottom under "Show all pairs".

### Debit calculator (second sub-tab)
Pick front and back expiry, a common strike, call or put, and enter the debit paid. Back price = front mark + debit;
both IVs are solved with Black-Scholes (editable risk-free rate, default 4%, no dividends), then forward vol and forward
factor. Front mark and stock price can be overridden. File: `ff_debit.py`. The pair scanner uses a different IV method
(ATM, forward from put-call parity), so its numbers are not directly comparable.

**Max debit:** the highest debit that still gives the target forward factor (default 20%, editable). Forward vol =
front IV / (1 + target) is turned back into a back IV and back price; max debit = back price - front mark, rounded down.
It depends on the front mark and stock price, so recalculate before entering. IVs are not ex-earnings: a warning shows
when earnings fall on or before the back expiry.

## Portfolio tab: impact of IV changes
Under the payoff chart in both "Positions & advice" (trade detail) and "Evaluate a trade": forward factor per calendar,
the change in today's value for separate front and back IV moves, P&L and breakevens at the first expiry for several back
IV levels, and the back IV cushion at today's stock price. Files: `iv_impact.py`. Tests: `python3 test_iv_impact.py`.

## Portfolio tab: delta or vega hedge
In "Positions & advice" (trade detail, under the Greeks) the tab stress-tests the selected trade with full repricing: spot
up / down by a third of the first-expiry expected move (delta + gamma) against parallel and front / back IV shifts of 5 pts
(vega). The bigger worst-case loss is flagged as the main threat (within 25% counts as both; under 5% of the amount at risk
as neither). It then lists 4-5 alternatives for that side, each with the whole trade's delta / vega / theta after the hedge,
the cost and the max risk. Delta: buy or short shares, a single call / put, a debit vertical, a credit vertical, re-centre
the structure. Vega: a credit vertical, an iron condor, roll the long leg nearer, trim, a short strangle (long vega); or a
long-dated option, straddle, ATM calendar, trim, a long-dated strangle (short vega). Sliders set how much delta / vega to
hedge (default 100% / 50%) and which expiry to hedge in. Black-Scholes, flat IV per expiry, no skew: check real quotes.
Files: `greek_hedge.py`. Tests: `python3 test_greek_hedge.py`.

## Forward factor tab: Asset scanner
Ranks the Liquid list, S&P 500 or your own tickers by forward factor for a 20d / 30d or 30d / 60d pair (dropdown),
using the nearest listed expiries and ATM IV from Yahoo. Defaults: forward factor >= 20%, leg OI >= 500, names with
earnings on or before the back expiry hidden. Files: `ff_assets.py`. Tests: `python3 test_ff_assets.py`.

## Debit spread scanner
Forward factor tab, "Debit spread scanner" (`spread_scanner.py`). Scans the liquid list, S&P 500 or your own tickers for
call and put verticals whose debit is at most 40% of the strike width, ranked by expected payoff at 30-day realised
vol divided by the debit (or reward/risk, chance of profit, breakeven distance).
Tests: `python3 test_spread_scanner.py`.
