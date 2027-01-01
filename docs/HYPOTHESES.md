# Pre-registered studies

Each study below is written down, with its hypothesis, exact rules, parameter grid and pass criteria, and committed
**before** it is run on the data. Results go to `docs/results/`, produced by the named script in `research/`.
Validation code: `lts/validate.py`. Costs: `lts/fees.py` (config.trade). Nothing here is changed after the run;
a correction would be a new, dated entry.

## Pass bar (all trade-rule studies)

A variant passes only if, in **discovery**:

- at least 150 trades over at least 60 days;
- at least **+0.10R per trade after all costs** (R = the stop distance; fees, slippage and funding included);
- day-clustered t ≥ 3 **after the Holm correction** for every variant of that study's grid;
- at least 60% of calendar months positive;

and then, with its rules frozen (`docs/results/<study>_frozen.json`), in **confirmation**: positive with t ≥ 2.
Every report also gives results by market regime (equal-weight altcoin index above / below its 50-day mean,
`validate.alt_regime`) and by side.

Common data: Binance USDT-M perps; hourly candles, daily candles and settled funding from the local database
(13 Oct 2025 – 16 Nov 2026); 5-minute and 1-minute candles fetched from Binance into `research_data/`.

---

## P0. Reproduce the published year results (registered 25 Nov 2026)

Not a hypothesis test: a check that the rebuilt data and code give the published numbers.

- Events: `grindlab.build(days=390)` with the window ending 16 Nov 2026 23:35 UTC (when the original table was
  built). Published: 63,528 moments, 389 days, 519 coins. **Done before registration: reproduced exactly**
  (`docs/results/build_events.txt`).
- §25 R3 (`research/reproduce_r3.py`): 5x +2% / −1%, 24h, entry at the first 5-minute open after the hour close,
  stop first inside a 5-minute candle, costs from config. Published: 539 grinds; won 38.0%, −0.084% per trade,
  5 of 14 months positive; first 7 months 36.5% / −0.11%, last 7 months 39.6% / −0.01%; all grinds 33.7% /
  −0.20% and 32.3% / −0.24%. Also the other three plans (10x 34.3% / −0.211%, 3x 26.3% / −0.089%,
  2x 15.2% / −0.113%).
- §27 runners (`research/reproduce_runners.py`): the table in DESIGN.md §27 (winners, best point, reach +3/+5/+10%,
  "before falling back to +1%", back to +1%, back to entry, 24h close).
- Any difference from the published numbers is reported, not explained away.
- The same script writes `lts/models/steady_history.json` (review item 13).

## P1. Live-parity replay of the steady rule (registered 25 Nov 2026)

**Question:** the year's 38% for R3 was measured once per coin and side per 12h, at the first early-grind
detection on a clock-hour close. Live (until 25 Nov 2026) checked R3 every 5 minutes on rolling hours and
re-sent. What does the year give under the live behaviour?

Replay (`research/parity.py`), on every coin, for every 5-minute end in the span of the year events (22 Oct 2025 – 15 Nov 2026):

1. Rolling hours: the last 30 one-hour bars ending at that 5-minute end, built from 5-minute candles
   (`grindlab._rolling_hours`; on an hour close these equal the clock hours). Early-grind mask and R3 on them,
   exactly `grindlab.early_grind_mask` and `grindsignal.steady` (R3 needs only the last 25 bars, so older history
   does not change it).
2. Recording, exactly `service.grinds_to_record` with `steady_eval = rolling_5m`: a coin and side is recorded at
   detection when it has no record in the last 55 minutes, or when it meets R3 now and did not at its last record.
3. Sending: a recorded grind that meets R3 is sent unless the coin has an open signal (either side), or the coin
   lost in the last 4h (`RiskState` for grindsig as it was: no daily stop, no streak stop, no cap).
4. Each signal: 5x +2% / −1%, 24h, entry at the open of the 5-minute candle starting at that end (live enters at
   the Weex price about 1–2 minutes later), stop first inside a candle, costs from config. A signal stays open
   until its exit; then the coin can be sent again.
5. Variants reported side by side: (a) as above; (b) (a) plus the level-in-way skip (`skip_if_level_blocks`, on
   live since 19 Nov); (c) `hour_close_first` (the new default) — must reproduce P0's 539-trade R3 result up
   to the entry-candle convention.
6. Reported for each: trades, per day, win rate, net per trade, day-clustered t, months positive, and the share
   of signals that were a repeat on the same coin and side within 24h.

Coverage check (because 5-minute candles are fetched only around coin-hours near the rule — 24h move ≥ 6%,
24h R² ≥ 0.6, ≥ 12/24 hours its way, 6h move ≥ 2% at a neighbouring hour close): on 13 Oct – 16 Nov 2026,
where the local database holds 5-minute candles for every coin, the full replay is also run without the
prefilter, and the number of R3 detections the prefilter would have missed is reported.

## B1. Breakouts with a wide stop and a high reward:risk (registered 25 Nov 2026)

**Hypothesis:** an hourly (or 4-hourly) close beyond a multi-day high/low, the first such break in 72h, is
followed by continuation large enough that a wide-stop, 2–4R bracket is profitable after all costs, and better
than the same bracket at a random time on the same coin.

- Data: hourly candles 13 Oct 2025 – 16 Nov 2026 (`klines_1h`). Universe at the signal: 24h quote volume
  ≥ $5M, ≥ 21 days of hourly history.
- **Entry signal** (long; shorts mirror): the close of bar t is above the highest high of the N bars before
  it, N ∈ {24h, 3d, 7d, 20d}, and no close above that N-high happened in the previous 72h (first break).
  - Variants: all breaks / only with that bar's quote volume ≥ 2 × the mean hourly quote volume of the previous
    168h; hourly close / 4h close (UTC 4h bars, the 4h close above the N-high of the bars before that 4h bar).
  - 16 entry variants (4 levels × 2 volume × 2 timeframes) × 2 sides.
- **Entry:** market at the open of the next hourly candle.
- **Stop:** (a) fixed 5%; (b) structural: the broken level − 0.5 × ATR(14, hourly) (long), skipped when that
  is under 0.5% or over 15% from entry.
- **Targets:** 2R, 3R, 4R (10% / 15% / 20% with the 5% stop). **Time stops:** 24h, 72h, 7 days, at the close.
- If target and stop are both inside one hourly candle, the stop counts. The target is checked from the entry
  candle on (the stop too).
- **Costs:** taker + slippage on entry, stop and time exits; taker on the target (main) and maker on the target
  (reported variant, not a separate hypothesis); funding paid or received at every settlement held (settled
  rates from `funding`; a long pays a positive rate).
- **Control:** for each trade, 5 entries at random hour opens within ±3 days on the same coin and side (not
  inside the 6h around the real entry), with the same stop distance (%) and exit rule. Timing information =
  real minus the mean of its controls (day-clustered t), as in DESIGN.md §14.
- **Grid / family for Holm:** 16 entries × 2 sides × 2 stops × 3 targets × 3 time stops = 576 variants.
- **Split:** discovery = entries before 1 Jun 2026; confirmation = 1 Jun – 16 Nov 2026 (locked).
- **Report** per variant that is in the top 10 of discovery, and for every passing one: win rate vs the
  break-even win rate, net % per trade, % on margin at 5x, max drawdown (cumulative R in time order), t (raw and
  corrected), months positive, trades per day, by regime and side, and the timing-vs-control difference.
- **Break-even win rates to confirm in code (5x, taker TP):** +10%/−5% ≈ 34.8%, +15%/−5% ≈ 26.1%,
  +20%/−5% ≈ 20.9%; current +2%/−1% ≈ 40.8% (`research/b1_breakouts.py` prints them).

## B2. Why the big daily movers are not caught (registered 25 Nov 2026)

**Questions:** for coins that move ≥ 15% in a UTC day, when could the scanner first have flagged them, how much
of the move was still ahead, how many lookalikes did the same logic flag at those moments, and how do the plans
do on each group?

- **Big mover:** a UTC day whose daily candle moved ≥ 15% open to close (either way), coin in the universe
  (24h quote volume ≥ $5M at that day's start), 13 Nov 2025 – 15 Nov 2026.
- **Flag (primary, hour-close logic):** the first clock-hour close inside that day where
  `grindlab.early_grind_mask` fires in the move's direction (hourly bars: complete for every coin).
  **Flag (live logic):** the first 5-minute end inside that day where the mask fires on rolling hours
  (5-minute candles fetched around every big-mover day); reported as how many minutes earlier it is.
- **Still ahead:** side × (day close − price at the flag) / side × (day close − day open); also the share of the
  day's best extreme still ahead.
- **Lookalikes:** at each primary flag time, every other coin whose mask fires at the same hour close in the same
  direction and whose own UTC day moves < 15% that way.
- **Plans replayed on both groups**, entry at the next 5-minute open after the flag: 5x +2% / −1% (24h), and B1's
  fixed-5%-stop brackets (2R, 3R, 4R; 72h), costs and funding as in B1. Descriptive comparison (the mover group is
  defined with hindsight, so its results are not a tradable rule); the lookalike-included group is the tradable one.
- **Stop-first check:** for a random sample of 600 flags (300 movers, 300 lookalikes; seed 25), 1-minute candles for
  the 24h after entry; the 5x plan's win rate on 1-minute candles (stop first inside a 1-minute candle) against the
  same trades on 5-minute candles; reported as the change in win rate and in net per trade.

## B3. Execution costs: limit entries and reduce-only limit take-profits (registered 25 Nov 2026)

**Question:** how much of the fee drag can resting orders remove, and what does adverse selection cost?

- **Weex rules** (official API documentation, read 25 Nov 2026 — see the B3 report): `POST /capi/v3/order`
  accepts `type=LIMIT` with `reduceOnly=true` and `timeInForce=POST_ONLY`; exchange info lists
  makerFeeRate 0.0002 / takerFeeRate 0.0008. Whether a filled reduce-only limit close is charged the maker
  rate is **not documented**; the report says so, and the trader's own fills are the only evidence.
- **Sample:** every all-day steady (R3) grind of P0, and 2,000 random other early grinds (seed 25), 1-minute
  candles from 15 minutes before to 24h after entry.
- **Limit entry:** a limit at the signal price (the hour close), resting 15 minutes; it fills only if price
  trades through it by at least one tick (Binance tick size from `exchangeInfo`, as a proxy for Weex); otherwise
  no trade. **Reduce-only limit TP** at +2%: fills only when price trades at least one tick beyond it.
  Stop: market (taker + slippage) at −1% from the fill.
- **Measured:** fill rate; win rate of filled trades vs all trades (adverse selection); net per trade with
  (a) market in / taker TP (today), (b) limit in / taker TP, (c) market in / maker TP, (d) limit in / maker TP;
  missed winners (target reached but the entry never filled).
- **Also:** the best §14 sweep variant (short after a 24h-high sweep, market entry, stop 1 ATR beyond the wick,
  3R) re-run with the maker-TP fill rule and costs on its hourly candles.
- **Compared with** the trader's fills recorded in `my_trades` (fee per fill vs maker/taker rates).
- Pass bar as above for (b)–(d) as rules (family: 3 variants × 2 samples).

## B4. Sweeps with liquidations and order books (registered 25 Nov 2026; to run from 16 Jan 2027)

- Code now (`lts/sweeps_micro.py`): sweep detection (`lts/sweeps.py`) joined with liquidations (USD liquidated
  on each side in the 15 minutes before / after the sweep candle, and a cascade flag: ≥ 3 × the coin's median
  15-minute liquidations) and order-book snapshots (`book_snapshots`: depth imbalance within 0.5/1/2% and the
  wall nearest the swept level, at the last snapshot before and the first after the sweep); maker entries back
  at the swept level.
- **Refuses to evaluate** before 60 days of liquidation and book data exist (data since 16–17 Nov 2026, so about
  16 Jan 2027). Discovery = the first 60 days; confirmation = everything after, locked until at least 30 more
  days have passed and the discovery rules are frozen.
- Known limits, stated in every report: the Binance liquidation stream sends at most one event per coin per
  second (bursts are undercounted); books are snapshotted every 5 minutes for about 120 coins.
- Feature candidate: Binance → Weex lead-lag — the correlation of Weex 1-minute returns with Binance 1-minute
  returns k minutes earlier (k = 0…5) and the lag with the highest correlation (`lts/leadlag.py`).
- Pass bar as above; its grid is fixed in the code before the first evaluation.

## Part C. Signal policy (registered 25 Nov 2026)

Not a study. Implemented behind config: a grind signal is sent only when the selecting rule's expected net
after costs (its record in `lts/models/steady_history.json`, from P0/P1) is positive; a track may go live only
after it passes the bar above and then has at least 30 closed live paper trades sent under that exact rule.

---

# Redesign round (registered from 1 Jan 2027)

**Correction.** DESIGN.md sections 13 and 14 say order-book depth and long open-interest history are not available
for free. That was wrong: Binance's public archive (data.binance.vision) has order-book depth every 30 seconds
(`bookDepth`) and 5-minute open interest, long/short ratios and taker ratio (`metrics`) for past dates. Real
liquidation prints are not in it; those exist only in this project's own recording (since 16-17 Nov 2026).

**Periods.** Development = up to 16 Nov 2026 (already used by every earlier study). Forward = 17 Nov - 31 Dec 2026:
no study has looked at it. It is used once per frozen rule, never to choose between ideas.

## P2. Forward test of the frozen rules on 17 Nov - 31 Dec 2026 (registered 1 Jan 2027, before fetching the data)

- **Rules, frozen since 25 Nov 2026:** the steady rule as `hour_close_first` (`grindsignal.steady`, first early-grind
  detection per coin and side per 12h), and for comparison every early grind without a filter.
- **Plan:** the trader's 5x +2% / -1%, 24h, market entry at the next 5-minute open, stop first, costs from config.
- **Data:** hourly/daily candles and funding refreshed into a copy of the local database; coins listed since are
  included, delisted coins keep the candles they had. `grindlab.build` with the window ending 1 Jan 2027 00:00 UTC.
- **Expectation from the year:** steady 38.0% won, -0.084%; all grinds 33.0% won, about -0.23%; break-even 40.8%.
- **Reading:** the steady rule is called "holding up" only if its net is above all grinds' net in this window, and
  "working" only if its net is above zero with day-clustered t >= 2. About 60 trades are expected, so a result
  between those is "undecided", whatever its sign.
- Script: `research/p2_forward.py` -> `docs/results/p2_forward.txt`.

## R1. Redesign study on the new data (registered 1 Jan 2027, before the archive files were downloaded)

Three independent reviews (published evidence, system design, sceptic) fed this list. Agreed starting point: an early
grind has no drift (gross about 0 at every stop width), so a filter must add real information, and only a few
filters can be tested honestly.

**Corrections to earlier studies, applied from here on**
- *Survivorship:* 0 of the 519 coins studied had been delisted. Coins Binance has since closed are added back
  wherever it still serves their candles, for the time they traded (positive volume).
- *Statistics:* `validate.stats` paired a trade-weighted mean with a day-weighted t. A rule must now reach the bar on
  **both** t's (day-weighted, and trade-weighted clustered by day) and stay positive without its best 5 days.
- *REPORT.md's "the tight stop is the binding problem"* is withdrawn: see the sceptic's table, re-run in R1.

### Part H - which grinds, or when (the trader's own plan: 5x +2% / -1%, market entry, 24h)

**Base:** first hour-close early-grind detection per coin and side per 12h with side x 24h move >= 8%, 24h R^2 >= 0.8,
>= 15 of 24 hours its way (section 25's all-day condition, without the 6h one: about 10 a day).
s = side; "ahead" = the target's side of the book. Every archive row is used only if stamped at least **10 minutes**
before the entry (depth: 60 seconds), because `metrics` stamps are reported to have shifted by 5 minutes in 2026.

| Id | Rule (take the grind only if) | Idea |
|---|---|---|
| H1 | Fuel / median ahead-side `notional` at 2% over the last 10 min >= 0.5 | estimated liquidations our way, large against resting orders |
| H2 | instead of the hour close: first 5-minute mark in the next 60 min with 15-min open interest >= +1%, 15-min return our way and taker ratio our way | enter when new money arrives (timing) |
| H3 | ln(OI now / OI 6h ago) >= 0 | new positions, not covering |
| H4 | ln(depth 1% behind, now / 6h ago) - ln(depth 1% ahead, now / 6h ago) >= 0.3, 30-min medians | the book refills behind the move |
| H5 | the median 24h ln-OI change of the 40 most traded coins is not below its own trailing 30-day 20th percentile | stand aside when the market deleverages |
| H6 | s x 24h change of [ln top-trader position ratio - ln global account ratio] >= 0.10 | large accounts with us, crowd against |

*Fuel (estimated liquidation map).* For each 5-minute bar j of the last 7 days and leverage L = 10/20/25/50 with
weights 0.4/0.3/0.2/0.1: mass = w_L x max(OI_j - OI_(j-1), 0) x product over k>j of min(1, OI_k/OI_(k-1)). Price P_j = the
bar's typical price. Shorts liquidate at P_j(1 + 1/L - 0.01), longs at P_j(1 - 1/L + 0.01). A cluster is removed once
a later high (shorts) / low (longs) reached it. Fuel = sum of mass x liquidation price for opposite-side clusters
between entry and +2% our way. The leverage weights are assumptions, as in every public heat map.
*Placebo P1:* the same map with traded volume in place of open-interest increases. H1 is only credited if it also
beats P1. OI steps above 20% in 5 minutes are treated as bad data.

Family for Holm: 6 (H1-H6). Data: 22 Oct 2025 - 16 Nov 2026 for development. Pass bar as in the first section, plus the
two corrections above. Under 150 trades = "untestable", not re-tuned. A pass is then checked once on 17 Nov - 31 Dec.

### Part T - a different system: multi-day trend (my proposal, not the trader's plan)

The only direction with independent support (28-day trend, multi-day hold, liquid coins, market-regime gate), tested on
years this project never used. Nothing of it is sent unless it passes **and** the trader accepts its different shape
(days, not hours; 1-2x, not 5x).

- **Universe on each date:** the 30 coins with the highest median daily quote volume over the previous 30 days among all
  USDT coin perps then trading (delisted ones included), listed >= 60 days.
- **Entries:** every 5th day from 1 Jan 2020 (00:00 UTC open), so trades never overlap and each date is one cluster.
- **T1:** long if the 28-day return is positive, short if negative. **T2:** long only, if the coin's and BTC's 28-day
  returns are both positive; otherwise no trade.
- **Exit:** stop at 2 x ATR(14 days) from entry, checked on daily lows/highs (a gap fills at the open), else the open 5 days
  later. No target. Costs from config both ways plus every funding payment held. R = the stop distance.
- Family of 2. Development 2020 - 30 Jun 2025; confirmation 1 Jul 2025 - 31 Dec 2026 (locked). Same pass bar.
- Also reported, not as variants: the other four starting days, by year, long/short, and the always-long basket.

Scripts: `research/r1_*.py` -> `docs/results/r1_*.txt`.

## R2. Recorded liquidations and live order books (registered 1 Jan 2027, before joining them to any outcome)

Data: the server's own recording, 17 Nov 2026 12:17 - 1 Jan 2027 (1.99M liquidation prints, 2.07M book snapshots).
Seen before registering: row counts, sizes, coverage, the live signals' weekly results, and that Bitcoin crashed on
3-4 Dec. **Data fix:** the feed also carries coin-margined contracts (BTCUSD_PERP and similar) whose quantity is in contracts;
their USD values are wrong. Only USDT-margined coins (symbol ends in USDT) are used.

**Base:** every early grind of P2 (17 Nov - 31 Dec, 6,163 moments, about 140 a day) - the widest set, because 45 days are
short. Plan: 5x +2% / -1%, market entry, 24h. Everything is measured up to the entry minute; s = side; "opposite" =
positions against the grind (shorts for a long grind), "own" = positions with it.

| Id | Take the grind only if | Idea |
|---|---|---|
| L1 | in the last 15 min the opposite side was liquidated for >= 5 x the coin's median 15-min liquidation of the past 7 days (min $10,000), and it is >= 70% of the coin's liquidations | forced buying/selling pushes our way |
| L2 | the same size test on the **own** side, >= 70% own, while the 6h move is still our way | the weak hands with us were just flushed out |
| L3 | whole-market USDT liquidations of the last hour are above their trailing 7-day 95th percentile and >= 70% are on the opposite side | a market-wide cascade runs our way |
| L4 | in the last book snapshot (<= 10 min old) depth within 1% behind is >= 1.5 x the depth within 1% ahead | real orders protect the stop side |

Family for Holm: 4. Same pass bar, both t's, and positive without the best 5 days. **Power, stated in advance:** 45 days can
only reveal an edge of about +0.3R or more; a smaller true edge will look like "nothing". A pass here is development only
(this window was P2's) and must be confirmed on signals from 2027.

**Map check (descriptive):** do real liquidations happen where the estimated map of R1 says they will? For the 30 coins with
the most USDT liquidations: whenever price moves 1% or more from an hour close within the next 4h, compare the recorded
liquidation USD per 1% of price travelled in the direction with the larger estimated mass within 2% against the other
direction, and how often price goes to the heavier side first. If neither differs, the heat map has no value here.

B4 (sweeps with maker entries) stays locked until 60 days of data exist (about 16 Jan 2027), as registered.

## F1. Standing forward test on the live server (registered 1 Jan 2027, before any 2027 result exists)

The gate for sending read a fixed file, so no future result could ever reopen it. From now on the server scores frozen
rules by itself on data that did not exist when they were written, and only this can open the gate.

- **Moments:** every first hour-close early-grind detection per coin and side per 12h (`grind_first`) from
  2 Jan 2027 00:00 UTC on, with the recorded 24h outcome of the trader's 5x +2% / -1% plan. One record per moment.
- **Rules (frozen):** `steady` (section 25's rule) · `calm` (no liquidation burst: neither R2's L1 or L2 for the coin nor L3's
  market burst in either direction) · `steady_calm` (both; this is the rule that would send). Benchmark: every moment.
- **Opens the gate** only if the sending rule reaches the full pass bar on these moments: >= 150 trades, >= 60 days,
  >= +0.10R, both t's >= 3 after Holm over 3, >= 60% of months positive, positive without its best 5 days.
- The `calm` veto comes from R2, where entries right after bursts lost more in both directions; it can only remove trades.
- Code: `lts/arena.py`, `lts/liqstate.py`; shown on the dashboard.
