"""Championship Bake-Off: Can We Genuinely Beat Live S55 on 100% Real Kalshi Data?

Pre-registered 5-candidate upgrade study vs. BENCH_Live_S55 (exact S55_live__full_copy_65bc.txt):
  C1_ProfitLock_Live10     : Live Top-10 + structural Breakeven/Ratchet Profit-Lock Stop + Maker-First
  C2_Bagged_Bandit_Live10  : Breiman Bagged-30 risk ensemble (Train-bootstrapped) + soft 0.75-1.25x rolling 45d bandit
  C3_MultiAsset_33mkts     : Frozen xpr-13626 across ALL 33 real Kalshi markets (19 Crypto + 4 Metals + 2 Indices + 8 Equities)
  C4_Core14_MultiAsset     : Live Top-10 + BTC, GOLD, USTECH100, NVDA (6 slots, vol-parity, profit-lock, maker-first)
  C5_VolMatched_SuperHybrid: 65% C2 + 20% XS Carry + 15% Ex-Silver Metals, vol-matched to Live S55 Train vol (cap <= 1.5x)

100% real Kalshi production data (/workspace/perps/kalshi_real/), exact ask_open/bid_open fills,
Tier-0 per-asset fees (4bp/2bp Crypto & Eq, 2.4bp/1.2bp Metals & Indices), whole-contract / 0.01 Eq lots.
Zero lookahead; zero edits to frozen genome.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import s55_v2_lab as V2L
import sim_v2

ROOT = Path(__file__).resolve().parent
ALL_33 = sorted(set(KAS.CRYPTO_19 + KAS.METALS_4 + KAS.INDICES_2 + KAS.EQUITIES_8))
CORE_14 = sorted(set(CL.LIVE_TOP10 + ["KXBTCPERP", "KXGOLDPERP", "KXUSTECH100PERP", "KXNVDAPERP"]))


@dataclass
class ChampConfig:
    start_eq: float = 10_000.0
    max_positions: int = 4
    max_gross_lev: float = 1.0
    cool: int = 24
    maxhold: int = 168
    max_entry_spread_bp: float = 15.0
    hard_stop_pct: float = 0.15
    # Structural profit-lock ratchet:
    # Once peak unrealized >= be_trigger -> stop moves to +be_lock (breakeven protection!)
    # Once peak unrealized >= trail_trigger -> trailing stop = peak_ret - trail_giveback!
    profit_lock: bool = False
    be_trigger: float = 0.10
    be_lock: float = 0.01
    trail_trigger: float = 0.20
    trail_giveback: float = 0.08
    maker_first: bool = False
    maker_exit: bool = False  # if set, a scheduled close posts maker and fills only when the bar trades through. An unfilled close stays pending. Stops stay takers.
    maker_only: bool = False  # if set, a maker entry that does not trade through is cancelled. It is not retried as a taker.
    batch100: int | None = None  # if set, one pre-registered skip from the 60-rule batch. None leaves entries unchanged.
    vol_scale: bool = False
    soft_bandit: bool = False  # 0.75x..1.25x rolling 45d closed coin PnL tilt (strictly causal!)
    # Research overlays. Defaults reproduce the frozen books exactly.
    ignore_genome_exit: bool = False
    scale_out_ret: float | None = None  # one-shot: close half (integer) next open after close-mark >= this
    vol_stop_k: float | None = None  # if set, stop at entry = clip(k * 1-day vol, floor, 20%)
    vol_stop_floor: float = 0.04  # Dai 2021 / Fan 2024: floors under ~10% get eaten by costs; 4% was the round-1 default
    max_same_side: int | None = None  # cap on concurrent longs and on concurrent shorts; None = frozen behavior
    cool_after_win: int | None = None  # if set, a winning close waits this many bars instead of `cool`
    day_dd_halt: float | None = None  # if set, e.g. 0.08: no new opens after equity falls this far from the UTC-day open mark
    skip_trend_vs_stop: bool = False  # skip a new entry when the prior 168h move already exceeds this config's stop, against the trade
    book_vol_scale: bool = False  # scale new entries by the same 0.65 inverse-vol clip, using the book's own trailing hourly vol
    book_vol_hi: float = 1.35  # upper clip for book_vol_scale; 1.35 matches the per-coin scaler. Not a fitted knob.
    maker_entries: str = ""  # "" follows maker_first. "short" makes short entries maker and leaves longs on maker_first.
    min_vol24h_usd: float | None = None  # if set, skip a new entry when trailing 24h dollar volume is below this
    loser_exit_bars: int | None = None  # if set, a position still down at this age exits next open. Winners keep the normal hold.
    fade_relative: bool = False  # long only a name below the cross-sectional 24h median; short only a name above it
    skip_short_bounce: float | None = None  # if set, skip a new short when the cross-sectional mean of ret24 exceeds this
    extend_winner_bars: int | None = None  # if set, a position whose peak has reached be_trigger gets this many extra bars once, at the hold cap
    adverse_funding_bp: float | None = None  # if set, skip a new entry whose side would pay more than this many bp of trailing 24h funding (lagged one bar)
    oi_build_min: float | None = None  # if set, skip a fade whose prior 24h return goes against it while open interest rose by at least this fraction
    oi_drop_min: float | None = None  # if set, skip a fade whose prior 24h return goes against it while open interest fell by at least this fraction
    spread_shock: float | None = None  # if set, skip a fill when this open's spread exceeds this multiple of the prior 24h median spread
    skip_utc_hours: tuple[int, ...] = ()  # if set, skip a fill whose UTC hour is in this set. Empty reproduces the frozen books.
    skip_weekend: bool = False  # if set, skip a fill on Saturday or Sunday UTC. Positions already open still exit.
    skip_monday: bool = False  # if set, skip a fill on Monday UTC. Positions already open still exit.
    cool_after_stop: int | None = None  # if set, a hard-stop close waits this many bars instead of `cool`
    min_abs_ret24: float | None = None  # if set, skip a new fade whose absolute prior 24h return is below this
    max_bar_jump: float | None = None  # if set, skip a new fade when the hour that just closed moved more than this in either direction
    semi_ratio: float | None = None  # if set, skip a fade whose prior-24h realized semivariance against the trade exceeds this multiple of the other side
    vol_spike: float | None = None  # if set, skip a new fade when this hour's dollar volume exceeds this multiple of the prior-24h median hour
    near_extreme: float | None = None  # if set, skip a fade whose close is still within this fraction of the prior-24h high (short) or low (long)
    max_autocorr: float | None = None  # if set, skip a new fade whose prior-48h lag-1 hourly autocorrelation exceeds this
    back_loaded: float | None = None  # if set, skip a fade when the last 6h return exceeds this fraction of the 24h return, in the direction being faded
    min_dispersion: float | None = None  # if set, skip a new fade when the cross-sectional std of prior-24h returns is below this
    round_trip: float | None = None  # if set, skip a fade when the prior-24h high-low range is at least this fraction of price and the close-to-close return is less than half that range
    max_book_resid: float | None = None  # if set, skip a fade whose prior-24h return shares the book's sign and sits within this residual of the other names
    close_loc: float | None = None  # if set, skip a short when the last hour closed in the top fraction of its range, and a long when it closed in the bottom fraction
    streak_bars: int | None = None  # if set, skip a fade when this many most recent hourly returns all have the sign being faded
    skip_tom_short: bool = False  # if set, skip a new short fill on UTC day 1, 2, 3, or the last calendar day. Longs and open positions are unchanged.
    same_hour: float | None = None  # if set, skip a fade when the hourly return 24 hours earlier exceeds this, in the direction being faded
    path_eff: float | None = None  # if set, skip a fade whose |24h return| exceeds this fraction of the sum of absolute hourly returns
    agree_bars: int | None = None  # if set, skip a fade whose prior-24h return has the same sign as the return over this many hours
    skew_max: float | None = None  # if set, skip a long when prior-24h realized skewness exceeds this, and a short when it is below the negative of this
    impact_mult: float | None = None  # if set, skip a fade when this hour's |return|/sqrt(volume) exceeds this multiple of the prior-24h median, in the direction being faded
    skip_cash_open: bool = False  # if set, skip a fill in the America/New_York 9 o'clock hour, which contains the 9:30 equity open. Positions already open still exit.
    skip_macro_hour: bool = False  # if set, skip a fill in the America/New_York 8 o'clock hour, which contains the 8:30 macro release. Not the cash open. Positions already open still exit.
    skip_futures_open: bool = False  # if set, skip a fill in the America/New_York 18 o'clock hour, which contains the 18:00 equity-index futures open. Not the cash open and not the macro hour. Positions already open still exit.
    range_expand: float | None = None  # if set, skip a fade when the last 4-hour high-low range exceeds this multiple of the mean of the five preceding 4-hour ranges
    carry_unwind_bp: float | None = None  # if set, skip a long when lagged 24h funding rose by more than this many bp over the prior day, and a short when it fell by more than this. Distinct from the funding-level veto.
    sign_count: int | None = None  # if set, skip a fade when at least this many of the prior 24 hourly returns have the sign being faded. A count, not a consecutive streak.
    early_volume: float | None = None  # if set, skip a fade when the first 12 hours hold at least this fraction of the 24h dollar volume and moved in the direction being faded
    carry_slope_bp: float | None = None  # if set, skip a long when lagged 24h funding exceeds the prior six days' daily pace by more than this many bp, and a short when it is cheaper by more than this. The slope, not the level and not the one-day change.
    coskew_max: float | None = None  # if set, skip a long when 72-hour coskewness with the other names exceeds this, and a short when it is below the negative of this. The co-moment, not the coin's own skewness.
    spread_widen: float | None = None  # if set, skip a fade when the hour's close spread exceeds this multiple of the same hour's open spread, and that open spread is at least 1 bp. The change during the hour, not the open versus its own median.
    catchup_min: float | None = None  # if set, skip a short when dollar volume is below the cross-sectional median, the other names are up by more than this, and this coin is up by less. Skip a long on the mirror. The unfinished catch-up of a low-volume name.
    week_mom: float | None = None  # if set, skip a short when the return from 192 hours ago to 24 hours ago exceeds this, and a long when that return is below the negative of this. The prior week, ending yesterday.
    book_hour: float | None = None  # if set, skip a short when the other names' last hour is up by more than this, and a long when that hour is down by more than this. The book's last hour, not this coin's own hour.
    abs_ac: float | None = None  # if set, skip a fade when the lag-1 autocorrelation of absolute hourly returns over the prior 48 hours exceeds this. Volatility clustering, not the sign of the returns.
    absorb_oi: float | None = None  # if set, skip a fade when the last hour moved less than 0.25% and open interest changed by at least this fraction. Flow that the price did not print.
    lead_6h: float | None = None  # if set, skip a short when this coin's 6-hour return exceeds the other names by more than this, and a long when it lags by more than this. The coin leading the book, not the book's last hour.
    dow_bar: bool = False  # if set, skip a short when this hour's high and low are both above the prior hour, and a long when both are below. One Dow-theory bar.
    hour_break: bool = False  # if set, skip a short when this hour's close is above the prior hour's high, and a long when this hour's close is below the prior hour's low. A one-hour range break, not a higher high and a higher low.
    xspread: float | None = None  # if set, skip a fade when this hour's open spread exceeds this multiple of the other names' median open spread, and the open spread is at least 1 bp. The wide name, not the coin's own past spread.
    season_spread: float | None = None  # if set, skip a fade when this hour's open spread exceeds this multiple of the open spread 24 hours earlier, and the open spread is at least 1 bp. The same hour yesterday, not the trailing median and not the other names.
    season_volume: float | None = None  # if set, skip a short when this hour's dollar volume exceeds this multiple of the volume 24 hours earlier and the hour's return is positive, and a long when the volume exceeds the multiple and the hour's return is negative. The same hour yesterday, not the trailing median.
    oi_run: bool = False  # if set, skip a short when open interest rose in each of the last three hours and the three-hour return is positive, and a long when open interest fell in each of those hours and the three-hour return is negative. A streak of inventory changes, not a daily open-interest size.
    oi_half: bool = False  # if set, skip a short when this coin's 24-hour open-interest increase is more than half the book's net increase and the day is up, and a long when this coin's decrease is more than half the book's net decrease and the day is down. One name's share of the book's new positions.
    vol_lead: float | None = None  # if set, skip a short when lagged volume's correlation with the next hour's return, over the 23 hours ending here, exceeds this and the day is up, and a long when that correlation is below the negative of this and the day is down. Volume that leads the return, not a volume spike and not the first half's share.
    vol_level: float | None = None  # if set, skip a fade when the trailing 72-hour realized volatility exceeds this multiple of the coin's own median 72-hour volatility over the prior 168 hours. A high-volatility level, not a cluster of large hours and not a four-hour range shock.
    vol_common: float | None = None  # if set, skip a fade when the correlation of this coin's hourly dollar volume with the leave-one-out book volume, over the prior 48 hours, exceeds this. Common volume, not a spike and not volume leading the return.
    flow_corr: float | None = None  # if set, skip a short when this coin's hourly return correlates with the change in the other names' dollar volume, over the prior 24 hours, above this and the day is up, and a long when that correlation is below the negative of this and the day is down. The return versus the book's activity, not common volume and not volume leading the return.
    dip_add: float | None = None  # if set, skip a short when open interest is up on the day, the day is up, and more than this share of the added open interest arrived in down hours. Skip a long when open interest is down, the day is down, and more than this share of the removed open interest left in up hours. Inventory added against the dip, not a three-hour streak and not one name's share of the book.
    range_span: float | None = None  # if set, skip a short when the open of the prior 24 hours sits in the bottom fraction of that window's high-low range and the close sits in the top fraction. Skip a long on the mirror. Where the day started and where it finished, not the last hour's close and not the path-efficiency ratio.
    book_match: float | None = None  # if set, skip a short when the other names' 24-hour return is above 1% and this coin's return is within this slack of that book return, and the day is up. Skip a long on the mirror. A day the book carried, not a name that led the book.
    thin_oi: float | None = None  # if set, skip a short when open interest is below this fraction of the coin's own trailing 168-hour median and the day is up. Skip a long on the mirror. The median excludes the current hour and needs 24 finite hours. A thin inventory, not a change in open interest and not one name's share of the book.
    oi_against: bool = False  # if set, skip a short when this coin's open interest is higher than 24 hours ago, the other names' open interest is lower, and the day is up. Skip a long on the mirror. At least four other names must be finite. Inventory that moved against the book, not a thin level and not one name's share of a book that is itself adding.
    down_beta: float | None = None  # if set, skip a short when the downside beta of this coin's hourly return on the leave-one-out book, over the prior 72 hours, is above this and the day is up. Skip a long when that beta is below this and the day is down. Only hours the book fell count, and at least 12 of them, with four other names. The premium for falling with the book, not a 72-hour volatility level.
    vol_hhi: float | None = None  # if set, skip a short when the Herfindahl of the prior 24 hourly dollar volumes is above this and the day is up. Skip a long on the mirror. At least 12 hours must have positive volume. The concentration of the day's volume, not one hour versus its median and not the share in the first half.
    repeat_high: int | None = None  # if set, skip a short when at least this many of the last 6 hours printed a high above the high of the prior 18 hours and the day is up. Skip a long when at least this many of the last 6 hours printed a low under the low of the prior 18 hours and the day is down. The first 18 hours need 12 finite bars. A repeated break of the day's earlier extreme, not a close sitting on that extreme.
    oi_corr: float | None = None  # if set, skip a short when the correlation of this coin's hourly return with the leave-one-out mean change in the other names' open interest, over the prior 24 hours, is above this and the day is up. Skip a long when that correlation is below the negative of this and the day is down. At least 12 hours, and at least four other names on those hours. The return versus the book's inventory, not versus the book's volume.
    book_clock: float | None = None  # if set, skip a short when at least this share of the trailing 24-hour dollar volume printed in hours the leave-one-out book was up, and the day is up. Skip a long when at least this share printed in hours the book was down, and the day is down. At least 12 hours have positive volume, and at least four other names on an hour. When the volume printed, not the correlation of the return with the book's volume.
    vol_peak: int | None = None  # if set, skip a short when the unique hour of maximum dollar volume in the prior 24 hours is more than this many hours before the unique hour of the maximum high, and the day is up. Skip a long when that volume hour is more than this many hours before the unique hour of the minimum low, and the day is down. At least 12 hours have positive volume. The volume peak leads the price extreme, not the correlation of lagged volume with the next return.
    oi_peak: int | None = None  # if set, skip a short when the unique hour of maximum open interest in the prior 24 hours is more than this many hours before the unique hour of the maximum high, and the day is up. Skip a long when that inventory hour is more than this many hours before the unique hour of the minimum low, and the day is down. At least 12 hours have positive open interest. The inventory peak leads the price extreme, not the volume peak.
    quiet_extreme: bool = False  # if set, skip a short when the dollar volume in the unique hour of the maximum high is strictly below the dollar volume in the unique hour of the minimum low, and the day is up. Skip a long when the volume at the unique low is strictly below the volume at the unique high, and the day is down. At least 12 hours have positive volume. Which extreme was quieter, not when the volume peaked.
    wide_extreme: bool = False  # if set, skip a short when the open spread in the unique hour of the maximum high is strictly above the open spread in the unique hour of the minimum low, and the day is up. Skip a long when the spread at the unique low is strictly above the spread at the unique high, and the day is down. At least 12 hours have a finite open spread. The quote at the two extremes, not the volume.
    late_range: float | None = None  # if set, skip a short when the high-low of the last 6 hours is strictly more than this fraction of the high-low of the last 24 hours, and the day is up. Skip a long on the mirror for a down day. Both ranges are positive. All six recent hours have a finite high and low, and at least 12 of the 24 do. When the range printed, not the volume after the extreme.
    hour_count: int | None = None  # if set, skip a short when at least this many of the last 24 hourly returns are positive, and the day is up. Skip a long when at least this many are negative, and the day is down. At least 18 hourly returns are finite. How many hours went with the day, not when the range printed.
    slow_half: int | None = None  # if set, each half of the day is this many hours. Skip a short when both halves have a strictly positive return, the second is strictly smaller than the first, and the day is up. Skip a long when both halves are strictly negative, the second is strictly smaller in magnitude than the first, and the day is down. Each half starts from a positive price. A slower second half, not a late range and not an hour count.
    oi_flip: int | None = None  # if set, the midpoint is this many hours ago. Skip a short when open interest at the midpoint is strictly above open interest one day ago, open interest now is strictly below the midpoint, all three readings are positive, and the day is up. Skip a long on the same inventory path when the day is down. No minimum size. Inventory added and then given back, not a share of the book's inventory.
    prior_flip: bool = False  # if set, skip a short when the prior 24-hour return is strictly negative and the day is up. Skip a long when the prior day is strictly positive and the day is down. Both returns are finite. A two-day reversal, not a day that accelerated past the prior day.
    oi_peak_sign: bool = False  # if set, skip a short when the unique hour of maximum open interest in the last 24 hours has a strictly negative return, and the day is up. Skip a long when that hour has a strictly positive return, and the day is down. At least 12 hours have positive open interest. The sign of the inventory-peak hour, not whether that peak led the price extreme.
    book_share: bool = False  # if set, skip a short when this coin's share of the book's open interest is strictly higher than it was 24 hours ago, and the day is up. Skip a long when that share is strictly lower, and the day is down. At least six names have positive open interest now and 24 hours ago. A change in the share of the stock of inventory, not a share of the book's new positions.
    extreme_gap: int | None = None  # if set, skip a short when the unique hour of the maximum high and the unique hour of the minimum low are more than this many hours apart, and the day is up. Skip a long on that same gap when the day is down. At least 12 hours have a finite high and a finite low. The distance between the two extremes, not which one came first.
    oi_now: bool = False  # if set, skip a short when this hour's open interest is the unique maximum of the last 24 hours, and the day is up. Skip a long when it is that unique maximum, and the day is down. At least 12 hours have positive open interest. The inventory peak is this bar, not the sign of an earlier peak.
    vol_rank: int | None = None  # if set, skip a short when this name's dollar-volume rank is at least this many places better than it was 24 hours ago, and the day is up. Rank 1 is the busiest name. Skip a long when the rank is at least this many places worse, and the day is down. At least six names have positive volume now and 24 hours ago. A rank of dollar volume, not a share of open interest.
    half_back: bool = False  # if set, skip a short when the prior hour was strictly up, this hour is strictly down, this hour retraced more than half of that prior hour, and the day is up. Skip a long on the mirror when the day is down. Both hourly returns are finite.
    quiet_range: bool = False  # if set, skip a short when this hour's high-low range is strictly below the median range of the prior 23 hours, and the day is up. Skip a long on the same test when the day is down. At least 12 of those prior hours have a strictly positive range. A quiet last hour, not the unique quietest volume hour.
    other_move: float | None = None  # if set, skip a short when at least one other name's day is strictly below the negative of this return, and this day is up. Skip a long when at least one other name's day is strictly above this return, and this day is down. At least six other names have a finite day return.
    us_morning: bool = False  # if set, skip a short when the bar's UTC hour is 13, 14, 15, or 16, and the day is up. Skip a long in those same hours when the day is down. A block of the US morning, not one refused clock hour.
    oi_dip: bool = False  # if set, skip a short when open interest now is strictly above open interest 24 hours ago and strictly below open interest one hour ago, all three prints are positive, and the day is up. Skip a long on the same path when the day is down. A one-hour dip after a daily build, not a 12-hour rise and a 12-hour fall.
    oi_lead: bool = False  # if set, skip a short when this name's open interest is the unique maximum of the book, and the day is up. Skip a long when it is the unique minimum, and the day is down. At least six names have positive open interest. The stock of inventory, not a change in its share.
    reject_wick: bool = False  # if set, skip a short when the close is above the open, the upper wick is more than twice the body, and the day is up. Skip a long when the close is below the open, the lower wick is more than twice the body, and the day is down. The body is strictly positive in that direction.
    quiet_hour: bool = False  # if set, skip a short when this hour's dollar volume is strictly below the median of the last 24 positive-volume hours, this hour's return is strictly positive, and the day is up. Skip a long when volume is below that median, this hour's return is strictly negative, and the day is down. At least 12 hours have positive volume. Below the median, not the unique minimum.
    vol_slow: bool = False  # if set, skip a short when both of the last two 4-hour returns are strictly positive, the recent block's dollar volume is strictly below the prior block's, and the day is up. Skip a long when both returns are strictly negative, recent volume is below prior volume, and the day is down. Each block has at least three hours of positive volume. Volume slowed, not the size of the return.
    oi_give: bool = False  # if set, skip a short when open interest now is strictly below open interest 24 hours ago, open interest 24 hours ago is strictly above open interest 48 hours ago, all three prints are positive, and the day is up. Skip a long on the same path when the day is down. A two-day build given back over the last day, not a one-hour dip.
    book_dip: bool = False  # if set, skip a short when this name's last six-hour return is strictly negative, the median of the other names' six-hour returns is strictly positive, and the day is up. Skip a long when this six-hour return is strictly positive, that median is strictly negative, and the day is down. At least six other names have a finite six-hour return.
    shrink_range: bool = False  # if set, skip a short when each of the last three hourly ranges is strictly smaller than the range before it, every range is strictly positive, and the day is up. Skip a long on the same staircase when the day is down.
    week_flip: bool = False  # if set, skip a short when the day is strictly up and the return from 168 hours ago to 24 hours ago is strictly down. Skip a long when the day is strictly down and that prior week is strictly up. A week, not yesterday.
    candle_flip: bool = False  # if set, skip a short when the prior hour closed strictly below its open, this hour closed strictly above its open, and the day is up. Skip a long when the prior hour closed strictly above its open, this hour closed strictly below its open, and the day is down. Both bodies are strictly nonzero.
    yday_quiet: bool = False  # if set, skip a short when this hour's dollar volume is strictly below the same hour yesterday, both volumes are strictly positive, and the day is up. Skip a long on the same comparison when the day is down.
    half_wick: bool = False  # if set, skip a short when the hour's range is strictly positive and the distance from the high to the close is strictly more than half that range, and the day is up. Skip a long when the distance from the close to the low is strictly more than half the range and the day is down.
    narrow_12: bool = False  # if set, skip a short when the high-low range of the last 12 hours is strictly smaller than the high-low range of the 12 hours before that, both ranges are strictly positive, and the day is up. Skip a long on the same comparison when the day is down.
    oi_hour: bool = False  # if set, skip a short when this hour's return is strictly positive, open interest is strictly below the prior hour, both prints are strictly positive, and the day is up. Skip a long when this hour's return is strictly negative, open interest rose, and the day is down. One hour. No size floor.
    wide_book: bool = False  # if set, skip a short when this name's open spread is strictly above the median of the other names' open spreads and the day is up. Skip a long on the same comparison when the day is down. At least six other names have a finite open spread.
    oi_quiet: bool = False  # if set, skip a short when this hour's open interest is strictly below the median of the last 24 positive-inventory hours, this hour's inventory is strictly positive, at least 12 of those hours are positive, and the day is up. Skip a long on the same comparison when the day is down. The window includes this hour.
    quiet_6: bool = False  # if set, skip a short when all six of the last hourly ranges are strictly positive and this hour's range is strictly below each of the other five, and the day is up. Skip a long on the same unique low when the day is down.
    path_4: bool = False  # if set, skip a short when the sum of the last four hourly ranges is strictly below the sum of the four hourly ranges before that, all eight ranges are strictly positive, and the day is up. Skip a long on the same comparison when the day is down. Path length, not the high-low envelope.
    oi_flat: bool = False  # if set, skip a short when open interest now and 24 hours ago are both strictly positive, the absolute change is strictly below 2% of the older print, and the day is up. Skip a long on the same comparison when the day is down.
    break_6: bool = False  # if set, skip a short when the close is strictly below the lowest low of the prior six hours, all six of those lows are finite, and the day is up. Skip a long when the close is strictly above the highest high of the prior six hours and the day is down. The current hour is not in that window.
    oi_rise: bool = False  # if set, skip a short when open interest now is strictly above the prior hour and strictly above 24 hours ago, all three prints are strictly positive, and the day is up. Skip a long when open interest is strictly below both of those prints and the day is down. No size floor.
    high_close: bool = False  # if set, skip a short when the close is strictly above the prior close, the open is strictly below the prior open, all four prices are strictly positive, and the day is up. Skip a long when the close is strictly below the prior close, the open is strictly above the prior open, and the day is down.
    under_open: bool = False  # if set, skip a short when the close is strictly above the close four hours ago, strictly below the open of that earlier hour, both of those prices are strictly positive, and the day is up. Skip a long when the close is strictly below the close four hours ago, strictly above that earlier open, and the day is down.
    quiet_push: bool = False  # if set, skip a short when the hour's range is strictly positive, the close is strictly above the top quarter of that range, this hour's dollar volume is strictly below the prior hour, both volumes are strictly positive, and the day is up. Skip a long when the close is strictly below the bottom quarter, volume is below the prior hour, and the day is down.
    wick_4: bool = False  # if set, skip a short when the high-low range of the last four hours is strictly positive, the distance from that high to the close is strictly more than half the range, and the day is up. Skip a long when the distance from the close to that low is strictly more than half the range and the day is down. Four hours, not one hour.
    held_hour: bool = False  # if set, skip a short when the low is strictly above the prior close, that prior close is strictly positive, and the day is up. Skip a long when the high is strictly below the prior close and the day is down.
    open_at: bool = False  # if set, skip a short when the hour's range is strictly positive, the high is not strictly above the open, and the day is up. Skip a long when the range is strictly positive, the low is not strictly below the open, and the day is down.
    both_wick: bool = False  # if set, skip a short when the hour's range is strictly positive, the upper wick is strictly longer than the body, the lower wick is strictly longer than the body, and the day is up. Skip a long on the same wick test when the day is down. The body is the absolute distance from open to close.
    oi_pace: bool = False  # if set, skip a short when the 24-hour open-interest return is strictly positive and strictly larger than the 24-hour price return, both open-interest prints and both closes are strictly positive, and the day is up. Skip a long when the open-interest return is strictly negative and strictly more negative than the price return, and the day is down.
    oi_vol: bool = False  # if set, skip a short when open interest is strictly above the prior hour, dollar volume is strictly below the prior hour, all four values are strictly positive, and the day is up. Skip a long when open interest is strictly below the prior hour, volume is below the prior hour, and the day is down.
    early_trail: bool = False  # if set, once a position's peak close-to-close gain has reached 8%, the stop ratchets to that peak minus 8%. Armed at 8%, giveback 8%. Earlier than the 20% profit-lock trail, and not a volatility floor.
    stack_hedge: bool = False  # if set, when three or more shorts are open and a slot is free, buy the flat name with the highest positive day return. One hedge, equal to one slot, closed when shorts fall below three or after 24 hours. The shorts stay on.
    half_trail: bool = False  # if set, once peak gain reaches 10%, the stop sits at half that peak. A fraction of the open profit, not a fixed 8% giveback.
    flat_stop: bool = False  # if set, once peak gain reaches 6%, the stop moves to the entry price and stays there. No extra lock above flat.
    short_scale: bool = False  # if set, when three or more shorts are open, each short is sized to two slot-units split across them. Names stay on. Size shrinks. It does not add a long.
    profit_keep: str | None = None  # if set, one pre-registered way to bank an open gain. None leaves the frozen exit unchanged.


def _batch100_skip(code: int, i: int, j: int, dt, C) -> bool:
    """Causal skips for the counted batch. Bar i is the fill. Prices used are already closed."""
    if 1 <= code <= 24:
        return int(dt[i].hour) == code - 1
    if 25 <= code <= 30:
        return int(dt[i].dayofweek) == code - 24
    if i < 2 or not (np.isfinite(C[i - 1, j]) and np.isfinite(C[i - 2, j]) and C[i - 2, j] > 0):
        return False
    hour = float(C[i - 1, j] / C[i - 2, j] - 1.0)
    if 31 <= code <= 40:
        ks = (0.005, 0.01, 0.015, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
        return abs(hour) > ks[code - 31]
    if i < 25 or not (np.isfinite(C[i - 25, j]) and C[i - 25, j] > 0 and np.isfinite(C[i - 1, j])):
        return False
    day = float(C[i - 1, j] / C[i - 25, j] - 1.0)
    if 41 <= code <= 50:
        ks = (0.03, 0.04, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30)
        return abs(day) > ks[code - 41]
    if 51 <= code <= 60:
        ks = (0.005, 0.01, 0.015, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
        return abs(day) < ks[code - 51]
    return False


def _ny_cash_open(ts) -> bool:
    """America/New_York hour 9. That hour contains the 9:30 equity open, in both EST and EDT."""
    return int(ts.tz_convert("America/New_York").hour) == 9


def _ny_macro_hour(ts) -> bool:
    """America/New_York hour 8. That hour contains the 8:30 employment and inflation releases."""
    return int(ts.tz_convert("America/New_York").hour) == 8


def _ny_futures_open(ts) -> bool:
    """America/New_York hour 18. That hour contains the 18:00 equity-index futures open, in both EST and EDT."""
    return int(ts.tz_convert("America/New_York").hour) == 18


def _turn_of_month(ts) -> bool:
    """Last UTC calendar day, or day 1, 2, or 3. These markets do not close, so the clock is the calendar day."""
    if int(ts.day) <= 3:
        return True
    return int((ts + pd.Timedelta(days=1)).day) == 1


def entry_is_maker(cfg: ChampConfig, is_long: bool) -> bool:
    """Whether this entry posts a maker limit. Empty maker_entries reproduces maker_first."""
    if cfg.maker_entries == "short":
        return (not is_long) or bool(cfg.maker_first)
    if cfg.maker_entries == "long":
        return is_long or bool(cfg.maker_first)
    if cfg.maker_entries == "all":
        return True
    return bool(cfg.maker_first)


def run_champ_slots(
    panel: dict,
    L_sig: np.ndarray,
    S_sig: np.ndarray,
    X_sig: np.ndarray,
    score_sig: np.ndarray,
    start_date: str,
    end_date: str,
    cfg: ChampConfig,
):
    """Exact bid/ask Kalshi slot simulator with structural profit-lock ratchet & causal soft rolling bandit."""
    dt = panel["dt"]
    mask = (dt >= pd.Timestamp(start_date, tz="UTC")) & (
        dt <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59)
    )
    idxs = np.where(mask)[0]
    i0, i1 = int(idxs[0]), int(idxs[-1])

    BO, AO, BC, AC = panel["BO"], panel["AO"], panel["BC"], panel["AC"]
    H, L, C = panel["H"], panel["L"], panel["C"]
    SP_O, FR1H, VALID = panel["SP_O"], panel["FR1H"], panel["VALID"]
    vol72 = panel["vol72"]
    ret168 = panel["ret168"] if cfg.skip_trend_vs_stop else None
    vol24h = panel["vol24h_usd"] if cfg.min_vol24h_usd is not None else None
    ret24 = panel["ret24"] if (cfg.fade_relative or cfg.skip_short_bounce is not None or cfg.min_abs_ret24 is not None) else None
    fr24 = panel["fr24"] if (
        cfg.adverse_funding_bp is not None or cfg.carry_unwind_bp is not None or cfg.carry_slope_bp is not None
    ) else None
    fr168 = panel["fr168"] if cfg.carry_slope_bp is not None else None
    oi_chg24 = panel["oi_chg24"] if (cfg.oi_build_min is not None or cfg.oi_drop_min is not None) else None
    if (cfg.oi_build_min is not None or cfg.oi_drop_min is not None) and ret24 is None:
        ret24 = panel["ret24"]
    if cfg.profit_keep == "day_flip" and ret24 is None:
        ret24 = panel["ret24"]
    tickers = panel["tickers"]
    n_c = len(tickers)

    tkr_fees = np.array([KAS.fee_tier0(t)[0] / 1e4 for t in tickers])
    mkr_fees = np.array([KAS.fee_tier0(t)[1] / 1e4 for t in tickers])
    frac_ok = np.array([KAS.fee_tier0(t)[2] for t in tickers])

    pos = np.zeros(n_c, dtype=int)
    qty = np.zeros(n_c, dtype=float)
    entry_px = np.zeros(n_c, dtype=float)
    entry_i = np.zeros(n_c, dtype=int)
    peak_ret = np.zeros(n_c, dtype=float)  # peak favorable return seen on closed bars before current bar
    cool_until = np.full(n_c, -10**9, dtype=int)
    trade_fee = np.zeros(n_c, dtype=float)
    trade_fund = np.zeros(n_c, dtype=float)
    realized_gross = np.zeros(n_c, dtype=float)
    entry_notional = np.zeros(n_c, dtype=float)
    stop_pct = np.full(n_c, cfg.hard_stop_pct, dtype=float)
    scale_done = np.zeros(n_c, dtype=bool)
    extended = np.zeros(n_c, dtype=bool)
    is_hedge = np.zeros(n_c, dtype=bool)
    hedge_pending: set[int] = set()
    keep_floor = np.full(n_c, -1.0)
    peak_i = np.zeros(n_c, dtype=int)
    prev_sign = np.zeros(n_c, dtype=int)
    sign_flips = np.zeros(n_c, dtype=int)
    scaled_steps = np.zeros(n_c, dtype=int)
    entry_spread = np.full(n_c, np.nan)
    entry_oi = np.full(n_c, np.nan)
    entry_range = np.full(n_c, np.nan)
    mae = np.zeros(n_c, dtype=float)
    green_run = np.zeros(n_c, dtype=int)
    day_green = np.zeros(n_c, dtype=bool)
    path_rets = [[] for _ in range(n_c)]
    last_mk = np.zeros(n_c, dtype=float)  # carry forward across weekend/closed bars!

    pend_close = [None] * n_c
    pend_scale = [False] * n_c
    pend_cut = [0.0] * n_c
    pend_open = []
    # Causal rolling closed-trade history per ticker: list of (close_i, ret_on_notional)
    coin_closed_hist = [[] for _ in range(n_c)]

    cash = float(cfg.start_eq)
    trades = []
    eq_ts, eq_vals = [], []
    maker_fills = taker_fills = 0
    n_extended = 0
    n_funding_skip = 0
    n_carry_skip = 0
    n_sign_skip = 0
    n_early_vol_skip = 0
    n_slope_skip = 0
    n_coskew_skip = 0
    n_widen_skip = 0
    n_catch_skip = 0
    n_week_skip = 0
    n_lead_skip = 0
    n_cluster_skip = 0
    n_absorb_skip = 0
    n_lead6_skip = 0
    n_dow_skip = 0
    n_brk_skip = 0
    n_xs_skip = 0
    n_season_skip = 0
    n_svol_skip = 0
    n_oirun_skip = 0
    n_oihalf_skip = 0
    n_vollead_skip = 0
    n_vollevel_skip = 0
    n_volcommon_skip = 0
    n_flow_skip = 0
    n_dip_skip = 0
    n_span_skip = 0
    n_match_skip = 0
    n_thin_skip = 0
    n_against_skip = 0
    n_down_skip = 0
    n_hhi_skip = 0
    n_repeat_skip = 0
    n_oicorr_skip = 0
    n_clock_skip = 0
    n_peak_skip = 0
    n_oipeak_skip = 0
    n_qext_skip = 0
    n_wext_skip = 0
    n_late_skip = 0
    n_hcnt_skip = 0
    n_slow_skip = 0
    n_flip_skip = 0
    n_pday_skip = 0
    n_psign_skip = 0
    n_bshare_skip = 0
    n_gap_skip = 0
    n_now_skip = 0
    n_vrank_skip = 0
    n_half_skip = 0
    n_qrange_skip = 0
    n_other_skip = 0
    n_morning_skip = 0
    n_odip_skip = 0
    n_olead_skip = 0
    n_wick_skip = 0
    n_qhour_skip = 0
    n_vslow_skip = 0
    n_ogive_skip = 0
    n_bdip_skip = 0
    n_shrink_skip = 0
    n_weekf_skip = 0
    n_candle_skip = 0
    n_yquiet_skip = 0
    n_hwick_skip = 0
    n_n12_skip = 0
    n_oihr_skip = 0
    n_wsp_skip = 0
    n_oiq_skip = 0
    n_q6_skip = 0
    n_p4_skip = 0
    n_oflat_skip = 0
    n_b6_skip = 0
    n_orise_skip = 0
    n_hclose_skip = 0
    n_uopen_skip = 0
    n_qpush_skip = 0
    n_w4_skip = 0
    n_held_skip = 0
    n_openat_skip = 0
    n_bwick_skip = 0
    n_opace_skip = 0
    n_oivol_skip = 0
    week_ret = None
    absorb_quiet = None
    absorb_flow = None
    if cfg.absorb_oi is not None:
        absorb_step = np.full_like(C, np.nan)
        absorb_doi = np.full_like(C, np.nan)
        oi_px = np.asarray(panel["OI"], dtype=float)
        with np.errstate(all="ignore"):
            absorb_step[1:] = C[1:] / C[:-1] - 1.0
            absorb_doi[1:] = oi_px[1:] / oi_px[:-1] - 1.0
        absorb_quiet = np.isfinite(absorb_step) & (np.abs(absorb_step) < 0.0025)
        absorb_flow = np.isfinite(absorb_doi) & (np.abs(absorb_doi) >= cfg.absorb_oi)
    lead6 = None
    if cfg.lead_6h is not None:
        r6 = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            r6[6:] = C[6:] / C[:-6] - 1.0
        r6_ok = np.isfinite(r6)
        r6_cnt = r6_ok.sum(axis=1)
        r6_sum = np.nansum(np.where(r6_ok, r6, 0.0), axis=1)
        lead6 = np.full_like(C, np.nan)
        for j in range(C.shape[1]):
            denom = r6_cnt - r6_ok[:, j].astype(int)
            others = r6_sum - np.where(r6_ok[:, j], r6[:, j], 0.0)
            with np.errstate(all="ignore"):
                book6 = np.where(denom >= 4, others / denom, np.nan)
                lead6[:, j] = r6[:, j] - book6
    dow_up = None
    dow_dn = None
    if cfg.dow_bar:
        dow_up = np.zeros(C.shape, dtype=bool)
        dow_dn = np.zeros(C.shape, dtype=bool)
        dow_ok = np.isfinite(H[1:]) & np.isfinite(L[1:]) & np.isfinite(H[:-1]) & np.isfinite(L[:-1])
        dow_up[1:] = dow_ok & (H[1:] > H[:-1]) & (L[1:] > L[:-1])
        dow_dn[1:] = dow_ok & (H[1:] < H[:-1]) & (L[1:] < L[:-1])
    brk_up = None
    brk_dn = None
    if cfg.hour_break:
        brk_up = np.zeros(C.shape, dtype=bool)
        brk_dn = np.zeros(C.shape, dtype=bool)
        brk_ok = np.isfinite(C[1:]) & np.isfinite(H[:-1]) & np.isfinite(L[:-1])
        brk_up[1:] = brk_ok & (C[1:] > H[:-1])
        brk_dn[1:] = brk_ok & (C[1:] < L[:-1])
    xs_wide = None
    if cfg.xspread is not None:
        xs_wide = np.zeros(C.shape, dtype=bool)
        sp_xs = np.asarray(panel["SP_O"], dtype=float)
        for i_xs in range(sp_xs.shape[0]):
            row_xs = sp_xs[i_xs]
            ok_xs = np.flatnonzero(np.isfinite(row_xs))
            if len(ok_xs) < 5:
                continue
            vals_xs = row_xs[ok_xs]
            for k_xs, j_xs in enumerate(ok_xs):
                if vals_xs[k_xs] < 1.0:
                    continue
                oth_xs = np.concatenate((vals_xs[:k_xs], vals_xs[k_xs + 1:]))
                if oth_xs.size >= 4 and vals_xs[k_xs] > cfg.xspread * float(np.median(oth_xs)):
                    xs_wide[i_xs, j_xs] = True
    season_wide = None
    if cfg.season_spread is not None:
        season_wide = np.zeros(C.shape, dtype=bool)
        sp_ss = np.asarray(panel["SP_O"], dtype=float)
        sp_yest = np.full_like(sp_ss, np.nan)
        sp_yest[24:] = sp_ss[:-24]
        season_wide[24:] = (
            np.isfinite(sp_ss[24:]) & np.isfinite(sp_yest[24:]) & (sp_yest[24:] > 0.0)
            & (sp_ss[24:] >= 1.0) & (sp_ss[24:] > cfg.season_spread * sp_yest[24:])
        )
    svol_up = None
    svol_dn = None
    if cfg.season_volume is not None:
        svol_up = np.zeros(C.shape, dtype=bool)
        svol_dn = np.zeros(C.shape, dtype=bool)
        v_ss = np.asarray(panel["V"], dtype=float)
        v_yest = np.full_like(v_ss, np.nan)
        v_yest[24:] = v_ss[:-24]
        step_ss = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step_ss[1:] = C[1:] / C[:-1] - 1.0
        hot_ss = (
            np.isfinite(v_ss[24:]) & np.isfinite(v_yest[24:]) & (v_yest[24:] > 0.0)
            & (v_ss[24:] > cfg.season_volume * v_yest[24:])
        )
        svol_up[24:] = hot_ss & np.isfinite(step_ss[24:]) & (step_ss[24:] > 0.0)
        svol_dn[24:] = hot_ss & np.isfinite(step_ss[24:]) & (step_ss[24:] < 0.0)
    oirun_up = None
    oirun_dn = None
    if cfg.oi_run:
        oirun_up = np.zeros(C.shape, dtype=bool)
        oirun_dn = np.zeros(C.shape, dtype=bool)
        oi_lv = np.asarray(panel["OI"], dtype=float)
        oi_rose = np.zeros(C.shape, dtype=bool)
        oi_fell = np.zeros(C.shape, dtype=bool)
        oi_rose[1:] = np.isfinite(oi_lv[1:]) & np.isfinite(oi_lv[:-1]) & (oi_lv[1:] > oi_lv[:-1])
        oi_fell[1:] = np.isfinite(oi_lv[1:]) & np.isfinite(oi_lv[:-1]) & (oi_lv[1:] < oi_lv[:-1])
        oirun_up[3:] = oi_rose[3:] & oi_rose[2:-1] & oi_rose[1:-2]
        oirun_dn[3:] = oi_fell[3:] & oi_fell[2:-1] & oi_fell[1:-2]
        r3_oi = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            r3_oi[3:] = C[3:] / C[:-3] - 1.0
        oirun_up[3:] &= np.isfinite(r3_oi[3:]) & (r3_oi[3:] > 0.0)
        oirun_dn[3:] &= np.isfinite(r3_oi[3:]) & (r3_oi[3:] < 0.0)
    oihalf_s = None
    oihalf_l = None
    if cfg.oi_half:
        oihalf_s = np.zeros(C.shape, dtype=bool)
        oihalf_l = np.zeros(C.shape, dtype=bool)
        oi_half_lv = np.asarray(panel["OI"], dtype=float)
        d_oi = np.full_like(oi_half_lv, np.nan)
        d_oi[24:] = oi_half_lv[24:] - oi_half_lv[:-24]
        ret_half = np.asarray(panel["ret24"], dtype=float)
        for i_half in range(24, C.shape[0]):
            row_half = d_oi[i_half]
            ok_half = np.isfinite(row_half)
            if int(ok_half.sum()) < 5:
                continue
            net_half = float(np.sum(row_half[ok_half]))
            day_half = ret_half[i_half]
            if net_half > 0.0:
                oihalf_s[i_half] = ok_half & (row_half > 0.5 * net_half) & np.isfinite(day_half) & (day_half > 0.0)
            elif net_half < 0.0:
                oihalf_l[i_half] = ok_half & (row_half < 0.5 * net_half) & np.isfinite(day_half) & (day_half < 0.0)
    vol_lead_c = None
    if cfg.vol_lead is not None:
        step_vl = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step_vl[1:] = C[1:] / C[:-1] - 1.0
        ret_vl = pd.DataFrame(step_vl)
        vol_vl = pd.DataFrame(np.asarray(panel["V"], dtype=float)).shift(1)
        vol_lead_c = ret_vl.rolling(23, min_periods=12).corr(vol_vl).to_numpy()
    vol_level_hi = None
    if cfg.vol_level is not None:
        v72 = np.asarray(panel["vol72"], dtype=float)
        med_v = pd.DataFrame(v72).rolling(168, min_periods=168).median().shift(1).to_numpy()
        with np.errstate(all="ignore"):
            vol_level_hi = np.isfinite(v72) & np.isfinite(med_v) & (med_v > 0.0) & (v72 > cfg.vol_level * med_v)
    vol_common_c = None
    if cfg.vol_common is not None:
        v_own = pd.DataFrame(np.asarray(panel["V"], dtype=float))
        v_book = v_own.sum(axis=1, min_count=4)
        vol_common_c = np.full(C.shape, np.nan)
        for j_c in range(C.shape[1]):
            other_v = v_book - v_own.iloc[:, j_c]
            vol_common_c[:, j_c] = v_own.iloc[:, j_c].rolling(48, min_periods=24).corr(other_v).to_numpy()
    flow_corr_c = None
    if cfg.flow_corr is not None:
        step_f = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step_f[1:] = C[1:] / C[:-1] - 1.0
        v_own_f = pd.DataFrame(np.asarray(panel["V"], dtype=float))
        v_book_f = v_own_f.sum(axis=1, min_count=4)
        flow_corr_c = np.full(C.shape, np.nan)
        for j_f in range(C.shape[1]):
            d_other = (v_book_f - v_own_f.iloc[:, j_f]).diff()
            flow_corr_c[:, j_f] = pd.Series(step_f[:, j_f]).rolling(24, min_periods=12).corr(d_other).to_numpy()
    dip_short = None
    dip_long = None
    if cfg.dip_add is not None:
        step_d = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step_d[1:] = C[1:] / C[:-1] - 1.0
        oi_d = np.asarray(panel["OI"], dtype=float)
        d_oi = np.full_like(oi_d, np.nan)
        d_oi[1:] = oi_d[1:] - oi_d[:-1]
        finite_d = np.isfinite(d_oi) & np.isfinite(step_d)
        added_down = np.where(finite_d & (d_oi > 0) & (step_d < 0), d_oi, 0.0)
        added = np.where(finite_d & (d_oi > 0), d_oi, 0.0)
        removed_up = np.where(finite_d & (d_oi < 0) & (step_d > 0), -d_oi, 0.0)
        removed = np.where(finite_d & (d_oi < 0), -d_oi, 0.0)
        nfin_d = pd.DataFrame(finite_d.astype(float)).rolling(24, min_periods=24).sum().to_numpy()
        sum_ad = pd.DataFrame(added_down).rolling(24, min_periods=24).sum().to_numpy()
        sum_a = pd.DataFrame(added).rolling(24, min_periods=24).sum().to_numpy()
        sum_ru = pd.DataFrame(removed_up).rolling(24, min_periods=24).sum().to_numpy()
        sum_r = pd.DataFrame(removed).rolling(24, min_periods=24).sum().to_numpy()
        net_d = np.full_like(oi_d, np.nan)
        net_d[24:] = oi_d[24:] - oi_d[:-24]
        day_d = np.asarray(panel["ret24"], dtype=float)
        with np.errstate(all="ignore"):
            sh_s = sum_ad / sum_a
            sh_l = sum_ru / sum_r
        dip_short = (nfin_d >= 12) & np.isfinite(sh_s) & (sh_s > cfg.dip_add) & np.isfinite(net_d) & (net_d > 0) & np.isfinite(day_d) & (day_d > 0)
        dip_long = (nfin_d >= 12) & np.isfinite(sh_l) & (sh_l > cfg.dip_add) & np.isfinite(net_d) & (net_d < 0) & np.isfinite(day_d) & (day_d < 0)
    span_short = None
    span_long = None
    if cfg.range_span is not None:
        hi_s = pd.DataFrame(np.asarray(panel["H"], dtype=float)).rolling(24, min_periods=24).max().to_numpy()
        lo_s = pd.DataFrame(np.asarray(panel["L"], dtype=float)).rolling(24, min_periods=24).min().to_numpy()
        o_s = np.asarray(panel["O"], dtype=float)
        o0_s = np.full_like(o_s, np.nan)
        o0_s[23:] = o_s[:-23]
        rng_s = hi_s - lo_s
        day_s = np.asarray(panel["ret24"], dtype=float)
        with np.errstate(all="ignore"):
            loc_o = (o0_s - lo_s) / rng_s
            loc_c = (C - lo_s) / rng_s
        edge = float(cfg.range_span)
        ok_s = np.isfinite(loc_o) & np.isfinite(loc_c) & (rng_s > 0)
        span_short = ok_s & (loc_o < edge) & (loc_c > 1.0 - edge) & np.isfinite(day_s) & (day_s > 0)
        span_long = ok_s & (loc_o > 1.0 - edge) & (loc_c < edge) & np.isfinite(day_s) & (day_s < 0)
    match_short = None
    match_long = None
    if cfg.book_match is not None:
        day_m = np.asarray(panel["ret24"], dtype=float)
        fin_m = np.isfinite(day_m)
        cnt_m = fin_m.sum(axis=1)
        sum_m = np.nansum(np.where(fin_m, day_m, 0.0), axis=1)
        book_m = np.full_like(day_m, np.nan)
        for j in range(day_m.shape[1]):
            denom = cnt_m - fin_m[:, j].astype(int)
            others = sum_m - np.where(fin_m[:, j], day_m[:, j], 0.0)
            with np.errstate(all="ignore"):
                book_m[:, j] = np.where(denom >= 4, others / denom, np.nan)
        gap_m = np.abs(day_m - book_m)
        ok_m = np.isfinite(book_m) & np.isfinite(day_m) & (gap_m < float(cfg.book_match))
        match_short = ok_m & (book_m > 0.01) & (day_m > 0)
        match_long = ok_m & (book_m < -0.01) & (day_m < 0)
    thin_short = None
    thin_long = None
    if cfg.thin_oi is not None:
        oi_t = np.asarray(panel["OI"], dtype=float)
        day_t = np.asarray(panel["ret24"], dtype=float)
        med_t = pd.DataFrame(oi_t).rolling(168, min_periods=24).median().shift(1).to_numpy()
        thin = np.isfinite(oi_t) & np.isfinite(med_t) & (med_t > 0) & (oi_t < float(cfg.thin_oi) * med_t)
        thin_short = thin & np.isfinite(day_t) & (day_t > 0)
        thin_long = thin & np.isfinite(day_t) & (day_t < 0)
    against_short = None
    against_long = None
    if cfg.oi_against:
        oi_a = np.asarray(panel["OI"], dtype=float)
        day_a = np.asarray(panel["ret24"], dtype=float)
        chg_a = np.full_like(oi_a, np.nan)
        with np.errstate(all="ignore"):
            chg_a[24:] = np.where(oi_a[:-24] > 0, oi_a[24:] / oi_a[:-24] - 1.0, np.nan)
        fin_a = np.isfinite(chg_a)
        cnt_a = fin_a.sum(axis=1)
        sum_a = np.nansum(np.where(fin_a, chg_a, 0.0), axis=1)
        book_a = np.full_like(chg_a, np.nan)
        for j in range(chg_a.shape[1]):
            denom = cnt_a - fin_a[:, j].astype(int)
            others = sum_a - np.where(fin_a[:, j], chg_a[:, j], 0.0)
            with np.errstate(all="ignore"):
                book_a[:, j] = np.where(denom >= 4, others / denom, np.nan)
        against_short = np.isfinite(chg_a) & np.isfinite(book_a) & (chg_a > 0) & (book_a < 0) & np.isfinite(day_a) & (day_a > 0)
        against_long = np.isfinite(chg_a) & np.isfinite(book_a) & (chg_a < 0) & (book_a > 0) & np.isfinite(day_a) & (day_a < 0)
    down_short = None
    down_long = None
    if cfg.down_beta is not None:
        c_d = np.asarray(panel["C"], dtype=float)
        day_d = np.asarray(panel["ret24"], dtype=float)
        r_d = np.full_like(c_d, np.nan)
        with np.errstate(all="ignore"):
            r_d[1:] = np.where(c_d[:-1] > 0, c_d[1:] / c_d[:-1] - 1.0, np.nan)
        fin_d = np.isfinite(r_d)
        cnt_d = fin_d.sum(axis=1)
        sum_d = np.nansum(np.where(fin_d, r_d, 0.0), axis=1)
        book_d = np.full_like(r_d, np.nan)
        for j in range(r_d.shape[1]):
            denom = cnt_d - fin_d[:, j].astype(int)
            others = sum_d - np.where(fin_d[:, j], r_d[:, j], 0.0)
            with np.errstate(all="ignore"):
                book_d[:, j] = np.where(denom >= 4, others / denom, np.nan)
        beta_d = np.full_like(r_d, np.nan)
        hurdle = float(cfg.down_beta)
        for j in range(r_d.shape[1]):
            rj = r_d[:, j]
            bj = book_d[:, j]
            for t in range(71, r_d.shape[0]):
                sl = slice(t - 71, t + 1)
                msk = np.isfinite(rj[sl]) & np.isfinite(bj[sl]) & (bj[sl] < 0)
                if int(msk.sum()) < 12:
                    continue
                x = bj[sl][msk]
                y = rj[sl][msk]
                vx = float(np.dot(x - x.mean(), x - x.mean()) / x.size)
                if vx <= 0:
                    continue
                beta_d[t, j] = float(np.dot(y - y.mean(), x - x.mean()) / x.size) / vx
        down_short = np.isfinite(beta_d) & (beta_d > hurdle) & np.isfinite(day_d) & (day_d > 0)
        down_long = np.isfinite(beta_d) & (beta_d < hurdle) & np.isfinite(day_d) & (day_d < 0)
    hhi_hit = None
    if cfg.vol_hhi is not None:
        v_h = np.asarray(panel["V"], dtype=float)
        day_h = np.asarray(panel["ret24"], dtype=float)
        hhi_v = np.full_like(v_h, np.nan)
        for t in range(23, v_h.shape[0]):
            w = v_h[t - 23 : t + 1]
            ok = np.isfinite(w) & (w > 0)
            cnt = ok.sum(axis=0)
            tot = np.where(ok, w, 0.0).sum(axis=0)
            with np.errstate(all="ignore"):
                share = np.where(ok & (tot > 0), w / tot, 0.0)
                hh = (share ** 2).sum(axis=0)
            hhi_v[t] = np.where(cnt >= 12, hh, np.nan)
        hhi_hit = np.isfinite(hhi_v) & (hhi_v > float(cfg.vol_hhi)) & np.isfinite(day_h) & (
            ((day_h > 0)) | (day_h < 0)
        )
        hhi_short = hhi_hit & (day_h > 0)
        hhi_long = hhi_hit & (day_h < 0)
    rep_short = None
    if cfg.repeat_high is not None:
        h_r = np.asarray(panel["H"], dtype=float)
        l_r = np.asarray(panel["L"], dtype=float)
        day_r = np.asarray(panel["ret24"], dtype=float)
        n_hi = np.full(h_r.shape, np.nan)
        n_lo = np.full(h_r.shape, np.nan)
        for t in range(23, h_r.shape[0]):
            early_h = h_r[t - 23 : t - 5]
            early_l = l_r[t - 23 : t - 5]
            late_h = h_r[t - 5 : t + 1]
            late_l = l_r[t - 5 : t + 1]
            cnt = np.isfinite(early_h).sum(axis=0)
            hh = np.where(np.isfinite(early_h), early_h, -np.inf).max(axis=0)
            ll = np.where(np.isfinite(early_l), early_l, np.inf).min(axis=0)
            hh = np.where(np.isfinite(hh) & (hh > -np.inf), hh, np.nan)
            ll = np.where(np.isfinite(ll) & (ll < np.inf), ll, np.nan)
            ok = cnt >= 12
            n_hi[t] = np.where(ok & np.isfinite(hh), np.sum(np.isfinite(late_h) & (late_h > hh), axis=0), np.nan)
            n_lo[t] = np.where(ok & np.isfinite(ll) & (ll > 0), np.sum(np.isfinite(late_l) & (late_l < ll), axis=0), np.nan)
        need = int(cfg.repeat_high)
        rep_short = np.isfinite(n_hi) & (n_hi >= need) & np.isfinite(day_r) & (day_r > 0)
        rep_long = np.isfinite(n_lo) & (n_lo >= need) & np.isfinite(day_r) & (day_r < 0)
    oic_short = None
    if cfg.oi_corr is not None:
        oi_c = np.asarray(panel["OI"], dtype=float)
        day_c = np.asarray(panel["ret24"], dtype=float)
        step_c = np.full_like(C, np.nan)
        doi_c = np.full_like(oi_c, np.nan)
        with np.errstate(all="ignore"):
            step_c[1:] = np.where(C[:-1] > 0, C[1:] / C[:-1] - 1.0, np.nan)
            doi_c[1:] = oi_c[1:] - oi_c[:-1]
        corr_c = np.full_like(C, np.nan)
        hurdle_c = float(cfg.oi_corr)
        for t in range(24, C.shape[0]):
            rr = step_c[t - 23 : t + 1]
            dd = doi_c[t - 23 : t + 1]
            ok_r = np.isfinite(rr)
            for j in range(C.shape[1]):
                others = np.concatenate((dd[:, :j], dd[:, j + 1 :]), axis=1)
                n_oth = np.isfinite(others).sum(axis=1)
                with np.errstate(all="ignore"):
                    book = np.nanmean(others, axis=1)
                m = ok_r[:, j] & np.isfinite(book) & (n_oth >= 4)
                if int(m.sum()) < 12:
                    continue
                yy = rr[m, j]
                xx = book[m]
                if float(yy.std()) == 0.0 or float(xx.std()) == 0.0:
                    continue
                corr_c[t, j] = float(np.corrcoef(yy, xx)[0, 1])
        oic_short = np.isfinite(corr_c) & (corr_c > hurdle_c) & np.isfinite(day_c) & (day_c > 0)
        oic_long = np.isfinite(corr_c) & (corr_c < -hurdle_c) & np.isfinite(day_c) & (day_c < 0)
    clk_short = None
    if cfg.book_clock is not None:
        v_k = np.asarray(panel["V"], dtype=float)
        day_k = np.asarray(panel["ret24"], dtype=float)
        step_k = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step_k[1:] = np.where(C[:-1] > 0, C[1:] / C[:-1] - 1.0, np.nan)
        ok_k = np.isfinite(step_k)
        cnt_k = ok_k.sum(axis=1)
        sum_k = np.nansum(np.where(ok_k, step_k, 0.0), axis=1)
        book_k = np.full_like(step_k, np.nan)
        for j in range(C.shape[1]):
            denom = cnt_k - ok_k[:, j].astype(int)
            others = sum_k - np.where(ok_k[:, j], step_k[:, j], 0.0)
            with np.errstate(all="ignore"):
                book_k[:, j] = np.where(denom >= 4, others / np.maximum(denom, 1), np.nan)
        share_up = np.full_like(v_k, np.nan)
        share_dn = np.full_like(v_k, np.nan)
        for t in range(23, C.shape[0]):
            w = v_k[t - 23 : t + 1]
            b = book_k[t - 23 : t + 1]
            good = np.isfinite(w) & (w > 0) & np.isfinite(b)
            c = good.sum(axis=0)
            tot = np.where(good, w, 0.0).sum(axis=0)
            up = np.where(good & (b > 0), w, 0.0).sum(axis=0)
            dn = np.where(good & (b < 0), w, 0.0).sum(axis=0)
            okw = (c >= 12) & (tot > 0)
            with np.errstate(all="ignore"):
                share_up[t] = np.where(okw, up / tot, np.nan)
                share_dn[t] = np.where(okw, dn / tot, np.nan)
        hurdle_k = float(cfg.book_clock)
        clk_short = np.isfinite(share_up) & (share_up >= hurdle_k) & np.isfinite(day_k) & (day_k > 0)
        clk_long = np.isfinite(share_dn) & (share_dn >= hurdle_k) & np.isfinite(day_k) & (day_k < 0)
    peak_short = None
    if cfg.vol_peak is not None:
        v_p = np.asarray(panel["V"], dtype=float)
        h_p = np.asarray(panel["H"], dtype=float)
        l_p = np.asarray(panel["L"], dtype=float)
        day_p = np.asarray(panel["ret24"], dtype=float)
        gap_p = int(cfg.vol_peak)
        lead_h = np.full(v_p.shape, np.nan)
        lead_l = np.full(l_p.shape, np.nan)
        idx = np.arange(v_p.shape[1])
        for t in range(23, v_p.shape[0]):
            vv = v_p[t - 23 : t + 1]
            hh = h_p[t - 23 : t + 1]
            ll = l_p[t - 23 : t + 1]
            enough = (np.isfinite(vv) & (vv > 0)).sum(axis=0) >= 12
            v2 = np.where(np.isfinite(vv), vv, -np.inf)
            iv = np.argmax(v2, axis=0)
            vmax = v2[iv, idx]
            unique_v = (np.isfinite(vv) & (vv == vmax)).sum(axis=0) == 1
            h2 = np.where(np.isfinite(hh), hh, -np.inf)
            ih = np.argmax(h2, axis=0)
            hmax = h2[ih, idx]
            unique_h = (np.isfinite(hh) & (hh == hmax)).sum(axis=0) == 1
            l2 = np.where(np.isfinite(ll), ll, np.inf)
            il = np.argmin(l2, axis=0)
            lmin = l2[il, idx]
            unique_l = (np.isfinite(ll) & (ll == lmin)).sum(axis=0) == 1
            okv = enough & unique_v & np.isfinite(vmax) & (vmax > 0)
            lead_h[t] = np.where(okv & unique_h & np.isfinite(hmax), ih - iv, np.nan)
            lead_l[t] = np.where(okv & unique_l & np.isfinite(lmin) & (lmin > 0), il - iv, np.nan)
        peak_short = np.isfinite(lead_h) & (lead_h > gap_p) & np.isfinite(day_p) & (day_p > 0)
        peak_long = np.isfinite(lead_l) & (lead_l > gap_p) & np.isfinite(day_p) & (day_p < 0)
    oipeak_short = None
    if cfg.oi_peak is not None:
        o_p = np.asarray(panel["OI"], dtype=float)
        h_o = np.asarray(panel["H"], dtype=float)
        l_o = np.asarray(panel["L"], dtype=float)
        day_o = np.asarray(panel["ret24"], dtype=float)
        gap_o = int(cfg.oi_peak)
        lead_oh = np.full(o_p.shape, np.nan)
        lead_ol = np.full(o_p.shape, np.nan)
        idx_o = np.arange(o_p.shape[1])
        for t in range(23, o_p.shape[0]):
            oo = o_p[t - 23 : t + 1]
            hh = h_o[t - 23 : t + 1]
            ll = l_o[t - 23 : t + 1]
            enough = (np.isfinite(oo) & (oo > 0)).sum(axis=0) >= 12
            o2 = np.where(np.isfinite(oo), oo, -np.inf)
            io = np.argmax(o2, axis=0)
            omax = o2[io, idx_o]
            unique_o = (np.isfinite(oo) & (oo == omax)).sum(axis=0) == 1
            h2 = np.where(np.isfinite(hh), hh, -np.inf)
            ih = np.argmax(h2, axis=0)
            hmax = h2[ih, idx_o]
            unique_h = (np.isfinite(hh) & (hh == hmax)).sum(axis=0) == 1
            l2 = np.where(np.isfinite(ll), ll, np.inf)
            il = np.argmin(l2, axis=0)
            lmin = l2[il, idx_o]
            unique_l = (np.isfinite(ll) & (ll == lmin)).sum(axis=0) == 1
            oko = enough & unique_o & np.isfinite(omax) & (omax > 0)
            lead_oh[t] = np.where(oko & unique_h & np.isfinite(hmax), ih - io, np.nan)
            lead_ol[t] = np.where(oko & unique_l & np.isfinite(lmin) & (lmin > 0), il - io, np.nan)
        oipeak_short = np.isfinite(lead_oh) & (lead_oh > gap_o) & np.isfinite(day_o) & (day_o > 0)
        oipeak_long = np.isfinite(lead_ol) & (lead_ol > gap_o) & np.isfinite(day_o) & (day_o < 0)
    qext_short = None
    if cfg.quiet_extreme:
        v_q = np.asarray(panel["V"], dtype=float)
        h_q = np.asarray(panel["H"], dtype=float)
        l_q = np.asarray(panel["L"], dtype=float)
        day_q = np.asarray(panel["ret24"], dtype=float)
        qext_short = np.zeros(v_q.shape, dtype=bool)
        qext_long = np.zeros(v_q.shape, dtype=bool)
        idx_q = np.arange(v_q.shape[1])
        for t in range(23, v_q.shape[0]):
            hh = h_q[t - 23 : t + 1]
            ll = l_q[t - 23 : t + 1]
            vv = v_q[t - 23 : t + 1]
            enough = (np.isfinite(vv) & (vv > 0)).sum(axis=0) >= 12
            h2 = np.where(np.isfinite(hh), hh, -np.inf)
            ih = np.argmax(h2, axis=0)
            hmax = h2[ih, idx_q]
            uniq_h = np.isfinite(hmax) & (hmax > -np.inf) & ((np.isfinite(hh) & (hh == hmax)).sum(axis=0) == 1)
            l2 = np.where(np.isfinite(ll), ll, np.inf)
            il = np.argmin(l2, axis=0)
            lmin = l2[il, idx_q]
            uniq_l = np.isfinite(lmin) & (lmin > 0) & (lmin < np.inf) & ((np.isfinite(ll) & (ll == lmin)).sum(axis=0) == 1)
            ok = enough & uniq_h & uniq_l
            vh = vv[ih, idx_q]
            vl = vv[il, idx_q]
            qext_short[t] = ok & np.isfinite(vh) & np.isfinite(vl) & (vh < vl) & np.isfinite(day_q[t]) & (day_q[t] > 0)
            qext_long[t] = ok & np.isfinite(vh) & np.isfinite(vl) & (vl < vh) & np.isfinite(day_q[t]) & (day_q[t] < 0)
    wext_short = None
    if cfg.wide_extreme:
        sp_w = np.asarray(panel["SP_O"], dtype=float)
        h_w = np.asarray(panel["H"], dtype=float)
        l_w = np.asarray(panel["L"], dtype=float)
        day_w = np.asarray(panel["ret24"], dtype=float)
        wext_short = np.zeros(sp_w.shape, dtype=bool)
        wext_long = np.zeros(sp_w.shape, dtype=bool)
        idx_w = np.arange(sp_w.shape[1])
        for t in range(23, sp_w.shape[0]):
            hh = h_w[t - 23 : t + 1]
            ll = l_w[t - 23 : t + 1]
            ss = sp_w[t - 23 : t + 1]
            n_sp = np.isfinite(ss).sum(axis=0) >= 12
            h2 = np.where(np.isfinite(hh), hh, -np.inf)
            ih = np.argmax(h2, axis=0)
            hmax = h2[ih, idx_w]
            uniq_h = np.isfinite(hmax) & (hmax > -np.inf) & ((np.isfinite(hh) & (hh == hmax)).sum(axis=0) == 1)
            l2 = np.where(np.isfinite(ll), ll, np.inf)
            il = np.argmin(l2, axis=0)
            lmin = l2[il, idx_w]
            uniq_l = np.isfinite(lmin) & (lmin > 0) & (lmin < np.inf) & ((np.isfinite(ll) & (ll == lmin)).sum(axis=0) == 1)
            sh = ss[ih, idx_w]
            sl = ss[il, idx_w]
            ok = uniq_h & uniq_l & n_sp & np.isfinite(sh) & np.isfinite(sl)
            wext_short[t] = ok & (sh > sl) & np.isfinite(day_w[t]) & (day_w[t] > 0)
            wext_long[t] = ok & (sl > sh) & np.isfinite(day_w[t]) & (day_w[t] < 0)
    late_short = None
    if cfg.late_range is not None:
        h_l = np.asarray(panel["H"], dtype=float)
        l_l = np.asarray(panel["L"], dtype=float)
        day_l = np.asarray(panel["ret24"], dtype=float)
        hi24 = pd.DataFrame(h_l).rolling(24, min_periods=24).max().to_numpy()
        lo24 = pd.DataFrame(l_l).rolling(24, min_periods=24).min().to_numpy()
        hi6 = pd.DataFrame(h_l).rolling(6, min_periods=6).max().to_numpy()
        lo6 = pd.DataFrame(l_l).rolling(6, min_periods=6).min().to_numpy()
        nfin = pd.DataFrame(np.isfinite(h_l) & np.isfinite(l_l)).rolling(24, min_periods=12).sum().to_numpy()
        rng = hi24 - lo24
        frac = float(cfg.late_range)
        late_short = (
            np.isfinite(hi6) & np.isfinite(lo6) & (hi6 > lo6) & (rng > 0)
            & ((hi6 - lo6) > frac * rng) & (nfin >= 12) & np.isfinite(day_l) & (day_l > 0)
        )
        late_long = (
            np.isfinite(hi6) & np.isfinite(lo6) & (hi6 > lo6) & (rng > 0)
            & ((hi6 - lo6) > frac * rng) & (nfin >= 12) & np.isfinite(day_l) & (day_l < 0)
        )
    hcnt_short = None
    if cfg.hour_count is not None:
        c_h = np.asarray(panel["C"], dtype=float)
        day_h = np.asarray(panel["ret24"], dtype=float)
        r1 = np.full_like(c_h, np.nan)
        with np.errstate(all="ignore"):
            r1[1:] = np.where(c_h[:-1] > 0, c_h[1:] / c_h[:-1] - 1.0, np.nan)
        need = int(cfg.hour_count)
        hcnt_short = np.zeros(c_h.shape, dtype=bool)
        hcnt_long = np.zeros(c_h.shape, dtype=bool)
        for t in range(24, c_h.shape[0]):
            rr = r1[t - 23 : t + 1]
            finite = np.isfinite(rr)
            nfin = finite.sum(axis=0)
            n_up = (finite & (rr > 0)).sum(axis=0)
            n_dn = (finite & (rr < 0)).sum(axis=0)
            hcnt_short[t] = (nfin >= 18) & (n_up >= need) & np.isfinite(day_h[t]) & (day_h[t] > 0)
            hcnt_long[t] = (nfin >= 18) & (n_dn >= need) & np.isfinite(day_h[t]) & (day_h[t] < 0)
    slow_short = None
    if cfg.slow_half is not None:
        c_s = np.asarray(panel["C"], dtype=float)
        day_s = np.asarray(panel["ret24"], dtype=float)
        half = int(cfg.slow_half)
        span = 2 * half
        slow_short = np.zeros(c_s.shape, dtype=bool)
        slow_long = np.zeros(c_s.shape, dtype=bool)
        c0 = c_s[:-span]
        cm = c_s[half:-half]
        c1 = c_s[span:]
        with np.errstate(all="ignore"):
            first = np.where(c0 > 0, cm / c0 - 1.0, np.nan)
            second = np.where(cm > 0, c1 / cm - 1.0, np.nan)
        day = day_s[span:]
        slow_short[span:] = np.isfinite(first) & np.isfinite(second) & (first > 0) & (second > 0) & (second < first) & np.isfinite(day) & (day > 0)
        slow_long[span:] = np.isfinite(first) & np.isfinite(second) & (first < 0) & (second < 0) & (np.abs(second) < np.abs(first)) & np.isfinite(day) & (day < 0)
    flip_short = None
    if cfg.oi_flip is not None:
        oi_f = np.asarray(panel["OI"], dtype=float)
        day_f = np.asarray(panel["ret24"], dtype=float)
        mid = int(cfg.oi_flip)
        span_f = 2 * mid
        flip_short = np.zeros(oi_f.shape, dtype=bool)
        flip_long = np.zeros(oi_f.shape, dtype=bool)
        now = oi_f[span_f:]
        mid_oi = oi_f[mid:-mid]
        prev = oi_f[:-span_f]
        day = day_f[span_f:]
        path = (
            np.isfinite(now) & np.isfinite(mid_oi) & np.isfinite(prev)
            & (now > 0) & (mid_oi > 0) & (prev > 0)
            & (mid_oi > prev) & (now < mid_oi)
        )
        flip_short[span_f:] = path & np.isfinite(day) & (day > 0)
        flip_long[span_f:] = path & np.isfinite(day) & (day < 0)
    pday_short = None
    if cfg.prior_flip:
        day_p = np.asarray(panel["ret24"], dtype=float)
        pday_short = np.zeros(day_p.shape, dtype=bool)
        pday_long = np.zeros(day_p.shape, dtype=bool)
        pday_short[24:] = np.isfinite(day_p[24:]) & np.isfinite(day_p[:-24]) & (day_p[24:] > 0) & (day_p[:-24] < 0)
        pday_long[24:] = np.isfinite(day_p[24:]) & np.isfinite(day_p[:-24]) & (day_p[24:] < 0) & (day_p[:-24] > 0)
    psign_short = None
    if cfg.oi_peak_sign:
        c_ps = np.asarray(panel["C"], dtype=float)
        oi_ps = np.asarray(panel["OI"], dtype=float)
        day_ps = np.asarray(panel["ret24"], dtype=float)
        r_ps = np.full_like(c_ps, np.nan)
        with np.errstate(all="ignore"):
            r_ps[1:] = np.where(c_ps[:-1] > 0, c_ps[1:] / c_ps[:-1] - 1.0, np.nan)
        psign_short = np.zeros(c_ps.shape, dtype=bool)
        psign_long = np.zeros(c_ps.shape, dtype=bool)
        idx_ps = np.arange(c_ps.shape[1])
        for t in range(23, c_ps.shape[0]):
            oo = oi_ps[t - 23 : t + 1]
            enough = (np.isfinite(oo) & (oo > 0)).sum(axis=0) >= 12
            o2 = np.where(np.isfinite(oo), oo, -np.inf)
            io = np.argmax(o2, axis=0)
            omax = o2[io, idx_ps]
            uniq = np.isfinite(omax) & (omax > 0) & ((np.isfinite(oo) & (oo == omax)).sum(axis=0) == 1)
            hr = r_ps[t - 23 + io, idx_ps]
            psign_short[t] = enough & uniq & np.isfinite(hr) & (hr < 0) & np.isfinite(day_ps[t]) & (day_ps[t] > 0)
            psign_long[t] = enough & uniq & np.isfinite(hr) & (hr > 0) & np.isfinite(day_ps[t]) & (day_ps[t] < 0)
    bshare_short = None
    if cfg.book_share:
        oi_b = np.asarray(panel["OI"], dtype=float)
        day_b = np.asarray(panel["ret24"], dtype=float)
        pos_b = np.isfinite(oi_b) & (oi_b > 0)
        cnt_b = pos_b.sum(axis=1)
        tot_b = np.where(pos_b, oi_b, 0.0).sum(axis=1)
        bshare_short = np.zeros(oi_b.shape, dtype=bool)
        bshare_long = np.zeros(oi_b.shape, dtype=bool)
        with np.errstate(all="ignore"):
            now_s = np.where(pos_b[24:] & (tot_b[24:, None] > 0), oi_b[24:] / tot_b[24:, None], np.nan)
            prev_s = np.where(pos_b[:-24] & (tot_b[:-24, None] > 0), oi_b[:-24] / tot_b[:-24, None], np.nan)
        ok_book = (cnt_b[24:] >= 6) & (cnt_b[:-24] >= 6)
        day = day_b[24:]
        bshare_short[24:] = ok_book[:, None] & np.isfinite(now_s) & np.isfinite(prev_s) & (now_s > prev_s) & np.isfinite(day) & (day > 0)
        bshare_long[24:] = ok_book[:, None] & np.isfinite(now_s) & np.isfinite(prev_s) & (now_s < prev_s) & np.isfinite(day) & (day < 0)
    gap_short = None
    if cfg.extreme_gap is not None:
        h_g = np.asarray(panel["H"], dtype=float)
        l_g = np.asarray(panel["L"], dtype=float)
        day_g = np.asarray(panel["ret24"], dtype=float)
        need_g = int(cfg.extreme_gap)
        gap_short = np.zeros(h_g.shape, dtype=bool)
        gap_long = np.zeros(h_g.shape, dtype=bool)
        idx_g = np.arange(h_g.shape[1])
        for t in range(23, h_g.shape[0]):
            hh = h_g[t - 23 : t + 1]
            ll = l_g[t - 23 : t + 1]
            enough = (np.isfinite(hh) & np.isfinite(ll)).sum(axis=0) >= 12
            h2 = np.where(np.isfinite(hh), hh, -np.inf)
            ih = np.argmax(h2, axis=0)
            hmax = h2[ih, idx_g]
            uniq_h = np.isfinite(hmax) & (hmax > -np.inf) & ((np.isfinite(hh) & (hh == hmax)).sum(axis=0) == 1)
            l2 = np.where(np.isfinite(ll), ll, np.inf)
            il = np.argmin(l2, axis=0)
            lmin = l2[il, idx_g]
            uniq_l = np.isfinite(lmin) & (lmin > 0) & (lmin < np.inf) & ((np.isfinite(ll) & (ll == lmin)).sum(axis=0) == 1)
            far = np.abs(ih.astype(int) - il.astype(int)) > need_g
            gap_short[t] = enough & uniq_h & uniq_l & far & np.isfinite(day_g[t]) & (day_g[t] > 0)
            gap_long[t] = enough & uniq_h & uniq_l & far & np.isfinite(day_g[t]) & (day_g[t] < 0)
    now_short = None
    if cfg.oi_now:
        oi_n = np.asarray(panel["OI"], dtype=float)
        day_n = np.asarray(panel["ret24"], dtype=float)
        now_short = np.zeros(oi_n.shape, dtype=bool)
        now_long = np.zeros(oi_n.shape, dtype=bool)
        idx_n = np.arange(oi_n.shape[1])
        for t in range(23, oi_n.shape[0]):
            w = oi_n[t - 23 : t + 1]
            hot = np.isfinite(w) & (w > 0)
            enough = hot.sum(axis=0) >= 12
            w2 = np.where(hot, w, -np.inf)
            im = np.argmax(w2, axis=0)
            mx = w2[im, idx_n]
            uniq = np.isfinite(mx) & (mx > 0) & ((hot & (w == mx)).sum(axis=0) == 1)
            is_now = im == 23
            now_short[t] = enough & uniq & is_now & np.isfinite(day_n[t]) & (day_n[t] > 0)
            now_long[t] = enough & uniq & is_now & np.isfinite(day_n[t]) & (day_n[t] < 0)
    vrank_short = None
    if cfg.vol_rank is not None:
        v_r = np.asarray(panel["V"], dtype=float)
        day_r = np.asarray(panel["ret24"], dtype=float)
        places = int(cfg.vol_rank)
        n_names = v_r.shape[1]
        vrank_short = np.zeros(v_r.shape, dtype=bool)
        vrank_long = np.zeros(v_r.shape, dtype=bool)

        def _vranks(row: np.ndarray) -> np.ndarray:
            out = np.full(n_names, np.nan)
            hot = np.isfinite(row) & (row > 0)
            order = np.argsort(-np.where(hot, row, -np.inf))
            place = 0
            for k in order:
                if not hot[k]:
                    break
                place += 1
                out[k] = place
            return out

        for t in range(24, v_r.shape[0]):
            hot_now = np.isfinite(v_r[t]) & (v_r[t] > 0)
            hot_prev = np.isfinite(v_r[t - 24]) & (v_r[t - 24] > 0)
            if int(hot_now.sum()) < 6 or int(hot_prev.sum()) < 6:
                continue
            now_rank = _vranks(v_r[t])
            prev_rank = _vranks(v_r[t - 24])
            both = np.isfinite(now_rank) & np.isfinite(prev_rank) & np.isfinite(day_r[t])
            vrank_short[t] = both & ((prev_rank - now_rank) >= places) & (day_r[t] > 0)
            vrank_long[t] = both & ((now_rank - prev_rank) >= places) & (day_r[t] < 0)
    back_short = None
    if cfg.half_back:
        c_b = np.asarray(panel["C"], dtype=float)
        day_b = np.asarray(panel["ret24"], dtype=float)
        r_b = np.full(c_b.shape, np.nan)
        with np.errstate(all="ignore"):
            r_b[1:] = np.where(c_b[:-1] > 0, c_b[1:] / c_b[:-1] - 1.0, np.nan)
        prev_b = r_b[:-1]
        cur_b = r_b[1:]
        ok_b = np.isfinite(prev_b) & np.isfinite(cur_b) & np.isfinite(day_b[1:])
        back_short = np.zeros(c_b.shape, dtype=bool)
        back_long = np.zeros(c_b.shape, dtype=bool)
        back_short[1:] = ok_b & (prev_b > 0) & (cur_b < 0) & (-cur_b > 0.5 * prev_b) & (day_b[1:] > 0)
        back_long[1:] = ok_b & (prev_b < 0) & (cur_b > 0) & (cur_b > 0.5 * (-prev_b)) & (day_b[1:] < 0)
    qrange_short = None
    if cfg.quiet_range:
        h_q = np.asarray(panel["H"], dtype=float)
        l_q = np.asarray(panel["L"], dtype=float)
        day_q = np.asarray(panel["ret24"], dtype=float)
        span_q = h_q - l_q
        qrange_short = np.zeros(h_q.shape, dtype=bool)
        qrange_long = np.zeros(h_q.shape, dtype=bool)
        for t in range(23, h_q.shape[0]):
            prior = span_q[t - 23 : t]
            hot = np.isfinite(prior) & (prior > 0)
            enough = hot.sum(axis=0) >= 12
            med = np.full(h_q.shape[1], np.nan)
            if bool(enough.any()):
                med[enough] = np.nanmedian(np.where(hot[:, enough], prior[:, enough], np.nan), axis=0)
            quiet = enough & np.isfinite(med) & np.isfinite(span_q[t]) & (span_q[t] < med) & np.isfinite(day_q[t])
            qrange_short[t] = quiet & (day_q[t] > 0)
            qrange_long[t] = quiet & (day_q[t] < 0)
    other_short = None
    if cfg.other_move is not None:
        day_o = np.asarray(panel["ret24"], dtype=float)
        hurdle = float(cfg.other_move)
        other_short = np.zeros(day_o.shape, dtype=bool)
        other_long = np.zeros(day_o.shape, dtype=bool)
        n_o = day_o.shape[1]
        for t in range(day_o.shape[0]):
            row = day_o[t]
            finite = np.isfinite(row)
            if int(finite.sum()) < 7:
                continue
            for j in range(n_o):
                if not finite[j]:
                    continue
                others = np.concatenate((row[:j], row[j + 1 :]))
                good = others[np.isfinite(others)]
                if good.size < 6:
                    continue
                if row[j] > 0 and np.any(good < -hurdle):
                    other_short[t, j] = True
                if row[j] < 0 and np.any(good > hurdle):
                    other_long[t, j] = True
    morning_short = None
    if cfg.us_morning:
        day_m = np.asarray(panel["ret24"], dtype=float)
        am = np.isin(np.asarray(panel["dt"].hour), (13, 14, 15, 16))
        morning_short = am[:, None] & np.isfinite(day_m) & (day_m > 0)
        morning_long = am[:, None] & np.isfinite(day_m) & (day_m < 0)
    odip_short = None
    if cfg.oi_dip:
        oi_d = np.asarray(panel["OI"], dtype=float)
        day_d = np.asarray(panel["ret24"], dtype=float)
        odip_short = np.zeros(oi_d.shape, dtype=bool)
        odip_long = np.zeros(oi_d.shape, dtype=bool)
        ok_d = (
            np.isfinite(oi_d[24:])
            & np.isfinite(oi_d[23:-1])
            & np.isfinite(oi_d[:-24])
            & (oi_d[24:] > 0)
            & (oi_d[23:-1] > 0)
            & (oi_d[:-24] > 0)
        )
        path_d = ok_d & (oi_d[24:] > oi_d[:-24]) & (oi_d[24:] < oi_d[23:-1]) & np.isfinite(day_d[24:])
        odip_short[24:] = path_d & (day_d[24:] > 0)
        odip_long[24:] = path_d & (day_d[24:] < 0)
    olead_short = None
    if cfg.oi_lead:
        oi_l = np.asarray(panel["OI"], dtype=float)
        day_l = np.asarray(panel["ret24"], dtype=float)
        olead_short = np.zeros(oi_l.shape, dtype=bool)
        olead_long = np.zeros(oi_l.shape, dtype=bool)
        hot_oi = np.isfinite(oi_l) & (oi_l > 0)
        for t in range(oi_l.shape[0]):
            if int(hot_oi[t].sum()) < 6:
                continue
            row = np.where(hot_oi[t], oi_l[t], np.nan)
            mx = np.nanmax(row)
            mn = np.nanmin(row)
            if not np.isfinite(mx) or not np.isfinite(mn):
                continue
            uniq_hi = int((hot_oi[t] & (oi_l[t] == mx)).sum()) == 1
            uniq_lo = int((hot_oi[t] & (oi_l[t] == mn)).sum()) == 1
            olead_short[t] = uniq_hi & hot_oi[t] & (oi_l[t] == mx) & np.isfinite(day_l[t]) & (day_l[t] > 0)
            olead_long[t] = uniq_lo & hot_oi[t] & (oi_l[t] == mn) & np.isfinite(day_l[t]) & (day_l[t] < 0)
    wick_short = None
    if cfg.reject_wick:
        c_w = np.asarray(panel["C"], dtype=float)
        h_w = np.asarray(panel["H"], dtype=float)
        l_w = np.asarray(panel["L"], dtype=float)
        o_w = np.asarray(panel["O"], dtype=float)
        day_w = np.asarray(panel["ret24"], dtype=float)
        body_w = c_w - o_w
        wick_short = (
            np.isfinite(h_w) & np.isfinite(c_w) & np.isfinite(o_w)
            & (body_w > 0) & ((h_w - c_w) > 2.0 * body_w)
            & np.isfinite(day_w) & (day_w > 0)
        )
        wick_long = (
            np.isfinite(l_w) & np.isfinite(c_w) & np.isfinite(o_w)
            & (body_w < 0) & ((c_w - l_w) > 2.0 * (-body_w))
            & np.isfinite(day_w) & (day_w < 0)
        )
    qhour_short = None
    if cfg.quiet_hour:
        c_h = np.asarray(panel["C"], dtype=float)
        v_h = np.asarray(panel["V"], dtype=float)
        day_h = np.asarray(panel["ret24"], dtype=float)
        r_h = np.full(c_h.shape, np.nan)
        with np.errstate(all="ignore"):
            r_h[1:] = np.where(c_h[:-1] > 0, c_h[1:] / c_h[:-1] - 1.0, np.nan)
        qhour_short = np.zeros(c_h.shape, dtype=bool)
        qhour_long = np.zeros(c_h.shape, dtype=bool)
        for t in range(23, c_h.shape[0]):
            w = v_h[t - 23 : t + 1]
            hot = np.isfinite(w) & (w > 0)
            enough = hot.sum(axis=0) >= 12
            med = np.full(c_h.shape[1], np.nan)
            if bool(enough.any()):
                med[enough] = np.nanmedian(np.where(hot[:, enough], w[:, enough], np.nan), axis=0)
            below = (
                enough
                & np.isfinite(med)
                & np.isfinite(v_h[t])
                & (v_h[t] > 0)
                & (v_h[t] < med)
                & np.isfinite(r_h[t])
                & np.isfinite(day_h[t])
            )
            qhour_short[t] = below & (r_h[t] > 0) & (day_h[t] > 0)
            qhour_long[t] = below & (r_h[t] < 0) & (day_h[t] < 0)
    vslow_short = None
    if cfg.vol_slow:
        c_s = np.asarray(panel["C"], dtype=float)
        v_s = np.asarray(panel["V"], dtype=float)
        day_s = np.asarray(panel["ret24"], dtype=float)
        r4 = np.full(c_s.shape, np.nan)
        with np.errstate(all="ignore"):
            r4[4:] = np.where(c_s[:-4] > 0, c_s[4:] / c_s[:-4] - 1.0, np.nan)
        hot_v = np.isfinite(v_s) & (v_s > 0)
        vsum4 = pd.DataFrame(np.where(hot_v, v_s, 0.0)).rolling(4, min_periods=4).sum().to_numpy()
        vcnt4 = pd.DataFrame(hot_v.astype(float)).rolling(4, min_periods=3).sum().to_numpy()
        vslow_short = np.zeros(c_s.shape, dtype=bool)
        vslow_long = np.zeros(c_s.shape, dtype=bool)
        okv = (
            (vcnt4[8:] >= 3)
            & (vcnt4[4:-4] >= 3)
            & np.isfinite(vsum4[8:])
            & np.isfinite(vsum4[4:-4])
            & (vsum4[8:] < vsum4[4:-4])
            & np.isfinite(r4[8:])
            & np.isfinite(r4[4:-4])
            & np.isfinite(day_s[8:])
        )
        vslow_short[8:] = okv & (r4[8:] > 0) & (r4[4:-4] > 0) & (day_s[8:] > 0)
        vslow_long[8:] = okv & (r4[8:] < 0) & (r4[4:-4] < 0) & (day_s[8:] < 0)
    ogive_short = None
    if cfg.oi_give:
        oi_g = np.asarray(panel["OI"], dtype=float)
        day_g = np.asarray(panel["ret24"], dtype=float)
        ogive_short = np.zeros(oi_g.shape, dtype=bool)
        ogive_long = np.zeros(oi_g.shape, dtype=bool)
        ok_g = (
            np.isfinite(oi_g[48:])
            & np.isfinite(oi_g[24:-24])
            & np.isfinite(oi_g[:-48])
            & (oi_g[48:] > 0)
            & (oi_g[24:-24] > 0)
            & (oi_g[:-48] > 0)
            & (oi_g[48:] < oi_g[24:-24])
            & (oi_g[24:-24] > oi_g[:-48])
            & np.isfinite(day_g[48:])
        )
        ogive_short[48:] = ok_g & (day_g[48:] > 0)
        ogive_long[48:] = ok_g & (day_g[48:] < 0)
    bdip_short = None
    if cfg.book_dip:
        c_d = np.asarray(panel["C"], dtype=float)
        day_d2 = np.asarray(panel["ret24"], dtype=float)
        r6 = np.full(c_d.shape, np.nan)
        with np.errstate(all="ignore"):
            r6[6:] = np.where(c_d[:-6] > 0, c_d[6:] / c_d[:-6] - 1.0, np.nan)
        bdip_short = np.zeros(c_d.shape, dtype=bool)
        bdip_long = np.zeros(c_d.shape, dtype=bool)
        n_d = c_d.shape[1]
        for t in range(c_d.shape[0]):
            row = r6[t]
            finite = np.isfinite(row)
            if int(finite.sum()) < 7:
                continue
            for j in range(n_d):
                if not finite[j] or not np.isfinite(day_d2[t, j]):
                    continue
                others = row[np.arange(n_d) != j]
                good = others[np.isfinite(others)]
                if good.size < 6:
                    continue
                med = float(np.median(good))
                if row[j] < 0 and med > 0 and day_d2[t, j] > 0:
                    bdip_short[t, j] = True
                if row[j] > 0 and med < 0 and day_d2[t, j] < 0:
                    bdip_long[t, j] = True
    shrink_short = None
    if cfg.shrink_range:
        h_s = np.asarray(panel["H"], dtype=float)
        l_s = np.asarray(panel["L"], dtype=float)
        day_s2 = np.asarray(panel["ret24"], dtype=float)
        span = h_s - l_s
        shrink_short = np.zeros(h_s.shape, dtype=bool)
        shrink_long = np.zeros(h_s.shape, dtype=bool)
        w0, w1, w2, w3 = span[:-3], span[1:-2], span[2:-1], span[3:]
        stair = (
            np.isfinite(w0) & np.isfinite(w1) & np.isfinite(w2) & np.isfinite(w3)
            & (w0 > 0) & (w1 > 0) & (w2 > 0) & (w3 > 0)
            & (w1 < w0) & (w2 < w1) & (w3 < w2)
            & np.isfinite(day_s2[3:])
        )
        shrink_short[3:] = stair & (day_s2[3:] > 0)
        shrink_long[3:] = stair & (day_s2[3:] < 0)
    weekf_short = None
    if cfg.week_flip:
        c_w = np.asarray(panel["C"], dtype=float)
        day_w2 = np.asarray(panel["ret24"], dtype=float)
        prior_week = np.full(c_w.shape, np.nan)
        with np.errstate(all="ignore"):
            prior_week[168:] = np.where(c_w[:-168] > 0, c_w[144:-24] / c_w[:-168] - 1.0, np.nan)
        weekf_short = np.isfinite(prior_week) & np.isfinite(day_w2) & (day_w2 > 0) & (prior_week < 0)
        weekf_long = np.isfinite(prior_week) & np.isfinite(day_w2) & (day_w2 < 0) & (prior_week > 0)
    candle_short = None
    if cfg.candle_flip:
        o_c = np.asarray(panel["O"], dtype=float)
        c_c = np.asarray(panel["C"], dtype=float)
        day_c2 = np.asarray(panel["ret24"], dtype=float)
        candle_short = np.zeros(c_c.shape, dtype=bool)
        candle_long = np.zeros(c_c.shape, dtype=bool)
        body = (
            np.isfinite(c_c[1:]) & np.isfinite(o_c[1:])
            & np.isfinite(c_c[:-1]) & np.isfinite(o_c[:-1])
            & np.isfinite(day_c2[1:])
        )
        candle_short[1:] = body & (c_c[:-1] < o_c[:-1]) & (c_c[1:] > o_c[1:]) & (day_c2[1:] > 0)
        candle_long[1:] = body & (c_c[:-1] > o_c[:-1]) & (c_c[1:] < o_c[1:]) & (day_c2[1:] < 0)
    yquiet_short = None
    if cfg.yday_quiet:
        v_y = np.asarray(panel["V"], dtype=float)
        day_y2 = np.asarray(panel["ret24"], dtype=float)
        yquiet_short = np.zeros(v_y.shape, dtype=bool)
        yquiet_long = np.zeros(v_y.shape, dtype=bool)
        quieter = (
            np.isfinite(v_y[24:]) & np.isfinite(v_y[:-24])
            & (v_y[24:] > 0) & (v_y[:-24] > 0)
            & (v_y[24:] < v_y[:-24])
            & np.isfinite(day_y2[24:])
        )
        yquiet_short[24:] = quieter & (day_y2[24:] > 0)
        yquiet_long[24:] = quieter & (day_y2[24:] < 0)
    hwick_short = None
    if cfg.half_wick:
        h_w = np.asarray(panel["H"], dtype=float)
        l_w = np.asarray(panel["L"], dtype=float)
        c_w2 = np.asarray(panel["C"], dtype=float)
        day_hw = np.asarray(panel["ret24"], dtype=float)
        span_w = h_w - l_w
        upper = h_w - c_w2
        lower = c_w2 - l_w
        finite = np.isfinite(span_w) & (span_w > 0) & np.isfinite(day_hw)
        hwick_short = finite & np.isfinite(upper) & (upper > 0.5 * span_w) & (day_hw > 0)
        hwick_long = finite & np.isfinite(lower) & (lower > 0.5 * span_w) & (day_hw < 0)
    n12_short = None
    if cfg.narrow_12:
        h_n = np.asarray(panel["H"], dtype=float)
        l_n = np.asarray(panel["L"], dtype=float)
        day_n2 = np.asarray(panel["ret24"], dtype=float)
        hi12 = pd.DataFrame(h_n).rolling(12, min_periods=12).max().to_numpy()
        lo12 = pd.DataFrame(l_n).rolling(12, min_periods=12).min().to_numpy()
        span12 = hi12 - lo12
        n12_short = np.zeros(h_n.shape, dtype=bool)
        n12_long = np.zeros(h_n.shape, dtype=bool)
        narrower = (
            np.isfinite(span12[12:]) & np.isfinite(span12[:-12])
            & (span12[12:] > 0) & (span12[:-12] > 0)
            & (span12[12:] < span12[:-12])
            & np.isfinite(day_n2[12:])
        )
        n12_short[12:] = narrower & (day_n2[12:] > 0)
        n12_long[12:] = narrower & (day_n2[12:] < 0)
    oihr_short = None
    if cfg.oi_hour:
        c_h = np.asarray(panel["C"], dtype=float)
        oi_h = np.asarray(panel["OI"], dtype=float)
        day_h2 = np.asarray(panel["ret24"], dtype=float)
        hour_ret = np.full(c_h.shape, np.nan)
        with np.errstate(all="ignore"):
            hour_ret[1:] = np.where(c_h[:-1] > 0, c_h[1:] / c_h[:-1] - 1.0, np.nan)
        oihr_short = np.zeros(c_h.shape, dtype=bool)
        oihr_long = np.zeros(c_h.shape, dtype=bool)
        both_oi = (
            np.isfinite(oi_h[1:]) & np.isfinite(oi_h[:-1])
            & (oi_h[1:] > 0) & (oi_h[:-1] > 0)
            & np.isfinite(hour_ret[1:]) & np.isfinite(day_h2[1:])
        )
        oihr_short[1:] = both_oi & (hour_ret[1:] > 0) & (oi_h[1:] < oi_h[:-1]) & (day_h2[1:] > 0)
        oihr_long[1:] = both_oi & (hour_ret[1:] < 0) & (oi_h[1:] > oi_h[:-1]) & (day_h2[1:] < 0)
    wsp_short = None
    if cfg.wide_book:
        sp_w = np.asarray(panel["SP_O"], dtype=float)
        day_sp = np.asarray(panel["ret24"], dtype=float)
        wsp_short = np.zeros(sp_w.shape, dtype=bool)
        wsp_long = np.zeros(sp_w.shape, dtype=bool)
        n_names = sp_w.shape[1]
        for t in range(sp_w.shape[0]):
            row = sp_w[t]
            fin = np.isfinite(row)
            if int(fin.sum()) < 7:
                continue
            for j in range(n_names):
                if not fin[j] or not np.isfinite(day_sp[t, j]):
                    continue
                others = row[fin & (np.arange(n_names) != j)]
                if others.size < 6:
                    continue
                med = float(np.median(others))
                if row[j] > med and day_sp[t, j] > 0:
                    wsp_short[t, j] = True
                elif row[j] > med and day_sp[t, j] < 0:
                    wsp_long[t, j] = True
    oiq_short = None
    if cfg.oi_quiet:
        oi_q = np.asarray(panel["OI"], dtype=float)
        day_q2 = np.asarray(panel["ret24"], dtype=float)
        hot_oi = np.where(np.isfinite(oi_q) & (oi_q > 0), oi_q, np.nan)
        omed = pd.DataFrame(hot_oi).rolling(24, min_periods=12).median().to_numpy()
        ocnt = pd.DataFrame(np.isfinite(hot_oi).astype(float)).rolling(24, min_periods=12).sum().to_numpy()
        quiet_oi = (
            (ocnt >= 12) & np.isfinite(oi_q) & (oi_q > 0)
            & np.isfinite(omed) & (oi_q < omed) & np.isfinite(day_q2)
        )
        oiq_short = quiet_oi & (day_q2 > 0)
        oiq_long = quiet_oi & (day_q2 < 0)
    q6_short = None
    if cfg.quiet_6:
        h_q = np.asarray(panel["H"], dtype=float)
        l_q = np.asarray(panel["L"], dtype=float)
        day_q6 = np.asarray(panel["ret24"], dtype=float)
        span6 = h_q - l_q
        q6_short = np.zeros(h_q.shape, dtype=bool)
        q6_long = np.zeros(h_q.shape, dtype=bool)
        w0, w1, w2, w3, w4, w5 = span6[:-5], span6[1:-4], span6[2:-3], span6[3:-2], span6[4:-1], span6[5:]
        quiet = (
            np.isfinite(w0) & np.isfinite(w1) & np.isfinite(w2)
            & np.isfinite(w3) & np.isfinite(w4) & np.isfinite(w5)
            & (w0 > 0) & (w1 > 0) & (w2 > 0) & (w3 > 0) & (w4 > 0) & (w5 > 0)
            & (w5 < w0) & (w5 < w1) & (w5 < w2) & (w5 < w3) & (w5 < w4)
            & np.isfinite(day_q6[5:])
        )
        q6_short[5:] = quiet & (day_q6[5:] > 0)
        q6_long[5:] = quiet & (day_q6[5:] < 0)
    p4_short = None
    if cfg.path_4:
        h_p = np.asarray(panel["H"], dtype=float)
        l_p = np.asarray(panel["L"], dtype=float)
        day_p4 = np.asarray(panel["ret24"], dtype=float)
        span_p = h_p - l_p
        good = np.where(np.isfinite(span_p) & (span_p > 0), span_p, np.nan)
        pcnt = pd.DataFrame(np.isfinite(good).astype(float)).rolling(4, min_periods=4).sum().to_numpy()
        psum = pd.DataFrame(np.where(np.isfinite(good), good, 0.0)).rolling(4, min_periods=4).sum().to_numpy()
        shorter = (
            (pcnt[4:] >= 4) & (pcnt[:-4] >= 4)
            & (psum[4:] > 0) & (psum[:-4] > 0)
            & (psum[4:] < psum[:-4])
            & np.isfinite(day_p4[4:])
        )
        p4_short = np.zeros(h_p.shape, dtype=bool)
        p4_long = np.zeros(h_p.shape, dtype=bool)
        p4_short[4:] = shorter & (day_p4[4:] > 0)
        p4_long[4:] = shorter & (day_p4[4:] < 0)
    oflat_short = None
    if cfg.oi_flat:
        oi_f = np.asarray(panel["OI"], dtype=float)
        day_f2 = np.asarray(panel["ret24"], dtype=float)
        oflat_short = np.zeros(oi_f.shape, dtype=bool)
        oflat_long = np.zeros(oi_f.shape, dtype=bool)
        with np.errstate(all="ignore"):
            chg = np.where(
                (oi_f[:-24] > 0) & np.isfinite(oi_f[24:]) & np.isfinite(oi_f[:-24]),
                np.abs(oi_f[24:] - oi_f[:-24]) / oi_f[:-24],
                np.nan,
            )
        flat = np.isfinite(chg) & (chg < 0.02) & np.isfinite(day_f2[24:])
        oflat_short[24:] = flat & (day_f2[24:] > 0)
        oflat_long[24:] = flat & (day_f2[24:] < 0)
    b6_short = None
    if cfg.break_6:
        c_b = np.asarray(panel["C"], dtype=float)
        h_b = np.asarray(panel["H"], dtype=float)
        l_b = np.asarray(panel["L"], dtype=float)
        day_b6 = np.asarray(panel["ret24"], dtype=float)
        lo6 = pd.DataFrame(l_b).rolling(6, min_periods=6).min().shift(1).to_numpy()
        hi6 = pd.DataFrame(h_b).rolling(6, min_periods=6).max().shift(1).to_numpy()
        b6_short = np.isfinite(c_b) & np.isfinite(lo6) & (c_b < lo6) & np.isfinite(day_b6) & (day_b6 > 0)
        b6_long = np.isfinite(c_b) & np.isfinite(hi6) & (c_b > hi6) & np.isfinite(day_b6) & (day_b6 < 0)
    orise_short = None
    if cfg.oi_rise:
        oi_r = np.asarray(panel["OI"], dtype=float)
        day_r2 = np.asarray(panel["ret24"], dtype=float)
        orise_short = np.zeros(oi_r.shape, dtype=bool)
        orise_long = np.zeros(oi_r.shape, dtype=bool)
        now, prev, old = oi_r[24:], oi_r[23:-1], oi_r[:-24]
        hot = (
            np.isfinite(now) & np.isfinite(prev) & np.isfinite(old)
            & (now > 0) & (prev > 0) & (old > 0)
            & np.isfinite(day_r2[24:])
        )
        orise_short[24:] = hot & (now > prev) & (now > old) & (day_r2[24:] > 0)
        orise_long[24:] = hot & (now < prev) & (now < old) & (day_r2[24:] < 0)
    hclose_short = None
    if cfg.high_close:
        c_h2 = np.asarray(panel["C"], dtype=float)
        o_h2 = np.asarray(panel["O"], dtype=float)
        day_hc = np.asarray(panel["ret24"], dtype=float)
        hclose_short = np.zeros(c_h2.shape, dtype=bool)
        hclose_long = np.zeros(c_h2.shape, dtype=bool)
        ok_hc = (
            np.isfinite(c_h2[1:]) & np.isfinite(c_h2[:-1])
            & np.isfinite(o_h2[1:]) & np.isfinite(o_h2[:-1])
            & (c_h2[1:] > 0) & (c_h2[:-1] > 0) & (o_h2[1:] > 0) & (o_h2[:-1] > 0)
            & np.isfinite(day_hc[1:])
        )
        hclose_short[1:] = ok_hc & (c_h2[1:] > c_h2[:-1]) & (o_h2[1:] < o_h2[:-1]) & (day_hc[1:] > 0)
        hclose_long[1:] = ok_hc & (c_h2[1:] < c_h2[:-1]) & (o_h2[1:] > o_h2[:-1]) & (day_hc[1:] < 0)
    uopen_short = None
    if cfg.under_open:
        c_u = np.asarray(panel["C"], dtype=float)
        o_u = np.asarray(panel["O"], dtype=float)
        day_u = np.asarray(panel["ret24"], dtype=float)
        uopen_short = np.zeros(c_u.shape, dtype=bool)
        uopen_long = np.zeros(c_u.shape, dtype=bool)
        ok_u = (
            np.isfinite(c_u[4:]) & np.isfinite(c_u[:-4]) & np.isfinite(o_u[:-4])
            & (c_u[4:] > 0) & (c_u[:-4] > 0) & (o_u[:-4] > 0)
            & np.isfinite(day_u[4:])
        )
        uopen_short[4:] = ok_u & (c_u[4:] > c_u[:-4]) & (c_u[4:] < o_u[:-4]) & (day_u[4:] > 0)
        uopen_long[4:] = ok_u & (c_u[4:] < c_u[:-4]) & (c_u[4:] > o_u[:-4]) & (day_u[4:] < 0)
    qpush_short = None
    if cfg.quiet_push:
        h_qp = np.asarray(panel["H"], dtype=float)
        l_qp = np.asarray(panel["L"], dtype=float)
        c_qp = np.asarray(panel["C"], dtype=float)
        v_qp = np.asarray(panel["V"], dtype=float)
        day_qp = np.asarray(panel["ret24"], dtype=float)
        span_qp = h_qp - l_qp
        with np.errstate(all="ignore"):
            loc_qp = np.where(
                np.isfinite(span_qp) & (span_qp > 0) & np.isfinite(c_qp) & np.isfinite(h_qp) & np.isfinite(l_qp),
                (c_qp - l_qp) / span_qp,
                np.nan,
            )
        qpush_short = np.zeros(c_qp.shape, dtype=bool)
        qpush_long = np.zeros(c_qp.shape, dtype=bool)
        ok_qp = (
            np.isfinite(v_qp[1:]) & np.isfinite(v_qp[:-1])
            & (v_qp[1:] > 0) & (v_qp[:-1] > 0)
            & np.isfinite(loc_qp[1:]) & np.isfinite(day_qp[1:])
            & (v_qp[1:] < v_qp[:-1])
        )
        qpush_short[1:] = ok_qp & (loc_qp[1:] > 0.75) & (day_qp[1:] > 0)
        qpush_long[1:] = ok_qp & (loc_qp[1:] < 0.25) & (day_qp[1:] < 0)
    w4_short = None
    if cfg.wick_4:
        h_w4 = np.asarray(panel["H"], dtype=float)
        l_w4 = np.asarray(panel["L"], dtype=float)
        c_w4 = np.asarray(panel["C"], dtype=float)
        day_w4 = np.asarray(panel["ret24"], dtype=float)
        hi4 = pd.DataFrame(h_w4).rolling(4, min_periods=4).max().to_numpy()
        lo4 = pd.DataFrame(l_w4).rolling(4, min_periods=4).min().to_numpy()
        span4 = hi4 - lo4
        finite4 = np.isfinite(span4) & (span4 > 0) & np.isfinite(c_w4) & np.isfinite(day_w4)
        w4_short = finite4 & np.isfinite(hi4) & ((hi4 - c_w4) > 0.5 * span4) & (day_w4 > 0)
        w4_long = finite4 & np.isfinite(lo4) & ((c_w4 - lo4) > 0.5 * span4) & (day_w4 < 0)
    held_short = None
    if cfg.held_hour:
        h_hd = np.asarray(panel["H"], dtype=float)
        l_hd = np.asarray(panel["L"], dtype=float)
        c_hd = np.asarray(panel["C"], dtype=float)
        day_hd = np.asarray(panel["ret24"], dtype=float)
        held_short = np.zeros(c_hd.shape, dtype=bool)
        held_long = np.zeros(c_hd.shape, dtype=bool)
        ok_hd = np.isfinite(l_hd[1:]) & np.isfinite(h_hd[1:]) & np.isfinite(c_hd[:-1]) & (c_hd[:-1] > 0) & np.isfinite(day_hd[1:])
        held_short[1:] = ok_hd & (l_hd[1:] > c_hd[:-1]) & (day_hd[1:] > 0)
        held_long[1:] = ok_hd & (h_hd[1:] < c_hd[:-1]) & (day_hd[1:] < 0)
    openat_short = None
    if cfg.open_at:
        h_oa = np.asarray(panel["H"], dtype=float)
        l_oa = np.asarray(panel["L"], dtype=float)
        o_oa = np.asarray(panel["O"], dtype=float)
        day_oa = np.asarray(panel["ret24"], dtype=float)
        rng_oa = h_oa - l_oa
        finite_oa = np.isfinite(rng_oa) & (rng_oa > 0) & np.isfinite(day_oa)
        openat_short = finite_oa & np.isfinite(h_oa) & np.isfinite(o_oa) & ~(h_oa > o_oa) & (day_oa > 0)
        openat_long = finite_oa & np.isfinite(l_oa) & np.isfinite(o_oa) & ~(l_oa < o_oa) & (day_oa < 0)
    bwick_short = None
    if cfg.both_wick:
        h_bw = np.asarray(panel["H"], dtype=float)
        l_bw = np.asarray(panel["L"], dtype=float)
        o_bw = np.asarray(panel["O"], dtype=float)
        c_bw = np.asarray(panel["C"], dtype=float)
        day_bw = np.asarray(panel["ret24"], dtype=float)
        body_bw = np.abs(c_bw - o_bw)
        upper_bw = h_bw - np.maximum(o_bw, c_bw)
        lower_bw = np.minimum(o_bw, c_bw) - l_bw
        rng_bw = h_bw - l_bw
        finite_bw = (
            np.isfinite(rng_bw) & (rng_bw > 0) & np.isfinite(body_bw)
            & np.isfinite(upper_bw) & np.isfinite(lower_bw) & np.isfinite(day_bw)
            & (upper_bw > body_bw) & (lower_bw > body_bw)
        )
        bwick_short = finite_bw & (day_bw > 0)
        bwick_long = finite_bw & (day_bw < 0)
    opace_short = None
    if cfg.oi_pace:
        c_op = np.asarray(panel["C"], dtype=float)
        oi_op = np.asarray(panel["OI"], dtype=float)
        day_op = np.asarray(panel["ret24"], dtype=float)
        oi_ret = np.full(c_op.shape, np.nan)
        px_ret = np.full(c_op.shape, np.nan)
        with np.errstate(all="ignore"):
            oi_ret[24:] = np.where((oi_op[:-24] > 0) & (oi_op[24:] > 0), oi_op[24:] / oi_op[:-24] - 1.0, np.nan)
            px_ret[24:] = np.where((c_op[:-24] > 0) & (c_op[24:] > 0), c_op[24:] / c_op[:-24] - 1.0, np.nan)
        finite_op = np.isfinite(oi_ret) & np.isfinite(px_ret) & np.isfinite(day_op)
        opace_short = finite_op & (oi_ret > 0) & (oi_ret > px_ret) & (day_op > 0)
        opace_long = finite_op & (oi_ret < 0) & (oi_ret < px_ret) & (day_op < 0)
    oivol_short = None
    if cfg.oi_vol:
        oi_iv = np.asarray(panel["OI"], dtype=float)
        v_iv = np.asarray(panel["V"], dtype=float)
        day_iv = np.asarray(panel["ret24"], dtype=float)
        oivol_short = np.zeros(oi_iv.shape, dtype=bool)
        oivol_long = np.zeros(oi_iv.shape, dtype=bool)
        ok_iv = (
            np.isfinite(oi_iv[1:]) & np.isfinite(oi_iv[:-1]) & (oi_iv[1:] > 0) & (oi_iv[:-1] > 0)
            & np.isfinite(v_iv[1:]) & np.isfinite(v_iv[:-1]) & (v_iv[1:] > 0) & (v_iv[:-1] > 0)
            & (v_iv[1:] < v_iv[:-1]) & np.isfinite(day_iv[1:])
        )
        oivol_short[1:] = ok_iv & (oi_iv[1:] > oi_iv[:-1]) & (day_iv[1:] > 0)
        oivol_long[1:] = ok_iv & (oi_iv[1:] < oi_iv[:-1]) & (day_iv[1:] < 0)
    book_lead = None
    abs_ac48 = None
    if cfg.abs_ac is not None:
        abs_rets = pd.DataFrame(C).pct_change().abs()
        abs_ac48 = abs_rets.rolling(48, min_periods=24).corr(abs_rets.shift(1)).to_numpy()
    if cfg.book_hour is not None:
        step_lead = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step_lead[1:] = C[1:] / C[:-1] - 1.0
        lead_ok = np.isfinite(step_lead)
        lead_cnt = lead_ok.sum(axis=1)
        lead_sum = np.nansum(np.where(lead_ok, step_lead, 0.0), axis=1)
        book_lead = np.full_like(C, np.nan)
        for j in range(C.shape[1]):
            denom = lead_cnt - lead_ok[:, j].astype(int)
            others = lead_sum - np.where(lead_ok[:, j], step_lead[:, j], 0.0)
            with np.errstate(all="ignore"):
                book_lead[:, j] = np.where(denom >= 4, others / denom, np.nan)
    if cfg.week_mom is not None:
        week_ret = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            week_ret[192:] = C[168:-24] / C[:-192] - 1.0
    catch_low = None
    catch_book = None
    if cfg.catchup_min is not None:
        r_catch = np.asarray(panel["ret24"], dtype=float)
        v_catch = np.asarray(panel["vol24h_usd"], dtype=float)
        v_ok = np.isfinite(v_catch)
        r_ok = np.isfinite(r_catch)
        v_cnt = v_ok.sum(axis=1)
        catch_low = v_ok & (v_cnt[:, None] >= 4)
        rows = np.flatnonzero(v_cnt >= 4)
        if len(rows):
            med = np.nanmedian(np.where(v_ok[rows], v_catch[rows], np.nan), axis=1)
            catch_low[rows] &= v_catch[rows] < med[:, None]
        catch_book = np.full_like(r_catch, np.nan)
        for j in range(n_c):
            cols = [k for k in range(n_c) if k != j]
            of = r_ok[:, cols]
            cnt = of.sum(axis=1)
            rows = np.flatnonzero(cnt >= 4)
            if len(rows) == 0:
                continue
            with np.errstate(all="ignore"):
                mean_o = np.nanmean(np.where(of[rows], r_catch[rows][:, cols], np.nan), axis=1)
            catch_book[rows, j] = mean_o
    coskew = None
    if cfg.coskew_max is not None:
        step = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step[1:] = C[1:] / C[:-1] - 1.0
        finite = np.isfinite(step)
        cnt = finite.sum(axis=1)
        total = np.nansum(np.where(finite, step, 0.0), axis=1)
        book = np.full_like(step, np.nan)
        for j in range(n_c):
            denom = cnt - finite[:, j].astype(int)
            others = total - np.where(finite[:, j], step[:, j], 0.0)
            with np.errstate(all="ignore"):
                book[:, j] = np.where(denom >= 4, others / denom, np.nan)
        coskew = np.full_like(C, np.nan)
        for j in range(n_c):
            rr = pd.Series(step[:, j])
            mm = pd.Series(book[:, j])
            ok = rr.notna() & mm.notna()
            rr = rr.where(ok)
            mm = mm.where(ok)
            roll = lambda s: s.rolling(72, min_periods=48)
            mu_r = roll(rr).mean()
            mu_m = roll(mm).mean()
            e_r2 = roll(rr * rr).mean()
            e_m2 = roll(mm * mm).mean()
            e_rm = roll(rr * mm).mean()
            e_rm2 = roll(rr * mm * mm).mean()
            var_m = e_m2 - mu_m * mu_m
            var_r = e_r2 - mu_r * mu_r
            num = (e_rm2 - 2.0 * mu_m * e_rm + mu_m * mu_m * mu_r) - mu_r * var_m
            den = np.sqrt(var_r) * var_m
            with np.errstate(all="ignore"):
                out = num / den
            out = out.where((var_r > 0.0) & (var_m > 0.0))
            coskew[:, j] = out.to_numpy()
    pos24 = neg24 = None
    if cfg.sign_count is not None:
        step = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step[1:] = C[1:] / C[:-1] - 1.0
        up = np.where(np.isfinite(step), (step > 0.0).astype(float), np.nan)
        dn = np.where(np.isfinite(step), (step < 0.0).astype(float), np.nan)
        pos24 = pd.DataFrame(up).rolling(24, min_periods=18).sum().values
        neg24 = pd.DataFrame(dn).rolling(24, min_periods=18).sum().values
    n_oi_skip = 0
    n_oidrop_skip = 0
    n_spread_skip = 0
    n_hour_skip = 0
    n_weekend_skip = 0
    n_monday_skip = 0
    n_cash_open_skip = 0
    n_macro_skip = 0
    n_futures_skip = 0
    n_tom_skip = 0
    n_hour_echo_skip = 0
    n_eff_skip = 0
    n_agree_skip = 0
    n_skew_skip = 0
    agree_ret = None
    if cfg.agree_bars is not None:
        agree_ret = pd.DataFrame(C).pct_change(cfg.agree_bars).values
    skew24 = None
    if cfg.skew_max is not None:
        step = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            step[1:] = C[1:] / C[:-1] - 1.0
        skew24 = np.column_stack([
            pd.Series(step[:, j]).rolling(24, min_periods=18).skew().to_numpy() for j in range(n_c)
        ])
    n_impact_skip = 0
    impact = impact_med = impact_r = None
    if cfg.impact_mult is not None:
        impact_r = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            impact_r[1:] = C[1:] / C[:-1] - 1.0
            impact = np.abs(impact_r) / np.sqrt(np.where(panel["V"] > 0, panel["V"], np.nan))
        impact_med = pd.DataFrame(impact).rolling(24, min_periods=12).median().shift(1).values
    n_range_skip = 0
    rng_ratio = None
    if cfg.range_expand is not None:
        hi4 = pd.DataFrame(H).rolling(4, min_periods=4).max().values
        lo4 = pd.DataFrame(L).rolling(4, min_periods=4).min().values
        rng4 = hi4 - lo4
        parts = []
        for k in (4, 8, 12, 16, 20):
            shifted = np.full_like(rng4, np.nan)
            shifted[k:] = rng4[:-k]
            parts.append(shifted)
        prior_rng = np.nanmean(np.stack(parts, axis=0), axis=0)
        with np.errstate(all="ignore"):
            rng_ratio = rng4 / prior_rng
    eff = None
    if cfg.path_eff is not None:
        hour_step = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            hour_step[1:] = C[1:] / C[:-1] - 1.0
        traveled = pd.DataFrame(np.abs(hour_step)).rolling(24, min_periods=24).sum().values
        with np.errstate(all="ignore"):
            eff = np.abs(panel["ret24"]) / traveled
    hour_r = None
    if cfg.same_hour is not None:
        hour_r = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            hour_r[1:] = C[1:] / C[:-1] - 1.0
    n_stop_cool = 0
    n_small_skip = 0
    n_jump_skip = 0
    n_semi_skip = 0
    n_vol_skip = 0
    n_extreme_skip = 0
    n_ac_skip = 0
    n_back_skip = 0
    r6 = None
    if cfg.back_loaded is not None:
        r6 = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            r6[6:] = C[6:] / C[:-6] - 1.0
        r24_back = panel["ret24"]
    n_disp_skip = 0
    disp24 = None
    if cfg.min_dispersion is not None:
        with np.errstate(all="ignore"):
            disp24 = np.nanstd(panel["ret24"], axis=1)
        disp_n = np.isfinite(panel["ret24"]).sum(axis=1)
    n_trip_skip = 0
    trip_rng = None
    if cfg.round_trip is not None:
        hi_r = pd.DataFrame(H).rolling(24, min_periods=24).max().values
        lo_r = pd.DataFrame(L).rolling(24, min_periods=24).min().values
        with np.errstate(all="ignore"):
            trip_rng = (hi_r - lo_r) / C
    n_book_skip = 0
    n_clv_skip = 0
    n_streak_skip = 0
    streak_r = None
    if cfg.streak_bars is not None:
        streak_r = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            streak_r[1:] = C[1:] / C[:-1] - 1.0
    book_mean = None
    book_n = None
    if cfg.max_book_resid is not None:
        ret_b = panel["ret24"]
        finite_b = np.isfinite(ret_b)
        book_n = finite_b.sum(axis=1)
        filled_b = np.where(finite_b, ret_b, 0.0)
        with np.errstate(all="ignore"):
            book_mean = (filled_b.sum(axis=1)[:, None] - filled_b) / np.maximum(book_n[:, None] - 1, 1)
    ac48 = None
    if cfg.max_autocorr is not None:
        rets = pd.DataFrame(C).pct_change()
        ac48 = rets.rolling(48, min_periods=24).corr(rets.shift(1)).values
    hi24 = lo24 = None
    if cfg.near_extreme is not None:
        hi24 = pd.DataFrame(H).rolling(24, min_periods=12).max().values
        lo24 = pd.DataFrame(L).rolling(24, min_periods=12).min().values
    vol_med = None
    if cfg.vol_spike is not None:
        vol_med = pd.DataFrame(panel["V"]).rolling(24, min_periods=12).median().shift(1).values
    semi_dn = semi_up = None
    if cfg.semi_ratio is not None:
        bar_ret = np.full_like(C, np.nan)
        with np.errstate(all="ignore"):
            bar_ret[1:] = C[1:] / C[:-1] - 1.0
        neg_sq = np.where(np.isfinite(bar_ret) & (bar_ret < 0.0), bar_ret * bar_ret, 0.0)
        pos_sq = np.where(np.isfinite(bar_ret) & (bar_ret > 0.0), bar_ret * bar_ret, 0.0)
        n_fin = np.isfinite(bar_ret).astype(float)

        def _roll24(a: np.ndarray) -> np.ndarray:
            csum = np.cumsum(a, axis=0)
            out = csum.copy()
            out[24:] = csum[24:] - csum[:-24]
            out[:23] = np.nan
            return out

        semi_dn, semi_up, semi_n = _roll24(neg_sq), _roll24(pos_sq), _roll24(n_fin)
    sp_med = None
    if cfg.spread_shock is not None:
        sp_med = pd.DataFrame(SP_O).rolling(24, min_periods=12).median().shift(1).values
    utc_day = None
    day_eq0 = float(cfg.start_eq)
    day_halted = False

    def quantize(j: int, notional: float, px: float) -> float:
        raw = notional / px
        if frac_ok[j]:
            q = math.floor(raw * 100.0) / 100.0
            return q if q >= 0.01 else 0.0
        q = float(int(round(raw)))
        return q if q >= 1.0 else 0.0

    def close_pos(j: int, i: int, px: float, reason: str, fee_rate: float):
        nonlocal cash, n_stop_cool
        q, p = qty[j], pos[j]
        fe = abs(q) * px * fee_rate
        gross = p * q * (px - entry_px[j])
        cash += gross - fe
        notional = entry_notional[j] if entry_notional[j] > 0 else abs(q) * entry_px[j]
        net = realized_gross[j] + gross - trade_fee[j] - fe + trade_fund[j]
        coin_closed_hist[j].append((i, net / notional if notional > 0 else 0.0))
        trades.append(
            {
                "mkt": tickers[j], "side": "long" if p > 0 else "short",
                "open_i": int(entry_i[j]), "close_i": int(i), "bars": int(i - entry_i[j]),
                "entry": float(entry_px[j]), "exit": float(px), "notional": float(notional),
                "gross": float(realized_gross[j] + gross), "fees": float(trade_fee[j] + fe), "funding": float(trade_fund[j]),
                "net": float(net), "reason": reason,
            }
        )
        pos[j] = 0; qty[j] = 0.0; entry_px[j] = 0.0; peak_ret[j] = 0.0
        trade_fee[j] = 0.0; trade_fund[j] = 0.0; realized_gross[j] = 0.0
        entry_notional[j] = 0.0
        scale_done[j] = False; extended[j] = False; is_hedge[j] = False; stop_pct[j] = cfg.hard_stop_pct
        keep_floor[j] = -1.0; peak_i[j] = 0; prev_sign[j] = 0; sign_flips[j] = 0; scaled_steps[j] = 0
        entry_spread[j] = np.nan; entry_oi[j] = np.nan; entry_range[j] = np.nan
        mae[j] = 0.0; green_run[j] = 0; day_green[j] = False
        path_rets[j].clear()
        if cfg.cool_after_stop is not None and reason == "stop":
            cool_n = cfg.cool_after_stop
            n_stop_cool += 1
        elif cfg.cool_after_win is not None and net > 0:
            cool_n = cfg.cool_after_win
        else:
            cool_n = cfg.cool
        cool_until[j] = i + cool_n

    def scale_half(j: int, i: int, px: float, fee_rate: float):
        nonlocal cash
        close_q = float(math.floor(qty[j] / 2.0))
        if close_q < 1.0:
            scale_done[j] = True
            return
        gross = pos[j] * close_q * (px - entry_px[j])
        fe = close_q * px * fee_rate
        cash += gross - fe
        realized_gross[j] += gross
        trade_fee[j] += fe
        qty[j] -= close_q
        entry_notional[j] = qty[j] * entry_px[j]
        scale_done[j] = True

    def cut_part(j: int, i: int, frac: float, px: float, fee_rate: float):
        nonlocal cash
        raw = qty[j] * frac
        if frac_ok[j]:
            close_q = math.floor(raw * 100.0) / 100.0
            min_q = 0.01
        else:
            close_q = float(math.floor(raw))
            min_q = 1.0
        if close_q < min_q or close_q >= qty[j]:
            return
        gross = pos[j] * close_q * (px - entry_px[j])
        fe = close_q * px * fee_rate
        cash += gross - fe
        realized_gross[j] += gross
        trade_fee[j] += fe
        qty[j] -= close_q
        entry_notional[j] = qty[j] * entry_px[j]

    def mark_eq(i: int) -> float:
        eq = cash
        for j in range(n_c):
            if pos[j] != 0:
                if VALID[i, j] and np.isfinite(BC[i, j]) and np.isfinite(AC[i, j]):
                    mk = float(BC[i, j]) if pos[j] > 0 else float(AC[i, j])
                    last_mk[j] = mk
                else:
                    mk = last_mk[j] if last_mk[j] > 0 else entry_px[j]
                eq += pos[j] * qty[j] * (mk - entry_px[j])
        return eq

    for i in range(i0, i1 + 1):
        # 1. Execute pending closes
        for j in range(n_c):
            if pend_close[j] is not None and pos[j] != 0 and VALID[i, j]:
                if cfg.maker_exit:
                    if pos[j] > 0:
                        lim = float(AO[i, j])
                        filled = np.isfinite(lim) and np.isfinite(H[i, j]) and float(H[i, j]) > lim
                    else:
                        lim = float(BO[i, j])
                        filled = np.isfinite(lim) and np.isfinite(L[i, j]) and float(L[i, j]) < lim
                    if not filled:
                        continue
                    close_pos(j, i, lim, pend_close[j], mkr_fees[j])
                else:
                    px = float(BO[i, j]) if pos[j] > 0 else float(AO[i, j])
                    close_pos(j, i, px, pend_close[j], tkr_fees[j])
            pend_close[j] = None

        # 1b. One-shot scale-out queued at the prior close. Taker at this open. Skipped when a full close already ran.
        for j in range(n_c):
            if pend_scale[j] and pos[j] != 0 and VALID[i, j]:
                px = float(BO[i, j]) if pos[j] > 0 else float(AO[i, j])
                scale_half(j, i, px, tkr_fees[j])
            pend_scale[j] = False

        for j in range(n_c):
            if pend_cut[j] > 0.0 and pos[j] != 0 and VALID[i, j]:
                px = float(BO[i, j]) if pos[j] > 0 else float(AO[i, j])
                cut_part(j, i, pend_cut[j], px, tkr_fees[j])
            pend_cut[j] = 0.0

        # 2. Execute pending opens
        next_pend_open = []
        if pend_open and i < i1:
            slots_avail = max(0, cfg.max_positions - int(np.count_nonzero(pos)))
            if slots_avail > 0:
                cands = []
                for j, sd, sc, retries in pend_open:
                    if pos[j] != 0 or not VALID[i, j]:
                        continue
                    sp_bp = float(SP_O[i, j]) if np.isfinite(SP_O[i, j]) else 999.0
                    if sp_bp > cfg.max_entry_spread_bp:
                        continue
                    if cfg.spread_shock is not None and np.isfinite(sp_med[i, j]) and sp_med[i, j] > 0 and sp_bp > cfg.spread_shock * float(sp_med[i, j]):
                        n_spread_skip += 1
                        continue
                    if cfg.skip_utc_hours and int(dt[i].hour) in cfg.skip_utc_hours:
                        n_hour_skip += 1
                        continue
                    if cfg.skip_weekend and int(dt[i].dayofweek) >= 5:
                        n_weekend_skip += 1
                        continue
                    if cfg.skip_monday and int(dt[i].dayofweek) == 0:
                        n_monday_skip += 1
                        continue
                    if cfg.skip_cash_open and _ny_cash_open(dt[i]):
                        n_cash_open_skip += 1
                        continue
                    if cfg.skip_macro_hour and _ny_macro_hour(dt[i]):
                        n_macro_skip += 1
                        continue
                    if cfg.skip_futures_open and _ny_futures_open(dt[i]):
                        n_futures_skip += 1
                        continue
                    if cfg.skip_tom_short and sd < 0 and _turn_of_month(dt[i]):
                        n_tom_skip += 1
                        continue
                    if cfg.batch100 is not None and _batch100_skip(cfg.batch100, i, j, dt, C):
                        continue
                    cands.append((sc, j, sd, retries))
                cands.sort(key=lambda x: (-x[0], (x[1] + i) % n_c))
                # Walk in score order. A same-side cap skips a name and keeps looking,
                # so a lower-ranked name of the other side can still fill the slot.
                # With the cap unset this accepts the first slots_avail names, as before.
                chosen = []
                n_long = int(np.sum(pos > 0))
                n_short = int(np.sum(pos < 0))
                for sc, j, sd, retries in cands:
                    if len(chosen) >= slots_avail:
                        break
                    if cfg.max_same_side is not None:
                        if sd > 0 and n_long >= cfg.max_same_side:
                            continue
                        if sd < 0 and n_short >= cfg.max_same_side:
                            continue
                    chosen.append((sc, j, sd, retries))
                    if sd > 0:
                        n_long += 1
                    else:
                        n_short += 1
                if chosen:
                    cur_eq = cash + sum(
                        pos[u] * qty[u] * ((float(BO[i, u]) if pos[u] > 0 else float(AO[i, u])) if VALID[i, u] else (last_mk[u] if last_mk[u] > 0 else entry_px[u]) - entry_px[u] + entry_px[u] - entry_px[u])
                        for u in range(n_c) if False
                    )
                    # Clean mark equity at open
                    cur_eq = cash
                    cur_gross = 0.0
                    for u in range(n_c):
                        if pos[u] != 0:
                            mko = (float(BO[i, u]) if pos[u] > 0 else float(AO[i, u])) if VALID[i, u] else (last_mk[u] if last_mk[u] > 0 else entry_px[u])
                            cur_eq += pos[u] * qty[u] * (mko - entry_px[u])
                            cur_gross += abs(qty[u]) * mko
                    budget_rem = max(0.0, cur_eq * cfg.max_gross_lev - cur_gross)
                    slot_base = cur_eq * cfg.max_gross_lev / cfg.max_positions
                    book_mult = 1.0
                    if cfg.book_vol_scale and len(eq_vals) >= 25:
                        hist = np.asarray(eq_vals[-73:], dtype=float)
                        rets = np.diff(hist) / hist[:-1]
                        rets = rets[np.isfinite(rets)]
                        if rets.size >= 24:
                            ann_b = float(np.std(rets, ddof=1) * math.sqrt(24.0 * 365.0))
                            book_mult = float(np.clip(0.65 / max(ann_b, 0.15), 0.55, cfg.book_vol_hi))

                    n_short_book = int(np.sum(pos < 0)) + sum(1 for _, _, sd, _ in chosen if sd < 0)
                    short_mult = (2.0 / n_short_book) if (cfg.short_scale and n_short_book >= 3) else 1.0
                    tgts = []
                    for sc, j, sd, retries in chosen:
                        t_usd = slot_base
                        if cfg.vol_scale and i > 0 and np.isfinite(vol72[i - 1, j]) and vol72[i - 1, j] > 1e-6:
                            ann_v = vol72[i - 1, j] * math.sqrt(24.0 * 365.0)
                            # Equal-risk slot capped [0.55x..1.35x] of slot_base (preserves full deployment on low-vol Metals/Indices!)
                            mult_v = float(np.clip(0.65 / max(ann_v, 0.15), 0.55, 1.35))
                            t_usd = slot_base * mult_v
                        if sd < 0:
                            t_usd *= short_mult
                        if cfg.book_vol_scale:
                            t_usd *= book_mult
                        if cfg.soft_bandit:
                            # Strictly causal past 45d (1080h) closed trades on this coin
                            past = [r for (ci, r) in coin_closed_hist[j] if (i - 1080) <= ci < i]
                            if len(past) >= 2:
                                t_usd *= (0.75 if sum(past) < 0 else 1.25)
                        tgts.append(max(0.0, t_usd))
                    tot_req = sum(tgts)
                    scale = min(1.0, budget_rem / tot_req) if tot_req > 0 else 0.0

                    for (sc, j, sd, retries), tgt in zip(chosen, tgts):
                        notional = tgt * scale
                        if notional < 10.0:
                            continue
                        if entry_is_maker(cfg, sd > 0) and retries > 0:
                            lim_px = float(BO[i, j]) if sd > 0 else float(AO[i, j])
                            filled = (sd > 0 and np.isfinite(L[i, j]) and float(L[i, j]) < lim_px) or (
                                sd < 0 and np.isfinite(H[i, j]) and float(H[i, j]) > lim_px
                            )
                            if not filled:
                                if not cfg.maker_only:
                                    next_pend_open.append((j, sd, sc, 0))
                                continue
                            px = lim_px; frate = mkr_fees[j]; maker_fills += 1
                        else:
                            px = float(AO[i, j]) if sd > 0 else float(BO[i, j])
                            frate = tkr_fees[j]; taker_fills += 1
                        q = quantize(j, notional, px)
                        if q <= 0:
                            hedge_pending.discard(j)
                            continue
                        fe = q * px * frate
                        cash -= fe
                        pos[j] = sd; qty[j] = q; entry_px[j] = px; entry_i[j] = i; peak_ret[j] = 0.0
                        last_mk[j] = px; trade_fee[j] = fe; trade_fund[j] = 0.0
                        realized_gross[j] = 0.0; entry_notional[j] = q * px; scale_done[j] = False; extended[j] = False
                        is_hedge[j] = j in hedge_pending and sd > 0
                        hedge_pending.discard(j)
                        peak_i[j] = i
                        keep_floor[j] = -1.0
                        prev_sign[j] = 0
                        sign_flips[j] = 0
                        scaled_steps[j] = 0
                        entry_spread[j] = float(SP_O[i, j]) if np.isfinite(SP_O[i, j]) else np.nan
                        hi_e, lo_e = float(H[i, j]), float(L[i, j])
                        entry_range[j] = (hi_e - lo_e) / px if (px > 0 and np.isfinite(hi_e) and np.isfinite(lo_e) and hi_e > lo_e) else np.nan
                        entry_oi[j] = float(panel["OI"][i, j]) if cfg.profit_keep == "oi_against" else np.nan
                        mae[j] = 0.0
                        green_run[j] = 0
                        day_green[j] = False
                        path_rets[j].clear()
                        if cfg.vol_stop_k is not None and i > 0 and np.isfinite(vol72[i - 1, j]) and vol72[i - 1, j] > 0:
                            day_vol = float(vol72[i - 1, j] * math.sqrt(24.0))
                            stop_pct[j] = float(np.clip(cfg.vol_stop_k * day_vol, cfg.vol_stop_floor, 0.20))
                        else:
                            stop_pct[j] = cfg.hard_stop_pct
        pend_open = next_pend_open
        hedge_pending.intersection_update(t[0] for t in pend_open)

        # 3. Funding + Hard Stop + Structural Profit-Lock Ratchet (conservatively checked BEFORE updating peak_ret!)
        for j in range(n_c):
            if pos[j] == 0:
                continue
            if VALID[i, j] and np.isfinite(C[i, j]) and FR1H[i, j] != 0.0:
                pay = -pos[j] * qty[j] * float(C[i, j]) * FR1H[i, j]
                trade_fund[j] += pay
                cash += pay

            if VALID[i, j]:
                # Determine current active stop return floor based ONLY on peak_ret achieved BEFORE bar i!
                stop_ret_floor = -float(stop_pct[j])
                stop_reason = "stop"
                if cfg.profit_lock or cfg.profit_keep == "pk_lock":
                    if peak_ret[j] >= cfg.trail_trigger:
                        stop_ret_floor = max(stop_ret_floor, peak_ret[j] - cfg.trail_giveback)
                        stop_reason = "profit_trail"
                    elif peak_ret[j] >= cfg.be_trigger:
                        stop_ret_floor = max(stop_ret_floor, cfg.be_lock)
                        stop_reason = "profit_be"
                if cfg.early_trail and peak_ret[j] >= 0.08:
                    trail_floor = peak_ret[j] - 0.08
                    if trail_floor > stop_ret_floor:
                        stop_ret_floor = trail_floor
                        stop_reason = "early_trail"
                if cfg.half_trail and peak_ret[j] >= 0.10:
                    trail_floor = 0.5 * peak_ret[j]
                    if trail_floor > stop_ret_floor:
                        stop_ret_floor = trail_floor
                        stop_reason = "half_trail"
                if cfg.flat_stop and peak_ret[j] >= 0.06 and stop_ret_floor < 0.0:
                    stop_ret_floor = 0.0
                    stop_reason = "flat_stop"
                if cfg.profit_keep in ("range_trail", "atr3") and i >= 24 and peak_ret[j] > 0:
                    hh = float(np.nanmax(H[i - 24:i, j]))
                    ll = float(np.nanmin(L[i - 24:i, j]))
                    px_ref = float(C[i - 1, j])
                    if np.isfinite(hh) and np.isfinite(ll) and np.isfinite(px_ref) and px_ref > 0 and hh > ll:
                        span = H[i - 24:i, j] - L[i - 24:i, j]
                        atr = float(np.nanmean(span)) / px_ref
                        if cfg.profit_keep == "range_trail":
                            arm = width = (hh - ll) / px_ref
                        else:
                            arm, width = atr, 3.0 * atr
                        if np.isfinite(arm) and arm > 0 and peak_ret[j] >= arm:
                            trail_floor = peak_ret[j] - width
                            if trail_floor > stop_ret_floor:
                                stop_ret_floor = trail_floor
                                stop_reason = "keep"
                if cfg.profit_keep == "entry_bar" and peak_ret[j] > 0 and np.isfinite(entry_range[j]) and entry_range[j] > 0 and peak_ret[j] >= entry_range[j]:
                    trail_floor = peak_ret[j] - float(entry_range[j])
                    if trail_floor > stop_ret_floor:
                        stop_ret_floor = trail_floor
                        stop_reason = "keep"
                if cfg.profit_keep == "half_hard" and peak_ret[j] > 0:
                    trail_floor = -0.5 * float(stop_pct[j])
                    if trail_floor > stop_ret_floor:
                        stop_ret_floor = trail_floor
                        stop_reason = "keep"
                if cfg.profit_keep and keep_floor[j] > stop_ret_floor:
                    stop_ret_floor = float(keep_floor[j])
                    stop_reason = "keep"

                hit_stop = False
                stop_px = np.nan
                if pos[j] > 0:
                    spx = entry_px[j] * (1.0 + stop_ret_floor)
                    if np.isfinite(L[i, j]) and float(L[i, j]) <= spx:
                        hit_stop = True
                        stop_px = min(float(BO[i, j]), spx)
                else:
                    spx = entry_px[j] * (1.0 - stop_ret_floor)
                    if np.isfinite(H[i, j]) and float(H[i, j]) >= spx:
                        hit_stop = True
                        stop_px = max(float(AO[i, j]), spx)

                if hit_stop:
                    close_pos(j, i, float(stop_px), stop_reason, tkr_fees[j])
                    continue

                # Update peak_ret AFTER stop check using conservative bar close (no intrabar cheat!)
                mk_c = float(BC[i, j]) if pos[j] > 0 else float(AC[i, j])
                last_mk[j] = mk_c
                cur_ret = pos[j] * (mk_c / entry_px[j] - 1.0)
                if cur_ret > peak_ret[j]:
                    peak_ret[j] = cur_ret
                    peak_i[j] = i

        if i == i1:
            for j in range(n_c):
                if pos[j] != 0:
                    px = (float(BC[i, j]) if pos[j] > 0 else float(AC[i, j])) if VALID[i, j] else (last_mk[j] if last_mk[j] > 0 else entry_px[j])
                    close_pos(j, i, px, "end", tkr_fees[j])
            eq_ts.append(dt[i]); eq_vals.append(mark_eq(i))
            break

        # 4. Decisions at bar close
        if cfg.day_dd_halt is not None:
            day = dt[i].date()
            if day != utc_day:
                utc_day = day
                day_eq0 = eq_vals[-1] if eq_vals else float(cfg.start_eq)
                day_halted = False
            if mark_eq(i) <= day_eq0 * (1.0 - cfg.day_dd_halt):
                day_halted = True
        for j in range(n_c):
            if pos[j] != 0:
                if cfg.stack_hedge and is_hedge[j] and (int(np.sum(pos < 0)) < 3 or (i - entry_i[j]) >= 24):
                    pend_close[j] = "hedge_off"
                    continue
                if cfg.profit_keep and entry_px[j] > 0 and last_mk[j] > 0:
                    cur = pos[j] * (last_mk[j] / entry_px[j] - 1.0)
                    mode = cfg.profit_keep
                    bank = False
                    if cur > 0 and mode == "day_flip" and ret24 is not None:
                        day = float(ret24[i, j])
                        bank = np.isfinite(day) and day * pos[j] < 0
                    elif cur > 0 and mode == "three_against" and i >= 3:
                        bank = True
                        for k in range(3):
                            c0, c1 = float(C[i - k - 1, j]), float(C[i - k, j])
                            if not (c0 > 0 and np.isfinite(c1)) or (c1 / c0 - 1.0) * pos[j] >= 0:
                                bank = False
                                break
                    elif cur > 0 and mode == "fee_bank":
                        bank = cur >= 40.0 * float(tkr_fees[j])
                    elif mode == "green_day" and (i - entry_i[j]) >= 24 and cur > 0:
                        keep_floor[j] = max(keep_floor[j], 0.0)
                    elif cur > 0 and mode == "stall" and (i - entry_i[j]) >= 48 and i >= 24:
                        c_old = float(C[i - 24, j])
                        if c_old > 0:
                            old = pos[j] * (c_old / entry_px[j] - 1.0)
                            bank = old > 0 and cur < old
                    elif mode == "half_at_cost" and (not scale_done[j]) and cur >= 20.0 * float(tkr_fees[j]) and qty[j] >= 2:
                        pend_scale[j] = True
                    elif mode == "two_step" and i >= 24 and qty[j] >= 2:
                        hh = float(np.nanmax(H[i - 24:i, j]))
                        ll = float(np.nanmin(L[i - 24:i, j]))
                        px_ref = float(C[i - 1, j])
                        if np.isfinite(hh) and np.isfinite(ll) and px_ref > 0 and hh > ll:
                            rng = (hh - ll) / px_ref
                            if scaled_steps[j] == 0 and cur >= 2.0 * rng:
                                pend_cut[j] = max(pend_cut[j], 1.0 / 3.0)
                                scaled_steps[j] = 1
                            elif scaled_steps[j] == 1 and cur >= 4.0 * rng:
                                pend_cut[j] = max(pend_cut[j], 0.5)
                                scaled_steps[j] = 2
                    elif cur > 0 and mode == "adverse_hour" and i >= 26:
                        c0, c1 = float(C[i - 1, j]), float(C[i, j])
                        if c0 > 0 and np.isfinite(c1):
                            hour = c1 / c0 - 1.0
                            hist = []
                            for k in range(1, 25):
                                a0, a1 = float(C[i - k - 1, j]), float(C[i - k, j])
                                if a0 > 0 and np.isfinite(a1):
                                    hist.append(abs(a1 / a0 - 1.0))
                            if len(hist) >= 12 and hour * pos[j] < 0 and abs(hour) > float(np.median(hist)):
                                bank = True
                    elif mode == "lock_12" and peak_ret[j] > 0 and (i - entry_i[j]) >= 12 and i >= 12:
                        c_old = float(C[i - 12, j])
                        if c_old > 0:
                            locked = pos[j] * (c_old / entry_px[j] - 1.0)
                            if locked > 0:
                                keep_floor[j] = max(keep_floor[j], locked)
                    elif cur > 0 and mode == "funding_bank":
                        open_pnl = pos[j] * qty[j] * (last_mk[j] - entry_px[j])
                        paid = -min(float(trade_fund[j]), 0.0)
                        bank = open_pnl > 0 and paid > 0.25 * open_pnl
                    elif cur > 0 and mode == "peak_age" and peak_ret[j] > 0 and peak_i[j] > 0 and (i - peak_i[j]) >= 18 and cur < peak_ret[j]:
                        bank = True
                    elif mode == "book_profit" and (not scale_done[j]) and qty[j] >= 2:
                        open_pnl = pos[j] * qty[j] * (last_mk[j] - entry_px[j])
                        eq_now = mark_eq(i)
                        if eq_now > 0 and open_pnl >= 0.02 * eq_now:
                            pend_scale[j] = True
                    elif mode == "whipsaw":
                        sgn = 1 if cur > 0 else (-1 if cur < 0 else 0)
                        if sgn != 0 and prev_sign[j] != 0 and sgn != prev_sign[j]:
                            sign_flips[j] += 1
                        if sgn != 0:
                            prev_sign[j] = sgn
                        bank = cur > 0 and sign_flips[j] >= 3
                    elif mode == "session_bank" and i > i0 and dt[i].date() != dt[i - 1].date():
                        c_old = float(C[i - 1, j])
                        if c_old > 0:
                            locked = pos[j] * (c_old / entry_px[j] - 1.0)
                            if locked > 0:
                                keep_floor[j] = max(keep_floor[j], locked)
                    elif cur > 0 and mode == "mom6" and i >= 6:
                        c_old = float(C[i - 6, j])
                        if c_old > 0 and (float(C[i, j]) / c_old - 1.0) * pos[j] < 0:
                            bank = True
                    elif cur > 0 and mode == "four_of_six" and i >= 6:
                        against = 0
                        for k in range(6):
                            a0, a1 = float(C[i - k - 1, j]), float(C[i - k, j])
                            if a0 > 0 and np.isfinite(a1) and (a1 / a0 - 1.0) * pos[j] < 0:
                                against += 1
                        bank = against >= 4
                    elif mode == "scratch" and peak_ret[j] > 0 and cur <= 0:
                        bank = True
                    elif mode == "one_r" and cur >= float(stop_pct[j]):
                        bank = True
                    elif mode == "own_vol" and i > entry_i[j]:
                        c_prev = float(C[i - 1, j])
                        if c_prev > 0 and np.isfinite(C[i, j]):
                            path_rets[j].append(float(C[i, j]) / c_prev - 1.0)
                        if cur > 0 and len(path_rets[j]) >= 12:
                            vol = float(np.std(path_rets[j], ddof=1) * np.sqrt(24.0))
                            bank = vol > 0 and peak_ret[j] >= vol and cur <= peak_ret[j] - vol
                    elif cur > 0 and mode == "day_cycle" and (i - entry_i[j]) >= 24 and dt[i].hour == dt[entry_i[j]].hour:
                        bank = True
                    elif cur > 0 and mode == "signal_flip" and ((pos[j] > 0 and bool(S_sig[i, j])) or (pos[j] < 0 and bool(L_sig[i, j]))):
                        bank = True
                    elif cur > 0 and mode == "better_slot":
                        here = float(score_sig[i, j]) if np.isfinite(score_sig[i, j]) else 0.0
                        for u in range(n_c):
                            if pos[u] != 0 or not (bool(L_sig[i, u]) or bool(S_sig[i, u])):
                                continue
                            if np.isfinite(score_sig[i, u]) and float(score_sig[i, u]) > here:
                                bank = True
                                break
                    elif cur > 0 and mode == "weaker_green":
                        greens = []
                        for u in range(n_c):
                            if pos[u] == 0 or entry_px[u] <= 0 or last_mk[u] <= 0:
                                continue
                            cu = pos[u] * (last_mk[u] / entry_px[u] - 1.0)
                            if cu > 0:
                                greens.append((cu, u))
                        bank = len(greens) >= 2 and min(greens)[1] == j
                    elif cur > 0 and mode == "weekend_flat" and dt[i].weekday() == 4 and int(dt[i].hour) == 23:
                        bank = True
                    elif cur > 0 and mode == "spread_worse" and np.isfinite(entry_spread[j]):
                        sp_now = float(SP_O[i, j])
                        bank = np.isfinite(sp_now) and sp_now > entry_spread[j]
                    elif cur > 0 and mode == "oi_against" and np.isfinite(entry_oi[j]) and entry_oi[j] > 0:
                        oi_now = float(panel["OI"][i, j])
                        bank = np.isfinite(oi_now) and ((pos[j] < 0 and oi_now > entry_oi[j]) or (pos[j] > 0 and oi_now < entry_oi[j]))
                    elif mode == "mae_range" and i >= 24:
                        if cur < mae[j]:
                            mae[j] = cur
                        hh = float(np.nanmax(H[i - 24:i, j]))
                        ll = float(np.nanmin(L[i - 24:i, j]))
                        px_ref = float(C[i - 1, j])
                        if cur > 0 and px_ref > 0 and np.isfinite(hh) and np.isfinite(ll) and hh > ll:
                            bank = mae[j] < -((hh - ll) / px_ref)
                    elif mode == "red_after_green_day" and i > i0:
                        if dt[i].date() != dt[i - 1].date():
                            c_old = float(C[i - 1, j])
                            day_green[j] = c_old > 0 and pos[j] * (c_old / entry_px[j] - 1.0) > 0
                        if day_green[j] and cur > 0 and scaled_steps[j] == 0 and float(C[i - 1, j]) > 0:
                            if (float(C[i, j]) / float(C[i - 1, j]) - 1.0) * pos[j] < 0 and qty[j] >= 2:
                                pend_cut[j] = max(pend_cut[j], 0.5)
                                scaled_steps[j] = 1
                    elif mode == "earned_stop" and (not scale_done[j]) and qty[j] >= 2:
                        risk = entry_notional[j] * float(stop_pct[j])
                        open_pnl = pos[j] * qty[j] * (last_mk[j] - entry_px[j])
                        if risk > 0 and open_pnl >= risk:
                            pend_scale[j] = True
                    elif mode == "all_green_day":
                        green_run[j] = green_run[j] + 1 if cur > 0 else 0
                        bank = green_run[j] >= 24
                    elif cur > 0 and mode == "quiet_after" and (i - entry_i[j]) >= 24 and np.isfinite(entry_range[j]) and entry_range[j] > 0:
                        spans = []
                        for k in range(24):
                            px_k = float(C[i - k, j])
                            if px_k > 0 and np.isfinite(H[i - k, j]) and np.isfinite(L[i - k, j]):
                                spans.append((float(H[i - k, j]) - float(L[i - k, j])) / px_k)
                        bank = len(spans) >= 24 and float(np.mean(spans)) < entry_range[j]
                    elif cur > 0 and mode == "mid_hold" and scaled_steps[j] == 0 and (i - entry_i[j]) >= cfg.maxhold // 2 and qty[j] >= 2:
                        pend_cut[j] = max(pend_cut[j], 0.5)
                        scaled_steps[j] = 1
                    elif cur > 0 and mode == "funding_against" and np.isfinite(C[i, j]) and np.isfinite(FR1H[i, j]):
                        pay = -pos[j] * qty[j] * float(C[i, j]) * float(FR1H[i, j])
                        bank = np.isfinite(pay) and pay < 0
                    elif cur > 0 and mode == "book_turn" and i > 0:
                        against = others = 0
                        for u in range(n_c):
                            if u == j:
                                continue
                            a0, a1 = float(C[i - 1, u]), float(C[i, u])
                            if a0 > 0 and np.isfinite(a1):
                                others += 1
                                if (a1 / a0 - 1.0) * pos[j] < 0:
                                    against += 1
                        bank = others >= 4 and against * 2 >= others
                    elif cur > 0 and mode == "failed_push" and i > 0:
                        hh, ll, cc = float(H[i, j]), float(L[i, j]), float(C[i, j])
                        prev_c = float(C[i - 1, j])
                        if np.isfinite(hh) and np.isfinite(ll) and np.isfinite(cc) and hh > ll and prev_c > 0:
                            mid = 0.5 * (hh + ll)
                            bank = (pos[j] > 0 and cc < mid and hh > prev_c) or (pos[j] < 0 and cc > mid and ll < prev_c)
                    if bank:
                        pend_close[j] = "keep"
                        continue
                loser_due = False
                if cfg.loser_exit_bars is not None and entry_px[j] > 0 and (i - entry_i[j]) >= cfg.loser_exit_bars:
                    mark_ret = pos[j] * (last_mk[j] / entry_px[j] - 1.0)
                    loser_due = mark_ret < 0.0
                if loser_due:
                    pend_close[j] = "loser_time"
                elif i - entry_i[j] >= cfg.maxhold + (cfg.extend_winner_bars if (cfg.extend_winner_bars and extended[j]) else 0):
                    if cfg.extend_winner_bars and (not extended[j]) and peak_ret[j] >= cfg.be_trigger:
                        extended[j] = True
                        n_extended += 1
                    else:
                        pend_close[j] = "maxhold"
                elif (not cfg.ignore_genome_exit) and (not is_hedge[j]) and X_sig[i, j]:
                    pend_close[j] = "exit"
                elif (
                    cfg.scale_out_ret is not None
                    and (not scale_done[j])
                    and peak_ret[j] >= cfg.scale_out_ret
                    and qty[j] >= 2.0
                ):
                    pend_scale[j] = True
            elif not day_halted:
                if i >= cool_until[j] and VALID[i, j]:
                    l_on, s_on = bool(L_sig[i, j]), bool(S_sig[i, j])
                    if cfg.skip_trend_vs_stop and l_on != s_on:
                        r168 = float(ret168[i, j])
                        if np.isfinite(r168) and (
                            (l_on and r168 <= -cfg.hard_stop_pct) or (s_on and r168 >= cfg.hard_stop_pct)
                        ):
                            l_on = s_on = False
                    if cfg.skip_short_bounce is not None and s_on and not l_on:
                        row = ret24[i]
                        ew = float(np.nanmean(row)) if np.isfinite(row).any() else np.nan
                        if np.isfinite(ew) and ew > cfg.skip_short_bounce:
                            s_on = False
                    if cfg.fade_relative and l_on != s_on:
                        row = ret24[i]
                        med = float(np.nanmedian(row)) if np.isfinite(row).any() else np.nan
                        rj = float(row[j])
                        if (not np.isfinite(med)) or (not np.isfinite(rj)) or (l_on and rj >= med) or (s_on and rj <= med):
                            l_on = s_on = False
                    if l_on != s_on:
                        if cfg.min_vol24h_usd is not None:
                            traded = float(vol24h[i, j])
                            if (not np.isfinite(traded)) or traded < cfg.min_vol24h_usd:
                                l_on = s_on = False
                    if l_on != s_on and cfg.max_bar_jump is not None and i > 0:
                        prev = float(C[i - 1, j])
                        now = float(C[i, j])
                        if prev > 0 and np.isfinite(now) and abs(now / prev - 1.0) > cfg.max_bar_jump:
                            l_on = s_on = False
                            n_jump_skip += 1
                    if l_on != s_on and cfg.round_trip is not None:
                        span = float(trip_rng[i, j])
                        day_net = float(panel["ret24"][i, j])
                        if np.isfinite(span) and np.isfinite(day_net) and span >= cfg.round_trip and abs(day_net) < 0.5 * span:
                            l_on = s_on = False
                            n_trip_skip += 1
                    if l_on != s_on and cfg.max_book_resid is not None:
                        rj = float(panel["ret24"][i, j])
                        peer = float(book_mean[i, j])
                        if (
                            np.isfinite(rj) and np.isfinite(peer) and int(book_n[i]) >= 4
                            and np.sign(rj) == np.sign(peer) and abs(rj - peer) < cfg.max_book_resid
                        ):
                            l_on = s_on = False
                            n_book_skip += 1
                    if l_on != s_on and cfg.close_loc is not None:
                        hi_b = float(H[i, j])
                        lo_b = float(L[i, j])
                        cl_b = float(C[i, j])
                        if np.isfinite(hi_b) and np.isfinite(lo_b) and np.isfinite(cl_b) and hi_b > lo_b:
                            loc = (cl_b - lo_b) / (hi_b - lo_b)
                            if (s_on and loc > 1.0 - cfg.close_loc) or (l_on and loc < cfg.close_loc):
                                l_on = s_on = False
                                n_clv_skip += 1
                    if l_on != s_on and cfg.impact_mult is not None and i > 0:
                        hit = float(impact[i, j])
                        base_imp = float(impact_med[i, j])
                        move = float(impact_r[i, j])
                        if (
                            np.isfinite(hit) and np.isfinite(base_imp) and base_imp > 0.0 and np.isfinite(move)
                            and hit > cfg.impact_mult * base_imp
                            and ((s_on and move > 0.0) or (l_on and move < 0.0))
                        ):
                            l_on = s_on = False
                            n_impact_skip += 1
                    if l_on != s_on and cfg.range_expand is not None:
                        ratio = float(rng_ratio[i, j])
                        if np.isfinite(ratio) and ratio > cfg.range_expand:
                            l_on = s_on = False
                            n_range_skip += 1
                    if l_on != s_on and cfg.skew_max is not None:
                        g = float(skew24[i, j])
                        if np.isfinite(g) and ((l_on and g > cfg.skew_max) or (s_on and g < -cfg.skew_max)):
                            l_on = s_on = False
                            n_skew_skip += 1
                    if l_on != s_on and cfg.agree_bars is not None:
                        day = float(panel["ret24"][i, j])
                        longer = float(agree_ret[i, j])
                        if np.isfinite(day) and np.isfinite(longer) and day != 0.0 and longer != 0.0 and np.sign(day) == np.sign(longer):
                            l_on = s_on = False
                            n_agree_skip += 1
                    if l_on != s_on and cfg.path_eff is not None:
                        er = float(eff[i, j])
                        if np.isfinite(er) and er > cfg.path_eff:
                            l_on = s_on = False
                            n_eff_skip += 1
                    if l_on != s_on and cfg.same_hour is not None and i >= 24:
                        echo = float(hour_r[i - 24, j])
                        if np.isfinite(echo) and ((s_on and echo > cfg.same_hour) or (l_on and echo < -cfg.same_hour)):
                            l_on = s_on = False
                            n_hour_echo_skip += 1
                    if l_on != s_on and cfg.streak_bars is not None:
                        run = True
                        for k in range(cfg.streak_bars):
                            if i - k < 0:
                                run = False
                                break
                            rk = float(streak_r[i - k, j])
                            if (not np.isfinite(rk)) or (s_on and rk <= 0.0) or (l_on and rk >= 0.0):
                                run = False
                                break
                        if run:
                            l_on = s_on = False
                            n_streak_skip += 1
                    if l_on != s_on and cfg.min_dispersion is not None:
                        spread = float(disp24[i])
                        if np.isfinite(spread) and int(disp_n[i]) >= 4 and spread < cfg.min_dispersion:
                            l_on = s_on = False
                            n_disp_skip += 1
                    if l_on != s_on and cfg.back_loaded is not None:
                        recent = float(r6[i, j])
                        day = float(r24_back[i, j])
                        if np.isfinite(recent) and np.isfinite(day) and day != 0.0:
                            late = (s_on and day > 0.0 and recent > cfg.back_loaded * day) or (
                                l_on and day < 0.0 and recent < cfg.back_loaded * day
                            )
                            if late:
                                l_on = s_on = False
                                n_back_skip += 1
                    if l_on != s_on and cfg.max_autocorr is not None:
                        a = float(ac48[i, j])
                        if np.isfinite(a) and a > cfg.max_autocorr:
                            l_on = s_on = False
                            n_ac_skip += 1
                    if l_on != s_on and cfg.near_extreme is not None:
                        close = float(C[i, j])
                        if l_on and close > 0:
                            low = float(lo24[i, j])
                            if np.isfinite(low) and low > 0 and (close - low) / close < cfg.near_extreme:
                                l_on = s_on = False
                                n_extreme_skip += 1
                        elif s_on:
                            high = float(hi24[i, j])
                            if np.isfinite(high) and high > 0 and close > 0 and (high - close) / high < cfg.near_extreme:
                                l_on = s_on = False
                                n_extreme_skip += 1
                    if l_on != s_on and cfg.vol_spike is not None:
                        traded = float(panel["V"][i, j])
                        base = float(vol_med[i, j])
                        if np.isfinite(traded) and np.isfinite(base) and base > 0 and traded > cfg.vol_spike * base:
                            l_on = s_on = False
                            n_vol_skip += 1
                    if l_on != s_on and cfg.semi_ratio is not None and np.isfinite(semi_n[i, j]) and semi_n[i, j] >= 12:
                        down = float(semi_dn[i, j])
                        up = float(semi_up[i, j])
                        one_sided = (l_on and down > cfg.semi_ratio * up) or (s_on and up > cfg.semi_ratio * down)
                        if one_sided:
                            l_on = s_on = False
                            n_semi_skip += 1
                    if l_on != s_on and cfg.min_abs_ret24 is not None:
                        rj = float(ret24[i, j])
                        if (not np.isfinite(rj)) or abs(rj) < cfg.min_abs_ret24:
                            l_on = s_on = False
                            n_small_skip += 1
                    if l_on != s_on and cfg.oi_build_min is not None:
                        rj = float(ret24[i, j])
                        doj = float(oi_chg24[i, j])
                        building = np.isfinite(rj) and np.isfinite(doj) and doj >= cfg.oi_build_min and (
                            (l_on and rj < 0.0) or (s_on and rj > 0.0)
                        )
                        if building:
                            l_on = s_on = False
                            n_oi_skip += 1
                    if l_on != s_on and cfg.oi_drop_min is not None:
                        rj = float(ret24[i, j])
                        doj = float(oi_chg24[i, j])
                        dropping = np.isfinite(rj) and np.isfinite(doj) and doj <= -cfg.oi_drop_min and (
                            (l_on and rj < 0.0) or (s_on and rj > 0.0)
                        )
                        if dropping:
                            l_on = s_on = False
                            n_oidrop_skip += 1
                    if l_on != s_on and cfg.adverse_funding_bp is not None and i > 0:
                        fr = float(fr24[i - 1, j])
                        hurdle = cfg.adverse_funding_bp * 1e-4
                        if np.isfinite(fr) and ((l_on and fr > hurdle) or (s_on and fr < -hurdle)):
                            l_on = s_on = False
                            n_funding_skip += 1
                    if l_on != s_on and cfg.carry_unwind_bp is not None and i >= 25:
                        now_fr = float(fr24[i - 1, j])
                        prev_fr = float(fr24[i - 25, j])
                        if np.isfinite(now_fr) and np.isfinite(prev_fr):
                            moved = now_fr - prev_fr
                            hurdle = cfg.carry_unwind_bp * 1e-4
                            if (l_on and moved > hurdle) or (s_on and moved < -hurdle):
                                l_on = s_on = False
                                n_carry_skip += 1
                    if l_on != s_on and cfg.carry_slope_bp is not None and i >= 168:
                        now_fr = float(fr24[i - 1, j])
                        week_fr = float(fr168[i - 1, j])
                        if np.isfinite(now_fr) and np.isfinite(week_fr):
                            slope = now_fr - (week_fr - now_fr) / 6.0
                            hurdle = cfg.carry_slope_bp * 1e-4
                            if (l_on and slope > hurdle) or (s_on and slope < -hurdle):
                                l_on = s_on = False
                                n_slope_skip += 1
                    if l_on != s_on and cfg.sign_count is not None:
                        n_up = float(pos24[i, j])
                        n_dn = float(neg24[i, j])
                        consistent = (s_on and np.isfinite(n_up) and n_up >= cfg.sign_count) or (
                            l_on and np.isfinite(n_dn) and n_dn >= cfg.sign_count
                        )
                        if consistent:
                            l_on = s_on = False
                            n_sign_skip += 1
                    if l_on != s_on and cfg.early_volume is not None and i >= 24:
                        c0 = float(C[i - 24, j])
                        c1 = float(C[i - 12, j])
                        if c0 > 0.0 and np.isfinite(c1) and c1 > 0.0:
                            half = c1 / c0 - 1.0
                            v1 = float(np.nansum(panel["V"][i - 23:i - 11, j]))
                            v2 = float(np.nansum(panel["V"][i - 11:i + 1, j]))
                            tot = v1 + v2
                            early = tot > 0.0 and v1 / tot >= cfg.early_volume and (
                                (s_on and half > 0.0) or (l_on and half < 0.0)
                            )
                        if early:
                            l_on = s_on = False
                            n_early_vol_skip += 1
                    if l_on != s_on and cfg.coskew_max is not None:
                        ck = float(coskew[i, j])
                        bad = np.isfinite(ck) and (
                            (l_on and ck > cfg.coskew_max) or (s_on and ck < -cfg.coskew_max)
                        )
                        if bad:
                            l_on = s_on = False
                            n_coskew_skip += 1
                    if l_on != s_on and cfg.spread_widen is not None:
                        sp_o = float(SP_O[i, j])
                        mid = float(C[i, j])
                        bid = float(BC[i, j])
                        ask = float(AC[i, j])
                        if (
                            np.isfinite(sp_o) and sp_o > 1.0 and mid > 0.0
                            and np.isfinite(bid) and np.isfinite(ask)
                            and (ask - bid) / mid * 1e4 > cfg.spread_widen * sp_o
                        ):
                            l_on = s_on = False
                            n_widen_skip += 1
                    if l_on != s_on and cfg.catchup_min is not None:
                        rj = float(panel["ret24"][i, j])
                        bj = float(catch_book[i, j])
                        slow = bool(catch_low[i, j]) and np.isfinite(rj) and np.isfinite(bj) and (
                            (s_on and bj > cfg.catchup_min and rj < bj)
                            or (l_on and bj < -cfg.catchup_min and rj > bj)
                        )
                        if slow:
                            l_on = s_on = False
                            n_catch_skip += 1
                    if l_on != s_on and cfg.week_mom is not None and i >= 192:
                        w = float(week_ret[i, j])
                        if np.isfinite(w) and ((s_on and w > cfg.week_mom) or (l_on and w < -cfg.week_mom)):
                            l_on = s_on = False
                            n_week_skip += 1
                    if l_on != s_on and cfg.book_hour is not None:
                        lead = float(book_lead[i, j])
                        if np.isfinite(lead) and ((s_on and lead > cfg.book_hour) or (l_on and lead < -cfg.book_hour)):
                            l_on = s_on = False
                            n_lead_skip += 1
                    if l_on != s_on and cfg.abs_ac is not None:
                        cl = float(abs_ac48[i, j])
                        if np.isfinite(cl) and cl > cfg.abs_ac:
                            l_on = s_on = False
                            n_cluster_skip += 1
                    if l_on != s_on and cfg.absorb_oi is not None:
                        if bool(absorb_quiet[i, j]) and bool(absorb_flow[i, j]):
                            l_on = s_on = False
                            n_absorb_skip += 1
                    if l_on != s_on and cfg.lead_6h is not None and i >= 6:
                        gap = float(lead6[i, j])
                        if np.isfinite(gap) and ((s_on and gap > cfg.lead_6h) or (l_on and gap < -cfg.lead_6h)):
                            l_on = s_on = False
                            n_lead6_skip += 1
                    if l_on != s_on and cfg.dow_bar and i >= 1:
                        if (s_on and bool(dow_up[i, j])) or (l_on and bool(dow_dn[i, j])):
                            l_on = s_on = False
                            n_dow_skip += 1
                    if l_on != s_on and cfg.hour_break and i >= 1:
                        if (s_on and bool(brk_up[i, j])) or (l_on and bool(brk_dn[i, j])):
                            l_on = s_on = False
                            n_brk_skip += 1
                    if l_on != s_on and cfg.xspread is not None:
                        if bool(xs_wide[i, j]):
                            l_on = s_on = False
                            n_xs_skip += 1
                    if l_on != s_on and cfg.season_spread is not None and i >= 24:
                        if bool(season_wide[i, j]):
                            l_on = s_on = False
                            n_season_skip += 1
                    if l_on != s_on and cfg.season_volume is not None and i >= 24:
                        if (s_on and bool(svol_up[i, j])) or (l_on and bool(svol_dn[i, j])):
                            l_on = s_on = False
                            n_svol_skip += 1
                    if l_on != s_on and cfg.oi_run and i >= 3:
                        if (s_on and bool(oirun_up[i, j])) or (l_on and bool(oirun_dn[i, j])):
                            l_on = s_on = False
                            n_oirun_skip += 1
                    if l_on != s_on and cfg.oi_half and i >= 24:
                        if (s_on and bool(oihalf_s[i, j])) or (l_on and bool(oihalf_l[i, j])):
                            l_on = s_on = False
                            n_oihalf_skip += 1
                    if l_on != s_on and cfg.vol_lead is not None and i >= 24:
                        lead_vl = float(vol_lead_c[i, j])
                        day_vl = float(panel["ret24"][i, j])
                        if np.isfinite(lead_vl) and np.isfinite(day_vl) and (
                            (s_on and lead_vl > cfg.vol_lead and day_vl > 0.0)
                            or (l_on and lead_vl < -cfg.vol_lead and day_vl < 0.0)
                        ):
                            l_on = s_on = False
                            n_vollead_skip += 1
                    if l_on != s_on and cfg.vol_level is not None and bool(vol_level_hi[i, j]):
                        l_on = s_on = False
                        n_vollevel_skip += 1
                    if l_on != s_on and cfg.vol_common is not None:
                        cv = float(vol_common_c[i, j])
                        if np.isfinite(cv) and cv > cfg.vol_common:
                            l_on = s_on = False
                            n_volcommon_skip += 1
                    if l_on != s_on and cfg.flow_corr is not None:
                        fc = float(flow_corr_c[i, j])
                        day_f = float(panel["ret24"][i, j])
                        if np.isfinite(fc) and np.isfinite(day_f) and (
                            (s_on and fc > cfg.flow_corr and day_f > 0.0)
                            or (l_on and fc < -cfg.flow_corr and day_f < 0.0)
                        ):
                            l_on = s_on = False
                            n_flow_skip += 1
                    if l_on != s_on and cfg.dip_add is not None and (
                        (s_on and bool(dip_short[i, j])) or (l_on and bool(dip_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_dip_skip += 1
                    if l_on != s_on and cfg.range_span is not None and (
                        (s_on and bool(span_short[i, j])) or (l_on and bool(span_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_span_skip += 1
                    if l_on != s_on and cfg.book_match is not None and (
                        (s_on and bool(match_short[i, j])) or (l_on and bool(match_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_match_skip += 1
                    if l_on != s_on and cfg.thin_oi is not None and (
                        (s_on and bool(thin_short[i, j])) or (l_on and bool(thin_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_thin_skip += 1
                    if l_on != s_on and cfg.oi_against and (
                        (s_on and bool(against_short[i, j])) or (l_on and bool(against_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_against_skip += 1
                    if l_on != s_on and cfg.down_beta is not None and (
                        (s_on and bool(down_short[i, j])) or (l_on and bool(down_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_down_skip += 1
                    if l_on != s_on and cfg.vol_hhi is not None and (
                        (s_on and bool(hhi_short[i, j])) or (l_on and bool(hhi_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_hhi_skip += 1
                    if l_on != s_on and cfg.repeat_high is not None and (
                        (s_on and bool(rep_short[i, j])) or (l_on and bool(rep_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_repeat_skip += 1
                    if l_on != s_on and cfg.oi_corr is not None and (
                        (s_on and bool(oic_short[i, j])) or (l_on and bool(oic_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_oicorr_skip += 1
                    if l_on != s_on and cfg.book_clock is not None and (
                        (s_on and bool(clk_short[i, j])) or (l_on and bool(clk_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_clock_skip += 1
                    if l_on != s_on and cfg.vol_peak is not None and (
                        (s_on and bool(peak_short[i, j])) or (l_on and bool(peak_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_peak_skip += 1
                    if l_on != s_on and cfg.oi_peak is not None and (
                        (s_on and bool(oipeak_short[i, j])) or (l_on and bool(oipeak_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_oipeak_skip += 1
                    if l_on != s_on and cfg.quiet_extreme and (
                        (s_on and bool(qext_short[i, j])) or (l_on and bool(qext_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_qext_skip += 1
                    if l_on != s_on and cfg.wide_extreme and (
                        (s_on and bool(wext_short[i, j])) or (l_on and bool(wext_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_wext_skip += 1
                    if l_on != s_on and cfg.late_range is not None and (
                        (s_on and bool(late_short[i, j])) or (l_on and bool(late_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_late_skip += 1
                    if l_on != s_on and cfg.hour_count is not None and (
                        (s_on and bool(hcnt_short[i, j])) or (l_on and bool(hcnt_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_hcnt_skip += 1
                    if l_on != s_on and cfg.slow_half is not None and (
                        (s_on and bool(slow_short[i, j])) or (l_on and bool(slow_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_slow_skip += 1
                    if l_on != s_on and cfg.oi_flip is not None and (
                        (s_on and bool(flip_short[i, j])) or (l_on and bool(flip_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_flip_skip += 1
                    if l_on != s_on and cfg.prior_flip and (
                        (s_on and bool(pday_short[i, j])) or (l_on and bool(pday_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_pday_skip += 1
                    if l_on != s_on and cfg.oi_peak_sign and (
                        (s_on and bool(psign_short[i, j])) or (l_on and bool(psign_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_psign_skip += 1
                    if l_on != s_on and cfg.book_share and (
                        (s_on and bool(bshare_short[i, j])) or (l_on and bool(bshare_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_bshare_skip += 1
                    if l_on != s_on and cfg.extreme_gap is not None and (
                        (s_on and bool(gap_short[i, j])) or (l_on and bool(gap_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_gap_skip += 1
                    if l_on != s_on and cfg.oi_now and (
                        (s_on and bool(now_short[i, j])) or (l_on and bool(now_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_now_skip += 1
                    if l_on != s_on and cfg.vol_rank is not None and (
                        (s_on and bool(vrank_short[i, j])) or (l_on and bool(vrank_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_vrank_skip += 1
                    if l_on != s_on and cfg.half_back and (
                        (s_on and bool(back_short[i, j])) or (l_on and bool(back_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_half_skip += 1
                    if l_on != s_on and cfg.quiet_range and (
                        (s_on and bool(qrange_short[i, j])) or (l_on and bool(qrange_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_qrange_skip += 1
                    if l_on != s_on and cfg.other_move is not None and (
                        (s_on and bool(other_short[i, j])) or (l_on and bool(other_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_other_skip += 1
                    if l_on != s_on and cfg.us_morning and (
                        (s_on and bool(morning_short[i, j])) or (l_on and bool(morning_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_morning_skip += 1
                    if l_on != s_on and cfg.oi_dip and (
                        (s_on and bool(odip_short[i, j])) or (l_on and bool(odip_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_odip_skip += 1
                    if l_on != s_on and cfg.oi_lead and (
                        (s_on and bool(olead_short[i, j])) or (l_on and bool(olead_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_olead_skip += 1
                    if l_on != s_on and cfg.reject_wick and (
                        (s_on and bool(wick_short[i, j])) or (l_on and bool(wick_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_wick_skip += 1
                    if l_on != s_on and cfg.quiet_hour and (
                        (s_on and bool(qhour_short[i, j])) or (l_on and bool(qhour_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_qhour_skip += 1
                    if l_on != s_on and cfg.vol_slow and (
                        (s_on and bool(vslow_short[i, j])) or (l_on and bool(vslow_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_vslow_skip += 1
                    if l_on != s_on and cfg.oi_give and (
                        (s_on and bool(ogive_short[i, j])) or (l_on and bool(ogive_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_ogive_skip += 1
                    if l_on != s_on and cfg.book_dip and (
                        (s_on and bool(bdip_short[i, j])) or (l_on and bool(bdip_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_bdip_skip += 1
                    if l_on != s_on and cfg.shrink_range and (
                        (s_on and bool(shrink_short[i, j])) or (l_on and bool(shrink_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_shrink_skip += 1
                    if l_on != s_on and cfg.week_flip and (
                        (s_on and bool(weekf_short[i, j])) or (l_on and bool(weekf_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_weekf_skip += 1
                    if l_on != s_on and cfg.candle_flip and (
                        (s_on and bool(candle_short[i, j])) or (l_on and bool(candle_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_candle_skip += 1
                    if l_on != s_on and cfg.yday_quiet and (
                        (s_on and bool(yquiet_short[i, j])) or (l_on and bool(yquiet_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_yquiet_skip += 1
                    if l_on != s_on and cfg.half_wick and (
                        (s_on and bool(hwick_short[i, j])) or (l_on and bool(hwick_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_hwick_skip += 1
                    if l_on != s_on and cfg.narrow_12 and (
                        (s_on and bool(n12_short[i, j])) or (l_on and bool(n12_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_n12_skip += 1
                    if l_on != s_on and cfg.oi_hour and (
                        (s_on and bool(oihr_short[i, j])) or (l_on and bool(oihr_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_oihr_skip += 1
                    if l_on != s_on and cfg.wide_book and (
                        (s_on and bool(wsp_short[i, j])) or (l_on and bool(wsp_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_wsp_skip += 1
                    if l_on != s_on and cfg.oi_quiet and (
                        (s_on and bool(oiq_short[i, j])) or (l_on and bool(oiq_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_oiq_skip += 1
                    if l_on != s_on and cfg.quiet_6 and (
                        (s_on and bool(q6_short[i, j])) or (l_on and bool(q6_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_q6_skip += 1
                    if l_on != s_on and cfg.path_4 and (
                        (s_on and bool(p4_short[i, j])) or (l_on and bool(p4_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_p4_skip += 1
                    if l_on != s_on and cfg.oi_flat and (
                        (s_on and bool(oflat_short[i, j])) or (l_on and bool(oflat_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_oflat_skip += 1
                    if l_on != s_on and cfg.break_6 and (
                        (s_on and bool(b6_short[i, j])) or (l_on and bool(b6_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_b6_skip += 1
                    if l_on != s_on and cfg.oi_rise and (
                        (s_on and bool(orise_short[i, j])) or (l_on and bool(orise_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_orise_skip += 1
                    if l_on != s_on and cfg.high_close and (
                        (s_on and bool(hclose_short[i, j])) or (l_on and bool(hclose_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_hclose_skip += 1
                    if l_on != s_on and cfg.under_open and (
                        (s_on and bool(uopen_short[i, j])) or (l_on and bool(uopen_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_uopen_skip += 1
                    if l_on != s_on and cfg.quiet_push and (
                        (s_on and bool(qpush_short[i, j])) or (l_on and bool(qpush_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_qpush_skip += 1
                    if l_on != s_on and cfg.wick_4 and (
                        (s_on and bool(w4_short[i, j])) or (l_on and bool(w4_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_w4_skip += 1
                    if l_on != s_on and cfg.held_hour and (
                        (s_on and bool(held_short[i, j])) or (l_on and bool(held_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_held_skip += 1
                    if l_on != s_on and cfg.open_at and (
                        (s_on and bool(openat_short[i, j])) or (l_on and bool(openat_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_openat_skip += 1
                    if l_on != s_on and cfg.both_wick and (
                        (s_on and bool(bwick_short[i, j])) or (l_on and bool(bwick_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_bwick_skip += 1
                    if l_on != s_on and cfg.oi_pace and (
                        (s_on and bool(opace_short[i, j])) or (l_on and bool(opace_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_opace_skip += 1
                    if l_on != s_on and cfg.oi_vol and (
                        (s_on and bool(oivol_short[i, j])) or (l_on and bool(oivol_long[i, j]))
                    ):
                        l_on = s_on = False
                        n_oivol_skip += 1
                    if l_on != s_on:
                        sc = float(score_sig[i, j]) if np.isfinite(score_sig[i, j]) else 0.0
                        pend_open.append((j, 1 if l_on else -1, sc, 1 if entry_is_maker(cfg, l_on) else 0))
            if cfg.stack_hedge and int(np.sum(pos < 0)) >= 3 and not bool(np.any(is_hedge)) and not hedge_pending:
                held = {int(u) for u in np.flatnonzero(pos != 0)}
                queued = {t[0] for t in pend_open}
                best_j = None
                best_r = 0.0
                for hj in range(n_c):
                    if hj in held or hj in queued or not VALID[i, hj]:
                        continue
                    rj = float(panel["ret24"][i, hj])
                    if np.isfinite(rj) and rj > best_r:
                        best_r = rj
                        best_j = hj
                if best_j is not None:
                    pend_open.append((best_j, 1, -1.0, 0))
                    hedge_pending.add(best_j)
            if cfg.short_scale:
                shorts = [u for u in range(n_c) if pos[u] < 0 and pend_close[u] is None]
                if len(shorts) >= 3:
                    slot = mark_eq(i) * cfg.max_gross_lev / cfg.max_positions
                    target = slot * 2.0 / len(shorts)
                    for u in shorts:
                        mko = last_mk[u] if last_mk[u] > 0 else entry_px[u]
                        current = abs(qty[u]) * mko
                        if current > target * 1.10 and qty[u] > 0:
                            frac = (current - target) / current
                            if frac > 0.05:
                                pend_cut[u] = frac

        eq_ts.append(dt[i]); eq_vals.append(mark_eq(i))

    eq = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_ts))
    tr_df = pd.DataFrame(trades)
    reasons = tr_df["reason"].value_counts().to_dict() if len(tr_df) else {}
    return tr_df, eq, {
        "trades": len(tr_df), "maker_fills": maker_fills, "taker_fills": taker_fills,
        "reasons": reasons, "extensions": n_extended, "funding_skips": n_funding_skip, "carry_skips": n_carry_skip,
        "sign_skips": n_sign_skip, "early_vol_skips": n_early_vol_skip, "slope_skips": n_slope_skip,
        "coskew_skips": n_coskew_skip, "widen_skips": n_widen_skip, "catch_skips": n_catch_skip,
        "week_skips": n_week_skip, "lead_skips": n_lead_skip, "cluster_skips": n_cluster_skip,
        "absorb_skips": n_absorb_skip, "lead6_skips": n_lead6_skip, "dow_skips": n_dow_skip, "brk_skips": n_brk_skip, "xs_skips": n_xs_skip, "season_skips": n_season_skip, "svol_skips": n_svol_skip, "oirun_skips": n_oirun_skip, "oihalf_skips": n_oihalf_skip, "vollead_skips": n_vollead_skip, "vollevel_skips": n_vollevel_skip, "volcommon_skips": n_volcommon_skip, "flow_skips": n_flow_skip, "dip_skips": n_dip_skip, "span_skips": n_span_skip, "match_skips": n_match_skip, "thin_skips": n_thin_skip, "against_skips": n_against_skip, "down_skips": n_down_skip, "hhi_skips": n_hhi_skip, "repeat_skips": n_repeat_skip, "oicorr_skips": n_oicorr_skip, "clock_skips": n_clock_skip, "peak_skips": n_peak_skip, "oipeak_skips": n_oipeak_skip, "qext_skips": n_qext_skip, "wext_skips": n_wext_skip, "late_skips": n_late_skip, "hcnt_skips": n_hcnt_skip, "slow_skips": n_slow_skip, "flip_skips": n_flip_skip, "pday_skips": n_pday_skip, "psign_skips": n_psign_skip, "bshare_skips": n_bshare_skip, "gap_skips": n_gap_skip, "now_skips": n_now_skip, "vrank_skips": n_vrank_skip, "half_skips": n_half_skip, "qrange_skips": n_qrange_skip, "other_skips": n_other_skip, "morning_skips": n_morning_skip, "odip_skips": n_odip_skip, "olead_skips": n_olead_skip, "wick_skips": n_wick_skip, "qhour_skips": n_qhour_skip, "vslow_skips": n_vslow_skip, "ogive_skips": n_ogive_skip, "bdip_skips": n_bdip_skip, "shrink_skips": n_shrink_skip, "weekf_skips": n_weekf_skip, "candle_skips": n_candle_skip, "yquiet_skips": n_yquiet_skip, "hwick_skips": n_hwick_skip, "n12_skips": n_n12_skip, "oihr_skips": n_oihr_skip, "wsp_skips": n_wsp_skip, "oiq_skips": n_oiq_skip, "q6_skips": n_q6_skip, "p4_skips": n_p4_skip, "oflat_skips": n_oflat_skip, "b6_skips": n_b6_skip, "orise_skips": n_orise_skip, "hclose_skips": n_hclose_skip, "uopen_skips": n_uopen_skip, "qpush_skips": n_qpush_skip, "w4_skips": n_w4_skip, "held_skips": n_held_skip, "openat_skips": n_openat_skip, "bwick_skips": n_bwick_skip, "opace_skips": n_opace_skip, "oivol_skips": n_oivol_skip,
        "oi_skips": n_oi_skip, "oi_drop_skips": n_oidrop_skip, "spread_skips": n_spread_skip, "hour_skips": n_hour_skip,
        "weekend_skips": n_weekend_skip, "monday_skips": n_monday_skip, "cash_open_skips": n_cash_open_skip, "macro_skips": n_macro_skip, "futures_skips": n_futures_skip,
        "stop_cools": n_stop_cool, "small_move_skips": n_small_skip,
        "jump_skips": n_jump_skip, "semi_skips": n_semi_skip, "vol_skips": n_vol_skip,
        "extreme_skips": n_extreme_skip, "ac_skips": n_ac_skip, "back_skips": n_back_skip,
        "disp_skips": n_disp_skip, "trip_skips": n_trip_skip, "book_skips": n_book_skip,
        "clv_skips": n_clv_skip, "streak_skips": n_streak_skip, "tom_skips": n_tom_skip,
        "hour_echo_skips": n_hour_echo_skip, "eff_skips": n_eff_skip, "agree_skips": n_agree_skip,
        "skew_skips": n_skew_skip, "impact_skips": n_impact_skip, "range_skips": n_range_skip,
    }


def main():
    os.chdir(ROOT)
    G = json.loads((ROOT / "genome.json").read_text())
    eq0 = 10_000.0
    a, b = "2026-06-08", "2026-12-02"
    common = pd.date_range(a, b, freq="1D", tz="UTC")

    p10 = KAS.load_bidask_panel(CL.LIVE_TOP10)
    p33 = KAS.load_bidask_panel(ALL_33)
    p14 = KAS.load_bidask_panel(CORE_14)
    p19 = KAS.load_bidask_panel(KAS.CRYPTO_19)
    pm3 = KAS.load_bidask_panel(CL.COMPANION_METALS)

    L10, S10, X10, _ = sim_v2.extract_s55_signals(p10, G)
    sc10 = np.where(np.isfinite(p10["fr24"]), np.abs(p10["fr24"]), 0.0)
    L33, S33, X33, _ = sim_v2.extract_s55_signals(p33, G)
    sc33 = np.where(np.isfinite(p33["fr24"]), np.abs(p33["fr24"]), 0.0)
    L14, S14, X14, _ = sim_v2.extract_s55_signals(p14, G)
    sc14 = np.where(np.isfinite(p14["fr24"]), np.abs(p14["fr24"]), 0.0)

    def eval_curve(daily_s: pd.Series, p_ref):
        s_trn = daily_s.loc["2026-06-08":"2026-09-30"]
        s_oos = daily_s.loc["2026-10-01":"2026-12-02"]
        # Rebase each split to 10k for exact evaluate_equity metrics
        ev_trn = sim_v2.evaluate_equity(s_trn / s_trn.iloc[0] * eq0, p_ref, eq0, 6, 1000)
        ev_oos = sim_v2.evaluate_equity(s_oos / s_oos.iloc[0] * eq0, p_ref, eq0, 6, 1000)
        ev_ful = sim_v2.evaluate_equity(daily_s / daily_s.iloc[0] * eq0, p_ref, eq0, 6, 1000)
        return {"train": ev_trn, "oos": ev_oos, "full": ev_ful}

    curves = {}
    results = {}
    metas = {}

    # BENCH: Exact Live S55 Top-10, 4-slot, 15% hard stop, taker
    tr_b, eq_b, m_b = run_champ_slots(p10, L10, S10, X10, sc10, a, b, ChampConfig(max_positions=4, hard_stop_pct=0.15, profit_lock=False, maker_first=False))
    curves["BENCH_Live_S55"] = eq_b.resample("1D").last().reindex(common).ffill().bfill()
    results["BENCH_Live_S55"] = eval_curve(curves["BENCH_Live_S55"], p10)
    metas["BENCH_Live_S55"] = m_b

    # C1: Live Top-10 + Structural Profit-Lock Ratchet + Maker-First
    tr_c1, eq_c1, m_c1 = run_champ_slots(p10, L10, S10, X10, sc10, a, b, ChampConfig(max_positions=4, hard_stop_pct=0.12, profit_lock=True, maker_first=True))
    curves["C1_ProfitLock_Live10"] = eq_c1.resample("1D").last().reindex(common).ffill().bfill()
    results["C1_ProfitLock_Live10"] = eval_curve(curves["C1_ProfitLock_Live10"], p10)
    metas["C1_ProfitLock_Live10"] = m_c1

    # C2: Breiman Bagged-30 risk ensemble (bootstrapped strictly on Train Jun8-Sep30) + soft 0.75-1.25x bandit!
    bag_pool = []
    for stp in (0.08, 0.12, 0.15):
        for pl in (False, True):
            for vs in (False, True):
                _, eq_p, _ = run_champ_slots(p10, L10, S10, X10, sc10, a, b, ChampConfig(max_positions=4, hard_stop_pct=stp, profit_lock=pl, vol_scale=vs, maker_first=True, soft_bandit=True))
                sd = eq_p.resample("1D").last().reindex(common).ffill().bfill()
                rf = sd.pct_change().fillna(0.0)
                rt = sd.loc["2026-06-08":"2026-09-30"].pct_change().dropna().values
                bag_pool.append({"cfg": (stp, pl, vs), "rt": rt, "rf": rf})
    rng = np.random.default_rng(42)
    nd = len(bag_pool[0]["rt"]); blk = 10; nb = (nd + blk - 1) // blk
    chosen = []
    for _ in range(30):
        st = rng.integers(0, max(1, nd - blk), size=nb)
        idx = np.concatenate([np.arange(s, s + blk) for s in st])[:nd]
        bj, bsh = 0, -1e9
        for j, it in enumerate(bag_pool):
            r = it["rt"][idx]; sdv = float(np.std(r, ddof=1))
            sh = (float(np.mean(r)) / sdv * math.sqrt(365.0)) if sdv > 1e-12 else -99.0
            if sh > bsh:
                bsh, bj = sh, j
        chosen.append(bj)
    c2_r = pd.concat([bag_pool[j]["rf"].rename(f"b{k}") for k, j in enumerate(chosen)], axis=1).mean(axis=1)
    curves["C2_Bagged_Bandit_10"] = pd.Series(eq0 * np.cumprod(1.0 + c2_r.values), index=common)
    results["C2_Bagged_Bandit_10"] = eval_curve(curves["C2_Bagged_Bandit_10"], p10)
    metas["C2_Bagged_Bandit_10"] = {"unique_in_bag": len(set(chosen)), "configs": [bag_pool[j]["cfg"] for j in sorted(set(chosen))]}

    # C3: Multi-Asset S55 across ALL 33 real Kalshi markets (Crypto + Metals + Indices + Equities!)
    tr_c3, eq_c3, m_c3 = run_champ_slots(p33, L33, S33, X33, sc33, a, b, ChampConfig(max_positions=6, hard_stop_pct=0.12, profit_lock=True, vol_scale=True, maker_first=True, soft_bandit=True))
    curves["C3_MultiAsset_33mkts"] = eq_c3.resample("1D").last().reindex(common).ffill().bfill()
    results["C3_MultiAsset_33mkts"] = eval_curve(curves["C3_MultiAsset_33mkts"], p10)
    metas["C3_MultiAsset_33mkts"] = m_c3

    # C4: Core-14 Multi-Asset (Live Top-10 + BTC, GOLD, USTECH100, NVDA), 6 slots, vol-parity + profit-lock + maker + soft bandit
    tr_c4, eq_c4, m_c4 = run_champ_slots(p14, L14, S14, X14, sc14, a, b, ChampConfig(max_positions=6, hard_stop_pct=0.12, profit_lock=True, vol_scale=True, maker_first=True, soft_bandit=True))
    curves["C4_Core14_MultiAsset"] = eq_c4.resample("1D").last().reindex(common).ffill().bfill()
    results["C4_Core14_MultiAsset"] = eval_curve(curves["C4_Core14_MultiAsset"], p10)
    metas["C4_Core14_MultiAsset"] = m_c4

    # C5: Vol-Matched SuperHybrid (65% C2 + 20% XS Carry + 15% Ex-Silver Metals, scaled strictly by Train vol ratio vs Live S55, cap <= 1.5x!)
    W_xs_raw = V2L.build_xs_carry_mom_weights(p19, k=4)
    a7 = 1.0 - 0.5 ** (1.0 / (7 * 24.0))
    W_xs7 = np.zeros_like(W_xs_raw)
    for i in range(1, len(W_xs_raw)):
        W_xs7[i] = (1.0 - a7) * W_xs7[i - 1] + a7 * W_xs_raw[i]
        g = np.sum(np.abs(W_xs7[i]))
        if g > 1.0:
            W_xs7[i] /= g
    e_xs, _ = sim_v2.run_weights(p19, W_xs7, a, b, fee_bp=2.0, start_eq=eq0, rebal_every=24)
    W_m3 = KAS.build_metals_trend_carry_weights(pm3)
    e_m3, _ = sim_v2.run_weights(pm3, W_m3, "2026-09-24", b, fee_bp=4.4, start_eq=eq0, rebal_every=24)

    r_c2 = curves["C2_Bagged_Bandit_10"].pct_change().fillna(0.0)
    r_xs = e_xs.resample("1D").last().reindex(common).ffill().bfill().pct_change().fillna(0.0)
    r_m3 = e_m3.resample("1D").last().reindex(common).ffill().bfill().pct_change().fillna(0.0)
    has_m = common >= pd.Timestamp("2026-09-25", tz="UTC")
    r_raw_hyb = pd.Series(np.where(has_m, 0.65 * r_c2 + 0.20 * r_xs + 0.15 * r_m3, 0.75 * r_c2 + 0.25 * r_xs), index=common)

    # Compute strictly Train-only vol scale to match BENCH_Live_S55's Train daily vol (capped <= 1.5x leverage!)
    vol_bench_trn = float(curves["BENCH_Live_S55"].loc["2026-06-08":"2026-09-30"].pct_change().dropna().std(ddof=1))
    vol_hyb_trn = float(r_raw_hyb.loc["2026-06-08":"2026-09-30"].std(ddof=1))
    lev_scalar = float(np.clip(vol_bench_trn / max(vol_hyb_trn, 1e-6), 1.0, 1.50))
    curves["C5_VolMatched_Hybrid"] = pd.Series(eq0 * np.cumprod(1.0 + lev_scalar * r_raw_hyb.values), index=common)
    results["C5_VolMatched_Hybrid"] = eval_curve(curves["C5_VolMatched_Hybrid"], p10)
    metas["C5_VolMatched_Hybrid"] = {"train_vol_scalar": round(lev_scalar, 3), "weights": "65% C2 + 20% XS + 15% Ex-Silver Metals"}

    # Print Champion Table
    print("=== CHAMPIONSHIP BAKE-OFF vs YOUR LIVE S55 (100% REAL KALSHI, EXACT BID/ASK, TIER-0 FEES) ===")
    hdr = f"{'Candidate':22} | {'Trn%':>7} {'TrnSh':>6} {'TrnDD':>5} {'aT':>5} | {'OOS%':>7} {'OOSSh':>6} {'OOSDD':>5} {'aT':>5} {'Beta':>5} | {'Full%':>7} {'FullDD':>6} {'FullSh':>6}"
    print(hdr)
    print("-" * len(hdr))
    for k, v in results.items():
        tr, oo, fu = v["train"], v["oos"], v["full"]
        print(f"{k:22} | {tr['ret_pct']:+6.1f}% {tr['sharpe_ann']:6.2f} {tr['max_dd_pct']:4.1f}% {tr['alpha_t']:+5.2f} | "
              f"{oo['ret_pct']:+6.1f}% {oo['sharpe_ann']:6.2f} {oo['max_dd_pct']:4.1f}% {oo['alpha_t']:+5.2f} {oo['beta_mkt']:+5.2f} | "
              f"{fu['ret_pct']:+6.1f}% {fu['max_dd_pct']:5.1f}% {fu['sharpe_ann']:6.2f}")

    # Inspect C3 Multi-Asset breakdown by asset class!
    def ac_of(tk):
        if tk in KAS.METALS_4: return "Metals"
        if tk in KAS.INDICES_2: return "Indices"
        if tk in KAS.EQUITIES_8: return "Equities"
        return "Crypto"

    tr_c3["ac"] = [ac_of(m) for m in tr_c3["mkt"]]
    print("\n=== C3 MULTI-ASSET (33 MARKETS) BREAKDOWN BY ASSET CLASS ===")
    print(tr_c3.groupby("ac").agg(trades=("net", "count"), net=("net", "sum"), hit=("net", lambda s: (s > 0).mean())).to_string())
    print("\nNon-crypto tickers inside C3:")
    nc = tr_c3[tr_c3["ac"] != "Crypto"]
    if len(nc):
        print(nc.groupby(["ac", "mkt"]).agg(trades=("net", "count"), net=("net", "sum"), hit=("net", lambda s: (s > 0).mean())).to_string())

    print("\n=== C1 PROFIT-LOCK STOP REASONS vs BENCH ===")
    print("  BENCH:", metas["BENCH_Live_S55"])
    print("  C1   :", metas["C1_ProfitLock_Live10"])
    print("  C2   :", metas["C2_Bagged_Bandit_10"])
    print("  C5   :", metas["C5_VolMatched_Hybrid"])

    # Save JSON
    out = {"results": results, "metas": metas, "c3_by_asset_class": tr_c3.groupby("ac").agg(trades=("net", "count"), net=("net", "sum"), hit=("net", lambda s: (s > 0).mean())).to_dict(orient="index")}
    (ROOT / "s55_champion_lab.json").write_text(json.dumps(out, indent=2, default=float))

    # Build 4-panel visual dashboard
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#ccc", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#333")
        ax.grid(color="#242e3a", lw=0.6, alpha=0.75)

    styles = {
        "BENCH_Live_S55": ("#ff8a65", 2.4, "--"),
        "C1_ProfitLock_Live10": ("#ffd54f", 2.0, "-"),
        "C2_Bagged_Bandit_10": ("#4fc3f7", 2.3, "-"),
        "C3_MultiAsset_33mkts": ("#ce93d8", 1.9, ":"),
        "C4_Core14_MultiAsset": ("#26a69a", 1.9, "-."),
        "C5_VolMatched_Hybrid": ("#66bb6a", 2.8, "-"),
    }
    short = {
        "BENCH_Live_S55": "Live S55 (Bench)",
        "C1_ProfitLock_Live10": "C1 Profit-Lock + Mkr",
        "C2_Bagged_Bandit_10": "C2 Bagged + Bandit",
        "C3_MultiAsset_33mkts": "C3 All-33 Multi-Asset",
        "C4_Core14_MultiAsset": "C4 Core-14 Multi-Asset",
        "C5_VolMatched_Hybrid": f"C5 Vol-Matched Hybrid ({lev_scalar:.2f}x)",
    }

    # Panel 1: Full 6-Month Cumulative Return
    for k, (col, lw, ls) in styles.items():
        s = curves[k]; fu = results[k]["full"]
        axes[0, 0].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=f"{short[k]} ({fu['ret_pct']:+.0f}%, Sh {fu['sharpe_ann']:.2f})")
    axes[0, 0].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[0, 0].axhline(0, color="#555", lw=0.8)
    axes[0, 0].set_ylabel("Cumulative Return (%)", color="#ddd")
    axes[0, 0].set_title("1. Full 6-Month Return (100% Real Kalshi, Exact Bid/Ask)", color="#eee", fontweight="bold")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.6, loc="upper left")

    # Panel 2: Underwater Drawdown Lines
    for k, (col, lw, ls) in styles.items():
        s = curves[k]; dd = (s / s.cummax() - 1.0) * 100.0
        axes[0, 1].plot(s.index, dd, color=col, lw=lw, ls=ls, label=f"{short[k]} (Max {dd.min():.1f}%)")
    axes[0, 1].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[0, 1].set_ylabel("Drawdown from Peak (%)", color="#ddd")
    axes[0, 1].set_title("2. Underwater Drawdowns (Lower = Safer to Compound)", color="#eee", fontweight="bold")
    axes[0, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.6, loc="lower left")

    # Panel 3: OOS Zoom (Oct 1 - Dec 2)
    for k, (col, lw, ls) in styles.items():
        s = curves[k].loc["2026-10-01":]; oo = results[k]["oos"]
        axes[1, 0].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=f"{short[k]} ({oo['ret_pct']:+.1f}%, DD -{oo['max_dd_pct']:.1f}%)")
    axes[1, 0].axhline(0, color="#555", lw=0.8)
    axes[1, 0].set_ylabel("OOS Return from Oct 1 (%)", color="#ddd")
    axes[1, 0].set_title("3. Out-of-Sample Zoom (Oct 1 - Dec 2)", color="#eee", fontweight="bold")
    axes[1, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.6, loc="upper left")

    # Panel 4: Return / MaxDD (Calmar Efficiency) & Full Sharpe Scatter
    for k, (col, lw, ls) in styles.items():
        fu = results[k]["full"]; oo = results[k]["oos"]
        axes[1, 1].scatter(fu["max_dd_pct"], fu["ret_pct"], c=col, s=110, zorder=4, edgecolors="#fff", linewidths=0.8)
        axes[1, 1].annotate(f"{short[k].split('(')[0].strip()}\nSh {fu['sharpe_ann']:.2f} | OOS Sh {oo['sharpe_ann']:.2f}", (fu["max_dd_pct"], fu["ret_pct"]), xytext=(7, -6), textcoords="offset points", color="#eee", fontsize=7.3)
    axes[1, 1].invert_xaxis()  # Further right = LOWER drawdown = better!
    axes[1, 1].set_xlabel("Full 6-Month Max Drawdown % (Right = Safer)", color="#ddd")
    axes[1, 1].set_ylabel("Full 6-Month Return (%)", color="#ddd")
    axes[1, 1].set_title("4. Risk-Return Frontier (Top-Right Dominates)", color="#eee", fontweight="bold")

    fig.suptitle("Championship Bake-Off: Upgraded Kalshi Books vs. Your Live S55 (100% Real Kalshi Data)", color="#eee", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "s55_champion_lab.png", dpi=145, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_champion_lab.png", dpi=145, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
