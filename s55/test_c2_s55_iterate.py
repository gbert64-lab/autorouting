"""Locks the iteration result: overlays default off. Gate passes stay unpublished."""
from __future__ import annotations

import json
from pathlib import Path

import s55_champion_lab as CH

ROOT = Path(__file__).resolve().parent


def test_overlay_defaults_match_frozen_books():
    cfg = CH.ChampConfig()
    assert cfg.maker_exit is False
    assert cfg.maker_only is False
    assert cfg.batch100 is None
    assert cfg.max_entry_spread_bp == 15.0
    assert cfg.ignore_genome_exit is False
    assert cfg.scale_out_ret is None
    assert cfg.vol_stop_k is None
    assert cfg.vol_stop_floor == 0.04
    assert cfg.max_same_side is None
    assert cfg.cool_after_win is None
    assert cfg.day_dd_halt is None
    assert cfg.skip_trend_vs_stop is False
    assert cfg.book_vol_scale is False
    assert cfg.book_vol_hi == 1.35
    assert cfg.maker_entries == ""
    assert cfg.min_vol24h_usd is None
    assert cfg.loser_exit_bars is None
    assert cfg.fade_relative is False
    assert cfg.skip_short_bounce is None
    assert cfg.extend_winner_bars is None
    assert cfg.adverse_funding_bp is None
    assert cfg.oi_build_min is None
    assert cfg.spread_shock is None
    assert cfg.skip_utc_hours == ()
    assert cfg.skip_weekend is False
    assert cfg.cool_after_stop is None
    assert cfg.min_abs_ret24 is None
    assert cfg.max_bar_jump is None
    assert cfg.semi_ratio is None
    assert cfg.vol_spike is None
    assert cfg.near_extreme is None
    assert cfg.max_autocorr is None
    assert cfg.back_loaded is None
    assert cfg.min_dispersion is None
    assert cfg.skip_monday is False
    assert cfg.round_trip is None
    assert cfg.oi_drop_min is None
    assert cfg.max_book_resid is None
    assert cfg.close_loc is None
    assert cfg.streak_bars is None
    assert cfg.skip_tom_short is False
    assert cfg.same_hour is None
    assert cfg.path_eff is None
    assert cfg.agree_bars is None
    assert cfg.skew_max is None
    assert cfg.impact_mult is None
    assert cfg.skip_cash_open is False
    assert cfg.range_expand is None
    assert cfg.carry_unwind_bp is None
    assert cfg.sign_count is None
    assert cfg.early_volume is None
    assert cfg.carry_slope_bp is None
    assert cfg.coskew_max is None
    assert cfg.spread_widen is None
    assert cfg.catchup_min is None
    assert cfg.week_mom is None
    assert cfg.book_hour is None
    assert cfg.abs_ac is None
    assert cfg.absorb_oi is None
    assert cfg.lead_6h is None
    assert cfg.dow_bar is False
    assert cfg.hour_break is False
    assert cfg.xspread is None
    assert cfg.season_spread is None
    assert cfg.season_volume is None
    assert cfg.oi_run is False
    assert cfg.oi_half is False
    assert cfg.vol_lead is None
    assert cfg.vol_level is None
    assert cfg.vol_common is None
    assert cfg.skip_macro_hour is False
    assert cfg.flow_corr is None
    assert cfg.skip_futures_open is False
    assert cfg.dip_add is None
    assert cfg.range_span is None
    assert cfg.book_match is None
    assert cfg.thin_oi is None
    assert cfg.oi_against is False
    assert cfg.down_beta is None
    assert cfg.vol_hhi is None
    assert cfg.repeat_high is None
    assert cfg.oi_corr is None
    assert cfg.book_clock is None
    assert cfg.vol_peak is None
    assert cfg.oi_peak is None
    assert cfg.quiet_extreme is False
    assert cfg.wide_extreme is False
    assert cfg.late_range is None
    assert cfg.hour_count is None
    assert cfg.slow_half is None
    assert cfg.oi_flip is None
    assert cfg.prior_flip is False
    assert cfg.oi_peak_sign is False
    assert cfg.book_share is False
    assert cfg.extreme_gap is None
    assert cfg.oi_now is False
    assert cfg.vol_rank is None
    assert cfg.half_back is False
    assert cfg.quiet_range is False
    assert cfg.other_move is None
    assert cfg.us_morning is False
    assert cfg.oi_dip is False
    assert cfg.oi_lead is False
    assert cfg.reject_wick is False
    assert cfg.quiet_hour is False
    assert cfg.vol_slow is False
    assert cfg.oi_give is False
    assert cfg.book_dip is False
    assert cfg.shrink_range is False
    assert cfg.week_flip is False
    assert cfg.candle_flip is False
    assert cfg.yday_quiet is False
    assert cfg.half_wick is False
    assert cfg.narrow_12 is False
    assert cfg.oi_hour is False
    assert cfg.wide_book is False
    assert cfg.oi_quiet is False
    assert cfg.quiet_6 is False
    assert cfg.path_4 is False
    assert cfg.oi_flat is False
    assert cfg.break_6 is False
    assert cfg.oi_rise is False
    assert cfg.high_close is False
    assert cfg.under_open is False
    assert cfg.quiet_push is False
    assert cfg.wick_4 is False
    assert cfg.held_hour is False
    assert cfg.open_at is False
    assert cfg.both_wick is False
    assert cfg.oi_pace is False
    assert cfg.oi_vol is False
    assert cfg.early_trail is False
    assert cfg.stack_hedge is False
    assert cfg.half_trail is False
    assert cfg.flat_stop is False
    assert cfg.short_scale is False
    assert cfg.profit_keep is None


def test_rounds_keep_frozen_books():
    for name in ("c2_s55_iterate.json", "c2_s55_iterate2.json", "c2_s55_iterate3.json", "c2_s55_iterate4.json"):
        doc = json.loads((ROOT / name).read_text())
        for book, verdict in doc["verdict"].items():
            assert verdict["meaningful_oos_change"] is False, (name, book, verdict)
    r5 = json.loads((ROOT / "c2_s55_iterate5.json").read_text())
    assert r5["verdict"]["S55"]["meaningful_oos_change"] is True
    assert r5["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r5["verdict"]["C2_maker"]["meaningful_oos_change"] is False
    r6 = json.loads((ROOT / "c2_s55_iterate6.json").read_text())
    for book, verdict in r6["verdict"].items():
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    r7 = json.loads((ROOT / "c2_s55_iterate7.json").read_text())
    assert r7["verdict"]["S55"]["nominee_from_fit_and_val"] == "book_vol"
    assert r7["verdict"]["S55"]["meaningful_oos_change"] is True
    assert r7["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r7["verdict"]["C2_maker"]["meaningful_oos_change"] is False
    sens = r7["book_vol_cap_sensitivity_not_used_for_selection"]
    assert sens["1.0"]["S55"]["fit"]["ret"] < r7["results"]["S55"]["base"]["fit"]["ret"]
    assert r7["c2_vol_lookahead"]["C2_taker_500"]["published_end_usd"] == 1067.81
    assert r7["c2_vol_lookahead"]["C2_maker_500"]["published_end_usd"] == 1163.82
    r8 = json.loads((ROOT / "c2_s55_iterate8.json").read_text())
    for book, verdict in r8["verdict"].items():
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r8["results"]["C2_maker"]["base"] == r8["results"]["C2_maker"]["maker_short"]
    assert r8["fills"]["base"]["S55_maker_fills"] == 0
    assert r8["fills"]["maker_short"]["S55_maker_fills"] > 0
    r9 = json.loads((ROOT / "c2_s55_iterate9.json").read_text())
    for book, verdict in r9["verdict"].items():
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r9["trades"]["vol_floor_1m"]["S55"] < r9["trades"]["base"]["S55"]
    r10 = json.loads((ROOT / "c2_s55_iterate10.json").read_text())
    for book, verdict in r10["verdict"].items():
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r10["results"][book]["loser_72"]["fit"]["ret"] < r10["results"][book]["base"]["fit"]["ret"]
    assert r10["loser_time_exits"]["loser_72"]["S55"] > 0
    r11 = json.loads((ROOT / "c2_s55_iterate11.json").read_text())
    for book, verdict in r11["verdict"].items():
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r11["results"][book]["fade_relative"]["fit"]["ret"] < r11["results"][book]["base"]["fit"]["ret"]
    assert r11["trades"]["fade_relative"]["S55"] < r11["trades"]["base"]["S55"]
    r12 = json.loads((ROOT / "c2_s55_iterate12.json").read_text())
    assert r12["verdict"]["S55"]["nominee_from_fit_and_val"] == "no_short_bounce"
    assert r12["verdict"]["S55"]["meaningful_oos_change"] is True
    assert r12["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r12["verdict"]["C2_maker"]["meaningful_oos_change"] is False
    sens = r12["bounce_sensitivity_not_used_for_selection"]
    assert sens["0.01"]["S55"]["val"]["ret"] < r12["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert sens["0.03"]["S55"]["oos"]["sh"] < r12["results"]["S55"]["base"]["oos"]["sh"]
    r13 = json.loads((ROOT / "c2_s55_iterate13.json").read_text())
    for book, verdict in r13["verdict"].items():
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r13["results"][book]["extend_24"]["fit"]["ret"] < r13["results"][book]["base"]["fit"]["ret"]
    assert r13["extensions"]["extend_24"]["S55"] > 0
    r14 = json.loads((ROOT / "c2_s55_iterate14.json").read_text())
    for book, verdict in r14["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r14["results"]["S55"]["pay_1bp"]["val"]["ret"] < r14["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r14["results"]["C2_taker"]["pay_1bp"]["fit"]["ret"] < r14["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r14["activity"]["pay_1bp"]["S55_trades"] < r14["activity"]["base"]["S55_trades"]
    r15 = json.loads((ROOT / "c2_s55_iterate15.json").read_text())
    for book, verdict in r15["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r15["results"][book]["oi_5pct"]["fit"]["ret"] < r15["results"][book]["base"]["fit"]["ret"]
    assert r15["activity"]["oi_5pct"]["S55_trades"] < r15["activity"]["base"]["S55_trades"]
    r16 = json.loads((ROOT / "c2_s55_iterate16.json").read_text())
    for book, verdict in r16["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert abs(r16["results"]["S55"]["shock_2x"]["fit"]["ret"] - r16["results"]["S55"]["base"]["fit"]["ret"]) < 1e-6
    assert r16["results"]["C2_maker"]["shock_2x"]["val"]["ret"] < r16["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r16["activity"]["shock_2x"]["S55_skips"] > 0
    r17 = json.loads((ROOT / "c2_s55_iterate17.json").read_text())
    for book, verdict in r17["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r17["results"][book]["quiet6"]["fit"]["ret"] < r17["results"][book]["base"]["fit"]["ret"]
    assert r17["quiet_utc_hours"] == [3, 4, 6, 7, 11, 21]
    assert r17["activity"]["quiet6"]["S55_skips"] > 0
    r18 = json.loads((ROOT / "c2_s55_iterate18.json").read_text())
    for book, verdict in r18["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r18["results"][book]["no_weekend"]["fit"]["ret"] < r18["results"][book]["base"]["fit"]["ret"]
    assert r18["activity"]["no_weekend"]["S55_skips"] > 0
    r19 = json.loads((ROOT / "c2_s55_iterate19.json").read_text())
    assert r19["verdict"]["S55"]["nominee_from_fit_and_val"] is None
    assert r19["verdict"]["C2_taker"]["nominee_from_fit_and_val"] is None
    assert r19["verdict"]["C2_maker"]["nominee_from_fit_and_val"] == "stop_72"
    assert r19["verdict"]["C2_maker"]["meaningful_oos_change"] is True
    sens = r19["stop_sensitivity_not_used_for_selection"]
    maker_base = r19["results"]["C2_maker"]["base"]
    assert sens["48"]["C2_maker"]["fit"]["ret"] < maker_base["fit"]["ret"]
    m96 = sens["96"]["C2_maker"]
    assert m96["fit"]["ret"] >= maker_base["fit"]["ret"]
    assert m96["val"]["ret"] >= maker_base["val"]["ret"] + 1.0
    assert m96["val"]["sh"] >= maker_base["val"]["sh"]
    assert m96["oos"]["ret"] >= maker_base["oos"]["ret"] + 1.0
    assert r19["activity"]["stop_72"]["S55_stops"] > 0
    r20 = json.loads((ROOT / "c2_s55_iterate20.json").read_text())
    for book, verdict in r20["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r20["results"][book]["move_2pct"]["fit"]["ret"] < r20["results"][book]["base"]["fit"]["ret"]
    assert r20["activity"]["move_2pct"]["S55_trades"] < r20["activity"]["base"]["S55_trades"]
    r21 = json.loads((ROOT / "c2_s55_iterate21.json").read_text())
    for book, verdict in r21["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r21["results"][book]["jump_2pct"]["fit"]["ret"] < r21["results"][book]["base"]["fit"]["ret"]
        assert r21["results"][book]["jump_2pct"]["val"]["ret"] < 0
    assert r21["activity"]["jump_2pct"]["S55_trades"] < r21["activity"]["base"]["S55_trades"]
    r22 = json.loads((ROOT / "c2_s55_iterate22.json").read_text())
    for book, verdict in r22["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r22["results"][book]["semi_2x"]["fit"]["ret"] < r22["results"][book]["base"]["fit"]["ret"]
        assert r22["results"][book]["semi_2x"]["val"]["ret"] < 0
    assert r22["activity"]["semi_2x"]["S55_trades"] < r22["activity"]["base"]["S55_trades"]
    r23 = json.loads((ROOT / "c2_s55_iterate23.json").read_text())
    for book, verdict in r23["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r23["results"][book]["vol_2x"]["fit"]["ret"] < r23["results"][book]["base"]["fit"]["ret"]
        assert r23["results"][book]["vol_2x"]["val"]["ret"] < 0
    assert r23["activity"]["vol_2x"]["S55_trades"] < r23["activity"]["base"]["S55_trades"]
    r24 = json.loads((ROOT / "c2_s55_iterate24.json").read_text())
    for book, verdict in r24["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r24["results"][book]["near_1pct"]["fit"]["ret"] < r24["results"][book]["base"]["fit"]["ret"]
    assert r24["activity"]["near_1pct"]["S55_trades"] < r24["activity"]["base"]["S55_trades"]
    assert r24["results"]["S55"]["near_1pct"]["val"]["ret"] > r24["results"]["S55"]["base"]["val"]["ret"]
    r25 = json.loads((ROOT / "c2_s55_iterate25.json").read_text())
    for book, verdict in r25["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r25["results"][book]["ac_pos"]["fit"]["ret"] < r25["results"][book]["base"]["fit"]["ret"]
    assert r25["activity"]["ac_pos"]["S55_trades"] < r25["activity"]["base"]["S55_trades"]
    assert r25["results"]["C2_taker"]["ac_pos"]["val"]["ret"] < 0
    assert r25["results"]["C2_maker"]["ac_pos"]["val"]["ret"] < 0
    r26 = json.loads((ROOT / "c2_s55_iterate26.json").read_text())
    for book, verdict in r26["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r26["results"][book]["back_half"]["fit"]["ret"] < r26["results"][book]["base"]["fit"]["ret"]
    assert r26["activity"]["back_half"]["S55_trades"] < r26["activity"]["base"]["S55_trades"]
    assert r26["results"]["S55"]["back_half"]["val"]["ret"] > r26["results"]["S55"]["base"]["val"]["ret"]
    r27 = json.loads((ROOT / "c2_s55_iterate27.json").read_text())
    for book, verdict in r27["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r27["results"][book]["disp_1pct"]["fit"]["ret"] < r27["results"][book]["base"]["fit"]["ret"]
        assert r27["results"][book]["disp_1pct"]["val"]["ret"] < r27["results"][book]["base"]["val"]["ret"] + 1.0
    assert r27["activity"]["disp_1pct"]["S55_trades"] < r27["activity"]["base"]["S55_trades"]
    r28 = json.loads((ROOT / "c2_s55_iterate28.json").read_text())
    for book, verdict in r28["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r28["results"][book]["no_monday"]["fit"]["ret"] > r28["results"][book]["base"]["fit"]["ret"]
        assert r28["results"][book]["no_monday"]["val"]["ret"] < r28["results"][book]["base"]["val"]["ret"]
    assert r28["activity"]["no_monday"]["C2_taker_trades"] < r28["activity"]["base"]["C2_taker_trades"]
    r29 = json.loads((ROOT / "c2_s55_iterate29.json").read_text())
    for book, verdict in r29["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r29["results"][book]["round_trip"]["fit"]["ret"] < r29["results"][book]["base"]["fit"]["ret"]
        assert r29["results"][book]["round_trip"]["val"]["ret"] < r29["results"][book]["base"]["val"]["ret"]
    assert r29["activity"]["round_trip"]["S55_trades"] < r29["activity"]["base"]["S55_trades"]
    r30 = json.loads((ROOT / "c2_s55_iterate30.json").read_text())
    for book, verdict in r30["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r30["results"][book]["oi_drop"]["fit"]["ret"] > r30["results"][book]["base"]["fit"]["ret"]
        assert r30["results"][book]["oi_drop"]["val"]["ret"] < r30["results"][book]["base"]["val"]["ret"]
    assert r30["activity"]["oi_drop"]["S55_trades"] < r30["activity"]["base"]["S55_trades"]
    r31 = json.loads((ROOT / "c2_s55_iterate31.json").read_text())
    for book, verdict in r31["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r31["results"][book]["book_resid"]["fit"]["ret"] < r31["results"][book]["base"]["fit"]["ret"]
    assert r31["results"]["S55"]["book_resid"]["val"]["ret"] > r31["results"]["S55"]["base"]["val"]["ret"]
    assert r31["activity"]["book_resid"]["S55_trades"] < r31["activity"]["base"]["S55_trades"]
    r32 = json.loads((ROOT / "c2_s55_iterate32.json").read_text())
    for book, verdict in r32["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r32["results"][book]["close_third"]["fit"]["ret"] < r32["results"][book]["base"]["fit"]["ret"]
    assert r32["results"]["S55"]["close_third"]["val"]["ret"] > r32["results"]["S55"]["base"]["val"]["ret"]
    assert r32["activity"]["close_third"]["S55_trades"] < r32["activity"]["base"]["S55_trades"]
    r33 = json.loads((ROOT / "c2_s55_iterate33.json").read_text())
    for book, verdict in r33["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r33["results"]["S55"]["streak3"]["fit"]["ret"] > r33["results"]["S55"]["base"]["fit"]["ret"]
    assert r33["results"]["S55"]["streak3"]["val"]["ret"] > r33["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r33["results"]["S55"]["streak3"]["val"]["dd"] > r33["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r33["results"]["C2_taker"]["streak3"]["fit"]["ret"] < r33["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r33["activity"]["streak3"]["S55_trades"] < r33["activity"]["base"]["S55_trades"]
    r34 = json.loads((ROOT / "c2_s55_iterate34.json").read_text())
    for book, verdict in r34["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] == "tom_short", (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r34["results"][book]["tom_short"]["fit"]["ret"] > r34["results"][book]["base"]["fit"]["ret"]
        assert r34["results"][book]["tom_short"]["val"]["ret"] > r34["results"][book]["base"]["val"]["ret"] + 1.0
        assert r34["results"][book]["tom_short"]["oos"]["ret"] < r34["results"][book]["base"]["oos"]["ret"]
    bx = json.loads((ROOT / "c2_s55_iterate34_binance.json").read_text())
    assert bx["can_nominate"] is False
    assert bx["window_end"] == "2026-06-07"
    assert bx["premise"]["welch_t"] < 2.0
    assert bx["fade"]["midmonth_short_holiday_net"]["ret"] > bx["fade"]["base_net"]["ret"]
    r35 = json.loads((ROOT / "c2_s55_iterate35.json").read_text())
    for book, verdict in r35["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r35["results"][book]["same_hour"]["fit"]["ret"] < r35["results"][book]["base"]["fit"]["ret"]
        assert r35["results"][book]["same_hour"]["val"]["ret"] < r35["results"][book]["base"]["val"]["ret"]
    assert r35["activity"]["same_hour"]["S55_trades"] < r35["activity"]["base"]["S55_trades"]
    assert r35["results"]["S55"]["same_hour"]["oos"]["ret"] > r35["results"]["S55"]["base"]["oos"]["ret"]
    r36 = json.loads((ROOT / "c2_s55_iterate36.json").read_text())
    for book, verdict in r36["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r36["results"][book]["path_eff"]["fit"]["ret"] < r36["results"][book]["base"]["fit"]["ret"]
    assert r36["results"]["S55"]["path_eff"]["val"]["ret"] > r36["results"]["S55"]["base"]["val"]["ret"]
    assert r36["activity"]["path_eff"]["S55_trades"] < r36["activity"]["base"]["S55_trades"]
    r37 = json.loads((ROOT / "c2_s55_iterate37.json").read_text())
    for book, verdict in r37["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r37["results"][book]["agree72"]["fit"]["ret"] < r37["results"][book]["base"]["fit"]["ret"]
        assert r37["results"][book]["agree72"]["val"]["ret"] < r37["results"][book]["base"]["val"]["ret"]
    assert r37["activity"]["agree72"]["S55_trades"] < r37["activity"]["base"]["S55_trades"]
    r38 = json.loads((ROOT / "c2_s55_iterate38.json").read_text())
    for book, verdict in r38["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r38["results"][book]["skew1"]["fit"]["ret"] < r38["results"][book]["base"]["fit"]["ret"]
    assert r38["results"]["S55"]["skew1"]["val"]["ret"] > r38["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r38["results"]["C2_taker"]["skew1"]["val"]["ret"] < r38["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r38["activity"]["skew1"]["S55_trades"] < r38["activity"]["base"]["S55_trades"]
    r39 = json.loads((ROOT / "c2_s55_iterate39.json").read_text())
    for book, verdict in r39["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r39["results"][book]["impact2"]["fit"]["ret"] < r39["results"][book]["base"]["fit"]["ret"]
        assert r39["results"][book]["impact2"]["val"]["ret"] < r39["results"][book]["base"]["val"]["ret"]
    assert r39["activity"]["impact2"]["S55_trades"] < r39["activity"]["base"]["S55_trades"]
    r40 = json.loads((ROOT / "c2_s55_iterate40.json").read_text())
    for book, verdict in r40["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r40["results"]["S55"]["cash_open"]["fit"]["ret"] > r40["results"]["S55"]["base"]["fit"]["ret"]
    assert r40["results"]["S55"]["cash_open"]["val"]["ret"] < r40["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r40["results"]["C2_taker"]["cash_open"]["val"]["ret"] < r40["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r40["results"]["C2_maker"]["cash_open"]["fit"]["ret"] < r40["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r40["activity"]["cash_open"]["S55_skips"] > 0
    assert r40["activity"]["cash_open"]["S55_trades"] == r40["activity"]["base"]["S55_trades"]
    r41 = json.loads((ROOT / "c2_s55_iterate41.json").read_text())
    for book, verdict in r41["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r41["results"][book]["range4"]["fit"]["ret"] < r41["results"][book]["base"]["fit"]["ret"]
        assert r41["results"][book]["range4"]["val"]["ret"] < r41["results"][book]["base"]["val"]["ret"]
    assert r41["activity"]["range4"]["S55_trades"] < r41["activity"]["base"]["S55_trades"]
    r42 = json.loads((ROOT / "c2_s55_iterate42.json").read_text())
    for book, verdict in r42["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r42["results"]["S55"]["unwind2"]["fit"]["ret"] > r42["results"]["S55"]["base"]["fit"]["ret"]
    assert r42["results"]["S55"]["unwind2"]["val"]["ret"] < r42["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r42["results"]["C2_taker"]["unwind2"]["fit"]["ret"] < r42["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r42["results"]["C2_maker"]["unwind2"]["fit"]["ret"] < r42["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r42["activity"]["unwind2"]["S55_trades"] < r42["activity"]["base"]["S55_trades"]
    r43 = json.loads((ROOT / "c2_s55_iterate43.json").read_text())
    for book, verdict in r43["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r43["results"][book]["signs16"]["fit"]["ret"] > r43["results"][book]["base"]["fit"]["ret"]
        assert r43["results"][book]["signs16"]["val"]["ret"] < r43["results"][book]["base"]["val"]["ret"]
    assert r43["activity"]["signs16"]["S55_trades"] < r43["activity"]["base"]["S55_trades"]
    r44 = json.loads((ROOT / "c2_s55_iterate44.json").read_text())
    for book, verdict in r44["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r44["results"][book]["early70"]["val"]["ret"] < r44["results"][book]["base"]["val"]["ret"] + 1.0
    assert r44["results"]["C2_maker"]["early70"]["fit"]["ret"] > r44["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r44["results"]["C2_maker"]["early70"]["val"]["ret"] < r44["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r44["activity"]["early70"]["S55_skips"] > 0
    assert r44["activity"]["early70"]["S55_trades"] == r44["activity"]["base"]["S55_trades"]
    r45 = json.loads((ROOT / "c2_s55_iterate45.json").read_text())
    for book, verdict in r45["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r45["results"]["S55"]["slope1"]["fit"]["ret"] > r45["results"]["S55"]["base"]["fit"]["ret"]
    assert r45["results"]["S55"]["slope1"]["val"]["ret"] < r45["results"]["S55"]["base"]["val"]["ret"]
    assert r45["results"]["C2_taker"]["slope1"]["fit"]["ret"] < r45["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r45["results"]["C2_maker"]["slope1"]["fit"]["ret"] < r45["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r45["results"]["C2_maker"]["slope1"]["val"]["ret"] < r45["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r45["activity"]["slope1"]["S55_trades"] < r45["activity"]["base"]["S55_trades"]
    r46 = json.loads((ROOT / "c2_s55_iterate46.json").read_text())
    for book, verdict in r46["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r46["results"][book]["coskew1"]["fit"]["ret"] < r46["results"][book]["base"]["fit"]["ret"]
    assert r46["results"]["S55"]["coskew1"]["val"]["ret"] > r46["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r46["results"]["C2_taker"]["coskew1"]["val"]["ret"] < r46["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r46["results"]["C2_maker"]["coskew1"]["val"]["ret"] < r46["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r46["activity"]["coskew1"]["S55_trades"] < r46["activity"]["base"]["S55_trades"]
    r47 = json.loads((ROOT / "c2_s55_iterate47.json").read_text())
    for book, verdict in r47["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r47["results"][book]["widen2"]["fit"]["ret"] > r47["results"][book]["base"]["fit"]["ret"]
        assert r47["results"][book]["widen2"]["val"]["ret"] < r47["results"][book]["base"]["val"]["ret"] + 1.0
    assert abs(r47["results"]["S55"]["widen2"]["val"]["ret"] - r47["results"]["S55"]["base"]["val"]["ret"]) < 0.05
    assert r47["results"]["C2_maker"]["widen2"]["val"]["ret"] < r47["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r47["activity"]["widen2"]["S55_trades"] < r47["activity"]["base"]["S55_trades"]
    r48 = json.loads((ROOT / "c2_s55_iterate48.json").read_text())
    for book, verdict in r48["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r48["results"]["S55"]["catch1"]["fit"]["ret"] > r48["results"]["S55"]["base"]["fit"]["ret"]
    assert r48["results"]["S55"]["catch1"]["val"]["ret"] < r48["results"]["S55"]["base"]["val"]["ret"]
    assert r48["results"]["C2_taker"]["catch1"]["fit"]["ret"] > r48["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r48["results"]["C2_taker"]["catch1"]["val"]["ret"] < r48["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r48["results"]["C2_maker"]["catch1"]["fit"]["ret"] < r48["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r48["activity"]["catch1"]["S55_trades"] < r48["activity"]["base"]["S55_trades"]
    r49 = json.loads((ROOT / "c2_s55_iterate49.json").read_text())
    for book, verdict in r49["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r49["results"][book]["week5"]["fit"]["ret"] > r49["results"][book]["base"]["fit"]["ret"]
        assert r49["results"][book]["week5"]["val"]["ret"] < r49["results"][book]["base"]["val"]["ret"] + 1.0
    assert r49["results"]["S55"]["week5"]["val"]["dd"] > r49["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r49["results"]["C2_taker"]["week5"]["val"]["ret"] < 0
    assert r49["results"]["C2_maker"]["week5"]["val"]["ret"] < 0
    assert r49["activity"]["week5"]["S55_trades"] < r49["activity"]["base"]["S55_trades"]
    r50 = json.loads((ROOT / "c2_s55_iterate50.json").read_text())
    for book, verdict in r50["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r50["results"]["S55"]["lead50"]["fit"]["ret"] > r50["results"]["S55"]["base"]["fit"]["ret"]
    assert r50["results"]["S55"]["lead50"]["val"]["ret"] < 0
    assert r50["results"]["C2_taker"]["lead50"]["fit"]["ret"] < r50["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r50["results"]["C2_maker"]["lead50"]["fit"]["ret"] < r50["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r50["results"]["C2_taker"]["lead50"]["val"]["ret"] < 0
    assert r50["results"]["C2_maker"]["lead50"]["val"]["ret"] < 0
    assert r50["activity"]["lead50"]["S55_trades"] < r50["activity"]["base"]["S55_trades"]
    r51 = json.loads((ROOT / "c2_s55_iterate51.json").read_text())
    for book, verdict in r51["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r51["results"][book]["arch3"]["fit"]["ret"] < r51["results"][book]["base"]["fit"]["ret"]
        assert r51["results"][book]["arch3"]["val"]["ret"] > r51["results"][book]["base"]["val"]["ret"]
    assert r51["results"]["S55"]["arch3"]["val"]["dd"] > r51["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r51["activity"]["arch3"]["S55_trades"] < r51["activity"]["base"]["S55_trades"]
    r52 = json.loads((ROOT / "c2_s55_iterate52.json").read_text())
    for book, verdict in r52["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r52["results"]["S55"]["absorb1"]["fit"]["ret"] > r52["results"]["S55"]["base"]["fit"]["ret"]
    assert r52["results"]["S55"]["absorb1"]["val"]["ret"] < r52["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r52["results"]["C2_taker"]["absorb1"]["fit"]["ret"] < r52["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r52["results"]["C2_maker"]["absorb1"]["fit"]["ret"] < r52["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r52["results"]["C2_maker"]["absorb1"]["val"]["ret"] > r52["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r52["activity"]["absorb1"]["S55_trades"] < r52["activity"]["base"]["S55_trades"]
    r53 = json.loads((ROOT / "c2_s55_iterate53.json").read_text())
    for book, verdict in r53["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r53["results"][book]["lead6"]["fit"]["ret"] < r53["results"][book]["base"]["fit"]["ret"]
        assert r53["results"][book]["lead6"]["val"]["ret"] < r53["results"][book]["base"]["val"]["ret"]
    assert r53["results"]["S55"]["lead6"]["val"]["ret"] < 0
    assert r53["activity"]["lead6"]["S55_trades"] < r53["activity"]["base"]["S55_trades"]
    r54 = json.loads((ROOT / "c2_s55_iterate54.json").read_text())
    for book, verdict in r54["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r54["results"][book]["dow"]["fit"]["ret"] < r54["results"][book]["base"]["fit"]["ret"]
        assert r54["results"][book]["dow"]["val"]["ret"] < r54["results"][book]["base"]["val"]["ret"]
    assert r54["results"]["S55"]["dow"]["val"]["ret"] < 0
    assert r54["results"]["C2_maker"]["dow"]["val"]["ret"] < 0
    assert r54["activity"]["dow"]["S55_trades"] < r54["activity"]["base"]["S55_trades"]
    r55 = json.loads((ROOT / "c2_s55_iterate55.json").read_text())
    for book, verdict in r55["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r55["results"][book]["brk"]["fit"]["ret"] < r55["results"][book]["base"]["fit"]["ret"]
        assert r55["results"][book]["brk"]["val"]["ret"] < 0
    assert r55["results"]["S55"]["brk"]["val"]["dd"] > r55["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r55["activity"]["brk"]["S55_trades"] < r55["activity"]["base"]["S55_trades"]
    r56 = json.loads((ROOT / "c2_s55_iterate56.json").read_text())
    for book, verdict in r56["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r56["results"][book]["xs2"]["fit"]["ret"] > r56["results"][book]["base"]["fit"]["ret"]
        assert r56["results"][book]["xs2"]["val"]["ret"] < r56["results"][book]["base"]["val"]["ret"] + 1.0
    assert r56["results"]["S55"]["xs2"]["val"]["ret"] < r56["results"]["S55"]["base"]["val"]["ret"]
    assert r56["activity"]["xs2"]["S55_trades"] < r56["activity"]["base"]["S55_trades"]
    r57 = json.loads((ROOT / "c2_s55_iterate57.json").read_text())
    for book, verdict in r57["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r57["results"][book]["ss2"]["val"]["ret"] < r57["results"][book]["base"]["val"]["ret"] + 1.0
    assert r57["results"]["S55"]["ss2"]["fit"]["ret"] > r57["results"]["S55"]["base"]["fit"]["ret"]
    assert r57["results"]["S55"]["ss2"]["val"]["ret"] < r57["results"]["S55"]["base"]["val"]["ret"]
    assert r57["results"]["C2_taker"]["ss2"]["fit"]["ret"] > r57["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r57["results"]["C2_taker"]["ss2"]["val"]["ret"] < r57["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r57["results"]["C2_maker"]["ss2"]["fit"]["ret"] < r57["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r57["activity"]["ss2"]["S55_trades"] < r57["activity"]["base"]["S55_trades"]
    r58 = json.loads((ROOT / "c2_s55_iterate58.json").read_text())
    for book, verdict in r58["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r58["results"][book]["sv2"]["fit"]["ret"] < r58["results"][book]["base"]["fit"]["ret"]
        assert r58["results"][book]["sv2"]["val"]["ret"] < r58["results"][book]["base"]["val"]["ret"]
    assert r58["results"]["S55"]["sv2"]["val"]["ret"] < 0
    assert r58["results"]["C2_maker"]["sv2"]["val"]["ret"] < 0
    assert r58["results"]["S55"]["sv2"]["val"]["dd"] > r58["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r58["activity"]["sv2"]["S55_trades"] < r58["activity"]["base"]["S55_trades"]
    r59 = json.loads((ROOT / "c2_s55_iterate59.json").read_text())
    for book, verdict in r59["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r59["results"][book]["oi3"]["fit"]["ret"] < r59["results"][book]["base"]["fit"]["ret"]
        assert r59["results"][book]["oi3"]["val"]["ret"] < r59["results"][book]["base"]["val"]["ret"]
    assert r59["results"]["S55"]["oi3"]["val"]["ret"] < 0
    assert r59["results"]["C2_maker"]["oi3"]["val"]["ret"] < 0
    assert r59["results"]["S55"]["oi3"]["val"]["dd"] > r59["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r59["results"]["C2_taker"]["oi3"]["val"]["dd"] > r59["results"]["C2_taker"]["base"]["val"]["dd"] + 1.0
    assert r59["activity"]["oi3"]["S55_trades"] < r59["activity"]["base"]["S55_trades"]
    r60 = json.loads((ROOT / "c2_s55_iterate60.json").read_text())
    for book, verdict in r60["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r60["results"][book]["half"]["fit"]["ret"] < r60["results"][book]["base"]["fit"]["ret"]
        assert r60["results"][book]["half"]["val"]["ret"] > r60["results"][book]["base"]["val"]["ret"]
    assert r60["results"]["C2_taker"]["half"]["val"]["ret"] < r60["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r60["results"]["C2_maker"]["half"]["val"]["ret"] >= r60["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r60["activity"]["half"]["S55_trades"] < r60["activity"]["base"]["S55_trades"]
    assert r60["activity"]["half"]["C2_taker_trades"] == r60["activity"]["base"]["C2_taker_trades"]
    r61 = json.loads((ROOT / "c2_s55_iterate61.json").read_text())
    for book, verdict in r61["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r61["results"][book]["lead"]["fit"]["ret"] >= r61["results"][book]["base"]["fit"]["ret"]
        assert r61["results"][book]["lead"]["val"]["ret"] < r61["results"][book]["base"]["val"]["ret"] + 1.0
    assert r61["results"]["S55"]["lead"]["val"]["ret"] > r61["results"]["S55"]["base"]["val"]["ret"]
    assert r61["results"]["C2_taker"]["lead"]["val"]["ret"] < r61["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r61["results"]["C2_maker"]["lead"]["val"]["ret"] < r61["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r61["activity"]["lead"]["S55_trades"] < r61["activity"]["base"]["S55_trades"]
    r62 = json.loads((ROOT / "c2_s55_iterate62.json").read_text())
    b62 = json.loads((ROOT / "c2_s55_iterate62_binance.json").read_text())
    assert b62["can_nominate"] is False
    assert b62["multiple"] == 2.0
    assert b62["fade"]["high_vol_net"]["ret"] < b62["fade"]["base_net"]["ret"]
    for book, verdict in r62["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] == "v72", (book, verdict)
        assert r62["results"][book]["v72"]["fit"]["ret"] >= r62["results"][book]["base"]["fit"]["ret"]
        assert r62["results"][book]["v72"]["val"]["ret"] >= r62["results"][book]["base"]["val"]["ret"] + 1.0
        assert r62["results"][book]["v72"]["val"]["sh"] >= r62["results"][book]["base"]["val"]["sh"]
        assert r62["results"][book]["v72"]["val"]["dd"] <= r62["results"][book]["base"]["val"]["dd"] + 1.0
    assert r62["verdict"]["S55"]["meaningful_oos_change"] is False
    assert r62["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r62["verdict"]["C2_maker"]["meaningful_oos_change"] is True
    assert r62["results"]["S55"]["v72"]["oos"]["ret"] < r62["results"]["S55"]["base"]["oos"]["ret"] + 1.0
    assert r62["results"]["C2_taker"]["v72"]["oos"]["ret"] < r62["results"]["C2_taker"]["base"]["oos"]["ret"] + 1.0
    assert r62["results"]["C2_maker"]["v72"]["oos"]["ret"] >= r62["results"]["C2_maker"]["base"]["oos"]["ret"] + 1.0
    assert r62["activity"]["v72"]["S55_trades"] < r62["activity"]["base"]["S55_trades"]
    assert r62["activity"]["v72"]["C2_taker_trades"] < r62["activity"]["base"]["C2_taker_trades"]
    assert r62["activity"]["v72"]["C2_maker_trades"] < r62["activity"]["base"]["C2_maker_trades"]
    r63 = json.loads((ROOT / "c2_s55_iterate63.json").read_text())
    assert r63["vol_common"] == 0.7
    for book, verdict in r63["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r63["results"][book]["c70"]["fit"]["ret"] >= r63["results"][book]["base"]["fit"]["ret"]
        assert r63["results"][book]["c70"]["val"]["ret"] < r63["results"][book]["base"]["val"]["ret"]
        assert r63["results"][book]["c70"]["val"]["sh"] < r63["results"][book]["base"]["val"]["sh"]
        assert r63["results"][book]["c70"]["val"]["dd"] > r63["results"][book]["base"]["val"]["dd"] + 1.0
    assert r63["activity"]["c70"]["S55_trades"] < r63["activity"]["base"]["S55_trades"]
    assert r63["activity"]["c70"]["C2_taker_trades"] < r63["activity"]["base"]["C2_taker_trades"]
    assert r63["activity"]["c70"]["C2_maker_trades"] < r63["activity"]["base"]["C2_maker_trades"]
    assert r63["activity"]["base"]["S55_trades"] == 107
    assert r63["activity"]["base"]["C2_taker_trades"] == 694
    assert r63["activity"]["base"]["C2_maker_trades"] == 685
    r64 = json.loads((ROOT / "c2_s55_iterate64.json").read_text())
    assert r64["skip_macro_hour"] is True
    for book, verdict in r64["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r64["results"][book]["m8"]["val"]["ret"] < r64["results"][book]["base"]["val"]["ret"] + 1.0
    assert r64["results"]["S55"]["m8"]["fit"]["ret"] == r64["results"]["S55"]["base"]["fit"]["ret"]
    assert r64["results"]["S55"]["m8"]["val"]["ret"] == r64["results"]["S55"]["base"]["val"]["ret"]
    assert r64["results"]["S55"]["m8"]["val"]["sh"] == r64["results"]["S55"]["base"]["val"]["sh"]
    assert r64["results"]["C2_taker"]["m8"]["fit"]["ret"] == r64["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r64["results"]["C2_taker"]["m8"]["val"]["sh"] < r64["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r64["results"]["C2_maker"]["m8"]["fit"]["ret"] >= r64["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r64["results"]["C2_maker"]["m8"]["val"]["ret"] > r64["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r64["activity"]["m8"]["S55_trades"] == r64["activity"]["base"]["S55_trades"] == 107
    assert r64["activity"]["m8"]["C2_taker_trades"] < r64["activity"]["base"]["C2_taker_trades"]
    assert r64["activity"]["m8"]["C2_maker_trades"] < r64["activity"]["base"]["C2_maker_trades"]
    assert r64["activity"]["base"]["C2_taker_trades"] == 694
    assert r64["activity"]["base"]["C2_maker_trades"] == 685
    r65 = json.loads((ROOT / "c2_s55_iterate65.json").read_text())
    assert r65["flow_corr"] == 0.3
    for book, verdict in r65["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r65["results"][book]["c30"]["fit"]["ret"] >= r65["results"][book]["base"]["fit"]["ret"]
    assert r65["results"]["S55"]["c30"]["val"]["ret"] >= r65["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r65["results"]["S55"]["c30"]["val"]["sh"] >= r65["results"]["S55"]["base"]["val"]["sh"]
    assert r65["results"]["S55"]["c30"]["val"]["dd"] > r65["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r65["results"]["C2_taker"]["c30"]["val"]["ret"] < r65["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r65["results"]["C2_taker"]["c30"]["val"]["sh"] < r65["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r65["results"]["C2_taker"]["c30"]["val"]["dd"] > r65["results"]["C2_taker"]["base"]["val"]["dd"] + 1.0
    assert r65["results"]["C2_maker"]["c30"]["val"]["ret"] < r65["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r65["results"]["C2_maker"]["c30"]["val"]["sh"] < r65["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r65["activity"]["c30"]["S55_trades"] < r65["activity"]["base"]["S55_trades"]
    assert r65["activity"]["c30"]["C2_taker_trades"] < r65["activity"]["base"]["C2_taker_trades"]
    assert r65["activity"]["c30"]["C2_maker_trades"] < r65["activity"]["base"]["C2_maker_trades"]
    assert r65["activity"]["base"]["S55_trades"] == 107
    assert r65["activity"]["base"]["C2_taker_trades"] == 694
    assert r65["activity"]["base"]["C2_maker_trades"] == 685
    r66 = json.loads((ROOT / "c2_s55_iterate66.json").read_text())
    assert r66["skip_futures_open"] is True
    assert r66["verdict"]["S55"]["nominee_from_fit_and_val"] is None
    assert r66["verdict"]["C2_taker"]["nominee_from_fit_and_val"] is None
    assert r66["verdict"]["C2_maker"]["nominee_from_fit_and_val"] == "fut"
    for book, verdict in r66["verdict"].items():
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r66["results"][book]["fut"]["fit"]["ret"] >= r66["results"][book]["base"]["fit"]["ret"]
    assert r66["results"]["S55"]["fut"]["val"]["ret"] < r66["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r66["results"]["C2_taker"]["fut"]["val"]["ret"] < r66["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r66["results"]["C2_maker"]["fut"]["val"]["ret"] >= r66["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r66["results"]["C2_maker"]["fut"]["val"]["sh"] >= r66["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r66["results"]["C2_maker"]["fut"]["val"]["dd"] <= r66["results"]["C2_maker"]["base"]["val"]["dd"] + 1.0
    assert r66["results"]["C2_maker"]["fut"]["oos"]["ret"] < r66["results"]["C2_maker"]["base"]["oos"]["ret"] + 1.0
    assert r66["results"]["C2_taker"]["fut"]["fit"]["sh"] < r66["results"]["C2_taker"]["base"]["fit"]["sh"]
    assert r66["activity"]["base"]["S55_trades"] == 107
    assert r66["activity"]["base"]["C2_taker_trades"] == 694
    assert r66["activity"]["base"]["C2_maker_trades"] == 685
    r67 = json.loads((ROOT / "c2_s55_iterate67.json").read_text())
    assert r67["dip_add"] == 0.5
    for book, verdict in r67["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r67["results"][book]["d50"]["fit"]["ret"] < r67["results"][book]["base"]["fit"]["ret"]
    assert r67["results"]["S55"]["d50"]["val"]["ret"] < r67["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r67["results"]["C2_taker"]["d50"]["val"]["ret"] < r67["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r67["results"]["C2_taker"]["d50"]["val"]["sh"] < r67["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r67["results"]["C2_maker"]["d50"]["val"]["ret"] < r67["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r67["results"]["C2_maker"]["d50"]["val"]["sh"] < r67["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r67["activity"]["d50"]["S55_trades"] < r67["activity"]["base"]["S55_trades"]
    assert r67["activity"]["base"]["S55_trades"] == 107
    assert r67["activity"]["base"]["C2_taker_trades"] == 694
    assert r67["activity"]["base"]["C2_maker_trades"] == 685
    r68 = json.loads((ROOT / "c2_s55_iterate68.json").read_text())
    assert abs(r68["range_span"] - (1.0 / 3.0)) < 1e-12
    for book, verdict in r68["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r68["results"][book]["s33"]["fit"]["ret"] < r68["results"][book]["base"]["fit"]["ret"]
        assert r68["results"][book]["s33"]["val"]["ret"] < r68["results"][book]["base"]["val"]["ret"]
    assert r68["results"]["S55"]["s33"]["val"]["dd"] > r68["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r68["results"]["C2_taker"]["s33"]["val"]["ret"] < 0
    assert r68["results"]["C2_taker"]["s33"]["val"]["sh"] < 0
    assert r68["results"]["C2_maker"]["s33"]["val"]["ret"] < 0
    assert r68["results"]["C2_maker"]["s33"]["val"]["sh"] < 0
    assert r68["activity"]["s33"]["S55_trades"] < r68["activity"]["base"]["S55_trades"]
    assert r68["activity"]["base"]["S55_trades"] == 107
    assert r68["activity"]["base"]["C2_taker_trades"] == 694
    assert r68["activity"]["base"]["C2_maker_trades"] == 685
    r69 = json.loads((ROOT / "c2_s55_iterate69.json").read_text())
    assert r69["book_match"] == 0.0025
    assert r69["book_move"] == 0.01
    for book, verdict in r69["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r69["results"][book]["m25"]["fit"]["ret"] < r69["results"][book]["base"]["fit"]["ret"]
    assert r69["results"]["S55"]["m25"]["fit"]["sh"] < r69["results"]["S55"]["base"]["fit"]["sh"]
    assert r69["results"]["S55"]["m25"]["val"]["ret"] >= r69["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r69["results"]["S55"]["m25"]["val"]["sh"] >= r69["results"]["S55"]["base"]["val"]["sh"]
    assert r69["results"]["C2_taker"]["m25"]["val"]["ret"] < r69["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r69["results"]["C2_maker"]["m25"]["val"]["ret"] < r69["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r69["activity"]["m25"]["S55_skips"] > 0
    assert r69["activity"]["m25"]["S55_trades"] == r69["activity"]["base"]["S55_trades"]
    assert r69["activity"]["m25"]["C2_taker_trades"] > r69["activity"]["base"]["C2_taker_trades"]
    assert r69["activity"]["m25"]["C2_maker_trades"] > r69["activity"]["base"]["C2_maker_trades"]
    assert r69["activity"]["base"]["S55_trades"] == 107
    assert r69["activity"]["base"]["C2_taker_trades"] == 694
    assert r69["activity"]["base"]["C2_maker_trades"] == 685
    r70 = json.loads((ROOT / "c2_s55_iterate70.json").read_text())
    assert r70["thin_oi"] == 0.5
    assert r70["median_hours"] == 168
    for book, verdict in r70["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r70["results"]["S55"]["h50"]["fit"]["ret"] >= r70["results"]["S55"]["base"]["fit"]["ret"]
    assert r70["results"]["S55"]["h50"]["fit"]["sh"] >= r70["results"]["S55"]["base"]["fit"]["sh"]
    assert r70["results"]["S55"]["h50"]["val"]["ret"] >= r70["results"]["S55"]["base"]["val"]["ret"]
    assert r70["results"]["S55"]["h50"]["val"]["ret"] < r70["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r70["results"]["S55"]["h50"]["val"]["sh"] >= r70["results"]["S55"]["base"]["val"]["sh"]
    assert r70["results"]["C2_taker"]["h50"]["fit"]["ret"] >= r70["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r70["results"]["C2_taker"]["h50"]["val"]["ret"] == r70["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r70["results"]["C2_taker"]["h50"]["val"]["sh"] == r70["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r70["results"]["C2_maker"]["h50"]["fit"]["ret"] < r70["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r70["results"]["C2_maker"]["h50"]["val"]["ret"] < r70["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r70["results"]["C2_maker"]["h50"]["val"]["sh"] < r70["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r70["activity"]["h50"]["S55_skips"] > 0
    assert r70["activity"]["h50"]["S55_trades"] < r70["activity"]["base"]["S55_trades"]
    assert r70["activity"]["h50"]["C2_taker_trades"] < r70["activity"]["base"]["C2_taker_trades"]
    assert r70["activity"]["h50"]["C2_maker_trades"] < r70["activity"]["base"]["C2_maker_trades"]
    assert r70["activity"]["base"]["S55_trades"] == 107
    assert r70["activity"]["base"]["C2_taker_trades"] == 694
    assert r70["activity"]["base"]["C2_maker_trades"] == 685
    r71 = json.loads((ROOT / "c2_s55_iterate71.json").read_text())
    assert r71["oi_against"] is True
    for book, verdict in r71["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r71["results"][book]["against"]["fit"]["ret"] < r71["results"][book]["base"]["fit"]["ret"]
        assert r71["results"][book]["against"]["val"]["ret"] < r71["results"][book]["base"]["val"]["ret"]
    assert r71["results"]["S55"]["against"]["val"]["dd"] > r71["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r71["results"]["C2_taker"]["against"]["val"]["ret"] < 0
    assert r71["results"]["C2_taker"]["against"]["val"]["sh"] < 0
    assert r71["results"]["C2_maker"]["against"]["val"]["ret"] < 0
    assert r71["results"]["C2_maker"]["against"]["val"]["sh"] < 0
    assert r71["activity"]["against"]["S55_skips"] > 0
    assert r71["activity"]["against"]["S55_trades"] < r71["activity"]["base"]["S55_trades"]
    assert r71["activity"]["against"]["C2_taker_trades"] < r71["activity"]["base"]["C2_taker_trades"]
    assert r71["activity"]["against"]["C2_maker_trades"] < r71["activity"]["base"]["C2_maker_trades"]
    assert r71["activity"]["base"]["S55_trades"] == 107
    assert r71["activity"]["base"]["C2_taker_trades"] == 694
    assert r71["activity"]["base"]["C2_maker_trades"] == 685
    r72 = json.loads((ROOT / "c2_s55_iterate72.json").read_text())
    assert r72["down_beta"] == 1.0
    assert r72["beta_hours"] == 72
    assert r72["min_down_hours"] == 12
    for book, verdict in r72["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r72["results"]["S55"]["b1"]["fit"]["ret"] < r72["results"]["S55"]["base"]["fit"]["ret"]
    assert r72["results"]["S55"]["b1"]["val"]["ret"] > r72["results"]["S55"]["base"]["val"]["ret"]
    assert r72["results"]["C2_taker"]["b1"]["fit"]["ret"] >= r72["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r72["results"]["C2_taker"]["b1"]["val"]["ret"] < r72["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r72["results"]["C2_taker"]["b1"]["val"]["sh"] < r72["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r72["results"]["C2_maker"]["b1"]["fit"]["ret"] >= r72["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r72["results"]["C2_maker"]["b1"]["val"]["ret"] < r72["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r72["results"]["C2_maker"]["b1"]["val"]["sh"] < r72["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r72["activity"]["b1"]["S55_skips"] > 0
    assert r72["activity"]["b1"]["S55_trades"] < r72["activity"]["base"]["S55_trades"]
    assert r72["activity"]["b1"]["C2_taker_trades"] < r72["activity"]["base"]["C2_taker_trades"]
    assert r72["activity"]["b1"]["C2_maker_trades"] < r72["activity"]["base"]["C2_maker_trades"]
    assert r72["activity"]["base"]["S55_trades"] == 107
    assert r72["activity"]["base"]["C2_taker_trades"] == 694
    assert r72["activity"]["base"]["C2_maker_trades"] == 685
    r73 = json.loads((ROOT / "c2_s55_iterate73.json").read_text())
    assert r73["vol_hhi"] == 0.15
    assert r73["hours"] == 24
    assert r73["min_hours"] == 12
    for book, verdict in r73["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r73["results"]["S55"]["h15"]["fit"]["ret"] < r73["results"]["S55"]["base"]["fit"]["ret"]
    assert r73["results"]["S55"]["h15"]["val"]["ret"] > r73["results"]["S55"]["base"]["val"]["ret"]
    assert r73["results"]["C2_taker"]["h15"]["fit"]["ret"] < r73["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r73["results"]["C2_taker"]["h15"]["val"]["ret"] < r73["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r73["results"]["C2_taker"]["h15"]["val"]["sh"] < r73["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r73["results"]["C2_maker"]["h15"]["fit"]["ret"] < r73["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r73["results"]["C2_maker"]["h15"]["val"]["ret"] < r73["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r73["results"]["C2_maker"]["h15"]["val"]["sh"] < r73["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r73["activity"]["h15"]["S55_skips"] > 0
    assert r73["activity"]["h15"]["S55_trades"] < r73["activity"]["base"]["S55_trades"]
    assert r73["activity"]["h15"]["C2_taker_trades"] < r73["activity"]["base"]["C2_taker_trades"]
    assert r73["activity"]["h15"]["C2_maker_trades"] < r73["activity"]["base"]["C2_maker_trades"]
    assert r73["activity"]["base"]["S55_trades"] == 107
    assert r73["activity"]["base"]["C2_taker_trades"] == 694
    assert r73["activity"]["base"]["C2_maker_trades"] == 685
    r74 = json.loads((ROOT / "c2_s55_iterate74.json").read_text())
    assert r74["repeat_high"] == 3
    assert r74["recent_hours"] == 6
    assert r74["early_hours"] == 18
    assert r74["min_early"] == 12
    for book, verdict in r74["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r74["results"]["S55"]["r3"]["fit"]["ret"] < r74["results"]["S55"]["base"]["fit"]["ret"]
    assert r74["results"]["S55"]["r3"]["val"]["ret"] < 0
    assert r74["results"]["C2_taker"]["r3"]["fit"]["ret"] < r74["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r74["results"]["C2_taker"]["r3"]["val"]["ret"] < 0
    assert r74["results"]["C2_taker"]["r3"]["val"]["sh"] < 0
    assert r74["results"]["C2_maker"]["r3"]["fit"]["ret"] < r74["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r74["results"]["C2_maker"]["r3"]["val"]["ret"] < 0
    assert r74["results"]["C2_maker"]["r3"]["val"]["sh"] < 0
    assert r74["activity"]["r3"]["S55_skips"] > 0
    assert r74["activity"]["r3"]["S55_trades"] < r74["activity"]["base"]["S55_trades"]
    assert r74["activity"]["r3"]["C2_taker_trades"] < r74["activity"]["base"]["C2_taker_trades"]
    assert r74["activity"]["r3"]["C2_maker_trades"] < r74["activity"]["base"]["C2_maker_trades"]
    assert r74["activity"]["base"]["S55_trades"] == 107
    assert r74["activity"]["base"]["C2_taker_trades"] == 694
    assert r74["activity"]["base"]["C2_maker_trades"] == 685
    r75 = json.loads((ROOT / "c2_s55_iterate75.json").read_text())
    assert r75["oi_corr"] == 0.3
    assert r75["hours"] == 24
    assert r75["min_hours"] == 12
    assert r75["min_names"] == 4
    for book, verdict in r75["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r75["results"]["S55"]["c30"]["fit"]["ret"] < r75["results"]["S55"]["base"]["fit"]["ret"]
    assert r75["results"]["S55"]["c30"]["val"]["ret"] < r75["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r75["results"]["C2_taker"]["c30"]["fit"]["ret"] < r75["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r75["results"]["C2_taker"]["c30"]["val"]["ret"] < r75["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r75["results"]["C2_taker"]["c30"]["val"]["sh"] < r75["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r75["results"]["C2_maker"]["c30"]["fit"]["ret"] < r75["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r75["results"]["C2_maker"]["c30"]["val"]["ret"] < r75["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r75["results"]["C2_maker"]["c30"]["val"]["sh"] < r75["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r75["activity"]["c30"]["S55_skips"] > 0
    assert r75["activity"]["c30"]["S55_trades"] < r75["activity"]["base"]["S55_trades"]
    assert r75["activity"]["c30"]["C2_taker_trades"] < r75["activity"]["base"]["C2_taker_trades"]
    assert r75["activity"]["c30"]["C2_maker_trades"] < r75["activity"]["base"]["C2_maker_trades"]
    assert r75["activity"]["base"]["S55_trades"] == 107
    assert r75["activity"]["base"]["C2_taker_trades"] == 694
    assert r75["activity"]["base"]["C2_maker_trades"] == 685
    r76 = json.loads((ROOT / "c2_s55_iterate76.json").read_text())
    assert r76["book_clock"] == 0.60
    assert r76["hours"] == 24
    assert r76["min_hours"] == 12
    assert r76["min_names"] == 4
    for book, verdict in r76["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r76["results"]["S55"]["k60"]["fit"]["ret"] < r76["results"]["S55"]["base"]["fit"]["ret"]
    assert r76["results"]["S55"]["k60"]["val"]["ret"] > r76["results"]["S55"]["base"]["val"]["ret"]
    assert r76["results"]["C2_taker"]["k60"]["fit"]["ret"] < r76["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r76["results"]["C2_taker"]["k60"]["val"]["ret"] < r76["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r76["results"]["C2_taker"]["k60"]["val"]["sh"] < r76["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r76["results"]["C2_maker"]["k60"]["fit"]["ret"] < r76["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r76["results"]["C2_maker"]["k60"]["val"]["ret"] < 0
    assert r76["results"]["C2_maker"]["k60"]["val"]["sh"] < 0
    assert r76["activity"]["k60"]["S55_skips"] > 0
    assert r76["activity"]["k60"]["S55_trades"] < r76["activity"]["base"]["S55_trades"]
    assert r76["activity"]["k60"]["C2_taker_trades"] < r76["activity"]["base"]["C2_taker_trades"]
    assert r76["activity"]["k60"]["C2_maker_trades"] < r76["activity"]["base"]["C2_maker_trades"]
    assert r76["activity"]["base"]["S55_trades"] == 107
    assert r76["activity"]["base"]["C2_taker_trades"] == 694
    assert r76["activity"]["base"]["C2_maker_trades"] == 685
    r77 = json.loads((ROOT / "c2_s55_iterate77.json").read_text())
    assert r77["vol_peak"] == 6
    assert r77["hours"] == 24
    assert r77["min_hours"] == 12
    for book, verdict in r77["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r77["results"]["S55"]["p6"]["fit"]["ret"] > r77["results"]["S55"]["base"]["fit"]["ret"]
    assert r77["results"]["S55"]["p6"]["val"]["ret"] < 0
    assert r77["results"]["C2_taker"]["p6"]["fit"]["ret"] < r77["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r77["results"]["C2_taker"]["p6"]["val"]["ret"] < r77["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r77["results"]["C2_maker"]["p6"]["fit"]["ret"] < r77["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r77["results"]["C2_maker"]["p6"]["val"]["ret"] > r77["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r77["results"]["C2_maker"]["p6"]["val"]["sh"] > r77["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r77["activity"]["p6"]["S55_skips"] > 0
    assert r77["activity"]["p6"]["S55_trades"] < r77["activity"]["base"]["S55_trades"]
    assert r77["activity"]["p6"]["C2_taker_trades"] < r77["activity"]["base"]["C2_taker_trades"]
    assert r77["activity"]["p6"]["C2_maker_trades"] < r77["activity"]["base"]["C2_maker_trades"]
    assert r77["activity"]["base"]["S55_trades"] == 107
    assert r77["activity"]["base"]["C2_taker_trades"] == 694
    assert r77["activity"]["base"]["C2_maker_trades"] == 685
    r78 = json.loads((ROOT / "c2_s55_iterate78.json").read_text())
    assert r78["oi_peak"] == 6
    assert r78["hours"] == 24
    assert r78["min_hours"] == 12
    for book, verdict in r78["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r78["results"]["S55"]["o6"]["fit"]["ret"] > r78["results"]["S55"]["base"]["fit"]["ret"]
    assert r78["results"]["S55"]["o6"]["val"]["ret"] < 0
    assert r78["results"]["C2_taker"]["o6"]["fit"]["ret"] > r78["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r78["results"]["C2_taker"]["o6"]["val"]["ret"] < r78["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r78["results"]["C2_taker"]["o6"]["val"]["sh"] < r78["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r78["results"]["C2_maker"]["o6"]["fit"]["ret"] > r78["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r78["results"]["C2_maker"]["o6"]["val"]["ret"] < 0
    assert r78["activity"]["o6"]["S55_skips"] > 0
    assert r78["activity"]["o6"]["S55_trades"] < r78["activity"]["base"]["S55_trades"]
    assert r78["activity"]["o6"]["C2_taker_trades"] < r78["activity"]["base"]["C2_taker_trades"]
    assert r78["activity"]["o6"]["C2_maker_trades"] < r78["activity"]["base"]["C2_maker_trades"]
    assert r78["activity"]["base"]["S55_trades"] == 107
    assert r78["activity"]["base"]["C2_taker_trades"] == 694
    assert r78["activity"]["base"]["C2_maker_trades"] == 685
    r79 = json.loads((ROOT / "c2_s55_iterate79.json").read_text())
    assert r79["quiet_extreme"] is True
    assert r79["min_hours"] == 12
    for book, verdict in r79["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r79["results"]["S55"]["qh"]["fit"]["ret"] > r79["results"]["S55"]["base"]["fit"]["ret"]
    assert r79["results"]["S55"]["qh"]["val"]["ret"] < 0
    assert r79["results"]["C2_taker"]["qh"]["fit"]["ret"] > r79["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r79["results"]["C2_taker"]["qh"]["val"]["ret"] < r79["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r79["results"]["C2_taker"]["qh"]["val"]["sh"] < r79["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r79["results"]["C2_maker"]["qh"]["fit"]["ret"] < r79["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r79["activity"]["qh"]["S55_skips"] > 0
    assert r79["activity"]["qh"]["S55_trades"] == r79["activity"]["base"]["S55_trades"]
    assert r79["activity"]["qh"]["C2_taker_trades"] < r79["activity"]["base"]["C2_taker_trades"]
    assert r79["activity"]["qh"]["C2_maker_trades"] < r79["activity"]["base"]["C2_maker_trades"]
    assert r79["activity"]["base"]["S55_trades"] == 107
    assert r79["activity"]["base"]["C2_taker_trades"] == 694
    assert r79["activity"]["base"]["C2_maker_trades"] == 685
    r80 = json.loads((ROOT / "c2_s55_iterate80.json").read_text())
    assert r80["wide_extreme"] is True
    assert r80["min_hours"] == 12
    for book, verdict in r80["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r80["results"]["S55"]["wq"]["fit"]["ret"] < r80["results"]["S55"]["base"]["fit"]["ret"]
    assert r80["results"]["S55"]["wq"]["val"]["ret"] < 0
    assert r80["results"]["C2_taker"]["wq"]["fit"]["ret"] < r80["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r80["results"]["C2_taker"]["wq"]["val"]["ret"] < r80["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r80["results"]["C2_taker"]["wq"]["val"]["sh"] < r80["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r80["results"]["C2_maker"]["wq"]["fit"]["ret"] < r80["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r80["results"]["C2_maker"]["wq"]["val"]["ret"] < 0
    assert r80["activity"]["wq"]["S55_skips"] > 0
    assert r80["activity"]["wq"]["S55_trades"] < r80["activity"]["base"]["S55_trades"]
    assert r80["activity"]["wq"]["C2_taker_trades"] < r80["activity"]["base"]["C2_taker_trades"]
    assert r80["activity"]["wq"]["C2_maker_trades"] < r80["activity"]["base"]["C2_maker_trades"]
    assert r80["activity"]["base"]["S55_trades"] == 107
    assert r80["activity"]["base"]["C2_taker_trades"] == 694
    assert r80["activity"]["base"]["C2_maker_trades"] == 685
    r81 = json.loads((ROOT / "c2_s55_iterate81.json").read_text())
    assert r81["late_range"] == 0.5
    assert r81["hours"] == 6
    assert r81["day_hours"] == 24
    assert r81["min_hours"] == 12
    for book, verdict in r81["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r81["results"]["S55"]["lr"]["fit"]["ret"] < r81["results"]["S55"]["base"]["fit"]["ret"]
    assert r81["results"]["S55"]["lr"]["val"]["ret"] < 0
    assert r81["results"]["C2_taker"]["lr"]["fit"]["ret"] < r81["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r81["results"]["C2_taker"]["lr"]["val"]["ret"] < 0
    assert r81["results"]["C2_taker"]["lr"]["val"]["sh"] < r81["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r81["results"]["C2_maker"]["lr"]["fit"]["ret"] < r81["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r81["results"]["C2_maker"]["lr"]["val"]["ret"] < 0
    assert r81["activity"]["lr"]["S55_skips"] > 0
    assert r81["activity"]["lr"]["S55_trades"] < r81["activity"]["base"]["S55_trades"]
    assert r81["activity"]["lr"]["C2_taker_trades"] < r81["activity"]["base"]["C2_taker_trades"]
    assert r81["activity"]["lr"]["C2_maker_trades"] < r81["activity"]["base"]["C2_maker_trades"]
    assert r81["activity"]["base"]["S55_trades"] == 107
    assert r81["activity"]["base"]["C2_taker_trades"] == 694
    assert r81["activity"]["base"]["C2_maker_trades"] == 685
    r82 = json.loads((ROOT / "c2_s55_iterate82.json").read_text())
    assert r82["hour_count"] == 16
    assert r82["day_hours"] == 24
    assert r82["min_hours"] == 18
    for book, verdict in r82["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r82["results"]["S55"]["hc"]["fit"]["ret"] > r82["results"]["S55"]["base"]["fit"]["ret"]
    assert r82["results"]["S55"]["hc"]["val"]["ret"] < 0
    assert r82["results"]["C2_taker"]["hc"]["fit"]["ret"] > r82["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r82["results"]["C2_taker"]["hc"]["val"]["ret"] < r82["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r82["results"]["C2_taker"]["hc"]["val"]["sh"] < r82["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r82["results"]["C2_maker"]["hc"]["fit"]["ret"] > r82["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r82["results"]["C2_maker"]["hc"]["val"]["ret"] < 0
    assert r82["activity"]["hc"]["S55_skips"] > 0
    assert r82["activity"]["hc"]["S55_trades"] < r82["activity"]["base"]["S55_trades"]
    assert r82["activity"]["hc"]["C2_taker_trades"] < r82["activity"]["base"]["C2_taker_trades"]
    assert r82["activity"]["hc"]["C2_maker_trades"] < r82["activity"]["base"]["C2_maker_trades"]
    assert r82["activity"]["base"]["S55_trades"] == 107
    assert r82["activity"]["base"]["C2_taker_trades"] == 694
    assert r82["activity"]["base"]["C2_maker_trades"] == 685
    r83 = json.loads((ROOT / "c2_s55_iterate83.json").read_text())
    assert r83["slow_half"] == 12
    for book, verdict in r83["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r83["results"]["S55"]["sl"]["fit"]["ret"] < r83["results"]["S55"]["base"]["fit"]["ret"]
    assert r83["results"]["S55"]["sl"]["val"]["ret"] < 0
    assert r83["results"]["C2_taker"]["sl"]["fit"]["ret"] < r83["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r83["results"]["C2_taker"]["sl"]["val"]["ret"] < 0
    assert r83["results"]["C2_taker"]["sl"]["val"]["sh"] < r83["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r83["results"]["C2_maker"]["sl"]["fit"]["ret"] < r83["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r83["results"]["C2_maker"]["sl"]["val"]["ret"] < 0
    assert r83["activity"]["sl"]["S55_skips"] > 0
    assert r83["activity"]["sl"]["S55_trades"] < r83["activity"]["base"]["S55_trades"]
    assert r83["activity"]["sl"]["C2_taker_trades"] < r83["activity"]["base"]["C2_taker_trades"]
    assert r83["activity"]["sl"]["C2_maker_trades"] < r83["activity"]["base"]["C2_maker_trades"]
    assert r83["activity"]["base"]["S55_trades"] == 107
    assert r83["activity"]["base"]["C2_taker_trades"] == 694
    assert r83["activity"]["base"]["C2_maker_trades"] == 685
    r84 = json.loads((ROOT / "c2_s55_iterate84.json").read_text())
    assert r84["oi_flip"] == 12
    assert r84["verdict"]["S55"]["nominee_from_fit_and_val"] == "gv"
    assert r84["verdict"]["S55"]["meaningful_oos_change"] is True
    assert r84["verdict"]["C2_taker"]["nominee_from_fit_and_val"] is None
    assert r84["verdict"]["C2_maker"]["nominee_from_fit_and_val"] is None
    assert r84["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r84["verdict"]["C2_maker"]["meaningful_oos_change"] is False
    s55b, s55g = r84["results"]["S55"]["base"], r84["results"]["S55"]["gv"]
    assert s55g["fit"]["ret"] > s55b["fit"]["ret"]
    assert s55g["val"]["ret"] >= s55b["val"]["ret"] + 1.0
    assert s55g["val"]["sh"] >= s55b["val"]["sh"]
    assert s55g["val"]["dd"] <= s55b["val"]["dd"] + 1.0
    assert s55g["oos"]["ret"] >= s55b["oos"]["ret"] + 1.0
    assert s55g["oos"]["sh"] >= s55b["oos"]["sh"]
    assert s55g["oos"]["dd"] <= s55b["oos"]["dd"] + 1.0
    tk_b, tk = r84["results"]["C2_taker"]["base"], r84["results"]["C2_taker"]["gv"]
    mk_b, mk = r84["results"]["C2_maker"]["base"], r84["results"]["C2_maker"]["gv"]
    assert tk["fit"]["ret"] > tk_b["fit"]["ret"]
    assert tk["val"]["ret"] < tk_b["val"]["ret"] + 1.0
    assert mk["fit"]["ret"] > mk_b["fit"]["ret"]
    assert mk["val"]["ret"] < mk_b["val"]["ret"]
    assert mk["val"]["sh"] < mk_b["val"]["sh"]
    assert r84["activity"]["gv"]["S55_skips"] > 0
    assert r84["activity"]["gv"]["S55_trades"] == r84["activity"]["base"]["S55_trades"]
    assert r84["activity"]["gv"]["C2_taker_trades"] < r84["activity"]["base"]["C2_taker_trades"]
    assert r84["activity"]["gv"]["C2_maker_trades"] < r84["activity"]["base"]["C2_maker_trades"]
    assert r84["activity"]["base"]["S55_trades"] == 107
    assert r84["activity"]["base"]["C2_taker_trades"] == 694
    assert r84["activity"]["base"]["C2_maker_trades"] == 685
    r85 = json.loads((ROOT / "c2_s55_iterate85.json").read_text())
    assert r85["prior_flip"] is True
    for book, verdict in r85["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r85["results"]["S55"]["pd"]["fit"]["ret"] < r85["results"]["S55"]["base"]["fit"]["ret"]
    assert r85["results"]["S55"]["pd"]["val"]["dd"] > r85["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r85["results"]["C2_taker"]["pd"]["fit"]["ret"] < r85["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r85["results"]["C2_taker"]["pd"]["val"]["ret"] < 0
    assert r85["results"]["C2_maker"]["pd"]["fit"]["ret"] < r85["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r85["results"]["C2_maker"]["pd"]["val"]["ret"] < 0
    assert r85["activity"]["pd"]["S55_skips"] > 0
    assert r85["activity"]["pd"]["S55_trades"] < r85["activity"]["base"]["S55_trades"]
    assert r85["activity"]["pd"]["C2_taker_trades"] < r85["activity"]["base"]["C2_taker_trades"]
    assert r85["activity"]["pd"]["C2_maker_trades"] < r85["activity"]["base"]["C2_maker_trades"]
    assert r85["activity"]["base"]["S55_trades"] == 107
    assert r85["activity"]["base"]["C2_taker_trades"] == 694
    assert r85["activity"]["base"]["C2_maker_trades"] == 685
    r86 = json.loads((ROOT / "c2_s55_iterate86.json").read_text())
    assert r86["oi_peak_sign"] is True
    assert r86["min_hours"] == 12
    for book, verdict in r86["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r86["results"]["S55"]["ps"]["fit"]["ret"] > r86["results"]["S55"]["base"]["fit"]["ret"]
    assert r86["results"]["S55"]["ps"]["val"]["ret"] < 0
    assert r86["results"]["C2_taker"]["ps"]["fit"]["ret"] > r86["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r86["results"]["C2_taker"]["ps"]["val"]["ret"] < r86["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r86["results"]["C2_taker"]["ps"]["val"]["sh"] < r86["results"]["C2_taker"]["base"]["val"]["sh"]
    assert r86["results"]["C2_maker"]["ps"]["fit"]["ret"] > r86["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r86["results"]["C2_maker"]["ps"]["val"]["ret"] < r86["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r86["results"]["C2_maker"]["ps"]["val"]["sh"] < r86["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r86["activity"]["ps"]["S55_skips"] > 0
    assert r86["activity"]["ps"]["S55_trades"] < r86["activity"]["base"]["S55_trades"]
    assert r86["activity"]["ps"]["C2_taker_trades"] < r86["activity"]["base"]["C2_taker_trades"]
    assert r86["activity"]["ps"]["C2_maker_trades"] < r86["activity"]["base"]["C2_maker_trades"]
    assert r86["activity"]["base"]["S55_trades"] == 107
    assert r86["activity"]["base"]["C2_taker_trades"] == 694
    assert r86["activity"]["base"]["C2_maker_trades"] == 685
    r87 = json.loads((ROOT / "c2_s55_iterate87.json").read_text())
    assert r87["book_share"] is True
    assert r87["min_names"] == 6
    for book, verdict in r87["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r87["results"]["S55"]["bs"]["fit"]["ret"] > r87["results"]["S55"]["base"]["fit"]["ret"]
    assert r87["results"]["S55"]["bs"]["val"]["ret"] < r87["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r87["results"]["S55"]["bs"]["val"]["dd"] > r87["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r87["results"]["C2_taker"]["bs"]["fit"]["ret"] < r87["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r87["results"]["C2_taker"]["bs"]["val"]["ret"] < r87["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r87["results"]["C2_maker"]["bs"]["fit"]["ret"] < r87["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r87["results"]["C2_maker"]["bs"]["val"]["ret"] < 0
    assert r87["activity"]["bs"]["S55_skips"] > 0
    assert r87["activity"]["bs"]["S55_trades"] < r87["activity"]["base"]["S55_trades"]
    assert r87["activity"]["bs"]["C2_taker_trades"] < r87["activity"]["base"]["C2_taker_trades"]
    assert r87["activity"]["bs"]["C2_maker_trades"] < r87["activity"]["base"]["C2_maker_trades"]
    assert r87["activity"]["base"]["S55_trades"] == 107
    assert r87["activity"]["base"]["C2_taker_trades"] == 694
    assert r87["activity"]["base"]["C2_maker_trades"] == 685
    r88 = json.loads((ROOT / "c2_s55_iterate88.json").read_text())
    assert r88["extreme_gap"] == 18
    assert r88["min_hours"] == 12
    for book, verdict in r88["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r88["results"]["S55"]["eg"]["fit"]["ret"] < r88["results"]["S55"]["base"]["fit"]["ret"]
    assert r88["results"]["C2_taker"]["eg"]["fit"]["ret"] < r88["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r88["results"]["C2_maker"]["eg"]["fit"]["ret"] < r88["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r88["results"]["S55"]["eg"]["val"]["ret"] < 0
    assert r88["results"]["C2_taker"]["eg"]["val"]["ret"] < 0
    assert r88["results"]["C2_maker"]["eg"]["val"]["ret"] < 0
    assert r88["activity"]["eg"]["S55_skips"] > 0
    assert r88["activity"]["eg"]["S55_trades"] < r88["activity"]["base"]["S55_trades"]
    assert r88["activity"]["eg"]["C2_taker_trades"] < r88["activity"]["base"]["C2_taker_trades"]
    assert r88["activity"]["eg"]["C2_maker_trades"] < r88["activity"]["base"]["C2_maker_trades"]
    assert r88["activity"]["base"]["S55_trades"] == 107
    assert r88["activity"]["base"]["C2_taker_trades"] == 694
    assert r88["activity"]["base"]["C2_maker_trades"] == 685
    r89 = json.loads((ROOT / "c2_s55_iterate89.json").read_text())
    assert r89["oi_now"] is True
    assert r89["min_hours"] == 12
    for book, verdict in r89["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r89["results"]["S55"]["nw"]["fit"]["ret"] < r89["results"]["S55"]["base"]["fit"]["ret"]
    assert r89["results"]["C2_taker"]["nw"]["fit"]["ret"] < r89["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r89["results"]["C2_maker"]["nw"]["fit"]["ret"] < r89["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r89["results"]["S55"]["nw"]["val"]["ret"] > r89["results"]["S55"]["base"]["val"]["ret"]
    assert r89["activity"]["nw"]["S55_skips"] > 0
    assert r89["activity"]["nw"]["S55_trades"] == r89["activity"]["base"]["S55_trades"]
    assert r89["activity"]["nw"]["C2_taker_trades"] < r89["activity"]["base"]["C2_taker_trades"]
    assert r89["activity"]["nw"]["C2_maker_trades"] < r89["activity"]["base"]["C2_maker_trades"]
    assert r89["activity"]["base"]["S55_trades"] == 107
    assert r89["activity"]["base"]["C2_taker_trades"] == 694
    assert r89["activity"]["base"]["C2_maker_trades"] == 685
    r90 = json.loads((ROOT / "c2_s55_iterate90.json").read_text())
    assert r90["vol_rank"] == 3
    assert r90["min_names"] == 6
    assert r90["verdict"]["S55"]["nominee_from_fit_and_val"] == "vr"
    assert r90["verdict"]["S55"]["meaningful_oos_change"] is False
    assert r90["verdict"]["C2_taker"]["nominee_from_fit_and_val"] is None
    assert r90["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r90["verdict"]["C2_maker"]["nominee_from_fit_and_val"] == "vr"
    assert r90["verdict"]["C2_maker"]["meaningful_oos_change"] is True
    assert r90["results"]["S55"]["vr"]["fit"]["ret"] > r90["results"]["S55"]["base"]["fit"]["ret"]
    assert r90["results"]["S55"]["vr"]["val"]["ret"] >= r90["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r90["results"]["S55"]["vr"]["val"]["sh"] >= r90["results"]["S55"]["base"]["val"]["sh"]
    assert r90["results"]["S55"]["vr"]["val"]["dd"] <= r90["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r90["results"]["S55"]["vr"]["oos"]["ret"] < r90["results"]["S55"]["base"]["oos"]["ret"] + 1.0
    assert r90["results"]["S55"]["vr"]["oos"]["sh"] < r90["results"]["S55"]["base"]["oos"]["sh"]
    assert r90["results"]["C2_taker"]["vr"]["fit"]["ret"] >= r90["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r90["results"]["C2_taker"]["vr"]["val"]["ret"] < r90["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r90["results"]["C2_maker"]["vr"]["fit"]["ret"] >= r90["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r90["results"]["C2_maker"]["vr"]["val"]["ret"] >= r90["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r90["results"]["C2_maker"]["vr"]["val"]["sh"] >= r90["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r90["results"]["C2_maker"]["vr"]["val"]["dd"] <= r90["results"]["C2_maker"]["base"]["val"]["dd"] + 1.0
    assert r90["results"]["C2_maker"]["vr"]["oos"]["ret"] >= r90["results"]["C2_maker"]["base"]["oos"]["ret"] + 1.0
    assert r90["results"]["C2_maker"]["vr"]["oos"]["sh"] >= r90["results"]["C2_maker"]["base"]["oos"]["sh"]
    assert r90["results"]["C2_maker"]["vr"]["oos"]["dd"] <= r90["results"]["C2_maker"]["base"]["oos"]["dd"] + 1.0
    assert r90["activity"]["vr"]["S55_skips"] > 0
    assert r90["activity"]["vr"]["S55_trades"] < r90["activity"]["base"]["S55_trades"]
    assert r90["activity"]["vr"]["C2_taker_trades"] == r90["activity"]["base"]["C2_taker_trades"]
    assert r90["activity"]["vr"]["C2_maker_trades"] > r90["activity"]["base"]["C2_maker_trades"]
    assert r90["activity"]["base"]["S55_trades"] == 107
    assert r90["activity"]["base"]["C2_taker_trades"] == 694
    assert r90["activity"]["base"]["C2_maker_trades"] == 685
    r91 = json.loads((ROOT / "c2_s55_iterate91.json").read_text())
    assert r91["half_back"] is True
    for book, verdict in r91["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r91["results"]["S55"]["hb"]["fit"]["ret"] < r91["results"]["S55"]["base"]["fit"]["ret"]
    assert r91["results"]["C2_taker"]["hb"]["fit"]["ret"] < r91["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r91["results"]["C2_maker"]["hb"]["fit"]["ret"] < r91["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r91["activity"]["hb"]["S55_skips"] > 0
    assert r91["activity"]["hb"]["S55_trades"] < r91["activity"]["base"]["S55_trades"]
    assert r91["activity"]["hb"]["C2_taker_trades"] > r91["activity"]["base"]["C2_taker_trades"]
    assert r91["activity"]["hb"]["C2_maker_trades"] > r91["activity"]["base"]["C2_maker_trades"]
    assert r91["activity"]["base"]["S55_trades"] == 107
    assert r91["activity"]["base"]["C2_taker_trades"] == 694
    assert r91["activity"]["base"]["C2_maker_trades"] == 685
    r92 = json.loads((ROOT / "c2_s55_iterate92.json").read_text())
    assert r92["quiet_range"] is True
    assert r92["min_hours"] == 12
    for book, verdict in r92["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r92["results"]["S55"]["qr"]["fit"]["ret"] < r92["results"]["S55"]["base"]["fit"]["ret"]
    assert r92["results"]["C2_taker"]["qr"]["fit"]["ret"] < r92["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r92["results"]["C2_maker"]["qr"]["fit"]["ret"] < r92["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r92["results"]["C2_taker"]["qr"]["val"]["ret"] > r92["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r92["activity"]["qr"]["S55_skips"] > 0
    assert r92["activity"]["qr"]["S55_trades"] < r92["activity"]["base"]["S55_trades"]
    assert r92["activity"]["qr"]["C2_taker_trades"] < r92["activity"]["base"]["C2_taker_trades"]
    assert r92["activity"]["qr"]["C2_maker_trades"] < r92["activity"]["base"]["C2_maker_trades"]
    assert r92["activity"]["base"]["S55_trades"] == 107
    assert r92["activity"]["base"]["C2_taker_trades"] == 694
    assert r92["activity"]["base"]["C2_maker_trades"] == 685
    r93 = json.loads((ROOT / "c2_s55_iterate93.json").read_text())
    assert r93["other_move"] == 0.03
    assert r93["min_names"] == 6
    for book, verdict in r93["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r93["results"]["S55"]["om"]["fit"]["ret"] < r93["results"]["S55"]["base"]["fit"]["ret"]
    assert r93["results"]["S55"]["om"]["val"]["ret"] > r93["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r93["results"]["C2_taker"]["om"]["fit"]["ret"] < r93["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r93["results"]["C2_maker"]["om"]["fit"]["ret"] < r93["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r93["activity"]["om"]["S55_skips"] > 0
    assert r93["activity"]["om"]["S55_trades"] == r93["activity"]["base"]["S55_trades"]
    assert r93["activity"]["om"]["C2_taker_trades"] < r93["activity"]["base"]["C2_taker_trades"]
    assert r93["activity"]["om"]["C2_maker_trades"] > r93["activity"]["base"]["C2_maker_trades"]
    assert r93["activity"]["base"]["S55_trades"] == 107
    assert r93["activity"]["base"]["C2_taker_trades"] == 694
    assert r93["activity"]["base"]["C2_maker_trades"] == 685
    r94 = json.loads((ROOT / "c2_s55_iterate94.json").read_text())
    assert r94["us_morning"] is True
    assert r94["hours_utc"] == [13, 14, 15, 16]
    for book, verdict in r94["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r94["results"]["S55"]["am"]["fit"]["ret"] < r94["results"]["S55"]["base"]["fit"]["ret"]
    assert r94["results"]["C2_taker"]["am"]["fit"]["ret"] < r94["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r94["results"]["C2_maker"]["am"]["fit"]["ret"] < r94["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r94["activity"]["am"]["S55_skips"] > 0
    assert r94["activity"]["am"]["S55_trades"] < r94["activity"]["base"]["S55_trades"]
    assert r94["activity"]["am"]["C2_taker_trades"] < r94["activity"]["base"]["C2_taker_trades"]
    assert r94["activity"]["am"]["C2_maker_trades"] < r94["activity"]["base"]["C2_maker_trades"]
    assert r94["activity"]["base"]["S55_trades"] == 107
    assert r94["activity"]["base"]["C2_taker_trades"] == 694
    assert r94["activity"]["base"]["C2_maker_trades"] == 685
    r95 = json.loads((ROOT / "c2_s55_iterate95.json").read_text())
    assert r95["oi_dip"] is True
    for book, verdict in r95["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r95["results"]["S55"]["od"]["fit"]["ret"] > r95["results"]["S55"]["base"]["fit"]["ret"]
    assert r95["results"]["S55"]["od"]["val"]["ret"] < r95["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r95["results"]["C2_taker"]["od"]["fit"]["ret"] > r95["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r95["results"]["C2_taker"]["od"]["val"]["ret"] < r95["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r95["results"]["C2_maker"]["od"]["fit"]["ret"] > r95["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r95["results"]["C2_maker"]["od"]["val"]["ret"] < r95["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r95["activity"]["od"]["S55_skips"] > 0
    assert r95["activity"]["od"]["S55_trades"] < r95["activity"]["base"]["S55_trades"]
    assert r95["activity"]["od"]["C2_taker_trades"] < r95["activity"]["base"]["C2_taker_trades"]
    assert r95["activity"]["od"]["C2_maker_trades"] > r95["activity"]["base"]["C2_maker_trades"]
    assert r95["activity"]["base"]["S55_trades"] == 107
    assert r95["activity"]["base"]["C2_taker_trades"] == 694
    assert r95["activity"]["base"]["C2_maker_trades"] == 685
    r96 = json.loads((ROOT / "c2_s55_iterate96.json").read_text())
    assert r96["oi_lead"] is True
    assert r96["min_names"] == 6
    for book, verdict in r96["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r96["results"]["S55"]["ol"]["fit"]["ret"] < r96["results"]["S55"]["base"]["fit"]["ret"]
    assert r96["results"]["C2_taker"]["ol"]["fit"]["ret"] < r96["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r96["results"]["C2_maker"]["ol"]["fit"]["ret"] < r96["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r96["results"]["S55"]["ol"]["val"]["ret"] < 0
    assert r96["results"]["C2_maker"]["ol"]["val"]["ret"] < 0
    assert r96["activity"]["ol"]["S55_skips"] > 0
    assert r96["activity"]["ol"]["S55_trades"] < r96["activity"]["base"]["S55_trades"]
    assert r96["activity"]["ol"]["C2_taker_trades"] < r96["activity"]["base"]["C2_taker_trades"]
    assert r96["activity"]["ol"]["C2_maker_trades"] > r96["activity"]["base"]["C2_maker_trades"]
    assert r96["activity"]["base"]["S55_trades"] == 107
    assert r96["activity"]["base"]["C2_taker_trades"] == 694
    assert r96["activity"]["base"]["C2_maker_trades"] == 685
    r97 = json.loads((ROOT / "c2_s55_iterate97.json").read_text())
    assert r97["reject_wick"] is True
    for book, verdict in r97["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r97["results"]["S55"]["wk"]["fit"]["ret"] < r97["results"]["S55"]["base"]["fit"]["ret"]
    assert r97["results"]["S55"]["wk"]["val"]["ret"] > r97["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r97["results"]["C2_taker"]["wk"]["fit"]["ret"] < r97["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r97["results"]["C2_maker"]["wk"]["fit"]["ret"] < r97["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r97["activity"]["wk"]["S55_skips"] > 0
    assert r97["activity"]["wk"]["S55_trades"] == r97["activity"]["base"]["S55_trades"]
    assert r97["activity"]["wk"]["C2_taker_trades"] < r97["activity"]["base"]["C2_taker_trades"]
    assert r97["activity"]["wk"]["C2_maker_trades"] < r97["activity"]["base"]["C2_maker_trades"]
    assert r97["activity"]["base"]["S55_trades"] == 107
    assert r97["activity"]["base"]["C2_taker_trades"] == 694
    assert r97["activity"]["base"]["C2_maker_trades"] == 685
    r98 = json.loads((ROOT / "c2_s55_iterate98.json").read_text())
    assert r98["quiet_hour"] is True
    assert r98["min_hours"] == 12
    assert r98["verdict"]["S55"]["nominee_from_fit_and_val"] == "qh"
    assert r98["verdict"]["S55"]["meaningful_oos_change"] is False
    assert r98["verdict"]["C2_taker"]["nominee_from_fit_and_val"] is None
    assert r98["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r98["verdict"]["C2_maker"]["nominee_from_fit_and_val"] is None
    assert r98["verdict"]["C2_maker"]["meaningful_oos_change"] is False
    assert r98["results"]["S55"]["qh"]["fit"]["ret"] > r98["results"]["S55"]["base"]["fit"]["ret"]
    assert r98["results"]["S55"]["qh"]["val"]["ret"] >= r98["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r98["results"]["S55"]["qh"]["val"]["sh"] >= r98["results"]["S55"]["base"]["val"]["sh"]
    assert r98["results"]["S55"]["qh"]["val"]["dd"] <= r98["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r98["results"]["S55"]["qh"]["oos"]["ret"] < r98["results"]["S55"]["base"]["oos"]["ret"] + 1.0
    assert r98["results"]["S55"]["qh"]["oos"]["sh"] < r98["results"]["S55"]["base"]["oos"]["sh"]
    assert r98["results"]["C2_taker"]["qh"]["fit"]["ret"] > r98["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r98["results"]["C2_taker"]["qh"]["val"]["ret"] < r98["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r98["results"]["C2_maker"]["qh"]["fit"]["ret"] > r98["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r98["results"]["C2_maker"]["qh"]["val"]["ret"] < r98["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r98["activity"]["qh"]["S55_skips"] > 0
    assert r98["activity"]["qh"]["S55_trades"] < r98["activity"]["base"]["S55_trades"]
    assert r98["activity"]["qh"]["C2_taker_trades"] < r98["activity"]["base"]["C2_taker_trades"]
    assert r98["activity"]["qh"]["C2_maker_trades"] < r98["activity"]["base"]["C2_maker_trades"]
    assert r98["activity"]["base"]["S55_trades"] == 107
    assert r98["activity"]["base"]["C2_taker_trades"] == 694
    assert r98["activity"]["base"]["C2_maker_trades"] == 685
    r99 = json.loads((ROOT / "c2_s55_iterate99.json").read_text())
    assert r99["vol_slow"] is True
    assert r99["block_hours"] == 4
    assert r99["min_hours"] == 3
    assert r99["verdict"]["S55"]["nominee_from_fit_and_val"] is None
    assert r99["verdict"]["S55"]["meaningful_oos_change"] is False
    assert r99["verdict"]["C2_taker"]["nominee_from_fit_and_val"] is None
    assert r99["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r99["verdict"]["C2_maker"]["nominee_from_fit_and_val"] == "vs"
    assert r99["verdict"]["C2_maker"]["meaningful_oos_change"] is False
    assert r99["results"]["S55"]["vs"]["fit"]["ret"] > r99["results"]["S55"]["base"]["fit"]["ret"]
    assert r99["results"]["S55"]["vs"]["val"]["ret"] < r99["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r99["results"]["C2_taker"]["vs"]["fit"]["ret"] > r99["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r99["results"]["C2_taker"]["vs"]["val"]["ret"] < r99["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r99["results"]["C2_maker"]["vs"]["fit"]["ret"] > r99["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r99["results"]["C2_maker"]["vs"]["val"]["ret"] >= r99["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r99["results"]["C2_maker"]["vs"]["val"]["sh"] >= r99["results"]["C2_maker"]["base"]["val"]["sh"]
    assert r99["results"]["C2_maker"]["vs"]["val"]["dd"] <= r99["results"]["C2_maker"]["base"]["val"]["dd"] + 1.0
    assert r99["results"]["C2_maker"]["vs"]["oos"]["ret"] < r99["results"]["C2_maker"]["base"]["oos"]["ret"] + 1.0
    assert r99["results"]["C2_maker"]["vs"]["oos"]["sh"] < r99["results"]["C2_maker"]["base"]["oos"]["sh"]
    assert r99["activity"]["vs"]["S55_skips"] > 0
    assert r99["activity"]["vs"]["S55_trades"] < r99["activity"]["base"]["S55_trades"]
    assert r99["activity"]["vs"]["C2_taker_trades"] > r99["activity"]["base"]["C2_taker_trades"]
    assert r99["activity"]["vs"]["C2_maker_trades"] > r99["activity"]["base"]["C2_maker_trades"]
    assert r99["activity"]["base"]["S55_trades"] == 107
    assert r99["activity"]["base"]["C2_taker_trades"] == 694
    assert r99["activity"]["base"]["C2_maker_trades"] == 685
    r100 = json.loads((ROOT / "c2_s55_iterate100.json").read_text())
    assert r100["oi_give"] is True
    for book, verdict in r100["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r100["results"]["S55"]["og"]["fit"]["ret"] > r100["results"]["S55"]["base"]["fit"]["ret"]
    assert r100["results"]["S55"]["og"]["val"]["ret"] < 0
    assert r100["results"]["C2_taker"]["og"]["fit"]["ret"] > r100["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r100["results"]["C2_taker"]["og"]["val"]["ret"] < r100["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r100["results"]["C2_maker"]["og"]["fit"]["ret"] < r100["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r100["results"]["C2_maker"]["og"]["val"]["ret"] < 0
    assert r100["activity"]["og"]["S55_skips"] > 0
    assert r100["activity"]["og"]["S55_trades"] < r100["activity"]["base"]["S55_trades"]
    assert r100["activity"]["og"]["C2_taker_trades"] < r100["activity"]["base"]["C2_taker_trades"]
    assert r100["activity"]["og"]["C2_maker_trades"] < r100["activity"]["base"]["C2_maker_trades"]
    assert r100["activity"]["base"]["S55_trades"] == 107
    assert r100["activity"]["base"]["C2_taker_trades"] == 694
    assert r100["activity"]["base"]["C2_maker_trades"] == 685
    r101 = json.loads((ROOT / "c2_s55_iterate101.json").read_text())
    assert r101["book_dip"] is True
    assert r101["min_names"] == 6
    assert r101["hours"] == 6
    for book, verdict in r101["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r101["results"]["S55"]["bd"]["fit"]["ret"] < r101["results"]["S55"]["base"]["fit"]["ret"]
    assert r101["results"]["C2_taker"]["bd"]["fit"]["ret"] < r101["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r101["results"]["C2_maker"]["bd"]["fit"]["ret"] < r101["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r101["activity"]["bd"]["S55_skips"] > 0
    assert r101["activity"]["bd"]["S55_trades"] > r101["activity"]["base"]["S55_trades"]
    assert r101["activity"]["bd"]["C2_taker_trades"] < r101["activity"]["base"]["C2_taker_trades"]
    assert r101["activity"]["bd"]["C2_maker_trades"] < r101["activity"]["base"]["C2_maker_trades"]
    assert r101["activity"]["base"]["S55_trades"] == 107
    assert r101["activity"]["base"]["C2_taker_trades"] == 694
    assert r101["activity"]["base"]["C2_maker_trades"] == 685
    r102 = json.loads((ROOT / "c2_s55_iterate102.json").read_text())
    assert r102["shrink_range"] is True
    assert r102["steps"] == 3
    for book, verdict in r102["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r102["results"]["S55"]["sh"]["fit"]["ret"] == r102["results"]["S55"]["base"]["fit"]["ret"]
    assert r102["results"]["S55"]["sh"]["val"]["ret"] == r102["results"]["S55"]["base"]["val"]["ret"]
    assert r102["results"]["C2_taker"]["sh"]["fit"]["ret"] == r102["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r102["results"]["C2_taker"]["sh"]["val"]["ret"] == r102["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r102["results"]["C2_maker"]["sh"]["fit"]["ret"] == r102["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r102["results"]["C2_maker"]["sh"]["val"]["ret"] < r102["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r102["results"]["C2_maker"]["sh"]["val"]["ret"] > r102["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r102["activity"]["sh"]["S55_skips"] > 0
    assert r102["activity"]["sh"]["S55_trades"] > r102["activity"]["base"]["S55_trades"]
    assert r102["activity"]["sh"]["C2_taker_trades"] > r102["activity"]["base"]["C2_taker_trades"]
    assert r102["activity"]["sh"]["C2_maker_trades"] < r102["activity"]["base"]["C2_maker_trades"]
    assert r102["activity"]["base"]["S55_trades"] == 107
    assert r102["activity"]["base"]["C2_taker_trades"] == 694
    assert r102["activity"]["base"]["C2_maker_trades"] == 685
    r103 = json.loads((ROOT / "c2_s55_iterate103.json").read_text())
    assert r103["week_flip"] is True
    assert r103["hours"] == 168
    assert r103["verdict"]["S55"]["nominee_from_fit_and_val"] == "wf"
    assert r103["verdict"]["S55"]["meaningful_oos_change"] is True
    s103b = r103["results"]["S55"]["base"]
    s103 = r103["results"]["S55"]["wf"]
    assert s103["fit"]["ret"] > s103b["fit"]["ret"]
    assert s103["val"]["ret"] >= s103b["val"]["ret"] + 1.0
    assert s103["val"]["sh"] >= s103b["val"]["sh"]
    assert s103["val"]["dd"] <= s103b["val"]["dd"] + 1.0
    assert s103["oos"]["ret"] >= s103b["oos"]["ret"] + 1.0
    assert s103["oos"]["sh"] >= s103b["oos"]["sh"]
    assert s103["oos"]["dd"] <= s103b["oos"]["dd"] + 1.0
    for book in ("C2_taker", "C2_maker"):
        assert r103["verdict"][book]["nominee_from_fit_and_val"] is None
        assert r103["verdict"][book]["meaningful_oos_change"] is False
        assert r103["results"][book]["wf"]["fit"]["ret"] < r103["results"][book]["base"]["fit"]["ret"]
    assert r103["activity"]["wf"]["S55_skips"] > 0
    assert r103["activity"]["wf"]["S55_trades"] < r103["activity"]["base"]["S55_trades"]
    assert r103["activity"]["wf"]["C2_taker_trades"] < r103["activity"]["base"]["C2_taker_trades"]
    assert r103["activity"]["wf"]["C2_maker_trades"] < r103["activity"]["base"]["C2_maker_trades"]
    assert r103["activity"]["base"]["S55_trades"] == 107
    assert r103["activity"]["base"]["C2_taker_trades"] == 694
    assert r103["activity"]["base"]["C2_maker_trades"] == 685
    r104 = json.loads((ROOT / "c2_s55_iterate104.json").read_text())
    assert r104["candle_flip"] is True
    assert r104["bodies"] == 2
    for book, verdict in r104["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r104["results"][book]["cf"]["fit"]["ret"] < r104["results"][book]["base"]["fit"]["ret"]
    assert r104["activity"]["cf"]["S55_skips"] > 0
    assert r104["activity"]["cf"]["S55_trades"] < r104["activity"]["base"]["S55_trades"]
    assert r104["activity"]["cf"]["C2_taker_trades"] < r104["activity"]["base"]["C2_taker_trades"]
    assert r104["activity"]["cf"]["C2_maker_trades"] < r104["activity"]["base"]["C2_maker_trades"]
    assert r104["activity"]["base"]["S55_trades"] == 107
    assert r104["activity"]["base"]["C2_taker_trades"] == 694
    assert r104["activity"]["base"]["C2_maker_trades"] == 685
    r105 = json.loads((ROOT / "c2_s55_iterate105.json").read_text())
    assert r105["yday_quiet"] is True
    assert r105["hours"] == 24
    for book, verdict in r105["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r105["results"]["S55"]["yq"]["fit"]["ret"] > r105["results"]["S55"]["base"]["fit"]["ret"]
    assert r105["results"]["S55"]["yq"]["val"]["ret"] < r105["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r105["results"]["S55"]["yq"]["val"]["sh"] < r105["results"]["S55"]["base"]["val"]["sh"]
    assert r105["results"]["C2_taker"]["yq"]["fit"]["ret"] > r105["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r105["results"]["C2_taker"]["yq"]["val"]["ret"] < r105["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r105["results"]["C2_maker"]["yq"]["fit"]["ret"] < r105["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r105["activity"]["yq"]["S55_skips"] > 0
    assert r105["activity"]["yq"]["S55_trades"] < r105["activity"]["base"]["S55_trades"]
    assert r105["activity"]["yq"]["C2_taker_trades"] < r105["activity"]["base"]["C2_taker_trades"]
    assert r105["activity"]["yq"]["C2_maker_trades"] < r105["activity"]["base"]["C2_maker_trades"]
    assert r105["activity"]["base"]["S55_trades"] == 107
    assert r105["activity"]["base"]["C2_taker_trades"] == 694
    assert r105["activity"]["base"]["C2_maker_trades"] == 685
    r106 = json.loads((ROOT / "c2_s55_iterate106.json").read_text())
    assert r106["half_wick"] is True
    assert r106["fraction"] == 0.5
    for book, verdict in r106["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r106["results"][book]["hw"]["fit"]["ret"] > r106["results"][book]["base"]["fit"]["ret"]
        assert r106["results"][book]["hw"]["val"]["ret"] < r106["results"][book]["base"]["val"]["ret"] + 1.0
    assert r106["activity"]["hw"]["S55_skips"] > 0
    assert r106["activity"]["hw"]["S55_trades"] < r106["activity"]["base"]["S55_trades"]
    assert r106["activity"]["hw"]["C2_taker_trades"] < r106["activity"]["base"]["C2_taker_trades"]
    assert r106["activity"]["hw"]["C2_maker_trades"] < r106["activity"]["base"]["C2_maker_trades"]
    assert r106["activity"]["base"]["S55_trades"] == 107
    assert r106["activity"]["base"]["C2_taker_trades"] == 694
    assert r106["activity"]["base"]["C2_maker_trades"] == 685
    r107 = json.loads((ROOT / "c2_s55_iterate107.json").read_text())
    assert r107["narrow_12"] is True
    assert r107["hours"] == 12
    for book, verdict in r107["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r107["results"]["S55"]["n12"]["fit"]["ret"] > r107["results"]["S55"]["base"]["fit"]["ret"]
    assert r107["results"]["S55"]["n12"]["val"]["ret"] < r107["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r107["results"]["S55"]["n12"]["val"]["ret"] > r107["results"]["S55"]["base"]["val"]["ret"]
    assert r107["results"]["C2_taker"]["n12"]["fit"]["ret"] > r107["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r107["results"]["C2_taker"]["n12"]["val"]["ret"] < r107["results"]["C2_taker"]["base"]["val"]["ret"]
    assert r107["results"]["C2_maker"]["n12"]["fit"]["ret"] < r107["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r107["activity"]["n12"]["S55_skips"] > 0
    assert r107["activity"]["n12"]["S55_trades"] < r107["activity"]["base"]["S55_trades"]
    assert r107["activity"]["n12"]["C2_taker_trades"] < r107["activity"]["base"]["C2_taker_trades"]
    assert r107["activity"]["n12"]["C2_maker_trades"] < r107["activity"]["base"]["C2_maker_trades"]
    assert r107["activity"]["base"]["S55_trades"] == 107
    assert r107["activity"]["base"]["C2_taker_trades"] == 694
    assert r107["activity"]["base"]["C2_maker_trades"] == 685
    r108 = json.loads((ROOT / "c2_s55_iterate108.json").read_text())
    assert r108["oi_hour"] is True
    assert r108["hours"] == 1
    for book, verdict in r108["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r108["results"][book]["oh"]["fit"]["ret"] < r108["results"][book]["base"]["fit"]["ret"]
    assert r108["activity"]["oh"]["S55_skips"] > 0
    assert r108["activity"]["oh"]["S55_trades"] < r108["activity"]["base"]["S55_trades"]
    assert r108["activity"]["oh"]["C2_taker_trades"] < r108["activity"]["base"]["C2_taker_trades"]
    assert r108["activity"]["oh"]["C2_maker_trades"] < r108["activity"]["base"]["C2_maker_trades"]
    assert r108["activity"]["base"]["S55_trades"] == 107
    assert r108["activity"]["base"]["C2_taker_trades"] == 694
    assert r108["activity"]["base"]["C2_maker_trades"] == 685
    r109 = json.loads((ROOT / "c2_s55_iterate109.json").read_text())
    assert r109["wide_book"] is True
    assert r109["min_names"] == 6
    for book, verdict in r109["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r109["results"][book]["wb"]["fit"]["ret"] < r109["results"][book]["base"]["fit"]["ret"]
    assert r109["activity"]["wb"]["S55_skips"] > 0
    assert r109["activity"]["wb"]["S55_trades"] < r109["activity"]["base"]["S55_trades"]
    assert r109["activity"]["wb"]["C2_taker_trades"] < r109["activity"]["base"]["C2_taker_trades"]
    assert r109["activity"]["wb"]["C2_maker_trades"] < r109["activity"]["base"]["C2_maker_trades"]
    assert r109["activity"]["base"]["S55_trades"] == 107
    assert r109["activity"]["base"]["C2_taker_trades"] == 694
    assert r109["activity"]["base"]["C2_maker_trades"] == 685
    r110 = json.loads((ROOT / "c2_s55_iterate110.json").read_text())
    assert r110["oi_quiet"] is True
    assert r110["hours"] == 24
    assert r110["min_hours"] == 12
    for book, verdict in r110["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r110["results"][book]["oq"]["fit"]["ret"] > r110["results"][book]["base"]["fit"]["ret"]
        assert r110["results"][book]["oq"]["val"]["ret"] < r110["results"][book]["base"]["val"]["ret"]
    assert r110["activity"]["oq"]["S55_skips"] > 0
    assert r110["activity"]["oq"]["S55_trades"] < r110["activity"]["base"]["S55_trades"]
    assert r110["activity"]["oq"]["C2_taker_trades"] < r110["activity"]["base"]["C2_taker_trades"]
    assert r110["activity"]["oq"]["C2_maker_trades"] < r110["activity"]["base"]["C2_maker_trades"]
    assert r110["activity"]["base"]["S55_trades"] == 107
    assert r110["activity"]["base"]["C2_taker_trades"] == 694
    assert r110["activity"]["base"]["C2_maker_trades"] == 685
    r111 = json.loads((ROOT / "c2_s55_iterate111.json").read_text())
    assert r111["quiet_6"] is True
    assert r111["hours"] == 6
    assert r111["verdict"]["S55"]["nominee_from_fit_and_val"] == "q6"
    assert r111["verdict"]["S55"]["meaningful_oos_change"] is True
    s111b = r111["results"]["S55"]["base"]
    s111 = r111["results"]["S55"]["q6"]
    assert s111["fit"]["ret"] > s111b["fit"]["ret"]
    assert s111["val"]["ret"] >= s111b["val"]["ret"] + 1.0
    assert s111["val"]["sh"] >= s111b["val"]["sh"]
    assert s111["val"]["dd"] <= s111b["val"]["dd"] + 1.0
    assert s111["oos"]["ret"] >= s111b["oos"]["ret"] + 1.0
    assert s111["oos"]["sh"] >= s111b["oos"]["sh"]
    assert s111["oos"]["dd"] <= s111b["oos"]["dd"] + 1.0
    for book in ("C2_taker", "C2_maker"):
        assert r111["verdict"][book]["nominee_from_fit_and_val"] is None
        assert r111["verdict"][book]["meaningful_oos_change"] is False
        assert r111["results"][book]["q6"]["fit"]["ret"] > r111["results"][book]["base"]["fit"]["ret"]
        assert r111["results"][book]["q6"]["val"]["ret"] < r111["results"][book]["base"]["val"]["ret"] + 1.0
    assert r111["results"]["C2_maker"]["q6"]["val"]["ret"] > r111["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r111["activity"]["q6"]["S55_skips"] > 0
    assert r111["activity"]["q6"]["S55_trades"] > r111["activity"]["base"]["S55_trades"]
    assert r111["activity"]["q6"]["C2_taker_trades"] > r111["activity"]["base"]["C2_taker_trades"]
    assert r111["activity"]["q6"]["C2_maker_trades"] > r111["activity"]["base"]["C2_maker_trades"]
    assert r111["activity"]["base"]["S55_trades"] == 107
    assert r111["activity"]["base"]["C2_taker_trades"] == 694
    assert r111["activity"]["base"]["C2_maker_trades"] == 685
    r112 = json.loads((ROOT / "c2_s55_iterate112.json").read_text())
    assert r112["path_4"] is True
    assert r112["hours"] == 4
    for book, verdict in r112["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r112["results"]["S55"]["p4"]["fit"]["ret"] > r112["results"]["S55"]["base"]["fit"]["ret"]
    assert r112["results"]["S55"]["p4"]["val"]["ret"] < r112["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r112["results"]["S55"]["p4"]["val"]["ret"] > r112["results"]["S55"]["base"]["val"]["ret"]
    assert r112["results"]["C2_taker"]["p4"]["fit"]["ret"] < r112["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r112["results"]["C2_maker"]["p4"]["fit"]["ret"] < r112["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r112["activity"]["p4"]["S55_skips"] > 0
    assert r112["activity"]["p4"]["S55_trades"] < r112["activity"]["base"]["S55_trades"]
    assert r112["activity"]["p4"]["C2_taker_trades"] < r112["activity"]["base"]["C2_taker_trades"]
    assert r112["activity"]["p4"]["C2_maker_trades"] < r112["activity"]["base"]["C2_maker_trades"]
    assert r112["activity"]["base"]["S55_trades"] == 107
    assert r112["activity"]["base"]["C2_taker_trades"] == 694
    assert r112["activity"]["base"]["C2_maker_trades"] == 685
    r113 = json.loads((ROOT / "c2_s55_iterate113.json").read_text())
    assert r113["oi_flat"] is True
    assert r113["hours"] == 24
    assert r113["pct"] == 0.02
    for book, verdict in r113["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r113["results"][book]["of"]["fit"]["ret"] > r113["results"][book]["base"]["fit"]["ret"]
    assert r113["results"]["S55"]["of"]["val"]["ret"] >= r113["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r113["results"]["S55"]["of"]["val"]["sh"] >= r113["results"]["S55"]["base"]["val"]["sh"]
    assert r113["results"]["S55"]["of"]["val"]["dd"] > r113["results"]["S55"]["base"]["val"]["dd"] + 1.0
    assert r113["results"]["C2_taker"]["of"]["val"]["ret"] < r113["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r113["results"]["C2_maker"]["of"]["val"]["ret"] < r113["results"]["C2_maker"]["base"]["val"]["ret"] + 1.0
    assert r113["activity"]["of"]["S55_skips"] > 0
    assert r113["activity"]["of"]["S55_trades"] < r113["activity"]["base"]["S55_trades"]
    assert r113["activity"]["of"]["C2_taker_trades"] < r113["activity"]["base"]["C2_taker_trades"]
    assert r113["activity"]["of"]["C2_maker_trades"] < r113["activity"]["base"]["C2_maker_trades"]
    assert r113["activity"]["base"]["S55_trades"] == 107
    assert r113["activity"]["base"]["C2_taker_trades"] == 694
    assert r113["activity"]["base"]["C2_maker_trades"] == 685
    r114 = json.loads((ROOT / "c2_s55_iterate114.json").read_text())
    assert r114["break_6"] is True
    assert r114["hours"] == 6
    for book, verdict in r114["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r114["results"][book]["b6"]["fit"]["ret"] >= r114["results"][book]["base"]["fit"]["ret"]
        assert r114["results"][book]["b6"]["val"]["ret"] < r114["results"][book]["base"]["val"]["ret"]
    assert r114["results"]["S55"]["b6"]["fit"]["ret"] == r114["results"]["S55"]["base"]["fit"]["ret"]
    assert r114["results"]["C2_taker"]["b6"]["fit"]["ret"] > r114["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r114["results"]["C2_maker"]["b6"]["fit"]["ret"] > r114["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r114["activity"]["b6"]["S55_skips"] > 0
    assert r114["activity"]["b6"]["S55_trades"] == r114["activity"]["base"]["S55_trades"]
    assert r114["activity"]["b6"]["C2_taker_trades"] > r114["activity"]["base"]["C2_taker_trades"]
    assert r114["activity"]["b6"]["C2_maker_trades"] == r114["activity"]["base"]["C2_maker_trades"]
    assert r114["activity"]["base"]["S55_trades"] == 107
    assert r114["activity"]["base"]["C2_taker_trades"] == 694
    assert r114["activity"]["base"]["C2_maker_trades"] == 685
    r115 = json.loads((ROOT / "c2_s55_iterate115.json").read_text())
    assert r115["oi_rise"] is True
    assert r115["near_hours"] == 1
    assert r115["far_hours"] == 24
    for book, verdict in r115["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r115["results"][book]["or"]["fit"]["ret"] > r115["results"][book]["base"]["fit"]["ret"]
        assert r115["results"][book]["or"]["val"]["ret"] < r115["results"][book]["base"]["val"]["ret"]
    assert r115["activity"]["or"]["S55_skips"] > 0
    assert r115["activity"]["or"]["S55_trades"] < r115["activity"]["base"]["S55_trades"]
    assert r115["activity"]["or"]["C2_taker_trades"] < r115["activity"]["base"]["C2_taker_trades"]
    assert r115["activity"]["or"]["C2_maker_trades"] < r115["activity"]["base"]["C2_maker_trades"]
    assert r115["activity"]["base"]["S55_trades"] == 107
    assert r115["activity"]["base"]["C2_taker_trades"] == 694
    assert r115["activity"]["base"]["C2_maker_trades"] == 685
    r116 = json.loads((ROOT / "c2_s55_iterate116.json").read_text())
    assert r116["high_close"] is True
    assert r116["bars"] == 2
    for book, verdict in r116["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r116["results"][book]["hc"]["fit"]["ret"] < r116["results"][book]["base"]["fit"]["ret"]
    assert r116["activity"]["hc"]["S55_skips"] > 0
    assert r116["activity"]["hc"]["S55_trades"] < r116["activity"]["base"]["S55_trades"]
    assert r116["activity"]["hc"]["C2_taker_trades"] < r116["activity"]["base"]["C2_taker_trades"]
    assert r116["activity"]["hc"]["C2_maker_trades"] < r116["activity"]["base"]["C2_maker_trades"]
    assert r116["activity"]["base"]["S55_trades"] == 107
    assert r116["activity"]["base"]["C2_taker_trades"] == 694
    assert r116["activity"]["base"]["C2_maker_trades"] == 685
    r117 = json.loads((ROOT / "c2_s55_iterate117.json").read_text())
    assert r117["under_open"] is True
    assert r117["hours"] == 4
    for book, verdict in r117["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r117["results"][book]["uo"]["fit"]["ret"] < r117["results"][book]["base"]["fit"]["ret"]
    assert r117["activity"]["uo"]["S55_skips"] > 0
    assert r117["activity"]["uo"]["S55_trades"] == r117["activity"]["base"]["S55_trades"]
    assert r117["activity"]["uo"]["C2_taker_trades"] < r117["activity"]["base"]["C2_taker_trades"]
    assert r117["activity"]["uo"]["C2_maker_trades"] > r117["activity"]["base"]["C2_maker_trades"]
    assert r117["activity"]["base"]["S55_trades"] == 107
    assert r117["activity"]["base"]["C2_taker_trades"] == 694
    assert r117["activity"]["base"]["C2_maker_trades"] == 685
    r118 = json.loads((ROOT / "c2_s55_iterate118.json").read_text())
    assert r118["quiet_push"] is True
    assert r118["quarter"] == 0.75
    assert r118["verdict"]["S55"]["nominee_from_fit_and_val"] == "qp"
    assert r118["verdict"]["S55"]["meaningful_oos_change"] is True
    s118b = r118["results"]["S55"]["base"]
    s118 = r118["results"]["S55"]["qp"]
    assert s118["fit"]["ret"] > s118b["fit"]["ret"]
    assert s118["val"]["ret"] >= s118b["val"]["ret"] + 1.0
    assert s118["val"]["sh"] >= s118b["val"]["sh"]
    assert s118["val"]["dd"] <= s118b["val"]["dd"] + 1.0
    assert s118["oos"]["ret"] >= s118b["oos"]["ret"] + 1.0
    assert s118["oos"]["sh"] >= s118b["oos"]["sh"]
    assert s118["oos"]["dd"] <= s118b["oos"]["dd"] + 1.0
    for book in ("C2_taker", "C2_maker"):
        assert r118["verdict"][book]["nominee_from_fit_and_val"] is None
        assert r118["verdict"][book]["meaningful_oos_change"] is False
        assert r118["results"][book]["qp"]["fit"]["ret"] < r118["results"][book]["base"]["fit"]["ret"]
    assert r118["activity"]["qp"]["S55_skips"] > 0
    assert r118["activity"]["qp"]["S55_trades"] < r118["activity"]["base"]["S55_trades"]
    assert r118["activity"]["qp"]["C2_taker_trades"] < r118["activity"]["base"]["C2_taker_trades"]
    assert r118["activity"]["qp"]["C2_maker_trades"] > r118["activity"]["base"]["C2_maker_trades"]
    assert r118["activity"]["base"]["S55_trades"] == 107
    assert r118["activity"]["base"]["C2_taker_trades"] == 694
    assert r118["activity"]["base"]["C2_maker_trades"] == 685
    r119 = json.loads((ROOT / "c2_s55_iterate119.json").read_text())
    assert r119["wick_4"] is True
    assert r119["hours"] == 4
    assert r119["fraction"] == 0.5
    for book, verdict in r119["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r119["results"]["S55"]["w4"]["fit"]["ret"] < r119["results"]["S55"]["base"]["fit"]["ret"]
    assert r119["results"]["C2_taker"]["w4"]["fit"]["ret"] < r119["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r119["results"]["C2_maker"]["w4"]["fit"]["ret"] > r119["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r119["results"]["C2_maker"]["w4"]["val"]["ret"] < r119["results"]["C2_maker"]["base"]["val"]["ret"]
    assert r119["activity"]["w4"]["S55_skips"] > 0
    assert r119["activity"]["w4"]["S55_trades"] > r119["activity"]["base"]["S55_trades"]
    assert r119["activity"]["w4"]["C2_taker_trades"] < r119["activity"]["base"]["C2_taker_trades"]
    assert r119["activity"]["w4"]["C2_maker_trades"] > r119["activity"]["base"]["C2_maker_trades"]
    assert r119["activity"]["base"]["S55_trades"] == 107
    assert r119["activity"]["base"]["C2_taker_trades"] == 694
    assert r119["activity"]["base"]["C2_maker_trades"] == 685
    r120 = json.loads((ROOT / "c2_s55_iterate120.json").read_text())
    assert r120["held_hour"] is True
    assert r120["bars"] == 2
    for book, verdict in r120["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r120["results"][book]["hh"]["fit"]["ret"] < r120["results"][book]["base"]["fit"]["ret"]
    assert r120["activity"]["hh"]["S55_skips"] > 0
    assert r120["activity"]["hh"]["S55_trades"] < r120["activity"]["base"]["S55_trades"]
    assert r120["activity"]["hh"]["C2_taker_trades"] < r120["activity"]["base"]["C2_taker_trades"]
    assert r120["activity"]["hh"]["C2_maker_trades"] < r120["activity"]["base"]["C2_maker_trades"]
    assert r120["activity"]["base"]["S55_trades"] == 107
    assert r120["activity"]["base"]["C2_taker_trades"] == 694
    assert r120["activity"]["base"]["C2_maker_trades"] == 685
    r121 = json.loads((ROOT / "c2_s55_iterate121.json").read_text())
    assert r121["open_at"] is True
    assert r121["range_positive"] is True
    for book, verdict in r121["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
        assert r121["results"][book]["oa"]["fit"]["ret"] < r121["results"][book]["base"]["fit"]["ret"]
    assert r121["activity"]["oa"]["S55_skips"] > 0
    assert r121["activity"]["oa"]["S55_trades"] == r121["activity"]["base"]["S55_trades"]
    assert r121["activity"]["oa"]["C2_taker_trades"] < r121["activity"]["base"]["C2_taker_trades"]
    assert r121["activity"]["oa"]["C2_maker_trades"] < r121["activity"]["base"]["C2_maker_trades"]
    assert r121["activity"]["base"]["S55_trades"] == 107
    assert r121["activity"]["base"]["C2_taker_trades"] == 694
    assert r121["activity"]["base"]["C2_maker_trades"] == 685
    r122 = json.loads((ROOT / "c2_s55_iterate122.json").read_text())
    assert r122["both_wick"] is True
    assert r122["wicks_vs_body"] is True
    for book, verdict in r122["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r122["results"]["S55"]["bw"]["fit"]["ret"] > r122["results"]["S55"]["base"]["fit"]["ret"]
    assert r122["results"]["S55"]["bw"]["val"]["ret"] < r122["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r122["results"]["C2_taker"]["bw"]["fit"]["ret"] < r122["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r122["results"]["C2_maker"]["bw"]["fit"]["ret"] < r122["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r122["activity"]["bw"]["S55_skips"] > 0
    assert r122["activity"]["bw"]["S55_trades"] < r122["activity"]["base"]["S55_trades"]
    assert r122["activity"]["bw"]["C2_taker_trades"] < r122["activity"]["base"]["C2_taker_trades"]
    assert r122["activity"]["bw"]["C2_maker_trades"] < r122["activity"]["base"]["C2_maker_trades"]
    assert r122["activity"]["base"]["S55_trades"] == 107
    assert r122["activity"]["base"]["C2_taker_trades"] == 694
    assert r122["activity"]["base"]["C2_maker_trades"] == 685
    r123 = json.loads((ROOT / "c2_s55_iterate123.json").read_text())
    assert r123["oi_pace"] is True
    assert r123["hours"] == 24
    for book, verdict in r123["verdict"].items():
        assert verdict["nominee_from_fit_and_val"] is None, (book, verdict)
        assert verdict["meaningful_oos_change"] is False, (book, verdict)
    assert r123["results"]["S55"]["op"]["fit"]["ret"] > r123["results"]["S55"]["base"]["fit"]["ret"]
    assert r123["results"]["S55"]["op"]["val"]["ret"] < r123["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert r123["results"]["C2_taker"]["op"]["fit"]["ret"] > r123["results"]["C2_taker"]["base"]["fit"]["ret"]
    assert r123["results"]["C2_taker"]["op"]["val"]["ret"] < r123["results"]["C2_taker"]["base"]["val"]["ret"] + 1.0
    assert r123["results"]["C2_maker"]["op"]["fit"]["ret"] < r123["results"]["C2_maker"]["base"]["fit"]["ret"]
    assert r123["activity"]["op"]["S55_skips"] > 0
    assert r123["activity"]["op"]["S55_trades"] < r123["activity"]["base"]["S55_trades"]
    assert r123["activity"]["op"]["C2_taker_trades"] < r123["activity"]["base"]["C2_taker_trades"]
    assert r123["activity"]["op"]["C2_maker_trades"] < r123["activity"]["base"]["C2_maker_trades"]
    assert r123["activity"]["base"]["S55_trades"] == 107
    assert r123["activity"]["base"]["C2_taker_trades"] == 694
    assert r123["activity"]["base"]["C2_maker_trades"] == 685
    r124 = json.loads((ROOT / "c2_s55_iterate124.json").read_text())
    assert r124["oi_vol"] is True
    assert r124["hours"] == 1
    assert r124["verdict"]["S55"]["nominee_from_fit_and_val"] == "iv"
    assert r124["verdict"]["S55"]["meaningful_oos_change"] is True
    s124b = r124["results"]["S55"]["base"]
    s124 = r124["results"]["S55"]["iv"]
    assert s124["fit"]["ret"] > s124b["fit"]["ret"]
    assert s124["val"]["ret"] >= s124b["val"]["ret"] + 1.0
    assert s124["val"]["sh"] >= s124b["val"]["sh"]
    assert s124["val"]["dd"] <= s124b["val"]["dd"] + 1.0
    assert s124["oos"]["ret"] >= s124b["oos"]["ret"] + 1.0
    assert s124["oos"]["sh"] >= s124b["oos"]["sh"]
    assert s124["oos"]["dd"] <= s124b["oos"]["dd"] + 1.0
    for book in ("C2_taker", "C2_maker"):
        assert r124["verdict"][book]["nominee_from_fit_and_val"] is None
        assert r124["verdict"][book]["meaningful_oos_change"] is False
        assert r124["results"][book]["iv"]["fit"]["ret"] < r124["results"][book]["base"]["fit"]["ret"]
    assert r124["activity"]["iv"]["S55_skips"] > 0
    assert r124["activity"]["iv"]["S55_trades"] < r124["activity"]["base"]["S55_trades"]
    assert r124["activity"]["iv"]["C2_taker_trades"] > r124["activity"]["base"]["C2_taker_trades"]
    assert r124["activity"]["iv"]["C2_maker_trades"] > r124["activity"]["base"]["C2_maker_trades"]
    assert r124["activity"]["base"]["S55_trades"] == 107
    assert r124["activity"]["base"]["C2_taker_trades"] == 694
    assert r124["activity"]["base"]["C2_maker_trades"] == 685
    untouched = json.loads((ROOT / "c2_s55_untouched.json").read_text())
    assert untouched["early_trail"] == {"arm": 0.08, "giveback": 0.08}
    assert untouched["stack_hedge"] == {"min_shorts": 3, "max_hours": 24}
    assert untouched["hold96"] == {"hours": 96}
    for book, alts in untouched["verdict"].items():
        for name, verdict in alts.items():
            assert verdict["nominee_from_fit_and_val"] is None, (book, name)
            assert verdict["meaningful_oos_change"] is False, (book, name)
    assert untouched["activity"]["base"]["S55"]["trades"] == 107
    assert untouched["activity"]["base"]["C2_taker"]["trades"] == 694
    assert untouched["activity"]["base"]["C2_maker"]["trades"] == 685
    assert untouched["results"]["S55"]["trail"]["fit"]["ret"] > untouched["results"]["S55"]["base"]["fit"]["ret"]
    assert untouched["results"]["S55"]["trail"]["val"]["ret"] < 0
    assert untouched["results"]["S55"]["hedge"]["fit"]["ret"] < untouched["results"]["S55"]["base"]["fit"]["ret"]
    assert untouched["results"]["S55"]["hold96"]["fit"]["ret"] < untouched["results"]["S55"]["base"]["fit"]["ret"]
    u2 = json.loads((ROOT / "c2_s55_untouched2.json").read_text())
    assert u2["locked"]["half_trail"] == {"arm": 0.10, "keep": 0.5}
    assert u2["locked"]["flat_stop"] == {"arm": 0.06, "floor": 0.0}
    assert u2["activity"]["base"]["S55"]["trades"] == 107
    assert u2["verdict"]["S55"]["half"]["nominee_from_fit_and_val"] == "half"
    assert u2["verdict"]["S55"]["half"]["meaningful_oos_change"] is True
    assert u2["results"]["S55"]["half"]["val"]["ret"] >= u2["results"]["S55"]["base"]["val"]["ret"] + 1.0
    assert u2["results"]["S55"]["half"]["oos"]["ret"] >= u2["results"]["S55"]["base"]["oos"]["ret"] + 1.0
    assert u2["verdict"]["S55"]["half_scale"]["nominee_from_fit_and_val"] == "half_scale"
    assert u2["verdict"]["S55"]["half_scale"]["meaningful_oos_change"] is False
    for book in ("C2_taker", "C2_maker"):
        assert u2["verdict"][book]["half"]["nominee_from_fit_and_val"] is None
        assert u2["results"][book]["half"]["fit"]["ret"] > u2["results"][book]["base"]["fit"]["ret"]
        assert u2["results"][book]["half"]["val"]["ret"] < u2["results"][book]["base"]["val"]["ret"] + 1.0
    for book, alts in u2["verdict"].items():
        nominees = [v["nominee_from_fit_and_val"] for v in alts.values() if v["meaningful_oos_change"]]
        if book != "S55":
            assert nominees == [], (book, nominees)
    bnc = json.loads((ROOT / "c2_s55_untouched_binance.json").read_text())
    assert bnc["can_nominate"] is False
    assert bnc["repairs_kalshi_miss"] is False
    keep = json.loads((ROOT / "c2_s55_keep20.json").read_text())
    assert len(keep["modes"]) == 20
    assert keep["activity"]["base"]["S55_trades"] == 107
    assert keep["activity"]["base"]["C2_taker_trades"] == 694
    assert keep["activity"]["base"]["C2_maker_trades"] == 685
    for book, alts in keep["verdict"].items():
        for name, verdict in alts.items():
            assert verdict["nominee_from_fit_and_val"] is None, (book, name)
            assert verdict["meaningful_oos_change"] is False, (book, name)
    for book in ("S55", "C2_taker", "C2_maker"):
        base_fit = keep["results"][book]["base"]["fit"]["ret"]
        for name in ("pk_lock", "half_hard"):
            assert keep["results"][book][name]["fit"]["ret"] > base_fit
            assert keep["results"][book][name]["val"]["ret"] < keep["results"][book]["base"]["val"]["ret"] + 1.0
    keep2 = json.loads((ROOT / "c2_s55_keep40.json").read_text())
    assert len(keep2["modes"]) == 20
    assert keep2["activity"]["base"]["S55_trades"] == 107
    assert keep2["activity"]["base"]["C2_taker_trades"] == 694
    assert keep2["activity"]["base"]["C2_maker_trades"] == 685
    assert keep2["verdict"]["S55"]["funding_against"]["nominee_from_fit_and_val"] == "funding_against"
    assert keep2["verdict"]["S55"]["funding_against"]["meaningful_oos_change"] is False
    sbase = keep2["results"]["S55"]["base"]
    sfund = keep2["results"]["S55"]["funding_against"]
    assert sfund["fit"]["ret"] > sbase["fit"]["ret"]
    assert sfund["val"]["ret"] >= sbase["val"]["ret"] + 1.0
    assert sfund["val"]["sh"] >= sbase["val"]["sh"]
    assert sfund["val"]["dd"] <= sbase["val"]["dd"] + 1.0
    assert sfund["oos"]["sh"] < sbase["oos"]["sh"]
    for book, alts in keep2["verdict"].items():
        for name, verdict in alts.items():
            if not (book == "S55" and name == "funding_against"):
                assert verdict["nominee_from_fit_and_val"] is None, (book, name)
            assert verdict["meaningful_oos_change"] is False, (book, name)


def test_weight_shrink_selects_on_fit_only():
    """The weight rule is chosen from FIT fields. A later-window win cannot select it."""
    import c2_s55_weight_shrink as W

    tie = {
        "equal": {"ret": 10.0, "sh": 2.0, "dd": 5.0, "oos_ret": 1.0},
        "chase": {"ret": 9.0, "sh": 3.5, "dd": 4.0, "oos_ret": 80.0},
    }
    assert W.choose(tie) == "equal"
    tilt = dict(tie)
    tilt["tilt"] = {"ret": 11.0, "sh": 2.2, "dd": 5.5, "oos_ret": 0.0}
    assert W.choose(tilt) == "tilt"
    tilt["tilt"] = {"ret": 11.0, "sh": 2.2, "dd": 6.2, "oos_ret": 90.0}
    assert W.choose(tilt) == "equal"

    doc = json.loads((ROOT / "c2_s55_weight_shrink.json").read_text())
    assert doc["protocol"]["menu"] == [row[0] for row in W.SCHEMES]
    for key in ("frozen3", "fourteen"):
        block = doc[key]
        fit_rows = {name: row["fit"] for name, row in block["schemes"].items()}
        assert block["selected_on_fit"] == W.choose(fit_rows)
        assert block["meaningful_oos_change"] is False
        assert block["equal_weight_stands"] is True
        assert block["nominee"] is None
    assert doc["fourteen"]["selected_on_fit"] == "equal"
    assert doc["fourteen"]["september_clears"] is None
    fourteen = doc["fourteen"]["schemes"]
    for name, row in fourteen.items():
        if name == "equal":
            continue
        assert row["fit"]["sh"] < fourteen["equal"]["fit"]["sh"]
        assert row["fit"]["ret"] < fourteen["equal"]["fit"]["ret"]
    assert doc["frozen3"]["selected_on_fit"] == "sharpe30"
    assert doc["frozen3"]["september_clears"] is False
    frozen = doc["frozen3"]["schemes"]
    assert frozen["sharpe30"]["fit"]["ret"] >= frozen["equal"]["fit"]["ret"]
    assert frozen["sharpe30"]["val"]["ret"] < frozen["equal"]["val"]["ret"] + 1.0
    refs = doc["reference_books"]
    assert refs["Live S55"]["full"]["end"] == 19480.24
    assert refs["C2 taker"]["full"]["end"] == 23927.12
    assert refs["C2 maker"]["full"]["end"] == 24705.94
    cfg = CH.ChampConfig()
    assert cfg.profit_keep is None
    assert cfg.half_trail is False
    assert cfg.early_trail is False
    assert cfg.stack_hedge is False


def test_strategy_haircut_keeps_frozen_books():
    """A searched rule replaces a frozen book only if the fit-window haircut beats it."""
    import c2_s55_strategy_haircut as H

    base = {"fit": {"ret": 10.0, "sh": 2.0, "dd": 5.0, "days": 85}}
    lucky = {"name": "lucky", "fit": {"ret": 40.0, "sh": 2.1, "dd": 5.0, "days": 85}, "val": {"ret": 90}, "oos": {"ret": 90}}
    assert H.choose([lucky], base, 190) is None
    real = {"name": "real", "fit": {"ret": 20.0, "sh": 12.0, "dd": 5.0, "days": 85}}
    assert H.choose([real, lucky], base, 190) == "real"
    wide = {"name": "wide", "fit": {"ret": 20.0, "sh": 12.0, "dd": 6.1, "days": 85}}
    assert H.choose([wide], base, 190) is None

    loaded = H.load_books()
    for book in H.BOOKS:
        block = H.summarize(book, loaded[book])
        assert block["n_trials"] == 190, book
        assert block["selected_on_fit"] is None, book
        assert block["nominee"] is None, book
        assert block["meaningful_oos_change"] is False, book
        assert block["frozen_book_stands"] is True, book
        assert block["trials"][0]["haircut_fit_sharpe"] < block["baseline_fit_sharpe"]
    assert H.summarize("S55", loaded["S55"])["trials"][0]["alt"] == "pay_1bp"
    assert H.summarize("C2_maker", loaded["C2_maker"])["trials"][0]["alt"] == "half"
    assert H.summarize("C2_taker", loaded["C2_taker"])["baseline_fit_sharpe"] == 4.61
    cfg = CH.ChampConfig()
    assert cfg.profit_keep is None
    assert cfg.half_trail is False


def test_improve_counter_stops_when_maker_exit_misses():
    """Round 1 posts maker on scheduled closes. September misses."""
    cfg = CH.ChampConfig()
    assert cfg.maker_exit is False
    doc = json.loads((ROOT / "c2_s55_improve.json").read_text())
    assert doc["improved"] is False
    for book in ("S55", "C2_taker", "C2_maker"):
        base = doc["results"][book]["base"]
        alt = doc["results"][book]["maker_exit"]
        assert alt["fit"]["ret"] > base["fit"]["ret"]
        assert alt["val"]["ret"] < base["val"]["ret"] + 1.0
        assert doc["verdict"][book]["september_clears"] is False
        assert doc["verdict"][book]["meaningful_oos_change"] is False
    assert doc["results"]["C2_maker"]["base"]["fit"]["ret"] == 42.51
    assert doc["results"]["S55"]["base"]["fit"]["ret"] == 25.41


def test_improve_counter_stops_when_maker_only_misses():
    """Round 2 cancels unfilled maker entries. The fit window falls, so the counter stops."""
    cfg = CH.ChampConfig()
    assert cfg.maker_only is False
    doc = json.loads((ROOT / "c2_s55_improve2.json").read_text())
    counter = json.loads((ROOT / "IMPROVE_COUNTER.json").read_text())
    assert doc["improved"] is False
    assert counter["count"] == 2
    assert counter["stopped"] is True
    assert [row["improved"] for row in counter["log"]] == [False, False]
    maker = doc["results"]["C2_maker"]
    assert maker["maker_only"]["fit"]["ret"] < maker["base"]["fit"]["ret"]
    assert maker["maker_only"]["val"]["ret"] < maker["base"]["val"]["ret"] + 1.0
    assert doc["verdict"]["C2_maker"]["fit_ok"] is False
    assert doc["verdict"]["C2_maker"]["september_clears"] is False
    assert doc["results"]["S55"]["maker_only"]["fit"]["ret"] == doc["results"]["S55"]["base"]["fit"]["ret"]


def test_improve100_adopts_nothing():
    """One hundred further rounds. Four clear September on the maker blend. None is turned on."""
    cfg = CH.ChampConfig()
    assert cfg.batch100 is None
    assert cfg.max_entry_spread_bp == 15.0
    assert cfg.thin_oi is None
    doc = json.loads((ROOT / "c2_s55_improve100.json").read_text())
    counter = json.loads((ROOT / "IMPROVE_COUNTER.json").read_text())
    assert len(doc["rows"]) == 100
    assert counter["count"] == 102
    assert counter["stopped"] is True
    assert counter["adopted"] is None
    kept = [r for r in doc["rows"] if r["maker_improves"]]
    assert [r["rule"] for r in kept] == ["spread_25bp", "thin_75", "batch_07", "batch_23"]
    wide = next(r for r in kept if r["rule"] == "spread_25bp")
    assert wide["shared"] is True
    for book in ("S55", "C2_taker", "C2_maker"):
        m = wide["books"][book]
        b = doc["base"][book]
        assert m["fit"]["ret"] >= b["fit"]["ret"]
        assert m["val"]["ret"] >= b["val"]["ret"] + 1.0
        assert not (
            m["oos"]["ret"] >= b["oos"]["ret"] + 1.0
            and m["oos"]["sh"] >= b["oos"]["sh"]
            and m["oos"]["dd"] <= b["oos"]["dd"] + 1.0
        )
    hour6 = next(r for r in kept if r["rule"] == "batch_07")
    assert hour6["shared"] is True
    assert hour6["books"]["C2_maker"]["oos"]["ret"] < doc["base"]["C2_maker"]["oos"]["ret"]
