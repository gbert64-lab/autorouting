"""Locks the iteration result: overlays default off, rounds 1-4 promote nothing, round 5 is S55 only."""
from __future__ import annotations

import json
from pathlib import Path

import s55_champion_lab as CH

ROOT = Path(__file__).resolve().parent


def test_overlay_defaults_match_frozen_books():
    cfg = CH.ChampConfig()
    assert cfg.ignore_genome_exit is False
    assert cfg.scale_out_ret is None
    assert cfg.vol_stop_k is None
    assert cfg.vol_stop_floor == 0.04
    assert cfg.max_same_side is None
    assert cfg.cool_after_win is None


def test_rounds_keep_frozen_books():
    for name in ("c2_s55_iterate.json", "c2_s55_iterate2.json", "c2_s55_iterate3.json", "c2_s55_iterate4.json"):
        doc = json.loads((ROOT / name).read_text())
        for book, verdict in doc["verdict"].items():
            assert verdict["meaningful_oos_change"] is False, (name, book, verdict)
    r5 = json.loads((ROOT / "c2_s55_iterate5.json").read_text())
    assert r5["verdict"]["S55"]["meaningful_oos_change"] is True
    assert r5["verdict"]["C2_taker"]["meaningful_oos_change"] is False
    assert r5["verdict"]["C2_maker"]["meaningful_oos_change"] is False
