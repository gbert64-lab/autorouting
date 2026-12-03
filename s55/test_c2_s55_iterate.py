"""Locks the iteration result: overlays default off, and no round promoted a book."""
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


def test_three_rounds_promote_nothing():
    for name in ("c2_s55_iterate.json", "c2_s55_iterate2.json", "c2_s55_iterate3.json"):
        doc = json.loads((ROOT / name).read_text())
        for book, verdict in doc["verdict"].items():
            assert verdict["meaningful_oos_change"] is False, (name, book, verdict)
