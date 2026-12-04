# xpr-13626 (Everline S55) — review, Nov 30 2026 ~6:40 PM MST. Offline only.
Engine NOT on box: no feature list (F0..F26), no Const table, no max_hold/cooldown/notional index tables, no size semantics, no train/holdout dates.
Searched: /workspace, /home/box/reference/skippy-ops, store-5e5c75cc, Gmail (Everline/genome/S55/58-minute), memory.
Structural decode (exact, independent of definitions, assuming standard boolean/NaN semantics):
- entry_long == F13 > C23  (the big Or contains the same F13>C23 term, so it is always true when the And's first term is)
- entry_short == A AND B; A = (C5*F2 + C0 < Lag(F23+F16,7)) OR (F7 < Lag(F7,2)); B = (F6>min(Lag(F15,5),F15-F1) AND F7 falling) OR F7>|C16| OR [const: max(C18,C23)<C20] OR Lag(F6,7)>|C3|.
  If the const term is true, entry_short == A. If Consts are literals it is false (23<20).
- exit == [-F19*(C23-|F12|) >= min(|C20+C10|, F7, F4+F12)] AND [(-F25*(C24-F9) <= min(C12*F22, F13)) OR (min(-C4,F10)/(F12*F9/C13) > F14+F16)]
- size == max(K, |F9 + C2 + F13/C14|), K = |(C5-C20-C0)*Lag(C0,4)| a constant (0 if literals).
Baseline (baseline.py/json): blind 19-coin short at 58-min bars, Oct 1-Nov 30: +$22.19 on $59.09 (19/19 coins up); blind long -$22.33.

Anti-overfit (2026-12-02): `entry_long` simplifies to F13>C23 — see `genome_min.json`. Do not retune `genome.json` to held-out scores; use `protocol.json` + `robust.py`.
