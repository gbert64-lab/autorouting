# Escher program loop

Desk build. Say `run Escher on this` by pointing the loop at a file or folder. With no path, the target is the current directory.

```bash
python3 escher/escher.py run --target PATH
python3 escher/escher.py apply --run RUN_ID
python3 escher/escher.py revert --run RUN_ID
python3 escher/escher.py meta
python3 escher/escher.py verify
```

The loop snapshots the target, tries Python fixes on copies, and records every path in `escher/runs/<id>/history.jsonl`. A candidate that does not improve the program score is reverted. A measured winner stays in `best/` as `PENDING_DESK_AUDIT_AND_HUMAN_TAP` until `apply`. `revert` restores the snapshot.

Non-Python files are copied and left unchanged. Trading PnL is not a score.
