"""Ring 1 policy for the desk Escher program loop.

The search reads this file. Meta-RSI may propose edits on a shadow copy.
The live file changes only through apply of a measured self-packet.
"""
from __future__ import annotations

POLICY = {
    "policy_version": "escher-v1-program",
    "min_quality_gain": 0.01,
    "max_generations": 6,
    "max_files": 80,
    "max_file_bytes": 200_000,
    "complexity_split_at": 8,
    "operators": [
        "mutable_default",
        "bare_except",
        "unused_local",
        "split_complex",
    ],
    "harness_timeout_s": 90,
}
