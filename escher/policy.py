"""Ring 1 policy for the desk Escher program loop.

The search reads this file. Meta-RSI may propose edits on a shadow copy.
The live file changes only through apply of a measured self-packet.
"""
from __future__ import annotations

POLICY = {
    "policy_version": "escher-v1-program",
    "min_quality_gain": 0.01,
    "max_generations": 80,
    "barren_generations": 3,
    "wall_clock_s": 7200,
    "meta_rounds": 4,
    "meta_barren_rounds": 2,
    "max_files": 80,
    "max_file_bytes": 200_000,
    "complexity_split_at": 8,
    "operators": [
        "mutable_default",
        "bare_except",
        "unused_local",
        "none_compare",
        "split_complex",
        "extract_block",
        "extract_return",
        "extract_state",
        "extract_continue",
        "extract_loop_return",
        "split_function",
        "extract_tail",
        "extract_inner",
        "extract_loop_body",
        "unused_import",
        "text_clean",
    ],
    "harness_timeout_s": 180,
}
