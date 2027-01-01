"""Fixture tests for the desk Escher program loop."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ESCHER = Path(__file__).resolve().parents[1]
REPO = ESCHER.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
CLI = ESCHER / "escher.py"


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=180,
    )


class EscherLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="escher-fixture-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _copy(self, name: str) -> Path:
        dest = self.tmp / name
        shutil.copy2(FIXTURES / name, dest)
        return dest

    def test_mutable_default_is_found_and_history_records_the_path(self) -> None:
        target = self._copy("mutable_default.py")
        before = target.read_bytes()
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout.split("Winner written")[0])
        self.assertFalse(result["reverted"])
        self.assertGreater(result["quality_after"], result["quality_before"])
        self.assertEqual(target.read_bytes(), before)
        run_dir = ESCHER / "runs" / result["run_id"]
        history = (run_dir / "history.jsonl").read_text()
        self.assertIn("mutable_default", history)
        self.assertIn('"result": "keep"', history)
        best = (run_dir / "best" / "mutable_default.py").read_text()
        self.assertIn("bucket=None", best)
        self.assertNotIn("bucket=[]", best)
        self.assertIn("return list(bucket)", best)
        packet = json.loads((run_dir / "packet.json").read_text())
        self.assertEqual(packet["audit_status"], "PENDING_DESK_AUDIT_AND_HUMAN_TAP")
        self.assertFalse(packet["applied"])

    def test_clear_file_reverts_and_leaves_target_bytes(self) -> None:
        target = self._copy("already_clear.py")
        before = target.read_bytes()
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("left unchanged", proc.stdout)
        self.assertEqual(target.read_bytes(), before)
        result_line = proc.stdout.split("No measurable")[0]
        result = json.loads(result_line)
        self.assertTrue(result["reverted"])
        run_dir = ESCHER / "runs" / result["run_id"]
        self.assertFalse((run_dir / "packet.json").exists())
        history = (run_dir / "history.jsonl").read_text()
        self.assertIn('"files_searched"', history)
        self.assertNotIn('"result": "keep"', history)

    def test_non_python_file_is_left_unchanged(self) -> None:
        target = self._copy("notes.ts")
        before = target.read_bytes()
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(target.read_bytes(), before)
        self.assertIn("Non-Python target searched for a measured text improvement.", proc.stdout)

    def test_revert_after_apply_restores_snapshot(self) -> None:
        target = self._copy("mutable_default.py")
        before = target.read_bytes()
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout.split("Winner written")[0])
        applied = run_cli("apply", "--run", result["run_id"])
        self.assertEqual(applied.returncode, 0, applied.stderr)
        self.assertNotEqual(target.read_bytes(), before)
        self.assertIn("bucket=None", target.read_text())
        reverted = run_cli("revert", "--run", result["run_id"])
        self.assertEqual(reverted.returncode, 0, reverted.stderr)
        self.assertEqual(target.read_bytes(), before)

    def test_ring0_verify_passes(self) -> None:
        proc = run_cli("verify")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(proc.stdout)
        self.assertTrue(report["ok"])

    def test_folder_discovers_tests_inside_a_tests_directory(self) -> None:
        target = self.tmp / "pkg"
        tests = target / "tests"
        tests.mkdir(parents=True)
        (target / "collect.py").write_text(
            "def collect(item, bucket=[]):\n"
            "    bucket.append(item)\n"
            "    return list(bucket)\n"
        )
        (tests / "test_collect.py").write_text(
            "import sys\n"
            "import unittest\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "import collect\n"
            "class TestCollect(unittest.TestCase):\n"
            "    def test_explicit_bucket(self):\n"
            "        self.assertEqual(collect.collect('a', []), ['a'])\n"
        )
        before = (target / "collect.py").read_bytes()
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0])
        self.assertEqual(result["harness_kind"], "tests")
        self.assertTrue(result["harness"]["ok"])
        self.assertGreaterEqual(result["harness"]["tests_ran"], 1)
        self.assertGreater(result["quality_before"], 0.0)
        self.assertFalse(result["reverted"])
        self.assertEqual((target / "collect.py").read_bytes(), before)
        best = ESCHER / "runs" / result["run_id"] / "best" / "collect.py"
        self.assertIn("bucket=None", best.read_text())

    def test_zero_collected_tests_fall_back_to_characterization(self) -> None:
        target = self.tmp / "emptytests"
        tests = target / "tests"
        tests.mkdir(parents=True)
        (target / "add.py").write_text("def add(left, right):\n    return left + right\n")
        (tests / "test_nothing.py").write_text("VALUE = 1\n")
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("No measurable")[0])
        self.assertTrue(result["reverted"])
        self.assertEqual(result["harness_kind"], "auto_characterization")
        self.assertEqual(result["harness"]["fallback_from"], "tests")
        self.assertEqual(result["harness"]["tests_ran"], 0)
        self.assertIn("NO TESTS RAN", result["harness"]["fallback_reason"])
        self.assertGreater(result["quality_before"], 0.0)

    def test_loop_keeps_searching_after_a_keep(self) -> None:
        target = self._copy("mutable_default.py")
        target.write_text(
            "def collect(item, bucket=[]):\n"
            "    bucket.append(item)\n"
            "    return list(bucket)\n"
            "\n"
            "def same(value):\n"
            "    return value == None\n"
        )
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0])
        self.assertGreaterEqual(result["kept"], 2)
        self.assertGreaterEqual(result["generations_run"], 2)
        self.assertIn(result["stop_reason"], {"barren", "generation_cap", "wall_clock"})
        history = (ESCHER / "runs" / result["run_id"] / "history.jsonl").read_text()
        self.assertIn('"files_searched"', history)
        best = (ESCHER / "runs" / result["run_id"] / "best" / "mutable_default.py").read_text()
        self.assertIn("bucket=None", best)
        self.assertIn("value is None", best)
        self.assertIn("bucket=[]", target.read_text())

    def test_extract_block_improves_a_complex_function(self) -> None:
        target = self.tmp / "complex.py"
        target.write_text(
            "def decide(a, b, c, d, e, out):\n"
            "    if a:\n"
            "        if b:\n"
            "            out.append(1)\n"
            "    if c:\n"
            "        out.append(2)\n"
            "    if d:\n"
            "        out.append(3)\n"
            "    if e:\n"
            "        out.append(4)\n"
            "    if a and c:\n"
            "        out.append(5)\n"
            "    return out\n"
        )
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0])
        self.assertFalse(result["reverted"])
        best = (ESCHER / "runs" / result["run_id"] / "best" / "complex.py").read_text()
        self.assertIn("_escher_extract_", best)
        self.assertIn("def decide", target.read_text())
        self.assertNotIn("json", best.split("def decide", 1)[0])

    def test_text_clean_improves_a_non_python_file(self) -> None:
        target = self.tmp / "notes.ts"
        target.write_text("export const note = 1;  \n")
        before = target.read_bytes()
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0])
        self.assertFalse(result["reverted"])
        self.assertEqual(target.read_bytes(), before)
        best = (ESCHER / "runs" / result["run_id"] / "best" / "notes.ts").read_text()
        self.assertEqual(best, "export const note = 1;\n")

    def test_unused_import_is_removed_without_rewriting_the_file(self) -> None:
        target = self.tmp / "imports.py"
        target.write_text("import math\n\ndef add(left, right):\n    return left + right\n")
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0])
        best = (ESCHER / "runs" / result["run_id"] / "best" / "imports.py").read_text()
        self.assertNotIn("import math", best)
        self.assertIn("return left + right", best)
        self.assertIn("import math", target.read_text())

    def test_meta_reverts_policy_when_holdout_does_not_improve(self) -> None:
        before = (ESCHER / "policy.py").read_bytes()
        proc = run_cli("meta")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout)
        self.assertTrue(result["reverted"])
        self.assertEqual((ESCHER / "policy.py").read_bytes(), before)
        run_dir = ESCHER / "runs" / result["run_id"]
        history = (run_dir / "history.jsonl").read_text()
        self.assertIn('"result": "revert"', history)
        self.assertTrue((run_dir / "REVERTED.txt").is_file())
        self.assertFalse((run_dir / "packet.json").exists())


if __name__ == "__main__":
    unittest.main()
