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

    def test_discovery_counts_bool_compares_and_leaves_integers_alone(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from search import _discover
        target = self.tmp / "scan"
        target.mkdir()
        (target / "flags.py").write_text(
            "def ready(flag):\n"
            "    return flag == True\n"
            "\n"
            "def zero(count):\n"
            "    return count == 0\n"
        )
        found = _discover([target / "flags.py"], target, "folder", ["extract_block"])
        self.assertEqual(found["true_compare"], 1)
        self.assertIn("true_compare", found["uncovered"])
        self.assertIn("high_complexity", found)

    def test_extract_keeps_a_script_runnable_and_can_split_a_method(self) -> None:
        target = self.tmp / "scripted"
        tests = target / "tests"
        tests.mkdir(parents=True)
        (target / "scripted.py").write_text(
            "class Worker:\n"
            "    def decide(self, a, b, c, d, e, out):\n"
            "        if a:\n"
            "            if b:\n"
            "                out.append(1)\n"
            "        if c:\n"
            "            out.append(2)\n"
            "        if d:\n"
            "            out.append(3)\n"
            "        if e:\n"
            "            out.append(4)\n"
            "        if a and c:\n"
            "            out.append(5)\n"
            "        return out\n"
            "\n"
            "def main():\n"
            "    print(Worker().decide(True, True, True, True, True, []))\n"
            "\n"
            "if __name__ == \"__main__\":\n"
            "    main()\n"
        )
        (tests / "test_scripted.py").write_text(
            "import sys\n"
            "import unittest\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "import scripted\n"
            "class TestScripted(unittest.TestCase):\n"
            "    def test_decide(self):\n"
            "        self.assertEqual(\n"
            "            scripted.Worker().decide(True, True, True, True, True, []),\n"
            "            [1, 2, 3, 4, 5],\n"
            "        )\n"
        )
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0])
        self.assertFalse(result["reverted"])
        best_path = ESCHER / "runs" / result["run_id"] / "best" / "scripted.py"
        best = best_path.read_text()
        self.assertIn("_escher_extract_", best)
        self.assertLess(best.index("def _escher_extract_"), best.index("if __name__"))
        ran = subprocess.run([sys.executable, str(best_path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertIn("1", ran.stdout)

    def test_extract_return_splits_a_returning_branch(self) -> None:
        target = self.tmp / "returns"
        tests = target / "tests"
        tests.mkdir(parents=True)
        (target / "choose.py").write_text(
            "def choose(a, b, c, d, e, f, g):\n"
            "    if a:\n"
            "        if b:\n"
            "            return 1\n"
            "        return 2\n"
            "    if c:\n"
            "        return 3\n"
            "    if d:\n"
            "        return 4\n"
            "    if e:\n"
            "        return 5\n"
            "    if f:\n"
            "        return 6\n"
            "    if g:\n"
            "        return 7\n"
            "    return 0\n"
        )
        (tests / "test_choose.py").write_text(
            "import sys\n"
            "import unittest\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "import choose\n"
            "class TestChoose(unittest.TestCase):\n"
            "    def test_branches(self):\n"
            "        self.assertEqual(choose.choose(True, True, False, False, False, False, False), 1)\n"
            "        self.assertEqual(choose.choose(False, False, False, False, False, False, False), 0)\n"
        )
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0])
        self.assertFalse(result["reverted"])
        best = (ESCHER / "runs" / result["run_id"] / "best" / "choose.py").read_text()
        self.assertIn("_escher_extract_", best)
        self.assertIn("return 0", (target / "choose.py").read_text())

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

    def test_extract_inner_keeps_a_loop_target_that_a_comprehension_reuses(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from operators import apply_operator

        source = (
            "def scan(rows):\n"
            "    found = []\n"
            "    for child in rows:\n"
            "        if child and child > 0:\n"
            "            found.append(child)\n"
            "        elif child:\n"
            "            found.append(0)\n"
            "        if child and child < 0:\n"
            "            found.append(-1)\n"
            "        if child and child > 10:\n"
            "            found.append(10)\n"
            "    flags = [child for child in rows if child]\n"
            "    return found, flags\n"
        )
        rewritten = apply_operator("extract_inner", source, 8)
        self.assertIsNotNone(rewritten)
        self.assertIn("_escher_inner_scan_", rewritten)
        self.assertRegex(rewritten, r"_escher_inner_scan_\d+\([^)]*child")
        namespace: dict = {}
        exec(compile(rewritten, "scan.py", "exec"), namespace)
        self.assertEqual(namespace["scan"]([2, -3, 0, 12]), ([2, 0, -1, 12, 10], [2, -3, 12]))
        live = (ESCHER / "operators.py").read_text()
        again = apply_operator("extract_inner", live, 8)
        if again:
            compile(again, "operators.py", "exec")
            namespace = {}
            exec(compile(again, "operators.py", "exec"), namespace)
            probe = namespace["apply_operator"]("extract_inner", source, 8)
            self.assertIsNotNone(probe)
            self.assertRegex(probe, r"_escher_inner_scan_\d+\([^)]*child")

    def test_extract_inner_keeps_a_local_the_branch_may_leave_unchanged(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from operators import apply_operator

        source = (
            "def keep(flag, other, value):\n"
            "    ok = True\n"
            "    if flag and other and not value:\n"
            "        ok = False\n"
            "    if ok and flag:\n"
            "        return 1\n"
            "    if ok and other:\n"
            "        return 2\n"
            "    if ok and value:\n"
            "        return 3\n"
            "    if flag or other or value:\n"
            "        return 4\n"
            "    return 0\n"
        )
        rewritten = apply_operator("extract_inner", source, 8)
        self.assertIsNotNone(rewritten)
        original: dict = {}
        namespace: dict = {}
        exec(compile(source, "keep.py", "exec"), original)
        exec(compile(rewritten, "keep.py", "exec"), namespace)
        for flag in (False, True):
            for other in (False, True):
                for value in (False, True):
                    self.assertEqual(namespace["keep"](flag, other, value), original["keep"](flag, other, value))

    def test_extract_inner_returns_locals_used_later_in_the_same_block(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from operators import apply_operator

        source = (
            "def choose(flag, state):\n"
            "    trailer = None\n"
            "    call_left = ''\n"
            "    if flag:\n"
            "        if len(state) == 1:\n"
            "            trailer = state[0]\n"
            "            call_left = state[0]\n"
            "        elif state:\n"
            "            trailer = ','.join(state)\n"
            "            call_left = trailer\n"
            "        else:\n"
            "            trailer = ''\n"
            "            call_left = ''\n"
            "        call_left = call_left + '!'\n"
            "    elif state:\n"
            "        trailer = state[0]\n"
            "        call_left = trailer\n"
            "    if trailer and call_left:\n"
            "        return trailer + call_left\n"
            "    if flag or state:\n"
            "        return call_left\n"
            "    return trailer\n"
        )
        rewritten = apply_operator("extract_inner", source, 8)
        self.assertIsNotNone(rewritten)
        namespace: dict = {}
        exec(compile(rewritten, "choose.py", "exec"), namespace)
        original: dict = {}
        exec(compile(source, "choose.py", "exec"), original)
        for flag, state in ((True, ["a"]), (True, ["a", "b"]), (True, []), (False, ["z"])):
            self.assertEqual(namespace["choose"](flag, state), original["choose"](flag, state))
        self.assertRegex(rewritten, r"_escher_inner_choose_\d+\([^)]*\)")
        self.assertIn("trailer", rewritten.split("def choose", 1)[1].split("def _escher_inner", 1)[0])

    def test_extract_loop_body_keeps_continue_and_return(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from operators import apply_operator

        source = (
            "def collect(rows):\n"
            "    found = []\n"
            "    for row in rows:\n"
            "        if row is None:\n"
            "            continue\n"
            "        if row < 0:\n"
            "            return found\n"
            "        if row == 0:\n"
            "            continue\n"
            "        if row > 10:\n"
            "            found.append(10)\n"
            "            continue\n"
            "        if row > 8:\n"
            "            found.append(8)\n"
            "            continue\n"
            "        if row > 6:\n"
            "            found.append(6)\n"
            "            continue\n"
            "        found.append(row)\n"
            "    return found\n"
        )
        rewritten = apply_operator("extract_loop_body", source, 8)
        self.assertIsNotNone(rewritten)
        original: dict = {}
        namespace: dict = {}
        exec(compile(source, "collect.py", "exec"), original)
        exec(compile(rewritten, "collect.py", "exec"), namespace)
        for rows in ([1, None, 2, 0, 12], [3, -1, 4], [], [11]):
            self.assertEqual(namespace["collect"](rows), original["collect"](rows))

    def test_extract_inner_chains_until_a_helper_drops_below_the_threshold(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from operators import apply_operator
        from score import measure_source, quality

        source = (
            "def later(stmt, killed):\n"
            "    if isinstance(stmt, int):\n"
            "        for target in [stmt, stmt + 1]:\n"
            "            if target and target > 0:\n"
            "                killed.add(target)\n"
            "            elif target:\n"
            "                killed.add(0)\n"
            "    elif isinstance(stmt, str):\n"
            "        if stmt and stmt.strip():\n"
            "            killed.add(stmt)\n"
            "        elif stmt:\n"
            "            killed.add('')\n"
            "    if killed and stmt:\n"
            "        return killed\n"
            "    return killed\n"
        )
        before = measure_source(source, 8)
        rewritten = apply_operator("extract_inner", source, 8)
        self.assertIsNotNone(rewritten)
        after = measure_source(rewritten, 8)
        self.assertGreater(
            quality({**after, "python_files": 1, "text_defects": 0}, True),
            quality({**before, "python_files": 1, "text_defects": 0}, True),
        )
        namespace: dict = {}
        exec(compile(rewritten, "later.py", "exec"), namespace)
        self.assertEqual(namespace["later"](2, set()), {2, 3})

    def test_folder_score_counts_each_file_peak(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from score import measure_tree, quality

        folder = self.tmp / "peaks"
        folder.mkdir()
        (folder / "worst.py").write_text(
            "def worst(a, b, c, d, e, f, g, h):\n"
            "    total = 0\n"
            "    if a: total += 1\n"
            "    if b: total += 1\n"
            "    if c: total += 1\n"
            "    if d: total += 1\n"
            "    if e: total += 1\n"
            "    if f: total += 1\n"
            "    if g: total += 1\n"
            "    if h: total += 1\n"
            "    return total\n"
        )
        (folder / "mild.py").write_text(
            "def mild(a, b, c):\n"
            "    total = 0\n"
            "    if a: total += 1\n"
            "    if b: total += 1\n"
            "    if c: total += 1\n"
            "    return total\n"
        )
        before = quality(measure_tree(folder, "folder", 8), True)
        (folder / "mild.py").write_text(
            "def mild(a, b, c):\n"
            "    return int(bool(a)) + int(bool(b)) + int(bool(c))\n"
        )
        after = quality(measure_tree(folder, "folder", 8), True)
        self.assertGreater(after, before)

    def test_score_counts_flag_branches(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from score import cyclomatic
        import ast
        plain = ast.parse("def f(x):\n    if x:\n        return 1\n    return 0\n").body[0]
        flagged = ast.parse("def f(x):\n    if _escher_flag_1_0:\n        return 1\n    return 0\n").body[0]
        self.assertEqual(cyclomatic(plain), cyclomatic(flagged))

    def test_extract_state_returns_a_later_used_local(self) -> None:
        target = self.tmp / "state"
        tests = target / "tests"
        tests.mkdir(parents=True)
        (target / "accum.py").write_text(
            "def accum(a, b, c, d, e, f, items):\n"
            "    total = 0\n"
            "    if a:\n"
            "        total = total + 1\n"
            "    if b:\n"
            "        total = total + 2\n"
            "    if c:\n"
            "        total = total + 3\n"
            "    if d:\n"
            "        total = total + 4\n"
            "    if e:\n"
            "        total = total + 5\n"
            "    if f:\n"
            "        total = total + 6\n"
            "    for item in items:\n"
            "        total = total + item\n"
            "    return total\n"
        )
        (tests / "test_accum.py").write_text(
            "import sys\n"
            "import unittest\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "import accum\n"
            "class TestAccum(unittest.TestCase):\n"
            "    def test_total(self):\n"
            "        self.assertEqual(accum.accum(True, True, False, False, False, False, [4]), 7)\n"
        )
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0])
        self.assertFalse(result["reverted"])
        best = (ESCHER / "runs" / result["run_id"] / "best" / "accum.py").read_text()
        self.assertIn("_escher_extract_", best)
        self.assertIn("still_open", result)

    def test_extract_continue_keeps_loop_behavior(self) -> None:
        target = self.tmp / "skipper"
        tests = target / "tests"
        tests.mkdir(parents=True)
        (target / "skipper.py").write_text(
            "def collect(a, b, c, d, e, items):\n"
            "    out = []\n"
            "    if a:\n"
            "        out.append(1)\n"
            "    if b:\n"
            "        out.append(2)\n"
            "    if c:\n"
            "        out.append(3)\n"
            "    if d:\n"
            "        out.append(4)\n"
            "    if e:\n"
            "        out.append(5)\n"
            "    for item in items:\n"
            "        if item < 0:\n"
            "            continue\n"
            "        out.append(item)\n"
            "    return out\n"
        )
        (tests / "test_skipper.py").write_text(
            "import sys\n"
            "import unittest\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "import skipper\n"
            "class TestSkipper(unittest.TestCase):\n"
            "    def test_skip(self):\n"
            "        self.assertEqual(skipper.collect(True, False, False, False, False, [-1, 5]), [1, 5])\n"
        )
        proc = run_cli("run", "--target", str(target))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        result = json.loads(proc.stdout.split("Winner written")[0].split("No measurable")[0])
        best_path = ESCHER / "runs" / result["run_id"] / "best" / "skipper.py"
        self.assertTrue(best_path.is_file())
        text = best_path.read_text()
        if not result["reverted"]:
            self.assertIn("continue", text)

    def test_staged_escher_copy_is_recognized_as_the_self_lane(self) -> None:
        sys.path.insert(0, str(ESCHER))
        from escher import _is_escher_lane

        staged = self.tmp / "escher"
        staged.mkdir()
        for name in ("escher.py", "operators.py", "search.py", "score.py", "meta.py"):
            (staged / name).write_text("# staged\n")
        self.assertTrue(_is_escher_lane(staged))
        self.assertFalse(_is_escher_lane(self.tmp))

    def test_lane_runs_a_staged_copy_with_meta_installed(self) -> None:
        target = self._copy("mutable_default.py")
        before = target.read_bytes()
        proc = subprocess.run(
            [sys.executable, str(ESCHER / "run_lane.py"), "run", "--source", str(target)],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn('"meta_installed": true', proc.stdout)
        self.assertEqual(target.read_bytes(), before)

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
