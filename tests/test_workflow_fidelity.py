"""Original workflow contract checks without installation or full training."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from baselines.heuristics import AdmissionNodeRankingAllocator, HEURISTICS
from config import load_config
from evaluation.progress import Progress
from evaluation.registry import all_specs

ROOT = Path(__file__).resolve().parents[1]


class ReporterStream(io.StringIO):
    def __init__(self, terminal):
        super().__init__()
        self.terminal = terminal

    def isatty(self):
        return self.terminal


class WorkflowFidelityTests(unittest.TestCase):
    def run_pipeline_fixture(self, args, fail_gate=False):
        """The fake interpreter records stages; it never runs model code."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copy2(ROOT / "run_all.sh", root / "run_all.sh")
            executable = root / ".venv/bin/python"
            executable.parent.mkdir(parents=True)
            executable.write_text(
                "#!" + sys.executable + "\n"
                "import json, os, sys\n"
                "with open(os.environ['STAGE_LOG'], 'a') as f:\n"
                "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "gate = sys.argv[1].endswith('check_dataset.py')\n"
                "sys.exit(7 if gate and os.environ['FAIL_GATE'] == '1' else 0)\n"
            )
            executable.chmod(0o755)
            log = root / "stages.jsonl"
            env = dict(os.environ, STAGE_LOG=str(log), FAIL_GATE=str(int(fail_gate)))
            proc = subprocess.run(
                ["bash", str(root / "run_all.sh"), *args], cwd=root,
                env=env, capture_output=True, text=True, timeout=15,
            )
            stages = [json.loads(line) for line in log.read_text().splitlines()]
            return proc, stages

    def test_required_original_support_present(self):
        for name in (
            "setup.sh", "run_all.sh", "Makefile", "README.md", "SRS.md",
            "SRS.html", "RELATED_WORK.md", "SMOKE_PATHLOSS_REPORT.md",
            "scripts/check_dataset.py", "scripts/threshold_test.py",
            "scripts/run_path_loss_sweep.py",
        ):
            self.assertTrue((ROOT / name).is_file(), name)
        for name in ("setup.sh", "run_all.sh"):
            self.assertTrue(os.access(ROOT / name, os.X_OK), name)
        self.assertFalse((ROOT / "scripts/run_full.py").exists())

    def test_validation_probe_is_not_a_comparator(self):
        probe = AdmissionNodeRankingAllocator()
        self.assertNotIn(probe.name, [h.name for h in HEURISTICS])
        specs = all_specs(load_config(overrides={"experiment.policy_set": "letter15"}))
        self.assertEqual(len(specs), 15)
        self.assertNotIn(probe.name, [s.name for s in specs])
        from scripts import check_dataset
        self.assertIs(check_dataset.AdmissionNodeRankingAllocator, type(probe))

    def test_setup_and_pipeline_syntax_and_help(self):
        for name in ("setup.sh", "run_all.sh"):
            syntax = subprocess.run(["bash", "-n", str(ROOT / name)], capture_output=True)
            self.assertEqual(syntax.returncode, 0)
            help_result = subprocess.run(
                ["bash", str(ROOT / name), "--help"], capture_output=True, text=True,
                timeout=15,
            )
            self.assertEqual(help_result.returncode, 0)
            self.assertIn(name, help_result.stdout)

    def test_failed_gate_stops_before_smoke_and_full(self):
        proc, stages = self.run_pipeline_fixture([], fail_gate=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("PIPELINE STOPPED", proc.stderr)
        self.assertEqual([s[0] for s in stages], [
            "scripts/build_dataset.py", "scripts/check_dataset.py",
        ])

    def test_smoke_only_and_skip_build_preserve_overrides(self):
        proc, stages = self.run_pipeline_fixture([
            "--skip-build", "--smoke-only", "--set", "data.dir=/tmp/test episodes",
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([s[0] for s in stages], [
            "scripts/check_dataset.py", "scripts/run_experiment.py",
        ])
        self.assertIn("--smoke", stages[1])
        for stage in stages:
            self.assertIn("data.dir=/tmp/test episodes", stage)

    def test_full_stage_receives_original_cli_options(self):
        proc, stages = self.run_pipeline_fixture([
            "--seeds", "42 43", "--workers", "2", "--train-steps", "123",
            "--device", "cpu", "--out-dir", "results custom",
            "--set", "experiment.torch_threads=2",
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([s[0] for s in stages], [
            "scripts/build_dataset.py", "scripts/check_dataset.py",
            "scripts/run_experiment.py", "scripts/run_experiment.py",
        ])
        final = stages[-1]
        for key, value in (("--workers", "2"), ("--train-steps", "123"),
                           ("--device", "cpu"), ("--out-dir", "results custom")):
            self.assertEqual(final[final.index(key) + 1], value)
        index = final.index("--seeds")
        self.assertEqual(final[index + 1:index + 3], ["42", "43"])
        self.assertIn("--smoke", stages[2])
        self.assertNotIn("--smoke", final)
        self.assertTrue(all("experiment.torch_threads=2" in s for s in stages))

    def test_progress_terminal_redirected_and_parallel(self):
        with patch.dict(os.environ, {}, clear=True):
            for terminal, parallel, expected_bar in (
                (True, False, True), (False, False, False), (True, True, False),
            ):
                stream = ReporterStream(terminal)
                reporter = Progress("test", 4, stream=stream, force_lines=parallel)
                reporter.update(2, "training", force=True)
                reporter.finish()
                self.assertEqual("█" in stream.getvalue(), expected_bar)
                self.assertEqual("\x1b[K" in stream.getvalue(), expected_bar)

    def test_helper_help_and_sweep_dry_run(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        for name in ("check_dataset.py", "threshold_test.py", "run_path_loss_sweep.py"):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / name), "--help"],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/run_path_loss_sweep.py"),
             "--dry-run", "--exponents", "3.0", "--shadowing", "4.0"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("topology.path_loss_exponent=3.0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
