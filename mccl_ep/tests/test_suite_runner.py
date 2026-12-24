# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SUITES = (
    "test_output_layout", "test_handle_maps", "test_lifecycle",
    "test_ht_bwd", "test_tensor_create", "test_ht_stale_routing_map",
    "test_ht_expert_layout",
)


class SuiteRunnerTests(unittest.TestCase):
    def run_suites(self, failure="", sleep="0", ranks="4"):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            commands = work / "commands"
            tools = work / "tools"
            tools.mkdir()
            launcher = tools / "mpirun"
            launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$RUNNER_COMMANDS"\n'
                                'shift 3\nexec "$@"\n')
            launcher.chmod(0o755)
            binaries = work / "build/test/mccl_ep"
            binaries.mkdir(parents=True)
            for name in SUITES:
                executable = binaries / name
                executable.write_text('#!/bin/sh\nsleep "$SUITE_SLEEP"\n'
                                      'if [ "$(basename "$0")" = "$FAIL_SUITE" ]; then exit 7; fi\n'
                                      'echo suite-passed\n')
                executable.chmod(0o755)
            logs = work / "logs"
            environment = dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}",
                               MCCL_EP_BUILDDIR=str(work / "build"), LOG_DIR=str(logs),
                               TIMEOUT_SEC="1", RUNNER_COMMANDS=str(commands),
                               FAIL_SUITE=failure, SUITE_SLEEP=sleep)
            result = subprocess.run(["bash", str(ROOT / "mccl_ep/tests/run_tests.sh"), ranks],
                                    env=environment, text=True, capture_output=True, timeout=20)
            exits = {path.stem: path.read_text().strip() for path in logs.glob("*.exit")}
            launched = commands.read_text().splitlines() if commands.exists() else []
            return result, exits, launched

    def test_success_runs_all_suites(self):
        result, exits, launched = self.run_suites()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(exits, dict.fromkeys(SUITES, "0"))
        self.assertEqual(len(launched), len(SUITES))

    def test_failure_preserves_exit_and_stops(self):
        result, exits, launched = self.run_suites(failure=SUITES[0])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(exits, {SUITES[0]: "7"})
        self.assertEqual(len(launched), 1)

    def test_fixed_layout_fixtures_use_four_ranks(self):
        result, exits, launched = self.run_suites(ranks="8")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(exits, dict.fromkeys(SUITES, "0"))
        for command in launched[:2]:
            self.assertIn("-np 4 ", command)
        for command in launched[2:-1]:
            self.assertIn("-np 8 ", command)
        self.assertIn("-np 1 ", launched[-1])

    def test_insufficient_or_invalid_gpu_count_is_rejected(self):
        for ranks in ("0", "2", "invalid"):
            with self.subTest(ranks=ranks):
                result, exits, launched = self.run_suites(ranks=ranks)
                self.assertEqual(result.returncode, 2)
                self.assertIn("at least 4 GPUs", result.stdout)
                self.assertEqual(exits, {})
                self.assertEqual(launched, [])

    def test_timeout_preserves_exit_and_stops(self):
        result, exits, launched = self.run_suites(sleep="2")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(exits, {SUITES[0]: "124"})
        self.assertEqual(len(launched), 1)


if __name__ == "__main__":
    unittest.main()
