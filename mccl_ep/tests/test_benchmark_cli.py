# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess
import unittest


BINARY = os.environ.get("MCCL_EP_BENCH_BINARY")


@unittest.skipUnless(BINARY, "Set MCCL_EP_BENCH_BINARY to the default no-MUPTI benchmark")
class BenchmarkCliTests(unittest.TestCase):
    def run_benchmark(self, *arguments):
        return subprocess.run([BINARY, *arguments], text=True, capture_output=True, timeout=20)

    def test_help_explains_opt_in(self):
        result = self.run_benchmark("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--kernel-timing", result.stdout)

    def test_disabled_mupti_is_rejected_before_gpu_initialization(self):
        result = self.run_benchmark("--kernel-timing")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("requires MCCL_EP_ENABLE_MUPTI", result.stderr)
        self.assertNotIn("Testing mcclEpCreateGroup", result.stdout)

    def test_invalid_iteration_counts_are_rejected(self):
        for arguments in (("--iters", "0"), ("--iters", "-1"), ("--warmup", "-1")):
            with self.subTest(arguments=arguments):
                result = self.run_benchmark(*arguments)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("--iters must be positive", result.stderr)
                self.assertNotIn("Testing mcclEpCreateGroup", result.stdout)

    def test_default_binary_has_no_mupti_dependency(self):
        result = subprocess.run(["readelf", "-dW", str(Path(BINARY))],
                                text=True, capture_output=True, timeout=20, check=True)
        self.assertNotIn("libmupti", result.stdout)
        symbols = subprocess.run(["nm", "-D", str(Path(BINARY))],
                                 text=True, capture_output=True, timeout=20, check=True)
        self.assertNotIn("muptiActivity", symbols.stdout)


if __name__ == "__main__":
    unittest.main()
