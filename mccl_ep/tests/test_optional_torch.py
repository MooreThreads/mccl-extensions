# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A broken optional Torch install must not prevent ctypes-only use."""
from pathlib import Path
import subprocess
import sys
import unittest


class OptionalTorchTests(unittest.TestCase):
    def test_missing_torch_shared_dependency_preserves_ep_ctypes_import(self):
        source = Path(__file__).resolve().parents[1] / "python"
        program = '''
import builtins, sys
sys.path.insert(0, sys.argv[1])
original = builtins.__import__
def importing(name, *args, **kwargs):
    if name == "torch":
        raise OSError("optional Torch shared dependency missing")
    return original(name, *args, **kwargs)
builtins.__import__ = importing
import mccl_ep
assert mccl_ep.HAVE_MCCL_EP
assert not mccl_ep.HAVE_TORCH
'''
        subprocess.run([sys.executable, "-S", "-c", program, str(source)], check=True)


if __name__ == "__main__":
    unittest.main()
