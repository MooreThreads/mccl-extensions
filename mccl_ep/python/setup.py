# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tag bundled ctypes libraries as platform-specific, without a CPython ABI."""
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


BUNDLED_EP = (Path(__file__).parent / "mccl_ep/lib/libmccl_ep.so").is_file()


class EPDistribution(Distribution):
    def has_ext_modules(self):
        return BUNDLED_EP


class EPWheel(bdist_wheel):
    def get_tag(self):
        python, abi, platform = super().get_tag()
        if BUNDLED_EP:
            return "py3", "none", platform
        return python, abi, platform


setup(distclass=EPDistribution, cmdclass={"bdist_wheel": EPWheel})
