# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a platform wheel for the two bundled ctypes libraries."""
from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


class ExtensionsDistribution(Distribution):
    def has_ext_modules(self):
        return True


class ExtensionsWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform


setup(distclass=ExtensionsDistribution, cmdclass={"bdist_wheel": ExtensionsWheel})
