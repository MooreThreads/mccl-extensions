# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

# Repository-level convenience targets. Backend-specific implementation stays
# inside each extension so building M2N does not build or modify MCCL EP.

.PHONY: help package wheel capi-package release-native ep-wheel m2n-mccl-package m2n-mccl-bench m2n-mccl m2n-mccl-tests m2n-mccl-runtime-smoke m2n-mccl-install \
	m2n-mccl-uninstall m2n-mccl-verify-install m2n-mccl-clean

EP_BUILD_DIR ?= $(CURDIR)/build/mccl_ep
M2N_BUILD_DIR ?= $(CURDIR)/build/mccl_m2n
RELEASE_OUTPUT_DIR ?= $(CURDIR)/dist
RELEASE_VERSION ?= 0.1.0
MCCL_ROOT ?= /usr/local/musa
MCCL_HOME ?= $(MCCL_ROOT)
MUSA_HOME ?= /usr/local/musa
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
PYTHON ?= python3
WHEEL_BUILD_FLAGS ?=

help:
	@echo "MCCL/MUSA M2N targets:"
	@echo "  make m2n-mccl                Build libmccl_m2n.so"
	@echo "  make m2n-mccl-bench          Build M2N MCCL/MUSA benchmarks"
	@echo "  make m2n-mccl-tests          Build M2N MCCL/MUSA tests"
	@echo "  make m2n-mccl-runtime-smoke  Build runtime smoke binaries"
	@echo "  make m2n-mccl-package        Build a standalone M2N binary archive"
	@echo "  make m2n-mccl-install        Install M2N (PREFIX=/usr/local/musa)"
	@echo "  make m2n-mccl-uninstall      Uninstall M2N-owned files"
	@echo "  make m2n-mccl-verify-install Verify an installed M2N package"
	@echo "  make m2n-mccl-clean          Remove M2N MCCL/MUSA outputs"
	@echo "  make wheel                  Build the combined EP/M2N Python wheel"
	@echo "  make capi-package           Build the combined EP/M2N C API tarball"
	@echo "  make package                Build one wheel and one C API tarball"

ep-wheel:
	$(MAKE) -C mccl_ep wheel MCCL_ROOT="$(MCCL_ROOT)" MCCL_EP_BUILDDIR="$(EP_BUILD_DIR)" MUSA_HOME="$(MUSA_HOME)" MCC_GENCODE="$(MCC_GENCODE)" PACKAGE_OUTPUT_DIR="$(RELEASE_OUTPUT_DIR)"

release-native:
	$(MAKE) -C mccl_ep manifest MCCL_ROOT="$(MCCL_ROOT)" MCCL_EP_BUILDDIR="$(EP_BUILD_DIR)" MUSA_HOME="$(MUSA_HOME)" MCC_GENCODE="$(MCC_GENCODE)"
	$(MAKE) -C mccl_m2n all MCCL_HOME="$(MCCL_HOME)" MUSA_HOME="$(MUSA_HOME)" BUILDDIR="$(M2N_BUILD_DIR)" MCC_GENCODE="$(MCC_GENCODE)"

wheel: release-native
	$(PYTHON) scripts/build_extensions_wheel.py --ep-build-dir "$(EP_BUILD_DIR)" --m2n-build-dir "$(M2N_BUILD_DIR)" --output-dir "$(RELEASE_OUTPUT_DIR)" --version "$(RELEASE_VERSION)" $(WHEEL_BUILD_FLAGS)

capi-package: release-native
	$(PYTHON) scripts/package_mccl_extensions.py --ep-build-dir "$(EP_BUILD_DIR)" --m2n-build-dir "$(M2N_BUILD_DIR)" --output-dir "$(RELEASE_OUTPUT_DIR)" --version "$(RELEASE_VERSION)"

package: wheel capi-package

m2n-mccl:
	$(MAKE) -C mccl_m2n -f Makefile.mccl all

m2n-mccl-bench:
	$(MAKE) -C mccl_m2n bench

m2n-mccl-tests:
	$(MAKE) -C mccl_m2n -f Makefile.mccl tests

m2n-mccl-runtime-smoke:
	$(MAKE) -C mccl_m2n -f Makefile.mccl runtime-smoke

m2n-mccl-package:
	$(MAKE) -C mccl_m2n package

m2n-mccl-install:
	$(MAKE) -C mccl_m2n -f Makefile.mccl install PREFIX="$(or $(PREFIX),/usr/local/musa)"

m2n-mccl-uninstall:
	$(MAKE) -C mccl_m2n -f Makefile.mccl uninstall PREFIX="$(or $(PREFIX),/usr/local/musa)"

m2n-mccl-verify-install:
	$(MAKE) -C mccl_m2n -f Makefile.mccl verify-install PREFIX="$(or $(PREFIX),/usr/local/musa)"

m2n-mccl-clean:
	$(MAKE) -C mccl_m2n -f Makefile.mccl clean
