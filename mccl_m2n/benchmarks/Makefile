# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE.txt for more license information.

.DEFAULT_GOAL := all
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
MUSA_HOME ?= /usr/local/musa
MCCL_HOME ?= /usr/local/musa
MCC ?= $(MUSA_HOME)/bin/mcc
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
BUILDDIR ?= $(ROOT)/build/mccl
BINDIR := $(BUILDDIR)/bin
OBJDIR := $(BUILDDIR)/bench-obj
MPI_CXX ?= mpicxx
MPI_COMPILE_FLAGS := $(shell $(MPI_CXX) --showme:compile 2>/dev/null)
MPI_LINK_FLAGS := $(shell $(MPI_CXX) --showme:link 2>/dev/null)
MCCL_LIBDIR ?= $(firstword $(wildcard $(MCCL_HOME)/lib $(MCCL_HOME)/lib64))
FLAGS := -std=c++17 -O2 -pthread -fPIC -x musa -mtgpu $(MCC_GENCODE) \
 -DMCCL_M2N_BACKEND_MCCL=1 -DNCCL_OS_LINUX=1 \
 -I$(ROOT)/compat/mccl/include -I$(ROOT)/src -I$(ROOT)/third_party \
 -I$(MCCL_HOME)/include -I$(MCCL_HOME)/include/mccl_device \
 -I$(MUSA_HOME)/include -I$(MUSA_HOME)/include/cccl $(MPI_COMPILE_FLAGS) \
 -include $(ROOT)/compat/mccl/include/nccl_m2n_backend.h \
 -include $(ROOT)/benchmarks/musa_bench_compat.h
LINK := -L$(BUILDDIR) -lmccl_m2n -L$(MCCL_LIBDIR) -lmccl \
 -L$(MUSA_HOME)/lib -lmusart $(MPI_LINK_FLAGS) -pthread \
 -Wl,-rpath,'$$ORIGIN/..'
LIB := $(BUILDDIR)/libmccl_m2n.so
TARGETS := $(BINDIR)/reshard_bench $(BINDIR)/reshard_batch_bench_user_window $(BINDIR)/reshard_model_bench
CONFIG_HASH := $(shell printf '%s\n' '$(MCC)' '$(FLAGS)' '$(LINK)' | sha256sum | cut -d' ' -f1)
CONFIG := $(OBJDIR)/.config/$(CONFIG_HASH)
.PHONY: all bench lib clean reshard reshard_batch_user_window reshard_model
all bench: $(TARGETS)
reshard: $(BINDIR)/reshard_bench
reshard_batch_user_window: $(BINDIR)/reshard_batch_bench_user_window
reshard_model: $(BINDIR)/reshard_model_bench
# Always ask the library build to check its source and configuration stamps.
lib:
	$(MAKE) -C $(ROOT) all BUILDDIR=$(BUILDDIR)
$(LIB): | lib
	@test -f $@
$(CONFIG):
	mkdir -p $(@D)
	rm -f $(@D)/*
	touch $@
$(OBJDIR)/%.o: %.cu $(CONFIG)
	mkdir -p $(@D)
	$(MCC) $(FLAGS) -MMD -MP -c $< -o $@
$(OBJDIR)/%.o: %.cc $(CONFIG)
	mkdir -p $(@D)
	$(MCC) $(FLAGS) -MMD -MP -c $< -o $@
$(BINDIR)/reshard_bench: $(OBJDIR)/reshard_bench.o $(OBJDIR)/bench_common_kernels.o $(LIB) | lib
	mkdir -p $(@D)
	$(MCC) -mtgpu $(MCC_GENCODE) -o $@ $(filter %.o,$^) $(LINK)
$(BINDIR)/reshard_batch_bench_user_window: $(OBJDIR)/reshard_batch_bench_user_window.o $(LIB) | lib
	mkdir -p $(@D)
	$(MCC) -mtgpu $(MCC_GENCODE) -o $@ $(filter %.o,$^) $(LINK)
$(BINDIR)/reshard_model_bench: $(OBJDIR)/reshard_model_bench.o $(OBJDIR)/bench_common_kernels.o $(LIB) | lib
	mkdir -p $(@D)
	$(MCC) -mtgpu $(MCC_GENCODE) -o $@ $(filter %.o,$^) $(LINK)
-include $(wildcard $(OBJDIR)/*.d)
clean:
	rm -rf $(OBJDIR)
	rm -f $(TARGETS)
