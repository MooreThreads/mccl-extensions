# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

.DEFAULT_GOAL := all

MUSA_HOME ?= /usr/local/musa
MCCL_HOME ?= /opt/mccl
MCCL_INCLUDE ?= $(MCCL_HOME)/include
MCC ?= $(MUSA_HOME)/bin/mcc
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
MCCL_EXTRA_CXXFLAGS ?=
MCCL_EXTRA_LDFLAGS ?=

BIN_DIR := bin
TARGETS := $(BIN_DIR)/barrier_sync_subset_test $(BIN_DIR)/memory_order_atomic_test \
  $(BIN_DIR)/tma_lsu_contract_test $(BIN_DIR)/pipe_memory_tma_integration_test \
  $(BIN_DIR)/shared_vector_address_space_ab \
  $(BIN_DIR)/subset_barrier_software_test
CXXFLAGS := --musa-path=$(MUSA_HOME) -I$(MUSA_HOME)/include -I$(MUSA_HOME)/include/cccl -std=c++17 -O2 -mtgpu $(MCC_GENCODE) -I../../compat/mccl/include \
  -I../../src -I$(MCCL_INCLUDE) -I$(MCCL_INCLUDE)/mccl_device $(MCCL_EXTRA_CXXFLAGS)
LDFLAGS := -L$(MUSA_HOME)/lib -Wl,-rpath,$(MUSA_HOME)/lib -lmusart $(MCCL_EXTRA_LDFLAGS)
DEPFLAGS = -MMD -MP -MF $@.d -MT $@
BUILD_RULES_HASH := $(shell sha256sum $(lastword $(MAKEFILE_LIST)) | cut -d' ' -f1)
CONFIG_HASH := $(shell printf '%s\n' \
  '$(MCC)' '$(CXXFLAGS)' '$(LDFLAGS)' '$(MCCL_HOME)' '$(MUSA_HOME)' '$(BUILD_RULES_HASH)' \
  | sha256sum | cut -d' ' -f1)
CONFIG_STAMP := $(BIN_DIR)/.config/build-$(CONFIG_HASH)

$(CONFIG_STAMP):
	@mkdir -p $(@D)
	@rm -f $(@D)/build-*
	@touch $@

.PHONY: all clean

all: $(TARGETS)

$(TARGETS): $(CONFIG_STAMP)

$(BIN_DIR)/barrier_sync_subset_test: barrier_sync_subset_test.cu
	@mkdir -p $(@D)
	$(MCC) $(CXXFLAGS) $(DEPFLAGS) -o $@ $< $(LDFLAGS)

$(BIN_DIR)/memory_order_atomic_test: memory_order_atomic_test.cu ../../compat/mccl/include/generated/nccl_m2n_atomic_primitives.h
	@mkdir -p $(@D)
	$(MCC) $(CXXFLAGS) $(DEPFLAGS) -o $@ $< $(LDFLAGS)

$(BIN_DIR)/tma_lsu_contract_test: tma_lsu_contract_test.cu ../../compat/mccl/include/nccl_m2n_tma_lsu_compat.h
	@mkdir -p $(@D)
	$(MCC) $(CXXFLAGS) $(DEPFLAGS) -o $@ $< $(LDFLAGS)

$(BIN_DIR)/pipe_memory_tma_integration_test: pipe_memory_tma_integration_test.cu \
  ../../compat/mccl/include/nccl_m2n_backend.h \
  ../../compat/mccl/include/nccl_m2n_memory_order_compat.h \
  ../../compat/mccl/include/generated/nccl_m2n_atomic_primitives.h \
  ../../compat/mccl/include/nccl_m2n_tma_lsu_compat.h
	@mkdir -p $(@D)
	$(MCC) $(CXXFLAGS) $(DEPFLAGS) -o $@ $< $(LDFLAGS)

$(BIN_DIR)/shared_vector_address_space_ab: shared_vector_address_space_ab.cu
	@mkdir -p $(@D)
	$(MCC) $(CXXFLAGS) $(DEPFLAGS) -o $@ $< $(LDFLAGS)

$(BIN_DIR)/subset_barrier_software_test: subset_barrier_software_test.cu \
  ../../compat/mccl/include/nccl_m2n_subset_barrier_compat.h
	@mkdir -p $(@D)
	$(MCC) $(CXXFLAGS) $(DEPFLAGS) -o $@ $< $(LDFLAGS)

-include $(TARGETS:%=%.d)

clean:
	rm -rf $(BIN_DIR)
