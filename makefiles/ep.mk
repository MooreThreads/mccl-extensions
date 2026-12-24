# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

MUSA_HOME ?= /usr/local/musa
MCC ?= $(MUSA_HOME)/bin/mcc --musa-path=$(MUSA_HOME)
ifeq ($(origin CXX),default)
CXX = $(MCC)
endif
MCC_GENCODE ?= --cuda-gpu-arch=mp_31
CXXSTD := -std=c++17
MUSA_LIB := $(if $(wildcard $(MUSA_HOME)/lib/libmusart.so),$(MUSA_HOME)/lib,$(MUSA_HOME)/lib64)
MCCL_ROOT ?= $(if $(MCCL_HOME),$(MCCL_HOME),/usr/local/musa)
MCCL_LIBDIR := $(if $(wildcard $(MCCL_ROOT)/lib/libmccl.so),$(MCCL_ROOT)/lib,$(MCCL_ROOT)/lib64)
MCCL_INC := $(MCCL_ROOT)/include
MCCL_EP_BUILDDIR ?= $(if $(BUILDDIR),$(abspath $(BUILDDIR)),$(EP_REPO_ROOT)/build/mccl_ep)
override BUILDDIR := $(abspath $(MCCL_EP_BUILDDIR))
MCCL_EP_VERSION := $(strip $(shell cat $(EP_REPO_ROOT)/mccl_ep/VERSION))
PYTHON ?= python3
CXXFLAGS += -x musa -mtgpu $(CXXSTD) -fPIC -pthread -O3
LDFLAGS += -L$(MUSA_LIB) -lmusart -lmusa -latomic -pthread
MPI_CFLAGS ?= $(if $(MPI_HOME),-I$(MPI_HOME)/include,$(shell mpicxx --showme:compile 2>/dev/null))
MPI_LDFLAGS ?= $(if $(MPI_HOME),-L$(MPI_HOME)/lib -lmpi_cxx -lmpi,$(shell mpicxx --showme:link 2>/dev/null))
