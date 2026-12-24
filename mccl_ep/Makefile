# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

EP_REPO_ROOT := $(abspath ..)
include $(EP_REPO_ROOT)/makefiles/ep.mk

.DEFAULT_GOAL := all
.PHONY: all lib clean check_mccl ep_test ep_bench ep_unit_tests package wheel install manifest
OBJDIR := $(BUILDDIR)/obj/mccl_ep
LIBDIR := $(BUILDDIR)/lib
INCDIR := $(BUILDDIR)/include
DST_DIR := $(BUILDDIR)/test/mccl_ep
PACKAGE_OUTPUT_DIR ?= $(BUILDDIR)/pkg
PREFIX ?= /usr/local/musa
DESTDIR ?=
MPI ?= 0

MP_ARCHES := $(shell echo '$(MCC_GENCODE)' | grep -oE 'mp_[0-9]+' | sed 's/mp_//')
ifeq ($(strip $(MP_ARCHES)),)
$(error MCC_GENCODE must select a MUSA mp_22+ architecture)
endif
ifneq ($(findstring sm_,$(MCC_GENCODE)),)
$(error MCC_GENCODE does not accept CUDA sm_* architectures)
endif
ifneq ($(shell for arch in $(MP_ARCHES); do test $$arch -ge 22 || echo unsupported; done),)
$(error MCCL EP requires mp_22+)
endif

_MCCL_EP_LSA_TEAM_SIZE_MIN ?= 4
_MCCL_EP_LSA_TEAM_SIZE_MAX ?= 32
_MCCL_EP_NUM_LSA_TEAMS_LIST ?= 1 2 3 4 8
MCCL_EP_EXTRA_MTMUFLAGS ?=
MCCL_EP_ENABLE_MUPTI ?= 0
ifeq ($(MCCL_EP_ENABLE_MUPTI),1)
BENCH_MUPTI_FLAGS := -DMCCL_EP_ENABLE_MUPTI=1
BENCH_MUPTI_LIBS := -lmupti
endif
INCFLAGS := -I. -Iinclude -Idevice -I$(MCCL_INC)
MTMUFLAGS := -x musa -mtgpu -fPIC -pthread -fvisibility=hidden $(CXXSTD) $(MCC_GENCODE) $(INCFLAGS)
MTMUFLAGS += -D_MCCL_EP_LSA_TEAM_SIZE_MIN=$(_MCCL_EP_LSA_TEAM_SIZE_MIN)
MTMUFLAGS += -D_MCCL_EP_LSA_TEAM_SIZE_MAX=$(_MCCL_EP_LSA_TEAM_SIZE_MAX)
MTMUFLAGS += $(foreach count,$(_MCCL_EP_NUM_LSA_TEAMS_LIST),-D_MCCL_EP_NUM_LSA_TEAMS_$(count)=1)
MTMUFLAGS += $(MCCL_EP_EXTRA_MTMUFLAGS)
HOST_OBJ := $(OBJDIR)/mccl_ep.o
DEVICE_OBJ := $(OBJDIR)/device/low_latency.o $(OBJDIR)/device/hybridep_adapter.o $(OBJDIR)/device/ll_layout_adapter.o
ALL_OBJ := $(HOST_OBJ) $(DEVICE_OBJ)
LIBTARGET := $(LIBDIR)/libmccl_ep_static.a
SOLIBTARGET := $(LIBDIR)/libmccl_ep.so
SOLIBVERSION := $(LIBDIR)/libmccl_ep.so.$(MCCL_EP_VERSION)
SOLIBMAJOR := $(firstword $(subst ., ,$(MCCL_EP_VERSION)))

all: lib
ifeq ($(MPI),1)
all: ep_test ep_bench
endif

check_mccl:
	$(PYTHON) $(EP_REPO_ROOT)/scripts/check_ep_dependencies.py --mccl-root "$(MCCL_ROOT)" --musa-home "$(MUSA_HOME)" --build-dir "$(BUILDDIR)"

$(ALL_OBJ): | check_mccl

lib: check_mccl $(LIBTARGET) $(SOLIBTARGET) $(INCDIR)/mccl_ep.h

$(OBJDIR)/%.o: %.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCFLAGS) -fvisibility=default -MMD -MP -c $< -o $@

$(OBJDIR)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(MCC) $(MTMUFLAGS) -MMD -MP -c $< -o $@

$(LIBTARGET): $(ALL_OBJ)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(SOLIBTARGET): $(ALL_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) -shared -Wl,--no-undefined -Wl,-soname,libmccl_ep.so.$(SOLIBMAJOR) -o $(SOLIBVERSION) $^ -L$(MCCL_LIBDIR) -lmccl $(LDFLAGS)
	ln -sfn $(notdir $(SOLIBVERSION)) $(LIBDIR)/libmccl_ep.so.$(SOLIBMAJOR)
	ln -sfn libmccl_ep.so.$(SOLIBMAJOR) $@

$(INCDIR)/mccl_ep.h: include/mccl_ep.h
	@mkdir -p $(dir $@)
	cp $< $@

EP_TEST_FLAGS := -x musa -mtgpu $(MCC_GENCODE) $(CXXSTD) -fPIC -I$(INCDIR) -I$(MCCL_INC) $(MPI_CFLAGS) -DMPI_SUPPORT
EP_TEST_LIBS := -L$(LIBDIR) -L$(MCCL_LIBDIR) -lmccl_ep -lmccl $(MPI_LDFLAGS) -L$(MUSA_LIB) -lmusart -lmusa -lpthread -lrt -ldl -latomic

ifeq ($(MPI),1)
ep_test: lib $(DST_DIR)/ep_test
ep_bench: lib $(DST_DIR)/ep_bench
$(DST_DIR)/%.o: %.cu | lib
	@mkdir -p $(dir $@)
	$(MCC) $(EP_TEST_FLAGS) -c $< -o $@
$(DST_DIR)/ep_test: $(DST_DIR)/ep_test.o $(SOLIBTARGET)
	$(MCC) -o $@ $< $(EP_TEST_LIBS)
.PHONY: force_bench_config
$(OBJDIR)/ep_bench.config: force_bench_config
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(MCCL_EP_ENABLE_MUPTI)' | cmp -s - $@ || printf '%s\n' '$(MCCL_EP_ENABLE_MUPTI)' > $@
$(DST_DIR)/ep_bench.o: ep_bench.cu $(OBJDIR)/ep_bench.config | lib
	@mkdir -p $(dir $@)
	$(MCC) $(EP_TEST_FLAGS) $(BENCH_MUPTI_FLAGS) -c $< -o $@
$(DST_DIR)/ep_bench: $(DST_DIR)/ep_bench.o $(SOLIBTARGET)
	$(MCC) -o $@ $< $(EP_TEST_LIBS) $(BENCH_MUPTI_LIBS)
else
ep_test ep_bench:
	@echo "Use MPI=1 to build EP test and benchmark executables"; exit 1
endif

ep_unit_tests: lib
	$(MAKE) -C tests MCCL_EP_BUILDDIR="$(BUILDDIR)" MCCL_ROOT="$(MCCL_ROOT)" MUSA_HOME="$(MUSA_HOME)"

manifest: lib
	$(PYTHON) $(EP_REPO_ROOT)/scripts/ep_manifest.py --build-dir "$(BUILDDIR)" --mccl-root "$(MCCL_ROOT)" --musa-home "$(MUSA_HOME)" --arch="$(MCC_GENCODE)"

package: manifest
	$(PYTHON) $(EP_REPO_ROOT)/scripts/package_ep.py --build-dir "$(BUILDDIR)" --output-dir "$(PACKAGE_OUTPUT_DIR)"

wheel: manifest
	$(PYTHON) $(EP_REPO_ROOT)/scripts/build_ep_wheel.py --build-dir "$(BUILDDIR)" --output-dir "$(PACKAGE_OUTPUT_DIR)"

install: manifest
	$(PYTHON) $(EP_REPO_ROOT)/scripts/package_ep.py --build-dir "$(BUILDDIR)" --prefix "$(DESTDIR)$(PREFIX)"

clean:
	rm -rf $(OBJDIR) $(LIBTARGET) $(LIBDIR)/libmccl_ep.so* $(INCDIR)/mccl_ep.h $(DST_DIR)

-include $(ALL_OBJ:.o=.d)
