# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Standalone MCCL/MUSA build for the M2N contrib extension.

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
MUSA_HOME ?= /usr/local/musa
MCCL_HOME ?=
MCC ?= $(MUSA_HOME)/bin/mcc
MCC_MIN_VERSION ?= 5.3.0
MCCL_LIBDIR ?= $(if $(strip $(MCCL_HOME)),$(firstword $(wildcard $(MCCL_HOME)/lib $(MCCL_HOME)/lib64)))
BUILDDIR ?= $(ROOT)/build/mccl
M2N_PUBLIC_HEADER := $(ROOT)/src/mccl_m2n.h
M2N_MAJOR := $(shell sed -n 's/^#define MCCL_M2N_MAJOR //p' $(M2N_PUBLIC_HEADER))
M2N_MINOR := $(shell sed -n 's/^#define MCCL_M2N_MINOR //p' $(M2N_PUBLIC_HEADER))
M2N_PATCH := $(shell sed -n 's/^#define MCCL_M2N_PATCH //p' $(M2N_PUBLIC_HEADER))
M2N_SOVERSION := $(M2N_MAJOR)
M2N_VERSION := $(M2N_MAJOR).$(M2N_MINOR).$(M2N_PATCH)
M2N_SONAME ?= libmccl_m2n.so.$(M2N_SOVERSION)
COMMA := ,
M2N_EXPORT_MAP ?= $(ROOT)/compat/mccl/mccl_m2n.map
TARGET := $(BUILDDIR)/libmccl_m2n.so
SONAME_TARGET := $(BUILDDIR)/libmccl_m2n.so.$(M2N_SOVERSION)
REAL_TARGET := $(BUILDDIR)/libmccl_m2n.so.$(M2N_VERSION)

HOST_SRCS := $(wildcard $(ROOT)/src/*.cc)
DEVICE_SRCS := $(wildcard $(ROOT)/src/*.cu)
HOST_OBJS := $(patsubst $(ROOT)/src/%.cc,$(BUILDDIR)/obj/host/%.o,$(HOST_SRCS))
DEVICE_OBJS := $(patsubst $(ROOT)/src/%.cu,$(BUILDDIR)/obj/device/%.o,$(DEVICE_SRCS))
OBJECTS := $(HOST_OBJS) $(DEVICE_OBJS)
OBJECT_DEPS := $(OBJECTS:.o=.d)

MCC_GENCODE ?= --cuda-gpu-arch=mp_31
MCCL_EXTRA_CXXFLAGS ?=
COMMON_FLAGS := -std=c++17 -O2 -fPIC -pthread \
	-DMCCL_M2N_BACKEND_MCCL=1 -DNCCL_OS_LINUX=1 \
	-I$(ROOT)/compat/mccl/include -I$(ROOT)/src -I$(ROOT)/third_party \
	-I$(MCCL_HOME)/include -I$(MCCL_HOME)/include/mccl_device \
	-I$(MUSA_HOME)/include -I$(MUSA_HOME)/include/cccl \
	-include $(ROOT)/compat/mccl/include/nccl_m2n_backend.h \
	$(MCCL_EXTRA_CXXFLAGS)
HOST_FLAGS := $(COMMON_FLAGS) -x musa -mtgpu $(MCC_GENCODE)
DEVICE_FLAGS := $(COMMON_FLAGS) -mtgpu $(MCC_GENCODE)
LDFLAGS := -L$(MCCL_LIBDIR) -L$(MUSA_HOME)/lib -Wl,--no-as-needed \
	-lmccl -lmusart -Wl,-rpath,'$$ORIGIN'

.PHONY: all tests runtime-smoke preflight clean

all: $(TARGET)

RUNTIME_SMOKE_BUILDDIR := $(BUILDDIR)/runtime-smoke
RUNTIME_SMOKE_BINDIR := $(ROOT)/tests/mccl/bin
RUNTIME_SMOKE_HELPER := $(RUNTIME_SMOKE_BUILDDIR)/test_helpers.o
RUNTIME_SMOKE_DIRECT_OBJ := $(RUNTIME_SMOKE_BUILDDIR)/runtime_ready_direct_smoke.o
RUNTIME_SMOKE_PIPE_OBJ := $(RUNTIME_SMOKE_BUILDDIR)/runtime_ready_pipe_smoke.o
MCCL_LSA_AB_OBJ := $(RUNTIME_SMOKE_BUILDDIR)/mccl_lsa_pointer_ab_test.o
SHARED_VECTOR_AB_OBJ := $(RUNTIME_SMOKE_BUILDDIR)/shared_vector_address_space_ab.o
RUNTIME_SMOKE_PLUGIN := $(RUNTIME_SMOKE_BINDIR)/libmccl_m2n.so
RUNTIME_SMOKE_FLAGS := -I$(ROOT)/tests \
	-include $(ROOT)/tests/mccl/runtime_ready_test_compat.h
RUNTIME_SMOKE_TARGETS := \
	$(RUNTIME_SMOKE_BINDIR)/runtime_ready_direct_smoke \
	$(RUNTIME_SMOKE_BINDIR)/runtime_ready_pipe_smoke \
	$(RUNTIME_SMOKE_BINDIR)/runtime_ready_mccl_lsa_pointer_ab \
	$(RUNTIME_SMOKE_BINDIR)/runtime_ready_shared_vector_address_space_ab \
	$(RUNTIME_SMOKE_PLUGIN)
RUNTIME_SMOKE_OBJECTS := $(RUNTIME_SMOKE_HELPER) $(RUNTIME_SMOKE_DIRECT_OBJ) \
	$(RUNTIME_SMOKE_PIPE_OBJ) $(MCCL_LSA_AB_OBJ) $(SHARED_VECTOR_AB_OBJ)
RUNTIME_SMOKE_DEPS := $(RUNTIME_SMOKE_OBJECTS:.o=.d)

# Keep object reuse safe across source edits and build configuration changes.
# Dependency files make header edits precise; content-addressed stamps invalidate
# objects only when the compiler/flags/toolchain roots actually change.
DEPFLAGS = -MMD -MP -MF $(@:.o=.d) -MT $@
BUILD_RULES_HASH := $(shell sha256sum $(lastword $(MAKEFILE_LIST)) | cut -d' ' -f1)
COMPILE_CONFIG_HASH := $(shell printf '%s\n' \
	'$(MCC)' '$(HOST_FLAGS)' '$(DEVICE_FLAGS)' '$(RUNTIME_SMOKE_FLAGS)' \
	'$(MCCL_HOME)' '$(MUSA_HOME)' '$(BUILD_RULES_HASH)' | sha256sum | cut -d' ' -f1)
LINK_CONFIG_HASH := $(shell printf '%s\n' \
	'$(MCC)' '$(MCC_GENCODE)' '$(LDFLAGS)' '$(M2N_SONAME)' '$(M2N_EXPORT_MAP)' '$(OBJECTS)' '$(BUILD_RULES_HASH)' \
	| sha256sum | cut -d' ' -f1)
COMPILE_CONFIG_STAMP := $(BUILDDIR)/.config/compile-$(COMPILE_CONFIG_HASH)
LINK_CONFIG_STAMP := $(BUILDDIR)/.config/link-$(LINK_CONFIG_HASH)

$(COMPILE_CONFIG_STAMP):
	@mkdir -p $(@D)
	@rm -f $(@D)/compile-*
	@touch $@

$(LINK_CONFIG_STAMP):
	@mkdir -p $(@D)
	@rm -f $(@D)/link-*
	@touch $@

tests: preflight
	$(MAKE) -C $(ROOT)/tests -f Makefile.mccl MCCL_HOME=$(MCCL_HOME) MUSA_HOME=$(MUSA_HOME) MCC=$(MCC) \
		MCC_GENCODE='$(MCC_GENCODE)'
	$(MAKE) -C $(ROOT)/tests/mccl MCCL_HOME=$(MCCL_HOME) MUSA_HOME=$(MUSA_HOME) MCC=$(MCC) \
		MCC_GENCODE='$(MCC_GENCODE)'

runtime-smoke: $(TARGET) $(RUNTIME_SMOKE_TARGETS)

$(RUNTIME_SMOKE_HELPER): $(ROOT)/tests/test_helpers.cu $(COMPILE_CONFIG_STAMP) | preflight
	@mkdir -p $(@D)
	$(MCC) $(HOST_FLAGS) $(RUNTIME_SMOKE_FLAGS) $(DEPFLAGS) -c -o $@ $<

$(RUNTIME_SMOKE_DIRECT_OBJ): $(ROOT)/tests/mccl/runtime_ready_smoke.cu $(COMPILE_CONFIG_STAMP) | preflight
	@mkdir -p $(@D)
	$(MCC) $(DEVICE_FLAGS) $(RUNTIME_SMOKE_FLAGS) $(DEPFLAGS) -DM2N_RUNTIME_SMOKE_DIRECT=1 -c -o $@ $<

$(RUNTIME_SMOKE_PIPE_OBJ): $(ROOT)/tests/mccl/runtime_ready_smoke.cu $(COMPILE_CONFIG_STAMP) | preflight
	@mkdir -p $(@D)
	$(MCC) $(DEVICE_FLAGS) $(RUNTIME_SMOKE_FLAGS) $(DEPFLAGS) -DM2N_RUNTIME_SMOKE_PIPE=1 -c -o $@ $<

$(MCCL_LSA_AB_OBJ): $(ROOT)/tests/mccl/mccl_lsa_pointer_ab_test.cu $(COMPILE_CONFIG_STAMP) | preflight
	@mkdir -p $(@D)
	$(MCC) -std=c++17 -O2 -pthread -x musa -mtgpu $(MCC_GENCODE) \
		-I$(MCCL_HOME)/include -I$(MCCL_HOME)/include/mccl_device \
		-I$(MUSA_HOME)/include -I$(MUSA_HOME)/include/cccl $(DEPFLAGS) -c -o $@ $<

$(SHARED_VECTOR_AB_OBJ): $(ROOT)/tests/mccl/shared_vector_address_space_ab.cu $(COMPILE_CONFIG_STAMP) | preflight
	@mkdir -p $(@D)
	$(MCC) -std=c++17 -O2 -pthread -x musa -mtgpu $(MCC_GENCODE) \
		-I$(MUSA_HOME)/include -I$(MUSA_HOME)/include/cccl $(DEPFLAGS) -c -o $@ $<

$(RUNTIME_SMOKE_BINDIR)/runtime_ready_direct_smoke: $(RUNTIME_SMOKE_DIRECT_OBJ) $(RUNTIME_SMOKE_HELPER) \
	$(TARGET) $(LINK_CONFIG_STAMP)
	@mkdir -p $(@D)
	$(MCC) -mtgpu $(MCC_GENCODE) -o $@ $(RUNTIME_SMOKE_DIRECT_OBJ) $(RUNTIME_SMOKE_HELPER) \
		-L$(BUILDDIR) -Wl,--no-as-needed -lmccl_m2n $(LDFLAGS) -Wl,-rpath,'$$ORIGIN'

$(RUNTIME_SMOKE_BINDIR)/runtime_ready_pipe_smoke: $(RUNTIME_SMOKE_PIPE_OBJ) $(RUNTIME_SMOKE_HELPER) \
	$(TARGET) $(LINK_CONFIG_STAMP)
	@mkdir -p $(@D)
	$(MCC) -mtgpu $(MCC_GENCODE) -o $@ $(RUNTIME_SMOKE_PIPE_OBJ) $(RUNTIME_SMOKE_HELPER) \
		-L$(BUILDDIR) -Wl,--no-as-needed -lmccl_m2n $(LDFLAGS) -Wl,-rpath,'$$ORIGIN'

$(RUNTIME_SMOKE_PLUGIN): $(TARGET)
	@mkdir -p $(@D)
	cp $(TARGET) $@
	ln -sfn $(notdir $@) $(RUNTIME_SMOKE_BINDIR)/libmccl_m2n.so.$(M2N_SOVERSION)

$(RUNTIME_SMOKE_BINDIR)/runtime_ready_mccl_lsa_pointer_ab: $(MCCL_LSA_AB_OBJ) $(LINK_CONFIG_STAMP)
	@mkdir -p $(@D)
	$(MCC) -mtgpu $(MCC_GENCODE) -o $@ $(MCCL_LSA_AB_OBJ) $(LDFLAGS)

$(RUNTIME_SMOKE_BINDIR)/runtime_ready_shared_vector_address_space_ab: $(SHARED_VECTOR_AB_OBJ) $(LINK_CONFIG_STAMP)
	@mkdir -p $(@D)
	$(MCC) -mtgpu $(MCC_GENCODE) -o $@ $(SHARED_VECTOR_AB_OBJ) $(LDFLAGS)

preflight:
	@test -n "$(MCCL_HOME)" || { echo "MCCL_HOME must point to a complete prebuilt MCCL package" >&2; exit 2; }
	@test -x "$(MCC)" || { echo "missing MUSA compiler: $(MCC)" >&2; exit 2; }
	@version="$$($(MCC) --version 2>&1 | awk '/^mcc version / {print $$3; exit}')"; \
	  test -n "$$version" || { echo "cannot determine mcc version" >&2; exit 2; }; \
	  lowest="$$(printf '%s\n' "$(MCC_MIN_VERSION)" "$$version" | sort -V | head -n1)"; \
	  test "$$lowest" = "$(MCC_MIN_VERSION)" || \
	    { echo "mcc $$version is unsupported; require >= $(MCC_MIN_VERSION)" >&2; exit 2; }
	@test -f "$(MCCL_HOME)/include/mccl.h" || { echo "missing MCCL public headers" >&2; exit 2; }
	@test -f "$(MCCL_HOME)/include/mccl_device.h" || { echo "missing MCCL Device API headers" >&2; exit 2; }
	@test -d "$(MCCL_HOME)/include/mccl_device" || { echo "missing MCCL Device API include tree" >&2; exit 2; }
	@test -n "$(MCCL_LIBDIR)" || { echo "MCCL_HOME has no lib/ or lib64/" >&2; exit 2; }
	@test -n "$(firstword $(wildcard $(MCCL_LIBDIR)/libmccl.so $(MCCL_LIBDIR)/libmccl.so.*))" || \
	  { echo "MCCL package has no shared libmccl.so" >&2; exit 2; }

$(OBJECTS): $(COMPILE_CONFIG_STAMP) | preflight

$(BUILDDIR)/obj/host/%.o: $(ROOT)/src/%.cc
	@mkdir -p $(@D)
	$(MCC) $(HOST_FLAGS) $(DEPFLAGS) -c -o $@ $<

$(BUILDDIR)/obj/device/%.o: $(ROOT)/src/%.cu
	@mkdir -p $(@D)
	$(MCC) $(DEVICE_FLAGS) $(DEPFLAGS) -c -o $@ $<

$(REAL_TARGET): $(OBJECTS) $(LINK_CONFIG_STAMP) $(M2N_EXPORT_MAP)
	@mkdir -p $(@D)
	$(MCC) -shared -mtgpu $(MCC_GENCODE) -Wl,-soname,$(M2N_SONAME) \
		-o $@ $(OBJECTS) $(LDFLAGS) $(if $(M2N_EXPORT_MAP),-Wl$(COMMA)--version-script=$(M2N_EXPORT_MAP))
	@readelf -d $@ | grep -q 'Shared library: \[libmccl.so'
	@readelf -d $@ | grep -q 'Shared library: \[libmusart.so'
	@! readelf -d $@ | grep -Eq 'Shared library: \[(libnccl|libcudart)\.so'
	@{ \
	  echo '# MCCL M2N binary dependency audit'; \
	  echo; \
	  echo '```'; \
	  readelf -d $@ | grep 'Shared library:'; \
	  echo '```'; \
	} > $@.audit.md

$(SONAME_TARGET): $(REAL_TARGET)
	ln -sfn $(notdir $(REAL_TARGET)) $@

$(TARGET): $(SONAME_TARGET)
	cp -f $(REAL_TARGET) $@
	cp -f $(REAL_TARGET).audit.md $@.audit.md

-include $(OBJECT_DEPS) $(RUNTIME_SMOKE_DEPS)

clean:
	rm -rf $(BUILDDIR)
	rm -rf $(RUNTIME_SMOKE_BINDIR)
	$(MAKE) -C $(ROOT)/tests -f Makefile.mccl clean
	$(MAKE) -C $(ROOT)/tests/mccl clean
