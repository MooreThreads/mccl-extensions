# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

EP_REPO_ROOT := $(abspath ../..)
include $(EP_REPO_ROOT)/makefiles/ep.mk

.DEFAULT_GOAL := all
LIBDIR := $(BUILDDIR)/lib
DST_DIR := $(BUILDDIR)/test/mccl_ep
TEST_SRCS := test_tensor_create.cu test_lifecycle.cu test_ht_stale_routing_map.cu test_ht_bwd.cu test_output_layout.cu test_handle_maps.cu test_ht_expert_layout.cu
TEST_BINS := $(TEST_SRCS:%.cu=$(DST_DIR)/%)
TEST_FLAGS := -x musa -mtgpu $(MCC_GENCODE) $(CXXSTD) -fPIC -I. -I.. -I../include -I$(MCCL_INC) $(MPI_CFLAGS) -DMPI_SUPPORT
TEST_LIBS := -L$(LIBDIR) -L$(MCCL_LIBDIR) -lmccl_ep -lmccl $(MPI_LDFLAGS) -L$(MUSA_LIB) -lmusart -lmusa -lpthread -lrt -ldl -latomic

.PHONY: all clean
all: $(TEST_BINS)

$(DST_DIR)/%.o: %.cu test_common.h ../mccl_ep_test_internal.h
	@mkdir -p $(dir $@)
	$(MCC) $(TEST_FLAGS) -c $< -o $@

$(DST_DIR)/%: $(DST_DIR)/%.o $(LIBDIR)/libmccl_ep.so
	$(MCC) -o $@ $< $(TEST_LIBS)

$(DST_DIR)/test_ht_expert_layout: $(DST_DIR)/test_ht_expert_layout.o $(LIBDIR)/libmccl_ep_static.a
	$(MCC) -o $@ $< $(LIBDIR)/libmccl_ep_static.a $(filter-out -lmccl_ep,$(TEST_LIBS))

clean:
	rm -f $(TEST_BINS) $(TEST_BINS:%=%.o)
