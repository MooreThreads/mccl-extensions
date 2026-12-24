<!--
This file has been modified by Moore Threads Technology Co., Ltd.
Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
-->

# MCCL M2N tests

Build from the repository root with `make m2n-mccl-tests`, or use
`make -C mccl_m2n/tests MCCL_HOME=/path/to/mccl MUSA_HOME=/path/to/musa`.
The default Makefile selects the MCCL backend. GoogleTest is resolved from the
system (`libgtest-dev`) or `GTEST_SOURCE_ROOT`; MPI flags use `mpicxx`.

Shared test sources in this directory use upstream API names and local adapters
in `mccl/`. Keep these sources and `compat/mccl/`; they are used by MCCL tests.
`mccl/bin/basic_api_test_local` and `basic_api_test_mpi` are the native runners.
`run_basic_api_tests.sh` invokes the MPI binary; `run_cta_count_regression.sh`
starts a new local process for each CTA count. `run_pack_replica_regression.sh` repeats the 240x240 PACK role-change cases
on one runtime with a 64 KiB staging bucket.
Tests in `mccl/` cover MUSA memory ordering, barriers, shared-address behavior
and runtime integration.
