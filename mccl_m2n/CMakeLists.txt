# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE.txt for more license information.

cmake_minimum_required(VERSION 3.18)
# Keep the build, archive name, and installer version tied to the public header.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/mccl_m2n.h" _m2n_header)
foreach(part IN ITEMS MAJOR MINOR PATCH)
  string(REGEX MATCH "#define MCCL_M2N_${part} ([0-9]+)" _match "${_m2n_header}")
  if(NOT _match)
    message(FATAL_ERROR "Missing MCCL_M2N_${part} in the public header")
  endif()
  set(_m2n_${part} "${CMAKE_MATCH_1}")
endforeach()
project(MCCLM2N VERSION "${_m2n_MAJOR}.${_m2n_MINOR}.${_m2n_PATCH}" LANGUAGES NONE)
find_program(MCCL_M2N_MAKE NAMES gmake make REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(MCCL_HOME "$ENV{MCCL_HOME}" CACHE PATH "External MCCL package")
set(MUSA_HOME "$ENV{MUSA_HOME}" CACHE PATH "MUSA toolkit")
foreach(root IN ITEMS MCCL_HOME MUSA_HOME)
  if(NOT ${root})
    set(${root} "/usr/local/musa" CACHE PATH "Dependency prefix" FORCE)
  endif()
endforeach()
set(MCC_GENCODE "--cuda-gpu-arch=mp_31" CACHE STRING "MUSA GPU architecture flags")
set(MCCL_M2N_BUILDDIR "${CMAKE_CURRENT_BINARY_DIR}/native" CACHE PATH "Native artifacts")
option(MCCL_M2N_BUILD_TESTS "Build MCCL tests" OFF)
option(MCCL_M2N_BUILD_BENCH "Build MCCL benchmarks" OFF)
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "/usr/local/musa" CACHE PATH "Install prefix" FORCE)
endif()
set(_args "MCCL_HOME=${MCCL_HOME}" "MUSA_HOME=${MUSA_HOME}"
  "MCC_GENCODE=${MCC_GENCODE}" "BUILDDIR=${MCCL_M2N_BUILDDIR}")
add_custom_target(mccl_m2n ALL
  COMMAND "${MCCL_M2N_MAKE}" -C "${CMAKE_CURRENT_SOURCE_DIR}" all ${_args}
  BYPRODUCTS "${MCCL_M2N_BUILDDIR}/libmccl_m2n.so"
  USES_TERMINAL VERBATIM)
if(MCCL_M2N_BUILD_TESTS)
  add_custom_target(mccl_m2n_tests ALL
    COMMAND "${MCCL_M2N_MAKE}" -C "${CMAKE_CURRENT_SOURCE_DIR}" tests ${_args}
    DEPENDS mccl_m2n USES_TERMINAL VERBATIM)
endif()
if(MCCL_M2N_BUILD_BENCH)
  add_custom_target(mccl_m2n_bench ALL
    COMMAND "${MCCL_M2N_MAKE}" -C "${CMAKE_CURRENT_SOURCE_DIR}" bench ${_args}
    DEPENDS mccl_m2n USES_TERMINAL VERBATIM)
endif()
add_custom_target(mccl_m2n_package
  COMMAND "${MCCL_M2N_MAKE}" -C "${CMAKE_CURRENT_SOURCE_DIR}" package ${_args}
  DEPENDS mccl_m2n USES_TERMINAL VERBATIM)
# Use the same binary payload and public header as Make, including DESTDIR.
configure_file(cmake/install.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/install-m2n.cmake" @ONLY)
install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/install-m2n.cmake")
