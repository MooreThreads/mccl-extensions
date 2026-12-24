# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.18)
project(MCCLEPPackageConsumer LANGUAGES CXX)

find_package(MCCLEP CONFIG REQUIRED)

add_executable(mccl_ep_package_smoke main.cpp)
option(MCCL_EP_CONSUMER_STATIC "Consume the installed static library" OFF)
if(MCCL_EP_CONSUMER_STATIC)
  target_link_libraries(mccl_ep_package_smoke PRIVATE MCCLEP::mccl_ep_static)
else()
  target_link_libraries(mccl_ep_package_smoke PRIVATE MCCLEP::MCCLEP)
endif()
