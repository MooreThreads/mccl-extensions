// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <mccl_ep.h>

int main() {
    int version = 0;
    return mcclEpGetVersion(&version) == mcclSuccess ? 0 : 1;
}
