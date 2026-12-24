# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading

# Lifecycle and submissions share native process-global state. RLock permits
# high-level facade calls to use the same lock as the ctypes entry points.
NATIVE_CALL_LOCK = threading.RLock()
