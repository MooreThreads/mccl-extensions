# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""Grouped M2N reshard submission (``mcclM2nGroup*``)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from ._runtime import NATIVE_CALL_LOCK
from . import _bindings as _m2n_bindings


def group_start() -> None:
    """Begin recording :func:`reshard` calls for fused submission at :func:`group_end`."""

    with NATIVE_CALL_LOCK:
        _m2n_bindings.group_start()


def group_end() -> None:
    """Close the outermost group and issue recorded reshard calls."""

    with NATIVE_CALL_LOCK:
        _m2n_bindings.group_end()


def group_abort() -> None:
    """Discard the active group without issuing recorded reshard calls."""

    with NATIVE_CALL_LOCK:
        _m2n_bindings.group_abort()


@contextmanager
def group() -> Iterator[None]:
    """Context manager pairing :func:`group_start` with :func:`group_end` or :func:`group_abort`."""

    group_start()
    try:
        yield
    except BaseException:
        group_abort()
        raise
    else:
        group_end()


__all__ = ["group", "group_abort", "group_end", "group_start"]
