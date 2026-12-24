#!/usr/bin/env bash
# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX=/usr/local/musa
while [[ $# -gt 0 ]]; do
  case "$1" in
    --install) shift ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    *) echo "Usage: $0 [--install] [--prefix DIR] (default: /usr/local/musa)" >&2; exit 2 ;;
  esac
done
mkdir -p "${PREFIX}"
cp -a "${PACKAGE_DIR}/include" "${PACKAGE_DIR}/lib" "${PACKAGE_DIR}/share" "${PREFIX}/"
