#!/usr/bin/env bash
# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
prefix=/usr/local/musa
mccl_prefix=/usr/local/musa
musa_prefix=/usr/local/musa
action=install
dry_run=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [--install|--verify|--uninstall] [options]
  --prefix PATH       Installation prefix (default: /usr/local/musa)
  --mccl-prefix PATH  External MCCL prefix (default: /usr/local/musa)
  --musa-prefix PATH  MUSA toolkit prefix (default: /usr/local/musa)
  --dry-run           Print actions without changing files
  --help              Show this help

This is the combined MCCL Extensions C API package. It installs EP and M2N
from the payload shipped in this archive; no source tree or compiler is needed.
EOF
}

die() { echo "mccl-extensions: $*" >&2; exit 2; }
need_value() { [[ $# -ge 2 && -n $2 ]] || die "missing value for $1"; }

while (($#)); do
  case "$1" in
    --install) action=install; shift ;;
    --verify) action=verify; shift ;;
    --uninstall) action=uninstall; shift ;;
    --prefix) need_value "$@"; prefix=$2; shift 2 ;;
    --mccl-prefix) need_value "$@"; mccl_prefix=$2; shift 2 ;;
    --musa-prefix) need_value "$@"; musa_prefix=$2; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
for value in "$prefix" "$mccl_prefix" "$musa_prefix"; do
  [[ $value = /* && $value != *$'\n'* ]] || die "prefixes must be absolute paths"
done
prefix=${prefix%/}; [[ -n $prefix ]] || die "install prefix must not be /"
install_root=${DESTDIR:-}$prefix
ep_payload=$package_dir/components/mccl-ep
m2n_payload=$package_dir/components/mccl-m2n
root_share=$install_root/share/mccl-extensions
run() {
  if ((dry_run)); then printf '+ '; printf '%q ' "$@"; printf '\n'; else "$@"; fi
}

check_payload() {
  [[ -x $ep_payload/install.sh && -x $m2n_payload/install.sh ]] || die "incomplete C API payload"
  [[ -f $ep_payload/include/mccl_ep.h ]] || die "missing EP public header"
  [[ -f $m2n_payload/include/mccl_m2n.h ]] || die "missing M2N public header"
}

pc_escape() { local text=$1; text=${text//\\/\\\\}; printf '%s' "${text//\"/\\\"}"; }

configure_ep_metadata() {
  ((dry_run)) && return
  local mccl_lib=lib musa_lib=lib version= key value
  [[ -d $mccl_prefix/lib || ! -d $mccl_prefix/lib64 ]] || mccl_lib=lib64
  [[ -d $musa_prefix/lib || ! -d $musa_prefix/lib64 ]] || musa_lib=lib64
  while IFS=: read -r key value; do
    [[ $key != Version ]] || version=${value# }
  done < "$install_root/lib/pkgconfig/mccl-ep.pc"
  [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "invalid EP package version"
  cat > "$install_root/lib/pkgconfig/mccl-ep.pc" <<EOF
prefix=\${pcfiledir}/../..
libdir=\${prefix}/lib
includedir=\${prefix}/include
mccl_root=$(pc_escape "$mccl_prefix")
musa_home=$(pc_escape "$musa_prefix")

Name: mccl-ep
Description: MUSA expert parallelism extension for MCCL
Version: $version
Libs: -L"\${libdir}" -lmccl_ep -L"\${mccl_root}/$mccl_lib" -lmccl -L"\${musa_home}/$musa_lib" -lmusart -lmusa
Libs.private: -latomic -lpthread
Cflags: -I"\${includedir}" -I"\${mccl_root}/include" -I"\${musa_home}/include"
EOF
}

write_root_metadata() {
  ((dry_run)) && return
  mkdir -p "$root_share"
  cp -f "$package_dir/share/mccl-extensions/manifest.json" \
    "$package_dir/share/mccl-extensions/README.md" \
    "$package_dir/share/mccl-extensions/LICENSE.txt" \
    "$package_dir/share/mccl-extensions/NOTICE" \
    "$package_dir/share/mccl-extensions/THIRD_PARTY_NOTICES.md" "$root_share/"
  {
    # Enumerate only our payload, never unrelated files in a shared SDK prefix.
    for directory in include lib share; do
      (cd "$ep_payload" && find "$directory" \( -type f -o -type l \) -print)
    done
    cat "$install_root/share/mccl-m2n/install-manifest.txt"
    for name in manifest.json README.md LICENSE.txt NOTICE THIRD_PARTY_NOTICES.md install-manifest.txt; do
      printf 'share/mccl-extensions/%s\n' "$name"
    done
  } | sort -u > "$root_share/install-manifest.txt"
}

verify_install() {
  [[ -f $install_root/include/mccl_ep.h && -f $install_root/include/mccl_m2n.h ]] || die "missing public headers"
  [[ -f $install_root/share/mccl-extensions/manifest.json ]] || die "missing combined manifest"
  [[ -f $install_root/lib/libmccl_ep.so && -f $install_root/lib/libmccl_m2n.so ]] || die "missing installed libraries"
  [[ -f $install_root/share/mccl-m2n/install-manifest.txt ]] || die "missing M2N install manifest"
  echo "Verified MCCL Extensions C API package under $install_root"
}

case "$action" in
  install)
    check_payload
    previous_manifest=$root_share/install-manifest.txt
    previous=()
    if [[ -f $previous_manifest ]]; then
      mapfile -t previous < "$previous_manifest"
    fi
    run mkdir -p "$install_root"
    DESTDIR= run "$ep_payload/install.sh" --install --prefix "$install_root"
    run "$m2n_payload/install.sh" --install --prefix "$prefix" \
      --mccl-prefix "$mccl_prefix" --musa-prefix "$musa_prefix"
    configure_ep_metadata
    write_root_metadata
    for name in "${previous[@]}"; do
      [[ -n $name && $name != /* && $name != *..* ]] || die "invalid manifest entry"
      if ! grep -Fxq -- "$name" "$root_share/install-manifest.txt"; then
        run rm -f -- "$install_root/$name"
      fi
    done
    echo "MCCL Extensions C API installed under $install_root"
    ;;
  verify)
    verify_install
    ;;
  uninstall)
    [[ -f $root_share/install-manifest.txt ]] || die "missing combined install manifest"
    mapfile -t owned < "$root_share/install-manifest.txt"
    for name in "${owned[@]}"; do
      [[ -n $name && $name != /* && $name != *..* ]] || die "invalid manifest entry"
      run rm -f -- "$install_root/$name"
    done
    echo "Uninstalled MCCL Extensions C API files under $install_root"
    ;;
esac
