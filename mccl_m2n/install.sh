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
Usage: ./install.sh [--install|--uninstall|--verify] [options]
  --prefix PATH       Install prefix (default: /usr/local/musa)
  --mccl-prefix PATH  External MCCL package (default: /usr/local/musa)
  --musa-prefix PATH  External MUSA toolkit (default: /usr/local/musa)
  --dry-run           Print actions without changing files
  --help              Show this help

Run from an extracted mccl-m2n binary package; no compiler or source tree is
required. DESTDIR is honored. The installer never invokes sudo. From a source
checkout, use make package or make install instead. Source the installed
share/mccl-m2n/env.sh before running consumers with nondefault dependencies.
EOF
}
die() { echo "$*" >&2; exit 2; }
need_value() { [[ $# -ge 2 && -n $2 ]] || die "missing value for $1"; }
while (($#)); do
  case "$1" in
    --install) action=install; shift ;;
    --uninstall) action=uninstall; shift ;;
    --verify) action=verify; shift ;;
    --prefix) need_value "$@"; prefix=$2; shift 2 ;;
    --mccl-prefix) need_value "$@"; mccl_prefix=$2; shift 2 ;;
    --musa-prefix) need_value "$@"; musa_prefix=$2; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
for value in "$prefix" "$mccl_prefix" "$musa_prefix"; do
  [[ $value = /* && $value != *$'\n'* ]] || die "prefixes must be absolute paths without newlines"
done
prefix=${prefix%/}; [[ -n $prefix ]] || die "install prefix must not be /"
install_root=${DESTDIR:-}$prefix
share_dir=$install_root/share/mccl-m2n
run() {
  if ((dry_run)); then printf '+ '; printf '%q ' "$@"; printf '\n'; else "$@"; fi
}
read_version() {
  [[ -f $1 ]] || die "missing package version: $1"
  version=$(<"$1")
  [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "invalid M2N package version"
  soversion=${version%%.*}
}
verify_install() {
  read_version "$share_dir/VERSION"
  for name in include/mccl_m2n.h "lib/libmccl_m2n.so.$version" \
      share/mccl-m2n/LICENSE.txt share/mccl-m2n/NOTICE \
      share/mccl-m2n/ThirdPartyNotices.txt share/mccl-m2n/manifest.json \
      share/mccl-m2n/install-manifest.txt lib/pkgconfig/mccl-m2n.pc \
      share/mccl-m2n/env.sh; do
    [[ -f $install_root/$name ]] || die "missing installed file: $install_root/$name"
  done
  [[ $(readlink "$install_root/lib/libmccl_m2n.so") = "libmccl_m2n.so.$soversion" ]] || die "invalid linker symlink"
  [[ $(readlink "$install_root/lib/libmccl_m2n.so.$soversion") = "libmccl_m2n.so.$version" ]] || die "invalid SONAME symlink"
  readelf -d "$install_root/lib/libmccl_m2n.so.$version" | \
    grep -Fq "[libmccl_m2n.so.$soversion]" || die "unexpected M2N SONAME"
  local exports
  exports=$(nm -D --defined-only "$install_root/lib/libmccl_m2n.so.$version" | awk '$2 != "A" {sub(/@.*/, "", $3); print $3}')
  for symbol in mcclM2nInit mcclM2nFinalize mcclM2nGetLastError mcclM2nGroupStart \
      mcclM2nGroupEnd mcclM2nGroupAbort mcclReshard mcclReshardWithWindow; do
    grep -Fxq "$symbol" <<<"$exports" || die "missing MCCL API: $symbol"
  done
  [[ $(wc -l <<<"$exports") -eq 8 ]] || die "unexpected non-public M2N exports"
  echo "Verified MCCL M2N $version under $install_root"
}
# pkg-config quoted flags escape backslashes/quotes; env.sh uses shell quoting.
pc_escape() { local text=$1; text=${text//\\/\\\\}; printf '%s' "${text//\"/\\\"}"; }
write_metadata() {
  local mccl_lib=lib musa_lib=lib
  [[ -d $mccl_prefix/lib || ! -d $mccl_prefix/lib64 ]] || mccl_lib=lib64
  [[ -d $musa_prefix/lib || ! -d $musa_prefix/lib64 ]] || musa_lib=lib64
  if ((dry_run)); then echo "+ generate mccl-m2n.pc and env.sh in $install_root"; return; fi
  mkdir -p "$install_root/lib/pkgconfig"
  cat > "$install_root/lib/pkgconfig/mccl-m2n.pc" <<EOF
prefix=\${pcfiledir}/../..
libdir=\${prefix}/lib
includedir=\${prefix}/include
mccl_prefix=$(pc_escape "$mccl_prefix")
musa_prefix=$(pc_escape "$musa_prefix")

Name: mccl-m2n
Description: MCCL M2N tensor redistribution for MUSA
Version: $version
Cflags: -I"\${includedir}" -I"\${mccl_prefix}/include" -I"\${musa_prefix}/include"
Libs: -L"\${libdir}" -lmccl_m2n -L"\${mccl_prefix}/$mccl_lib" -lmccl -L"\${musa_prefix}/$musa_lib" -lmusart
EOF
  {
    echo '# Source this file in Bash. Dependency paths reflect install options.'
    echo 'export MCCL_M2N_HOME="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"'
    printf 'export MCCL_HOME=%q\n' "$mccl_prefix"
    printf 'export MUSA_HOME=%q\n' "$musa_prefix"
    echo 'export PKG_CONFIG_PATH="$MCCL_M2N_HOME/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"'
    echo 'export LD_LIBRARY_PATH="$MCCL_M2N_HOME/lib:$MCCL_HOME/lib:$MCCL_HOME/lib64:$MUSA_HOME/lib:$MUSA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
  } > "$share_dir/env.sh"
}
case $action in
  install)
    [[ -f $package_dir/share/mccl-m2n/VERSION ]] || die "not a binary package; use make package or make install from the source checkout"
    read_version "$package_dir/share/mccl-m2n/VERSION"
    [[ -f $package_dir/lib/libmccl_m2n.so.$version && -f $package_dir/include/mccl_m2n.h ]] || \
      die "incomplete binary package; use make package from a source checkout"
    previous_owned=()
    if [[ -f $share_dir/install-manifest.txt ]]; then
      mapfile -t previous_owned < "$share_dir/install-manifest.txt"
      for name in "${previous_owned[@]}"; do
        [[ -n $name && $name != /* && $name != *..* ]] || die "invalid entry in previous M2N manifest"
      done
    fi
    run mkdir -p "$install_root/lib" "$install_root/include" "$install_root/share"
    for directory in lib include share; do run cp -a "$package_dir/$directory/." "$install_root/$directory/"; done
    write_metadata
    # Remove only obsolete files owned by an earlier M2N installation.
    for name in "${previous_owned[@]}"; do
      if ! grep -Fxq -- "$name" "$package_dir/share/mccl-m2n/install-manifest.txt"; then
        run rm -f -- "$install_root/$name"
      fi
    done
    echo "MCCL M2N $version installed under $install_root"
    echo "For consumers: source '$prefix/share/mccl-m2n/env.sh'"
    ;;
  verify) verify_install ;;
  uninstall)
    [[ -f $share_dir/install-manifest.txt ]] || die "missing M2N install manifest: $share_dir/install-manifest.txt"
    mapfile -t owned < "$share_dir/install-manifest.txt"
    for name in "${owned[@]}"; do
      [[ -n $name && $name != /* && $name != *..* ]] || die "invalid entry in M2N install manifest"
    done
    for name in "${owned[@]}"; do run rm -f -- "$install_root/$name"; done
    echo "Uninstalled MCCL M2N files under $install_root"
    ;;
esac
