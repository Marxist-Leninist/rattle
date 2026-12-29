#!/usr/bin/env bash
# Copyright 2026 ScAGI / Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
#
# Download and SHA-256-verify prebuilt Rattle Linux x86-64 binaries from GitHub Releases.
# Usage:
#   bash tools/fetch-prebuilt.sh [DEST_DIR] [REPO] [TAG_OR_CHANNEL]
#
# Channels / tags:
#   latest     Default main release (v2026.12.28-win-linux, openrattleorg@fca8adbed2)
#   rattle-f   LatentHorizonAI/rattle-f@4a0e471720 release (rattle-f-2026.12.29-win-linux)
#   <tag>      Any explicit GitHub Release tag
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-"$repo_root/prebuilt/linux-x86_64"}
repo=${2:-"Marxist-Leninist/rattle"}
tag=${3:-"latest"}

case "$tag" in
  rattle-f) tag="rattle-f-2026.12.29-win-linux" ;;
esac

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if command -v gh >/dev/null 2>&1; then
  echo "Fetching prebuilt Linux bundle via gh from $repo ($tag)..."
  if [ "$tag" = "latest" ]; then
    gh release download --repo "$repo" --pattern 'rattle-linux-x86_64.tar.gz' --pattern 'SHA256SUMS' --dir "$tmp"
  else
    gh release download "$tag" --repo "$repo" --pattern 'rattle-linux-x86_64.tar.gz' --pattern 'SHA256SUMS' --dir "$tmp"
  fi
else
  base="https://github.com/$repo/releases/$([ "$tag" = "latest" ] && echo 'latest/download' || echo "download/$tag")"
  hdr=()
  [ -n "${GITHUB_TOKEN:-}" ] && hdr=(-H "Authorization: Bearer $GITHUB_TOKEN")
  curl -fsSL "${hdr[@]}" "$base/rattle-linux-x86_64.tar.gz" -o "$tmp/rattle-linux-x86_64.tar.gz"
  curl -fsSL "${hdr[@]}" "$base/SHA256SUMS" -o "$tmp/SHA256SUMS"
fi

(cd "$tmp" && grep 'rattle-linux-x86_64\.tar\.gz$' SHA256SUMS | sha256sum -c -)
mkdir -p "$dest"
tar -C "$tmp" -xzf "$tmp/rattle-linux-x86_64.tar.gz"
cp -a "$tmp/rattle-linux-x86_64/." "$dest/"
(cd "$dest" && sha256sum -c SHA256SUMS)
chmod +x "$dest/rattle"
"$dest/rattle" --help >/dev/null
echo "Installed verified Linux Rattle compiler to $dest/rattle"
cat "$dest/VERSION.txt"
