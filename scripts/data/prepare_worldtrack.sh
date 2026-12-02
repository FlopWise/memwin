#!/usr/bin/env bash
# Extract WorldTrack from the primary re-upload and verify it file-by-file against an independent
# re-upload (the official copy is on Google Drive, unreachable from the server).
# Output: $FF3D_DATA/worldtrack/ and $FF3D_DATA/worldtrack/XCHECK.txt
set -euo pipefail
source "$(dirname "$0")/../server_env.sh"
raw="$FF3D_DATA/raw"
out="$FF3D_DATA/worldtrack"
tmp="$FF3D_DATA/_xcheck_worldtrack"

mkdir -p "$out" "$tmp"
for z in "$raw"/worldtrack/*.zip; do unzip -q -n "$z" -d "$out"; done
for z in "$raw"/worldtrack_xcheck/*.zip; do unzip -q -n "$z" -d "$tmp"; done

# The two uploads differ in top-level layout (one wraps everything in worldtrack_release/, the other does
# not), so compare files keyed by "<subset>/<file>.npz".
keyed_sums() { find "$1" -type f -name '*.npz' -print0 | xargs -0 sha256sum | awk '{n=split($2,a,"/"); print $1"  "a[n-1]"/"a[n]}' | sort -k2; }
keyed_sums "$out" > "$out/sha256_primary.txt"
keyed_sums "$tmp" > "$tmp/sha256_xcheck.txt"
{
  echo "primary: $(wc -l < "$out/sha256_primary.txt") npz; xcheck: $(wc -l < "$tmp/sha256_xcheck.txt") npz"
  if diff -q "$out/sha256_primary.txt" "$tmp/sha256_xcheck.txt" > /dev/null; then
    echo "RESULT: identical (all npz sha256 match)"
  else
    echo "RESULT: DIFFERENT"; diff "$out/sha256_primary.txt" "$tmp/sha256_xcheck.txt" | head -50 || true
  fi
} | tee "$out/XCHECK.txt"
find "$out" -maxdepth 2 -type d | sort > "$out/LAYOUT.txt"
