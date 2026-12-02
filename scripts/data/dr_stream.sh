#!/usr/bin/env bash
# Dynamic Replica test on a small disk: one zip at a time — download (sha256 into PROVENANCE.tsv via download_eval.sh's
# fetch), extract only what make_dr_long.py reads (left camera: images/ and trajectories/), delete the zip; then build
# the clips. The clips are the same as with a full extraction (make_dr_long.py seeds its query sampling per sequence).
# Usage (CPU job): bash scripts/data/dr_stream.sh            -> data/dr_long/test_T300, data/dr_long/test_late_T600
# KEEP_RAW=1 keeps the extracted left-camera files afterwards (needed for other clip specs, e.g. the T07 seed clips).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
raw="$FF3D_DATA/raw/dynamic_replica/test"
root="$FF3D_DATA/dynamic_replica/test"
mkdir -p "$raw" "$root"
links="$FF3D_DATA/raw/dynamic_replica/links.json"
[[ -f "$links" ]] || curl -fsS -o "$links" https://www.robots.ox.ac.uk/~nikita/storage/links.json
PROV="$FF3D_DATA/PROVENANCE.tsv"
# The CDN serves ~5–40 MB/s per connection but scales with connections (8 × 37 MB/s measured 2026-10-19), so each zip
# is fetched as 16 byte ranges in parallel and concatenated; the sha256 of the whole file goes to PROVENANCE.tsv.
fetch() {  # fetch <url> <dest_file>
  local url="$1" dst="$2" n=16
  [[ -f "$dst.done" ]] && { echo "have $dst"; return; }
  local size; size=$(curl -sfI "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
  local part=$(( (size + n - 1) / n )) pids=()
  for i in $(seq 0 $((n - 1))); do
    local a=$((i * part)) b=$(( (i + 1) * part - 1 )); (( b >= size )) && b=$((size - 1))
    ( for k in 1 2 3 4 5; do
        have=$(stat -c %s "$dst.p$i" 2>/dev/null || echo 0)
        (( a + have > b )) && exit 0
        curl -sf -r $((a + have))-$b "$url" >> "$dst.p$i" && exit 0; sleep 10
      done; exit 1 ) & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  cat $(for i in $(seq 0 $((n - 1))); do echo "$dst.p$i"; done) > "$dst"
  [[ $(stat -c %s "$dst") == "$size" ]] || { echo "size mismatch for $dst" >&2; exit 1; }
  rm -f "$dst".p*
  printf "%s\t%s\t%s\t%s\n" "$(date -Iseconds)" "$dst" "$url" "$(sha256sum "$dst" | cut -d' ' -f1)" >> "$PROV"
  touch "$dst.done"
}
for u in $(python3 -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['test']))" "$links"); do
  z="$raw/$(basename "$u")"
  [[ -f "$z.extracted" ]] && { echo "have $(basename "$z")"; continue; }
  fetch "$u" "$z"
  unzip -q -n "$z" 'frame_annotations_test.jgz' '*_left/images/*' '*_left/trajectories/*' -d "$root" || [[ $? == 11 ]]  # 11: no match
  rm -f "$z"; touch "$z.extracted"
  df -h "$FF3D_WORK" | tail -1
done
py=third_party/opend4rt/.venv/bin/python
for i in $(seq 120); do [[ -x $py ]] && break; sleep 30; done  # the env may still be building in another job
ann="$root/frame_annotations_test.jgz"
$py scripts/data/make_dr_long.py --root "$root" --ann "$ann" --out data/dr_long/test_T300
$py scripts/data/make_dr_long.py --root "$root" --ann "$ann" --start 300 --frames 600 --out data/dr_long/test_late_T600
for d in data/dr_long/test_T300 data/dr_long/test_late_T600; do echo "$d $(ls "$d" | grep -c npz)"; done
du -sh data/dr_long "$root"
[[ "${KEEP_RAW:-0}" == 1 ]] || { find "$root" -mindepth 1 -maxdepth 1 -type d -name '*_left' -exec rm -rf {} +; echo "removed extracted frames"; }
