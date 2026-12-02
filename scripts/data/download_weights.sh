#!/usr/bin/env bash
# Download released baseline weights into $FF3D_CKPT/<name>/ via the HF mirror; sha256 logged.
# Usage (server): bash scripts/data/download_weights.sh point4d vggt_omega uniquery4r opend4rt
set -euo pipefail
source "$(dirname "$0")/../server_env.sh"
PROV="$FF3D_CKPT/PROVENANCE.tsv"
mkdir -p "$FF3D_CKPT"
get() {  # get <hf_repo> <file> <name>
  local dst="$FF3D_CKPT/$3/$(basename "$2")"
  mkdir -p "$(dirname "$dst")"
  [[ -f "$dst.done" ]] && { echo "have $dst"; return; }
  curl -fL --retry 5 -C - -o "$dst" "$HF_ENDPOINT/$1/resolve/main/$2"
  printf "%s\t%s\t%s\t%s\n" "$(date -Iseconds)" "$dst" "$1/$2" "$(sha256sum "$dst" | cut -d' ' -f1)" >> "$PROV"
  touch "$dst.done"
}
for name in "$@"; do
  case "$name" in
    point4d)    get minsikj/point4d point4d_final.pt point4d ;;
    vggt_omega) get facebook/VGGT-Omega vggt_omega_1b_416_reproduce.pt vggt_omega ;;  # gated on HF: needs an approved token
    da3_giant)  get depth-anything/DA3-GIANT model.safetensors da3_giant; get depth-anything/DA3-GIANT config.json da3_giant ;;
    uniquery4r)
      files=$(curl -s "$HF_ENDPOINT/api/models/Kosmo-Research/UniQuery4R" | python3 -c "import json,sys; print(' '.join(s['rfilename'] for s in json.load(sys.stdin)['siblings']))")
      for f in $files; do get Kosmo-Research/UniQuery4R "$f" uniquery4r; done ;;
    opend4rt)
      for c in OpenD4RT_32CLIP_9Dataset_NoAUG OpenD4RT_48CLIP_9Mix_NoCropAUG; do
        get Lijiaxin0111/OpenD4RT "checkpoints/$c/opend4rt.ckpt" "opend4rt/$c"
        get Lijiaxin0111/OpenD4RT "checkpoints/$c/model.yaml" "opend4rt/$c"
      done ;;
    *) echo "unknown $name" >&2; exit 1 ;;
  esac
done
