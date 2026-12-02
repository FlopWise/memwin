#!/usr/bin/env bash
# Download evaluation datasets on the server into $FF3D_DATA, recording provenance.
# Usage (on server, via scripts/launch.sh): bash scripts/data/download_eval.sh <name> [<name> ...]
# Names: worldtrack worldtrack_xcheck pointodyssey pointodyssey_train dynamic_replica_{valid,test,real} tapvid3d_pstudio bonn tum_dynamics kitti_depth
# Every file's source URL and sha256 is appended to $FF3D_DATA/PROVENANCE.tsv.
set -euo pipefail
source "$(dirname "$0")/../server_env.sh"
HF="$HF_ENDPOINT"
PROV="$FF3D_DATA/PROVENANCE.tsv"
mkdir -p "$FF3D_DATA"

fetch() {  # fetch <url> <dest_file>
  local url="$1" dst="$2"
  mkdir -p "$(dirname "$dst")"
  if [[ -f "$dst.done" ]]; then echo "have $dst"; return; fi
  echo "get $url"
  for i in 1 2 3 4 5; do
    curl -fL --retry 3 -C - -o "$dst" "$url" && break
    echo "retry $i for $url"; sleep 10
  done
  local sum; sum=$(sha256sum "$dst" | cut -d' ' -f1)
  printf "%s\t%s\t%s\t%s\n" "$(date -Iseconds)" "$dst" "$url" "$sum" >> "$PROV"
  touch "$dst.done"
}

hf_dataset() {  # hf_dataset <repo> <file> <dest_dir>
  fetch "$HF/datasets/$1/resolve/main/$2" "$3/$2"
}

for name in "$@"; do
  case "$name" in
    worldtrack)  # St4RTrack's WorldTrack release (Google Drive, blocked here) as re-uploaded by a 4RC author
      for p in 001 002 003 004; do hf_dataset yslan/worldtrack_eval "worldtrack_release-20260128T112901Z-3-$p.zip" "$FF3D_DATA/raw/worldtrack"; done ;;
    worldtrack_xcheck)  # independent re-upload, used only to verify the files above are identical
      for p in 001 002 003 004; do hf_dataset Johnson111788/worldtrack "drive-download-20260913T205703Z-1-$p.zip" "$FF3D_DATA/raw/worldtrack_xcheck"; done ;;
    pointodyssey)  # official upload by the dataset author (MIT license)
      for f in val.tar.gz test.tar.gz; do hf_dataset aharley/pointodyssey "$f" "$FF3D_DATA/raw/pointodyssey"; done ;;
    pointodyssey_train)  # official upload, 4 split parts (concatenate before extracting)
      for f in train.tar.gz.partaa train.tar.gz.partab train.tar.gz.partac train.tar.gz.partad; do hf_dataset aharley/pointodyssey "$f" "$FF3D_DATA/raw/pointodyssey"; done ;;
    dynamic_replica_valid|dynamic_replica_test|dynamic_replica_real)
      # Licence acceptance and the provider's links.json are required; official FAIR URLs.
      split="${name#dynamic_replica_}"
      links="$FF3D_DATA/raw/dynamic_replica/links.json"
      [[ -f "$links" ]] || curl -fsS -o "$links" https://www.robots.ox.ac.uk/~nikita/storage/links.json
      for u in $(python3 -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))[sys.argv[2]]))" "$links" "$split"); do
        fetch "$u" "$FF3D_DATA/raw/dynamic_replica/$split/$(basename "$u")"
      done ;;
    tapvid3d_pstudio)  # third-party upload of TAPVid-3D PStudio npz; cross-check against official generator later
      hf_dataset ZhengGuangze/TAPVid-3D pstudio.tar.gz "$FF3D_DATA/raw/tapvid3d" ;;
    bonn)
      fetch https://www.ipb.uni-bonn.de/html<local path> "$FF3D_DATA/raw/bonn/rgbd_bonn_dataset.zip" ;;
    tum_dynamics)
      for s in walking_xyz walking_static walking_halfsphere walking_rpy sitting_xyz sitting_static sitting_halfsphere sitting_rpy; do
        fetch "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_$s.tgz" "$FF3D_DATA/raw/tum/rgbd_dataset_freiburg3_$s.tgz"
      done ;;
    kitti_depth)
      fetch https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_annotated.zip "$FF3D_DATA/raw/kitti/data_depth_annotated.zip" ;;
    *) echo "unknown dataset $name" >&2; exit 1 ;;
  esac
done
echo "all done: $*"
