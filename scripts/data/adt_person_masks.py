"""T08 (V4): person masks for ADT render caches, CPU. torchvision DeepLabV3-ResNet50 (COCO subset with VOC labels),
class 15 = person, argmax over classes. Masks are computed on the stored (rotated) frames and saved unrotated, aligned
with the cache's depth and segmentation: npz key `person`, (T, N, N) bool.
TAPVid-3D masked the operator's hands with an unnamed segmentation model; whether these masks are used is decided by
the pre-registered agreement test (its pre-registration, V4).
  .venv/bin/python scripts/data/adt_person_masks.py --cache <render cache npz> --out <masks npz> [--threads 16]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

PERSON = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="cuda: same model in fp32 (TF32 off); checked against the CPU masks "
                                                     "of the gate clips before use (T08 note of 2026-10-19 16:40)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    w = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    model = deeplabv3_resnet50(weights=w).eval().to(args.device)
    tf = w.transforms(resize_size=None)                      # keep 512 x 512
    jpegs = np.load(args.cache, allow_pickle=True)["jpegs"]
    masks = []
    with torch.inference_mode():
        for i in range(0, len(jpegs), args.batch):
            ims = [cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                   for b in jpegs[i:i + args.batch]]
            x = tf(torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2))
            lab = model(x.to(args.device))["out"].argmax(1).cpu().numpy() == PERSON
            masks += [np.ascontiguousarray(np.rot90(m, k=1)) for m in lab]   # undo the clockwise rotation
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out)[:-4] + ".tmp.npz")              # atomic: a killed job never leaves a truncated mask file
    np.savez_compressed(tmp, person=np.stack(masks))
    tmp.rename(out)
    print(f"{len(masks)} masks, person pixels {np.mean(masks):.4f}", flush=True)


if __name__ == "__main__":
    main()
