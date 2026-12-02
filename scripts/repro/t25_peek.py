"""Overlay for a visual check of a HOT3D-Long clip: frames with projected tracks (visible green, not visible red)."""
import sys
import cv2, numpy as np
z = np.load(sys.argv[1], allow_pickle=True); fx, fy, cx, cy = z["fx_fy_cx_cy"]; X = z["tracks_XYZ"]; V = z["visibility"]; T = len(X)
ims = []
for t in np.linspace(0, T - 1, 4).astype(int):
    im = cv2.imdecode(np.frombuffer(z["images_jpeg_bytes"][t], np.uint8), 1)
    for p, v in zip(X[t][::8], V[t][::8]):
        if p[2] > 0:
            cv2.circle(im, (int(fx * p[0] / p[2] + cx), int(fy * p[1] / p[2] + cy)), 2, (0, 255, 0) if v else (0, 0, 255), -1)
    ims.append(im)
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])]))
