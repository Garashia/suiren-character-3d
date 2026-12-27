"""正面の輪郭を基準画（00-master）と比べ、重なりの割合と、ずれ（mm）を出す
使い方: node tools/shot.mjs work/sil.png "$(cat tools/silhouette.json)" && python tools/silhouette.py"""
import os, numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_fill_holes
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); f = lambda p: binary_fill_holes(np.asarray(Image.open(os.path.join(R, p)).convert("RGB")).min(-1) < 235)
r, m = f("work/sil.png"), f("docs/references/silver-prince/images/00-master.png"); e = lambda a: a ^ np.roll(a, 1, 0) | a ^ np.roll(a, 1, 1); er, em = e(r), e(m)
d = np.concatenate([distance_transform_edt(~em)[er], distance_transform_edt(~er)[em]]) * 1.173
print(f"重なり {(r & m).sum() / (r | m).sum():.4f}  平均 {d.mean():.2f} mm  95% {np.percentile(d, 95):.1f} mm  最大 {d.max():.1f} mm")
