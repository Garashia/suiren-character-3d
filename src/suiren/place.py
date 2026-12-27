"""頭と体の位置合わせ。全身の基準画（00-master、4 倍に拡大）と同じ縮尺にする"""
import numpy as np

PX = 1.173                 # 基準画 1 画素あたり mm（頭蓋の頂点から靴底まで 1740 mm）
CX, SOLE = 516.0, 1520.0   # 基準画での体の中心線と靴底
HK = .923                  # 頭の単位（あかねの頭の mm）→ 体の mm
CHIN = (SOLE - 210.5) * PX
HEAD_Y = 12.0              # 頭の前後位置（首の中心が体のここへ来る）


def head_to_world(P):
    P = np.asarray(P, float)
    return np.stack([P[..., 0] * HK, (P[..., 1] - 27) * HK + HEAD_Y, (P[..., 2] - 1447) * HK + CHIN], -1)


def master(p):
    """基準画の画素 → 体の正面図 (x, z) mm。画面の右が本人の左 (+X)"""
    p = np.asarray(p, float)
    return np.stack([(p[..., 0] - CX) * PX, (SOLE - p[..., 1]) * PX], -1)
