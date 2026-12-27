"""目。目だけの設定画（11-eye-expressions-9）を、まつげ・まぶたの線と白目に分け、間に瞳をはさんで顔に貼る。

絵は変形させず、表情ごとに描かれた 7 種類を入れ替える。1 枚の絵に 4 x 4 のます目で並べ、
ます目 2k が本人の右目（画面では左）、2k+1 が左目。14 と 15 は、まつげの絵ではいつもの瞳、白目の絵では虚ろな瞳。
"""
from functools import lru_cache
import numpy as np, cv2
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter, label, binary_fill_holes, binary_closing, binary_opening, binary_dilation, distance_transform_edt
from .core import *
from .head import TRACE, _CELL, _OFF, EYE_S, EYE_IN, EYE_Z0
from . import iris as I
from .sheets import up

STATES = ["normal", "shut", "wide", "sad", "joy", "angry", "half", "vacant"]     # vacant は half のまぶたに虚ろな瞳を合わせたもの（配布用だけで使う）
CW, CH = 512, 384                                               # ます目の画素
X0, X1, ZC = 7.0, 77.0, 1548.0                                  # ます目が写す範囲: 正中線からの距離と高さの中心 (mm)
WMM, HMM = X1 - X0, (X1 - X0) * CH / CW
IRIS_X, IRIS_Z, IRIS_R = 38.0, 1547.8, 10.6                     # 瞳の中心と半径 (mm)
IPX = 186                                                       # 瞳のます目での半径の画素
SKIN0 = np.array([.984, .930, .912])                            # 設定画の、線のない肌の色
SKIN1 = np.array([.935, .845, .812])                            # モデルの肌の色
# 設定画の瞳: 中心と半径（4 倍の絵の画素）
DISC = {"normal": [(481, 879, 96), (1211.5, 880, 95)], "wide": [(3828.5, 878, 89), (4553, 872, 87)], "sad": [(483.5, 2529, 98), (1213, 2523, 98)],
        "angry": [(3831, 2510, 91), (4556, 2510, 92)], "half": [(484, 4190, 98), (1214, 4194, 98)]}
KEY = {"shut": ("Blink", "Blink_L", "Blink_R", "Wink_L", "Wink_R"), "wide": ("Wide",), "sad": ("EyeSad",), "joy": ("Joy",), "angry": ("EyeAngry",), "half": ("HalfLid",), "vacant": ("Vacant",)}
LIFT = {"normal": .70, "half": .74, "vacant": .82, "sad": .78, "angry": .78, "wide": .78, "joy": .90, "shut": .96}


@lru_cache(1)
def _sheet(): return np.asarray(up("11-eye-expressions-9"), np.float32) / 255


def _mm_to_sheet(st, side, x, z):
    """正中線からの距離 x と高さ z を、4 倍の設定画の画素へ"""
    dx, dy = _OFF[st]; u = 172 - (x - EYE_IN) / EYE_S if side < 0 else 251 + (x - EYE_IN) / EYE_S
    return 4 * (u + dx), 4 * (219.2 - (z - EYE_Z0) / EYE_S + dy)


def _trace(st, side):
    """目の開いた所の輪郭（4 倍の設定画の画素）。なぞったのは画面左の目なので、右は左右を返す"""
    ox, oy, x0, y0, _ = _CELL[st]; q = []
    for k in (0, 1):
        c = spline(np.array(TRACE[st][k], float), 80); q.append(np.stack([x0 + (c[:, 0] - ox) / 4.8115, y0 + (c[:, 1] - oy) / 4.8115], 1))
    p = np.vstack([q[0], q[1][::-1]])
    if side > 0: p[:, 0] = 423 + 2 * _OFF[st][0] - p[:, 0]
    return p * 4


def split(st, side):
    """設定画の片目を (まつげなどの RGBA, 白目の RGB + 目の開いた範囲) に分け、ます目の大きさで返す"""
    im = _sheet()
    cx = (423 / 2 + _OFF[st][0]) * 4; cy = (219.2 + _OFF[st][1]) * 4; x0, y0 = int(cx - 836 if side < 0 else cx - 40), int(cy - 340); x0, y0 = max(x0, 0), max(y0, 0)
    a = im[y0:y0 + 660, x0:x0 + 880]; h, w = a.shape[:2]; Y, X = np.mgrid[:h, :w]; lum = a.mean(-1); M = np.zeros((h, w), bool); under = np.ones((h, w, 3), np.float32) * [.90, .89, .91]; iz = np.zeros((h, w))
    if TRACE[st][1] is not None:
        p = _trace(st, side) - [x0, y0]; poly = np.zeros((h, w), np.uint8); cv2.fillPoly(poly, [np.round(p * 8).astype(np.int32)], 1, cv2.LINE_8, 3); poly = poly > 0
        dx, dy, dr = DISC[st][side > 0]; R = np.hypot(X - dx + x0, Y - dy + y0); wide = binary_dilation(poly, iterations=14)
        white = (a[..., 0] - a[..., 2] < .055) & (lum > .42) & (a.min(-1) < .965) & wide                       # 白目と瞳は赤みがない
        core = binary_closing(binary_opening(white & binary_dilation(poly, iterations=8), iterations=2) | ((R < dr + 2) & poly), iterations=8); l, n = label(core); M = l == np.bincount(l[(R < dr) & core]).argmax()
        M = binary_fill_holes(binary_closing(M | ((R < dr + 18) & binary_dilation(poly, iterations=5)), iterations=7)) & wide
        # 瞳のあった所を、左右の白目の色でうめる
        hole = (R < dr + 16); ok = M & ~hole & (lum > .55); filled = a.copy()
        for y in range(h):
            i = np.where(ok[y])[0]
            if len(i) > 6:
                for c in range(3): filled[y, :, c] = np.interp(np.arange(w), i, gaussian_filter(a[y, i, c], 4))
        d, (iy, ix) = distance_transform_edt(~(ok.any(1)[:, None] & np.ones((1, w), bool)), return_indices=True); filled = filled[iy, ix]
        soft = np.stack([gaussian_filter(filled[..., c], (5, 9)) for c in range(3)], -1); k = np.where(ok, 1.0, 0.0); k = gaussian_filter(k, 2.5)[..., None]; under = np.where(ok[..., None], a, soft) * k + soft * (1 - k)
        under = .35 * under + .65 * (1 - (1 - under) * .80)                                                   # 元画像の明るい白目に寄せる
        iz = smoothstep(dr + 20, dr + 14, R)
    # 線: 肌に掛け算した時に設定画の色になる濃さ
    r = np.clip(a / SKIN0, 0, 1); al = np.clip((1 - r.min(-1) - .035) / .965, 0, 1); al = np.maximum(al, smoothstep(.62, .30, lum))
    m = gaussian_filter(M.astype(float), 1.0); dark = smoothstep(.52, .34, lum)
    if TRACE[st][1] is not None:                                 # 瞳の上は、まぶたの線より上だけを残す
        q = _trace(st, side)[:80] - [x0, y0]; o = np.argsort(q[:, 0]); lid = np.interp(np.arange(w), q[o, 0], q[o, 1]); keep = smoothstep(5, 0, Y - lid[None]); dark = dark * np.maximum(1 - iz, keep)
        al = np.where(iz * (Y > lid[None] + 5) > .5, 0, al)
        gap = M & (Y < lid[None] + 2) & (np.abs(X - dx + x0) < dr + 24)
    else: gap = np.zeros_like(M)
    al = al * (1 - m) + dark * m
    rgb = np.clip((SKIN1 * (r - (1 - al[..., None]))) / np.maximum(al[..., None], .02), 0, 1); rgb = np.where((dark * m > .4)[..., None], a, rgb)
    fill = gap & (al < .6); al = np.where(fill, 1.0, al); rgb = np.where(fill[..., None], np.array([.21, .18, .23]), rgb)          # まつげの線と瞳の間にすき間を残さない
    wt = gaussian_filter(al, 3) + 1e-4; blur = np.stack([gaussian_filter(rgb[..., c] * al, 3) / wt for c in range(3)], -1); rgb = np.where(al[..., None] > .06, rgb, np.clip(blur, 0, 1))
    # ます目へ写す
    gx = (np.arange(CW) + .5) / CW * WMM; mx = X1 - gx if side < 0 else X0 + gx; mz = ZC + HMM / 2 - (np.arange(CH) + .5) / CH * HMM; GX, GZ = np.meshgrid(mx, mz); u, v = _mm_to_sheet(st, side, GX, GZ); c = [v - y0 - .5, u - x0 - .5]
    s = lambda f, cv: map_coordinates(gaussian_filter(f, .6), c, order=1, mode="constant", cval=cv)
    fade = smoothstep(0, 10, np.minimum.reduce([np.arange(CW)[None] + 0 * GX, CW - 1 - np.arange(CW)[None] + 0 * GX, np.arange(CH)[:, None] + 0 * GX, CH - 1 - np.arange(CH)[:, None] + 0 * GX]))
    A = s(al, 0) * fade; over = np.dstack([np.stack([s(rgb[..., k] * al, 0) for k in range(3)], -1) / np.maximum(s(al, 0), 1e-3)[..., None], A]); bad = s(al, 0) < .01; over[bad, :3] = SKIN1 * .8
    return over.clip(0, 1), np.dstack([np.stack([s(under[..., k].astype(float), .9) for k in range(3)], -1), s(m, 0) * fade]).clip(0, 1)


def center(side): return ((X1 - IRIS_X) if side < 0 else (IRIS_X - X0)), ZC + HMM / 2 - IRIS_Z          # ます目の左上からの mm


def compose(over, under, ir, side):
    """3 つの層を重ねる。公開ページでは同じ計算を web/src/toon.js の EYE で行う"""
    gx, gy = np.meshgrid((np.arange(CW) + .5) / CW * WMM, (np.arange(CH) + .5) / CH * HMM); cx, cy = center(side); X, Y = (gx - cx) / IRIS_R, (gy - cy) / IRIS_R; n = ir.shape[0]
    s = np.stack([map_coordinates(ir[..., k], [(Y + 1) / 2 * n - .5, (X + 1) / 2 * n - .5], order=1, mode="nearest") for k in range(4)], -1); s[..., 3] *= (np.abs(X) < 1) & (np.abs(Y) < 1)
    m = under[..., 3:]; c = under[..., :3] * (1 - s[..., 3:]) + s[..., :3] * s[..., 3:]; sh = np.roll(over[..., 3], int(CH * .032), 0); sh[:int(CH * .032)] = 0; c = c * (1 - .30 * gaussian_filter(sh, 3)[..., None] * np.array([1, 1, .8]))
    o = over[..., 3:]; a = o + m * (1 - o); return np.dstack([(over[..., :3] * o + c * m * (1 - o)) / np.maximum(a, 1e-3), a]).clip(0, 1)


def paint(out_over, out_under, out_all):
    O, U, C = (np.zeros((CH * 4, CW * 4, 4)) for _ in range(3)); U[..., :3] = .9; O[..., :3] = SKIN1 * .8; C[..., :3] = SKIN1 * .8
    ir, dull = ({s: I.make("right" if s < 0 else "left", IPX * 2, d) for s in (-1, 1)} for d in (False, True))
    at = lambda i: (slice(i // 4 * CH, (i // 4 + 1) * CH), slice(i % 4 * CW, (i % 4 + 1) * CW))
    for k, st in enumerate(STATES[:7]):
        for e, s in enumerate((-1, 1)):
            o, u = split(st, s); O[at(2 * k + e)] = o; U[at(2 * k + e)] = u; C[at(2 * k + e)] = compose(o, u, ir[s], s)
            if st == "half": C[at(14 + e)] = compose(o, u, dull[s], s)
    for e, s in enumerate((-1, 1)):
        x, r = CW // 2 - IPX, np.hypot(np.arange(CW)[None] - CW / 2 + .5, np.arange(CH)[:, None] - CH / 2 + .5)
        for A, i in ((O, ir), (U, dull)): q = A[at(14 + e)]; q[CH // 2 - IPX:CH // 2 + IPX, x:x + 2 * IPX] = i[s]; q[r > IPX * .985, :3] = np.array([41, 35, 58]) / 255
    sv = lambda a, f: Image.fromarray((a * 255 + .5).astype(np.uint8)).save(f)
    sv(O, out_over); sv(U, out_under); sv(C, out_all)


def cards(face, lift, nx=38, nz=24):
    """顔の丸みに沿った、片目ぶんの面 {side: (V, F, ます目の中の uv)}"""
    xs, zs = np.linspace(X0, X1, nx), np.linspace(ZC + HMM / 2, ZC - HMM / 2, nz); X, Z = np.meshgrid(np.minimum(xs, 66.0), zs); P = face.sk.on_face(np.stack([X, Z], -1), lift)
    j = np.searchsorted(xs, 62.0) if lift > 0 else nx - 1; g = (P[:, j] - P[:, j - 3]) / (xs[j] - xs[j - 3]);  g[:, 1] = np.minimum(g[:, 1], .55)                       # まつげの先は、こめかみへ回りこませずにまっすぐ延ばす。隠しておく面（lift < 0）は延ばさず、肌の裏に収める
    ex = np.maximum(xs[None] - xs[j], 0)[..., None]; P = np.where(ex > 0, P[:, j:j + 1] + g[:, None] * ex, P); P[..., 0] = np.where(ex[..., 0] > 0, P[:, j:j + 1, 0] + ex[..., 0], P[..., 0])
    out = {}
    for s in (-1, 1):
        V = (P * [s, 1, 1]).reshape(-1, 3); u = (xs - X0) / WMM; u = 1 - u if s < 0 else u; uv = np.stack(np.meshgrid(u, np.linspace(0, 1, nz)), -1).reshape(-1, 2); F = grid_faces(nz, nx)
        if vertex_normals(V, F)[:, 1].mean() > 0: F = [f[::-1] for f in F]
        out[s] = (V, F, uv)
    return out


def cell_uv(uv, i): return np.stack([(i % 4 + uv[:, 0]) / 4, 1 - (i // 4 + uv[:, 1]) / 4], 1)


def build(face):
    """いつもの目 Suiren_Eyes と、配布用の表情の目 Suiren_EyeStates。使わない絵は肌の裏に隠し、形状キーで表へ出す"""
    back = cards(face, -.70); out = {}
    for name, sts in (("Suiren_Eyes", STATES[:1]), ("Suiren_EyeStates", STATES[1:])):
        m = out[name] = Mesh(name)
        for st in sts:
            front = cards(face, LIFT[st])
            for e, s in enumerate((-1, 1)):
                mine = lambda k: not (k.endswith("_L") and s < 0 or k.endswith("_R") and s > 0); V, F, uv = front[s]; B = back[s][0]
                if st == "normal": base, keys = V, {k: B * MM for q in KEY.values() for k in q if mine(k)}
                else: base, keys = B, {k: V * MM for k in KEY[st] if mine(k)}
                m.add(base * MM, F, uv=cell_uv(uv, 2 * STATES.index(st) + e), color=np.ones((len(V), 3)), keys=keys)
    return out


if __name__ == "__main__":
    import sys
    d = sys.argv[1]; paint(d + "eyes_over.png", d + "eyes_under.png", d + "eyes.png")
    c = Image.open(d + "eyes.png"); b = Image.new("RGB", c.size, tuple(int(v * 255) for v in SKIN1)); b.paste(c, (0, 0), c); b.save(d + "eyes_view.png")
