"""髪。毛束は 1 本ずつ立体で作り、設定画（10-hair-9）の線と色を、その束へ投影する。

1. 正面・斜め 45 度の 3 枚から、髪全体の外形（シェル）を起こす。左右で形が違う（本人の右側が大きくふくらむ）
2. 絵の上でなぞった毛束を、その絵を描いた向きの光線でシェルへ載せる。絵の画素がそのまま束の模様になる
3. 絵の無い後ろは、つむじから流した束に、同じ色で描いた筋を貼る
座標は頭の単位（mm、あご先 1447）。x は本人の左が正、前が -y。
"""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, gaussian_filter1d, gaussian_filter, binary_opening, binary_erosion, binary_closing, label, distance_transform_edt, maximum_filter
from .core import *
from .head import C, Skull

# 絵ごとの、向き（度）・頭の軸の x・あご先の y・1 画素の mm・切り出す範囲・毛束の絵へ置く倍率と場所
U = .867; K = .473
VIEWS = dict(F=(0, 611.7, 746, U, (430, 445, 760, 805), 4, (8, 8)), R=(-45, 218.0, 746, U, (50, 445, 370, 805), 4, (1344, 8)), L=(45, 994.0, 746, U, (825, 445, 1145, 805), 4, (2640, 8)),
             SR=(-90, 395.0, 527, K, (0, -40, 700, 580), 1.2, (8, 1480)), B=(180, 358.0, 527, K, (0, -40, 700, 580), 1.2, (860, 1480)), SL=(90, 319.0, 527, K, (0, -40, 700, 600), 1.2, (1712, 1480)))      # 後ろの 3 枚は全身図の頭部
DOME = (88, -50)                                            # 髪の面の、上下の範囲（度）
AW, AH = 4096, 2272                                         # 毛束の絵の大きさ
STRIP = {"purple": 0, "cream": 1, "teal": 2, "under": 3}; SX0, SW1, SY, SH = 2580, 376, 1490, 720


def axes(v):
    a = np.radians(VIEWS[v][0]); return np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a), -np.cos(a), 0])        # 画面の右、カメラの方向


KNEE = dict(SR=(365, 1, .84), SL=(345, -1, .84))           # 真横の絵は、耳から鼻までが立体の顔より長い。耳より前だけ縮めて合わせる


def warp(v, x, inv=False):
    if v not in KNEE:
        return x
    x0, s, k = KNEE[v]; d = (x - x0) * s; return x0 + s * np.where(d > 0, d * (1 / k if inv else k), d)


def px2uz(v, p):
    _, x0, y0, k, *_ = VIEWS[v]; p = np.asarray(p, float); return np.stack([(warp(v, p[..., 0]) - x0) * k, 1447 + (y0 - p[..., 1]) * k], -1)


def view_uv(v, P):
    """3D の点が、その絵のどこに写るか（毛束の絵の UV）"""
    R, _ = axes(v); _, x0, y0, k, box, s, (sx, sy) = VIEWS[v]
    px = np.clip(warp(v, P @ R / k + x0, True), box[0] + 1, box[2] - 1); py = np.clip(y0 - (P[..., 2] - 1447) / k, box[1] + 1, box[3] - 1)
    return np.stack([(sx + (px - box[0]) * s) / AW, 1 - (sy + (py - box[1]) * s) / AH], -1)


# ---------------------------------------------------------------- なぞった毛束: (点の列, 最大幅 px, 高さ q の始点→終点, 層)
P0 = (645, 510)
F = [
    ([P0, (612, 503), (580, 520), (556, 550), (540, 585), (528, 620), (500, 652)], 40, (.98, 0.32), 2), ([P0, (600, 495), (556, 512), (528, 545), (512, 590), (508, 630), (512, 655)], 38, (.97, 0.32), 2),
    ([P0, (636, 506), (618, 524), (596, 548), (572, 570), (548, 588), (518, 588)], 24, (1.03, 1.05), 4), ([P0, (640, 540), (620, 566), (590, 582), (556, 592), (530, 594)], 15, (1.05, 1.05), 4),
    ([(630, 535), (600, 566), (565, 600), (530, 630), (506, 648), (488, 661)], 30, (1.0, 0.32), 3), ([(622, 545), (596, 580), (580, 610), (562, 632), (540, 644)], 18, (.98, 0.32), 2),
    ([(620, 552), (604, 580), (592, 610), (576, 632), (557, 645)], 14, (.99, 0.32), 2), ([(616, 556), (604, 585), (600, 620), (588, 640), (567, 651)], 16, (1.0, 0.36), 3),
    ([(618, 552), (608, 585), (608, 622), (596, 648), (576, 661), (556, 660)], 22, (1.01, 0.32), 4), ([(620, 560), (614, 605), (614, 640), (596, 660), (571, 668)], 14, (.99, 0.36), 2),
    ([(641, 525), (626, 556), (613, 590), (609, 622), (618, 650), (628, 667)], 10, (1.03, 0.36), 4),
    ([(646, 516), (647, 545), (640, 580), (628, 612), (616, 645)], 30, (.99, 0.36), 2), ([(647, 516), (655, 545), (656, 580), (648, 612), (630, 642), (602, 665)], 18, (1.01, 0.36), 3), ([(647, 516), (650, 560), (644, 600), (632, 640), (624, 652)], 14, (1.02, 0.36), 3),
    ([(648, 516), (662, 535), (677, 568), (686, 610), (689, 650), (682, 685), (663, 715)], 20, (1.0, 0.55), 2), ([(648, 514), (672, 530), (692, 565), (701, 615), (701, 665), (690, 715), (674, 760), (664, 781)], 30, (1.0, 0.32), 3),
    ([(690, 640), (686, 665), (674, 682), (662, 691)], 8, (1.01, 1), 3), ([(692, 660), (684, 695), (668, 712), (654, 720)], 9, (1.0, 0.36), 3), ([(700, 680), (697, 715), (699, 743)], 8, (1.0, 1), 3),
    ([(648, 506), (680, 512), (702, 548), (712, 600), (708, 650), (706, 690), (705, 724)], 22, (.99, 0.99), 2),
]
R = [
    ([(273, 500), (225, 480), (180, 508), (145, 552), (115, 598), (90, 622), (51, 634)], 30, (1.0, 1.06), 4), ([(272, 498), (220, 472), (168, 492), (128, 532), (100, 575), (84, 622), (80, 665), (94, 699)], 28, (.99, 1.02), 2),
    ([(272, 497), (215, 465), (160, 480), (115, 520), (85, 565), (64, 612), (60, 655), (72, 674)], 16, (1.01, 1.06), 4), ([(273, 500), (225, 484), (178, 518), (140, 566), (112, 615), (100, 658), (105, 702), (121, 733)], 30, (.98, .98), 2),
    ([(274, 501), (215, 498), (180, 538), (162, 590), (154, 640), (158, 690), (166, 730), (180, 765)], 26, (.98, .42), 2),
    ([(215, 505), (188, 550), (172, 600), (163, 650), (178, 700), (198, 725), (219, 735)], 24, (.99, .50), 2), ([(180, 610), (173, 645), (172, 685), (177, 725), (188, 765), (213, 798)], 17, (.97, .30), 3),
    ([(190, 625), (190, 655), (200, 690), (218, 708)], 13, (1.0, .60), 3), ([(184, 625), (192, 655), (215, 674)], 10, (1.01, .98), 3), ([(170, 640), (184, 695), (198, 740), (215, 769)], 12, (.98, .32), 2),
    ([(182, 520), (168, 560), (160, 610), (152, 640), (136, 660)], 12, (1.02, 1.03), 4),
]
L = [
    ([(990, 512), (1012, 512), (1040, 540), (1056, 585), (1062, 635), (1055, 695), (1037, 752), (1003, 801)], 36, (1.0, .30), 3), ([(990, 515), (1010, 530), (1026, 565), (1034, 612), (1038, 660), (1030, 700), (1010, 739)], 24, (.99, .45), 2),
    ([(992, 508), (1022, 500), (1060, 522), (1090, 562), (1108, 612), (1114, 655), (1112, 690), (1105, 706)], 30, (1.0, 1.02), 3), ([(994, 503), (1030, 485), (1075, 505), (1110, 548), (1128, 600), (1133, 650), (1121, 688)], 28, (1.0, 1.05), 3),
    ([(995, 500), (1040, 474), (1085, 490), (1120, 535), (1141, 590), (1143, 632), (1137, 650)], 14, (1.02, 1.07), 4), ([(990, 512), (1025, 508), (1060, 545), (1085, 592), (1099, 640), (1096, 690), (1103, 729)], 28, (.99, .98), 2),
    ([(990, 512), (1030, 516), (1062, 562), (1084, 610), (1094, 648), (1084, 684), (1074, 700)], 24, (.97, .95), 1), ([(1060, 610), (1054, 680), (1035, 727), (1008, 770)], 15, (1.0, .35), 3),
    ([(1044, 640), (1036, 685), (1011, 705)], 9, (1.0, .6), 3), ([(1048, 660), (1040, 700), (1013, 716)], 8, (1.0, .55), 3),
]
SR = [
    ([(540, 10), (420, 5), (290, 20), (180, 70), (110, 130), (62, 195), (28, 215)], 60, (.99, 1.05), 3), ([(540, 12), (400, 20), (260, 90), (165, 190), (105, 290), (72, 385)], 90, (.98, 1.0), 2), ([(545, 15), (440, 40), (340, 120), (260, 220), (200, 320), (180, 410), (200, 520)], 100, (.98, .92), 2),
    ([(550, 18), (480, 60), (390, 160), (320, 260), (275, 340), (262, 430), (272, 548)], 90, (.98, .72), 3), ([(440, 200), (395, 285), (374, 370), (395, 460), (425, 552)], 72, (.97, .45), 3),
    ([(240, 280), (232, 370), (250, 450), (290, 548)], 46, (.97, .70), 2), ([(170, 270), (185, 370), (215, 460), (220, 555)], 46, (.98, .78), 3), ([(90, 280), (110, 390), (155, 450), (142, 500)], 40, (.99, 1.0), 3), ([(130, 300), (160, 400), (195, 470), (190, 522)], 30, (.99, .95), 3),
    ([(110, 130), (70, 220), (50, 310), (72, 390)], 24, (1.0, 1.05), 4), ([(170, 230), (230, 190), (300, 150), (380, 60)], 30, (1.01, 1.02), 4)]
B = [
    ([(320, 5), (300, 90), (310, 200), (340, 310), (362, 425)], 120, (.98, 1.0), 3), ([(312, 5), (250, 50), (205, 150), (200, 270), (250, 390), (300, 480)], 100, (.98, .92), 2), ([(308, 5), (220, 50), (150, 150), (120, 270), (150, 400), (222, 510)], 80, (.99, .95), 2),
    ([(335, 5), (390, 60), (425, 170), (415, 280), (368, 410)], 90, (.99, 1.0), 2), ([(338, 5), (460, 50), (530, 140), (540, 250), (490, 370), (455, 470), (505, 570)], 100, (.98, .85), 2), ([(342, 5), (500, 45), (590, 150), (615, 270), (590, 370), (560, 440)], 70, (.99, 1.0), 2),
    ([(300, 370), (290, 470), (245, 555)], 60, (.95, .72), 3), ([(350, 410), (325, 490), (330, 558)], 60, (.95, .70), 2), ([(400, 400), (400, 480), (440, 560)], 60, (.95, .72), 3), ([(450, 390), (455, 480), (470, 562)], 50, (.97, .75), 3), ([(225, 370), (240, 460), (215, 555)], 40, (.97, .80), 3),
    ([(150, 95), (90, 190), (66, 290), (95, 378)], 26, (1.0, 1.05), 4), ([(110, 320), (112, 420), (150, 480)], 24, (1.0, 1.02), 3), ([(560, 90), (625, 180), (640, 280), (662, 320)], 22, (1.0, 1.06), 4), ([(560, 330), (545, 420), (585, 490)], 26, (1.0, 1.02), 3)]
SL = [
    ([(285, 100), (310, 200), (312, 320), (300, 430), (282, 585)], 66, (.99, .35), 3), ([(262, 18), (340, 60), (410, 160), (445, 270), (445, 360), (430, 450)], 80, (.98, .90), 2), ([(262, 15), (380, 30), (480, 110), (535, 220), (545, 330), (500, 430), (515, 550)], 100, (.98, .80), 2),
    ([(262, 12), (420, 8), (540, 70), (605, 170), (630, 280), (610, 380), (585, 445)], 90, (.99, 1.0), 2), ([(480, 320), (445, 410), (430, 480), (470, 555)], 56, (.97, .72), 3), ([(560, 320), (510, 420), (480, 490), (512, 556)], 46, (.98, .80), 3), ([(610, 340), (575, 430), (537, 490), (556, 522)], 34, (.99, 1.0), 3),
    ([(545, 60), (622, 140), (662, 230), (655, 330), (640, 375)], 22, (1.0, 1.05), 4), ([(300, 40), (330, 130), (345, 220), (365, 290)], 34, (.97, .9), 2)]
FLY = {"F": [([(646, 495), (634, 466), (605, 454.6), (560, 463), (505, 492), (470, 538), (451, 580), (449, 605), (458, 618)], 1.0), ([(648, 490), (650, 472), (636, 456), (608, 454), (570, 464), (530, 485)], .8), ([(648, 495), (661, 483), (692, 500), (717, 536), (738, 578), (743, 610)], .9),
             ([(650, 500), (700, 512), (727, 556), (746, 612), (750, 642), (740, 668)], .9), ([(476, 640), (470, 668), (478, 688), (489, 698)], .9), ([(730, 620), (740, 650), (737, 680), (723, 700)], .8)],
       "R": [([(272, 498), (215, 462), (150, 478), (100, 520), (74, 565), (58, 606), (69, 628)], .9), ([(70, 620), (60, 655), (72, 674)], .8)],        "L": [([(996, 498), (1050, 472), (1100, 505), (1135, 560), (1148, 610), (1138, 648)], .9)]}


EARCUT = dict(SR=[(322, 306), (344, 303), (348, 330), (356, 392), (360, 414), (336, 402), (312, 374), (296, 344), (296, 320)], SL=[(354, 322), (372, 314), (392, 308), (410, 310), (424, 326), (427, 345), (419, 368), (400, 392), (372, 413), (346, 414), (350, 360)])     # 実際に抜く耳の形（立体の耳に合わせて、絵より少し小さい）
VID = dict(F=0, R=1, L=2, SR=3, B=4, SL=5)                    # 毛束がどの絵から来たか（6 はどの向きでも見せる束）
SKIN = dict(                                                # 後ろの 3 枚で、髪ではない所（耳・顔・首・襟）
    SR=[[(318, 288), (346, 283), (348, 330), (356, 392), (360, 414), (336, 400), (308, 372), (290, 342), (287, 318)], [(330, 412), (360, 414), (364, 445), (372, 490), (395, 525), (429, 558), (429, 600), (290, 600), (290, 542), (340, 536), (327, 480)],
        [(447, 345), (480, 312), (520, 292), (545, 265), (570, 252), (566, 300), (553, 335), (535, 372), (560, 362), (600, 318), (660, 366), (640, 395), (615, 450), (600, 560), (480, 522), (458, 455), (443, 400)], [(428, 462), (476, 516), (470, 600), (434, 600), (433, 558), (426, 510)]],
    SL=[[(212, 128), (238, 195), (264, 245), (270, 262), (270, 300), (274, 350), (277, 400), (279, 442), (252, 503), (270, 545), (281, 588), (281, 600), (120, 600), (90, 450), (55, 372), (85, 352), (128, 332), (150, 290), (170, 245)],
        [(352, 292), (372, 298), (392, 277), (412, 271), (432, 290), (442, 325), (426, 366), (400, 393), (372, 413), (386, 450), (397, 492), (412, 502), (414, 540), (420, 600), (287, 600), (287, 588), (300, 520), (326, 460), (346, 414), (350, 360)], [(414, 540), (500, 562), (500, 600), (414, 600)]],
    B=[[(395, 488), (420, 490), (432, 530), (458, 572), (235, 572), (240, 552), (252, 545), (385, 545)]])


def heads():
    """全身図の右真横・真後ろ・左真横から頭を切り出し、もう一度だけ拡大する"""
    from .sheets import head_crop
    return {v: head_crop(c, r) for v, c, r in (("SR", 2, 0), ("B", 0, 1), ("SL", 2, 1))}


_MASK = {}


def masks():
    """絵から髪だけを抜く。返すのは、切り出した絵と、髪の濃さ 0..1"""
    from .sheets import up
    from PIL import Image, ImageDraw
    if _MASK:
        return _MASK
    im = up("10-hair-9"); hd = heads()
    for v, (_, _, _, _, b, s, _) in VIEWS.items():
        if v in hd:
            a = np.asarray(hd[v].crop((0, 0, b[2], b[3] - b[1])).resize((int(b[2] * s), int((b[3] - b[1]) * s)), Image.LANCZOS), float) / 255
        else:
            a = np.asarray(im.crop(tuple(int(q * s) for q in b)), float) / 255
        m = smoothstep(.02, .07, np.abs(a - 1).max(-1)); c = binary_closing(m > .5, iterations=4); l, n = label(~c); size = np.bincount(l.ravel()); size[0] = 0
        ext = np.isin(l, np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]]))) & (l > 0); far = distance_transform_edt(~ext); near = np.full(n + 1, 1e9); np.minimum.at(near, l.ravel(), far.ravel()); low = np.zeros(n + 1); np.maximum.at(low, l.ravel(), np.repeat(np.arange(len(l)) / s + b[1], l.shape[1]))      # 外の背景に近い穴は、後れ毛のすき間。奥の穴は、髪の白い光
        c |= np.isin(l, np.where((size < 40) | ((near > (5 if v in hd else 18)) & (size < 26000) & (low < (632 if v not in hd else 999))))[0]) & (l > 0); m = np.maximum(m, gaussian_filter(c.astype(float), .8) > .5)                    # 線に囲まれた白い光は髪に含める
        if v in hd:
            I = Image.new("L", a.shape[1::-1], 255); D = ImageDraw.Draw(I)
            put_ = lambda D, q, c: D.polygon([(x * s, (y - b[1]) * s) for x, y in q], fill=c)
            old = SKIN[v][0 if v == "SR" else 1] if v in EARCUT else [(118, 292), (147, 292), (156, 350), (180, 408), (212, 455), (204, 488), (176, 446), (134, 374)]
            if True:                                       # 絵の耳と立体の耳の差は、近くの髪の色で塗りつぶす
                e = Image.new("L", I.size, 0); put_(ImageDraw.Draw(e), old, 255); e = binary_erosion(np.asarray(e) < 128, iterations=4, border_value=1)
                if v != "B":
                    e[int((420 - b[1]) * s):] = True
                lum = a.mean(-1); ok = binary_opening(e & (m > .9) & (lum > .55) & (lum < .93) & (a[..., 0] - a[..., 1] < .07), iterations=2); _, (iy, ix) = distance_transform_edt(~ok, return_indices=True); f = np.stack([gaussian_filter(a[iy, ix, c], 5 * s) for c in range(3)], -1); w = gaussian_filter((~e).astype(float), 1.5)[..., None]; a = np.where(e[..., None], a, f) * np.minimum(1, w * 2) + a * (1 - np.minimum(1, w * 2)); m = np.where(e, m, 1.0)
            for i, q in enumerate(SKIN[v]):
                ear = v in EARCUT and i == (0 if v == "SR" else 1)
                if ear and v == "SL":
                    put_(D, [(346, 414)] + [p_ for p_ in q if p_[1] >= 413], 0)
                put_(D, EARCUT[v] if ear else q, 0)
            if v != "SL":
                D.rectangle((0, (562 - b[1]) * s, 9999, 9999), fill=0)
            else:
                D.rectangle((345 * s, (556 - b[1]) * s, 9999, 9999), fill=0)
            m = m * gaussian_filter(np.asarray(I, float) / 255, .8)
        _MASK[v] = (a, m)
    return _MASK


class Shell:
    MF = [(-8, 1696), (-34, 1690), (-62, 1676), (-84, 1656), (-98, 1632), (-104, 1604), (-105, 1575), (-103, 1545), (-99, 1518), (-94, 1492), (-86, 1466)]          # 正中線の前
    MB = [(25, 1700), (60, 1694), (96, 1676), (125, 1648), (143, 1612), (151, 1575), (152, 1545), (146, 1518), (130, 1494), (110, 1472), (94, 1450), (84, 1428)]   # 後ろ（全身図の側面から）

    def __init__(self, sk):
        self.sk = sk; pts = [(4, y, z) for y, z in self.MF] + [(0, y, z) for y, z in self.MB]; self.ext = {}
        for v, (_, m) in list(masks().items())[:3]:
            s = binary_opening(m[::4, ::4] > .5, iterations=6); R_, _ = axes(v); b = VIEWS[v][4]; e = []
            for y in range(4, s.shape[0], 14):
                x = np.where(s[y])[0]
                if len(x) < 20:
                    continue
                (u0, z), (u1, _) = px2uz(v, np.array([(b[0] + x[0], b[1] + y), (b[0] + x[-1], b[1] + y)])); e.append((z, u0, u1))
                if z < 1470:
                    continue
                c = C @ R_                                                                   # 輪郭の点は、軸を通り画面に平行な面の上にあるとみなす
                for q in (u0, u1):
                    P = C + R_ * (q - c); pts.append((P[0], P[1], z))
            self.ext[v] = np.array(e)
        for a in (-90, -45, 0, 45, 90, 135, 180, -135):                                      # 首まわりの下端
            pts.append((np.sin(np.radians(a)) * 70, 22 - np.cos(np.radians(a)) * 74, 1428))
        d = np.array(pts, float) - C; r = np.linalg.norm(d, axis=1)
        rbf = RBFInterpolator(d / r[:, None], r, kernel="thin_plate_spline", smoothing=6e-3)
        T, P = np.meshgrid(np.linspace(-180, 180, 361), np.linspace(-90, 90, 361))
        self.tab = gaussian_filter(rbf(Skull.dir(T, P).reshape(-1, 3)).reshape(T.shape), (3, 3), mode=("nearest", "wrap"))
        self.tab[:, -1] = self.tab[:, 0] = (self.tab[:, 0] + self.tab[:, -1]) / 2
        self.coef = spline_filter(self.tab, order=3, mode="nearest")

    def R(self, d, q=1.0):
        th, ph = Skull.ang(d); s = map_coordinates(self.coef, [(ph + 90) * 2, th + 180], order=3, mode="nearest", prefilter=False)
        h = self.sk.radius(th, ph) + 3.0; return h + (np.maximum(s, h + 3) - h) * q

    def at(self, d, q=1.0):
        d = unit(np.atleast_2d(d)); return C + d * np.asarray(self.R(d, q))[..., None]

    def normal(self, P):
        d = unit(np.asarray(P) - C); e = 1.5e-2; a = unit(np.cross(d, [0, 0, 1.0]) + 1e-9); b = np.cross(d, a)
        n = unit(np.cross(self.at(d + a * e) - self.at(d - a * e), self.at(d + b * e) - self.at(d - b * e))); return np.where((n * d).sum(-1, keepdims=True) < 0, -n, n)

    def cast(self, v, uz, q, cyl=0, zc=1575, zd=1505):
        """絵の上の点を、その絵のカメラから見た手前側の面へ載せる。外形からはみ出す点は、縁の横に浮かせる"""
        R_, D = axes(v); q = np.broadcast_to(q, (len(uz),)); c = np.array([C[0], C[1], 0]); u, z = uz[:, 0] - c @ R_, uz[:, 1]
        base = c + R_ * u[:, None] + np.array([0, 0, 1.0]) * z[:, None]
        t = np.linspace(150, -10, 161); X = base[:, None] + D * t[None, :, None]; d = X - C
        rr = self.R(d.reshape(-1, 3), np.repeat(q, len(t))).reshape(len(uz), -1)
        if np.any(cyl):                                                                                  # 頬の横に垂れる束は、あごの下へ巻き込まず、まっすぐ下ろす
            rr = lerp(rr, cyl * np.linalg.norm(d, axis=-1) / np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-6), smoothstep(zc, zd, X[..., 2]))
        g = np.linalg.norm(d, axis=-1) - rr
        hit = g < 0; k = np.where(hit.any(1), hit.argmax(1), np.argmin(g, 1)); return base + D * t[k][:, None]


def blade(P, W, N, thick=.20, across=5, root=.35, peak=.42, power=.72):
    """中心線 P、幅 W、法線 N の毛束。表がふくらむレンズ形で、先は 1 点"""
    n = len(P); t = np.linspace(0, 1, n); T, S, Nn = frames(P, N)
    w = np.where(t < peak, lerp(root, 1, np.sin(np.clip(t / peak, 0, 1) * np.pi / 2)), np.clip((1 - t) / (1 - peak), 0, 1) ** power) * W / 2
    s = np.linspace(-1, 1, across); h = np.minimum(w * thick * 2, 5.0)
    top = P[:, None] + S[:, None] * (s[None, :, None] * w[:, None, None]) + Nn[:, None] * ((1 - s ** 2)[None, :, None] * h[:, None, None])
    ring = np.concatenate([top, (P - Nn * (h * .5)[:, None])[:, None]], 1)[:-1]; m = across + 1
    V = np.vstack([ring.reshape(-1, 3), P[-1:]]); F_ = grid_faces(n - 1, m, wrap=True); e = (n - 2) * m
    F_ += [(e + j, e + (j + 1) % m, len(V) - 1) for j in range(m)] + [tuple(range(m))[::-1]]
    nn = vertex_normals(V, F_)
    if (nn[(n // 2) * m + across // 2] * Nn[n // 2]).sum() < 0:
        F_ = [f[::-1] for f in F_]
    tt = np.concatenate([np.repeat(t[:-1], m), [1.0]]); ss = np.concatenate([np.tile(np.append(s, 0.0), n - 1), [0.0]]); un = np.concatenate([np.tile(np.append(np.zeros(across), 1.0), n - 1), [0.0]])
    return V, F_, tt, ss, un


class Hair:
    def __init__(self, sk):
        self.sh = Shell(sk); self.mesh = Mesh("Suiren_Hair"); self.attr = {k: [] for k in ("t", "az", "z0", "len", "view", "cross")}; self.N = []; self.rng = np.random.default_rng(20261228); self.count = 0

    def put(self, P, W, tex, layer=2, view=6, seg=18, thick=.2, tip=0.0, hook=0.0, shade=1.0, root=.35, peak=.42, power=.72):
        P = resample(P, 60); P = resample(gaussian_filter1d(P, 2.0, axis=0, mode="nearest"), seg); N = self.sh.normal(P); t = np.linspace(0, 1, seg)
        if tip:
            P = P + N * (tip * smoothstep(.6, 1, t) ** 1.4)[:, None]
        if hook:
            P = P + unit(np.cross(unit(np.gradient(P, axis=0)), N)) * (hook * smoothstep(.55, 1, t) ** 1.6)[:, None]
        V, F_, tt, ss, un = blade(P, W, N, thick, root=root, peak=peak, power=power)
        if tex in VIEWS:
            uv = view_uv(tex, V)
        else:
            u0 = self.rng.random() * .70 + .02
            uv = np.stack([(SX0 + STRIP[tex] * SW1 + 6 + (SW1 - 12) * (u0 + (ss * .5 + .5) * min(W / 120, .26))) / AW, 1 - (SY + 6 + (SH - 12) * np.clip(tt, 0, 1)) / AH], 1)
        r = shade * lerp(.985, 1.015, self.rng.random()); c = r * lerp(1, .80, un) * (1 if layer > 1 else .88)
        col = np.stack([c, c, np.minimum(c * 1.0, 1)], 1); a = lerp(1.0, .35, smoothstep(.7, 1, tt)); self.mesh.add(V * MM, F_, uv=uv, color=np.column_stack([np.clip(col, 0, 1), a]))
        nl = vertex_normals(V, F_); sn = unit(nl * .45 + self.sh.normal(V) * .75); sn[un > .5] = nl[un > .5]; self.N.append(sn)
        th, _ = Skull.ang(P[-1] - C); n = len(V); L_ = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        for k, q in (("t", tt), ("az", np.full(n, th)), ("z0", np.full(n, P[-1, 2])), ("len", np.full(n, L_)), ("view", np.full(n, float(view))), ("cross", ss)):
            self.attr[k].append(q)
        self.count += 1

    def traced(self, v, items, layer_q=.012):
        for i, (pts, W, (q0, q1), layer) in enumerate(items):
            uz = spline(px2uz(v, pts), 48); q = lerp(q0, q1, np.linspace(0, 1, 48) ** (1.5 if q1 < .7 else 1)) + layer_q * (layer - 2) * 2 + .004 * (i % 3)
            low = q1 < .7 and pts[-1][1] > (700 if v in "FRL" else 540) and v != "B"; P = self.sh.cast(v, uz, lerp(q0, .8, np.linspace(0, 1, 48)) if low else q, dict(R=83, L=75, F=75, SR=80, SL=74)[v] + 3 * (layer - 2) if low else 0)
            y = gaussian_filter1d(P, 3, axis=0, mode="nearest"); P = lerp(P, y, .8)
            R_, _ = axes(v); P = P + R_ * ((uz[:, 0] - P @ R_)[:, None]); P[:, 2] = uz[:, 1]      # ならしても、絵の上の位置は動かさない
            R_, D = axes(v)
            if np.mean(np.abs(self.sh.normal(P[8:]) @ D)) < .42:                      # 正面の絵で寝ている束は、斜めの絵のほうに任せる
                continue
            k = VIEWS[v][3]; self.put(P, W * k * 1.12, v, layer=layer, view=VID[v], seg=22, thick=.12 if W * k > 20 else .2, peak=.4, root=.14, power=.5)

    def down(self, az, z1, q0, q1, el0=74, bend=0.0, n=40):
        """つむじから、方位 az の子午線に沿って高さ z1 まで下りる線"""
        t = np.linspace(0, 1, n); lo, hi = -80.0, 60.0
        for _ in range(30):
            m = (lo + hi) / 2; z = self.sh.at(Skull.dir(az, m), q1)[0, 2]; lo, hi = (m, hi) if z < z1 else (lo, m)
        el = lerp(el0, (lo + hi) / 2, t); a = az + bend * np.sin(np.pi * t) * 30 + (1 - t) ** 3 * (18 if az > 0 else -10)
        return self.sh.at(Skull.dir(a, el), lerp(q0, q1, t ** 1.3))

    def build(self):
        r = self.rng
        side = lambda a: "cream" if 0 <= a < 176 else "purple"
        wrap = lambda a: (a + 180) % 360 - 180
        nape = lambda a: np.interp(abs(a), [70, 100, 125, 150, 180], [1540, 1492, 1462, 1444, 1436])
        # 内側: 隙間を埋める暗い束。耳の所は、耳の上で止める
        for a in np.arange(104, 258, 8.0):
            a = wrap(a); z = 1560 if abs(a) < 112 else nape(a) + r.uniform(-6, 6)
            self.put(self.down(a, z, .70, .45 if abs(a) < 112 else .55, bend=r.uniform(-.1, .1), el0=22), 30, "under", layer=1, shade=.90, thick=.10, tip=r.uniform(-2, 2), hook=r.uniform(-6, 6))
        # 襟足: 首の横から後ろへ、外へはねる束。横のものは、正面からも首の両わきに見える
        for a in np.concatenate([np.linspace(108, 252, 17), [116, 122, 129, 137, 244, 238, 231, 223]]):
            a = wrap(a + r.uniform(-2, 2)); near = abs(a) < 142; z = (1408 if near else 1424) + r.uniform(-4, 30); s = "under" if r.random() < .7 else side(a)
            top = self.sh.at(Skull.dir(a, -8), .78)[0]; d = Skull.dir(a, 0); rad = 57 if near else 64; end = np.array([d[0] * rad * 1.02, 24 + d[1] * rad, z]); mid = (top + end) / 2 - d * 9
            P = spline(np.array([top, mid, lerp(mid, end, .6) - d * 2, end + d * r.uniform(2, 12)]), 40)
            self.put(P, r.uniform(13, 21), s, layer=1, shade=r.uniform(.92, 1), thick=.22, hook=r.uniform(6, 15) * r.choice([-1, 1]), root=.6)
        for v, items, use in (("B", B, (6, 7, 8, 9, 10)), ("SR", SR, (4, 6, 7, 8)), ("SL", SL, (0, 4, 5, 6))):        # 大きな面は dome に任せ、下端の束だけ立体にする
            self.traced(v, [items[i] for i in use])
        self.traced("R", R); self.traced("L", L); self.traced("F", F)
        for v, items in FLY.items():
            for pts, d in items:
                uz = spline(px2uz(v, pts), 26); P = self.sh.cast(v, uz, 1.03); P = gaussian_filter1d(P, 1.5, axis=0, mode="nearest"); self.put(P, 2.2 * d, "purple" if px2uz(v, pts[-1])[0] < 0 else "cream", layer=4, view=VID[v], seg=24, thick=.35, root=.5, peak=.3)
        m = self.mesh; m.N = np.vstack(self.N); m.attr = {k: np.concatenate(v) for k, v in self.attr.items()}
        return dict(Suiren_Hair=m, Suiren_HairPlate=self.plate(), Suiren_HairView=self.sheets(), Suiren_HairCap=self.cap())

    def cast_dome(self, v, uz, lift):
        """絵の上の点を、その絵のカメラから見た髪の面（dome）の少し手前へ載せる。頬の横の束は、あごの下へ巻き込まず、まっすぐ下ろす"""
        R_, D = axes(v); c = np.array([C[0], C[1], 0]); base = c + R_ * (uz[:, 0] - c @ R_)[:, None] + np.array([0, 0, 1.0]) * uz[:, 1:]; t = np.linspace(150, -10, 161); X = base[:, None] + D * t[None, :, None]; d = X - C; r = np.linalg.norm(d, axis=-1)
        A = np.degrees(np.arctan2(d[..., 0], -d[..., 1])); E = np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1]))); rr = self.sh.R(d.reshape(-1, 3), self.dome_q(A, E).ravel()).reshape(r.shape) + lift
        cy = 80 * r / np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-6); w = smoothstep(116, 96, np.abs(A)) * smoothstep(1535, 1500, X[..., 2]); rr = np.maximum(rr, lerp(0, cy, w)); g = r - rr; hit = g < 0
        k = np.where(hit.any(1), hit.argmax(1), np.argmin(g, 1)); return base + D * t[k][:, None]

    def sheets(self):
        """6 方向の絵の髪を、それぞれ 1 枚の面にして外形へ載せたもの。後れ毛や毛先は絵のまま残る。その絵の向きから見たときだけ出す"""
        out = Mesh("Suiren_HairView"); view, cross = [], []; self.uvs = []
        for v, (_, m) in masks().items():
            _, x0, y0, k, b, s, _ = VIEWS[v]; hi = v in "FRL"; st = 5.0 if hi else 10.0; xs, ys = np.arange(b[0], b[2] + .1, st), np.arange(b[1], b[3] + .1, st); X, Y = np.meshgrid(xs, ys); nr, nc = X.shape
            uz = px2uz(v, np.stack([X.ravel(), Y.ravel()], 1)); R_, D = axes(v); P = self.cast_dome(v, uz, 2.5 if hi else 3.0); dep = (P @ D).reshape(nr, nc); dep = np.maximum(gaussian_filter(dep, 1.2, mode="nearest"), dep).ravel(); P = P + D * (dep - P @ D)[:, None]
            f = maximum_filter(m, int(3 * s)) > .12; use = np.zeros((nr - 1, nc - 1), bool)
            for j in range(nr - 1):
                for i in range(nc - 1):
                    use[j, i] = f[int((ys[j] - b[1]) * s):int((ys[j + 1] - b[1]) * s) + 1, int((xs[i] - b[0]) * s):int((xs[i + 1] - b[0]) * s) + 1].any()
            F_ = [(j * nc + i, (j + 1) * nc + i, (j + 1) * nc + i + 1, j * nc + i + 1) for j, i in zip(*np.where(use))]; idx = np.unique(np.array(F_)); mp = np.full(nr * nc, -1); mp[idx] = np.arange(len(idx)); F_ = [tuple(int(mp[i]) for i in f_) for f_ in F_]
            c0 = np.array(P0 if v == "F" else (273, 500) if v == "R" else (991, 508) if v == "L" else (545, 12) if v == "SR" else (330, 5) if v == "B" else (262, 15), float) - [0, 25 / k * .3]; an = np.arctan2(X.ravel() - c0[0], Y.ravel() - c0[1]) / np.pi * (26 if hi else 20) + 30
            Q = P[idx]; N = self.sh.normal(Q); N = unit(N * .8 + D * .35); out.add(Q * MM, F_, uv=view_uv(v, Q), color=np.tile([1, 1, 1, 0.0], (len(Q), 1))); self.uvs.append(N); view.append(np.full(len(Q), 8.0 + VID[v])); cross.append(an[idx])
        out.N = np.vstack(self.uvs); out.attr = dict(t=np.zeros(len(out.V)), view=np.concatenate(view), cross=np.concatenate(cross)); return out

    def plate(self):
        """髪の表の面。6 方向の絵を、向きに応じて混ぜて 1 枚に焼いたもの（dome.png）を貼り、髪の形に抜く。束はこの上に載る"""
        m = Mesh("Suiren_HairPlate"); nc, nr = 145, 66; A, E = np.meshgrid(np.linspace(-180, 180, nc), np.linspace(DOME[0], DOME[1], nr)); P = self.sh.at(Skull.dir(A, E).reshape(-1, 3), self.dome_q(A, E).ravel()); F_ = grid_faces(nr, nc); N = self.sh.normal(P)
        if np.cross(P[F_[0][1]] - P[F_[0][0]], P[F_[0][2]] - P[F_[0][0]]) @ N[F_[0][0]] < 0:
            F_ = [f[::-1] for f in F_]
        m.add(P * MM, F_, uv=np.stack([(A.ravel() + 180) / 360, (E.ravel() - DOME[1]) / (DOME[0] - DOME[1])], 1), color=np.tile([1, 1, 1, .8], (len(P), 1))); m.N = N; m.attr = dict(t=np.zeros(len(m.V))); return m

    @staticmethod
    def dome_q(A, E):
        """耳より下は、首へ向かってすぼめる"""
        return lerp(np.where(np.abs(A) < 60, lerp(.97, .97 - .67 * smoothstep(60, 42, np.abs(A)), smoothstep(26, 0, E)), .97), np.where(np.abs(A) < 105, .40, .60), smoothstep(np.where(np.abs(A) < 105, -12, -22), np.where(np.abs(A) < 105, -32, -46), E))

    def bake(self, out, w=3072, h=1280):
        A, E = np.meshgrid((np.arange(w) + .5) / w * 360 - 180, DOME[0] + (np.arange(h) + .5) / h * (DOME[1] - DOME[0])); s = 4; P = self.sh.at(Skull.dir(A[::s, ::s], E[::s, ::s]).reshape(-1, 3), self.dome_q(A[::s, ::s], E[::s, ::s]).ravel())
        import cv2
        big = lambda q: cv2.resize(q.reshape(h // s, w // s).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC); acc, al, tot = np.zeros((h, w, 3)), np.zeros((h, w)), np.zeros((h, w)) + 1e-6; src = filled()
        for v, c0, c1 in (("F", -27, 27), ("R", -76, -27), ("L", 27, 76), ("SR", -138, -76), ("SL", 76, 138), ("B", 138, 222)):
            R_, _ = axes(v); _, x0, y0, k, box, sc, _ = VIEWS[v]; a, m = src[v]; x, y = big((warp(v, P @ R_ / k + x0, True) - box[0]) * sc), big((y0 - (P[:, 2] - 1447) / k - box[1]) * sc)
            aa = np.where(A < -138, A + 360, A) if v == "B" else A; fd = 5; ww = smoothstep(c0 - fd, c0 + fd, aa) * smoothstep(c1 + fd, c1 - fd, aa)
            im = cv2.remap(np.dstack([a, m]).astype(np.float32), x, y, cv2.INTER_AREA if v in "FRL" else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); acc += im[..., :3] * ww[..., None]; al += im[..., 3] * ww; tot += ww
        from PIL import Image
        Image.fromarray((np.clip(np.dstack([acc / tot[..., None], al / tot]), 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(out)

    def cap(self):
        """頭皮を覆う下地。生え際より内側だけ"""
        m = Mesh("Suiren_HairCap"); nr, nc = 26, 72; th = np.linspace(-180, 180, nc, endpoint=False)
        end = np.interp(np.abs(th), [0, 25, 45, 62, 80, 100, 118, 140, 180], [50, 48, 43, 34, 22, 6, -28, -42, -46]); P = np.array([self.sh.at(Skull.dir(th, 89 - (89 - end) * v), float(np.interp(v, [0, .7, 1], [.60, .45, .10]))) for v in np.linspace(0, 1, nr)]).reshape(-1, 3)
        F_ = grid_faces(nr, nc, wrap=True) + [tuple(range(nc))[::-1]]
        if (vertex_normals(P, F_) * (P - C)).sum() < 0:
            F_ = [f[::-1] for f in F_]
        s = smoothstep(-3, 3, P[:, 0] - np.interp(P[:, 1], [-60, 0, 60, 120], [30, 32, 14, 0]))[:, None]; c = lerp(srgb("#847a94"), srgb("#cdbdb6"), s) * np.clip(np.interp(P[:, 2], [1470, 1560], [.8, 1]), 0, 1)[:, None]
        m.add(P * MM, F_, color=np.column_stack([c, np.zeros(len(P))])); m.attr = dict(t=np.zeros(len(P))); return m


_FILL = {}


def filled():
    """髪の外へ、近くの髪の色を伸ばした絵。頭の外形にかかる線も消す（別の向きから見たときに、縁の線が汚れになるため）"""
    if _FILL:
        return _FILL
    for v, (a, m) in masks().items():
        hi = v in "FRL"; n = 5 if hi else 2; lum = a.mean(-1); _, _, _, _, box, s, _ = VIEWS[v]; core = binary_erosion(m > .5, iterations=n) & (lum > .5) & (lum < .955) & (a[..., 0] - a[..., 1] < .075)       # 線・毛先の赤・白い光は伸ばさない
        keep = m > .35 if hi else binary_erosion(m > .5, iterations=2); mm = m
        if v != "F":
            keep &= a[..., 0] - a[..., 1] < .24
            y = np.arange(len(m))[:, None] / s + box[1]; lim = 640 if hi else 380; bg = (m < .5) & (y < lim); l, k = label(bg); ext = np.isin(l, np.unique(np.concatenate([l[0], l[:, 0], l[:, -1]]))) & bg; d = distance_transform_edt(~ext) / s
            band = (d < (13 if hi else 16)) & (y < lim); keep &= ~band; core &= ~band; mm = np.where(band | (ext & (y < lim)), 1.0, m)
        core = binary_opening(core, iterations=3 if hi else 1); _, (iy, ix) = distance_transform_edt(~core, return_indices=True); far = a[iy, ix]; far = np.stack([gaussian_filter(far[..., c], 3 if hi else 5) for c in range(3)], -1); _FILL[v] = (np.where(keep[..., None], a, far), mm)
    return _FILL


def paint_views(out):
    """6 方向の絵の髪を、形ごと抜いたもの。毛先の外は近くの髪の色で埋め、白い縁が出ないようにする"""
    from PIL import Image
    A = np.zeros((AH, AW, 4)); A[..., :3] = srgb("#b7adc0")
    for v, (a, m) in masks().items():
        *_, (sx, sy) = VIEWS[v]; h, w = m.shape; _, (iy, ix) = distance_transform_edt(m < .85, return_indices=True); c = np.where((m < .85)[..., None], a[iy, ix], a); A[sy:sy + h, sx:sx + w, :3] = c; A[sy:sy + h, sx:sx + w, 3] = m
    Image.fromarray((np.clip(A, 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(out); return out


def paint(out):
    """毛束の絵。上段は設定画 3 枚と全身図の頭 3 枚（A は髪の形）、右下は襟足と隙間用の筋"""
    from PIL import Image
    A = np.ones((AH, AW, 4)); A[..., :3] = srgb("#b7adc0")
    for v, (f, m) in filled().items():
        *_, (sx, sy) = VIEWS[v]; h, w = m.shape; A[sy - 8:sy + h + 8, sx - 8:sx + w + 8, :3] = np.pad(f, ((8, 8), (8, 8), (0, 0)), mode="edge"); A[sy - 4:sy + h + 4, sx - 4:sx + w + 4, 3] = np.pad(m, 4)
    r = np.random.default_rng(7); u = np.arange(SW1); vv = np.linspace(0, 1, SH)[:, None]
    def lines(s):
        q = gaussian_filter1d(r.standard_normal(SW1), s, mode="wrap"); return q / q.std()
    for name, (base, dark, lite, line) in dict(purple=("#b9afc3", "#8f86a2", "#cfc6d8", "#5a5168"), cream=("#f2e7e0", "#cbb9b8", "#fdf6f0", "#8f7a78"), teal=("#b3cfd6", "#8aa9b8", "#d5e6ea", "#5a6f80"), under=("#9a90a8", "#777089", "#b0a6bb", "#4a4358")).items():
        idx = (u[None] + (9 * np.sin(vv * 4.2) + 4 * np.sin(vv * 9 + 1)).astype(int)) % SW1; f = (.5 * lines(3) + .8 * lines(9) + .8 * lines(26))[idx]; f /= f.std(); c = np.ones(idx.shape + (3,)) * srgb(base)
        mix = lambda c, col, m: c * (1 - np.clip(m, 0, 1)[..., None]) + srgb(col) * np.clip(m, 0, 1)[..., None]
        c = mix(c, dark, .75 * smoothstep(.3, 1.9, -f)); c = mix(c, lite, .7 * smoothstep(.4, 1.8, f)); g = lines(1.1); th_ = np.sort(g)[-10]; ln = gaussian_filter1d((g > th_).astype(float), .8, mode="wrap")
        c = mix(c, line, 1.0 * ln[idx] * smoothstep(.02, .2, vv)); c = mix(c, lite, .55 * np.exp(-((vv - .30) / .07) ** 2) * smoothstep(-.3, 1.0, f)); c = mix(c, dark, .55 * smoothstep(.12, 0, vv) * np.ones_like(f)); c = mix(c, dark, .45 * smoothstep(.72, 1, vv) * np.ones_like(f))
        A[SY:SY + SH, SX0 + STRIP[name] * SW1:SX0 + (STRIP[name] + 1) * SW1, :3] = c
    Image.fromarray((np.clip(A, 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(out); return out
