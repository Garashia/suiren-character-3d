"""工程 1-2: 髪のない頭部、目・鼻・口・耳、表情の形状。

頭部は「中心 C からの半径」を RBF で補間した曲面。制御点は設定画の
側面シルエット、正面の輪郭、斜め 45 度の頬線から測った mm 値。
その上に経緯度グリッドを張り、目と口の輪郭へ頂点を調和写像で寄せる。
"""
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, spline_filter
from .core import *
from .params import P as FP

C = np.array([0.0, 22.0, 1558.0])          # 頭部の中心 (mm)
CHIN_Z = 1447.0

# --------------------------------------------------------- 頭蓋と顔の制御点
MID = [  # 正中線（鼻を除いた側面輪郭）: y, z
    (-79, 1576), (-80, 1592), (-76, 1612), (-63, 1635), (-36, 1655), (0, 1667), (38, 1669),
    (78, 1655), (110, 1624), (126, 1582), (123, 1542), (108, 1508), (92, 1486),
    (-77.5, 1557), (-77.5, 1540), (-81, 1524), (-85.5, 1508), (-87, 1496), (-85.5, 1488), (-83.5, 1480),
    (-79.0, 1470), (-76.5, 1461), (-73, 1453.0), (-66, 1447.4), (-52, 1448.6), (-22, 1455),
]
SIDE = [  # x, y, z（右半分は鏡像）
    # 正面から見た輪郭
    (7.9, -66.4, 1451.0), (17, -58, 1455.1), (31.9, -40.8, 1464.6), (44.7, -21.3, 1476.4), (54.5, -7.7, 1489.1), (61.6, 2, 1503.9),
    (66, 6, 1522), (70.5, 12, 1545), (73.5, 22, 1575), (71, 30, 1608), (55, 36, 1640), (32, 38, 1660),
    # 斜め 45 度の頬と額
    (15, -80.6, 1500), (14, -77.6, 1486), (12.1, -73.2, 1465.4), (21.9, -64.5, 1475.5), (28, -69, 1496), (30, -71, 1512),
    (40, -57, 1500), (37.6, -53.6, 1477.8), (44, -58.5, 1520), (52, -44, 1512), (54, -32, 1498),
    (20, -75.5, 1540), (38, -65.5, 1544), (56, -46, 1545), (64, -26, 1545), (61, -34, 1524),
    (20, -78, 1575), (40, -68, 1575), (58, -48, 1575), (69, -18, 1575),
    (22, -76, 1595), (44, -62, 1597), (62, -32, 1600), (26, -58, 1630), (48, -32, 1632), (28, -22, 1655),
    # 後頭部
    (68, 62, 1575), (52, 95, 1578), (28, 118, 1580), (62, 62, 1610), (44, 88, 1622), (30, 70, 1652),
    (66, 55, 1545), (52, 85, 1535), (28, 110, 1535), (56, 45, 1508), (46, 74, 1498), (26, 96, 1495),
    # 顎の裏
    (16.2, -42.8, 1455.2), (32.4, -16.5, 1468.8), (45.7, 10.1, 1480.4), (17.8, -14.6, 1461.2),
]
NECK_RING = [(0, -20, 1452.5), (23, -14, 1457), (39.0, 7, 1470.5), (41, 27, 1482), (34, 49, 1489), (18.5, 64, 1492), (0, 69, 1492.5)]


def _cranium(p):
    """髪のない頭部の 5 方向図に合わせて、頭蓋を横へ広げ、後ろへの長さを詰める。顔の正面は動かさない"""
    x, y, z = p
    w = np.interp(z, [1500, 1515, 1529, 1545, 1575, 1604, 1634, 1664], CRANIUM_W) * float(smoothstep(-54, -12, y))
    if y > 14:
        y = 14 + (y - 14) * np.interp(z, [1486, 1508, 1542, 1582, 1624, 1655], CRANIUM_B)
    return x * (1 + w), y, z


CRANIUM_W = [.02, .05, .10, .15, .16, .145, .16, .15]            # 高さごとの横の増し分
CRANIUM_B = [.64, .71, .82, .84, .84, .80]                     # 高さごとの後頭部の縮め率
MID = [_cranium((0, y, z))[1:] for y, z in MID]
SIDE = [_cranium(q) for q in SIDE]
# 頬からあごの面をならす分: 制御点の番号 → 頭の中心から外への移動 mm。tools/fair_jaw.py が、斜めから見た輪郭にへこみが残らないように求めた
FAIR = {0: -0.75, 1: -0.27, 2: -0.33, 3: -0.64, 4: -0.42, 5: 0.07, 6: 0.81, 7: -0.53, 12: 0.21, 13: -0.46, 14: -0.75, 15: 2.90, 16: -0.70, 17: -0.21, 18: 1.03, 19: -1.35,
        20: -0.49, 21: 1.30, 22: 0.93, 23: -0.20, 24: 0.82, 25: 0.34, 26: -0.08, 27: -0.38, 50: 0.84, 51: 0.72, 52: 0.16, 53: 0.24}


def _fair(i, p):
    d = np.array(p, float) - C; return tuple(np.array(p) + d / np.linalg.norm(d) * FAIR.get(i, 0.0))


SIDE = [_fair(i, p) for i, p in enumerate(SIDE)]

# --------------------------------------------------------- 睡蓮の頭に合わせる
# 頭部素体 5 方向図（03-head-base-5）から読んだ輪郭。高さは「あご先 1447、頭頂 1669」にそろえてある
_Z = [1448, 1454, 1460, 1472, 1484, 1496, 1508, 1520, 1532, 1544, 1556, 1568, 1580, 1592, 1604, 1616, 1628, 1640, 1652, 1664]
_HW0 = [10.4, 18.5, 25.5, 38.1, 48.2, 57.2, 65.0, 71.6, 76.7, 80.6, 83.5, 85.1, 85.5, 85.1, 83.4, 79.7, 74.0, 66.3, 54.4, 34.3]          # 元の頭の半幅
_HW1 = [9.0, 15.8, 23.0, 36.8, 48.2, 55.2, 61.0, 67.3, 71.6, 74.0, 75.4, 77.2, 78.8, 79.0, 77.8, 74.7, 69.7, 62.1, 50.1, 28.5]           # 睡蓮（正面図）
_YF0 = [-72.3, -74.8, -76.8, -80.4, -84.7, -87.0, -85.8, -82.6, -79.2, -77.2, -77.5, -78.6, -79.6, -80.0, -78.6, -74.8, -69.0, -59.1, -44.0, -18.1]
_YF1 = [-63.5, -66.8, -68.2, -71.2, -75.0, -78.4, -79.8, -79.4, -78.6, -78.2, -79.0, -80.0, -80.3, -79.0, -76.3, -71.5, -64.5, -54.7, -39.5, -12.5]    # 睡蓮（側面図、鼻を除く）
_YB0 = [81.8, 81.8, 81.8, 81.8, 81.8, 81.8, 81.8, 90.7, 98.7, 104.5, 107.4, 108.5, 108.3, 106.9, 104.1, 99.6, 93.1, 84.0, 71.3, 52.9]
_YB1 = [78.0, 78.0, 78.0, 78.0, 78.0, 78.0, 78.0, 83.5, 91.5, 97.5, 102.0, 104.3, 105.5, 104.8, 102.2, 98.5, 92.8, 84.5, 72.0, 49.5]     # 睡蓮（側面図）


def _suiren(p):
    """元の制御点を、睡蓮の素体図の輪郭へ移す。横は高さごとの比、前後は顔側と後頭部で別々にずらす"""
    x, y, z = p; q = lambda a, b: np.interp(z, _Z, np.subtract(b, a))
    k = np.interp(z, _Z, np.divide(_HW1, _HW0)); wf = float(smoothstep(8, -58, y)); wb = float(smoothstep(20, 80, y))
    return x * k, y + wf * q(_YF0, _YF1) + wb * q(_YB0, _YB1), z


MID = [_suiren((0, y, z))[1:] for y, z in MID]
SIDE = [_suiren(p) for p in SIDE]

# --------------------------------------------------------- 目・眉・口（正面図, mm）
# 基準の輪郭。FP（顔パラメータ）で動かした結果を以後のすべての処理が使う
# 表情シート（11-eye-expressions-9）を拡大し、画面左の目をなぞった点。目頭→目尻。(x, y) は拡大図の画素、下の _px でシートの画素に戻す
_CELL = {"normal": (0, 0, 20, 165, 0), "shut": (869.9, 0, 438, 165, 0), "wide": (0, 533.1, 856, 145, 0), "sad": (869.9, 533.1, 438, 570, 0), "joy": (0, 1066.2, 438, 570, 0),
         "angry": (869.9, 1066.2, 856, 570, 0), "half": (0, 1599.3, 20, 985, 0), "wink": (869.9, 1599.3, 438, 985, 0)}
_OFF = {"normal": (0, 0), "shut": (418, 0), "wide": (836, 0), "sad": (418 - 418, 409), "joy": (418, 409), "angry": (836, 407), "half": (0, 826), "wink": (418, 826)}    # 虹彩がそろう位置
_CELL["sad"] = (869.9, 533.1, 20, 570, 0)
TRACE = {  # 上まぶたの縁, 下まぶたの縁（None は閉じ目）, 二重の線
    "normal": ([(738, 354), (700, 302), (650, 271), (600, 253), (500, 243), (400, 240), (300, 250), (200, 262), (168, 268)],
               [(738, 354), (680, 371), (600, 383), (500, 398), (400, 405), (320, 398), (260, 375), (215, 340), (185, 300), (168, 268)],
               [(770, 302), (720, 262), (650, 220), (550, 190), (450, 178), (350, 177), (250, 188), (160, 212)]),
    "shut": ([(1610, 378), (1550, 378), (1480, 392), (1400, 408), (1350, 411), (1280, 408), (1200, 392), (1120, 360), (1070, 332), (1038, 312)], None,
             [(1640, 330), (1590, 305), (1510, 302), (1400, 310), (1340, 310), (1250, 300), (1150, 275), (1050, 255)]),
    "wide": ([(738, 950), (700, 905), (660, 862), (610, 825), (550, 798), (500, 785), (440, 780), (380, 783), (300, 800), (230, 835), (180, 868), (160, 882)],
             [(738, 950), (680, 1000), (560, 1020), (480, 1031), (400, 1034), (330, 1023), (270, 995), (220, 955), (185, 915), (160, 882)],
             [(780, 905), (720, 850), (650, 782), (560, 735), (470, 716), (400, 716), (300, 738), (200, 785), (150, 835)]),
    "sad": ([(1604, 890), (1570, 862), (1530, 845), (1480, 836), (1380, 835), (1280, 842), (1180, 850), (1100, 858), (1040, 862)],
            [(1604, 890), (1550, 912), (1450, 935), (1350, 950), (1260, 953), (1180, 945), (1110, 920), (1070, 893), (1040, 862)],
            [(1645, 830), (1590, 795), (1500, 768), (1400, 762), (1280, 770), (1150, 793), (1020, 815)]),
    "joy": ([(740, 1445), (690, 1410), (640, 1385), (560, 1365), (480, 1355), (420, 1354), (350, 1362), (280, 1385), (220, 1412), (160, 1438)], None,
            [(770, 1402), (720, 1355), (640, 1310), (540, 1280), (440, 1272), (350, 1282), (250, 1310), (150, 1358)]),
    "angry": ([(1612, 1444), (1580, 1422), (1530, 1398), (1470, 1375), (1400, 1355), (1320, 1340), (1240, 1328), (1150, 1312), (1060, 1298), (1038, 1292)],
              [(1612, 1444), (1555, 1462), (1480, 1470), (1380, 1478), (1300, 1477), (1220, 1460), (1150, 1425), (1095, 1375), (1060, 1325), (1038, 1292)],
              [(1650, 1405), (1590, 1360), (1500, 1318), (1400, 1290), (1300, 1268), (1200, 1250), (1075, 1240)]),
    "half": ([(738, 1954), (700, 1925), (660, 1912), (600, 1908), (500, 1908), (400, 1910), (300, 1918), (200, 1925), (165, 1932)],
             [(738, 1954), (680, 1990), (600, 2005), (500, 2022), (420, 2030), (340, 2025), (270, 2005), (220, 1975), (185, 1950), (165, 1932)],
             [(780, 1905), (720, 1868), (640, 1840), (520, 1826), (400, 1828), (280, 1840), (150, 1860)]),
    "wink": ([(1610, 1978), (1550, 1980), (1480, 1995), (1400, 2012), (1320, 2020), (1240, 2012), (1180, 1998), (1120, 1975), (1060, 1945), (1038, 1935)], None,
             [(1650, 1950), (1600, 1915), (1520, 1900), (1400, 1905), (1280, 1902), (1150, 1892), (1020, 1882)]),
}
EYE_S, EYE_IN, EYE_Z0 = 42.7 / 117, 18.8, 1548.0             # シート 1 画素あたり mm、目頭の x、虹彩の中心（シートの y = 219.2）の高さ


def _px(name, c):
    """拡大図の点を、通常の目と同じ枠にそろえた正面図の mm に直す"""
    ox, oy, x0, y0, _ = _CELL[name]; dx, dy = _OFF[name]; c = np.asarray(c, float)
    x, y = x0 + (c[:, 0] - ox) / 4.8115 - dx, y0 + (c[:, 1] - oy) / 4.8115 - dy
    return np.stack([EYE_IN + (172 - x) * EYE_S, EYE_Z0 + (219.2 - y) * EYE_S], 1)


_UP, _LO, _CREASE = (_px("normal", c) for c in TRACE["normal"])
_BROW = [(12.0, 1563.4), (22, 1566.4), (35, 1568.6), (48, 1568.9), (57, 1567.6), (65.5, 1564.6)]


def _eye(c, top=0.0):
    """目の輪郭に、幅・位置・上下・目尻・角ばりの調整を掛ける"""
    c = np.array(c, float)
    t = np.clip((c[:, 0] - 18.8) / 42.7, 0, 1)
    c[:, 1] += top * np.sin(np.pi * t) ** .7 + FP.eye_outer * smoothstep(.35, 1, t)
    if FP.eye_box:                       # 目尻側だけ外へふくらませる
        s = np.sign(c[:, 1] - np.interp(c[:, 0], [18.8, 61.5], [1541.0, 1547.0]))
        c[:, 1] += s * FP.eye_box * 1.3 * np.exp(-((t - .90) / .085) ** 2)
    c[:, 0] = 40.0 + (c[:, 0] - 40.0) * FP.eye_w + FP.eye_x
    c[:, 1] += FP.eye_z
    return c


EYE_UP, EYE_LO = _eye(_UP, FP.eye_top), _eye(_LO, FP.eye_bottom)
CREASE = _eye(_CREASE, FP.eye_top) + [0, FP.crease_gap]
IRIS = dict(x=FP.iris_x, z=FP.iris_z, r=FP.iris_r)
BROW = np.array(_BROW, float)
BROW[:, 1] += FP.brow_z + FP.brow_tilt * np.linspace(-1, 1, len(BROW))
MOUTH_UP = np.array([(0, 1489.7), (2.5, 1489.95), (5.0, 1489.5), (7.4, 1488.85), (12.0, 1488.0)])
MOUTH_LO = np.array([(0, 1488.4), (2.5, 1488.45), (5.0, 1488.5), (7.4, 1488.4), (12.0, 1488.0)])
_c = (MOUTH_UP + MOUTH_LO) / 2
MOUTH_UP, MOUTH_LO = _c + (MOUTH_UP - _c) * [1, FP.mouth_open], _c + (MOUTH_LO - _c) * [1, FP.mouth_open]
MOUTH_ADJ = lambda c: np.asarray(c, float) * [FP.mouth_w, 1] + [0, FP.mouth_z]


def _roll(u, slope=False):
    """目じり側ほど奥へ回す量。平らなままだと、斜めから見たとき目だけが輪郭の外へふくらむ"""
    c = .013 * FP.eye_roll; u = np.maximum(u, 0); return 2 * c * u if slope else c * u ** 2


def eye_ball(x, z):
    """独立した眼球の前面の奥行き y。x は本人の左目を正とした値。

    顔より先に置き、まぶた・目の周りの皮膚・まつげはすべてこの面を基準にする。
    """
    u, v = np.asarray(x, float) - 37.0 - FP.eye_x, np.asarray(z, float) - 1544.0 - FP.eye_z
    k = np.clip(1 - (u / 31) ** 2 - (v / 27) ** 2, .06, 1)
    return FP.ball_y + np.tan(np.radians(FP.ball_yaw)) * u + FP.ball_round * (1 - np.sqrt(k)) + _roll(u)


def _shape_side(p):
    """輪郭の制御点に顎先とえらの調整を掛ける"""
    x, y, z = p
    c = float(smoothstep(1470, 1452, z))
    x *= 1 + (FP.chin_w - 1) * c
    x *= 1 + (FP.jaw_w - 1) * float(smoothstep(1458, 1468, z) * smoothstep(1512, 1492, z))
    return x, y, z + FP.chin_z * c


# --------------------------------------------------------- 頬とあごの柔らかさ
# 素体図の輪郭は、あご先から頬まで直線で、斜めから見ると頬がこける。立ち絵と元画像の、ふっくらした頬と丸いあごに寄せる
SOFT_Z = [1447, 1450, 1453, 1456, 1462, 1468, 1474, 1480, 1486, 1492, 1498, 1510, 1522, 1534, 1546]
SOFT_W0 = [4.0, 9.9, 14.6, 18.8, 27.5, 35.0, 42.5, 48.8, 53.2, 56.3, 58.6, 63.1, 67.8, 71.4, 74.3]        # 素体図どおりの、正面の半幅
SOFT_W1 = [6.5, 14.8, 20.4, 24.9, 32.5, 39.0, 44.9, 49.9, 54.2, 57.7, 60.6, 65.1, 68.6, 71.5, 74.3]       # 直線をなくし、上へ行くほどゆるやかに広がる曲線

# 頬を前へ出す量 (mm)。いちばん高い所は目と小鼻の間。口の高さまで下げると、斜めから見たときにしもぶくれになる
CHEEK_Z = [1447, 1456, 1464, 1472, 1480, 1488, 1496, 1504, 1512, 1520, 1528, 1536, 1546]
CHEEK_H = [0, 0, 0, .8, 2.2, 4.4, 6.8, 8.8, 10.0, 9.6, 7.2, 3.4, 0]


def _smooth_table(zs, v):
    """表を 1 mm 刻みのなめらかな曲線にする。折れ線のままだと面に折り目が付き、頬に横すじが出る"""
    g = np.arange(1400, 1601.0); return g, gaussian_filter1d(np.interp(g, zs, v), 3.0)


_KZ, _K = _smooth_table(SOFT_Z, np.divide(SOFT_W1, SOFT_W0) - 1)
_HZ, _H = _smooth_table(CHEEK_Z, CHEEK_H)


def soften(P):
    """頬を前へふくらませ（正面の輪郭は変わらない）、あごの幅を曲線に直す"""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]; a = np.abs(x)
    k = np.interp(z, _KZ, _K)
    low = smoothstep(1480, 1464, z); w = low * smoothstep(6, -26, y) + (1 - low) * smoothstep(60, 15, y)
    h = np.interp(z, _HZ, _H); c = h * np.exp(-(np.maximum(47 - a, 0) / 17) ** 2 - (np.maximum(a - 47, 0) / 13) ** 2) * smoothstep(12, -25, y)
    e = 7.0 * FP.eye_roll * np.exp(-((z - 1545) / 9.5) ** 2) * smoothstep(48, 62, a) * smoothstep(8, -14, y)               # 目の高さのこめかみは、眉と頬の間でくぼませる
    return np.stack([x * (1 + FP.chin_soft * k * w), y - FP.soft * c + e, z], -1)


# --------------------------------------------------------- あごの線
# 正面の輪郭だけ合わせても、その後ろが首まで平らに続いていると、斜めから見たときに下あごが箱のように見える。
# あご先から耳の下へ上がる線を決め、線の手前は頬の幅のまま、線の後ろは首の太さまで急に引っ込める。正面の輪郭は変わらない
JAW_Z = [1447, 1452, 1458, 1465, 1472, 1480, 1490, 1500, 1510, 1520, 1530]
JAW_Y = [-60, -52, -42, -31, -19, -7, 4, 13, 21, 26, 30]                                                # 線の前後の位置
JAW_HZ, JAW_HX = [1448, 1455, 1462, 1470, 1478, 1485, 1495, 1505, 1515, 1525], [10, 20, 30, 40.6, 46.8, 52.6, 58.3, 62.3, 65.8, 69.0]      # 線の所での半幅（正面の輪郭と同じ）
_JZ, _J = _smooth_table(JAW_Z, JAW_Y); _JS = np.gradient(_J)


def jaw_dist(y, z):
    """あごの線からの距離 (mm)。後ろと下が正"""
    s = np.interp(z, _JZ, _JS); return (y - np.interp(z, _JZ, _J)) / np.sqrt(1 + s * s)


def _neck_half(y, z):
    """首をあごの裏まで延ばした面の半幅。上へ行くほど、耳の後ろの丸みへつながる"""
    return np.interp(y, [-34, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60], [8, 21.9, 31.9, 37, 39.6, 40, 40, 38, 34, 28, 16]) + np.interp(z, [1470, 1485, 1495, 1510, 1525], [0, .5, 2.5, 9, 20])


def jawline(P):
    x, y, z = P[..., 0], P[..., 1], P[..., 2]; a = np.abs(x); d = jaw_dist(y, z)
    b = a + FP.jaw_edge * .85 * np.maximum(np.interp(z, JAW_HZ, JAW_HX) - a, 0) * smoothstep(-16, -3, d) * smoothstep(JAW_FOLD, -1, d) * smoothstep(JAW_LOW, JAW_LOW + 22, z) * smoothstep(1520, 1500, z)
    b = b - FP.jaw_edge * np.maximum(b - _neck_half(y, z), 0) * smoothstep(-1, JAW_FOLD, d) * smoothstep(1524, 1502, z) * smoothstep(1456, 1466, z) * smoothstep(70, 46, y)
    return np.stack([np.sign(x) * b, y, z], -1)


JAW_LOW, JAW_FOLD = 1470, 12.0                                       # 線の後ろで引っ込みきるまでの幅 (mm)


# --------------------------------------------------------- 顔の向きごとの輪郭
# 1 つの立体では、正面と斜めと横のすべてで一番よい輪郭にはならない。見る角度に比例するだけの、ごく小さな補正を足す（重みは web/src/rig.js の contour）。
# 正面では必ず 0。斜め 45 度でも 2 mm 台で、頭が 1 度回る間の動きの 1 割に満たないので、変形しているようには見えない
_VZ, _VC = _smooth_table([1400, 1443, 1449, 1456, 1464, 1473, 1482, 1491, 1500, 1601], [0, -4.0, -5.5, -6.2, -5.4, -3.6, -1.6, -.4, 0, 0])            # 遠い側の口の横からあご: 内へ寄せて、ほおからあご先までをなめらかな 1 本の線にする


# 遠い側の目のまわりを前へ出す量と、口を近い側へ寄せる量 (mm)
_EZ, _E = _smooth_table([1400, 1516, 1528, 1540, 1550, 1562, 1575, 1590, 1601], [0, 0, 2.2, 5.6, 6.6, 5.6, 3.0, .6, 0])
_MZ, _M = _smooth_table([1400, 1464, 1474, 1481, 1494, 1501, 1510, 1601], [0, 0, 1.2, 2.6, 2.6, 1.5, 0, 0])


def view_fields(P):
    """{名前: ずれ (mm)}。ViewL / ViewR はカメラが本人の左 / 右へ回った時、ViewSide は真横に近づいた時、ViewTilt は見下ろした時（見上げは負）。
    頭・目・眉・口のすべての部品に同じ式を掛けるので、部品どうしはずれない"""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]; a = np.abs(x); o = {}; front = smoothstep(18, -12, y)
    for k, s in (("ViewL", -1), ("ViewR", 1)):
        f = x * s                                                                                          # 遠い側を正とした左右の位置
        c = np.interp(z, _VZ, _VC) * smoothstep(-12, 14, f) * smoothstep(74, 56, a) * front
        # 奥の目がつぶれないよう、目だけを浮かせずに、まわりの肌ごと目じり側をカメラへ向ける（部分ビルボード）。目頭は鼻の側へ少し寄せる
        e = np.interp(z, _EZ, _E); out = e * smoothstep(20, 52, f) * smoothstep(82, 64, f) * front; inn = .40 * e * smoothstep(5, 18, f) * smoothstep(48, 24, f) * front
        m = np.interp(z, _MZ, _M) * smoothstep(36, 14, a) * front                                          # 口は近い側へ寄せる。面の丸みに沿って動かす
        o[k] = np.stack([s * (.72 * c - inn - m), -.69 * c - out - .55 * inn - m * f / 25, 0 * c], -1)
    chin = np.exp(-((z - 1452) / 9.5) ** 2) * np.exp(-(a / 17) ** 2) * smoothstep(-20, -45, y)
    o["ViewSide"] = np.stack([0 * a, -1.9 * chin, 0 * a], -1)
    jaw = np.exp(-((z - 1474) / 15) ** 2) * smoothstep(10, 34, a) * front
    o["ViewTilt"] = np.stack([np.sign(x) * 3.2 * jaw, 0 * a, 2.4 * np.exp(-((z - 1446) / 11) ** 2) * np.exp(-(a / 24) ** 2) * smoothstep(10, -30, y)], -1)
    return o


# 口まわりを水平に切ったときの、中央の丸みの半径 mm。小さいほど、顔の中央だけがとがって見える
_, _ARCH = _smooth_table([1400, 1450, 1456, 1464, 1474, 1484, 1500, 1512, 1601], [12, 12, 14, 18, 23, 25, 27, 30, 30])


class Skull:
    def __init__(self):
        pts = [(0, y, z + (FP.chin_z * float(smoothstep(1470, 1452, z)) if y < -30 else 0)) for y, z in MID]
        for x, y, z in map(_shape_side, SIDE):
            pts += [(x, y, z), (-x, y, z)]
        d = np.array(pts, float) - C
        r = np.linalg.norm(d, axis=1)
        self.rbf = RBFInterpolator(d / r[:, None], r, kernel="thin_plate_spline", smoothing=2e-4)
        # 頻繁に引くので経緯度表に焼いておく
        self.th = np.linspace(-180, 180, 361)
        self.ph = np.linspace(-90, 90, 361)
        T, P = np.meshgrid(self.th, self.ph)
        self.tab = self.rbf(self.dir(T, P).reshape(-1, 3)).reshape(T.shape)
        self.tab = (self.tab + self.tab[:, ::-1]) / 2
        self.coef = spline_filter(self.tab, order=3, mode="nearest")
        self.round_table()
        self.fit_table()

    @staticmethod
    def dir(th, ph):
        """方位 th（0=正面, +90=本人の左）と仰角 ph から単位ベクトル"""
        t, p = np.radians(th), np.radians(ph)
        return np.stack([np.sin(t) * np.cos(p), -np.cos(t) * np.cos(p), np.sin(p)], -1)

    @staticmethod
    def ang(d):
        d = unit(d)
        return np.degrees(np.arctan2(d[..., 0], -d[..., 1])), np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))

    def radius(self, th, ph):
        th = (np.asarray(th, float) + 180) % 360 - 180
        i = (np.asarray(ph, float) + 90) / 180 * 360
        return map_coordinates(self.coef, [i, th + 180], order=3, mode="nearest", prefilter=False)

    def base(self, th, ph):
        return C + self.dir(th, ph) * self.radius(th, ph)[..., None]

    def round_table(self):
        """顔の中央だけが高くならないよう、正中線の両わきを前へ出す量の表を作る。横顔の線と、正面の輪郭は変わらない。
        額は頭の幅に合う楕円、口まわりは歯並びの弧（半径 25 mm 前後）を目標にし、差をならして境目に段を残さない"""
        T, Q = np.meshgrid(np.linspace(0, 100, 401), np.linspace(-62, 85, 589)); B = self.base(T, Q); self.ra, self.rz = np.arange(0, 90.0), np.arange(1420, 1690.0)
        A, Z = np.meshgrid(self.ra, self.rz); y = griddata(B[..., [0, 2]].reshape(-1, 2), B[..., 1].ravel(), (A, Z)); y = np.where(np.isnan(y), 60.0, y)
        m = y[:, :1]; d = y - m; w = np.interp(self.rz, _Z, _HW1)[:, None]; b = 20 - m; u = np.clip(A / w, 0, 1)
        brow = b * (1 - np.sqrt(1 - u ** 2)); arch = A * A / (2 * np.interp(self.rz, _KZ, _ARCH)[:, None])
        up = smoothstep(1568, 1600, Z) * smoothstep(1668, 1640, Z) * smoothstep(1.0, .80, u); lo = smoothstep(1444, 1458, Z) * smoothstep(1530, 1506, Z) * smoothstep(1.0, .62, u)
        q = lambda g: np.clip(np.nan_to_num(g), 0, 9)
        # 後頭部も同じ。幅と奥行きに合う楕円まで、両わきを後ろへ出す
        T, Q = np.meshgrid(np.linspace(80, 180, 401), np.linspace(-45, 85, 509)); B = self.base(T, Q); y = griddata(B[..., [0, 2]].reshape(-1, 2), B[..., 1].ravel(), (A, Z)); y = np.where(np.isnan(y), 20.0, y); m2 = y[:, :1]; wb = np.array([np.interp(z, _Z, _HW1) for z in self.rz])[:, None]; ub = np.clip(A / wb, 0, 1)
        want = 20 + np.maximum(m2 - 20, 1) * np.clip(1 - ub ** 2.15, 0, 1) ** (1 / 2.15); fb = smoothstep(1505, 1530, Z) * smoothstep(1668, 1640, Z) * smoothstep(.98, .72, ub)
        self.rb = spline_filter(gaussian_filter(fb * q(want - y), (7, 5), mode="mirror"), order=3, mode="mirror")
        self.rc = spline_filter(gaussian_filter(up * q(d - brow), (9, 5), mode="mirror") + gaussian_filter(lo * q(d - arch), (5, 3), mode="mirror"), order=3, mode="mirror")

    def round_front(self, P):
        g = map_coordinates(self.rc, [np.clip(P[..., 2], 1420, 1689) - 1420, np.minimum(np.abs(P[..., 0]), 89)], order=3, mode="mirror", prefilter=False)
        b = map_coordinates(self.rb, [np.clip(P[..., 2], 1420, 1689) - 1420, np.minimum(np.abs(P[..., 0]), 89)], order=3, mode="mirror", prefilter=False)
        return P[..., 1] - FP.round_front * (smoothstep(12, -22, P[..., 1]) * g - smoothstep(24, 50, P[..., 1]) * b)

    def relief(self, P):
        """鼻・眼窩・唇など、前方向 (-Y) への起伏 (mm)"""
        x, z = P[..., 0], P[..., 2]
        a = np.abs(x)
        front = smoothstep(-10, -45, P[..., 1])
        # 鼻: 側面図の鼻筋と鼻先。底は急に戻る
        prof = curve([1504, 1506.5, 1509, 1511.5, 1514.5, 1518, 1524, 1531, 1538, 1546, 1554, 1562],
                     [0, 1.8, 7.2, 12.4, 15.6, 14.6, 10.6, 7.0, 4.0, 2.0, .8, 0])(z) * FP.nose_h
        wid = curve([1505, 1510, 1515, 1522, 1532, 1545], [5.2, 5.8, 5.2, 4.3, 4.0, 5.5])(z)
        nose = prof * np.exp(-(a / wid) ** 1.75)
        # 小鼻
        ala = 2.9 * FP.nose_ala * np.exp(-((a - 6.2) / 2.5) ** 2 - ((z - 1511.2) / 3.0) ** 2)
        # 眼窩: 目の外側の輪郭がわずかにくぼむ
        sock = -2.6 * np.exp(-((a - 42) / 19) ** 2 - ((z - 1548) / 11) ** 2)
        sock += -1.6 * np.exp(-((a - 17) / 7) ** 2 - ((z - 1546) / 11) ** 2)
        brow = (np.exp(-((x - 34) / 24) ** 2) + np.exp(-((x + 34) / 24) ** 2)) * np.exp(-((z - 1571) / 7) ** 2)          # 左右の山を足して、眉間に縦の折れ目を作らない
        cheek = 1.8 * FP.cheek * np.exp(-((a - 42) / 13) ** 2 - ((z - 1518) / 12) ** 2)
        # 唇
        x, z = x / FP.mouth_w, z - FP.mouth_z
        a = np.abs(x)
        lu = 1.15 * np.exp(-(a / 9.4) ** 2.4 - ((z - 1491.4) / 2.3) ** 2)
        ll = 1.6 * np.exp(-(a / 9.0) ** 2.4 - ((z - 1484.4) / 2.7) ** 2)
        phil = -.55 * np.exp(-(a / 2.4) ** 2 - ((z - 1498.5) / 3.6) ** 2)
        dent = -1.0 * np.exp(-(a / 8) ** 2 - ((z - 1477.5) / 2.8) ** 2)
        corner = -.8 * np.exp(-((a - 12) / 2.6) ** 2 - ((z - 1486.6) / 3.0) ** 2)
        return front * (nose + ala + sock + brow + cheek + lu + ll + phil + dent + corner)

    def fit_table(self):
        """目の開口部からの距離に応じて、顔の表面を眼球へ寄せる重みと目標の奥行き"""
        from scipy.ndimage import distance_transform_edt
        self.fx, self.fz = np.arange(0, 90, .5), np.arange(1505, 1595, .5)
        X, Z = np.meshgrid(self.fx, self.fz)
        up, lo = spline(EYE_UP, 120), spline(EYE_LO, 120)
        hi, lw = (np.interp(self.fx, c[:, 0], c[:, 1], left=0, right=0) for c in (up, lo))
        inside = (Z < hi) & (Z > lw)
        d, (iz, ix) = distance_transform_edt(~inside, return_indices=True)
        d = d * .5
        near = eye_ball(self.fx[ix], self.fz[iz]) - FP.lid
        # 開口部の外では、面の傾きを保ったまま延長する
        near = near + (np.tan(np.radians(FP.ball_yaw)) * .6 + _roll(self.fx[ix] - 37.0 - FP.eye_x, True)) * (X - self.fx[ix])
        w = np.exp(-(np.maximum(d - 1.0, 0) / FP.ball_fit) ** 2)
        self.fit_w, self.fit_y = gaussian_filter(w, 1.2), gaussian_filter(near, 1.6)

    def fit_eye(self, P):
        a, z = np.abs(P[..., 0]), P[..., 2]
        c = [(z - 1505) * 2, a * 2]
        w = map_coordinates(self.fit_w, c, order=1, mode="constant") * smoothstep(-8, -26, P[..., 1])
        return P[..., 1] + w * (map_coordinates(self.fit_y, c, order=1, mode="nearest") - P[..., 1])

    def surf(self, th, ph):
        P = self.base(th, ph)
        P = P.copy()
        P[..., 1] = self.round_front(P)
        P[..., 1] -= self.relief(P)
        P = jawline(soften(P))
        P[..., 1] = self.fit_eye(P)
        return P

    def solve_xz(self, xz, iters=36):
        """正面図の (x, z) に写る顔表面の (th, ph) を求める"""
        xz = np.asarray(xz, float)
        q = np.stack([xz[..., 0], np.full(xz.shape[:-1], -70.0), xz[..., 1]], -1)
        for _ in range(iters):
            th, ph = self.ang(q - C)
            P = self.surf(th, ph)
            q[..., 0] += .6 * (xz[..., 0] - P[..., 0])                # 目じりのように急に奥へ回る所でも、行き過ぎずに収まるようにする
            q[..., 2] += .6 * (xz[..., 1] - P[..., 2])
            q[..., 1] = P[..., 1]
        return self.ang(q - C)

    def on_face(self, xz, lift=0.0):
        """正面図の位置を顔表面に投影し、法線方向に lift mm 浮かせる"""
        xz = np.asarray(xz, float)
        th, ph = self.solve_xz(xz)
        P = self.surf(th, ph)
        e = .6
        a = self.surf(th + e, ph) - self.surf(th - e, ph)
        b = self.surf(th, ph + e) - self.surf(th, ph - e)
        n = unit(np.cross(a, b))
        n = np.where(((P - C) * n).sum(-1, keepdims=True) < 0, -n, n)
        return P + n * np.asarray(lift)[..., None] if np.ndim(lift) else P + n * lift


# --------------------------------------------------------- 表情ごとの輪郭
NEUTRAL = dict(blink_l=0, blink_r=0, wink_l=0, wink_r=0, joy=0, wide=0, squint=0, sad=0, angry=0, mouth=None, w=0, brow=None, bw=0)
PX = .125                                            # 表情シートの口の縮尺 (mm/px)


def _lip(z0, up, lo=None, jaw=0.0, k=1.0):
    """シートの px（中心からの距離, 高さ）を (x mm, z mm) に直す。z0 は up の中央の高さ"""
    f = lambda c: [(x * PX * k, z0 - (y - up[0][1]) * PX * k) for x, y in c]
    u = f(up)
    return (u, f(lo) if lo else [(x, z - .15 * (x < u[-1][0])) for x, z in u], jaw)


VISEMES = {  # 口形: 上唇・下唇の輪郭（12-mouth-expressions-9 からなぞった右半分）と顎の回転（度）。E・U・笑い声はシートに無いので、あかねの形を縮尺だけ直して使う
    "JawOpen": (None, None, 6.5),
    "Close": _lip(1487.9, [(0, 224.2), (9, 224.2), (24, 221.5), (46.5, 222.5), (71.5, 223.5), (98, 223)]),
    "Smile": _lip(1487.7, [(0, 225.5), (10.5, 224.5), (28, 221.2), (53, 220.2), (75.5, 219), (95.5, 215), (111, 209.2)]),
    "Frown": _lip(1488.4, [(0, 636.5), (9, 636), (29, 633.5), (46.5, 636), (71.5, 643.5), (92.7, 649.5)]),
    "Pout": _lip(1488.2, [(0, 636.2), (8, 635.2), (19, 633), (33, 634.5), (53, 641), (77.5, 647.2)]),
    "Grin": _lip(1489.6, [(0, 628.5), (20, 627), (40, 626), (65, 627.7), (85, 629), (103, 626.7)],
                 [(0, 657.7), (27.5, 654.5), (52.5, 648), (72.5, 641), (87.5, 634), (103, 626.7)], .8),
    "A": _lip(1491.6, [(0, 1026), (19, 1024), (35, 1027.5), (50, 1034), (65, 1043.5), (80.5, 1055)],
              [(0, 1103), (20, 1100.5), (40, 1094), (57.5, 1083), (70, 1069), (80.5, 1055)], 4.8, .95),
    "I": _lip(1490.8, [(0, 1037.5), (26.5, 1035), (49, 1037.5), (71.5, 1041), (91.5, 1044), (96, 1049)],
              [(0, 1097.5), (24, 1095), (49, 1089), (71.5, 1080), (86.5, 1065.5), (96, 1049)], 2.4, .86),
    "E": _lip(1490.6, [(0, 1010), (25, 1008), (52, 1014), (80, 1026), (104, 1038)],
              [(0, 1063), (40, 1061), (68, 1055), (90, 1047.5), (104, 1038)], 2.3, .92),
    "O": _lip(1490.6, [(0, 1038.5), (14, 1036.7), (25.5, 1041.7), (35.5, 1051), (48.5, 1067)],
              [(0, 1096), (15.5, 1094), (30.5, 1087), (40.5, 1077.5), (48.5, 1067)], 3.4, .92),
    "U": _lip(1489.5, [(0, 1034), (16, 1033.4), (28, 1036.5), (37, 1042.5), (44, 1048)],
              [(0, 1061), (18, 1059.8), (30, 1056), (38, 1052), (44, 1048)], 1.4, .83),
    "Laugh": _lip(1489.9, [(0, 1010), (30, 1008), (68, 1010), (97, 1010), (117, 1005)],
                  [(0, 1090), (42, 1086), (74, 1067), (98, 1038), (117, 1005)], 4.8, .92),
}
JAW_PIVOT = np.array([12.0, 1492.0])                 # 顎関節の (前後 y, 高さ z)。耳のすぐ前


def jaw_move(P, deg, w=1.0):
    """顎関節まわりに下顎を deg 度開いたときの移動量 (mm)。w は頂点ごとの追従率"""
    a = np.radians(deg)
    y, z = P[..., 1] - JAW_PIVOT[0], P[..., 2] - JAW_PIVOT[1]
    d = np.zeros(np.shape(P))
    d[..., 1] = y * np.cos(a) - z * np.sin(a) - y
    d[..., 2] = y * np.sin(a) + z * np.cos(a) - z
    return d * np.asarray(w)[..., None]


# 目の表情: TRACE の輪郭を正面図の mm に直したもの。閉じ目は上下が同じ線
EYE_SHAPES = {k: (_px(k, u), _px(k, u) if lo is None else _px(k, lo), _px(k, c)) for k, (u, lo, c) in TRACE.items() if k != "normal"}
CLOSED = ("shut", "joy", "wink")


def eye_weights(e, side):
    """表情 e のうち、side の目（+1 = 本人の左）に掛かる形と強さ"""
    tg = "l" if side > 0 else "r"
    d = dict(shut=e["blink_" + tg], wink=e["wink_" + tg], joy=e["joy"], wide=e["wide"], half=e["squint"], sad=e["sad"], angry=e["angry"])
    return {k: v for k, v in d.items() if v}


def lid_curves(sh=None):
    """形の重み sh から、上まぶた・下まぶた・二重の線を求める"""
    n = 60
    U, L, C = spline(EYE_UP, n), spline(EYE_LO, n), spline(CREASE, n)
    T = lambda c: spline(c, n)
    nu, nl, nc = T(_UP), T(_LO), T(_CREASE)
    for k, w in (sh or {}).items():
        up, lo, cr = EYE_SHAPES[k]
        C = C + w * (T(cr) - nc)
        if k in CLOSED:
            c = spline(_eye(up), n)
            U, L = lerp(U, c + [0, .10], w), lerp(L, c - [0, .10], w)
        else:
            U, L = U + w * (T(up) - nu), L + w * (T(lo) - nl)
    return U, L, C


def mouth_curves(shape=None, w=0):
    up, lo, jaw = np.array(MOUTH_UP, float), np.array(MOUTH_LO, float), 0
    if shape:
        u2, l2, j2 = VISEMES[shape]
        jaw = j2 * w
        if u2 is not None:
            r = lambda c: resample(c, 11)                                        # なぞった点の数がまちまちなので、そろえてから混ぜる
            up, lo = lerp(r(up), r(u2), w), lerp(r(lo), r(l2), w)
    def full(c):
        return spline(np.vstack([c[::-1] * [-1, 1], c[1:]]), 81)
    return full(MOUTH_ADJ(up)), full(MOUTH_ADJ(lo)), jaw


# --------------------------------------------------------- 頭部グリッド
class Face:
    NH = 68                      # 片側の列数
    EC, EW, EH = None, 14, 6     # 目の穴（列数 × 行数）
    MW, MH = 12, 4
    NECK_T = [.7, 1.1, 1.5, 1.85, 2.2, 2.6, 3.0, 3.4, 3.9, 4.4, 4.9, 5.4, 5.9, 6.4, 6.9, 7.4, 7.9, 8.4, 9.4, 10.4, 11.4, 12.4]      # 首の輪の並び。粗いと、横から見た首の線に角が出る

    def __init__(self):
        self.sk = Skull()
        self.grid()

    def grid(self):
        # 列: 正面を細かく、後頭部を粗く
        f = curve([0, 26, 34, 56, 68], [0, 47, 63, 106, 180])(np.arange(self.NH + 1))      # 耳の下は、あごの線が角ばらないよう細かく
        self.nc = 2 * self.NH
        self.th0 = np.concatenate([-f[::-1][:-1], [0.0], f[1:-1]])      # -180 .. <180
        self.jm = self.NH                                                    # th=0 の列
        # 行: 正面列での仰角
        ph = np.concatenate([np.linspace(88, 32, 14), np.linspace(29.6, 8, 10)[0:], np.linspace(6.2, -53, 37), [-56.5, -60.5, -64.5]])
        self.ring = self.ring_curve(self.th0)
        th_r, ph_r = Skull.ang(self.ring - C)
        g = (88 - ph) / (88 + 68)
        g = g / g[-1]
        end = ph_r
        self.nhd = len(ph)
        PH = 88 - (88 - end)[None, :] * g[:, None]
        TH = np.tile(self.th0, (self.nhd, 1))
        # 首の付け根では円環の方位へ寄せる
        k = smoothstep(.86, 1, g)[:, None]
        d = (th_r - self.th0 + 180) % 360 - 180
        TH = TH + d[None] * k
        self.TH0, self.PH0 = TH, PH
        # 目と口の穴
        self.holes = {}
        mid = self.jm
        def row_at(z):
            P = self.sk.surf(TH[:, mid + 12], PH[:, mid + 12])
            return int(np.argmin(np.abs(P[:, 2] - z)))
        def col_at(x):
            r = row_at(1544)
            P = self.sk.surf(TH[r], PH[r])
            j = np.arange(mid, mid + 45)
            return int(j[np.argmin(np.abs(P[j, 0] - x))])
        r0 = row_at(1544.6) - self.EH // 2
        c0 = col_at(38.0) - self.EW // 2
        # 目は絵を貼るので穴を開けない（eyes.py）。眼球に沿う丸みは Skull.fit_eye が作る
        P = self.sk.surf(TH[:, mid], PH[:, mid])
        rm = int(np.argmin(np.abs(P[:, 2] - 1488.6))) - self.MH // 2
        self.holes["mouth"] = (rm, mid - self.MW // 2, self.MH, self.MW)
        fixed = np.zeros((self.nhd, self.nc), bool)
        fixed[:3] = True
        fixed[-4:] = True
        mask = np.ones((self.nhd - 1, self.nc), bool)
        inner = np.zeros_like(fixed)
        for r, c, h, w in self.holes.values():
            fixed[r:r + h + 1, c:c + w + 1] = True
            mask[r:r + h, c:c + w] = False
            inner[r + 1:r + h, c + 1:c + w] = True
        # 口角の外どなりの列。口角を中心に扇形へ並べ、閉じた口でも面が折り返らないようにする
        r, c, h, w = self.holes["mouth"]
        k = np.arange(h + 1)
        self.fan = [(sg, r + k, np.full(h + 1, cc), (k / h * 2 - 1) * np.radians(dg), R) for sg, cc, dg, R in ((-1, c - 1, 30, 1.2), (1, c + w + 1, 30, 1.2))]
        for _, i, j, _, _ in self.fan:
            fixed[i, j] = True
        self.fixed, self.mask, self.inner = fixed, mask, inner
        self.H = Harmonic(self.nhd, self.nc, True, fixed, screen=.012)
        self.peri = {k: self.perimeter(*v) for k, v in self.holes.items()}
        self.jw = self.jaw_weight()

    def ring_curve(self, th):
        n = np.array(NECK_RING, float)
        full = np.vstack([n, (n[1:-1] * [-1, 1, 1])[::-1]])
        a = np.degrees(np.arctan2(full[:, 0], -(full[:, 1] - 34)))
        P = spline(full, 720, closed=True)
        ang = np.degrees(np.arctan2(P[:, 0], -(P[:, 1] - 34)))
        o = np.argsort(ang)
        ang, P = ang[o], P[o]
        ang = np.concatenate([ang - 360, ang, ang + 360]); P = np.vstack([P, P, P])
        return np.stack([np.interp(th, ang, P[:, k]) for k in range(3)], 1)

    @staticmethod
    def perimeter(r, c, h, w):
        """穴の縁の頂点を (行, 列, 上下, 0..1) の順に返す。左の中央から始まる"""
        up = [(r + i, c) for i in range(h // 2, 0, -1)] + [(r, c + j) for j in range(w)] + [(r + i, c + w) for i in range(0, h // 2 + 1)]
        lo = [(r + i, c) for i in range(h // 2, h)] + [(r + h, c + j) for j in range(w)] + [(r + i, c + w) for i in range(h, h // 2 - 1, -1)]
        return np.array(up), np.array(lo)

    def solve(self, e):
        """表情パラメータ e から、頭部グリッドの (th, ph) と顎の下がりを求める"""
        D = np.zeros((self.nhd, self.nc, 2))
        curves = {}
        for side, name in ((1, "eye_l"), (-1, "eye_r")):
            U, L, C_ = lid_curves(eye_weights(e, side))
            curves["crease" + name[3:]] = C_
            curves[name] = (U * [side, 1], L * [side, 1])
        mu, ml, jaw = mouth_curves(e["mouth"], e["w"])
        curves["mouth"] = (mu, ml)
        raw = e["mouth"] == "JawOpen"
        for name, (up, lo) in self.peri.items():
            for idx, cv in ((up, curves[name][0]), (lo, curves[name][1])):
                pts = resample(cv, len(idx))
                if name == "mouth" and jaw and not raw:                              # 顎の回転は最後に加えるので、その分を引いておく
                    pts = self.unjaw(pts, jaw, self.jw[idx[:, 0], idx[:, 1]])
                if name == "eye_r":
                    pts = pts[::-1]
                th, ph = self.sk.solve_xz(pts)
                D[idx[:, 0], idx[:, 1], 0] = th - self.TH0[idx[:, 0], idx[:, 1]]
                D[idx[:, 0], idx[:, 1], 1] = ph - self.PH0[idx[:, 0], idx[:, 1]]
        mu, ml = curves["mouth"]
        o = np.argsort(np.abs(ml[:, 0])); c1 = np.abs(ml[o[-1]]) if ml[o[-1], 0] < 0 else ml[o[-1]]
        near = [np.interp(abs(c1[0]) - 2.0, np.sort(np.abs(q[q[:, 0] > 0, 0])), q[q[:, 0] > 0, 1][np.argsort(np.abs(q[q[:, 0] > 0, 0]))]) for q in (mu, ml)]
        if jaw and not raw:
            c1 = self.unjaw(c1[None], jaw, np.array([.5]))[0]
        base = np.clip(np.arctan2(c1[1] - np.mean(near), 2.0), -.7, .7)                     # 唇の線をそのまま外へ延ばした向き
        for sg, i, j, a, R in self.fan:
            xz = np.stack([sg * (abs(c1[0]) + R * np.cos(a - base)), c1[1] - R * np.sin(a - base)], 1)
            th, ph = self.sk.solve_xz(xz)
            D[i, j, 0] = th - self.TH0[i, j]; D[i, j, 1] = ph - self.PH0[i, j]
        D = self.H.solve(D)
        return self.TH0 + D[..., 0], self.PH0 + D[..., 1], jaw, curves

    @staticmethod
    def unjaw(q, jaw, w):
        """顎が動いた後に q（正面図）へ来る、動く前の位置"""
        p = q.copy()
        for _ in range(4):
            P = np.stack([p[:, 0], np.full(len(p), -82.0), p[:, 1]], 1)
            p[:, 1] = q[:, 1] - jaw_move(P, jaw, w)[:, 2]
        return p

    def jaw_weight(self):
        """頂点ごとの顎への追従率。下唇は 1、上唇は 0、口角は 1/2 から頬へなだらかにつなぐ"""
        up, lo = self.peri["mouth"]
        n = np.zeros((self.nhd, self.nc, 1))
        for idx, a in ((up, 0.0), (lo, 1.0)):
            t = np.abs(np.linspace(-1, 1, len(idx)))
            n[idx[:, 0], idx[:, 1], 0] = .5 + (a - .5) * np.sqrt(1 - t ** 2)          # 楕円状に開く（角ばらない）
        for _, i, j, a, _ in self.fan:
            n[i, j, 0] = .5 + .32 * a / np.abs(a).max()
        near = self.H.solve(n)[..., 0]
        P = self.sk.surf(self.TH0, self.PH0)
        x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
        far = smoothstep(10, -13, z - (1487 + (y + 80) * .16)) * smoothstep(16, -36, y) * smoothstep(-2, -58, y - .9 * x)
        d = np.hypot(x / 15, (z - 1487.5) / 8)
        w = lerp(near, far, smoothstep(.9, 2.1, d))
        w[-4:] = 0
        return w

    def expression_offset(self, P, e, jaw):
        """口と頬の追加変形 (mm)"""
        o = np.zeros_like(P)
        a = np.abs(P[..., 0])
        if jaw:
            o += jaw_move(P, jaw, self.jw)
            # 開くほど頬が縦に伸びて、少しこける
            c = np.exp(-((a - 43) / 13) ** 2 - ((P[..., 2] - 1494) / 17) ** 2) * smoothstep(5, -20, P[..., 1])
            o[..., 0] -= np.sign(P[..., 0]) * .20 * jaw * c
        if e["mouth"] in ("Smile", "Laugh"):
            c = np.exp(-((a - 34) / 14) ** 2 - ((P[..., 2] - 1512) / 13) ** 2) * smoothstep(-20, -45, P[..., 1])
            o[..., 1] -= 1.6 * c * e["w"]; o[..., 2] += 1.8 * c * e["w"]
        if e["mouth"] in ("U", "O"):
            c = np.exp(-(a / 10) ** 2 - ((P[..., 2] - 1485) / 9) ** 2) * smoothstep(-20, -45, P[..., 1])
            o[..., 1] -= (2.6 if e["mouth"] == "U" else 1.6) * c * e["w"]
        return o

    def head_points(self, e):
        th, ph, jaw, cv = self.solve(e)
        P = self.sk.surf(th, ph)
        # 閉じたまぶたは眼球に沿ってふくらむ
        bul = np.zeros(P.shape[:2])
        for s in (1, -1):
            sh = eye_weights(e, s)
            k = max(sh.get("shut", 0), sh.get("joy", 0), sh.get("wink", 0))
            if k:
                bul += .35 * k * np.exp(-((P[..., 0] * s - 38) / 15) ** 2 - ((P[..., 2] - 1545) / 8) ** 2) * (P[..., 1] < -10)
        P[..., 1] -= bul
        P = P + self.expression_offset(P, e, jaw)
        return P, cv, jaw

    # ----------------------------------------------------- 首から襟元
    def neck_points(self, last, prev):
        """頭部の最後の輪から、襟の内側に隠れる位置まで"""
        th = np.radians(self.th0)
        out = []
        zc = np.array([1440, 1425, 1410, 1396, 1384, 1373, 1362, 1350, 1335, 1318])
        # 首の断面（正面図の幅 43mm、側面図の前後 43mm、下で肩へ広がる）
        hw = curve([1318, 1340, 1356, 1370, 1384, 1398, 1415, 1440], [128, 112, 87, 60, 46.5, 41.5, 40, 40], "pchip")
        yf = curve([1318, 1340, 1356, 1370, 1384, 1398, 1415, 1440], [-54, -42, -31, -21, -13, -8.5, -10.5, -17])
        yb = curve([1318, 1340, 1356, 1370, 1384, 1398, 1415, 1440], [92, 90, 86, 80, 73, 67, 63, 64])
        rings = []
        for z in zc:
            w, f, b = float(hw(z)), float(yf(z)), float(yb(z))
            cy = (f + b) / 2 + 2
            dy = np.where(np.cos(th) > 0, cy - f, b - cy)
            nexp = 2.0 + .35 * smoothstep(1384, 1340, z)
            s, c = np.sin(th), np.cos(th)
            q = (np.abs(s) ** nexp + np.abs(c) ** nexp) ** (-1 / nexp)
            x, y = w * s * q, cy - dy * c * q
            zz = z + 0 * x
            # 肩側は低く、僧帽筋の線をつくる
            tilt = smoothstep(1390, 1340, z)
            zz = zz + tilt * (np.abs(s) ** 1.5 * -4 + 6 * (c < 0) * np.abs(c))
            rings.append(np.stack([x, y, zz], 1))
        R = np.array(rings)
        # 顎下の輪 → 首の最初の輪をなめらかに接続
        A = np.concatenate([prev[None], last[None], R], 0)
        t = np.array([-1, 0, 2.2] + [3.4 + k for k in range(len(R) - 1)], float)
        cs = CubicSpline(t, A, axis=0)
        ts = np.array(self.NECK_T)
        N = cs(ts)
        # 鎖骨
        a, z, y = np.abs(N[..., 0]), N[..., 2], N[..., 1]
        clav = 3.2 * np.exp(-((z - (1353 + .06 * a)) / 4.2) ** 2) * smoothstep(8, 20, a) * smoothstep(105, 70, a) * smoothstep(10, -10, y)
        pit = -3.4 * np.exp(-(a / 8) ** 2 - ((z - 1357) / 7) ** 2) * smoothstep(10, -5, y)
        stern = 1.8 * np.exp(-((a - (12 + (z - 1360) * .42)) / 5) ** 2) * smoothstep(1360, 1372, z) * smoothstep(1445, 1420, z) * smoothstep(5, -8, y)
        N[..., 1] -= clav + pit + stern
        return N
        # （元の服に合わせる処理。睡蓮では襟の内側で首を終えるので使わない）
        from .body import shirt_sdf
        from .sdf import grad
        ang = np.radians(self.th0)
        line = np.where(np.cos(ang) > 0, 1394 - 29 * np.abs(np.cos(ang)) ** 1.25, 1394 + 4 * np.abs(np.cos(ang)))
        S = N.reshape(-1, 3); zl = np.tile(line, len(N))
        for _ in range(8):
            d = shirt_sdf(S) + 6
            m = smoothstep(2, -8, S[:, 2] - zl) * np.maximum(d, 0)
            S = S - grad(shirt_sdf, S) * m[:, None] * .8
        return S.reshape(N.shape)

    # ----------------------------------------------------- UV
    @staticmethod
    def uv_of(th, ph):
        """顔の正面に解像度を集中させた展開"""
        a = np.abs(th) / 180
        g = curve([0, 75 / 180, 1], [0, .80, 1], "pchip")(a)
        u = .5 + np.sign(th) * g * .5
        v = curve([-90, -70, 45, 90], [.20, .24, .90, 1.0])(ph)
        return u, v
