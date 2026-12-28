"""軍服。マスター絵（正面）と全身図（真横・真後ろ）で測った断面から部品ごとに立体を起こし、絵をその向きから貼る。

p で始まる引数はマスター絵の画素（1024x1536）。世界座標は mm、x は本人の左が正、前が -y、床が 0。
"""
import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation
from .core import *
from .place import PX, CX, SOLE

W_ = lambda px, py: (( np.asarray(px, float) - CX) * PX, (SOLE - np.asarray(py, float)) * PX)
AT = 4096
# 布の絵の中の置き場所: 名前 → (左上, 倍率, 切り出し元)
F0 = dict(o=(0, 0), s=3, box=(200, 222, 812, 830)); F1 = dict(o=(0, 1830), s=2.6, box=(262, 780, 738, 1525)); LN = dict(o=(2700, 2700), s=1.6, box=(262, 780, 738, 1110))
BK = dict(o=(1850, 0), s=4, cx=161.2, sole=562.5, box=(20, 60, 300, 566)); SR_ = dict(o=(2990, 0), s=4, cx=152.4, sole=561.5, box=(70, 60, 240, 566)); SL_ = dict(o=(1850, 2050), s=4, cx=162.5, sole=562.5, box=(70, 60, 260, 566))
SW = dict(coat=(2700, 2100), gold=(3000, 2100), cream=(3300, 2100), boot=(3600, 2100), pants=(2700, 2400), cape=(3000, 2400), dark=(3300, 2400))          # 無地（1 辺 260 画素）
K8 = 3.18; YS = -14.0                                     # 体全体を首の位置へ合わせる前後のずれ (mm)


def uvF(P):
    px, py = P[:, 0] / PX + CX, SOLE - P[:, 2] / PX; g = F0 if np.mean(py) < 800 else F1
    b = g["box"]; return np.stack([(g["o"][0] + (np.clip(px, b[0] + 1, b[2] - 1) - b[0]) * g["s"]) / AT, 1 - (g["o"][1] + (np.clip(py, b[1] + 1, b[3] - 1) - b[1]) * g["s"]) / AT], 1)


def uvLN(P):
    px, py = P[:, 0] / PX + CX, SOLE - P[:, 2] / PX; g = LN; b = g["box"]
    return np.stack([(g["o"][0] + (np.clip(px, b[0] + 1, b[2] - 1) - b[0]) * g["s"]) / AT, 1 - (g["o"][1] + (np.clip(py, b[1] + 1, b[3] - 1) - b[1]) * g["s"]) / AT], 1)


def uv8(g, u, z):
    b = g["box"]; x = np.clip(g["cx"] + u / K8, b[0] + 1, b[2] - 1); y = np.clip(g["sole"] - z / K8, b[1] + 1, b[3] - 1)
    return np.stack([(g["o"][0] + (x - b[0]) * g["s"]) / AT, 1 - (g["o"][1] + (y - b[1]) * g["s"]) / AT], 1)


uvB = lambda P: uv8(BK, -P[:, 0], P[:, 2]); uvR = lambda P: uv8(SR_, -P[:, 1], P[:, 2]); uvL = lambda P: uv8(SL_, P[:, 1], P[:, 2])


def uvS(name, P):
    """無地。場所によって少しずらし、布の濃淡だけ拾う"""
    x, y = SW[name]; a = np.arctan2(P[:, 0], P[:, 1]); return np.stack([(x + 130 + 100 * np.sin(a * 1.5 + P[:, 2] * .004)) / AT, 1 - (y + 130 + 110 * np.sin(P[:, 2] * .009)) / AT], 1)


class Part(Mesh):
    def put(self, V, F, uv, rgb=(1, 1, 1), line=1.0, tag=None, mat=0):
        rgb = np.asarray(rgb, float); c = np.zeros((len(V), 4)); c[:, :3] = rgb; c[:, 3] = line; self.add((np.asarray(V, float) + [0, YS, 0]) * MM, F, uv=uv, color=c, mat=mat); self.vt = getattr(self, "vt", []) + [(tag, len(V))]                        # 骨の割り当て用に、部品の名前を頂点の数だけ控える


def faces_uv(V, F, pick, alt={}):
    """面ごとに貼る絵を選ぶ。pick(中心, 法線) → 絵の名前の配列"""
    V = np.asarray(V, float); cen = np.array([V[list(f)].mean(0) for f in F]); n = np.array([np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]) + (np.cross(V[f[2]] - V[f[0]], V[f[3]] - V[f[0]]) if len(f) > 3 else 0) for f in F]); n = unit(n + 1e-12); k = pick(cen, n)
    T = dict(F=uvF, L=uvL, R=uvR, B=uvB, N=uvLN); tab = {q: (T[q](alt.get(q, V)) if q in T else uvS(q, V)) for q in set(k)}
    return [[tuple(tab[q][i]) for i in f] for f, q in zip(F, k)]


TILES = []; SLOT = dict(torso=(4, 4), armL=(1712, 4), armR=(2480, 4), bootL=(3248, 4), skirt=(4, 1012), bootR=(3012, 1012), cape=(4, 2320), legL=(1572, 2320), legR=(2200, 2320))      # body.png の中の置き場所


def baked(out, G, wrap, size, weight, tag, alt={}, flip=None, cap0=False, cap1=False, **k):
    """格子の面に、何方向かの絵をなめらかに混ぜて焼いた専用の絵（body.png）を割り当てる。weight(中心, 法線) → {絵の名前: 重み}"""
    m, n = G.shape[:2]; w, h = size
    x, y = SLOT[tag]; P = G.reshape(-1, 3)
    if wrap: V, F = loft(G)
    else:
        V, F = P, grid_faces(m, n); N = vertex_normals(V, F)
        if (N * flip).sum() < 0: F = [f[::-1] for f in F]
    N = vertex_normals(V, F); T = dict(F=uvF, L=uvL, R=uvR, B=uvB); W = weight(V, N); nn = n + 1 if wrap else n; ix = np.arange(m * n).reshape(m, n); ix = np.concatenate([ix, ix[:, :1]], 1) if wrap else ix
    TILES.append((x, y, w, h, [(T[q](alt.get(q, V)) if q in T else uvS(q, V))[ix] for q in W], [np.broadcast_to(W[q], (len(V),))[ix] for q in W])); c, r = np.meshgrid(np.arange(nn), np.arange(m)); U = np.stack([(x + c / (nn - 1) * w) / AT, 1 - (y + r / (m - 1) * h) / AT], -1); uv = []
    for f in F:
        j = [i % n for i in f]; hi = wrap and max(j) == n - 1 and min(j) == 0; uv.append([tuple(U[i // n, n if hi and i % n == 0 else i % n]) for i in f])
    if cap0: F = F + [tuple(range(n))[::-1]]; uv.append([tuple(U[0, 0])] * n)
    if cap1: F = F + [tuple(range((m - 1) * n, m * n))]; uv.append([tuple(U[-1, 0])] * n)
    out.put(V, F, uv, tag=tag, mat=1, **k); return V, F, N


def mix(F=0, L=0, R=0, B=0, **s):
    """重みの残りを無地に回す"""
    d = {k: np.clip(v, 0, 1) for k, v in dict(F=F, L=L, R=R, B=B).items() if np.ndim(v)}; tot = sum(d.values()); d = {k: v / np.maximum(tot, 1) for k, v in d.items()}; d[list(s)[0]] = 1 - np.minimum(tot, 1); return d


def rings(levels, n=64, ex=2.4):
    """断面の輪を積む。level = (px 左, px 右, py, 前 y, 後 y[, 前の角ばり])"""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); out = []
    for l in levels:
        x0, z = W_(l[0], l[2]); x1, _ = W_(l[1], l[2]); e = l[5] if len(l) > 5 else ex; c, s = np.cos(t), np.sin(t); q = 2 / e
        out.append(np.stack([(x0 + x1) / 2 + (x1 - x0) / 2 * np.sign(s) * np.abs(s) ** q, (l[3] + l[4]) / 2 - (l[4] - l[3]) / 2 * np.sign(c) * np.abs(c) ** q, np.full(n, float(z))], 1))
    return np.array(out)


def smooth_levels(levels, m):
    L = np.array([tuple(l) + ((2.4,) if len(l) < 6 else ()) for l in levels], float); from scipy.interpolate import PchipInterpolator
    y = np.linspace(L[0, 2], L[-1, 2], m); return [tuple(PchipInterpolator(L[:, 2], L[:, i])(v) if i != 2 else v for i in range(6)) for v in y]


def loft(R, cap0=False, cap1=False):
    m, n = R.shape[:2]; V = R.reshape(-1, 3); F = grid_faces(m, n, wrap=True)
    if cap0: F = F + [tuple(range(n))]
    if cap1: F = F + [tuple(range((m - 1) * n, m * n))[::-1]]
    if (vertex_normals(V, F) * (V - np.repeat(R.mean(1), n, 0))).sum() < 0: F = [f[::-1] for f in F]
    return V, F


TORSO = smooth_levels([(478, 556, 236, -30, 66), (452, 580, 250, -46, 76), (415, 616, 264, -62, 82), (390, 642, 282, -78, 86), (382, 650, 310, -96, 90), (383, 649, 350, -116, 92), (390, 641, 390, -127, 91), (403, 628, 430, -125, 86), (413, 616, 460, -115, 79),
                       (426, 600, 490, -105, 71), (428, 597, 510, -102, 69), (416, 607, 540, -103, 76), (399, 621, 575, -106, 88), (390, 632, 620, -106, 96)], 40)


def front(px, py, lift=0.0):
    """胴の前面の奥行き。絵の点を胴へ載せる"""
    px, py = np.asarray(px, float), np.asarray(py, float); L = np.array(TORSO); g = lambda i: np.interp(py, L[:, 2], L[:, i]); a, b, f, k = g(0), g(1), g(3), g(4); u = np.clip(np.abs((px - (a + b) / 2) / ((b - a) / 2)), 0, .985)
    y = (f + k) / 2 - (k - f) / 2 * (1 - u ** 2.4) ** (1 / 2.4); x, z = W_(px, py); return np.stack([x, y - lift, z], -1)


def patch(out, poly, lift=4.0, step=7.0, uv=None, place=front, thick=4.0, tag=None, n=None, puff=0.0):
    """絵の輪郭（画素）を切り抜いた薄い板を、胴の上に載せる"""
    from mathutils.geometry import delaunay_2d_cdt
    from skimage.measure import points_in_poly
    P = np.array(poly, float); seg = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        k = max(1, int(np.linalg.norm(b - a) / step)); seg += [lerp(a, b, i / k) for i in range(k)]
    B = np.array(seg); lo, hi = B.min(0), B.max(0); G = np.stack(np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)), -1).reshape(-1, 2); G = G[points_in_poly(G, B)]
    if len(G): G = G[np.min(np.linalg.norm(G[:, None] - B[None], axis=-1), 1) > step * .55]
    Q = np.vstack([B, G]); nb = len(B); vs, _, F, ov, *_ = delaunay_2d_cdt([tuple(q) for q in Q], [], [list(range(nb))], 1, 1e-6); vs = np.array([tuple(v) for v in vs]); e = np.min(np.linalg.norm(vs[:, None] - B[None], axis=-1), 1); V = place(vs[:, 0], vs[:, 1], lift + puff * smoothstep(0, 16, e)); F = [tuple(f) for f in F]
    if np.mean([np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])[1] for f in F]) > 0: F = [f[::-1] for f in F]
    m = len(V); idx = [int(np.argmin(np.linalg.norm(vs - b, axis=1))) for b in B]; V = np.vstack([V, V[idx] + [0, thick, 0]]); area = np.sum(B[:, 0] * np.roll(B[:, 1], -1) - B[:, 1] * np.roll(B[:, 0], -1)); W = [(idx[i], idx[(i + 1) % nb], m + (i + 1) % nb, m + i) for i in range(nb)]
    F += W if area < 0 else [w[::-1] for w in W]; U = (uv or uvF)(V); out.put(V, F, U, tag=tag)


def tube(P, r, n=8, flat=1.0, N=None, close=False):
    P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),)); T, S, Nn = frames(P, np.tile([0, -1.0, 0], (len(P), 1)) if N is None else N); a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = P[:, None] + (S[:, None] * np.cos(a)[None, :, None] + Nn[:, None] * np.sin(a)[None, :, None] * flat) * r[:, None, None]; return loft(R, True, True)


GOLD, GOLD_D, GOLD_L = srgb("#d6b284"), srgb("#9f7a50"), srgb("#f0dab0")


def rope(out, P, r=3.4, pitch=15, tag=None, N=None):
    """2 本をよった紐"""
    P = np.asarray(P, float); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); P = resample(P, max(8, int(L / 2.6))); T, S, Nn = frames(P, np.tile([0, -1.0, 0] if N is None else np.asarray(N, float)[0], (len(P), 1))); a = np.linspace(0, L / pitch * 2 * np.pi, len(P))[:, None]
    for k in (0, np.pi):
        V, F = tube(P + (S * np.cos(a + k) + Nn * np.sin(a + k)) * r * .62, r * .78, 6); out.put(V, F, None, rgb=np.repeat(GOLD * (1 if k else .90) + 0, 1, 0), line=.5, tag=tag)


def tassel(out, p, L=44, r=8, tag=None):
    p = np.asarray(p, float); prof = np.array([(0, .30), (.05, .62), (.13, .72), (.20, .40), (.24, .40), (.30, .72), (.62, .92), (1, 1.12)]); R = []
    for q, w in prof:
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False); rr = r * w * (1 + (.12 * np.cos(a * 8) if q > .25 else 0)); R.append(p + np.stack([np.cos(a) * rr, np.sin(a) * rr, np.full(16, -L * q)], 1))
    V, F = loft(np.array(R), True, True); c = np.repeat(np.where((prof[:, 0] > .15) & (prof[:, 0] < .28), .72, 1.0), 16)[:, None] * GOLD * np.tile(np.where(np.arange(16) % 2, .88, 1.03), len(prof))[:, None]; out.put(V, F, None, rgb=np.clip(c, 0, 1), line=.7, tag=tag)


def star(out, gem, c, R, n=8, ratio=.42, long=None, depth=6, tag=None, g=7.5):
    """八方へとがった星と、中央の石"""
    c = np.asarray(c, float); a = np.arange(n * 2) * np.pi / n; l = np.where(np.arange(n * 2) % 2, ratio * R * .62, R); l = np.where(np.arange(n * 2) % 4 == 2, l * .72, l)
    if long: l[n] = long                                                                             # 下の一本
    P = np.stack([np.sin(a) * l, np.zeros(2 * n), np.cos(a) * l], 1); V = np.vstack([c + P, c + [0, -depth, 0], c + P * .98 + [0, 3, 0]]); F = [(i, (i + 1) % (2 * n), 2 * n) for i in range(2 * n)] + [(i, 2 * n + 1 + i, 2 * n + 1 + (i + 1) % (2 * n), (i + 1) % (2 * n)) for i in range(2 * n)]
    if np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][2]] - V[F[0][0]])[1] > 0: F = [f[::-1] for f in F]
    rgb = np.vstack([np.tile(GOLD, (2 * n, 1)) * np.where(np.arange(2 * n) % 2, .82, 1.05)[:, None], GOLD_L[None], np.tile(GOLD_D, (2 * n, 1))]); fs = [(V[list(f)], f) for f in F]; Vs = np.vstack([v for v, _ in fs]); C_ = np.vstack([rgb[list(f)] for f in F]); k = 0; Fs = []
    for v, f in fs: Fs.append(tuple(range(k, k + len(f)))); k += len(f)                                 # 面ごとに角を立てる
    out.put(Vs, Fs, None, rgb=np.clip(C_, 0, 1), line=.6, tag=tag); dome(out, c + [0, -depth * .55, 0], g * 1.28, 3.0, GOLD_D, tag); dome(gem, c + [0, -depth * .75, 0], g, 4.6, srgb("#3c3a64"), tag, hi=True)


def dome(out, c, r, h, col, tag=None, hi=False, m=7, n=20):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); q = np.linspace(0, 1, m); R = np.array([c + np.stack([np.cos(a) * r * np.cos(v * np.pi / 2 * .985), np.full(n, -h * np.sin(v * np.pi / 2)), np.sin(a) * r * np.cos(v * np.pi / 2 * .985)], 1) for v in q]); V, F = loft(R, False, True)
    if (vertex_normals(V, F)[-n:, 1]).sum() > 0: F = [f[::-1] for f in F]
    s = ((V - c)[:, 0] * -.6 + (V - c)[:, 2] * .8) / r; out.put(V, F, None, rgb=np.clip(col * (1 + (.55 if hi else .20) * smoothstep(-.4, .9, s) - .22 * smoothstep(.2, -.9, s))[:, None], 0, 1), line=.8, tag=tag)


def ribbon(out, P, N, w, col=GOLD, th=2.4, tag=None, inner=None):
    """縁飾り。曲線 P に沿う幅 w の平たい帯（inner は帯が伸びる向き）"""
    P = np.asarray(P, float); T = unit(np.gradient(P, axis=0)); S = unit(np.cross(N, T)); S = S if inner is None else S * np.sign((S * inner).sum(-1, keepdims=True) + 1e-9); a = P + S * -1.2; b = P + S * w; R = np.stack([a + N * th, lerp(a, b, .3) + N * (th + .9), lerp(a, b, .7) + N * (th + .9), b + N * th, b - N * 1.0, a - N * 1.6], 1); V, F = loft(R, True, True); out.put(V, F, None, rgb=col, line=.55, tag=tag)


# ================================================================== 組み立て
MIR = 1010                                                                                            # 絵の腕は x=505 を軸に左右対称


def coat(out):
    cape = lambda c: smoothstep(100, 118, c[:, 0]) * smoothstep(1172, 1190, c[:, 2])                    # 片マントの下は無地
    baked(out, rings(TORSO, 72), True, (1700, 1000), lambda c, n: mix(F=smoothstep(-.30, -.52, n[:, 1]) * (1 - cape(c)), B=smoothstep(.50, .75, n[:, 1]) * (1 - smoothstep(50, 66, np.abs(c[:, 0])) * smoothstep(1160, 1185, c[:, 2])), coat=1), "torso")
    # 裾の下に見える短い内側の身ごろ
    V, F = loft(rings([(392, 630, 590, -98, 92), (392, 634, 680, -100, 96), (396, 632, 762, -99, 95), (398, 630, 771, -96, 92)], 56), False, True); out.put(V, F, faces_uv(V, F, lambda c, n: np.where(n[:, 1] < -.5, "F", "dark")), tag="hip")
    pl = lambda dy, dep=0.0: (lambda px, py, lift: np.stack([W_(px, py)[0], np.interp(py, [540, 575, 620, 700, 800], [-106, -111, -118, -121, -122]) - lift + dep + .0016 * (np.asarray(px) - 517) ** 2, W_(px, py)[1]], -1))
    patch(out, [(466, 548), (570, 548), (569, 600), (571, 700), (574, 766), (548, 772), (530, 780), (517, 793), (504, 780), (486, 772), (459, 766), (462, 700), (466, 600)], 0, 8, place=pl(0), thick=4, tag="panel")
    # 折り返しの襟、上襟、シャツの襟、ネクタイ
    patch(out, [(476, 281), (467, 293), (440, 305), (415, 314), (430, 334), (466, 366), (506, 399), (518, 384), (500, 354), (487, 322), (480, 298)], 5, 6, tag="chest", puff=3)
    patch(out, [(561, 281), (570, 293), (600, 305), (624, 314), (606, 336), (576, 362), (530, 396), (500, 420), (482, 440), (472, 451), (470, 447), (476, 428), (500, 398), (518, 384), (536, 354), (548, 326), (556, 300)], 7, 6, tag="chest", puff=3)
    patch(out, [(474, 226), (464, 236), (447, 258), (425, 298), (438, 296), (463, 285), (476, 279), (478, 262), (476, 244)], 13, 6, tag="chest", puff=2); patch(out, [(556, 226), (568, 240), (584, 262), (605, 298), (590, 295), (566, 284), (558, 278), (555, 262), (555, 244)], 13, 6, tag="chest", puff=2)
    patch(out, [(498, 256), (504, 249), (527, 249), (532, 256), (529, 270), (539, 302), (544, 330), (541, 350), (520, 384), (516, 384), (500, 352), (498, 330), (501, 300), (508, 272)], 5, 6, tag="chest", puff=4)
    patch(out, [(476, 222), (488, 226), (504, 232), (516, 241), (504, 256), (490, 281), (482, 270), (476, 252)], 17, 6, tag="collar", puff=1); patch(out, [(556, 222), (546, 226), (530, 232), (518, 241), (530, 258), (543, 281), (549, 270), (553, 252)], 17, 6, tag="collar", puff=1)
    # 襟の後ろ回り。前へ来るほど低くなって、前の襟の下へもぐる
    for (a0, r, z, r2, zf, zb, name, inner) in ((34, 76, 1482, 61, 1500, 1529, "B", "coat"), (14, 60, 1478, 54, 1497, 1540, "cream", "cream")):
        a = np.radians(np.linspace(a0, 360 - a0, 57)); f = smoothstep(20, 105, np.abs((np.degrees(a) + 180) % 360 - 180)); top = lerp(zf, zb, f); q = np.linspace(0, 1, 6)[:, None]; rr = lerp(r, r2, q)
        R = np.stack([np.sin(a) * rr - 1, lerp(14, 10, q) - np.cos(a) * rr * lerp(.86, 1, f), lerp(np.full(57, float(z)), top, q)], -1); Ro = np.concatenate([R, (R - unit((R - [0, 12, 0]) * [1, 1, 0]) * 3)[::-1]]); V = Ro.reshape(-1, 3); F = grid_faces(len(Ro), 57)
        if (vertex_normals(V, F)[:57 * 5] * (V - [0, 12, 1500])[:57 * 5] * [1, 1, 0]).sum() < 0: F = [k[::-1] for k in F]
        out.put(V, F, faces_uv(V, F, lambda c, n: np.where((n[:, 1] > .35) & (name == "B") & (c[:, 1] > 30), "B", inner), alt={"B": V * [.74, 1, 1]}), tag="collar")
        if name == "B": ribbon(out, R[-1], unit((R[-1] - [0, 10, 0]) * [1, 1, 0]), 5, tag="collar", inner=[0, 0, -1.0]); ribbon(out, R[0], unit((R[0] - [0, 12, 0]) * [1, 1, .4]), 6, tag="collar", inner=[0, 0, 1.0])


# 燕尾: 角度 a（前 0 度、本人の左が正）ごとの、裾の高さ（画素）と広がり
HEM = dict(a=[24, 40, 50, 60, 70, 80, 95, 112, 126, 140, 160, 180], py=[876, 884, 903, 930, 960, 985, 1010, 1050, 1088, 1064, 1084, 1110])


def skirt(out):
    n = 121; ang = np.linspace(-1, 1, n); A = np.sign(ang) * lerp(24, 180, np.linspace(0, 1, 61)[np.abs(np.arange(n) - 60)]); A = np.concatenate([-np.linspace(24, 180, 61), np.linspace(180, 24, 61)[1:]]); m = 34
    hw = lambda py, s: np.where(s < 0, np.interp(py, [540, 575, 600, 700, 800, 900, 1002, 1100], [106, 128, 152, 190, 219, 247, 272, 285]), np.interp(py, [540, 575, 600, 700, 800, 900, 1002, 1100], [106, 124, 136, 168, 199, 225, 241, 252]))
    fr = lambda py: np.interp(py, [540, 575, 600, 700, 800, 900, 1000], [105, 108, 112, 122, 130, 132, 128]); bk = lambda py: np.interp(py, [540, 600, 700, 800, 900, 1000, 1104], [80, 96, 118, 140, 160, 178, 196])
    top = 552; V = []
    for a in A:
        r = np.radians(a); h = np.interp(abs(a), HEM["a"], HEM["py"]); py = lerp(top, h, np.linspace(0, 1, m)); s = np.sign(a) if abs(a) < 180 else 0; q = 2 / 2.2; sx, cy = np.sin(r), np.cos(r); fold = 1 + .035 * np.sin(np.radians(abs(a) * 7.5)) * smoothstep(640, 1000, py) * smoothstep(38, 70, abs(a)); tuck = 1 - .24 * np.exp(-((abs(a) - 124) / 13) ** 2) * smoothstep(860, 1080, py)
        # 前の合わせは絵の線（帯の内側の縁）に沿わせる
        w = np.where(s < 0, hw(py, -1), hw(py, 1)) if s else 0; x = np.sign(sx) * np.abs(sx) ** q * w * fold * tuck
        ex = np.interp(py, [552, 600, 660, 720, 780, 830, 876], [458, 453, 438, 422, 410, 399, 384] if s < 0 else [571, 581, 593, 606, 619, 630, 643]); k = smoothstep(60, 24, abs(a)); x = lerp(x, (ex - CX) * PX, k ** 1.6)
        y = np.where(cy > 0, -np.abs(cy) ** q * fr(py), np.abs(cy) ** q * bk(py)) * fold; V.append(np.stack([x, y, (SOLE - py) * PX], 1))
    G = np.array(V).transpose(1, 0, 2); P = G.reshape(-1, 3); F = grid_faces(m, len(A)); N = vertex_normals(P, F)
    if (N * (P - [0, 0, 0]) * [1, 1, 0]).sum() < 0: F = [f[::-1] for f in F]; N = -N
    # 横と後ろの絵の裾の高さへ、貼る位置だけを合わせる（形は正面の絵の裾を優先しているため）
    zh = np.repeat(G[-1:, :, 2], m, 0).ravel(); xh, yh = np.repeat(G[-1:, :, 0], m, 0).ravel(), np.repeat(G[-1:, :, 1], m, 0).ravel(); k = smoothstep(1090, 800, P[:, 2]); PB, PS = P.copy(), P.copy(); PB[:, 2] += k * (np.interp(np.abs(xh), [0, 120, 241, 300], [474, 549, 645, 690]) - zh); PS[:, 2] += k * (np.interp(yh, [-120, 194], [751, 486]) - zh)
    PB[:, 0] *= np.interp(P[:, 0], [-285, -120, 120, 260], [.82, 1, 1, .90])
    lo = smoothstep(775, 715, P[:, 2]); wf = smoothstep(-.34, -.56, N[:, 1]) * (P[:, 1] < 20); wb = smoothstep(.50, .74, N[:, 1]); sd = (1 - wf) * (1 - wb) * lo; d = mix(F=wf, B=wb, L=sd * (P[:, 0] > 0), R=sd * (P[:, 0] <= 0), coat=1); baked(out, G, False, (3000, 1300), lambda c, n: d, "skirt", dict(B=PB, L=PS, R=PS), flip=(P * [1, 1, 0]))
    Pi = P - N * 2.0; Fi = [f[::-1] for f in F]; out.put(Pi, Fi, uvLN(Pi), line=0, tag="skirt")                                                                                              # 裏地: 正面の絵に見えている面をそのまま
    G3, N3 = G, N.reshape(G.shape); rim = np.concatenate([G3[:, 0], G3[-1, 1:-1], G3[::-1, -1]]); rn = np.concatenate([N3[:, 0], N3[-1, 1:-1], N3[::-1, -1]]); ins = np.concatenate([G3[:, 1] - G3[:, 0], G3[-2, 1:-1] - G3[-1, 1:-1], (G3[:, -2] - G3[:, -1])[::-1]])
    ribbon(out, rim, rn, 11, tag="skirt", inner=ins)
    for s, poly in ((-1, [(424, 545), (459, 544), (443, 575), (412, 585), (381, 597), (393, 572), (408, 548)]), (1, [(572, 544), (606, 546), (622, 560), (636, 596), (614, 582), (588, 573)])):                                # 物入れのふた
        def place(px, py, lift, s=s):
            x, z = W_(px, py); u = np.clip(np.abs(x + 6) / (hw(py, s) + 5), 0, .99); return np.stack([x, -(1 - u ** 2.2) ** (1 / 2.2) * (fr(py) + 3) - lift, z], -1)
        patch(out, poly, 5, 6, place=place, tag="skirt", thick=6)


def arm_frame(py, s):
    """腕の中心線。s=-1 が絵の左（本人の右腕）"""
    c = np.interp(py, [296, 350, 400, 450, 500, 550, 600, 650, 700], [371, 373, 371, 365, 351, 332, 308.5, 284, 262]); w = np.interp(py, [296, 350, 400, 450, 500, 550, 600, 650, 700], [27, 30, 33, 32, 32, 32, 30, 27, 24]); x, z = W_(c if s < 0 else MIR - c, py); return x, z, w * PX


def sleeve(out, s):
    py = np.linspace(281, 648, 45); x, z, w = arm_frame(py, s); y = np.interp(py, [268, 400, 520, 648], [6, 4, 6, 10]); C = np.stack([x, y, z], 1); d = np.interp(py, [268, 300, 400, 500, 600, 648], [40, 46, 46, 41, 36, 32]); w = np.where(py < 300, w * np.interp(py, [268, 300], [.62, 1]), w); T = unit(np.gradient(C, axis=0)); S = unit(np.cross(T, [0, 1.0, 0])); t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    f = 1 + .022 * np.sin(py * .19 + np.cos(t)[:, None] * 2.0) * np.exp(-((py - 505) / 46) ** 2) + .012 * np.sin(py * .33 + np.sin(t)[:, None] * 3) * smoothstep(560, 640, py); R = C[:, None] + S[:, None] * (np.sin(t)[None, :, None] * w[:, None, None] * f.T[..., None]) + np.array([0, -1.0, 0]) * (np.cos(t)[None, :, None] * d[:, None, None] * f.T[..., None])
    z1 = W_(0, 512 if s > 0 else 300)[1]; baked(out, R, True, (760, 1000), lambda c, n: mix(F=smoothstep(-.30, -.55, n[:, 1]) * smoothstep(z1 + 12, z1 - 12, c[:, 2]), coat=1), f"arm{'L' if s > 0 else 'R'}", cap0=True, cap1=True)
    # カフス。上の縁ほど広い折り返し
    def ringset(py0, py1, r0, r1, m, dd, tilt=0.0):
        q = np.linspace(0, 1, m); p = lerp(py0, py1, q); xx, zz, _ = arm_frame(p, s); c = np.stack([xx, np.interp(p, [600, 720], [9, 12]), zz], 1); T = unit(np.gradient(c, axis=0)); S = unit(np.cross(T, [0, 1.0, 0])); r = lerp(r0, r1, q); return c[:, None] + S[:, None] * (np.sin(t)[None, :, None] * r[:, None, None]) + np.array([0, -1.0, 0]) * (np.cos(t)[None, :, None] * r[:, None, None] * dd) + T[:, None] * (tilt * np.sin(t) * (1 if s < 0 else 1))[None, :, None]
    R = ringset(640, 692, 38.5, 31, 9, 1.06); V, F = loft(np.concatenate([ringset(642, 640, 30, 38.5, 3, 1.06), R, ringset(692, 688, 29, 26, 3, 1.06)])); out.put(V, F, faces_uv(V, F, lambda c, n: np.where(n[:, 1] < -.40, "F", "cream")), tag=f"cuff{'L' if s > 0 else 'R'}")
    for p, r in ((639, 39.6), (692, 32.0)):
        q = ringset(p, p + 6, r, r - .8, 3, 1.05); V, F = loft(np.concatenate([q[:1] * 1.0, q + unit(q - q.mean(1, keepdims=True)) * 1.6, q[-1:]])); out.put(V, F, None, rgb=GOLD, line=.6, tag=f"cuff{'L' if s > 0 else 'R'}")
    V, F = loft(ringset(690, 699, 27, 25.5, 3, 1.05)); out.put(V, F, uvS("cream", V), tag=f"cuff{'L' if s > 0 else 'R'}")
    # 袖口の飾り金具（外側）
    x, z, _ = arm_frame(np.array([655.0]), s); o = np.array([x[0] + s * 38, 6, z[0]]); a = np.linspace(0, 2 * np.pi, 24, endpoint=False); L = 27 * (1 + .18 * np.cos(4 * a)); ax = unit(np.array([s * 27.0, 0, -62])); V = np.vstack([o + ax * (np.cos(a) * L)[:, None] + np.array([0, 1.0, 0]) * (np.sin(a) * 15)[:, None], o + np.array([s * 6.0, 0, 2])]); F = [(i, (i + 1) % 24, 24) for i in range(24)]
    if (vertex_normals(V, F)[-1] @ [s, 0, 0]) < 0: F = [f[::-1] for f in F]
    out.put(V, F, None, rgb=np.vstack([np.tile(GOLD_D, (24, 1)), GOLD_L[None]]), line=.8, tag=f"cuff{'L' if s > 0 else 'R'}")


def epaulette(out, s):
    tg = f"epau{'L' if s > 0 else 'R'}"; x0, z0 = W_(369 if s < 0 else 1024 - 369, 282); c = np.array([x0, 4.0, z0]); a = np.linspace(0, 2 * np.pi, 48, endpoint=False); rx, ry = 31, 55
    el = lambda k, z: c + np.stack([np.cos(a) * rx * k, np.sin(a) * ry * k, np.full(48, z) - np.cos(a) * s * 5], 1)
    V, F = loft(np.array([el(.96, -9), el(1.02, -3), el(.96, 4), el(.6, 9), el(.12, 11)]), True, True); r = np.repeat(np.array([.8, .95, 1.05, .92, 1.08]), 48)[:, None]; out.put(V, F, None, rgb=np.clip(GOLD * r, 0, 1), line=.8, tag=tg)
    P = el(1.02, 1); rope(out, np.vstack([P, P[:1]]), 4.8, 18, tg, N=np.tile([0, 0, 1.0], (49, 1)))
    P = el(.60, 9); rope(out, np.vstack([P, P[:1]]), 3.4, 14, tg, N=np.tile([0, 0, 1.0], (49, 1)))
    # 首へ向かう組みひも
    x1, z1 = W_(446 if s < 0 else 1024 - 446, 262); q = np.linspace(0, 1, 18)[:, None]; b = lerp(c + [-s * 14, 0, 8], np.array([x1, 12.0, z1 + 2]), q); b[:, 2] += 7 * np.sin(np.pi * q[:, 0]) - 1
    for o in (-15, 0, 15): rope(out, b + [0, o, 0], 5.0, 19, tg, N=np.tile([0, 0, 1.0], (18, 1)))
    # 房。前から外側を回って後ろまで
    for i, g in enumerate(np.radians(np.linspace(-112, 112, 31))):
        d = np.array([np.cos(g) * s, np.sin(g), 0]); p = c + np.array([d[0] * rx, d[1] * ry, -6 - 5 * np.cos(g)]); w = 82 + 5 * np.sin(i * 2.4); q = np.linspace(0, 1, 7); fl = np.stack([p + (d * [1.0, .75, 0]) * (3 + 15 * v ** 1.2) - [0, 0, w * v] for v in q]); N = np.tile(unit(d * [1 / rx, 1 / ry, 0]), (7, 1)); V, F = tube(fl, np.interp(q, [0, .1, .8, 1], [2.6, 4.4, 5.9, 6.1]), 8, .78, N); k = np.repeat(np.interp(q, [0, .12, .5, 1], [.68, .92, 1.03, .97]), 8)[:, None]; out.put(V, F, None, rgb=np.clip(GOLD * k * (.93 + .09 * (i % 2)), 0, 1), line=.55, tag=tg)


def cape(out):
    """片マント（本人の左肩）"""
    n, m = 121, 26; g = np.linspace(-34, 214, n); q = np.linspace(0, 1, m)[:, None]; r = np.radians(g)[None]; w = np.sin(np.radians(g * 11.5)) * .5 + .5 * np.sin(np.radians(g * 17 + 40)); f = 1 + .085 * w[None] * q ** 1.1
    cx, rx, ry = lerp(158, 168, q), lerp(44, 84, q ** .8), lerp(64, 104, q ** .8); X = cx + np.sin(r) * rx * f; Y = 6 - np.cos(r) * ry * f; hem = np.interp(g, [-34, 0, 45, 90, 140, 214], [452, 468, 486, 498, 508, 500]); Z = lerp(W_(0, 292)[1], (SOLE - hem) * PX, q) - 4 * w[None] * q; G = np.stack([X, Y, np.broadcast_to(Z, X.shape)], -1); P = G.reshape(-1, 3); F = grid_faces(m, n); N = vertex_normals(P, F)
    if (N * (P - [165, 6, 0]) * [1, 1, 0]).sum() < 0: F = [k[::-1] for k in F]; N = -N
    top = W_(0, 352)[1]; ok = smoothstep(top + 25, top - 12, P[:, 2]); wf, wb = smoothstep(-.40, -.62, N[:, 1]), smoothstep(.45, .70, N[:, 1]); d = mix(F=wf * ok, B=wb * ok, L=(1 - wf) * (1 - wb) * ok, cape=1); baked(out, G, False, (1560, 700), lambda c, n: d, "cape", dict(L=np.stack([P[:, 0], -40 + (P[:, 1] + 98) / 208 * 180, P[:, 2]], 1)), flip=(P - [165, 6, 0]) * [1, 1, 0]); Pi = P - N * 1.6; out.put(Pi, [k[::-1] for k in F], uvS("cape", Pi), rgb=(.85, .85, .9), line=0, tag="cape")
    N3 = N.reshape(G.shape); ribbon(out, G[-1], N3[-1], 9, tag="cape", inner=G[-2] - G[-1]); ribbon(out, G[2:, 0], N3[2:, 0], 9, tag="cape", inner=G[2:, 1] - G[2:, 0])


def cords(out, gem):
    # 飾緒: 本人の右胸に 3 本、腕に 1 本と房
    for pts, l in (([(386, 288), (391, 320), (400, 338), (412, 341), (424, 332), (432, 318)], 9), ([(384, 300), (387, 345), (397, 374), (412, 374), (426, 350), (432, 322)], 8), ([(377, 345), (382, 385), (396, 407), (411, 406), (426, 384), (436, 340)], 7)):
        p = spline(np.array(pts, float), 40); y = front(p[:, 0], p[:, 1], l); rope(out, y, 3.3, 13, "chest")
    p = spline(np.array([(374, 352), (366, 385), (350, 412), (338, 425), (331, 418), (336, 392), (344, 366)], float), 40); x, z = W_(p[:, 0], p[:, 1]); ax, az, aw = arm_frame(p[:, 1], -1); u = np.clip(np.abs(x - ax) / aw, 0, .97); y = 4 - np.sqrt(1 - u ** 2) * 46 - 5; q = np.stack([x, y, z], 1); rope(out, q, 3.3, 13, "armR"); tassel(out, q[22] + [2, -2, -4], 58, 9, "armR")
    for px, py in ((485, 459), (552, 459), (487, 510), (549, 510), (487, 562), (548, 562)):
        c = front(px, py, 1.5) if py < 540 else np.array([W_(px, py)[0], -112.0, W_(px, py)[1]]); dome(out, c, 10.4, 3.0, GOLD_D, "chest"); dome(out, c - [0, 1.6, 0], 8.6, 6.2, GOLD, "chest", hi=False)
    c = front(519, 300, 13); star(out, gem, c, 25, ratio=.5, long=31, tag="chest", g=6.6)
    c = front(587, 333, 17); star(out, gem, c, 32, ratio=.62, long=36, tag="chest", g=8.6, depth=8); star(out, gem, c + [0, 3, 0], 24, ratio=.9, tag="chest", g=8, depth=4)
    for px, py, t in ((588, 362, 38), (600, 358, 34)):
        a, b = front(px, py - 12, 12), front(px + 1, py + 26, 12); rope(out, np.array([a, lerp(a, b, .5) - [0, 2, 0], b]), 1.7, 8, "chest"); tassel(out, b, t, 7, "chest")


def legs(out):
    L = dict(L=[(405, 514, 742, -86, 94), (396, 505, 800, -80, 92), (396, 501, 850, -74, 88), (402, 499, 900, -68, 84), (406, 497, 950, -62, 80), (408, 496, 1000, -57, 78), (405, 491, 1050, -52, 78), (400, 487, 1085, -48, 80), (402, 485, 1125, -45, 82), (400, 485, 1150, -43, 83), (404, 482, 1190, -38, 80)],
             R=[(516, 630, 742, -86, 94), (517, 626, 800, -80, 92), (519, 621, 850, -74, 88), (522, 616, 900, -68, 84), (525, 609, 950, -62, 80), (526, 612, 1000, -57, 78), (529, 611, 1050, -52, 78), (530, 617, 1085, -48, 80), (531, 615, 1125, -45, 82), (531, 614, 1150, -43, 83), (534, 611, 1190, -38, 80)])
    B = dict(L=[(401, 483, 1172, -44, 86), (400, 482, 1200, -42, 86), (408, 477, 1250, -33, 84), (418, 471, 1300, -26, 78), (420, 468, 1325, -24, 74), (419, 470, 1337, -25, 74), (423, 466, 1352, -24, 70), (421, 471, 1372, -28, 70), (423, 468, 1392, -36, 72), (421, 473, 1415, -56, 76), (420, 474, 1436, -84, 80), (416, 474, 1452, -112, 83), (410, 474, 1468, -134, 86), (406, 474, 1484, -148, 87), (405, 474, 1502, -153, 87), (408, 471, 1505, -148, 84)])
    B["R"] = [(1011 - b, 1011 - a, y, f, k) for a, b, y, f, k in B["L"]]
    for k in "LR":
        s = "R" if k == "L" else "L"; baked(out, rings(smooth_levels(L[k], 40), 40, 2.2), True, (620, 900), lambda c, n: mix(F=smoothstep(-.28, -.52, n[:, 1]), B=smoothstep(.45, .70, n[:, 1]) * smoothstep(600, 540, c[:, 2]), pants=1), f"leg{s}")
        def wt(c, n):
            f = np.maximum(smoothstep(-.30, -.55, n[:, 1]), smoothstep(-50, -80, c[:, 1]) * smoothstep(.3, .5, n[:, 2])); b = smoothstep(.45, .70, n[:, 1]); o = (1 - f) * (1 - b) * np.where(c[:, 0] < 0, smoothstep(.25, -.25, n[:, 0]), smoothstep(-.25, .25, n[:, 0])); return mix(F=f, B=b, R=o * (c[:, 0] < 0), L=o * (c[:, 0] >= 0), boot=1)
        R = rings(smooth_levels(B[k], 60), 48, 2.2); baked(out, np.concatenate([lerp(R[:1], R[:1].mean(1, keepdims=True), .12), R]), True, (720, 1000), wt, f"boot{s}", cap1=True)
        # 靴底とかかと
        x0, x1 = (404, 475) if k == "L" else (1011 - 475, 1011 - 404); a = np.linspace(0, 2 * np.pi, 40, endpoint=False); cx, hx = (W_((x0 + x1) / 2, 0)[0], (x1 - x0) / 2 * PX)
        for (y0, y1, z0, z1, w) in ((-157, -22, 0, 20, 1.0), (28, 89, 0, 26, .86)):
            sec = lambda z, e: np.stack([cx + np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .95 * hx * w * e, (y0 + y1) / 2 - np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .95 * (y1 - y0) / 2 * e, np.full(40, float(z))], 1); V, F = loft(np.array([sec(z0, .97), sec(z0 + 2, 1), sec(z1, 1.0)]), True, True); out.put(V, F, faces_uv(V, F, lambda c, n: np.where((n[:, 1] < -.3) & (y0 < -100), "F", "boot")), rgb=(.92, .90, .94), tag=f"boot{s}")
        V, F = loft(rings([(420, 473, 1488, -60, 60), (420, 473, 1503, -60, 60)] if k == "L" else [(538, 591, 1488, -60, 60), (538, 591, 1503, -60, 60)], 32), True, True); out.put(V, F, uvS("boot", V), rgb=(.7, .68, .72), tag=f"boot{s}")


def hands():
    """手のひらを正面へ向けた手"""
    from .limbs import arm_mesh, nails, JOINTS, A_, B_, C_, WRIST
    M = np.stack([A_, B_, C_]); V, F, _ = arm_mesh(True); N = nails(); m = Mesh("Suiren_Hands"); q = (V - WRIST) @ M.T; ok = q[:, 0] > -46; ix = -np.ones(len(V), int); ix[ok] = np.arange(ok.sum()); F = [tuple(ix[list(f)]) for f in F if ok[list(f)].all()]; q = q[ok]; qn = (N.V - WRIST) @ M.T; J = {}
    a = unit(np.array([33.0, -6, -111])); b = unit(np.array([1.0, -.10, 0]) - a * (np.array([1.0, -.10, 0]) @ a)); c = np.cross(b, a); T = np.stack([a, b, c]); x, z = W_(MIR - 254, 700); O = np.array([x, 12.0 + YS, z]); red = np.zeros(len(q)); k = .90
    s = 1 - .24 * smoothstep(-14, -42, q[:, 0]); mid = np.median(q[(q[:, 0] < -8) & (q[:, 0] > -20), 1:], 0); q[:, 1:] = mid + (q[:, 1:] - mid) * s[:, None]            # 袖の中に入る手首は細くして、細い袖口からはみ出さないようにする
    for name, P in JOINTS.items():
        p = (P - WRIST) @ M.T
        for i, w in ((0, .4), (1, .4), (2, .35), (3, .7)): red = np.maximum(red, w * np.exp(-(np.linalg.norm(q - p[i], axis=1) / 11) ** 2))
        J[name] = O + p * k @ T
    col = lerp(np.ones(3), np.array([1.0, .86, .84]), red[:, None]); Wd = O + q * k @ T; Wn = O + qn * k @ T
    from .params import P as FP
    col = col * srgb(FP.skin2); N.C[:, :3] *= srgb(FP.skin2) ** .5
    for s, t in ((1, "handL"), (-1, "handR")):
        f = [1, 1, 1] if s > 0 else [-1, 1, 1]; sh = np.zeros(3) if s > 0 else np.array([(CX - MIR / 2) * -2 * PX, 0, 0])
        m.add((Wd * f + sh) * MM, F if s > 0 else [g[::-1] for g in F], color=np.column_stack([col, np.full(len(col), .8)]), tag=t); m.add((Wn * f + sh) * MM, N.F if s > 0 else [g[::-1] for g in N.F], color=np.column_stack([N.C[:, :3], np.zeros(len(N.V))]), tag=t)
    return m, J


def build():
    from .core import Mesh as _M
    c, g, e = Part("Suiren_Uniform"), Part("Suiren_Gold"), Part("Suiren_Gem")

    class Split:                                                                                          # UV のある物は布、無い物は金具へ分ける
        def put(self, V, F, uv, **k): (c if uv is not None else g).put(V, F, uv, **k)
    s = Split(); coat(s); skirt(s); cords(s, e); cape(s); legs(s)
    for k in (-1, 1): sleeve(s, k); epaulette(s, k)
    h, J = hands(); q = len(h.V) // 2; h.vt = [("handL", q), ("handR", len(h.V) - q)]; return dict(Suiren_Uniform=c, Suiren_Gold=g, Suiren_Gem=e, Suiren_Hands=h), J


def paint(out):
    """布の絵。設定画から切り出し、飾緒・房・腕など、別に立体で作った物が布へ写り込んだ所を消す"""
    import cv2
    from PIL import Image, ImageDraw
    from .sheets import up
    A = np.zeros((AT, AT, 3), np.uint8); A[:] = (48, 43, 49); M0 = np.asarray(up("00-master"))[..., ::-1]; M8 = np.asarray(up("02-body-8"))[..., ::-1]
    def poly(sh, ps):
        I = Image.new("L", sh[1::-1], 0); D = ImageDraw.Draw(I); [D.polygon([tuple(p) for p in q], fill=255) for q in ps]; return np.asarray(I) > 0
    a = cv2.resize(M0, (1024, 1536), interpolation=cv2.INTER_AREA); hsv = a.astype(int); gold = (hsv[..., 2] - hsv[..., 0] > 26) & (hsv[..., 2] > 95); lap = poly(a.shape, [[(476, 279), (413, 313), (430, 337), (508, 401), (560, 380), (626, 313), (561, 279), (556, 222), (474, 222)], [(424, 300), (450, 246), (476, 222), (478, 283)], [(606, 300), (580, 250), (556, 222), (556, 283)]])
    zone = poly(a.shape, [[(318, 250), (445, 250), (445, 480), (318, 480)], [(590, 250), (700, 250), (700, 350), (626, 350), (610, 320)], [(572, 372), (606, 340), (612, 420), (570, 420)]]) & ~lap; msk = binary_dilation(gold & zone, iterations=5) & ~lap; msk4 = cv2.resize(msk.astype(np.uint8), (4096, 6144), interpolation=cv2.INTER_NEAREST) > 0
    b = np.where(msk[..., None], 0, a); w = gaussian_filter((~msk & (a.max(-1) < 90)).astype(float), 9); f = np.stack([gaussian_filter(np.where(~msk & (a.max(-1) < 90), a[..., c], 0).astype(float), 9) / np.maximum(w, 1e-3) for c in range(3)], -1); f[w < .02] = (52, 45, 50); f4 = cv2.resize(f.astype(np.float32), (4096, 6144)); s4 = gaussian_filter(msk4.astype(np.float32), 4)[..., None]; clean = (M0 * (1 - s4) + f4 * s4).astype(np.uint8)
    def cut(src, g, k):
        x0, y0, x1, y1 = [int(round(v * k)) for v in g["box"]]; w, h = [int((g["box"][i + 2] - g["box"][i]) * g["s"]) for i in (0, 1)]; x, y = g["o"]; im = cv2.resize(src[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA if g["s"] < 4 else cv2.INTER_LINEAR); h, w = min(h, AT - y), min(w, AT - x); A[y:y + h, x:x + w] = im[:h, :w]
    from scipy.ndimage import label, distance_transform_edt
    lt = a.min(-1) > 238; l, _ = label(lt); gap = poly(a.shape, [[(560, 420), (660, 420), (660, 620), (560, 620)], [(360, 420), (440, 420), (440, 620), (330, 620)], [(488, 1060), (532, 1060), (532, 1520), (478, 1520)]])
    bg = binary_dilation(np.isin(l, np.append(np.unique(l[lt & gap]), l[2, 2])) & lt, iterations=3)          # 背景の白。外側と、腕と胴・脚のすき間
    dark = (a.max(-1) < 120) & ~bg; _, (iy, ix) = distance_transform_edt(~dark, return_indices=True); fl = cv2.GaussianBlur(clean[::4, ::4][iy, ix].astype(np.float32), (5, 5), 0); sb = cv2.resize(gaussian_filter(bg.astype(np.float32), .7), (4096, 6144))[..., None]; clean = (clean * (1 - sb) + cv2.resize(fl, (4096, 6144)) * sb).astype(np.uint8); cut(clean, F0, 4); cut(clean, F1, 4)
    # 裏地: 脚を消して、両側の布の色でつなぐ
    q = cv2.resize(M0, (1024, 1536), interpolation=cv2.INTER_AREA)[780:1110, 262:738].copy(); leg = poly(q.shape, [[(x - 262, y - 780) for x, y in p] for p in ([(385, 780), (640, 780), (630, 850), (621, 850), (606, 950), (609, 1000), (607, 1045), (612, 1110), (524, 1110), (524, 1040), (524, 950), (517, 850), (508, 800), (504, 780), (499, 850), (495, 960), (493, 1050), (488, 1110), (398, 1110), (407, 1050), (409, 1000), (411, 950), (394, 850)],)]) | (q.min(-1) > 246)
    ok = ~binary_dilation(leg, iterations=2); w = gaussian_filter(ok.astype(float), (16, 40)); fill = np.stack([gaussian_filter(np.where(ok & (q.max(-1) > 110), q[..., c], 0).astype(float), (16, 40)) / np.maximum(gaussian_filter((ok & (q.max(-1) > 110)).astype(float), (16, 40)), 1e-3) for c in range(3)], -1); hi = cv2.resize(M0[780 * 4:1110 * 4, 262 * 4:738 * 4], None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA); s = cv2.resize(gaussian_filter((~ok).astype(np.float32), 1.0), hi.shape[1::-1])[..., None]; hi = hi * (1 - s) + cv2.resize(fill.astype(np.float32), hi.shape[1::-1]) * s; x, y = LN["o"]; A[y:y + hi.shape[0], x:x + hi.shape[1]] = np.clip(hi, 0, 255)
    for g, (c, r) in ((BK, (0, 1)), (SR_, (2, 0)), (SL_, (2, 1))):
        X, Y = int(313.5 * 4 * c), 627 * 4 * r; cell = M8[Y:Y + 2508, X:X + 1254].copy(); wh = cell.min(-1) > 232; wh = binary_dilation(wh, iterations=5) & (cell.min(-1) > 60); from scipy.ndimage import distance_transform_edt; _, (iy, ix) = distance_transform_edt(wh, return_indices=True); cell = np.where(wh[..., None], cell[iy, ix], cell); cut(cell, g, 4)
    r = np.random.default_rng(5)
    for n, h in dict(coat="#332e34", gold="#d9b27c", cream="#ddd2cb", boot="#2c2a2f", pants="#2f2b31", cape="#3d3642", dark="#2a272d").items():
        x, y = SW[n]; t = gaussian_filter(r.standard_normal((260, 260)), (30, 9), mode="wrap"); t /= t.std(); A[y:y + 260, x:x + 260] = np.clip(srgb(h)[::-1] * 255 * (1 + .035 * t[..., None]), 0, 255)
    cv2.imwrite(out, A)
    # 部品ごとの専用の絵へ、重みで混ぜて焼く
    K = np.zeros((AT, AT, 3), np.uint8); K[:] = (48, 43, 49)
    for x, y, w, h, U, Wt in TILES:
        ex = 3; g = np.stack(np.meshgrid((np.arange(-ex, w + ex) + .5) / w, (np.arange(-ex, h + ex) + .5) / h), -1).astype(np.float32); acc = 0; tot = 0
        for u, q in zip(U, Wt):
            r, c = q.shape; mx, my = np.clip(g[..., 0], 0, 1) * (c - 1), np.clip(g[..., 1], 0, 1) * (r - 1); f = cv2.remap(np.dstack([u[..., 0] * AT, (1 - u[..., 1]) * AT, q]).astype(np.float32), mx, my, cv2.INTER_LINEAR)
            if f[..., 2].max() < 1e-3: continue
            acc = acc + cv2.remap(A, f[..., 0], f[..., 1], cv2.INTER_LINEAR).astype(np.float32) * f[..., 2:]; tot = tot + f[..., 2:]
        im = np.clip(acc / np.maximum(tot, 1e-4), 0, 255).astype(np.uint8); y0, x0 = max(y - ex, 0), max(x - ex, 0); K[y0:y + h + ex, x0:x + w + ex] = im[y0 - (y - ex):, x0 - (x - ex):][:min(AT, y + h + ex) - y0, :min(AT, x + w + ex) - x0]
    cv2.imwrite(out.replace("cloth", "body"), K); return out
