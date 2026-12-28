"""横と後ろの髪。設定画には真横と後ろの髪だけの絵が無く、全身図の頭（高さ 75 画素ほど）しか無い。拡大すると線が太くぼやけ、斜めの絵と別の髪に見える。
そこで、つむじから横と後ろへ流れる束を立体で置き、斜めの絵（10-hair-9）の束から線と色を写し取って、束 1 本ずつの絵にする（tiles）。
すき間からのぞく下地には、同じ束を頭の丸い面へ広げて描いた 1 枚を貼る（spread）。どの向きから見ても、同じ束と同じ絵のまま動かない。
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from .core import *
from .head import C, Skull

# 線と色を写し取る元の束: (絵, 束の番号, 長さの始め, 終わり, 幅の始め, 終わり)。ほかの束が横切らない所だけを使う
SRC = dict(purple=[("R", 0, .12, .80, -1, 1), ("R", 1, .10, .60, -1, .8), ("R", 3, .12, .62, -1, 1), ("F", 0, .09, .60, -1, 1), ("F", 1, .08, .60, -1, 1), ("F", 2, .10, .70, -1, 1)],
           cream=[("L", 0, .22, .74, .02, 1), ("L", 1, .22, .62, -1, .15), ("L", 2, .24, .74, .02, .95), ("F", 11, .14, .72, -.9, .35), ("L", 5, .12, .60, -1, .05), ("F", 11, .14, .70, -.6, .4)])
SHADOW = np.array([.76, .73, .82])
INK = dict(purple="#4d4560", cream="#8b7577")


def raster(V, F, A, w, h, chunk=6_000_000):
    """三角形を奥行きつきで塗る。V は (x, y, 手前) の画素座標、A は頂点の値。返すのは (奥行き, 値)"""
    T = V[F]; lo = np.floor(T[..., :2].min(1)).astype(int); hi = np.ceil(T[..., :2].max(1)).astype(int); size = (hi - lo).max(1) + 1
    a, b, c = T[:, 0], T[:, 1], T[:, 2]; det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]); good = np.abs(det) > 1e-6
    I, Z, W, K = [], [], [], []; edge = 0
    for S in (4, 6, 9, 13, 19, 28, 42, 64, 128):
        ids = np.where(good & (size <= S) & (size > edge))[0]; edge = S; gy, gx = np.mgrid[0:S, 0:S]; gx, gy = gx.ravel(), gy.ravel(); n = max(1, chunk // (S * S))
        for k in range(0, len(ids), n):
            i = ids[k:k + n]; x = lo[i, 0][:, None] + gx; y = lo[i, 1][:, None] + gy; px, py = x + .5, y + .5; d = det[i][:, None]
            u = ((px - a[i, 0][:, None]) * (c[i, 1] - a[i, 1])[:, None] - (c[i, 0] - a[i, 0])[:, None] * (py - a[i, 1][:, None])) / d
            v = ((b[i, 0] - a[i, 0])[:, None] * (py - a[i, 1][:, None]) - (px - a[i, 0][:, None]) * (b[i, 1] - a[i, 1])[:, None]) / d
            m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (x >= 0) & (y >= 0) & (x < w) & (y < h); r, q = np.where(m); u, v = u[r, q], v[r, q]; t = i[r]
            I.append(y[r, q] * w + x[r, q]); W.append(np.stack([1 - u - v, u, v], 1).astype(np.float32)); K.append(t); Z.append((W[-1] * T[t, :, 2]).sum(1))
    I, Z, W, K = (np.concatenate(q) for q in (I, Z, W, K)); o = np.argsort(Z, kind="stable"); I, Z, W, K = I[o], Z[o], W[o], K[o]
    last = np.full(w * h, -1); last[I] = np.arange(len(I)); p = np.where(last >= 0)[0]; j = last[p]; z = np.full(w * h, -1e3); z[p] = Z[j]
    out = np.zeros((w * h, A.shape[1])); out[p] = (A[F[K[j]]] * W[j][..., None]).sum(1); return z.reshape(h, w), out.reshape(h, w, -1)


def strip(v, i, t, s, wide):
    """斜めの絵の束 i の上の点 (t, s) が、絵のどこか（px）"""
    from . import hair as H
    pts, W, _, _ = getattr(H, v)[i]; P = gaussian_filter1d(resample(spline(np.array(pts, float), 80), 80), 2, axis=0, mode="nearest"); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); n = np.stack([-T[:, 1], T[:, 0]], 1); q = np.linspace(0, 1, 80)
    f = lambda a: np.stack([np.interp(t, q, a[:, 0]), np.interp(t, q, a[:, 1])], -1); w = W * wide * np.where(t < .4, lerp(.35, 1, np.sin(np.clip(t / .4, 0, 1) * np.pi / 2)), 1 - .45 * smoothstep(.5, 1, t)); return f(P) + f(n) * (s * w / 2)[..., None]


WHORL = np.array([10.0, 58.0])                               # つむじの場所（上から見た x, y）。頭のいちばん高い所の少し後ろで、分け目の続き


class Flow:
    """頭の上の、髪の流れ。つむじの渦、分け目、前髪と横髪の向きを 1 つのなめらかな場にまとめる。どの束もこの流れに乗せるので、束どうしが交差しない
    頭の丸みは、真上を中心にした平らな図（中心からの距離 = 真上からの角度）に開いて扱う。図の x は本人の左、y は後ろ"""
    PART = [(10, 58), (13, 36), (19, 8), (25, -22), (29, -48), (31, -72)]             # つむじから前髪の付け根までの分け目

    def __init__(self, sh, hints):
        self.sh = sh; self.c = self.flat(self.up(WHORL)); X, V = [], []
        for a in np.arange(0, 360, 20):                      # つむじのまわり。中心から離れる向きを、時計回りに倒す。離れるほど倒し方を弱める
            for r, g in ((.05, 66), (.10, 56), (.16, 44), (.23, 32)):
                if r > .12 and (a > 300 or a < 25): continue          # 前は、分け目と前髪の向きに任せる
                e, d = np.radians(a), np.radians(a + g); X.append(self.c + r * np.array([-np.sin(e), -np.cos(e)])); V.append([-np.sin(d), -np.cos(d)])
        q = self.flat(self.up(resample(spline(np.array([(x, y, 0.0) for x, y in self.PART]), 40), 14)[:, :2])); X += list(q[3:]); V += list(np.gradient(q, axis=0)[3:])
        for P in hints:
            q = self.flat(P); X += list(q); V += list(np.gradient(q, axis=0))
        X, V = np.array(X), np.array(V); V /= np.linalg.norm(V, axis=1, keepdims=True); from scipy.interpolate import RBFInterpolator; _, k = np.unique(X.round(3), axis=0, return_index=True); self.f = RBFInterpolator(X[k], V[k], kernel="linear", smoothing=.12, neighbors=60)

    def up(self, xy):
        """上から見た (x, y) の、髪の面の上の点"""
        xy = np.atleast_2d(xy).astype(float); z = np.full(len(xy), 1690.0); h2 = ((xy - C[:2]) ** 2).sum(1)
        for _ in range(12): z = C[2] + np.sqrt(np.maximum(self.sh.R(np.column_stack([xy, z]) - C) ** 2 - h2, 1.0))
        return np.column_stack([xy, z])

    @staticmethod
    def flat(P):
        d = unit(np.asarray(P) - C); r = np.arccos(np.clip(d[..., 2], -1, 1)); h = np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-9); q = np.stack([d[..., 0] / h * r, d[..., 1] / h * r], -1); return q[0] if q.shape[0] == 1 else q

    def lift(self, u, q):
        r = np.linalg.norm(u, axis=1); k = np.where(r < 1e-6, 1.0, np.sin(r) / np.maximum(r, 1e-6)); return self.sh.at(np.column_stack([u * k[:, None], np.cos(r)]), q)

    def walk(self, u, sign, stop, far=2.6, h=.02):
        """流れに沿って進む（sign = 1）か、さかのぼる（-1）。つむじまで stop の所で止める"""
        o = [np.asarray(u, float)]
        for _ in range(int(far / h)):
            d = self.f(o[-1][None])[0]; d /= max(np.linalg.norm(d), 1e-6); m = self.f((o[-1] + sign * h / 2 * d)[None])[0]; m /= max(np.linalg.norm(m), 1e-6); w = self.c - o[-1]; g = np.linalg.norm(w)
            if sign < 0: k = smoothstep(.35, .08, g) * .35; m = -unit(lerp(-m, w / g, k)); 
            o.append(o[-1] + sign * h * m)
            if sign < 0 and np.linalg.norm(o[-1] - self.c) < stop: break
        return np.array(o)

    def root(self, P, stop=.018, q=1.0, n=56):
        """中心線 P の頭から、つむじまでさかのぼった道筋を足す。返すのは (中心線, 足した分の割合)"""
        u = self.walk(self.flat(P[:1]), -1, stop)[::-1]; X = self.lift(u, q); off = P[0] - X[-1]; k = np.linspace(0, 1, len(X))[:, None]; X = X + off * smoothstep(.4, 1, k); m = len(X); X = np.vstack([X[:-1], P]); w = smoothstep(m + 10, m, np.arange(len(X)))[:, None]
        X = lerp(X, np.column_stack([gaussian_filter1d(X[:, i], 3.5, mode="nearest") for i in range(3)]), w)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]); return resample(X, n), s[m - 1] / s[-1]


def locks(sh, fringe=()):
    """つむじから、横と後ろへ流れる束。返すのは (中心線, 幅, 色, 元の束, 浮かせる量, 明るさ, 根元の細さ, 太さの頂点の位置, 手前への寄せ)
    fringe は、前髪の束の (中心線, 色, 幅, 重ね始め, 重ね終わり, 浮かせる量)。前髪の付け根の上へ、つむじから来る束をかぶせる"""
    r = np.random.default_rng(41); out = []; part = lambda y: np.interp(y, [-60, 0, 45, 120], [27, 30, 12, 0]); wrap = lambda a: (a + 180) % 360 - 180
    def path(a, z, y0, q1, flick=0.0, hook=0.0, sag=0.0, late=.70, neck=False, q0=1.0, n=56):
        y0 = y0 + r.uniform(-6, 6); sgn = 1 if a > 0 else -1; d0 = unit(np.array([part(y0) + sgn * r.uniform(1, 5), y0, 1690 - max(0, -y0 - 20) * .9]) - C); lo, hi = -50.0, 60.0
        for _ in range(24):
            m = (lo + hi) / 2; h = sh.at(Skull.dir(a, m), q1)[0, 2]; lo, hi = (m, hi) if h < z else (lo, m)
        d1 = Skull.dir(a, (lo + hi) / 2).ravel(); t = np.linspace(0, 1, n); w = np.arccos(np.clip(d0 @ d1, -1, 1)); s = np.sin((1 - t) * w)[:, None] * d0 / np.sin(w) + np.sin(t * w)[:, None] * d1 / np.sin(w)
        if sag:                                                 # はじめ後ろへ流れ、途中から重さで落ちる
            s = unit(s + np.array([0, 1.0, .35]) * (sag * np.sin(np.pi * t) ** 1.2)[:, None])
        w = np.radians(17) * smoothstep(118, 150, abs(a)) * np.sin(np.pi * np.clip(t, 0, 1) ** .8); s = np.column_stack([s[:, 0] * np.cos(w) - s[:, 1] * np.sin(w), s[:, 0] * np.sin(w) + s[:, 1] * np.cos(w), s[:, 2]])          # つむじの渦。どの束も同じ向きへふくらむので、色の境目がまっすぐな縦線にならない
        P = sh.at(s, lerp(q0, q1, smoothstep(.45, 1, t))); P[:, 2] -= max(P[-1, 2] - z, 0) * np.clip((t - .5) / .5, 0, 1) ** 1.6          # 頭の下へは回り込まず、まっすぐ落ちる
        N = sh.normal(P)
        if neck:                                                # 襟足は、後頭部の丸みの下から首へ沿う。外へはねるのは先だけ
            h = P[:, :2] - [0, 24.0]; rho = np.linalg.norm(h, axis=1, keepdims=True); u = h / rho; near = 1 / np.sqrt((u[:, :1] / 50.0) ** 2 + (u[:, 1:] / 54.0) ** 2); P[:, :2] = [0, 24.0] + u * lerp(rho, np.minimum(near, rho), smoothstep(1536, 1490, P[:, 2:])); P = np.column_stack([gaussian_filter1d(P[:, i], 1.5, mode="nearest") for i in range(3)]); N = unit(lerp(N, np.column_stack([u, np.zeros(n)]), smoothstep(1530, 1500, P[:, 2:])))
        P = P + N * (flick * smoothstep(late, 1, t) ** 1.5)[:, None]; T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); return P + np.cross(T, N) * (hook * smoothstep(.5, 1, t) ** 1.5)[:, None]
    start = lambda a: float(np.interp(abs(a), [60, 108, 128, 180], [-50, -36, 30, 44]))                                  # 後ろの束は、つむじ（頭頂の少し後ろ）から放射状に出る
    tone = lambda a: "cream" if a >= 0 or a < -153 else "purple"; low = lambda a: "cream" if a >= 0 or a < -126 else "purple"          # 色の境目は真後ろより少し右。襟足は、右耳の後ろまで白い
    def add(a, z, W, lift, q1, shade=1.0, root=.35, y0=-99, c=None, **k):
        a = wrap(a); c = c or tone(a); u = SRC[c][r.integers(len(SRC[c]))]; f = np.clip(W / 62, .5, .9); o = r.uniform(0, 1 - f); e = lambda q: lerp(u[4], u[5], q)          # 元の束の一部だけを広げて写す。全部写すと細い線ばかりになり、すだれに見える
        out.append((path(a, z, max(start(a), y0), q1, **k), W, c, u[:4] + (e(o), e(o + f)), lift, shade, .16, lerp(k.get("q0", 1.0), q1, .3)))
    def lock(a, z, W, lift, q1, shade, sag, y0=-99, bend=6.0, n=2, out=(1, 6), c=None, late=.70, s=None, neck=False, q0=1.0):
        """大きな束 1 つ。先は 2〜3 本に割れ、どれも同じ向きへ 1 回だけ曲がる"""
        a = wrap(a); s = s or (-1 if a > 0 else 1); f = r.uniform(*out); da = W / 95 * 57.3; c = c or tone(a)
        add(a, z, W, lift, q1, shade, y0=y0, flick=f, hook=s * bend * r.uniform(.8, 1.2), sag=sag, c=c, late=late, neck=neck, q0=q0)
        for i in range(n):
            e = (i - (n - 1) / 2) * 2 / max(n - 1, 1); add(a + e * da * .34 + r.uniform(-1, 1), z + r.uniform(-9, 9), W * r.uniform(.36, .54), (lift - .9 if lift < 3.2 else 2.5) - .3 * i, q1 - .02, shade * .985, y0=y0, flick=f + r.uniform(0, 5), hook=s * bend * r.uniform(.9, 1.5), sag=sag * r.uniform(.9, 1.1), c=c, late=late, neck=neck, q0=q0)
    # 下の層: 襟足。首に沿ってすぼみ、襟の上で短く外へはねる
    for i, (a, W) in enumerate(zip((-114, -124, -136, -149, -163, -175, 179, 167, 154, 142, 131, 121, 112), (26, 36, 30, 40, 32, 38, 42, 34, 40, 30, 36, 30, 24))):
        lock(a, float(np.interp(abs(a), [108, 128, 180], [1464, 1452, 1447])) + r.uniform(-4, 8), W, .5 + .5 * r.random(), .66, .93, .10, y0=34, bend=r.uniform(6, 12), out=(8, 17), c=low(a), late=.86, s=1 if -170 < a < 0 else -1, neck=True)
    # 中の層: 耳たぶの高さ。上の層の下から少しだけのぞき、首の中央へ向かう
    for a, W in zip((-108, -121, -138, -157, -175, 168, 149, 130, 112), (28, 36, 30, 42, 34, 44, 32, 38, 28)):
        lock(a, float(np.interp(abs(a), [105, 130, 180], [1508, 1497, 1490])) + r.uniform(-6, 8), W, 1.9 + .6 * r.random(), .84, .955, .15, y0=20 if abs(a) > 116 else -8, bend=15, out=(1, 4), c=low(a) if abs(a) > 150 else None)
    # 上の層: 頭の丸みに沿う大きな葉の形の面。隣どうしは高さを 1 段変える（同じ高さだと、めり込んで線が途切れる）。毛先は耳の高さで、首の中央へ向かって内へ集まる
    for a, W, dz, up in zip((-86, -101, -118, -138, -158, -177, 166, 145, 124, 107, 95, 85), (32, 46, 50, 58, 48, 56, 60, 50, 58, 40, 46, 30), (4, -4, 9, -7, 6, -8, 8, -6, 7, 0, -4, 4), (3.7, 4.7, 3.4, 5.2, 3.4, 4.3, 3.3, 4.6, 3.6, 4.7, 3.5, 4.6)):
        lock(a, float(np.interp(abs(a), [80, 104, 125, 180], [1547, 1541, 1524, 1514])) + dz, W, up + .1 * r.random(), .97, 1.0, .17 if abs(a) < 116 else .11, bend=8 if abs(a) < 112 else 19, n=2 if W < 52 else 3)
    for a, W, z in ((80, 26, 1495), (89, 20, 1510), (97, 22, 1494)):        # 耳の前へ下りる束。斜めの絵と、描いた束の継ぎ目を隠す
        lock(a, z, W, 3.7 + .3 * r.random(), .93, .99, .10, bend=8)
    for a in (-92, -112, -131, -170, 165, 141, 118, 93):       # 間からのぞく細い束。大きな束の 1/5 ほど
        s = -1 if a > 0 else 1; add(a, r.uniform(1512, 1546) if abs(a) > 108 else r.uniform(1540, 1552), r.uniform(7, 11), 5.6 + .5 * r.random(), .97, 1.02, root=.3, flick=r.uniform(3, 9), hook=s * r.uniform(8, 22), sag=r.uniform(.10, .18))
    for a in (-124, 178, 128):           # 後れ毛。耳の高さで外へはねる
        s = -1 if a > 0 else 1; add(a, r.uniform(1498, 1550), r.uniform(3.0, 4.0), 6.3 + .5 * r.random(), 1.0, .80, root=.5, flick=r.uniform(6, 12), hook=-s * r.uniform(2, 9), sag=r.uniform(.10, .2))
    for a, W, z, up in ((-77, 26, 1492, 3.1), (-85, 28, 1508, 2.7), (-93, 24, 1522, 2.3)):          # 右の耳の前へ下りる束
        lock(a, z, W, up + .1 * r.random(), .93, .99, .10, bend=8)
    for a, W, z, c in ((64, 30, 1492, "purple"), (74, 26, 1512, "purple"), (83, 22, 1528, "purple"), (-62, 26, 1506, "purple"), (-71, 28, 1512, "purple"), (-80, 24, 1526, "purple"), (-89, 26, 1546, "purple"), (-99, 26, 1540, "purple"), (92, 24, 1548, "cream")):          # こめかみの内側。頬の束のすき間から、肌ではなく暗い髪がのぞく
        lock(a, z, W, 1.6 + .3 * r.random(), .66, .86, .08, bend=5, c=c, out=(0, 2), q0=.70)
    # ここまでの束の下半分と、前髪の束の向きから、頭全体の流れを決める。上半分は、その流れをつむじまでさかのぼった道筋に置き換える
    J = 27; flow = Flow(sh, [P[J:44:4] for P, _, _, _, lift, *_ in out if lift > 3.2] + [P[int(len(P) * a):int(len(P) * b):4] for P, _, _, a, b, _ in fringe]); far = lambda lift: .018 if lift > 3.2 else .22 if lift > 2 else .40; done = []
    for P, W, c, src, lift, shade, root, q in out:
        P, p = flow.root(P[J:], far(lift), q); done.append((P, W, c, src, lift, shade, root, p + (1 - p) * max(0, (.44 - J / 55) / (1 - J / 55)) if p < .8 else .8, (lift - 4.0) * 1.5))
    out = done; sh.flow = flow
    # 前髪の付け根にかぶさる束。つむじから分け目に沿って前へ来て、前髪の束に重なりながら細くなる
    g = np.random.default_rng(7)
    for P, c, W, a, b, lift in fringe:
        P = P[int(len(P) * a):int(len(P) * b)]; P, p = flow.root(P); u = SRC[c][g.integers(len(SRC[c]))]; f = np.clip(W / 62, .5, .9); o = g.uniform(0, 1 - f); out.append((P, W, c, u[:4] + (lerp(u[4], u[5], o), lerp(u[4], u[5], o + f)), lift, 1.0, .16, FRINGE_PK, lift + .6))
    # 首の横の毛先。耳の後ろから前へ回り、襟の内側へ下りる。(方位, 高さ, 首の軸からの距離)
    for s in (1, -1):
        for a0, a1, z, W, k, c in ((132, 104, 1432, 15, .5, "purple"), (126, 97, 1412, 18, .8, "purple"), (121, 93, 1424, 11, 1.2, "cream"), (117, 82, 1396, 13, 1.6, "purple"), (113, 77, 1430, 8, 2.0, "purple"), (128, 108, 1404, 9, 2.1, "cream"), (123, 88, 1448, 7, 2.4, "purple")):
            c = c if s > 0 else "purple"
            a1 += r.uniform(-2, 2); z += r.uniform(-5, 5); q = spline(np.array([(a0 + 6, 1556, 86), (a0, 1526, 80), (lerp(a0, a1, .30), 1492, 68), (lerp(a0, a1, .80), 1455, 57), (a1 + r.uniform(-7, 9), z, 55 + 5 * k)]), 56); g = np.radians(q[:, 0]) * s
            u = SRC[c][r.integers(6)]; f = np.clip(W / 62, .5, .9); o = r.uniform(0, 1 - f); out.append((np.column_stack([np.sin(g) * q[:, 2], 24 - np.cos(g) * q[:, 2], q[:, 1]]), W, c, u[:4] + (lerp(u[4], u[5], o), lerp(u[4], u[5], o + f)), k, .92, .5, .44, (k - 4.0) * 1.5))
    return out


FRINGE_PK = .46


def taper(t, root=.35, pk=.44):
    """束の幅。根元から半分弱までに太くなり、そこから先端まで細くなり続ける（先まで同じ幅だと昆布に見える）"""
    return np.where(t < pk, lerp(root, 1, np.sin(np.clip(t / pk, 0, 1) * np.pi / 2)), np.clip((1 - t) / (1 - pk), 0, 1) ** .78)


def ribbon(sh, P, W, lift, root=.35, pk=.44, across=9):
    N = unit(gaussian_filter1d(sh.normal(P), 2, axis=0, mode="nearest")); T, S, Nn = frames(P, N); t = np.linspace(0, 1, len(P)); w = taper(t, root, pk) * W / 2; lift = lift * np.ones(len(P))
    if root < .3: w = w * smoothstep(-.02, .07, t); lift = lift * lerp(.25, 1, smoothstep(0, .14, t))          # つむじから出る所は、とがらせて沈める。切り口が見えると、髪が植わって見えない
    if pk == FRINGE_PK: lift = lift * lerp(1, .45, smoothstep(.62, 1, t))                                           # 前髪に重なる先は、前髪の面へなじませる
    w = np.maximum(w, .3)
    s = np.linspace(-1, 1, across); V = P[:, None] + S[:, None] * (s[None, :, None] * w[:, None, None]); Q = V.reshape(-1, 3); d = unit(Q - C); c = unit(P - C); r0 = np.linalg.norm(P - C, axis=1); r = np.repeat(r0[:, None], across, 1).ravel() + sh.R(d) - np.repeat(sh.R(c)[:, None], across, 1).ravel()          # 幅の向きも、頭の丸みに沿わせる
    keep = np.repeat(smoothstep(.92, .6, t)[:, None], across, 1).ravel()[:, None]; bow = np.tile(1 - s ** 2, len(P)) * np.repeat(np.minimum(w * .10, 1.6) * (lerp(.35, 1, smoothstep(.35, .65, t)) if root < .3 else 1), across)          # 上半分は丸みを薄くして、隣の束へめり込ませない
    Q = lerp(Q, C + d * r[:, None], keep) + np.repeat(Nn, across, 0) * (np.repeat(lift, across) + bow)[:, None]; return Q, np.repeat(t, across), np.tile(s, len(P)), np.repeat(w, across), np.repeat(Nn, across, 0)


class Sides:
    """横と後ろの束の、形と絵"""

    def __init__(self, sh, fringe=()):
        from . import hair as H
        self.sh, self.L = sh, locks(sh, fringe); self.rib = [ribbon(sh, P, W, lift, root, pk) for P, W, _, _, lift, _, root, pk, _ in self.L]; self.src = H.filled(); self.n = len(self.L[0][0])

    def look(self, k, t, s, hw):
        """束 k の、長さ t・幅 s（-1..1）の色。hw は半分の幅 mm"""
        import cv2
        from . import hair as H
        _, W, c, (v, i, t0, t1, s0, s1), _, shade, *_ = self.L[k]; b, z = H.VIEWS[v][4], H.VIEWS[v][5]; x = (strip(v, i, lerp(t0, t1, t.ravel()), (lerp(s0, s1, s * .5 + .5) if W > 14 else (s0 + s1) / 2 + s * W / 60).ravel(), 1.25) - [b[0], b[1]]) * z
        x = x.astype(np.float32); m = -len(x) % 4096; x = np.concatenate([x, np.repeat(x[-1:], m, 0)]).reshape(-1, 4096, 2)          # cv2 は 1 辺 32767 までなので折り返す
        col = cv2.remap(self.src[v][0].astype(np.float32), x[..., 0], x[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:t.size].reshape(t.shape + (3,)).astype(float)
        if c == "cream":                                        # 拡大すると点線に見える赤い線と、すき間の黒を抑える
            col = lerp(col, srgb("#ece2dc"), np.maximum(smoothstep(.045, .085, col[..., :1] - col[..., 1:2]), smoothstep(.66, .52, col.mean(-1, keepdims=True))) * .94)
        else:                                                    # 別の束の濃い線が写り込むと、重なりからのぞいた所が黒い点に見えるので、地の色へ戻す
            col = lerp(col, srgb("#a69cb8"), smoothstep(.56, .40, col.mean(-1, keepdims=True)) * .85)
        ink = smoothstep(.62, .22, (1 - np.abs(s)) * hw) * smoothstep(.02, .10, t) * np.where(hw < 1.4, .5, .85 if shade > .99 else .62); return lerp(col * shade * (lerp(.70, 1, smoothstep(0, .13, t))[..., None] if self.L[k][6] < .3 else 1), srgb(INK[c]), ink[..., None])

    def spread(self, w, h, E0, E1):
        """全部の束を、方位と仰角の面へ重ねて描く。返すのは (色, 束がある所, 一番上の束の、中心からの半径 mm)"""
        n = self.n; F = np.array([f for q in grid_faces(n, 9) for f in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]); m = 9 * n; X, FF, A = [], [], []
        for k, (V, t, s, hw, _) in enumerate(self.rib):
            d = V - C; r = np.linalg.norm(d, axis=1); az = np.degrees(np.arctan2(d[:, 0], -d[:, 1])); el = np.degrees(np.arcsin(d[:, 2] / r)); mid = az.reshape(n, 9)[int(n * .7), 4]; az = (az - mid + 180) % 360 - 180 + mid; x = (az + 180) / 360 * w; y = (el - E0) / (E1 - E0) * h; f = F[np.ptp(x[F], axis=1) < w * .3]
            for o in (0, w, -w):
                if (x + o).max() > 0 and (x + o).min() < w: X.append(np.column_stack([x + o, y, r + 5.0 * self.L[k][4]])); FF.append(f + m * len(A)); A.append(np.column_stack([np.full(m, k), t, s, hw, r]))
        z, q = raster(np.concatenate(X), np.concatenate(FF), np.concatenate(A), w, h); on = z > -900; ks = np.round(q[..., 0]).astype(int); col = np.zeros((h, w, 3)); top = np.where(on, q[..., 4], np.nan)
        for k in np.unique(ks[on]):
            j = on & (ks == k); col[j] = self.look(k, q[..., 1][j][None], q[..., 2][j][None], q[..., 3][j][None])[0]
        f0 = np.nan_to_num(top); ok = on.astype(float); s = (h / abs(E1 - E0) * .75, w / 360 * .9); bl = gaussian_filter(f0, s, mode=("nearest", "wrap")) / np.maximum(gaussian_filter(ok, s, mode=("nearest", "wrap")), 1e-3); self.top = np.where(gaussian_filter(ok, s, mode=("nearest", "wrap")) > .05, bl, 0); self.box = (w, h, E0, E1)
        return lerp(col, col * SHADOW, (np.clip((self.top - f0) / 1.8, 0, 1) * ok * .75)[..., None]), on, top

    def tiles(self, width, height, gap=4):
        """束 1 本ずつの絵を、width × height の棚に詰める。返すのは (絵, 束ごとの (x, y, 幅, 高さ))"""
        w, h, E0, E1 = self.box
        for res in np.arange(1, .6, -.03):                      # 入りきるまで、少しずつ小さくする。幅の細かさを優先する
            x, y, row = gap, gap, 0; size = [(max(10, int(W * 3.4 * res)), int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() * 2.5 * res)) for P, W, *_ in self.L]; place = {}
            for k in sorted(range(len(size)), key=lambda k: -size[k][1]):
                a, b = size[k]
                if x + a + gap > width: x, y, row = gap, y + row + 2 * gap, 0
                place[k] = (x, y, a, b); x += a + 2 * gap; row = max(row, b)
            if y + row + gap <= height: break
        out = np.ones((y + row + gap, width, 3)) * srgb("#b7adc0")
        for k, (x, y, a, b) in place.items():
            s, t = np.meshgrid(np.clip((np.arange(-gap, a + gap) + .5) / a * 2 - 1, -1, 1), np.clip((np.arange(-gap, b + gap) + .5) / b, 0, 1)); V, _, _, hw, _ = self.rib[k]; n = self.n; ij = [t * (n - 1), (s + 1) * 4]; g = lambda q: map_coordinates(q.reshape(n, 9), ij, order=1, mode="nearest"); W = g(hw); P = np.stack([g(V[:, i]) for i in range(3)], -1); d = P - C; r = np.linalg.norm(d, axis=-1)
            # 上に重なる束の、ふちの下に落ちる影。頭の丸い面の上で、自分より高い所を調べる
            az = np.degrees(np.arctan2(d[..., 0], -d[..., 1])); el = np.degrees(np.arcsin(d[..., 2] / r)); up = map_coordinates(self.top, [(el - E0) / (E1 - E0) * h, (az + 180) / 360 * w], order=1, mode="nearest"); c = self.look(k, t, s, W); out[y - gap:y + b + gap, x - gap:x + a + gap] = lerp(c, c * SHADOW, (np.clip((up - r) / 1.8, 0, 1) * .75)[..., None])
        return out, [place[k] for k in range(len(size))]
