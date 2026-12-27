"""横と後ろの髪。設定画には真横と後ろの髪だけの絵が無く、全身図の頭（高さ 75 画素ほど）しか無い。拡大すると線が太くぼやけ、斜めの絵と別の髪に見える。
そこで、分け目から後ろへ流れる束を立体の上に置き、斜めの絵（10-hair-9）の束から線と色を写し取って、右・後ろ・左の 3 枚を同じ細かさで描く。
3 枚とも同じ束から描くので、向きが変わっても毛の流れがつながる。前髪と頬の束は、斜めの絵をそのまま横から見た形に写す。
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from .core import *
from .head import C, Skull

# 線と色を写し取る元の束: (絵, 束の番号, 長さの始め, 終わり, 幅の始め, 終わり)。ほかの束が横切らない所だけを使う
SRC = dict(purple=[("R", 0, .12, .80, -1, 1), ("R", 1, .10, .60, -1, .8), ("R", 3, .12, .62, -1, 1), ("F", 0, .09, .60, -1, 1), ("F", 1, .08, .60, -1, 1), ("F", 2, .10, .70, -1, 1)],
           cream=[("L", 0, .22, .74, .02, 1), ("L", 1, .22, .62, -1, .15), ("L", 2, .24, .74, .02, .95), ("F", 11, .14, .72, -.9, .35), ("L", 5, .12, .60, -1, .05), ("F", 11, .14, .70, -.6, .4)])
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


def locks(sh):
    """分け目から、横と後ろへ流れる束。返すのは (中心線, 幅, 色, 元の束, 浮かせる量, 明るさ, 根元の細さ)"""
    r = np.random.default_rng(41); out = []; part = lambda y: np.interp(y, [-60, 0, 60, 120], [27, 30, 14, 0])
    def path(a, z, y0, q1, flick=0.0, hook=0.0, sag=0.0, n=56):
        y0 = y0 + r.uniform(-6, 6); sgn = 1 if a > 0 else -1; d0 = unit(np.array([part(y0) + sgn * r.uniform(1, 5), y0, 1690 - max(0, -y0 - 20) * .9]) - C); lo, hi = -50.0, 60.0
        for _ in range(24):
            m = (lo + hi) / 2; h = sh.at(Skull.dir(a, m), q1)[0, 2]; lo, hi = (m, hi) if h < z else (lo, m)
        d1 = Skull.dir(a, (lo + hi) / 2).ravel(); t = np.linspace(0, 1, n); w = np.arccos(np.clip(d0 @ d1, -1, 1)); s = np.sin((1 - t) * w)[:, None] * d0 / np.sin(w) + np.sin(t * w)[:, None] * d1 / np.sin(w)
        if sag:                                                 # はじめ後ろへ流れ、途中から重さで落ちる
            s = unit(s + np.array([0, 1.0, .35]) * (sag * np.sin(np.pi * t) ** 1.2)[:, None])
        P = sh.at(s, lerp(1.0, q1, smoothstep(.45, 1, t))); P[:, 2] -= max(P[-1, 2] - z, 0) * np.clip((t - .5) / .5, 0, 1) ** 1.6          # 頭の下へは回り込まず、まっすぐ落ちる
        N = sh.normal(P); P = P + N * (flick * smoothstep(.70, 1, t) ** 1.5)[:, None]; T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); return P + np.cross(T, N) * (hook * smoothstep(.6, 1, t) ** 1.6)[:, None]
    start = lambda a: float(np.interp(abs(a), [60, 120, 150, 180], [-50, -42, -5, 42])); wrap = lambda a: (a + 180) % 360 - 180; tone = lambda a: "cream" if wrap(a) >= 0 or wrap(a) < -165 else "purple"          # 後ろの分け目は、真後ろより少し右
    def add(a, z, W, lift, q1, shade=1.0, root=.35, y0=-99, **k):
        a = wrap(a); c = tone(a); use = SRC[c]; out.append((path(a, z, max(start(a), y0), q1, **k), W, c, use[r.integers(len(use))], lift, shade, root))
    def lock(a, z, W, lift, q1, shade, sag, y0=-99, bend=6.0, n=2, out=(1, 6)):
        """大きな束 1 つ。先は 2〜3 本に割れ、どれも同じ向きへ 1 回だけ曲がる"""
        s = -1 if wrap(a) > 0 else 1; s = s if abs(wrap(a)) < 158 else r.choice([-1, 1]); f = r.uniform(*out); da = W / 95 * 57.3
        add(a, z, W, lift, q1, shade, y0=y0, flick=f, hook=s * bend * r.uniform(.6, 1.2), sag=sag)
        for i in range(n):
            e = (i - (n - 1) / 2) * 2 / max(n - 1, 1); add(a + e * da * .36 + r.uniform(-1, 1), z - r.uniform(5, 24), W * r.uniform(.42, .62), lift - .35 - .15 * i, q1 - .02, shade * .985, y0=y0, flick=f + r.uniform(0, 5), hook=s * bend * r.uniform(1.0, 2.0), sag=sag * r.uniform(.9, 1.1))
    # 下の層: 襟足まで。首に沿ってすぼむ
    for a, W in zip((-109, -117, -126, -137, -150, -165, 180, 166, 152, 139, 128, 118, 109), (34, 44, 36, 46, 38, 48, 40, 50, 38, 46, 36, 44, 34)):
        lock(a, float(np.interp(abs(a), [108, 130, 180], [1450, 1440, 1434])) + r.uniform(-4, 10), W, .5 + .5 * r.random(), .70, .90, .16, y0=34, bend=9, out=(11, 19) if W < 42 else (3, 8))          # 細い束だけ外へはねる
    # 中の層: 耳の下の高さ。間隔も長さもそろえない
    for a, W in zip((-108, -119, -133, -152, -171, 174, 158, 139, 126, 111), (30, 38, 28, 46, 30, 44, 30, 42, 26, 34)):
        lock(a, 1500 + r.uniform(-12, 16), W, 1.9 + .6 * r.random(), .85, .96, .19, y0=-8, bend=8, out=(8, 15) if W < 36 else (2, 6))
    # 上の層: 頭の丸みに沿う大きな面。耳の上にかぶさる
    for a, W, dz in zip((-86, -101, -117, -140, -163, 178, 160, 136, 114, 99, 85), (32, 46, 34, 58, 38, 50, 36, 58, 38, 48, 30), (4, -4, 12, -10, 10, -6, 12, -10, 8, -4, 4)):
        lock(a, float(np.interp(abs(a), [80, 104, 125, 180], [1547, 1545, 1534, 1534])) + dz, W, 3.3 + .7 * r.random(), .97, 1.0, .17, bend=7, n=2 if W < 46 else 3)
    for a, W, z in ((80, 26, 1495), (89, 20, 1510), (97, 22, 1494)):        # 耳の前へ下りる束。斜めの絵と、描いた束の継ぎ目を隠す
        lock(a, z, W, 3.7 + .3 * r.random(), .93, .99, .10, bend=8)
    for a in (-92, -112, -129, -148, -174, 168, 147, 128, 108, 93):       # 間からのぞく細い束。大きな束の 1/5 ほど
        s = -1 if a > 0 else 1; add(a, r.uniform(1505, 1552) if abs(a) > 108 else r.uniform(1540, 1552), r.uniform(7, 11), 4.6 + .5 * r.random(), .97, 1.02, root=.3, flick=r.uniform(3, 9), hook=s * r.uniform(5, 14), sag=r.uniform(.12, .22))
    for a in (-104, -126, -145, -160, 176, 155, 141, 120, 103):           # 後れ毛
        s = -1 if a > 0 else 1; add(a, r.uniform(1480, 1550), r.uniform(1.6, 2.4), 5.4 + .6 * r.random(), 1.0, .80, root=.5, flick=r.uniform(6, 13), hook=s * r.uniform(6, 16), sag=r.uniform(.12, .24))
    return out


def taper(t, root=.35):
    """束の幅。根元から 1/3 までに太くなり、そこから先端まで細くなり続ける（先まで同じ幅だと昆布に見える）"""
    return np.where(t < .34, lerp(root, 1, np.sin(np.clip(t / .34, 0, 1) * np.pi / 2)), np.clip((1 - t) / .66, 0, 1) ** .82)


def ribbon(sh, P, W, lift, root=.35, across=9):
    N = unit(gaussian_filter1d(sh.normal(P), 2, axis=0, mode="nearest")); T, S, Nn = frames(P, N); t = np.linspace(0, 1, len(P)); w = taper(t, root) * W / 2; w = np.maximum(w, .12)
    s = np.linspace(-1, 1, across); V = P[:, None] + S[:, None] * (s[None, :, None] * w[:, None, None]); Q = V.reshape(-1, 3); d = unit(Q - C); c = unit(P - C); r0 = np.linalg.norm(P - C, axis=1); r = np.repeat(r0[:, None], across, 1).ravel() + sh.R(d) - np.repeat(sh.R(c)[:, None], across, 1).ravel()          # 幅の向きも、頭の丸みに沿わせる
    keep = np.repeat(smoothstep(.92, .6, t)[:, None], across, 1).ravel()[:, None]; bow = np.tile(1 - s ** 2, len(P)) * np.repeat(np.minimum(w * .10, 1.6), across)
    Q = lerp(Q, C + d * r[:, None], keep) + np.repeat(Nn, across, 0) * (lift + bow)[:, None]; return Q, np.repeat(t, across), np.tile(s, len(P)), np.repeat(w, across), np.repeat(Nn, across, 0)


def paint(hair, ss=1.5):
    """右・後ろ・左の 3 枚を描き、{向き: (絵, 髪の濃さ)} を返す"""
    import cv2
    from . import hair as H
    sh = hair.sh; L = locks(sh); src = H.filled(("R", "L", "F")); res = {}; hair.side_locks = L; rib = [ribbon(sh, P, W, lift, root) for P, W, _, _, lift, _, root in L]; n = len(L[0][0]); F = np.array([f for q in grid_faces(n, 9) for f in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]); m = 9 * n
    pal = np.stack([srgb(INK[c]) for _, _, c, *_ in L]); shade = np.array([q[5] for q in L]); uv = []
    for (P, W, c, (v, i, t0, t1, s0, s1), *_), (_, t, s, w, _) in zip(L, rib):
        x = strip(v, i, lerp(t0, t1, t), lerp(s0, s1, s * .5 + .5) if W > 14 else (s0 + s1) / 2 + s * W / 60, 1.25); b, k = H.VIEWS[v][4], H.VIEWS[v][5]; uv.append((x - [b[0], b[1]]) * k)
    V = np.concatenate([q[0] for q in rib]); Nn = np.concatenate([q[4] for q in rib]); FF = np.concatenate([F + m * i for i in range(len(L))])
    A = np.column_stack([np.repeat(np.arange(len(L)), m), np.concatenate([q[1] for q in rib]), np.concatenate([q[2] for q in rib]), np.concatenate([q[3] for q in rib]), np.concatenate(uv)])
    def view(v, near):
        R_, D = H.axes(v); _, x0, y0, k, b, sc, _ = H.VIEWS[v]; w0, h0 = int((b[2] - b[0]) * sc), int((b[3] - b[1]) * sc); w, h = int(w0 * ss), int(h0 * ss); g = sc * ss; mm = g / k          # mm: 1 mm の画素数
        X = np.column_stack([(V @ R_ / k + x0 - b[0]) * g, (y0 - (V[:, 2] - 1447) / k - b[1]) * g, V @ D]); f = FF[(Nn[FF].mean(1) @ D) > -.4]
        z, q = raster(X, f, A, w, h); on = z > -900; i = np.round(q[..., 0]).astype(int); t, s, hw = q[..., 1], q[..., 2], q[..., 3]; col = np.zeros((h, w, 3)); which = np.array(["RLF".index(q[3][0]) for q in L])[i]
        for e, name in enumerate("RLF"):
            im = cv2.remap(src[name][0].astype(np.float32), q[..., 4].astype(np.float32), q[..., 5].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); col = np.where((on & (which == e))[..., None], im, col)
        # 前髪と頬の束: 斜めの絵を、横から見た形に写す
        G = 12; yy, xx = np.mgrid[0:h + G:G, 0:w + G:G]; uz = H.px2uz(v, np.stack([xx.ravel() / g + b[0], yy.ravel() / g + b[1]], 1)); P, gap = hair.cast_dome(v, uz, 1.0, True); big = lambda a: cv2.resize(a.reshape(yy.shape).astype(np.float32), (yy.shape[1] * G, yy.shape[0] * G), interpolation=cv2.INTER_CUBIC)[G // 2:h + G // 2, G // 2:w + G // 2]
        az = big(np.degrees(np.arctan2(P[:, 0], -P[:, 1])) if near else np.degrees(np.arctan2(P[:, 0], P[:, 1]))); ez = big(P[:, 2]); dz = big(P @ D); body = smoothstep(.35, -.35, big(np.clip(gap, -6, 6))); base = np.zeros((h, w, 3)); al = np.zeros((h, w)); fr = al
        if near:                                                 # 斜めの絵の面そのものを、横から見る。向きが替わる所で髪が動かない
            sg = -1 if near == "R" else 1; xs, ys, uzn, _ = hair.hang(near); Pn = hair.on_hang(near, uzn); nr, nc = len(ys), len(xs); Fn = np.array([f for q in grid_faces(nr, nc) for f in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]); bb, s2 = H.VIEWS[near][4:6]; Y2, X2 = np.meshgrid(ys, xs, indexing="ij")
            Vn = np.column_stack([(Pn @ R_ / k + x0 - b[0]) * g, (y0 - (Pn[:, 2] - 1447) / k - b[1]) * g, Pn @ D]); zf, qf = raster(Vn, Fn, np.column_stack([(X2.ravel() - bb[0]) * s2, (Y2.ravel() - bb[1]) * s2, np.degrees(np.arctan2(Pn[:, 0], -Pn[:, 1]))]), w, h)
            im = cv2.remap(np.dstack([src[near][0], H.masks()[near][1]]).astype(np.float32), qf[..., 0].astype(np.float32), qf[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); al = im[..., 3] * (zf > -900) * np.maximum(smoothstep(103, 98, qf[..., 2] * sg), smoothstep(1534, 1526, ez) * smoothstep(106, 101, qf[..., 2] * sg)); base = im[..., :3]; fr = al; dz = np.where(fr > .5, zf, dz)
        back = smoothstep(114, 122, np.abs(az)) * smoothstep(1526, 1546, ez) * smoothstep(74, 70, np.abs(az)); under = np.maximum(back, smoothstep(1560, 1566, ez + 13 * (np.abs(az / 9 % 1 - .5) * 2) ** 1.4 - 4) * (smoothstep(80, 86, np.abs(az)) if near else 1)) * body * (1 - al)          # 束のすき間は、下の髪の暗い色
        side = np.where((np.sin(np.radians(az)) > .06)[..., None], srgb("#cdbcb8"), srgb("#8f86a4")); tot = al + under; base = np.where(tot[..., None] > 1e-3, (base * al[..., None] + side * under[..., None]) / np.maximum(tot, 1e-3)[..., None], 0); al = np.clip(tot, 0, 1)
        on &= ~((fr > .5) & (z < dz + .6))          # 前髪と頬の束は、下の層の束より手前
        # 束のふちの線と、上の束が落とす影
        zz = np.where(on, z, np.where(al > .5, dz - 1.0, np.nan)); f0 = np.nan_to_num(zz, nan=0.0); ok = (~np.isnan(zz)).astype(float); bl = gaussian_filter(f0, 1.7 * mm) / np.maximum(gaussian_filter(ok, 1.7 * mm), 1e-3); sh_ = np.clip((bl - f0) / 1.8, 0, 1) * ok
        ed = (1 - np.abs(s)) * hw; ink = smoothstep(.62, .22, ed) * smoothstep(.02, .10, t) * np.where(hw < 1.4, .5, np.where(shade[i] > .99, .85, .62)); inkc = pal[i]; col = col * shade[i][..., None]; col = lerp(col, inkc, ink[..., None]); pic = np.where(on[..., None], col, base); pic = pic * lerp(1.0, np.array([.76, .73, .82]), (sh_ * .75)[..., None]); a = np.where(on, 1.0, al)
        
        pm = cv2.resize((pic * a[..., None]).astype(np.float32), (w0, h0), interpolation=cv2.INTER_AREA); a = cv2.resize(a.astype(np.float32), (w0, h0), interpolation=cv2.INTER_AREA); res[v] = (np.where(a[..., None] > .02, pm / np.maximum(a, .02)[..., None], 1.0).astype(float), a.astype(float))
    from concurrent.futures import ThreadPoolExecutor
    for v in "RL":
        hair.hang(v)
    with ThreadPoolExecutor(3) as ex:                           # 3 枚は互いに独立
        list(ex.map(lambda q: view(*q), (("SR", "R"), ("B", None), ("SL", "L"))))
    return res
