"""服を仕立てる道具。

あかね 3D の服づくりから受け継いだ考え方: 服の形を「体からの距離」の式で持ち、格子の面をその式の上へ載せ、
裾や前立ては線で切り、縁を内へ折って厚みを付け、体と同じ重みで動かし、しわは高さではなく絵の濃淡で描き、色は後から選べるようにする。
睡蓮には服の下の体が無いので、軍服の断面表から体の形を起こしている。座標は mm、x は本人の左が正、前が -y、床が 0。"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from .core import *
from .place import PX, SOLE
from .uniform import YS

ATLAS = 2048
SHIFT = (516.0 - 505.0) * PX                              # 軍服の腕は体の中心から左右で 13 mm ずれている（片マントの下）。私服では左右をそろえる
ROLES = ("main", "sub", "shirt", "accent", "lining", "leather", "metal", "satin", "sole", "skin")


class Form:
    """高さごとの断面（角の丸い楕円）を積んだ形。rows = [(z, 中心 x, 半幅, 前 y, 後 y, 角ばり)] """

    def __init__(self, rows, grow=0.0):
        T = np.array(sorted(rows), float); z = np.arange(np.floor(T[0, 0]), np.ceil(T[-1, 0]) + 1); self.z = z; self.T = np.stack([PchipInterpolator(T[:, 0], T[:, i])(np.clip(z, T[0, 0], T[-1, 0])) for i in range(1, 6)], 1)
        g = np.interp(z, *zip(*grow)) if np.ndim(grow) else np.full(len(z), float(grow)); self.T[:, 1] += g; self.T[:, 2] -= g; self.T[:, 3] += g

    def at(self, z): return [np.interp(z, self.z, self.T[:, i]) for i in range(5)]

    def pt(self, z, t):
        """高さ z、向き t（前が 0、本人の左が +90 度のラジアン）の点"""
        cx, hw, f, b, e = self.at(z); s, c = np.sin(t), np.cos(t); q = 2 / e; return np.stack([cx + hw * np.sign(s) * np.abs(s) ** q, (f + b) / 2 - (b - f) / 2 * np.sign(c) * np.abs(c) ** q, np.broadcast_to(z, np.broadcast(z, t).shape)], -1)

    def side(self, z, x):
        """前面で横位置が x になる向き t"""
        cx, hw, f, b, e = self.at(z); u = np.clip((x - cx) / hw, -.9999, .9999); return np.arcsin(np.sign(u) * np.abs(u) ** (e / 2))

    def __call__(self, P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; cx, hw, f, b, e = self.at(z); d = (b - f) / 2; u, v = np.abs(x - cx) / hw + 1e-6, np.abs(y - (f + b) / 2) / d + 1e-6; r = (u ** e + v ** e) ** (1 / e)
        g = np.sqrt(((u / r) ** (e - 1) / hw) ** 2 + ((v / r) ** (e - 1) / d) ** 2); o = (r - 1) / np.maximum(g, 1e-4); h = np.maximum(np.maximum(self.z[0] - z, z - self.z[-1]), 0); return np.where(h > 0, np.hypot(np.maximum(o, 0), h), o)


class Arm:
    """腕に沿った筒。s は軍服の絵の高さ（画素）で表す。肩先では軸が首の方へ丸く曲がり、胴の中へもぐる"""
    TOP = 240.0; PY = np.linspace(TOP, 712, 150)

    def __init__(self, k, w=0.0, d=0.0):
        """k=+1 が本人の左。w, d は横と前後の太さの足し引き（数か [(py, mm)...]）"""
        py = self.PY; q = lambda c: (505 - np.array(c, float)) * PX; f = lambda xs, ys: PchipInterpolator(xs, ys)(py)
        x = f([240, 260, 277, 292, 306, 318, 332, 350, 400, 450, 500, 550, 600, 650, 712], [74, 100, 122, 139, 149.5, 154.5, 156.5, *q([371.5, 371, 365, 351, 332, 308.5, 284, 257])]); z = f([240, 260, 277, 292, 306, 318, 332, 350, 712], [1446, 1442, 1436.5, 1429, 1419, 1408, 1393.5, (SOLE - 350) * PX, (SOLE - 712) * PX])
        g = lambda q: np.interp(py, *zip(*q)) if np.ndim(q) else q; self.w = f([240, 277, 306, 332, 350, 400, 450, 500, 550, 600, 650, 712], [20, 27, 33, 35.5, 36, 37.5, 36.4, 35.8, 35.2, 32.8, 29.9, 26.4]) + g(w); self.d = f([240, 277, 300, 400, 500, 600, 648, 712], [32, 39, 43, 45, 40, 35, 31, 27]) + g(d); self.k = k
        self.C = np.stack([k * x, np.interp(py, [240, 400, 520, 648, 712], [6, 4, 6, 10, 12]), z], 1); self.T = unit(np.gradient(self.C, axis=0)); S = unit(np.cross(self.T, [0, 1.0, 0])); self.S = S * np.sign(S[:, :1])

    def pt(self, py, t):
        """高さ py、向き t（前が 0、外側が +90 度）"""
        g = lambda A: np.stack([np.interp(py, self.PY, A[:, i]) for i in range(3)], -1); C, S = g(self.C), g(self.S) * self.k; w, d = np.interp(py, self.PY, self.w), np.interp(py, self.PY, self.d); return C + S * (np.sin(t) * w)[..., None] + np.array([0, -1.0, 0]) * (np.cos(t) * d)[..., None]

    def __call__(self, P):
        Q = P.reshape(-1, 3); o = np.empty(len(Q))
        for a in range(0, len(Q), 20000):
            q = Q[a:a + 20000]; i = np.argmin(((q[:, None] - self.C[None]) ** 2).sum(-1), 1); D = q - self.C[i]; h = (D * self.T[i]).sum(1); w, d = self.w[i], self.d[i]; u, v = (D * self.S[i]).sum(1) / w, D[:, 1] / d; e = np.where((i == 0) & (h < 0), h / w, 0)
            r = np.sqrt(u * u + v * v + e * e) + 1e-6; o[a:a + 20000] = (r - 1) / np.sqrt((u / r / w) ** 2 + (v / r / d) ** 2 + (e / r / w) ** 2 + 1e-9)
        return o.reshape(P.shape[:-1])


def clear(B, F, gap, n=4):
    """面 B を、形 F から gap だけ離れた所まで少しずつ押し出す（距離の見積もりが大きめでも行き過ぎない）"""
    for _ in range(n): B = B + unit(grad(F, B)) * (.55 * np.maximum(gap - F(B), 0))[..., None]
    return B


def smin(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k / 4


def fuse(forms, k=26.0, arms=True):
    """形をなめらかにつなぐ。腕は脇より上だけでつなぎ、脇より下では胴と触れているだけにする"""
    def f(P):
        o = forms[0](P); q = k * smoothstep(1330, 1395, P[..., 2]) + 1 if arms else k
        for g in forms[1:]: o = smin(o, g(P), q)
        return o
    return f


def shoulder(G, F, lift=0.0, part="body"):
    """胴と袖を、つないだ形の上へ寄せる。袖ぐりの線を境に、胴は外側で、袖は内側で相手の下へもぐらせる（同じ面が重なってちらつくのを防ぐ）"""
    x, z = np.abs(G[..., 0]), G[..., 2]; hi = smoothstep(1335, 1385, z); d = F(G); lo = smoothstep(1420, 1385, z) * smoothstep(-1.5, -7, d)       # 相手の中へ入った所は動かさない（布が裏返らないように）
    if part == "body": s = smoothstep(141, 158, x) * hi * 5; w = hi * smoothstep(176, 156, x) * (1 - np.maximum(smoothstep(139, 147, x) * smoothstep(-5, -14, d), lo))
    else: s = smoothstep(139, 122, x) * smoothstep(1370, 1400, z) * 5; w = hi * smoothstep(84, 104, x) * (1 - lo)
    H = settle(G, F, 0, lim=40) if np.ndim(lift) == 0 and not np.any(s) else settle(G, lambda P, s=s: F(P) - lift + s, 0, lim=40); return lerp(G, H, w[..., None])


def grad(f, P, e=1.2):
    g = np.stack([f(P + d) - f(P - d) for d in np.eye(3) * e], -1) / (2 * e); return g


def settle(P, f, lift=0.0, lim=22.0, iters=5, only_out=False):
    """点を f = lift の面へ寄せる。別の形の奥へ深くもぐっている点（袖の中の胴など）は動かさない"""
    P = np.asarray(P, float); Q = P.copy()
    for _ in range(iters):
        d = f(Q) - lift; g = grad(f, Q); s = d / np.maximum((g * g).sum(-1), .05); s = np.where(only_out, np.minimum(s, 0), s); Q = Q - g * s[..., None]
    m = np.linalg.norm(Q - P, axis=-1); return lerp(P, Q, smoothstep(lim * 1.3, lim * .8, m)[..., None])


def press(x, z, f, lift, y0=-230.0):
    """正面から見た位置 (x, z) を、前から f = lift の面へ押し当てる"""
    P = np.stack(np.broadcast_arrays(np.asarray(x, float), y0, np.asarray(z, float)), -1).astype(float)
    for _ in range(26): P[..., 1] += np.clip(f(P) - lift, -30, 60) * .85
    P[..., 1] = np.minimum(P[..., 1], 60); return P


# ------------------------------------------------------------------ 型紙（絵の置き場所）
class Chart:
    """1 枚の布の絵。s: 明るさ（1 が元の色）、p: 柄の濃さ、g: 光沢。位置は P（mm）と、横 u・縦 v（どちらも 0〜1、縦は上が 0）"""

    def __init__(self, P, N, mm):
        self.P, self.N = P, N; h, w = P.shape[:2]; self.v, self.u = np.meshgrid((np.arange(h) + .5) / h, (np.arange(w) + .5) / w, indexing="ij"); self.W, self.H = mm; self.X, self.Y = self.u * self.W, self.v * self.H; self.s = np.ones((h, w)); self.p = np.zeros((h, w)); self.g = np.zeros((h, w))

    def _near(self, pts, pad):
        q = spline(np.array(pts, float) * [self.W, self.H], 40) if len(pts) > 2 else resample(np.array(pts, float) * [self.W, self.H], 40); lo, hi = q.min(0) - pad, q.max(0) + pad; r = np.nonzero((self.Y[:, 0] >= lo[1]) & (self.Y[:, 0] <= hi[1]))[0]; c = np.nonzero((self.X[0] >= lo[0]) & (self.X[0] <= hi[0]))[0]
        if not len(r) or not len(c): return None
        b = np.s_[r[0]:r[-1] + 1, c[0]:c[-1] + 1]; X = np.stack([self.X[b], self.Y[b]], -1); D = X[..., None, :] - q; d = (D ** 2).sum(-1); i = d.argmin(-1); T = unit(np.gradient(q, axis=0))[i]; E = np.take_along_axis(D, i[..., None, None], 2)[..., 0, :]; sp = np.linalg.norm(np.gradient(q, axis=0), axis=1)[i] + 1e-9; al = np.clip((E * T).sum(-1), -.6 * sp, .6 * sp)
        return b, (i + al / sp) / 39, np.linalg.norm(E - T * al[..., None], axis=-1), T[..., 0] * E[..., 1] - T[..., 1] * E[..., 0]

    def fold(self, pts, w=16.0, d=.22, side=1, soft=1.4, taper=.7):
        """しわ。線の片側はくっきり、もう片側へ向かってうすれる影"""
        r = self._near(pts, w + 4)
        if r is None: return
        b, t, dist, n = r; k = np.sin(np.pi * np.clip(t, .001, .999)) ** taper; n = n * side; q = smoothstep(-soft, soft * .4, n) * (1 - smoothstep(0, 1, n / np.maximum(w * k, 1e-3))) * (dist < w + 2) * np.minimum(k * 1.4, 1); self.s[b] *= 1 - d * q

    def line(self, pts, w=1.1, d=.35):
        """縫い目などの細い線"""
        r = self._near(pts, w + 3)
        if r is not None: b, t, dist, n = r; self.s[b] *= 1 - d * smoothstep(w + .8, w * .4, dist)

    def stitch(self, pts, d=.18, pitch=5.0, w=.8):
        r = self._near(pts, 4)
        if r is not None: b, t, dist, n = r; L = np.linalg.norm(np.diff(np.array(pts, float) * [self.W, self.H], axis=0), axis=1).sum(); self.s[b] *= 1 - d * smoothstep(w + .7, w * .4, dist) * (np.mod(t * L, pitch) < pitch * .62)

    def shade(self, m, d): self.s *= 1 - d * np.clip(m, 0, 1)

    def hem(self, side, mm, d=.2):
        q = dict(top=self.Y, bottom=self.H - self.Y, left=self.X, right=self.W - self.X)[side]; self.s *= 1 - d * smoothstep(mm, 0, q)


class Fit(Mesh):
    """1 着ぶん。布の種類（役）は頂点カラーの R に番号で入れ、色はビューア側で決める"""

    def __init__(self, name): super().__init__(name); self.vt = []; self.charts = []; self.Nl = []; self.casts = []; self.soft = []; self.bust = 1.0; self.dual = 0.0; self.fa = 1.0

    def put(self, V, F, uv, role, tag, N=None, line=1.0, dim=1.0):
        V = np.asarray(V, float).reshape(-1, 3); c = np.zeros((len(V), 4)); c[:, 0] = (ROLES.index(role) + .5) / 16; c[:, 1] = np.minimum(np.asarray(dim) * .8, 1); c[:, 3] = line; self.add(V, F, uv=uv, color=c); self.vt.append((tag, len(V))); self.Nl.append(vertex_normals(V, F) if N is None else np.asarray(N, float).reshape(-1, 3))

    @staticmethod
    def pierce(P, F, phi):
        """phi < 0 の所を切り抜く。線をまたぐ辺の、近い方の点を線の上へ寄せてから面を落とすので、縁がぎざぎざにならない"""
        P = P.copy(); T = [t for q in F for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]; d = phi(P); E = {tuple(sorted((t[i], t[(i + 1) % 3]))) for t in T for i in range(3)}; E = np.array(sorted(E)); a, b = d[E[:, 0]], d[E[:, 1]]; x = np.nonzero(a * b < 0)[0]; k = np.minimum(np.abs(a[x]), np.abs(b[x])) / (np.abs(a[x]) + np.abs(b[x]))
        for i in x[np.argsort(k)]:
            u, v = E[i]
            if d[u] * d[v] >= 0: continue
            if abs(d[u]) > abs(d[v]): u, v = v, u
            P[u] = lerp(P[u], P[v], d[u] / (d[u] - d[v])); d[u] = 0
        T = [t for t in T if max(d[list(t)]) > 0]; used = {}; [used.__setitem__((t[i], t[(i + 1) % 3]), 1) for t in T for i in range(3)]; return P, T, [(u, v) for (u, v) in used if (v, u) not in used and d[u] == 0 and d[v] == 0]

    def cast(self, polys, lvl, d=.34, mm=9.0):
        """前に重なる布の形（正面から見た多角形）。下の布の絵へ、ふちの影を描く"""
        self.casts.append(([np.asarray(q, float) for q in polys], lvl, d, mm))

    def shadows(self):
        """影の絵（正面から見た 1 mm 刻み）を、重なりの順ごとに作る"""
        import cv2
        out = []
        for polys, lvl, d, mm in self.casts:
            M = np.zeros((1240, 700), np.uint8); [cv2.fillPoly(M, [np.int32(np.round((q * [1, -1] + [350, 1560]) * 16))], 1, cv2.LINE_8, 4) for q in polys]; D = cv2.distanceTransform(1 - np.roll(M, (3, 1), (0, 1)), cv2.DIST_L2, 5); out.append((lvl, (d * np.clip(1 - D / mm, 0, 1) ** 1.3).astype(np.float32)))
        return out

    # ---- 格子の布
    def sheet(self, G, role, tag, paint=None, wrap=False, f=None, N=None, line=1.0, out=None, lip="", thick=2.2, deep=9.0, lining=None, scale=1.0, dim=1.0, hole=None, lvl=0, cast=0, soft=None):
        """格子 G (縦, 横, 3) を布にする。f があれば向きをその式から取る。lip は内へ折る縁（t 上, b 下, l 左, r 右）、lining は裏地の役、soft は面の向きをならす幅（縦と横のますの数）"""
        G = np.asarray(G, float); m, n = G.shape[:2]; F = grid_faces(m, n); P = G.reshape(-1, 3); Ng = vertex_normals(P, F); rim = []
        if hole is not None: P, F, rim = self.pierce(P, F, hole)
        if wrap: Q = Ng.reshape(m, n, 3); Q[:, 0] = Q[:, -1] = unit(Q[:, 0] + Q[:, -1]); Ng = Q.reshape(-1, 3)
        o = out if out is not None else (P - np.repeat(G.mean(1, keepdims=True), n, 1).reshape(-1, 3)) * [1, 1, .2]
        if (Ng * o).sum() < 0: F = [q[::-1] for q in F]; Ng = -Ng
        if f is not None: g = unit(grad(f, P)); Ng = unit(np.where((g * Ng).sum(-1, keepdims=True) > .82, g, Ng))
        if N is not None: Ng = np.asarray(N, float).reshape(-1, 3)
        mm = (max(np.median(np.linalg.norm(np.diff(G, axis=1), axis=2).sum(1)), 4.0), max(np.median(np.linalg.norm(np.diff(G, axis=0), axis=2).sum(0)), 4.0)); i = len(self.charts); self.charts.append(dict(G=G, N=Ng.reshape(m, n, 3), mm=mm, paint=paint, scale=scale, lvl=lvl))
        q, r = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m)); U = np.stack([i * 2 + q, r], -1).reshape(-1, 2)
        if soft: self.soft.append((len(self.V), m, n, soft))
        self.put(P, F, U, role, tag, Ng, line, dim)
        N3 = Ng.reshape(m, n, 3); G = P.reshape(m, n, 3)
        for k in lip:                                                # 縁の折り返し
            e, e2 = dict(t=(np.s_[0], np.s_[1]), b=(np.s_[-1], np.s_[-2]), l=(np.s_[:, 0], np.s_[:, 1]), r=(np.s_[:, -1], np.s_[:, -2]))[k]; a = G[e]; d = unit(G[e2] - a); b = a - N3[e] * thick + d * .6; L = np.stack([a, a - N3[e] * thick * .5 - d * .5, b, b + d * deep - N3[e] * .8]); Fl = grid_faces(4, len(a)); Nl = vertex_normals(L.reshape(-1, 3), Fl)
            if (Nl.reshape(4, -1, 3)[1] * -d).sum() < 0: Fl = [q[::-1] for q in Fl]
            self.put(L, Fl, np.tile([[-1.0, 0]], (len(a) * 4, 1)), role, tag, None, 0, .8)          # 縁の折り返しは表地（見返し）
        if rim:
            a, b = np.array(rim).T; N1 = Ng; A = np.concatenate([P[a], P[b], P[b] - N1[b] * thick * 1.6, P[a] - N1[a] * thick * 1.6]); k = len(a); self.put(A, [(i + k, i, i + 3 * k, i + 2 * k) for i in range(k)], np.tile([[-1.0, 0]], (4 * k, 1)), role, tag, None, 0, .8)
        if cast:                                                     # 前を向いた面の形で、下の布へ影を落とす
            q = P[np.array([k[:4] for k in F if len(k) == 4])]; ok = (q[..., 1].max(1) < 25) & (np.abs(np.cross(q[:, 1, ::2] - q[:, 0, ::2], q[:, 2, ::2] - q[:, 0, ::2])) > .5); self.cast(list(q[ok][..., ::2]), lvl, cast)
        if lining: self.put(P - Ng * thick, [q[::-1] for q in F], np.tile([[-1.0, 0]], (m * n, 1)), lining, tag, -Ng, 0, .86)
        return G

    # ---- 正面から見た形を切り抜いて載せる布（襟、ポケット、ネクタイ）
    def plate(self, poly, f, role, tag, lift=3.0, thick=3.0, puff=0.0, step=8.0, paint=None, place=None, line=1.0, puffw=16.0, scale=1.0, smooth=0, lvl=3, cast=.34):
        from mathutils.geometry import delaunay_2d_cdt
        from skimage.measure import points_in_poly
        P = np.array(poly, float)
        if smooth: P = spline(P, smooth, closed=True)[:-1]
        if cast: self.cast([P], lvl, cast)
        seg = []
        for a, b in zip(P, np.roll(P, -1, 0)): k = max(1, int(np.linalg.norm(b - a) / step)); seg += [lerp(a, b, i / k) for i in range(k)]
        B = np.array(seg); lo, hi = B.min(0), B.max(0); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)), -1).reshape(-1, 2); g = g[points_in_poly(g, B)]
        if len(g): g = g[np.min(np.linalg.norm(g[:, None] - B[None], axis=-1), 1) > step * .55]
        Q = np.vstack([B, g]); vs, _, F, *_ = delaunay_2d_cdt([tuple(q) for q in Q], [], [list(range(len(B)))], 1, 1e-6); vs = np.array([tuple(v) for v in vs]); e = np.min(np.linalg.norm(vs[:, None] - B[None], axis=-1), 1); h = lift + puff * smoothstep(0, puffw, e); put = place or (lambda x, z, l: press(x, z, f, l)); V = put(vs[:, 0], vs[:, 1], h); F = [tuple(q) for q in F]
        if np.mean([np.cross(V[q[1]] - V[q[0]], V[q[2]] - V[q[0]])[1] for q in F]) > 0: F = [q[::-1] for q in F]
        N = vertex_normals(V, F); mm = hi - lo; i = len(self.charts); r = [max(3, int(v / 6)) for v in mm[::-1]]; zz, xx = np.meshgrid(np.linspace(hi[1], lo[1], r[0]), np.linspace(lo[0], hi[0], r[1]), indexing="ij")
        self.charts.append(dict(G=np.stack([xx, 0 * xx, zz], -1), N=np.zeros(xx.shape + (3,)), mm=tuple(np.maximum(mm, 4)), paint=paint, scale=scale, lvl=lvl)); U = np.stack([i * 2 + (vs[:, 0] - lo[0]) / mm[0], (hi[1] - vs[:, 1]) / mm[1]], 1); self.put(V, F, U, role, tag, N, line)
        ix = [int(np.argmin(np.linalg.norm(vs - b, axis=1))) for b in B]; nb = len(B); T = np.vstack([V[ix], V[ix] + unit(N[ix] * [.4, 1, .4]) * -thick]); W = [(j, (j + 1) % nb, nb + (j + 1) % nb, nb + j) for j in range(nb)]; area = (B[:, 0] * np.roll(B[:, 1], -1) - B[:, 1] * np.roll(B[:, 0], -1)).sum()
        self.put(T, W if area < 0 else [w[::-1] for w in W], np.tile([[-1.0, 0]], (2 * nb, 1)), role, tag, None, 0, .82)

    def button(self, c, n, r, role, tag, h=2.6, holes=True):
        n = unit(np.asarray(n, float)); a = unit(np.cross(n, [0, 0, 1.0])); b = np.cross(n, a); t = np.linspace(0, 2 * np.pi, 16, endpoint=False); R = np.array([c + n * z + (a * np.cos(t)[:, None] + b * np.sin(t)[:, None]) * r * k for z, k in ((-.6, 1.0), (h * .7, 1.0), (h, .86), (h * .7, .66), (h * .7, .05))]); V = R.reshape(-1, 3); F = grid_faces(5, 16, wrap=True)
        N = vertex_normals(V, F); 
        if (N[32:48] @ n).sum() < 0: F = [q[::-1] for q in F]
        self.put(V, F, np.tile([[-1.0, 0]], (len(V), 1)), role, tag, None, .6, np.repeat([.7, 1.05, 1.1, .9, .82], 16))

    def cord(self, P, r, role, tag, n=8, flat=1.0, N=None, dim=1.0):
        P = np.asarray(P, float); T, S, Nn = frames(P, np.tile([0, -1.0, 0], (len(P), 1)) if N is None else N); a = np.linspace(0, 2 * np.pi, n + 1); r = np.broadcast_to(np.asarray(r, float), (len(P),)); G = P[:, None] + (S[:, None] * np.cos(a)[None, :, None] + Nn[:, None] * np.sin(a)[None, :, None] * flat) * r[:, None, None]
        F = grid_faces(len(P), n + 1); V = G.reshape(-1, 3); q = vertex_normals(V, F)
        if (q * (V - np.repeat(P, n + 1, 0))).sum() < 0: F = [k[::-1] for k in F]
        self.put(V, F, np.tile([[-1.0, 0]], (len(V), 1)), role, tag, None, .7, dim)

    # ---- 絵
    def paint(self, out):
        """型紙を 1 枚に並べ、濃淡を描く。RGB = 明るさ / 柄 / 光沢"""
        from PIL import Image
        import cv2
        pad = 5; area = sum(c["mm"][0] * c["mm"][1] * c["scale"] ** 2 for c in self.charts); D = min(1.7, ATLAS * .94 / np.sqrt(area))
        while True:
            sz = [(max(8, int(c["mm"][0] * c["scale"] * D)), max(8, int(c["mm"][1] * c["scale"] * D))) for c in self.charts]; od = sorted(range(len(sz)), key=lambda i: -sz[i][1]); x = y = pad; row = 0; pos = {}; ok = True; y += 16
            for i in od:
                w, h = sz[i]
                if x + w + pad > ATLAS: x = pad; y += row + 2 * pad; row = 0
                if y + h + pad > ATLAS or w + 2 * pad > ATLAS: ok = False; break
                pos[i] = (x, y); x += w + 2 * pad; row = max(row, h)
            if ok: break
            D *= .97
        A = np.zeros((ATLAS, ATLAS, 3), np.float32); A[..., 0] = .8; sha = self.shadows()
        for i, c in enumerate(self.charts):
            w, h = sz[i]; m, n = c["G"].shape[:2]; X, Y = np.meshgrid(np.linspace(0, n - 1, w), np.linspace(0, m - 1, h)); R = lambda a: cv2.remap(a.astype(np.float32), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR).astype(float); ch = Chart(R(c["G"]), R(c["N"]), c["mm"])
            if c["paint"]: c["paint"](ch)
            if c["lvl"] is not None:
                fr = smoothstep(30, -10, ch.P[..., 1]); a, b = (ch.P[..., 0] + 350).astype(np.float32), (1560 - ch.P[..., 2]).astype(np.float32); m = 0
                for l, S in sha:
                    if l > c["lvl"]: m = np.maximum(m, cv2.remap(S, a, b, cv2.INTER_LINEAR))
                ch.s *= 1 - m * fr
            x, y = pos[i]; im = np.stack([ch.s * .8, ch.p, ch.g], -1); im = cv2.copyMakeBorder(im.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REPLICATE); A[y - pad:y + h + pad, x - pad:x + w + pad] = im
        self.UV = [[(3.0 / ATLAS, 1 - 3.0 / ATLAS) if u < -.5 else ((pos[int(u + 1e-7) // 2][0] + .5 + (u - int(u + 1e-7) // 2 * 2) * (sz[int(u + 1e-7) // 2][0] - 1)) / ATLAS, 1 - (pos[int(u + 1e-7) // 2][1] + .5 + v * (sz[int(u + 1e-7) // 2][1] - 1)) / ATLAS) for u, v in f] for f in self.UV]
        Image.fromarray((np.clip(A, 0, 1) * 255 + .5).astype(np.uint8)).save(out); return D

    def finish(self, B):
        """重みを付け、左右をそろえたぶんを骨の位置へ戻し、m にそろえる"""
        from .rig import limit4
        from . import figure
        self.N = np.concatenate(self.Nl); W = {}; o = 0; n = len(self.V)
        for tag, c in self.vt:
            P = self.V[o:o + c]
            for k, v in weights(P + [0, YS, 0], tag).items(): W.setdefault(k, np.zeros(n))[o:o + c] += v
            o += c
        self.W = limit4(W); a = sum((v for k, v in self.W.items() if k.split("_")[0] in ("Shoulder", "UpperArm", "LowerArm", "Hand")), np.zeros(n)); P, self.N = figure.warp(self.V + [0, YS, 0], self.N, bust=self.bust, dual=self.dual, fa=self.fa); self.V = P * MM; self.V[:, 0] -= a * SHIFT * MM
        for o, m, n, k in self.soft:                                  # 体格の変形のあとで、肌の明暗が横じまにならないようにならす
            from scipy.ndimage import gaussian_filter
            self.N[o:o + m * n] = unit(gaussian_filter(self.N[o:o + m * n].reshape(m, n, 3), (*k, 0), mode=("nearest", "wrap", "nearest"))).reshape(-1, 3)
        return self


# ------------------------------------------------------------------ 重み（位置だけで決めるので、重なった布どうしが同じように動く）
def weights(P, tag):
    from .rig import chain, angular, SK
    x, y, z = P.T; n = len(P); one = np.ones(n); body = lambda: chain(z, [(1205, 70, "Chest", "Spine"), (1070, 55, "Spine", "Hips")]); W = {}
    if tag in ("body", "long"):
        W = body(); k = smoothstep(112, 176, np.abs(x)) * smoothstep(1340, 1400, z); s = np.where(x > 0, 1, 0)
        W = {q: v * (1 - k) for q, v in W.items()}
        for q, m in (("L", s), ("R", 1 - s)): W["Shoulder_" + q] = k * m * .45; W["UpperArm_" + q] = k * m * .55
        if tag == "long" and z.min() < 1060:
            a = np.degrees(np.arctan2(x / 1.35, -(y - YS))); h = W.pop("Hips", 0 * z)
            for q, v in angular(a, SK).items():
                for b, u in chain(z, [(1010, 60, "Hips", f"Skirt{q}1"), (880, 70, f"Skirt{q}1", f"Skirt{q}2"), (690, 80, f"Skirt{q}2", f"Skirt{q}3")]).items(): W[b] = W.get(b, 0) + h * v * u
    elif tag == "collar": k = smoothstep(1535, 1495, z); W = {"Chest": k, "Neck": 1 - k}
    elif tag[:3] == "arm":
        s = tag[3]; k = smoothstep(112, 176, np.abs(x)); k = np.maximum(k, smoothstep(1400, 1340, z)); up = smoothstep((SOLE - 500) * PX - 36, (SOLE - 500) * PX + 36, z); sh = .45 * smoothstep(1340, 1400, z); W = {"Chest": 1 - k, "Shoulder_" + s: k * sh, "UpperArm_" + s: k * (1 - sh) * up, "LowerArm_" + s: k * (1 - sh) * (1 - up)}
    elif tag[:4] == "bare":                                       # 布のない腕。手首で、手の部品と同じように手の骨へ移る
        W = weights(P, "arm" + tag[4]); s = tag[4]; k = smoothstep(1001, 979, z); W["Hand_" + s] = k * W["LowerArm_" + s]; W["LowerArm_" + s] = (1 - k) * W["LowerArm_" + s]
    elif tag[:5] == "rigid": W = weights(np.repeat(P.mean(0)[None], n, 0), "bare" + tag[5])          # 時計のように、曲がらない物
    elif tag == "hips" or tag[:3] == "leg":
        k = smoothstep(965, 840, z); s = smoothstep(-26, 26, x + 3) if tag == "hips" else (one if tag[3] == "L" else 0 * one); lo = smoothstep(505 + 48, 505 - 48, z); up = smoothstep(1010, 1075, z); W = {"Hips": (1 - k) * (1 - up), "Spine": up * (1 - k)}
        for q, m in (("L", s), ("R", 1 - s)): W["UpperLeg_" + q] = k * m * (1 - lo); W["LowerLeg_" + q] = k * m * lo
    elif tag[:4] == "shoe": s = tag[4]; W = chain(z, [(118, 26, "LowerLeg_" + s, "Foot_" + s)])
    else: raise ValueError(tag)
    return W


# ------------------------------------------------------------------ 体
BODY = [(1506, 0, 46, -30, 66, 2.4), (1490, 0, 74, -46, 77, 2.4), (1473, 0, 111, -60, 83, 2.4), (1452, 0, 138, -76, 88, 2.4), (1419, 0, 147, -94, 91, 2.4), (1372, 0, 145, -114, 92, 2.4), (1325, 0, 138, -123, 91, 2.4), (1278, 0, 128, -121, 86, 2.4), (1243, 0, 120, -113, 80, 2.4), (1208, 0, 113, -105, 75, 2.4), (1185, 0, 111, -102, 74, 2.4), (1150, 0, 113, -101, 78, 2.4), (1108, 0, 123, -103, 88, 2.4), (1056, 0, 135, -104, 96, 2.4),
        (985, 0, 144, -101, 101, 2.35), (930, 0, 145, -96, 102, 2.3), (870, 0, 141, -90, 98, 2.3), (820, 0, 134, -84, 92, 2.3)]      # 胴の断面。軍服の胴（uniform.TORSO）を、上着を着ても脇が埋まらない細さにしたもの
SLIM = {1278: 124, 1243: 112, 1208: 101, 1185: 98, 1150: 104, 1108: 119}                     # 腰を絞った時の半幅
LEG = [(1000, 66, 56, -66, 78, 2.2), (965, 68, 66, -80, 91, 2.2), (935, 70, 71, -89, 98, 2.2), (880, 70, 70, -85, 96, 2.1), (800, 71, 64, -76, 90, 2.0), (720, 72, 58, -66, 85, 1.95), (610, 73, 51, -54, 80, 1.9), (510, 74, 46.5, -46, 77, 1.85), (400, 74, 45, -40, 80, 1.85), (280, 74, 43, -36, 78, 1.85), (170, 74, 41.5, -38, 74, 1.85), (96, 74, 41.5, -47, 74, 1.85), (84, 74, 41.5, -49, 74, 1.85)]     # ズボン 1 本（前後の折り目のぶん、少しとがらせる）
HIPS = [(r if r[0] > 940 else None) for r in BODY]; HIPS = [r for r in HIPS if r] + [(930, 0, 144, -93, 101, 2.3), (900, 0, 140, -84, 96, 2.25), (870, 0, 130, -68, 86, 2.2), (845, 0, 112, -44, 66, 2.1)]      # ズボンの腰。下へ行くほど細くなって、両脚の間へもぐる


def torso(grow=0.0, extra=(), slim=False):
    return Form([(r[0], r[1], SLIM.get(r[0], r[2]) if slim else r[2], *r[3:]) for r in BODY if not extra or r[0] > max(e[0] for e in extra)] + list(extra), grow)


def leg(k, grow=0.0): return Form([(z, k * x - 6.0, w, f, b, e) for z, x, w, f, b, e in LEG], grow)
