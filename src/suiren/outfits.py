"""睡蓮の私服。三つ揃い、燕尾服、水着。仕立ての道具は tailor.py"""
import numpy as np
from .core import *
from .tailor import *

PI = np.pi
R_ = np.random.default_rng


# ------------------------------------------------------------------ 絵（しわ・縫い目）
def folds_sleeve(end, amp=1.0, crease=0.0, wrist=1.0, top=Arm.TOP):
    """袖。u: 0 = 内側、.25 = 前、.5 = 外、.75 = 後ろ。ひじの内側（前）へ集まるしわと、袖口のたまり"""
    V = lambda q: (q - top) / (end - top); e = V(500)
    def f(c):
        c.shade(smoothstep(V(400), V(320), c.v) * smoothstep(.30, .10, np.minimum(c.u, 1 - c.u)), .26 * amp); c.shade(np.exp(-((np.abs(c.P[..., 0]) - 142) / 2.0) ** 2) * (c.P[..., 2] > 1385) * (c.P[..., 1] < 60), .20); c.hem("bottom", 10, .18)
        for u0, v0, u1, v1, w, d in ((.06, e - .11, .36, e - .03, 26, .26), (.10, e - .01, .44, e + .015, 22, .30), (.04, e + .10, .33, e + .03, 24, .24), (.60, e - .06, .88, e + .02, 20, .16), (.14, V(330), .38, V(395), 26, .20), (.18, V(318), .44, V(350), 22, .16), (.62, V(330), .86, V(385), 22, .16)): c.fold([(u0, v0), ((u0 + u1) / 2, (v0 + v1) / 2 + .012), (u1, v1)], w, d * amp)
        for u0, v0, u1, v1, w, d in ((.12, .86, .40, .90, 15, .20), (.30, .93, .62, .91, 13, .18), (.58, .85, .86, .88, 13, .14)): c.fold([(u0, v0), ((u0 + u1) / 2, (v0 + v1) / 2 + .010), (u1, v1)], w, d * amp * wrist)
        c.line([(.735, .02), (.73, .5), (.72, 1)], .9, .22)
        if crease: c.line([(.25, .05), (.25, .95)], 1.0, crease)
    return f


def folds_leg(v_knee=.50, amp=1.0, crease=.16, stripe=0.0):
    """ズボン。u: 0 = 内股、.25 = 前（折り目）、.5 = 外"""
    def f(c):
        for u0, v0, u1, v1, w, d in ((.02, .09, .22, .14, 24, .22), (.02, .14, .18, .21, 22, .18), (.08, v_knee - .03, .34, v_knee - .015, 20, .20), (.12, v_knee + .02, .40, v_knee + .035, 20, .18), (.62, v_knee - .02, .90, v_knee + .02, 22, .20), (.08, .93, .36, .955, 16, .24), (.24, .975, .52, .955, 14, .20), (.60, .94, .90, .965, 15, .18)):
            c.fold([(u0, v0), ((u0 + u1) / 2, (v0 + v1) / 2 + .008), (u1, v1)], w, d * amp)
        if crease: c.line([(.25, .10), (.25, .97)], 1.3, crease); c.s *= 1 + .05 * smoothstep(.045, .0, np.abs(c.u - .235)) * smoothstep(.1, .2, c.v); c.line([(.75, .10), (.75, .97)], 1.3, crease)
        c.line([(.5, 0), (.5, 1)], .9, .22); c.hem("bottom", 8, .2)
        if stripe: c.p = np.maximum(c.p, smoothstep(stripe + .7, stripe - .3, np.abs(c.u - .505) * c.W)); c.g = np.maximum(c.g, c.p)
    return f


def stripes(f, pitch=17.0, w=.55, k=.55, body=False):
    """細い縦じま。body なら、布の端の形によらず、体のまわりの向きで測ってまっすぐ下ろす"""
    def g(c): f(c); X = np.arctan2(np.abs(c.P[..., 0]) / 1.3, -(c.P[..., 1] + 10)) * 124 if body else c.X; d = np.abs(np.mod(X, pitch) - pitch / 2); c.p = np.maximum(c.p, k * smoothstep(w + .8, w * .3, d))
    return g


# ------------------------------------------------------------------ 共通の部品
ARMF = lambda w, d, e=0.0: [Arm(1, w, d), Arm(-1, w, d)]
sgn = lambda s: "L" if s > 0 else "R"


NAPE = lambda g: [(1000, g), (1400, g), (1440, max(g, -1.5)), (1506, max(g, -1.5))]         # 首の後ろは肌が近いので、薄い服でも体から離す
def shirt_form(g=-7.0, slim=False): return fuse([torso(NAPE(g), slim=slim)] + ARMF(-4, -4), 26)


def sleeves(o, F, w, d, role, end=678, paint=None, tag="arm", start=Arm.TOP, lining=None, m=50, n=41):
    for s in (1, -1):
        A = Arm(s, w, d); py = np.linspace(start, end, m); t = -PI / 2 + 2 * PI * np.linspace(0, 1, n); G = A.pt(py[:, None] + 0 * t, t[None] + 0 * py[:, None]); G = shoulder(G, F, 0, "arm")
        C = A.pt(py[:, None] + 0 * t, 0 * t[None] + 0 * py[:, None]); ax = np.stack([np.interp(py, A.PY, A.C[:, i]) for i in range(3)], 1)[:, None]; o.sheet(G, role, tag + sgn(s), paint or folds_sleeve(end), True, F, out=(G - ax).reshape(-1, 3), lip="b", lining=lining and None)


def cuffs(o, w, d, role="shirt", py=(664, 692), button="metal", dbl=False):
    for s in (1, -1):
        A = Arm(s, w, d); q = np.linspace(py[0], py[1], 5); t = -PI / 2 + 2 * PI * np.linspace(0, 1, 37); G = A.pt(q[:, None] + 0 * t, t[None] + 0 * q[:, None]); ax = np.stack([np.interp(q, A.PY, A.C[:, i]) for i in range(3)], 1)[:, None]
        o.sheet(G, role, "arm" + sgn(s), lambda c: (c.hem("top", 5, .22), c.stitch([(0, .82), (1, .82)], .16), c.stitch([(0, .16), (1, .16)], .12)), True, out=(G - ax).reshape(-1, 3), lip="tb", thick=2.6)
        c = A.pt(np.array([lerp(*py, .5)]), np.array([.62 * PI if s else 0]))[0]; o.button(c, (c - ax[2, 0]) * [1, 1, 0], 4.6, button, "arm" + sgn(s), 2.4)


def trousers(o, role="main", paint=None, grow=0.0, zw=1094, belt=None, tone=None, hem=84, stripe=0.0):
    hip = Form(HIPS, -4.5 + grow); L = [leg(1, grow), leg(-1, grow)]; F = fuse([hip] + L, 14, False); t = np.linspace(-PI, PI, 65)
    z = np.concatenate([np.linspace(zw, 960, 12), np.linspace(945, 850, 12)]); G = hip.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]); s = 3.0 * smoothstep(938, 916, z)[:, None]; G = lerp(G, settle(G, lambda P: F(P) + s, 0, lim=30), smoothstep(1030, 1000, z)[:, None, None])
    def ph(c):
        for u0, v0, u1, v1 in ((.40, .46, .47, .60), (.60, .46, .53, .60)): c.fold([(u0, v0), ((u0 + u1) / 2, (v0 + v1) / 2 + .02), (u1, v1)], 16, .20, -1 if u0 < .5 else 1)
        c.line([(.505, .02), (.505, .55), (.5, .66), (.5, 1)], 1.0, .26); [c.line([(a, .10), (b, .38)], 1.0, .28) for a, b in ((.335, .285), (.665, .715))]; c.line([(0, .1), (0, .8)], 1, .2)
        if stripe: c.p = np.maximum(c.p, smoothstep(stripe + .7, stripe - .3, np.abs(np.abs(c.u - .5) - .25) * c.W)); c.g = np.maximum(c.g, c.p)
    o.sheet(G, role, "hips", ph if tone is None else tone(ph), True, F)
    for s, l in zip((1, -1), L):
        z = np.linspace(955, hem, 54); u = np.linspace(0, 1, 41); t = (-PI / 2 + 2 * PI * u) * s; G = l.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]); G[:, :, 1] -= 5 * np.exp(-((z - hem - 16) / 20) ** 2)[:, None] * (np.cos(t) > 0) * np.cos(t); dn = 3.0 * smoothstep(922, 946, z)[:, None]; G = lerp(G, settle(G, lambda P: F(P) + dn, 0, lim=30), smoothstep(780, 830, z)[:, None, None]); ax = G.mean(1, keepdims=True); o.sheet(G, role, "leg" + sgn(s), paint or folds_leg(), True, F, out=(G - ax).reshape(-1, 3), lip="b")
    if belt:
        z = np.array([1093, 1089, 1067, 1063.0]); t = np.linspace(-PI, PI, 73); b = torso(-1.5 + grow); G = b.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]); G[[0, -1]] = lerp(G[[0, -1]], G[[0, -1]] * [.97, .97, 1], 1); o.sheet(G, belt, "body", lambda c: (c.stitch([(0, .2), (1, .2)], .3), c.stitch([(0, .8), (1, .8)], .3)), True, None)
        c = press(np.array(0.0), np.array(1078.0), b, 1.5); q = np.array([(-19, 13), (19, 13), (19, -13), (-19, -13)]); P = resample(np.array([c + [a, 0, d] for a, d in list(q) + [q[0]]]), 33); o.cord(P, 2.6, "metal", "body", flat=.8); o.cord(np.array([c + [-4, -2.5, 0], c + [17, -2.5, 0]]), 1.7, "metal", "body")
    return F


SHOE = [(150, 25, -24, 70), (128, 28, -28, 71), (106, 30, -40, 73), (88, 32.5, -64, 77), (72, 35, -94, 81), (56, 37.5, -120, 84), (42, 39.5, -139, 86.5), (30, 40.5, -150, 87.5), (21, 40.5, -154, 88), (17, 39, -151, 86)]


def shoes(o, role="leather", high=0, cap=True, cut=None, point=.10):
    """革靴。high を大きくすると足首の上まで覆う。cut を渡すと、その線（点 → 正なら残す）ではき口を切る"""
    rows = SHOE if not high else [(high, 31, -24, 62), (lerp(high, 150, .5), 28, -23, 66)] + SHOE
    for s in (1, -1):
        cx = s * 73.0 - 6; F = Form([(z, cx, w, f, b, 2.15) for z, w, f, b in rows]); z = np.concatenate([np.linspace(rows[0][0], 60, 12 + high // 30), np.linspace(54, 17, 11)]); t = -PI / 2 * s + 2 * PI * s * np.linspace(0, 1, 49); G = F.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None])
        fr = smoothstep(-20, -120, G[..., 1]); G[..., 0] = cx + (G[..., 0] - cx) * (1 - point * smoothstep(-90 + 90 * (point - .1), -150, G[..., 1])); toe = 4 * smoothstep(-110, -152, G[..., 1]); G[..., 2] += toe * smoothstep(60, 17, G[..., 2])
        def ps(c):
            y, zz = c.P[..., 1], c.P[..., 2]; c.g += .55 * smoothstep(-105, -140, y) * np.exp(-((zz - 46) / 11) ** 2) + .35 * np.exp(-((zz - 52) / 9) ** 2) * smoothstep(30, 70, y); c.shade(smoothstep(27, 18, zz), .35)
            if cap: d = np.abs(y + 112 - .10 * (zz - 40)); c.s *= 1 - .45 * smoothstep(1.8, .8, d) * (zz < 78); c.s *= 1 - .25 * smoothstep(1.5, .6, np.abs(d - 4))
            q = np.abs(y - lerp(-44, 34, smoothstep(26, 96, zz))); c.s *= 1 - .4 * smoothstep(1.7, .7, q) * (zz < 110)
        o.sheet(G, role, "shoe" + sgn(s), ps, True, None, hole=cut)
        a = np.linspace(0, 2 * PI, 41)
        for y0, y1, z0, z1, w in ((-157, -18, 4, 19, 1.02), (26, 91, 0, 25, .90)):
            sec = lambda zz, e: np.stack([cx + np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .95 * 40.5 * w * e, (y0 + y1) / 2 - np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .95 * (y1 - y0) / 2 * e, zz + (3.5 * smoothstep(-110, -155, (y0 + y1) / 2 - np.cos(a) * (y1 - y0) / 2) if y0 < -100 else 0 * a)], 1); G = np.array([sec(z0, .05), sec(z0, .96), sec(z0 + 2, 1), sec(z1, 1), sec(z1 + 1, .5)]); G[..., 0] = cx + (G[..., 0] - cx) * (1 - (point - .10) * smoothstep(-90 + 90 * (point - .1), -150, G[..., 1])); o.sheet(G, "sole", "shoe" + sgn(s), None, True, None, out=((G - G.mean((0, 1))) * [1, 1, 3]).reshape(-1, 3))


# ---- 首まわり
NECK = np.array([0, 20.0, 0])                              # 首の中心（YS を足す前）


def loop(cp, n=65):
    """左半分の点（前→後ろ）を左右対称にして、前の左端から後ろを回って右端までの線にする"""
    q = spline(np.array(cp, float), (n + 1) // 2); return np.vstack([q, (q[:-1] * [-1, 1, 1])[::-1]])


def shirt_collar(o, F, role="shirt", spread=0.0, h=0.0, open_=6.0, point=1.0):
    """台襟つきのシャツの襟。首に沿って立ち、上で外へ折れて、前は左右の羽になる"""
    fold = loop([(open_, -37, 1498 + h), (29, -31, 1505 + h), (49, 2, 1518 + h), (46, 42, 1531 + h), (24, 65, 1538 + h), (0, 70, 1540 + h)]); base = loop([(open_ - 2, -37, 1470), (32, -30, 1472), (54, 2, 1480), (51, 46, 1488), (26, 72, 1491), (0, 78, 1492)])
    out = loop([(open_ + 25 + spread, -60, lerp(1470, 1434, point)), (45 + spread * .5, -47, 1458), (61, 0, 1482), (55, 48, 1492), (29, 74, 1496), (0, 80, 1497)]); q = np.array([.02, .15, .35, .6, .85, 1.0])[:, None, None]; B = lerp(fold[None], out[None], q); B += unit((B - NECK) * [1, 1, 0]) * (np.sin(PI * q) * 1.6)
    B = clear(B, F, 3.0); I = lerp(base[None], fold[None], np.array([0, .4, .8, .97])[:, None, None]); G = np.concatenate([I, B])
    N = vertex_normals(G.reshape(-1, 3), grid_faces(len(G), G.shape[1])); o.sheet(G, role, "collar", lambda c: (c.shade((c.v < .42) * 1.0, .16), c.stitch([(.012, .95), (.988, .95)], .16), c.shade(smoothstep(.40, .46, c.v) * smoothstep(.54, .46, c.v), .06)), out=np.concatenate([(NECK + [0, 0, 1500] - I).reshape(-1, 3) * [1, 1, 0], ((B - NECK) * [1, 1, 0] + [0, 0, 40]).reshape(-1, 3)]), lip="blr", thick=2.0, deep=5, lvl=2, cast=.30)


def shirt_front(o, F, role="shirt", placket=True, buttons="shirt", wide=1.25, bib=False, z0=1076, full=False, paint=None):
    """シャツの身ごろ。上着の下では見える前だけを作る"""
    T = torso(NAPE(-7)); t = np.linspace(-PI, PI, 73) if full else np.linspace(-wide, wide, 41); z = np.linspace(1494, z0, 50); G = shoulder(T.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]), F)
    def p(c):
        x, zz = c.P[..., 0], c.P[..., 2]
        if placket and not bib: c.s *= 1 - .22 * smoothstep(1.4, .5, np.abs(np.abs(x) - 13)) * (c.P[..., 1] < 0)
        if bib: k = (np.abs(x) < 62) & (zz > 1190); c.s *= 1 - .20 * k * smoothstep(1.4, .4, np.abs(np.mod(np.abs(x) + 1, 9) - 4.5) * 1.0); c.s *= 1 - .2 * smoothstep(1.6, .5, np.abs(np.abs(x) - 62)) * (zz > 1190)
        if full:
            for u0, v0, u1, v1, w, d in ((.315, .22, .40, .30, 26, .22), (.685, .22, .60, .30, 26, .22), (.30, .32, .37, .42, 24, .18), (.70, .32, .63, .42, 24, .18), (.34, .90, .41, .74, 20, .16), (.66, .90, .59, .74, 20, .16), (.07, .30, .16, .24, 26, .18), (.93, .30, .84, .24, 26, .18), (.10, .88, .06, .66, 26, .16), (.90, .88, .94, .66, 26, .16)): c.fold([(u0, v0), ((u0 + u1) / 2, (v0 + v1) / 2 + .01), (u1, v1)], w, d, 1 if u0 < .5 else -1)
        if paint: paint(c)
    o.sheet(G, role, "body", p, full, F)
    if buttons:
        for zz in (np.arange(1445, 1130, -62) if not bib else (1420, 1350, 1280)): c = press(np.array(0.0), np.array(float(zz)), F, 0.6); o.button(c, grad(F, c), 4.4, buttons, "body", 2.0)


def tie(o, F, role="accent", z1=1262, stripe=False, w=1.0, lift=5.0):
    """ベストの下へ入れるネクタイ。下ほど薄くして、ベストの前から出ないようにする"""
    blade = [(-9, 1458), (9, 1458), (16 * w, 1400), (24 * w, 1310), (26 * w, z1), (-26 * w, z1), (-24 * w, 1310), (-16 * w, 1400)]
    def p(c):
        x, zz = c.P[..., 0], c.P[..., 2]; c.fold([(.40, .06), (.44, .16), (.42, .30)], 12, .24); c.shade(smoothstep(.06, 0, c.v), .4); c.g += .25 * np.exp(-((x + 6) / 7) ** 2)
        if stripe: c.p = np.maximum(c.p, smoothstep(2.4, 1.4, np.abs(np.mod(zz + x * .85, 34) - 17)))
        else: c.p = np.maximum(c.p, .8 * smoothstep(1.9, 1.0, np.hypot(np.mod(x + np.floor(zz / 13) % 2 * 6.5, 13) - 6.5, np.mod(zz, 13) - 6.5)))
    o.plate(blade, F, role, "body", 0, 2, 0, 7, p, lvl=1, place=lambda x, z, l: press(x, z, F, .4 + (lift + 2) * smoothstep(1296, 1370, z) * (.55 + .45 * smoothstep(30, 0, np.abs(x))))); knot = [(-17, 1486), (17, 1486), (11.5, 1456), (8, 1450), (-8, 1450), (-11.5, 1456)]
    o.plate(knot, F, role, "body", lift + 4, 7, 7.0, 5, lambda c: (c.fold([(.30, .02), (.38, .5), (.42, .96)], 10, .22), c.shade(smoothstep(.85, 1, c.v), .2)), puffw=10, lvl=2, place=lambda x, z, l: np.stack([x, -43 - l * .8 - (1486 - z) * .74 + np.abs(x) * .12, z], -1))


def bow(o, role="shirt", y=-65, z=1473, w=46, h=16):
    for s in (1, -1): o.plate([(s * a, z + b) for a, b in ((4, 6), (18, 10), (w * .8, h), (w, h * .72), (w * .985, -h * .74), (w * .8, -h), (18, -10), (4, -6))], None, role, "collar", 0, 6, 8, 5, lambda c, s=s: [c.fold([(.02 if s > 0 else .98, .5 + a * .1), (.3 if s > 0 else .7, .5 + a * .5), (.55 if s > 0 else .45, .5 + a * .7)], 9, .26, 1 if a > 0 else -1) for a in (-.6, .1, .7)], puffw=11, cast=.42, place=lambda x, q, l: np.stack([x, y - l + np.abs(x) * .14, q], -1))
    o.plate([(-7, z + 8), (7, z + 8), (6, z - 8), (-6, z - 8)], None, role, "collar", 6, 7, 5, 4, lambda c: c.fold([(.4, 0), (.45, .5), (.4, 1)], 6, .2), puffw=6, place=lambda x, q, l: np.stack([x, np.full_like(x, y - 1.0) - l, q], -1))


# ---- 上着
ROLL = [(1494, 61), (1460, 57), (1400, 45), (1300, 23), (1210, 2), (1168, -13), (1130, -14), (1060, -11), (980, 0), (925, 18), (895, 48), (880, 92), (868, 125)]


def front_panels(o, T, F, role, edge, zt=1494, zb=868, tag="body", paint=None, lining="lining", m=56, n=40, hem=None, back=PI, hole=None, off=(0.0, -2.2), f=True, wave=None):
    """前あきの身ごろ。edge(z) は前の縁の横位置。左身ごろ（本人の左）が上に重なる。hem(向き 0〜1) で裾の高さを変えられる"""
    for s, dz in zip((1, -1), off):
        q = np.linspace(0, 1, n); qe = q ** 1.15; v = np.linspace(0, 1, m); Z = np.stack([lerp(zt, hem(k) if hem else zb, v) for k in q], 1); te = T.side(Z, edge(Z)); t = te + (back - te) * qe[None]; G = T.pt(Z, t); G[..., 0] *= s
        if wave is not None: G = wave(G, t, s)
        else:
            G = shoulder(G, F, dz * (1 - .8 * smoothstep(.75, 1, q))[None])
            if dz < 0: G[:, -1, 0] = -4.0 * s; G[:, -1, 1] -= .6        # 背中心は、下になる方を少し重ねる
        o.sheet(G, role, tag, paint and (lambda c, s=s: paint(c, s)), False, F if f and wave is None else None, lip="lb", lining=lining, hole=hole, lvl=3, out=((G - np.array([0, 10, 0])) * [1, 1, 0]).reshape(-1, 3))


def folds_front(amp=1.0, button=1165, waist=True):
    """上着の身ごろ。u: 0 = 前の縁、1 = 背中心"""
    def f(c, s=1):
        zt, zb = c.P[0, :, 2].max(), c.P[-1, :, 2].min(); V = lambda z: (zt - z) / (zt - zb); k = 1
        for u0, z0, u1, z1, w, d in ((.42, 1385, .30, 1310, 28, .24), (.46, 1350, .36, 1270, 26, .20), (.62, 1385, .72, 1300, 28, .20), (.05, button + 2, .24, button + 40, 24, .20), (.05, button - 6, .26, button - 34, 24, .18), (.30, 1215, .46, 1190, 22, .16), (.70, 1200, .92, 1175, 26, .16), (.55, 1130, .60, 1010, 30, .12)):
            if z1 > zb: c.fold([(u0, V(z0)), ((u0 + u1) / 2, V((z0 + z1) / 2) + .01), (u1, V(z1))], w, d * amp)
        c.line([(.40, V(1360)), (.37, V(1180)), (.36, V(max(zb, 1000)))], .9, .22); c.line([(.60, V(1370)), (.63, V(1180)), (.62, V(max(zb, 900)))], .9, .22); c.shade(smoothstep(.991, .997, c.u), .22); c.hem("bottom", 9, .16); c.hem("left", 3, .12)
    return f


def lapels(o, F, kind="notch", role="main", zb=1172, paint=None, width=1.0, lift=4.0, roll=ROLL):
    """下襟。正面から見た形を切り抜いて、身ごろの上へ載せる。縁を低く、中を高くして、折り返しの厚みを見せる"""
    x = curve(*zip(*sorted(roll))); zz = np.linspace(1462, zb, 16); f = np.linspace(0, 1, 5)
    tip = dict(notch=[(66, 1448), (100, 1430), (106, 1417)], peak=[(72, 1442), (90, 1434), (125, 1452), (121, 1430)], shawl=[(88, 1448), (97, 1422)])[kind]; w = dict(notch=[60, 55, 45, 30, 0], peak=[72, 62, 48, 31, 0], shawl=[52, 54, 48, 33, 0])[kind]; q = lerp(tip[-1][1] - 26, zb, f)
    for s, l in ((1, lift + .6), (-1, lift - 1.2)):
        P = [(s * (x(z) - 3.5), z) for z in zz]; O = spline(np.array(tip[-1:] + [(x(b) - 3 * (a == 0) + a * width, b) for a, b in zip(w, q)], float), 22); P = P + [(s * a, b) for a, b in O[::-1][1:-1]] + [(s * a, b) for a, b in tip[::-1]]
        o.plate(P, F, role, "body", l, 4.0, 2.6, 8, lvl=5, paint=paint or (lambda c: (c.stitch([(0, 0), (0, 1)], 0), c.shade(smoothstep(.0, .06, c.v) * 0, 0))), puffw=20)


def coat_collar(o, F, kind="notch", role="main", h=0.0, wide=0.0, paint=None):
    """上襟。首の後ろで立ち、外へ折れて、前は下襟の上端まで来る"""
    fold = loop([(54, -60, 1455), (60, -36, 1476 + h * .3), (64, 4, 1503 + h * .8), (58, 48, 1520 + h), (31, 76, 1527 + h), (0, 83, 1529 + h)]); base = loop([(52, -58, 1450), (58, -34, 1464), (62, 4, 1478), (56, 48, 1486), (30, 74, 1489), (0, 82, 1490)])
    e = dict(notch=[(81, -88, 1447), (89, -58, 1464)], peak=[(76, -88, 1443), (88, -58, 1463)], shawl=[(86, -88, 1450), (91, -58, 1464)])[kind]; w = wide; out = loop([(e[0][0] + w * .5, e[0][1], e[0][2] - w * .5), (e[1][0] + w, e[1][1], e[1][2] - w * .4), (88 + w, 4, 1484 - w * .3), (71 + w * .6, 60, 1484 - w * .8), (37, 89, 1482 - w), (0, 95, 1481 - w)])
    q = np.array([.02, .14, .35, .6, .85, 1.0])[:, None, None]; B = lerp(fold[None], out[None], q) ; B += unit((B - NECK) * [1, 1, 0]) * (np.sin(PI * q) * 1.6) + np.array([0, 0, 2.0]) * np.sin(PI * q); B = clear(B, F, 5.2); I = lerp(base[None], fold[None], np.array([0, .4, .8, .97])[:, None, None]); G = np.concatenate([I, B])
    o.sheet(G, role, "body", paint or (lambda c: (c.shade((c.v < .36) * 1.0, .24), c.stitch([(.01, .95), (.99, .95)], .12))), out=np.concatenate([(NECK + [0, 0, 1500] - I).reshape(-1, 3) * [1, 1, 0], ((B - NECK) * [1, 1, 0] + [0, 0, 60]).reshape(-1, 3)]), lip="blr", thick=2.6, deep=6, lvl=6, cast=.30)


def flap(o, F, x, z, w, h, role="main", tag="body", slant=0.0, lift=2.4, paint=None, lvl=4):
    for s in (1, -1): o.plate([(s * (x - w / 2), z + slant * .5), (s * (x + w / 2), z - slant * .5), (s * (x + w / 2 + 1), z - slant * .5 - h * .8), (s * (x + w / 2 - 5), z - slant * .5 - h), (s * (x - w / 2 + 5), z + slant * .5 - h), (s * (x - w / 2 - 1), z + slant * .5 - h * .8)], F, role, tag, lift, 3.4, .8, 8, lvl=lvl, paint=paint or (lambda c: (c.hem("top", 4, .25), c.stitch([(.03, .9), (.97, .9)], .14))))


def breast(o, F, role="main", square=None, x=88, z=1330):
    o.plate([(x - 31, z - 4), (x + 27, z + 6), (x + 28, z - 11), (x - 30, z - 21)], F, role, "body", 2.2, 3, .6, 7, lambda c: c.hem("top", 3, .3), lvl=5)
    if square: o.plate([(x - 25, z - 6), (x - 23, z + 8), (x - 12, z + 23), (x - 5, z + 12), (x + 4, z + 27), (x + 10, z + 13), (x + 21, z + 20), (x + 23, z + 2)], F, square, "body", 1.6, 2, 2.4, 5, lvl=4, paint=lambda c: [c.fold([(a, .98), (b, .5), (b + .02, .1)], 7, .22) for a, b in ((.3, .24), (.5, .5), (.7, .78))], puffw=7)


def vest(o, role="sub", F=None, vz=1296, buttons=5, paint=None, back="lining", grow=-1.5, open_shoulder=False, wide=1.75, lapel=None, bz="metal", zl=1082, flare=0.0):
    """ベスト。open_shoulder のときは袖ぐりをくり抜いて、上着なしで着られる形にする"""
    T = torso([(1000, grow + flare), (1062, grow + flare), (1120, grow)] + NAPE(grow)[1:]); F = F or T; ed = curve(*zip(*sorted([(1494, 60), (1450, 54), (1400, 39), (1340, 18), (vz, -3), (vz - 24, -11), (1200, -13), (1100, -13), (1066, -5), (1046, 10), (1024, 30)]))); hem = lambda q: np.interp(q, [0, .38, 1], [1024, 1054, 1052])
    ph = (lambda P: np.where(P[:, 2] > 1290, (np.hypot((np.abs(P[:, 0]) - 176) / 1.0, (P[:, 2] - 1404) / 1.42) - 53) * 1.0, 50.0)) if open_shoulder else None; f = paint or folds_front(.8, 1200)
    for s, dz in ((1, 0.0), (-1, -1.8)):
        q = np.linspace(0, 1, 44 if open_shoulder else 26); v = np.linspace(0, 1, 52); Z = np.stack([lerp(1494, hem(k), v) for k in q], 1); te = T.side(Z, ed(Z)); t = te + ((PI if open_shoulder else wide) - te) * q[None] ** 1.1; G = T.pt(Z, t); G[..., 0] *= s; G = shoulder(G, F, dz * (1 - .8 * smoothstep(.75, 1, q))[None]) + np.array([0, 1.0, 0]) * -dz * smoothstep(.5, .1, q)[None, :, None]
        if open_shoulder: G[:, -1, 0] = -3.0 * s; G[:, -1, 1] -= .8                  # 背中心は左右を重ねて、間から下のシャツを見せない
        o.sheet(G, role, "body", lambda c, s=s: f(c, s), False, F, lip="lb", lvl=1, hole=ph, lining="lining" if open_shoulder else None, out=((G - np.array([0, 10, 0])) * [1, 1, 0]).reshape(-1, 3))
    for zz in np.linspace(vz - 30, zl, buttons): c = press(np.array(0.0), np.array(zz), F, 1.0); o.button(c, grad(F, c), 6.0, bz, "body", 3.0)
    flap(o, F, 72, 1128, 58, 13, role, slant=8, lift=1.4, lvl=2)
    return F


# ================================================================== 服
def suit(o):
    """三つ揃い"""
    S = shirt_form(); shirt_front(o, S, wide=1.0, buttons=None); shirt_collar(o, S, spread=4); cuffs(o, 1.5, 1.5); tie(o, S); st = stripes
    vest(o, "main", grow=-2.0, vz=1310, buttons=2, zl=1250, paint=lambda c, s: st(lambda q: folds_front(.8, 1200)(q, s), body=True)(c)); trousers(o, "main", stripes(folds_leg()), belt=None, tone=stripes); shoes(o)
    T = torso(3.5, [(985, 0, 147, -107, 106, 2.4), (920, 0, 152, -106, 111, 2.4), (850, 0, 156, -105, 114, 2.4)]); F = fuse([T] + ARMF(3, 3), 34); ed = curve(*zip(*sorted(ROLL))); front_panels(o, T, F, "main", ed, paint=lambda c, s: stripes(lambda q: folds_front()(q, s), body=True)(c)); sleeves(o, F, 2.5, 2.5, "main", 676, stripes(folds_sleeve(676)))
    lapels(o, F, "notch", paint=stripes(lambda c: c.stitch([(.9, .12), (.95, .3)], .1))); coat_collar(o, F, "notch"); flap(o, F, 92, 1046, 66, 25, slant=9); breast(o, F, "main", "accent")
    for z, k in ((1166, 1), (1096, 1)): c = press(np.array(1.0), np.array(float(z)), F, 1.2); o.button(c, grad(F, c), 8.6, "metal", "body", 3.2)
    return dict(F=F)


def tails(o):
    """燕尾服。前は腰まで、後ろは膝の裏まで 2 枚の尾が下がる"""
    S = shirt_form(); shirt_front(o, S, wide=1.0, bib=True, buttons="metal"); cuffs(o, 1.5, 1.5, "shirt"); bow(o, "shirt"); ring = np.array([np.stack([np.sin(a) * w, 19 - np.cos(a) * d, z + 6 * (1 - np.cos(a)) * (z > 1500)], 1) for a in [np.linspace(0, 2 * PI, 61)] for z, w, d in ((1470, 58, 56), (1486, 53, 52), (1506, 50, 50), (1522, 49, 49))]); o.sheet(ring, "shirt", "collar", lambda c: c.stitch([(0, .12), (1, .12)], .14), True, None, lip="t", out=((ring - np.array([0, 19, 1500.0])) * [1, 1, 0]).reshape(-1, 3))
    for s in (1, -1): o.plate([(s * 2, 1524), (s * 26, 1524), (s * 20, 1505), (s * 3, 1498)], None, "shirt", "collar", 0, 2, 1.5, 5, puffw=6, place=lambda x, z, l: np.stack([x, 19 - np.sqrt(np.maximum(54.0 ** 2 - x ** 2, 0)) - l - (1524 - z) * .32, z], -1))
    vest(o, "sub", grow=-2.0, vz=1250, buttons=3, bz="sub", flare=4.0); trousers(o, "main", folds_leg(stripe=9.0), stripe=9.0); shoes(o)
    ext = [(985, 0, 147, -98, 108, 2.3), (900, 0, 152, -84, 116, 2.25), (800, 0, 150, -70, 124, 2.2), (680, 0, 146, -54, 132, 2.2), (560, 0, 140, -40, 138, 2.2), (470, 0, 134, -30, 142, 2.2)]; T = torso(3.5, ext); F = fuse([T] + ARMF(2.5, 2.5), 34)
    ed = curve(*zip(*sorted([(1494, 61), (1460, 57), (1400, 47), (1300, 31), (1210, 19), (1150, 15), (1090, 22), (1050, 60)])));  hem = lambda q: float(np.interp(q, [0, .16, .30, .38, .44, .52, .64, .80, .97, 1], [1082, 1070, 1052, 1030, 960, 830, 660, 540, 482, 480]))
    front_panels(o, T, F, "main", ed, paint=lambda c, s: folds_front(.9, 1150)(c, s), hem=hem, tag="long", m=70, n=46, off=(0, 0)); sleeves(o, F, 2.5, 2.5, "main", 676)
    roll = [(1494, 61), (1460, 57), (1400, 47), (1300, 31), (1210, 19), (1150, 15), (1120, 17)]; lapels(o, F, "peak", "satin", 1130, lambda c: c.__setattr__("g", c.g + .5 * np.exp(-((c.u - .55) / .22) ** 2)), roll=roll); coat_collar(o, F, "peak")
    for z in (1180, 1140, 1100):
        for s in (1, -1): c = press(np.array(s * (50 - (1180 - z) * .10)), np.array(float(z)), F, 1.2); o.button(c, grad(F, c), 7.4, "metal", "body", 3.2)
    breast(o, F, "main", "shirt", 92, 1336)
    return dict(F=F)


def to_neck(G, t, r=0.0):
    """身ごろの上端を、立ち襟の内側まで S 字の斜面でつなぐ（おじぎをしても、襟ぐりの奥がのぞかない）"""
    R = np.stack([np.sin(t) * (45 + r), 22 - np.cos(t) * (42 + r), 0 * t + 1507], 1); q = np.linspace(1, 0, 15)[:-1, None, None]; h = 1507 - G[0, :, 2:]
    D = (G[0] - G[2]) / np.maximum(G[0] - G[2], 1e-6)[:, 2:] * h; n = np.linalg.norm(D[:, :2], axis=1, keepdims=True); D *= np.minimum(1, 1.6 * np.linalg.norm((R - G[0])[:, :2], axis=1, keepdims=True) / np.maximum(n, 1e-6))          # 始まりは身ごろの傾き、終わりは首に沿う向き
    N = G[0] * (2 * q ** 3 - 3 * q ** 2 + 1) + D * (q ** 3 - 2 * q ** 2 + q) + R * (3 * q ** 2 - 2 * q ** 3); N[..., 2] = lerp(G[0][None, :, 2], 1507, q[..., 0]); return np.concatenate([N, G])


# ---- 腕と脚（半袖や水着のように、布で隠れない服で使う）
BARE = [(955, 70, 67, -81, 90, 2.15), (880, 70, 69, -83, 93, 2.1), (800, 71, 65, -77, 88, 2.1), (720, 72, 60, -67, 81, 2.1), (640, 73, 54, -59, 72, 2.1), (565, 73.5, 47.5, -53, 60, 2.1), (520, 74, 45, -51, 53, 2.1), (480, 74, 43.5, -47, 51, 2.1), (440, 74.5, 44, -39, 59, 2.05), (390, 75.5, 47.5, -33, 70, 2.0), (345, 76, 47, -31, 73, 2.0), (290, 75.5, 41, -28, 68, 2.0), (230, 74.5, 32.5, -25, 59, 2.0), (175, 73.5, 28, -23, 54, 2.0), (138, 73, 26.5, -24, 54, 2.05), (112, 73, 27, -30, 59, 2.1), (94, 73, 28.5, -50, 70, 2.1), (80, 73, 32, -77.5, 78.5, 2.1), (66, 73, 34.5, -101, 81.5, 2.15), (44, 73, 37, -133, 84, 2.15)]
ARMW = [(240, -1), (330, .5), (400, 0), (470, -3), (510, -4), (560, -1.5), (620, -3.5), (660, -6.5), (686, -7.0), (691, -9.5)]; ARMD = [(240, -4), (330, -1.5), (400, -2.5), (470, -5), (510, -5), (560, -2), (620, -6.5), (660, -9.5), (686, -9.0), (691, -11.5)]          # 二の腕からひじ、手首へ細くする。最後は手の部品の中へ入れる


def bare_arms(o, S, band="metal"):
    """肩から手首までの腕。手首の先は手の部品へつながるので、手首の飾りで継ぎ目を覆う"""
    B = torso(NAPE(-8.5))
    for s in (1, -1):
        A = Arm(s, ARMW, ARMD); py = np.linspace(Arm.TOP, 691, 66); t = -PI / 2 + 2 * PI * np.linspace(0, 1, 41); sh = lambda q: np.stack([s * 8.0 * smoothstep(600, 692, q), -1.0 * smoothstep(600, 692, q), 0 * q], -1); G = A.pt(py[:, None] + 0 * t, t[None] + 0 * py[:, None]); x, z = np.abs(G[..., 0]), G[..., 2]; w = smoothstep(1335, 1385, z) * smoothstep(74, 94, x) * (1 - smoothstep(1420, 1385, z) * smoothstep(-1.5, -7, S(G))); dn = 5 * np.maximum(smoothstep(108, 98, x), smoothstep(143, 131, x) * smoothstep(1384, 1400, z)); G = lerp(G, settle(G, lambda P: S(P) + dn, 0, lim=40), w[..., None]) + sh(py)[:, None]          # 肩は胴とつないだ形の上へ。袖ぐりの奥だけ少し沈める
        ax = np.stack([np.interp(py, A.PY, A.C[:, i]) for i in range(3)], 1)[:, None] + sh(py)[:, None]
        ln = smoothstep(1, 8, B(G)) * (1 - smoothstep(168, 150, x) * smoothstep(1325, 1345, z) * smoothstep(.35, .55, np.abs(vertex_normals(G.reshape(-1, 3), grid_faces(*G.shape[:2])).reshape(G.shape)[..., 1]))); o.sheet(G, "skin", "bare" + sgn(s), None, True, None, scale=.25, line=ln.ravel(), out=(G - ax).reshape(-1, 3))          # 脇の、胴と触れる所には輪郭線を出さない
        q = np.linspace(675, 687, 5) if s > 0 else np.linspace(680, 686, 4); e = 1.8 * np.sin(PI * np.linspace(.15, .85, len(q)))[:, None, None]; g = np.array([np.interp(q, A.PY, v) for v in (A.w, A.d)]); C = np.stack([np.interp(q, A.PY, A.C[:, i]) for i in range(3)], 1) + sh(q); SS = np.stack([np.interp(q, A.PY, A.S[:, i]) for i in range(3)], 1) * s
        H = C[:, None] + SS[:, None] * (np.sin(t)[None, :, None] * (g[0][:, None, None] + 1.0 + e)) + np.array([0, -1.0, 0]) * (np.cos(t)[None, :, None] * (g[1][:, None, None] + 1.0 + e)); o.sheet(H, "leather" if s > 0 else band, "bare" + sgn(s), None, True, None, out=(H - C[:, None]).reshape(-1, 3), lip="tb", thick=2.0, deep=3)
        if s > 0:                                                 # 本人の左手首に、細い革の腕時計
            c = C[2] + SS[2] * (g[0][2] * np.sin(.80 * PI)) + np.array([0, -1.0, 0]) * (np.cos(.80 * PI) * g[1][2]); n = unit((c - C[2]) * [1, 1, .2]); o.button(c + n * 1.5, n, 11.5, "metal", "rigidL", 4.5); o.button(c + n * 5.2, n, 9.0, "shirt", "rigidL", 1.4)


def bare_legs(o, point=0.0):
    """脚。足は靴の中へ入る"""
    for s in (1, -1):
        L = Form([(z, s * x - 6.0, w, f, b, e) for z, x, w, f, b, e in BARE]); u = np.linspace(0, 1, 41); t = (-PI / 2 + 2 * PI * u) * s
        for z, tag in ((np.concatenate([np.linspace(880, 540, 24), np.linspace(528, 200, 26)]), "leg"), (np.linspace(200, 46, 18), "shoe")):
            G = L.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]); G[..., 0] = s * 73.0 - 6 + (G[..., 0] - s * 73.0 + 6) * (1 - point * smoothstep(-90 + 90 * point, -150, G[..., 1]) * smoothstep(120, 80, G[..., 2])); o.sheet(G, "skin", tag + sgn(s), None, True, None, scale=.25, out=(G - G.mean(1, keepdims=True)).reshape(-1, 3))


def pumps(o, role="leather", point=.52):
    """つま先の細い、甲の浅い靴。はき口は、甲で低く、かかとで少し上がる"""
    shoes(o, role, cap=False, point=point, cut=lambda P: np.interp(P[:, 1], [-150, -112, -98, -70, -10, 40, 78], [96, 80, 64, 52, 46, 58, 76]) - P[:, 2])


def swim(o):
    """首で留める黒い水着と、足首まで流れる腰布。肩から腰へ、刃の軌跡のような銀の線が 1 本走る"""
    o.dual = 0.42
    S = fuse([torso(NAPE(-8.5))] + [Arm(s, ARMW, ARMD) for s in (1, -1)], 26); bare_arms(o, S); bare_legs(o, .60); F = lambda P: S(P) - 2.2; t = np.linspace(-PI, PI, 145)
    grid = lambda g, f, z, r=0.0: to_neck(shoulder(torso(NAPE(g)).pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]), f), t, r)
    K = grid(-9.0, S, np.linspace(1466, 1236, 40), -2.4); o.sheet(K, "skin", "body", None, True, None, scale=.25, line=smoothstep(1428, 1444, K[..., 2]).ravel(), soft=(5, 3))          # 肩と背中の肌
    z = np.linspace(1466, 992, 86); G = grid(-6.3, F, z); fx = curve([1285, 1320, 1350, 1385, 1420, 1460, 1490, 1512], [176, 150, 127, 107, 89, 71, 58, 53]); bz = curve([0, 40, 80, 110, 135, 180], [1284, 1289, 1308, 1330, 1350, 1385])
    def cut(P):
        """布のふち（正なら布を残す）。前は脇から首へまっすぐ上がり、後ろは肩甲骨の下を通って、背骨の上を細い帯が首まで上がる"""
        x, y, zz = np.abs(P[..., 0]), P[..., 1], P[..., 2]; yc = np.interp(zz, [1340, 1480, 1507], [-4, 8, 22]); f = np.where(zz < 1285, 60, fx(np.clip(zz, 1285, 1512)) - x); b = -smin(-(bz(np.clip(x, 0, 180)) - zz), -(10.0 - x), 16)
        return lerp(np.clip(f, -30, 60), np.clip(b, -30, 60), smoothstep(yc - 20, yc + 20, y))
    xs = curve([1030, 1110, 1200, 1300, 1400, 1470, 1512], [-128, -96, -52, 2, 44, 61, 66]); ws = curve([1030, 1110, 1200, 1300, 1400, 1512], [.2, 5.5, 11.5, 13.5, 9, 3])
    def body(c):
        x, y, zz = np.moveaxis(c.P, -1, 0); q = cut(c.P); up = zz > 1262; c.shade(smoothstep(9, 3, q) * up, .22)
        h = np.clip(zz, 1030, 1512); d = x - xs(h); on = smoothstep(14, 4, y - 0 * x) * smoothstep(1024, 1040, zz); k = smoothstep(.6, -.6, np.abs(d) - ws(h)) * on; c.p = np.maximum(c.p, k); c.p = np.maximum(c.p, .8 * smoothstep(.6, -.5, np.abs(d + ws(h) + 6.5) - .8) * on * (ws(h) > 3)); c.shade(np.exp(-((d - ws(h) - 1.2) / 1.1) ** 2) * on, .3)
        c.line([(0, .0), (0, 1)], 1, .2)
    o.sheet(G, "main", "body", body, True, None, out=((G - np.array([0, 6, 0])) * [1, 1, 0]).reshape(-1, 3), hole=lambda P: cut(P), thick=2.6, line=smoothstep(2, 12, cut(G.reshape(-1, 3))))
    from skimage.measure import find_contours
    from scipy.ndimage import map_coordinates, gaussian_filter1d
    for c in find_contours(cut(G), 0):                            # ふちの細い銀のパイピング
        if len(c) < 40: continue
        i, j = c.T; L = np.stack([map_coordinates(G[..., k], [i, j], order=1) for k in range(3)], 1); L = L[L[:, 2] < 1497]; L = gaussian_filter1d(resample(L, int(np.linalg.norm(np.diff(L, axis=0), axis=1).sum() / 3.5)), 1.6, axis=0, mode="nearest"); n = unit(grad(F, L)); o.cord(L + n * .5, 1.5, "metal", "body", 6, N=n)
    a = PI + np.linspace(-PI, PI, 61); R = lambda zz, w, d, c: np.stack([np.sin(a) * w, c - np.cos(a) * d, zz - 5 * (1 + np.cos(a)) * (zz > 1505) + 0 * a], 1)          # 首の帯と、銀の細い輪
    C = np.array([R(*r) for r in ((1494, 49.5, 46.5, 22), (1502, 46.8, 44.2, 22.4), (1512, 44.8, 42.3, 23), (1522, 43.7, 41.2, 23))]); o.sheet(C, "main", "collar", lambda c: c.shade(smoothstep(.12, .0, c.v), .2), True, None, lip="tb", out=((C - np.array([0, 22, 1500.0])) * [1, 1, .1]).reshape(-1, 3), deep=5)
    L = R(1495, 50.2, 47.2, 22); o.cord(L, 1.7, "metal", "collar", 8, N=unit((L - [0, 22, 1495]) * [1, 1, 0]))
    trousers(o, "main", lambda c: c.hem("bottom", 1.6, .3), grow=-1.2, zw=1018, hem=768)          # 上下の境目は、腰布の下に隠れる
    # 腰布。本人の左の腰で留め、左のももの横から足首まで斜めに開く
    P = torso(0.0, [(1070, 0, 134, -104, 95, 2.35), (1035, 0, 141, -106, 101, 2.35), (985, -2, 153, -112, 110, 2.3), (930, -3, 161, -115, 115, 2.25), (870, -3, 166, -119, 123, 2.2), (790, -3, 170, -121, 131, 2.15), (700, -2, 175, -127, 138, 2.1), (560, 0, 182, -136, 150, 2.1), (400, 0, 190, -146, 166, 2.1), (240, 0, 198, -155, 184, 2.1), (90, 0, 206, -164, 200, 2.1)]); t0 = .92; q = np.linspace(0, 1, 141); v = np.linspace(0, 1, 64)
    ts = lambda zz: t0 - .30 + .85 * smoothstep(870, 330, zz); te = lambda zz: 2 * PI + t0 + .12 - .92 * smoothstep(890, 300, zz); th = lambda u, zz: ts(zz) + (te(zz) - ts(zz)) * u
    hem = curve([0, .06, .16, .32, .55, .75, .88, .96, 1], [300, 225, 160, 128, 120, 130, 170, 250, 330]); top = lambda u: 1042 + 13 * np.cos(th(u, 1040.0) - t0)
    Z = lerp(top(q)[None], hem(q)[None], v[:, None]); T = th(q[None], Z); G = P.pt(Z, np.mod(T + PI, 2 * PI) - PI); rip = lambda T: .034 * np.cos(T * 9 + .6) + .022 * np.cos(T * 15 + 2.0); k = smoothstep(1010, 520, Z); G[..., :2] *= (1 + k * rip(T))[..., None]; lay = 3.4 * smoothstep(.92, .965, q) + 1.2; G += unit((G - [0, -6, 0]) * [1, 1, 0]) * (lay[None] + 0 * Z)[..., None]
    def pp(c):
        zz = c.P[..., 2]; T = th(c.u, zz); k = smoothstep(1035, 640, zz); g = np.gradient(rip(T), axis=1); g = g / (np.abs(g).max() + 1e-9); c.shade(np.clip(-g, 0, 1) * k, .30); c.s *= 1 + .07 * np.clip(g, 0, 1) * k; c.g += .34 * np.clip(rip(T) / .05, 0, 1) ** 2 * k
        for u0, u1, v1 in ((.02, .10, .26), (.03, .17, .19), (.05, .26, .13), (.985, .91, .32), (.98, .85, .23), (.97, .76, .16)): c.fold([(u0, .012), ((u0 + u1) / 2, v1 * .5), (u1, v1)], 15, .26, 1 if u1 < .5 else -1)
        e = np.minimum(zz - hem(c.u), np.where((c.u > .5) & (zz < 1022), (1 - c.u) * 900, 1e3)); c.p = np.maximum(c.p, smoothstep(3.4, 2.6, e)); c.p = np.maximum(c.p, .8 * smoothstep(.9, .1, np.abs(e - 8) - .5))          # 裾と、前のふちの銀の線
    o.sheet(G, "accent", "long", pp, False, None, lip="tblr", lining="accent", out=(G * [1, 1, 0]).reshape(-1, 3), lvl=3, cast=.26)
    kn = P.pt(np.array(1034.0), np.array(t0 + .02)) + unit(np.array([1.0, -.75, 0])) * 7.5; n = unit(np.array([1.0, -.80, .04])); h = unit(np.cross(n, [0, 0, 1.0])); w = np.cross(h, n); b = np.linspace(0, 2 * PI, 33)[:, None]
    for r, k, u in ((15.5, 2.5, 0), (9.5, 1.5, .6)): L = kn + n * u + (h * np.cos(b) + w * np.sin(b)) * r; o.cord(L, k, "metal", "long", 8, N=unit(L - kn - n * u))          # 銀の留め輪
    pumps(o)
    for s in (1, -1):                                             # 足首の細いベルト
        A = Form([(z, s * x - 6.0, w, f, b, e) for z, x, w, f, b, e in BARE], 1.4); z = np.array([133, 131.5, 125.5, 124.0]); a = (-PI / 2 + 2 * PI * np.linspace(0, 1, 41)) * s; G = A.pt(z[:, None] + 0 * a, a[None] + 0 * z[:, None]); o.sheet(G, "leather", "shoe" + sgn(s), None, True, None, out=(G - G.mean(1, keepdims=True)).reshape(-1, 3), lip="tb", thick=1.6, deep=2)
        c = A.pt(np.array(128.5), np.array(s * 1.15)); o.button(c, np.array([s * 1.0, -.45, 0]), 5.2, "metal", "shoe" + sgn(s), 1.8)
    return dict(F=F)


from .regalia import regalia

ALL = dict(suit=suit, tails=tails, swim=swim, regalia=regalia)


def build(name):
    o = Fit("Fit_" + name); o.info = ALL[name](o); return o
