"""睡蓮の私服。落ち着いた大人の服。仕立ての道具は tailor.py"""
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


def drape(c):
    """布の上の位置を、面の向きに合わせて正面・横・上のどれかから測る（肩の上で模様が伸びないように）"""
    n = np.abs(np.cross(np.gradient(c.P, axis=1), np.gradient(c.P, axis=0))); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; x, y, z = np.moveaxis(c.P, -1, 0); up = n[..., 2] > .72; sd = ~up & (n[..., 0] > .78); return np.where(sd, y, x) + 300, np.where(up, y, z) + 40


def lace(c, m, x=None, y=None, pitch=25.0):
    """花模様のレース。m の所に、細かい網と、互い違いに並ぶ五弁の花を置く"""
    x, y = c.X if x is None else x, c.Y if y is None else y; r = np.floor(y / (pitch * .86)); a, b = np.mod(x + np.mod(r, 2) * pitch / 2, pitch) - pitch / 2, np.mod(y, pitch * .86) - pitch * .43; d, t = np.hypot(a, b), np.arctan2(b, a) + r * 1.3
    fl = smoothstep(1.2, -.6, d - 8.2 * (.62 + .38 * np.abs(np.cos(t * 2.5)))) * smoothstep(1.2, 2.2, d); lf = smoothstep(1.0, -.4, np.abs(np.hypot(a, b * 1.1) - 11.4 - 1.3 * np.cos(t * 7)) - .7); net = smoothstep(.55, .85, np.maximum(np.abs(np.cos((x + y) * .62)), np.abs(np.cos((x - y) * .62)))) * .30; c.p = np.maximum(c.p, m * np.clip(.16 + net + .72 * fl + .42 * lf, 0, 1))


def stripes(f, pitch=17.0, w=.55, k=.55, body=False):
    """細い縦じま。body なら、布の端の形によらず、体のまわりの向きで測ってまっすぐ下ろす"""
    def g(c): f(c); X = np.arctan2(np.abs(c.P[..., 0]) / 1.3, -(c.P[..., 1] + 10)) * 124 if body else c.X; d = np.abs(np.mod(X, pitch) - pitch / 2); c.p = np.maximum(c.p, k * smoothstep(w + .8, w * .3, d))
    return g


def herring(f, pitch=11.0, k=.32):
    """杉綾"""
    def g(c): f(c); a = np.floor(c.X / pitch).astype(int) % 2 * 2 - 1; c.p = np.maximum(c.p, k * (np.sin((c.Y + a * np.mod(c.X, pitch)) * 1.55) * .5 + .5) ** 2)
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


def shoes(o, role="leather", high=0, cap=True, cut=None):
    """革靴。high を大きくすると足首の上まで覆う。cut を渡すと、その線（点 → 正なら残す）ではき口を切る"""
    rows = SHOE if not high else [(high, 31, -24, 62), (lerp(high, 150, .5), 28, -23, 66)] + SHOE
    for s in (1, -1):
        cx = s * 73.0 - 6; F = Form([(z, cx, w, f, b, 2.15) for z, w, f, b in rows]); z = np.concatenate([np.linspace(rows[0][0], 60, 12 + high // 30), np.linspace(54, 17, 11)]); t = -PI / 2 * s + 2 * PI * s * np.linspace(0, 1, 49); G = F.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None])
        fr = smoothstep(-20, -120, G[..., 1]); G[..., 0] = cx + (G[..., 0] - cx) * (1 - .10 * smoothstep(-90, -150, G[..., 1])); toe = 4 * smoothstep(-110, -152, G[..., 1]); G[..., 2] += toe * smoothstep(60, 17, G[..., 2])
        def ps(c):
            y, zz = c.P[..., 1], c.P[..., 2]; c.g += .55 * smoothstep(-105, -140, y) * np.exp(-((zz - 46) / 11) ** 2) + .35 * np.exp(-((zz - 52) / 9) ** 2) * smoothstep(30, 70, y); c.shade(smoothstep(27, 18, zz), .35)
            if cap: d = np.abs(y + 112 - .10 * (zz - 40)); c.s *= 1 - .45 * smoothstep(1.8, .8, d) * (zz < 78); c.s *= 1 - .25 * smoothstep(1.5, .6, np.abs(d - 4))
            q = np.abs(y - lerp(-44, 34, smoothstep(26, 96, zz))); c.s *= 1 - .4 * smoothstep(1.7, .7, q) * (zz < 110)
        o.sheet(G, role, "shoe" + sgn(s), ps, True, None, hole=cut)
        a = np.linspace(0, 2 * PI, 41)
        for y0, y1, z0, z1, w in ((-157, -18, 4, 19, 1.02), (26, 91, 0, 25, .90)):
            sec = lambda zz, e: np.stack([cx + np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .95 * 40.5 * w * e, (y0 + y1) / 2 - np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .95 * (y1 - y0) / 2 * e, zz + (3.5 * smoothstep(-110, -155, (y0 + y1) / 2 - np.cos(a) * (y1 - y0) / 2) if y0 < -100 else 0 * a)], 1); G = np.array([sec(z0, .05), sec(z0, .96), sec(z0 + 2, 1), sec(z1, 1), sec(z1 + 1, .5)]); o.sheet(G, "sole", "shoe" + sgn(s), None, True, None, out=((G - G.mean((0, 1))) * [1, 1, 3]).reshape(-1, 3))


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


def turtleneck(o, role="sub"):
    a = PI + np.linspace(-PI, PI, 61); rows = [(1478, 74, 60, 22), (1486, 58, 50, 22), (1498, 47, 44, 22), (1515, 43, 41, 23), (1534, 42.5, 40.5, 23), (1541, 44.5, 42.5, 22.5), (1540, 48, 46, 22), (1530, 50.5, 48.5, 22), (1510, 52, 50, 22), (1496, 53, 51, 22), (1492, 51, 49, 22)]; G = np.array([np.stack([np.sin(a) * w, c - np.cos(a) * d, np.full(61, float(z))], 1) for z, w, d, c in rows])
    o.sheet(G, role, "collar", lambda c: (c.shade(np.abs(np.mod(c.X, 6.2) - 3.1) < .9, .16), c.shade(smoothstep(.95, 1, c.v), .25), c.shade((c.v < .30) * 1.0, .10)), True, None, out=((G - np.array([0, 22, 1515.0])) * [1, 1, .15]).reshape(-1, 3), lip="b")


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


def coat(o):
    """ロングコートとタートルネック"""
    K = shirt_form(-6); T0 = torso(NAPE(-6)); z = np.linspace(1494, 1040, 50); t = np.linspace(-1.5, 1.5, 49); G = shoulder(T0.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]), K)
    def kn(c):
        for a in (1, -1):
            for u0, v0, u1, v1, w, d in ((.12, .22, .30, .36, 28, .20), (.16, .36, .32, .46, 26, .16), (.10, .82, .34, .72, 24, .18), (.14, .92, .40, .84, 22, .18)): c.fold([(.5 + a * (.5 - u0), v0), (.5 + a * (.5 - (u0 + u1) / 2), (v0 + v1) / 2 + .01), (.5 + a * (.5 - u1), v1)], w, d, -a)
        c.shade((np.abs(np.mod(c.X, 5.2) - 2.6) < .7) & (c.v > .90), .16)
    o.sheet(G, "sub", "body", kn, False, K); turtleneck(o); trousers(o, "accent", folds_leg(), belt="leather"); shoes(o, high=210, cap=False)
    ext = [(985, 0, 158, -120, 118, 2.3), (860, 0, 180, -134, 136, 2.25), (700, 0, 196, -144, 154, 2.2), (540, 0, 210, -152, 170, 2.2), (400, 0, 220, -158, 182, 2.2)]; T = torso([(400, 2), (1000, 6), (1500, 9)], ext); F = fuse([T] + ARMF(8, 8), 40); ed = curve(*zip(*sorted([(1494, 63), (1460, 61), (1400, 58), (1300, 56), (1200, 56), (1100, 60), (1000, 66), (800, 80), (600, 92), (400, 102)])))
    def wave(G, t, s):
        z = G[..., 2]; a = np.abs(t); k = smoothstep(1010, 520, z); r = 1 + k * (.045 * np.cos(a * 7.0 + .4) + .02 * np.cos(a * 13 + 1)) * smoothstep(.45, .9, a); H = shoulder(G, F); return np.concatenate([(H[..., :2] - [0, 6]) * r[..., None] + [0, 6], H[..., 2:]], -1)
    def pc(c, s):
        folds_front(.9, 1120)(c, s); z = c.P[..., 2]
        for u, w in ((.30, 40), (.46, 46), (.60, 46), (.76, 46), (.90, 40)): c.fold([(u, .52), (u + .012, .78), (u + .004, 1.0)], w, .20, 1, taper=.45)
        c.stitch([(.03, .30), (.03, .99)], .14); c.shade(np.exp(-((c.u - .995) / .006) ** 2) * (z < 900), .5)
    front_panels(o, T, F, "main", ed, zb=420, tag="long", paint=pc, wave=wave, m=72, n=46, off=(0, 0)); sleeves(o, F, 8, 8, "main", 684, folds_sleeve(684, .9))
    roll = [(1494, 63), (1460, 61), (1400, 58), (1300, 56), (1200, 56), (1130, 59)]; lapels(o, F, "notch", "main", 1140, None, 1.0, 5.0, roll); coat_collar(o, F, "notch", h=2, wide=5); flap(o, F, 116, 1024, 62, 28, tag="long", slant=5, lift=3)
    for z in (1128, 1040, 952): c = press(np.array(float(ed(z)) + 22), np.array(float(z)), F, 1.2); o.button(c, grad(F, c), 10.5, "metal", "long" if z < 1060 else "body", 3.6)
    return dict(F=F)


def waistcoat(o):
    """ベストとドレスシャツ、長い前掛け"""
    S = shirt_form(-6); shirt_front(o, S, full=True, buttons=None); shirt_collar(o, S, spread=6); sleeves(o, S, -2, -2, "shirt", 670, folds_sleeve(670, 1.15)); cuffs(o, 2.0, 1.0); tie(o, S, "accent"); trousers(o, "main", folds_leg()); shoes(o)
    vest(o, "sub", F=lambda P: S(P) - 4.6, grow=-1.5, vz=1300, open_shoulder=True, zl=1112)
    ext = [(1080, 0, 132, -102, 92, 2.35), (1040, 0, 150, -112, 101, 2.35), (985, 0, 156, -114, 106, 2.3), (860, 0, 160, -114, 112, 2.25), (700, 0, 160, -112, 112, 2.2), (540, 0, 158, -110, 110, 2.2), (440, 0, 157, -110, 108, 2.2)]; T = Form([r for r in BODY if r[0] > 1080] + ext); z = np.linspace(1078, 455, 46); t = np.linspace(-1.9, 1.9, 61)
    G = T.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]); G[..., :2] *= (1 + .035 * np.cos(t * 9)[None] * smoothstep(1000, 500, z)[:, None])[..., None]
    def pa(c):
        for u, w, d in ((.14, 34, .20), (.30, 40, .20), (.44, 34, .13), (.60, 38, .16), (.74, 40, .20), (.88, 32, .18)): c.fold([(u, .12), (u + .01, .5), (u + .004, 1.0)], w, d, 1, taper=.45)
        c.hem("bottom", 14, .12); c.stitch([(0, .98), (1, .98)], .16)
    o.sheet(G, "accent", "long", pa, False, None, lip="blr", lining="accent", out=((G - np.array([0, 0, 0.0])) * [1, 1, 0]).reshape(-1, 3))
    b = Form([(1096, 0, 131, -101, 90, 2.35), (1054, 0, 143, -110, 96, 2.35)]); z = np.array([1090, 1087, 1065, 1062.0]); t = np.linspace(-PI, PI, 73); G = b.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]) * [1.01, 1.01, 1]; G[[0, -1]] *= [.975, .975, 1]; o.sheet(G, "accent", "body", lambda c: c.stitch([(0, .8), (1, .8)], .2), True, None)
    for s in (1, -1):                                              # 袖をとめる腕の帯
        A = Arm(s, .5, .5); py = np.linspace(414, 426, 4); t = -PI / 2 + 2 * PI * np.linspace(0, 1, 37); G = A.pt(py[:, None] + 0 * t, t[None] + 0 * py[:, None]); ax = np.stack([np.interp(py, A.PY, A.C[:, i]) for i in range(3)], 1)[:, None]; o.sheet(G, "leather", "arm" + sgn(s), None, True, None, out=(G - ax).reshape(-1, 3), lip="tb")
    return {}


def to_neck(G, t):
    """身ごろの上端を、立ち襟の内側まで S 字の斜面でつなぐ（おじぎをしても、襟ぐりの奥がのぞかない）"""
    R = np.stack([np.sin(t) * 45, 22 - np.cos(t) * 42, 0 * t + 1507], 1); q = np.linspace(1, 0, 15)[:-1, None, None]; h = 1507 - G[0, :, 2:]
    D = (G[0] - G[2]) / np.maximum(G[0] - G[2], 1e-6)[:, 2:] * h; n = np.linalg.norm(D[:, :2], axis=1, keepdims=True); D *= np.minimum(1, 1.6 * np.linalg.norm((R - G[0])[:, :2], axis=1, keepdims=True) / np.maximum(n, 1e-6))          # 始まりは身ごろの傾き、終わりは首に沿う向き
    N = G[0] * (2 * q ** 3 - 3 * q ** 2 + 1) + D * (q ** 3 - 2 * q ** 2 + q) + R * (3 * q ** 2 - 2 * q ** 3); N[..., 2] = lerp(G[0][None, :, 2], 1507, q[..., 0]); return np.concatenate([N, G])


def gown(o):
    """夜会のロングドレス。首もとから手首まで覆い、腰から床まで流れる"""
    T = torso([(1000, -7), (1390, -7), (1440, 1.5), (1506, 1.5)], [(1150, 0, 100, -92, 66, 2.3), (1100, 0, 118, -94, 78, 2.25), (1040, 0, 142, -104, 98, 2.2), (980, 0, 158, -114, 116, 2.15), (880, 0, 180, -134, 142, 2.1), (700, 0, 214, -172, 186, 2.05), (450, 0, 262, -224, 246, 2.0), (200, 0, 312, -272, 312, 2.0), (30, 0, 350, -304, 368, 2.0)], slim=True); F = fuse([T] + ARMF(-4.5, -4.5), 24)
    z = np.concatenate([np.linspace(1466, 1100, 40), np.linspace(1085, 26, 46)]); t = np.linspace(-PI, PI, 145); G = shoulder(T.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]), F); k = smoothstep(1060, 260, z)[:, None]; r = 1 + k * (.050 * np.cos(t * 11 + .5) + .028 * np.cos(t * 17 + 1.7))[None]; G[..., :2] *= r[..., None]
    G = to_neck(G, t)
    def pg(c):
        zz, x = c.P[..., 2], c.P[..., 0]; th = c.u * 2 * PI - PI; k = smoothstep(1075, 300, zz); f = np.cos(th * 11 + .5) * .050 + np.cos(th * 17 + 1.7) * .028; g = np.gradient(f, axis=1); g = g / (np.abs(g).max() + 1e-9); c.shade(np.clip(-g, 0, 1) * k, .34); c.s *= 1 + .06 * np.clip(g, 0, 1) * k; c.g += .30 * np.clip(f / .07, 0, 1) ** 2 * k
        V = lambda q: np.interp(q, c.P[::-1, 0, 2], c.v[::-1, 0])
        for a in (1, -1):
            for u0, z0, u1, z1, w, d in ((.14, 1385, .06, 1290, 26, .22), (.15, 1350, .08, 1240, 26, .18), (.13, 1215, .05, 1170, 22, .16), (.36, 1385, .43, 1300, 26, .18), (.10, 1070, .03, 1120, 26, .18), (.15, 1060, .08, 1130, 24, .16)): c.fold([(.5 + a * u0, V(z0)), (.5 + a * (u0 + u1) / 2, V((z0 + z1) / 2)), (.5 + a * u1, V(z1))], w, d, -a)
            c.line([(.5 + a * .075, V(1345)), (.5 + a * .052, V(1240)), (.5 + a * .048, V(1150)), (.5 + a * .070, V(1060))], 1.0, .20)
        # 肩から胸もとの、レースの重ね
        q = 1330 - 34 * np.exp(-(x / 62) ** 2) + 16 * smoothstep(60, 125, np.abs(x)); sc = 5.5 * np.abs(np.cos(np.abs(x) * .14)); lace(c, smoothstep(q - 1.5, q + 1.5, zz + sc), *drape(c)); c.shade(np.exp(-((zz + sc - q) / 1.8) ** 2), .30); c.shade(smoothstep(q - 9, q, zz + sc) * (zz + sc < q), .16)
    o.sheet(G, "main", "long", pg, True, None, out=((G - np.array([0, 6, 0])) * [1, 1, 0]).reshape(-1, 3), lip="tb", deep=16, lining="lining")
    def ps(c):
        folds_sleeve(698, .8)(c); lace(c, np.ones_like(c.s))
    sleeves(o, F, [(240, -4.5), (640, -4.5), (690, 2.0)], [(240, -4.5), (640, -4.5), (690, 2.0)], "main", 698, ps)
    a = np.linspace(-PI, PI, 61); rows = [(1476, 74, 52, 10), (1486, 57, 46, 17), (1500, 47, 43, 21.5), (1516, 43, 41, 23), (1530, 42.5, 40.5, 23)]; C = np.array([np.stack([np.sin(a) * w, c - np.cos(a) * d, z + 7 * (1 - np.cos(a)) * (z > 1505) * .5 + (1.6 * np.cos(a * 24) if z == 1530 else 0)], 1) for z, w, d, c in rows]); o.sheet(C, "main", "collar", lambda c: (lace(c, np.ones_like(c.s), pitch=21), c.shade(smoothstep(.1, 0, c.v), .2)), True, None, lip="t", out=((C - np.array([0, 21, 1500.0])) * [1, 1, .1]).reshape(-1, 3))
    # 腰の帯と飾り
    z = np.linspace(1186, 1132, 9); t = np.linspace(-PI, PI, 73); G = T.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]); G += unit((G - [0, -12, 0]) * [1, 1, 0]) * (2.6 + 2.2 * np.sin(np.linspace(0, PI, 9)))[:, None, None]; b = lambda P: T(P) - 4.6
    o.sheet(G, "satin", "body", lambda c: [c.fold([(0, v), (.25, v + .04), (.5, v), (.75, v + .04), (1, v)], 9, .26, taper=.1) for v in (.18, .42, .68)] and None, True, None, lip="tb"); c = press(np.array(0.0), np.array(1158.0), b, 1.0); o.button(c, (0, -1, 0), 15, "metal", "body", 5); o.button(c + [0, -4, 0], (0, -1, 0), 9, "accent", "body", 6)
    for a0, a1, z1, k in ((.30, .52, 560, 0), (.46, .66, 640, 1)):      # 結んだ帯の端。左の腰から膝へ流れる
        z = np.linspace(1140, z1, 34); q = np.linspace(0, 1, 9); w = smoothstep(1140, 1000, z)[:, None]; mid = lerp(.44, (a0 + a1) / 2, w); t = mid + (q[None] - .5) * lerp(.10, a1 - a0, w) * (1 - .25 * smoothstep(800, 500, z)[:, None]); G = T.pt(z[:, None] + 0 * t + 18 * (q[None] - .5) * smoothstep(z1 + 90, z1, z)[:, None], t); ra = 1 + smoothstep(1060, 260, z)[:, None] * (.050 * np.cos(t * 11 + .5) + .028 * np.cos(t * 17 + 1.7)); G[..., :2] *= ra[..., None]; G += unit((G - [0, -12, 0]) * [1, 1, 0]) * (4.0 + 3.0 * k + 2.2 * np.cos(q * 9 + k)[None] * w)[..., None]
        o.sheet(G, "satin", "long", lambda c, k=k: [c.fold([(u, .0), (u + .02, .5), (u, 1)], 10, .24, taper=.3) for u in (.25, .55, .8)] and None, lip="lrb", lining="satin", lvl=3, cast=.30, out=((G - [0, 0, 0]) * [1, 1, 0]).reshape(-1, 3))
    c = np.array([0, 19 - 47, 1512.0]); o.button(c, (0, -1, .1), 9, "metal", "collar", 4); o.button(c + [0, -3, 0], (0, -1, .1), 5.4, "accent", "collar", 5); shoes(o, cap=False)
    return dict(F=F)


def smoking(o):
    """ベルベットのスモーキングジャケットと、アスコットタイ"""
    S = shirt_form(); shirt_front(o, S, wide=1.0, buttons="metal"); shirt_collar(o, S, open_=16, spread=8, point=.8); cuffs(o, 1.5, 1.5)
    asc = [(-24, 1488), (24, 1488), (40, 1455), (47, 1400), (40, 1330), (22, 1285), (0, 1276), (-22, 1285), (-40, 1330), (-47, 1400), (-40, 1455)]
    def pa(c):
        x, zz = c.P[..., 0], c.P[..., 2]
        for u0, u1, u2, w, d, k in ((.42, .30, .18, 22, .28, 1), (.50, .44, .40, 20, .24, 1), (.56, .62, .70, 22, .28, -1), (.60, .74, .86, 16, .22, -1)): c.fold([(u0, .03), (u1, .38), (u2, .80)], w, d, k, taper=.5)
        c.p = np.maximum(c.p, smoothstep(2.6, 1.6, np.hypot(np.mod(x + np.floor(zz / 15) % 2 * 7.5, 15) - 7.5, np.mod(zz, 15) - 7.5)) * .8)
    o.plate(asc, S, "accent", "body", 6, 5, 9, 8, pa, puffw=34, smooth=60); c = press(np.array(0.0), np.array(1436.0), S, 14.0); o.button(c, (0, -1, .2), 6, "metal", "body", 4)
    trousers(o, "sub", folds_leg(stripe=8.0), stripe=8.0); shoes(o, cap=False)
    T = torso(4.5, [(985, 0, 147, -108, 107, 2.4), (920, 0, 155, -109, 112, 2.4), (850, 0, 158, -108, 115, 2.4)]); F = fuse([T] + ARMF(3.5, 3.5), 34); E = [(1494, 62), (1460, 58), (1400, 47), (1300, 27), (1210, 6), (1160, -13), (1120, -15), (1060, -12), (980, 0), (925, 18), (895, 48), (880, 92), (868, 125)]; ed = curve(*zip(*sorted(E)))
    vel = lambda f: (lambda c, *a: (f(c, *a), c.__setattr__("s", c.s * (1 + .05 * np.sin(c.X * .035 + np.sin(c.Y * .021) * 2)))))
    front_panels(o, T, F, "main", ed, paint=vel(folds_front(1.0, 1150))); sleeves(o, F, 3.5, 3.5, "main", 672, vel(folds_sleeve(672))); sat = lambda c: c.__setattr__("g", c.g + .55 * np.exp(-((c.u - .5) / .25) ** 2)); lapels(o, F, "shawl", "satin", 1150, sat, 1.0, 4.4, E); coat_collar(o, F, "shawl", "satin", paint=lambda c: c.shade((c.v < .36) * 1.0, .2))
    for s in (1, -1):                                              # サテンの折り返し袖口
        A = Arm(s, 6.0, 6.0); py = np.linspace(636, 676, 6); t = -PI / 2 + 2 * PI * np.linspace(0, 1, 41); G = A.pt(py[:, None] + 0 * t, t[None] + 0 * py[:, None]); ax = np.stack([np.interp(py, A.PY, A.C[:, i]) for i in range(3)], 1)[:, None]; o.sheet(G, "satin", "arm" + sgn(s), lambda c: (c.hem("top", 4, .3), c.__setattr__("g", c.g + .4 * np.exp(-((c.u - .3) / .08) ** 2))), True, None, out=(G - ax).reshape(-1, 3), lip="tb", thick=4)
    for z in (1146, 1092):                                         # 飾りひもの留め具
        for s in (1, -1):
            a = np.linspace(0, 2 * PI, 40); L = np.stack([s * (12 + 26 * (1 - np.cos(a)) * .5 + 0 * a), z + 9 * np.sin(a) * (1 + .4 * np.cos(a))], 1); P = press(L[:, 0], L[:, 1], F, 3.0); o.cord(P, 2.0, "accent", "body", 6)
        c = press(np.array(0.0), np.array(float(z)), F, 3.0); P = press(np.linspace(-14, 14, 9), np.full(9, float(z)), F, 3.4); o.cord(P, 2.2, "accent", "body", 6); o.button(c, grad(F, c), 7, "accent", "body", 5)
    flap(o, F, 92, 1042, 66, 13, "satin", slant=9); breast(o, F, "satin", "shirt", 92, 1330)
    return dict(F=F)


# ---- 腕と脚（半袖や水着のように、布で隠れない服で使う）
BARE = [(955, 70, 67, -81, 90, 2.15), (880, 70, 69, -83, 93, 2.1), (800, 71, 65, -77, 88, 2.1), (720, 72, 60, -67, 81, 2.1), (640, 73, 54, -59, 72, 2.1), (565, 73.5, 47.5, -53, 60, 2.1), (520, 74, 45, -51, 53, 2.1), (480, 74, 43.5, -47, 51, 2.1), (440, 74.5, 44, -39, 59, 2.05), (390, 75.5, 47.5, -33, 70, 2.0), (345, 76, 47, -31, 73, 2.0), (290, 75.5, 41, -28, 68, 2.0), (230, 74.5, 32.5, -25, 59, 2.0), (175, 73.5, 28, -23, 54, 2.0), (138, 73, 26.5, -24, 54, 2.05), (112, 73, 27, -30, 59, 2.1), (94, 73, 28.5, -50, 70, 2.1), (80, 73, 32, -77.5, 78.5, 2.1), (66, 73, 34.5, -101, 81.5, 2.15), (44, 73, 37, -133, 84, 2.15)]
ARMW = [(240, -1), (330, .5), (400, 0), (470, -3), (510, -4), (560, -1.5), (620, -3.5), (660, -6.5), (686, -7.0), (691, -9.5)]; ARMD = [(240, -4), (330, -1.5), (400, -2.5), (470, -5), (510, -5), (560, -2), (620, -6.5), (660, -9.5), (686, -9.0), (691, -11.5)]          # 二の腕からひじ、手首へ細くする。最後は手の部品の中へ入れる


def bare_arms(o, S, band="metal"):
    """肩から手首までの腕。手首の先は手の部品へつながるので、手首の飾りで継ぎ目を覆う"""
    B = torso(NAPE(-8.5))
    for s in (1, -1):
        A = Arm(s, ARMW, ARMD); py = np.linspace(Arm.TOP, 691, 66); t = -PI / 2 + 2 * PI * np.linspace(0, 1, 41); sh = lambda q: np.stack([s * 8.0 * smoothstep(600, 692, q), -1.0 * smoothstep(600, 692, q), 0 * q], -1); G = A.pt(py[:, None] + 0 * t, t[None] + 0 * py[:, None]); x, z = np.abs(G[..., 0]), G[..., 2]; w = smoothstep(1335, 1385, z) * smoothstep(74, 94, x) * (1 - smoothstep(1420, 1385, z) * smoothstep(-1.5, -7, S(G))); dn = 5 * smoothstep(108, 98, x); G = lerp(G, settle(G, lambda P: S(P) + dn, 0, lim=40), w[..., None]) + sh(py)[:, None]          # 肩は胴とつないだ形の上へ。袖ぐりの奥だけ少し沈める
        ax = np.stack([np.interp(py, A.PY, A.C[:, i]) for i in range(3)], 1)[:, None] + sh(py)[:, None]
        ln = smoothstep(1, 8, B(G)); o.sheet(G, "skin", "bare" + sgn(s), None, True, None, scale=.25, line=ln.ravel(), out=(G - ax).reshape(-1, 3))          # 脇の、胴と触れる所には輪郭線を出さない
        q = np.linspace(675, 687, 5) if s > 0 else np.linspace(680, 686, 4); e = 1.8 * np.sin(PI * np.linspace(.15, .85, len(q)))[:, None, None]; g = np.array([np.interp(q, A.PY, v) for v in (A.w, A.d)]); C = np.stack([np.interp(q, A.PY, A.C[:, i]) for i in range(3)], 1) + sh(q); SS = np.stack([np.interp(q, A.PY, A.S[:, i]) for i in range(3)], 1) * s
        H = C[:, None] + SS[:, None] * (np.sin(t)[None, :, None] * (g[0][:, None, None] + 1.0 + e)) + np.array([0, -1.0, 0]) * (np.cos(t)[None, :, None] * (g[1][:, None, None] + 1.0 + e)); o.sheet(H, "leather" if s > 0 else band, "bare" + sgn(s), None, True, None, out=(H - C[:, None]).reshape(-1, 3), lip="tb", thick=2.0, deep=3)
        if s > 0:                                                 # 本人の左手首に、細い革の腕時計
            c = C[2] + SS[2] * (g[0][2] * np.sin(.80 * PI)) + np.array([0, -1.0, 0]) * (np.cos(.80 * PI) * g[1][2]); n = unit((c - C[2]) * [1, 1, .2]); o.button(c + n * 1.5, n, 11.5, "metal", "rigidL", 4.5); o.button(c + n * 5.2, n, 9.0, "shirt", "rigidL", 1.4)


def bare_legs(o):
    """脚。足は靴の中へ入る"""
    for s in (1, -1):
        L = Form([(z, s * x - 6.0, w, f, b, e) for z, x, w, f, b, e in BARE]); u = np.linspace(0, 1, 41); t = (-PI / 2 + 2 * PI * u) * s
        for z, tag in ((np.concatenate([np.linspace(880, 540, 24), np.linspace(528, 200, 26)]), "leg"), (np.linspace(200, 46, 18), "shoe")):
            G = L.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]); o.sheet(G, "skin", tag + sgn(s), None, True, None, scale=.25, out=(G - G.mean(1, keepdims=True)).reshape(-1, 3))


def deck_shoes(o, role="leather"):
    """甲の浅い靴。はき口は、甲で低く、かかとで少し上がる"""
    shoes(o, role, cap=False, cut=lambda P: np.interp(P[:, 1], [-150, -96, -84, -60, -10, 40, 78], [96, 84, 70, 60, 54, 62, 76]) - P[:, 2])


def swim(o):
    """首まである袖なしの水着と、ひざ丈の腰布"""
    S = fuse([torso(NAPE(-8.5))] + [Arm(s, ARMW, ARMD) for s in (1, -1)], 26); bare_arms(o, S); bare_legs(o); F = lambda P: S(P) - 2.2
    T = torso(NAPE(-10)); t = np.linspace(-PI, PI, 97); z = np.linspace(1462, 1262, 34); G = T.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]); o.sheet(G, "skin", "body", None, True, None, scale=.25, line=0)          # 袖ぐりからのぞく、脇の肌
    T = torso(NAPE(-6.3)); t = np.linspace(-PI, PI, 113); z = np.linspace(1466, 992, 76); G = to_neck(shoulder(T.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None]), F), t)
    ah = lambda P: np.where(P[:, 2] > 1270, np.hypot((np.abs(P[:, 0]) - 178), (P[:, 2] - 1404) / 1.40) - 66, 50.0)          # 袖ぐり
    def side(c):                                                    # 脇の切り替え。わきの下から裾へ下りる線
        x, y, zz = np.moveaxis(c.P, -1, 0); return np.arctan2(np.abs(x) / 1.25, -(y - 4)) - np.interp(zz, [760, 930, 1060, 1180, 1290, 1345], [1.30, 1.22, 1.12, 1.02, 1.12, 1.42])
    def body(c):
        x, y, zz = np.moveaxis(c.P, -1, 0); d = side(c) * 110
        k = smoothstep(-.8, .8, d) * smoothstep(.8, -.8, d - 92 * smoothstep(1345, 1240, zz)); c.p = np.maximum(c.p, k * (zz < 1350)); c.s *= 1 - .30 * smoothstep(1.5, .5, np.abs(d)) * (zz < 1350)
        q = np.hypot((np.abs(x) - 178), (zz - 1404) / 1.40) - 66; c.shade(smoothstep(6.0, 5.0, q) * smoothstep(-1, 0, q) * (zz > 1270), .16); c.shade(np.exp(-((q - 6) / .8) ** 2) * (zz > 1270), .2)
        f = (np.abs(x) < 9) & (y < 0) & (zz > 1262); c.s *= 1 - .34 * f * smoothstep(1.1, .4, np.abs(np.abs(x) - 4.4)); c.s *= 1 - .22 * f * smoothstep(1.0, .3, np.abs(x)); c.shade(np.exp(-((zz - 1262) / 1.0) ** 2) * (np.abs(x) < 5) * (y < 0), .3)
        c.line([(0, .0), (0, 1)], 1, .2)
        for a in (1, -1): c.fold([(.5 + a * .33, .60), (.5 + a * .38, .625), (.5 + a * .43, .64)], 22, .08, -a)          # 腹の前には影を描かない（腹筋に見える）
    o.sheet(G, "main", "body", body, True, None, out=((G - np.array([0, 6, 0])) * [1, 1, 0]).reshape(-1, 3), hole=ah, thick=4.0, line=smoothstep(2, 14, ah(G.reshape(-1, 3))))
    a = PI + np.linspace(-PI, PI, 61); rows = [(1478, 74, 52, 10), (1488, 57, 46, 17), (1500, 47.5, 43.5, 21.5), (1512, 44.5, 42, 23), (1522, 43.5, 41, 23)]; C = np.array([np.stack([np.sin(a) * w, c - np.cos(a) * d, z - 5 * (1 + np.cos(a)) * (z > 1505) + 0 * a], 1) for z, w, d, c in rows])          # 立ち襟
    o.sheet(C, "main", "collar", lambda c: (c.shade(np.exp(-((c.v - .16) / .02) ** 2), .22), c.__setattr__("p", np.maximum(c.p, (c.v < .15) * 1.0))), True, None, lip="t", out=((C - np.array([0, 22, 1500.0])) * [1, 1, .1]).reshape(-1, 3), deep=7)
    c = np.array([0, 23 - 43.5, 1506.0]); o.cord(np.array([c + [0, -1.5, 2], c + [0, -3.5, -8], c + [0, -4.0, -20]]), [1.6, 2.2, 1.8], "metal", "collar", 6)          # ファスナーの引き手
    def leg_paint(c):
        d = side(c) * 110; c.p = np.maximum(c.p, smoothstep(-.8, .8, d) * smoothstep(.8, -.8, d - 92)); c.s *= 1 - .3 * smoothstep(1.5, .5, np.abs(d)); c.hem("bottom", 1.6, .3); c.shade(np.abs(c.H - c.Y - 13) < .9, .24); c.g += .16 * np.exp(-((c.u - .30) / .08) ** 2)
        for u0, v0, u1, v1, w, dd in ((.02, .22, .20, .34, 20, .14), (.02, .36, .18, .46, 18, .12), (.08, .72, .30, .76, 18, .10)): c.fold([(u0, v0), ((u0 + u1) / 2, (v0 + v1) / 2 + .01), (u1, v1)], w, dd)
    trousers(o, "main", leg_paint, grow=-1.2, zw=1018, hem=742)          # 上下の境目は、腰に巻く布の下に隠れる
    # 腰に巻く布。本人の左の腰で結び、右の膝の上から左のももへ斜めに上がる
    P = torso(0.0, [(1070, 0, 134, -104, 95, 2.35), (1035, 0, 141, -106, 101, 2.35), (985, -2, 153, -112, 110, 2.3), (930, -3, 161, -115, 115, 2.25), (870, -3, 166, -119, 123, 2.2), (790, -3, 170, -121, 131, 2.15), (700, -2, 176, -127, 137, 2.1), (560, 0, 185, -137, 147, 2.1), (460, 0, 192, -143, 153, 2.1)]); t0 = .92; q = np.linspace(0, 1, 121); v = np.linspace(0, 1, 40); t = t0 - .30 + (2 * PI + .42) * q; hem = np.interp(q, [0, .05, .14, .30, .50, .70, .86, .96, 1], [600, 590, 575, 560, 545, 560, 610, 690, 740]); top = 1052 - 9 * np.cos(t - t0 + PI) - 6
    Z = lerp(top[None], hem[None], v[:, None]); G = P.pt(Z, np.mod(t[None] + PI, 2 * PI) - PI + 0 * Z); k = smoothstep(1010, 640, Z); r = 1 + k * (.040 * np.cos(t * 9 + .6) + .026 * np.cos(t * 15 + 2.0))[None]; lay = 3.2 * smoothstep(.93, .97, q) + 1.2; G[..., :2] *= r[..., None]; G += unit((G - [0, -6, 0]) * [1, 1, 0]) * (lay[None] + 0 * Z)[..., None]
    def pp(c):
        th = t0 - .30 + (2 * PI + .42) * c.u; zz = c.P[..., 2]; k = smoothstep(1040, 700, zz); f = np.cos(th * 9 + .6) * .040 + np.cos(th * 15 + 2.0) * .026; g = np.gradient(f, axis=1); g = g / (np.abs(g).max() + 1e-9); c.shade(np.clip(-g, 0, 1) * k, .26); c.s *= 1 + .05 * np.clip(g, 0, 1) * k
        for u0, u1, v1 in ((.02, .10, .30), (.03, .17, .22), (.05, .26, .16), (.97, .90, .34), (.96, .84, .24), (.95, .75, .17)): c.fold([(u0, .02), ((u0 + u1) / 2, v1 * .55), (u1, v1)], 15, .24, 1 if u1 < .5 else -1)
        e = (hem_at(c.u) - zz) * -1; w1 = smoothstep(1.0, -.2, np.abs(e - 26 - 3.2 * np.sin(c.X * .11)) - 1.1); w2 = smoothstep(1.0, -.2, np.abs(e - 34 - 3.2 * np.sin(c.X * .11 + .7)) - .7); c.p = np.maximum(c.p, np.maximum(w1, w2 * .8)); c.p = np.maximum(c.p, smoothstep(7.6, 6.6, e))          # 裾の波の線
    hem_at = lambda u: np.interp(u, q, hem)
    o.sheet(G, "accent", "long", pp, False, None, lip="tb", lining="accent", out=((G - np.array([0, 0, 0.0])) * [1, 1, 0]).reshape(-1, 3), lvl=3, cast=.26)
    kn = P.pt(np.array(1040.0), np.array(t0)) + unit(np.array([1.0, -.75, 0])) * 7; n = unit(np.array([1.0, -.9, 0])); h = np.cross(n, [0, 0, 1.0])
    o.cord(np.array([kn + h * a + n * (5 - a * a / 60) + np.array([0, 0, b]) for a, b in ((-13, -3), (-7, 1), (0, 2), (7, 1), (13, -3))]), [5, 9.5, 11, 9.5, 5], "accent", "long", 12, N=np.tile(n, (5, 1)))          # 結び目
    for a, z1, w in ((-13, 905, 30), (12, 935, 26)):             # 結んだ端
        m = np.linspace(0, 1, 16); u = np.linspace(-1, 1, 7); G = kn + n * (3 + 14 * m[:, None, None] + 3.0 * np.cos(u * 2.2 + a)[None, :, None] * m[:, None, None]) + h * ((a * 1.6 * m)[:, None] + u[None] * (4 + w * m[:, None] ** .8 * .8))[..., None] + np.array([0, 0, 1.0]) * ((z1 - kn[2]) * m[:, None] - 10 * m[:, None] * (u * np.sign(a))[None])[..., None]
        o.sheet(G, "accent", "long", lambda c: [c.fold([(.5, .02), (e, .5), (e + .02, 1)], 9, .26, taper=.3) for e in (.3, .65)] and None, lip="lrb", lining="accent", N=None, out=np.tile(n, (16 * 7, 1)), lvl=4, cast=.26)
    deck_shoes(o); return dict(F=F)


ALL = dict(suit=suit, tails=tails, coat=coat, waistcoat=waistcoat, gown=gown, smoking=smoking, swim=swim)


def build(name):
    o = Fit("Fit_" + name); o.info = ALL[name](o); return o
