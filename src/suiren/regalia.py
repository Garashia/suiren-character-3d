"""儀礼装（regalia）。黒と白のラペル、深紅の裏地、金の装飾鎖と星形ブローチを組み合わせた豪華な衣装。"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .core import *
from .tailor import *
from .sdf import capsule, ellipsoid, smin as sdf_smin
from .outfits import ARMW, ARMD, BARE, NAPE, sgn, to_neck

PI = np.pi


# ------------------------------------------------------------------ 装飾メッシュ部品
def _add_tube(o, P, r, role, tag, n=8, flat=1.0, N=None, dim=1.0, close=False, line=.50):
    P = np.asarray(P, float)
    if close:
        P = np.vstack([P, P[:1]])
    r = np.broadcast_to(np.asarray(r, float), (len(P),))
    Up = np.tile([0.0, -1.0, 0.0], (len(P), 1)) if N is None else np.asarray(N, float)
    if Up.ndim == 1:
        Up = np.tile(Up, (len(P), 1))
    T, S, Nn = frames(P, Up)
    a = np.linspace(0, 2 * PI, n, endpoint=False)
    G = P[:, None] + (S[:, None] * np.cos(a)[None, :, None] + Nn[:, None] * np.sin(a)[None, :, None] * flat) * r[:, None, None]
    F = grid_faces(len(P), n, wrap=True)
    if not close:
        F = F + [tuple(range(n))[::-1], tuple(range((len(P) - 1) * n, len(P) * n))]
    V = G.reshape(-1, 3)
    if (vertex_normals(V, F) * (V - np.repeat(P, n, 0))).sum() < 0:
        F = [f[::-1] for f in F]
    o.put(V, F, np.tile([[-1.0, 0.0]], (len(V), 1)), role, tag, None, line, dim)


def _catenary(a, b, sag=24.0, n=28, out_vec=None, bow=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0.0, 1.0, n)
    p = a[None] * (1.0 - t[:, None]) + b[None] * t[:, None]
    drop = 4.0 * t * (1.0 - t)
    p[:, 2] -= sag * drop
    if out_vec is not None and bow:
        p = p + np.asarray(out_vec, float)[None] * (bow * drop)[:, None]
    return p


def gold_chain(o, a, b, sag=22.0, r=2.0, tag="body", out_vec=None, bow=0.0, n=36, link_freq=2.6):
    P = _catenary(a, b, sag, n, out_vec, bow)
    s = np.linalg.norm(np.diff(P, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(s)])
    rr = r * (0.78 + 0.34 * np.abs(np.sin(arc / link_freq)))
    dim = 0.88 + 0.24 * np.abs(np.sin(arc / link_freq))
    _add_tube(o, P, rr, "metal", tag, n=8, dim=np.repeat(dim, 8), line=.42)
    return P


def gold_rope(o, P, r=2.4, pitch=12.0, tag="body", N=None):
    P = np.asarray(P, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    P = resample(P, max(10, int(L / 2.8)))
    Up = np.tile([0.0, -1.0, 0.0], (len(P), 1)) if N is None else np.broadcast_to(np.asarray(N, float), P.shape)
    T, S, Nn = frames(P, Up)
    a = np.linspace(0, L / pitch * 2 * PI, len(P))[:, None]
    for k, d in ((0.0, 1.05), (PI, 0.86)):
        Q = P + (S * np.cos(a + k) + Nn * np.sin(a + k)) * r * 0.56
        _add_tube(o, Q, r * 0.72, "metal", tag, n=6, dim=d, line=.38)


def gold_tassel(o, p, L=44.0, r=7.5, tag="body", tilt=(0.0, 0.0)):
    p = np.asarray(p, float)
    prof = np.array([(0.0, .28), (.07, .64), (.14, .70), (.21, .34), (.27, .38), (.34, .74), (.65, .94), (1.0, 1.15)])
    a = np.linspace(0, 2 * PI, 18, endpoint=False)
    R = []
    for q, w in prof:
        rr = r * w * (1.0 + (.16 * np.cos(a * 9) if q > .28 else 0.0))
        R.append(p + np.stack([np.cos(a) * rr + tilt[0] * q, np.sin(a) * rr + tilt[1] * q, np.full(18, -L * q)], 1))
    G = np.array(R)
    V = G.reshape(-1, 3)
    F = grid_faces(len(prof), 18, wrap=True) + [tuple(range(18))[::-1], tuple(range((len(prof) - 1) * 18, len(prof) * 18))]
    if (vertex_normals(V, F) * (V - np.repeat(G.mean(1), 18, 0))).sum() < 0:
        F = [f[::-1] for f in F]
    dim = np.repeat(np.where((prof[:, 0] > .16) & (prof[:, 0] < .29), .72, 1.04), 18) * np.tile(np.where(np.arange(18) % 2, .85, 1.06), len(prof))
    o.put(V, F, np.tile([[-1.0, 0.0]], (len(V), 1)), "metal", tag, None, .50, dim)


def _orient_basis(normal, up=(0.0, 0.0, 1.0)):
    n = unit(np.asarray(normal, float))
    u = np.asarray(up, float)
    u = u - n * (u @ n)
    if np.linalg.norm(u) < 1e-4:
        u = np.array([1.0, 0.0, 0.0]) - n * n[0]
    u = unit(u)
    r = unit(np.cross(u, n))
    return r, u, n


def gem_dome(o, c, normal, r=6.8, h=4.6, role="satin", tag="body", facets=10):
    c = np.asarray(c, float)
    right, up, n = _orient_basis(normal)
    a = np.linspace(0, 2 * PI, facets, endpoint=False)
    rings = [
        c + (right[None] * np.cos(a)[:, None] + up[None] * np.sin(a)[:, None]) * r,
        c + n * (h * .60) + (right[None] * np.cos(a)[:, None] + up[None] * np.sin(a)[:, None]) * (r * .64),
        c + n * h + (right[None] * np.cos(a)[:, None] + up[None] * np.sin(a)[:, None]) * (r * .18),
    ]
    V = np.array(rings).reshape(-1, 3)
    F = grid_faces(3, facets, wrap=True) + [tuple(range(2 * facets, 3 * facets))]
    if (vertex_normals(V, F)[-facets:] @ n).sum() < 0:
        F = [f[::-1] for f in F]
    dim = np.empty(len(V))
    dim[:facets] = .76
    dim[facets:2 * facets] = .96 + .20 * np.cos(a - .8)
    dim[2 * facets:] = 1.24
    o.put(V, F, np.tile([[-1.0, 0.0]], (len(V), 1)), role, tag, None, .50, dim)


def compass_star(o, c, normal, R=29.0, depth=6.2, gem_r=7.8, tag="body", n_pts=8, long_down=1.24):
    c = np.asarray(c, float)
    right, up, n = _orient_basis(normal)
    for layer, (rad, ratio, off, dep, rot_deg) in enumerate((
        (R * .78, .48, -1.6, depth * .62, 22.5),
        (R, .33, 0.7, depth, 0.0),
    )):
        a = np.radians(rot_deg) + np.arange(n_pts * 2) * PI / n_pts
        ll = np.where(np.arange(n_pts * 2) % 2, ratio * rad, rad)
        ll = np.where(np.arange(n_pts * 2) % 4 == 2, ll * .78, ll)
        if layer == 1:
            ll[n_pts] *= long_down
        P = right[None] * (np.sin(a) * ll)[:, None] + up[None] * (np.cos(a) * ll)[:, None]
        V = np.vstack([c + n * off + P, c + n * (off + dep), c + n * (off - 2.6) + P * .97])
        k = n_pts * 2
        F = [(i, (i + 1) % k, k) for i in range(k)] + [(i, k + 1 + i, k + 1 + (i + 1) % k, (i + 1) % k) for i in range(k)]
        if np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][2]] - V[F[0][0]]) @ n < 0:
            F = [f[::-1] for f in F]
        Vs, Fs, Ds = [], [], []
        idx = 0
        for fi, f in enumerate(F):
            Vs.append(V[list(f)])
            Fs.append(tuple(range(idx, idx + len(f))))
            Ds.append(np.full(len(f), 1.09 if (fi < k and fi % 2 == 0) else (.86 if fi < k else .72)))
            idx += len(f)
        o.put(np.vstack(Vs), Fs, np.tile([[-1.0, 0.0]], (idx, 1)), "metal", tag, None, .45, np.concatenate(Ds))
    gem_dome(o, c + n * (depth * .45), n, gem_r * 1.32, 3.0, "metal", tag, facets=12)
    gem_dome(o, c + n * (depth * .68), n, gem_r, 5.2, "satin", tag, facets=10)


def cross_brooch(o, c, normal, w=20.5, h_up=20.0, h_dn=34.0, gem_r=7.6, tag="body"):
    c = np.asarray(c, float)
    right, up, n = _orient_basis(normal)
    pts = [(0, h_up), (4.0, 5.8), (w, 0), (4.0, -5.6), (0, -h_dn), (-4.0, -5.6), (-w, 0), (-4.0, 5.8)]
    P = np.array([right * x + up * z for x, z in pts])
    k = len(P)
    V = np.vstack([c + P, c + n * 5.6, c - n * 2.4 + P * .95])
    F = [(i, (i + 1) % k, k) for i in range(k)] + [(i, k + 1 + i, k + 1 + (i + 1) % k, (i + 1) % k) for i in range(k)]
    if np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][2]] - V[F[0][0]]) @ n < 0:
        F = [f[::-1] for f in F]
    Vs, Fs, Ds = [], [], []
    idx = 0
    for fi, f in enumerate(F):
        Vs.append(V[list(f)])
        Fs.append(tuple(range(idx, idx + len(f))))
        Ds.append(np.full(len(f), 1.08 if (fi < k and fi % 2 == 0) else (.84 if fi < k else .72)))
        idx += len(f)
    o.put(np.vstack(Vs), Fs, np.tile([[-1.0, 0.0]], (idx, 1)), "metal", tag, None, .45, np.concatenate(Ds))
    for sx in (-1, 1):
        for sz in (-1, 1):
            q = c + right * (sx * 10.0) + up * (sz * 10.0) + n * 1.4
            _add_tube(o, np.array([c + n * 1.2, q]), [1.6, .7], "metal", tag, n=6, dim=1.10, line=.38)
    gem_dome(o, c + n * 2.8, n, gem_r * 1.32, 2.8, "metal", tag, facets=12)
    gem_dome(o, c + n * 4.4, n, gem_r, 4.8, "satin", tag, facets=10)


def heart_ring(o, c, normal, size=9.0, r_tube=1.8, tag="body"):
    c = np.asarray(c, float)
    right, up, n = _orient_basis(normal)
    t = np.linspace(0, 2 * PI, 28, endpoint=False)
    hx = 16.0 * np.sin(t) ** 3
    hz = 13.0 * np.cos(t) - 5.0 * np.cos(2 * t) - 2.0 * np.cos(3 * t) - np.cos(4 * t)
    P = c[None] + (right[None] * (hx / 16.0 * size)[:, None] + up[None] * ((hz + 1.5) / 16.0 * size)[:, None])
    _add_tube(o, P, r_tube, "metal", tag, n=8, flat=.85, N=n, close=True, dim=1.02, line=.44)


def diamond_charm(o, c, normal, w=4.6, h=8.0, tag="body"):
    c = np.asarray(c, float)
    right, up, n = _orient_basis(normal)
    P = np.array([up * h, right * w, -up * h, -right * w])
    V = np.vstack([c + P, c + n * 2.8, c - n * 1.4])
    F = [(i, (i + 1) % 4, 4) for i in range(4)] + [((i + 1) % 4, i, 5) for i in range(4)]
    if np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][2]] - V[F[0][0]]) @ n < 0:
        F = [f[::-1] for f in F]
    o.put(V, F, np.tile([[-1.0, 0.0]], (6, 1)), "metal", tag, None, .45, np.array([.95, 1.0, .86, 1.0, 1.15, .75]))


# ------------------------------------------------------------------ 身体 SDF（丸みと重みのある自然なドロップ型）
def _body_sdf_builder():
    base_T = torso(NAPE(-8.5), slim=True)
    arms = [Arm(s, ARMW, ARMD) for s in (1, -1)]

    # 頂点をとがらせず、鎖骨下からなだらかに膨らんで丸く落ち着くプロポーション（pre-warp mm）
    C_L = np.array([56.0, -118.0, 1296.0])
    TOP_L = np.array([42.0, -76.0, 1408.0])
    R_LO = 65.5
    R_HI = 29.0
    OPEN = np.radians(6.5)
    DROP = 1.05

    def torso_with_bust(P):
        P = np.asarray(P, float)
        orig_shape = P.shape
        Q = P.reshape(-1, 3)
        d0 = base_T(Q)

        q = np.stack([np.abs(Q[:, 0]), Q[:, 1], Q[:, 2]], 1)
        v = q - C_L
        s, k = np.sin(OPEN), np.cos(OPEN)
        vr = np.stack([v[:, 0] * k + v[:, 1] * s, -v[:, 0] * s + v[:, 1] * k, v[:, 2]], 1)
        vr[:, 2] = np.where(vr[:, 2] < 0.0, vr[:, 2] / DROP, vr[:, 2])
        t = TOP_L - C_L
        tr = np.array([t[0] * k + t[1] * s, -t[0] * s + t[1] * k, t[2]])
        d_lobe = capsule(vr, (0.0, 0.0, 0.0), tr, R_LO, R_HI)
        # 先端を広く丸める楕円体で、とがり・球っぽさを両方抑える
        d_full = ellipsoid(vr, (-2.0, -10.0, -6.0), (59.0, 56.0, 61.0))
        d_each = sdf_smin(d_lobe, d_full, 22.0)

        z = Q[:, 2]
        x_abs = q[:, 0]
        front = smoothstep(20.0, -40.0, Q[:, 1])
        k_up = 36.0 * smoothstep(1275.0, 1365.0, z)
        k_dn = 15.0 + 10.0 * smoothstep(55.0, 18.0, x_abs)
        k_side = 26.0 * smoothstep(70.0, 128.0, x_abs)
        d_out = sdf_smin(d0, d_each, np.maximum(np.maximum(k_up, k_dn), k_side))
        return lerp(d0, d_out, front).reshape(orig_shape[:-1])

    def full_with_arms(P):
        P = np.asarray(P, float)
        o = torso_with_bust(P)
        q = 26.0 * smoothstep(1330.0, 1395.0, P[..., 2]) + 1.0
        for g in arms:
            o = sdf_smin(o, g(P), q)
        return o

    return base_T, torso_with_bust, full_with_arms


def _project_surface(F, P, gap=0.0, n=7):
    Q = np.asarray(P, float).copy()
    for _ in range(n):
        d = F(Q) - gap
        g = unit(grad(F, Q, 1.0))
        Q = Q - g * (d * 0.72)[..., None]
    return Q


def _press_on(F, x, z, lift=0.0, y0=-260.0):
    P = np.stack(np.broadcast_arrays(np.asarray(x, float), y0, np.asarray(z, float)), -1).astype(float)
    for _ in range(36):
        P[..., 1] += np.clip(F(P) - lift, -28.0, 48.0) * 0.78
    P[..., 1] = np.minimum(P[..., 1], 40.0)
    return P


# ------------------------------------------------------------------ 模様・刺繍ヘルパー（輪郭のシャープな金細工）
def _baroque_scroll(c, mask, x=None, y=None, pitch=26.0, k=1.0):
    xx = c.X if x is None else x
    yy = c.Y if y is None else y
    a = np.sin(xx * (2 * PI / pitch)) * np.cos(yy * (2 * PI / pitch))
    b = np.sin((xx + yy) * (PI / pitch * 1.4)) * np.sin((xx - yy) * (PI / pitch * 1.4))
    vine = smoothstep(.16, .06, np.abs(a - .35 * b))
    mx = np.mod(xx + pitch / 2, pitch) - pitch / 2
    my = np.mod(yy + pitch / 2, pitch) - pitch / 2
    petal = smoothstep(3.2, 2.0, np.hypot(mx, my) - 2.4 * np.abs(np.cos(np.arctan2(my, mx) * 2.0)))
    pat = np.clip(vine * .88 + petal * .98, 0.0, 1.0) * mask * k
    c.p = np.maximum(c.p, pat)
    c.g = np.maximum(c.g, pat * .96)


def _gothic_diamond(c, cx, cy, hw, hh, k=1.0):
    dx = (c.X - cx) / hw
    dy = (c.Y - cy) / hh
    d = np.abs(dx) ** .70 + np.abs(dy) ** .70
    outer = smoothstep(.96, .89, d) * smoothstep(.74, .81, d)
    inner = smoothstep(.38, .31, d)
    cross = smoothstep(.12, .06, np.abs(dx)) * smoothstep(1.34, 1.24, np.abs(dy)) + smoothstep(.11, .06, np.abs(dy)) * smoothstep(1.20, 1.10, np.abs(dx))
    spade = np.clip(outer + inner * .96 + cross * .92, 0.0, 1.0) * k
    c.p = np.maximum(c.p, spade)
    c.g = np.maximum(c.g, spade * .98)


def _celestial_emblem(c, cx, cy, R, k=1.0):
    """背マント用の鋭い八芒星＆ゴシック円環エンブレム（にじみゼロ）。"""
    dx = c.X - cx
    dy = c.Y - cy
    r = np.hypot(dx, dy) + 1e-6
    ang = np.arctan2(dy, dx)
    star4 = np.maximum(np.abs(np.cos(ang)), np.abs(np.sin(ang)))
    rays4 = smoothstep(.18, .08, np.abs(np.sin(ang * 2.0))) * smoothstep(R * 1.05, R * .92, r) * (r > R * .12)
    diag = smoothstep(.11, .05, np.abs(np.cos(ang * 2.0))) * smoothstep(R * .68, R * .60, r) * (r > R * .16)
    ring1 = smoothstep(3.4, 1.6, np.abs(r - R * .48))
    ring2 = smoothstep(2.2, 1.0, np.abs(r - R * .56))
    core = smoothstep(R * .14, R * .10, r)
    pat = np.clip(rays4 * .96 + diag * .88 + ring1 + ring2 * .85 + core, 0.0, 1.0) * k
    # 外枠ひし形ライン
    dd = np.abs(dx / (R * 1.18)) ** .72 + np.abs(dy / (R * 1.48)) ** .72
    frame = smoothstep(.99, .95, dd) * smoothstep(.90, .94, dd)
    pat = np.maximum(pat, frame * .88 * k)
    c.p = np.maximum(c.p, pat)
    c.g = np.maximum(c.g, pat * .98)


# ------------------------------------------------------------------ 腕・脚・ブーツ
def _regalia_arms(o, S):
    B = torso(NAPE(-8.5), slim=True)
    for s in (1, -1):
        A = Arm(s, ARMW, ARMD)
        py = np.linspace(Arm.TOP, 691, 66)
        t = -PI / 2 + 2 * PI * np.linspace(0, 1, 41)
        sh = lambda q: np.stack([s * 8.0 * smoothstep(600, 692, q), -1.0 * smoothstep(600, 692, q), 0 * q], -1)
        G = A.pt(py[:, None] + 0 * t, t[None] + 0 * py[:, None])
        x, z = np.abs(G[..., 0]), G[..., 2]
        w = smoothstep(1335, 1385, z) * smoothstep(74, 94, x) * (1 - smoothstep(1420, 1385, z) * smoothstep(-1.5, -7, S(G)))
        dn = 5 * np.maximum(smoothstep(108, 98, x), smoothstep(143, 131, x) * smoothstep(1384, 1400, z))
        G = lerp(G, settle(G, lambda P: S(P) + dn, 0, lim=40), w[..., None]) + sh(py)[:, None]
        ax = np.stack([np.interp(py, A.PY, A.C[:, i]) for i in range(3)], 1)[:, None] + sh(py)[:, None]
        ln = smoothstep(1, 8, B(G)) * (1 - smoothstep(168, 150, x) * smoothstep(1325, 1345, z) * smoothstep(.35, .55, np.abs(vertex_normals(G.reshape(-1, 3), grid_faces(*G.shape[:2])).reshape(G.shape)[..., 1])))
        o.sheet(G, "skin", "bare" + sgn(s), None, True, None, scale=.25, line=ln.ravel(), out=(G - ax).reshape(-1, 3))

        q = np.linspace(666, 690, 6)
        e = 2.0 * np.sin(PI * np.linspace(.15, .85, len(q)))[:, None, None]
        g = np.array([np.interp(q, A.PY, v) for v in (A.w, A.d)])
        C = np.stack([np.interp(q, A.PY, A.C[:, i]) for i in range(3)], 1) + sh(q)
        SS = np.stack([np.interp(q, A.PY, A.S[:, i]) for i in range(3)], 1) * s
        H = C[:, None] + SS[:, None] * (np.sin(t)[None, :, None] * (g[0][:, None, None] + 1.4 + e)) + np.array([0, -1.0, 0]) * (np.cos(t)[None, :, None] * (g[1][:, None, None] + 1.4 + e))
        def p_cuff(c):
            c.p = np.maximum(c.p, smoothstep(.18, .08, c.v) + smoothstep(.82, .92, c.v))
            c.g = np.maximum(c.g, c.p)
        o.sheet(H, "shirt", "bare" + sgn(s), p_cuff, True, None, out=(H - C[:, None]).reshape(-1, 3), lip="tb", thick=2.2, deep=3)
        c_mid = C[3] + SS[3] * (g[0][3] + 2.6)
        gem_dome(o, c_mid, SS[3], 4.6, 2.8, "satin", "rigid" + sgn(s), facets=8)
        diamond_charm(o, c_mid - SS[3] * 0.4, SS[3], 6.0, 7.2, "rigid" + sgn(s))


def _regalia_legs_and_boots(o):
    for s in (1, -1):
        L = Form([(z, s * x - 6.0, w, f, b, e) for z, x, w, f, b, e in BARE])
        u = np.linspace(0, 1, 45)
        t = (-PI / 2 + 2 * PI * u) * s
        z_leg = np.concatenate([np.linspace(890, 580, 26), np.linspace(568, 430, 12)])
        G = L.pt(z_leg[:, None] + 0 * t, t[None] + 0 * z_leg[:, None])
        def p_leg(c):
            zz = c.P[..., 2]
            c.shade(np.exp(-((zz - 520) / 38) ** 2) * smoothstep(20, 80, c.P[..., 1]), .14)
        o.sheet(G, "skin", "leg" + sgn(s), p_leg, True, None, scale=.25, out=(G - G.mean(1, keepdims=True)).reshape(-1, 3))

        z_top_base = 528.0
        zb_rows = [(z, s * x - 6.0, w + 3.0, f - 3.2, b + 3.2, e) for z, x, w, f, b, e in BARE if 545 >= z >= 44]
        zb_rows = [(566.0, s * 73.5 - 6.0, 50.5, -56.0, 62.5, 2.1)] + zb_rows + [(26, s * 73.0 - 6.0, 41.5, -148.0, 88.0, 2.15), (18, s * 73.0 - 6.0, 40.0, -146.0, 85.0, 2.15)]
        seen = {}
        for row in zb_rows:
            seen[row[0]] = row
        B_form = Form(sorted(seen.values(), key=lambda r: r[0]))
        q = np.linspace(0.0, 1.0, 38)
        tb = (-PI / 2 + 2 * PI * np.linspace(0, 1, 49)) * s
        z_hi = z_top_base + 34.0 * np.clip(np.cos(tb), 0, 1) ** 1.4 - 12.0 * np.clip(-np.cos(tb), 0, 1)
        Z = lerp(z_hi[None], 18.0, q[:, None])
        BG = B_form.pt(Z, tb[None] + 0 * q[:, None])
        cx = s * 73.0 - 6.0
        BG[..., 0] = cx + (BG[..., 0] - cx) * (1.0 - .32 * smoothstep(-95.0, -152.0, BG[..., 1]) * smoothstep(95.0, 40.0, BG[..., 2]))
        BG[..., 2] += 4.5 * smoothstep(-105.0, -150.0, BG[..., 1]) * smoothstep(65.0, 18.0, BG[..., 2])
        BG[..., 2] += 20.0 * smoothstep(-10.0, 72.0, BG[..., 1]) * smoothstep(115.0, 26.0, BG[..., 2])

        def p_boot(c):
            zz, yy = c.P[..., 2], c.P[..., 1]
            c.p = np.maximum(c.p, smoothstep(.042, .016, c.v))
            c.p = np.maximum(c.p, .85 * smoothstep(.016, .005, np.abs(c.v - .085)))
            c.p = np.maximum(c.p, .72 * smoothstep(.012, .004, np.abs(c.u - .25)) * (c.v > .09) * (c.v < .82))
            c.g = np.maximum(c.g, .55 * smoothstep(-100, -142, yy) * np.exp(-((zz - 44) / 14) ** 2))
            c.g = np.maximum(c.g, c.p * .95)
            c.shade(smoothstep(32, 18, zz), .30)

        o.sheet(BG, "leather", "leg" + sgn(s), p_boot, True, None, out=(BG - BG.mean(1, keepdims=True)).reshape(-1, 3), lip="t", thick=2.8, deep=6)
        _add_tube(o, BG[0], 2.2, "metal", "leg" + sgn(s), n=7, close=True, dim=1.02, line=.42)
        top_front = BG[1, 12]
        n_tf = unit(np.array([s * .14, -1.0, .18]))
        compass_star(o, top_front + n_tf * 2.2, n_tf, R=18.0, depth=4.0, gem_r=4.6, tag="leg" + sgn(s), n_pts=4, long_down=1.45)

        for zb in (142.0, 488.0):
            tg = "leg" + sgn(s) if zb > 400 else "shoe" + sgn(s)
            z_band = np.array([zb + 9.0, zb - 9.0])
            SB = B_form.pt(z_band[:, None] + 0 * tb, tb[None] + 0 * z_band[:, None])
            SB += unit((SB - np.array([cx, 10.0, 0.0])) * [1, 1, 0]) * 2.4
            o.sheet(SB, "leather", tg, None, True, None, out=(SB - SB.mean(1, keepdims=True)).reshape(-1, 3), lip="tb", thick=2.0, deep=3)
            bk = B_form.pt(np.array(zb), np.array(s * PI * .50)) + np.array([s * 2.8, 0.0, 0.0])
            heart_ring(o, bk, np.array([s * 1.0, -.12, 0.0]), size=8.0, r_tube=1.6, tag=tg)

        a = np.linspace(0, 2 * PI, 41)
        for y0, y1, z0, z1, w, heel in ((-156, -24, 0, 19, 1.02, False), (32, 82, 0, 38, .62, True)):
            sec = lambda zz, e: np.stack([
                cx + np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .92 * 40.5 * w * e,
                (y0 + y1) / 2 - np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .92 * (y1 - y0) / 2 * e,
                zz + (3.5 * smoothstep(-105, -152, (y0 + y1) / 2 - np.cos(a) * (y1 - y0) / 2) if not heel else 0 * a)
            ], 1)
            SG = np.array([sec(z0, .05), sec(z0, .94), sec(z0 + 2.5, 1.0), sec(z1, 1.0), sec(z1 + 1.0, .6)])
            SG[..., 0] = cx + (SG[..., 0] - cx) * (1.0 - .22 * smoothstep(-95.0, -150.0, SG[..., 1]))
            o.sheet(SG, "sole", "shoe" + sgn(s), None, True, None, out=((SG - SG.mean((0, 1))) * [1, 1, 3]).reshape(-1, 3))


# ------------------------------------------------------------------ メイン衣装
def regalia(o):
    """儀礼装（黒・白・深紅・金の豪華ゴシック軍服スタイル）。"""
    o.bust = 0.0
    o.fa = 0.0
    base_T, B_sdf, S_arms = _body_sdf_builder()

    _regalia_arms(o, S_arms)
    _regalia_legs_and_boots(o)

    # 1. 自然なドロップ型上半身の素肌（外側から中心軸へ放射状に当てて、折り返し・法線反転ゼロにする）
    t = np.concatenate([np.linspace(-PI, -0.56 * PI, 27)[:-1], np.linspace(-0.56 * PI, 0.56 * PI, 109), np.linspace(0.56 * PI, PI, 27)[1:]])
    z = np.concatenate([np.linspace(1488.0, 1385.0, 26), np.linspace(1382.0, 1188.0, 74), np.linspace(1184.0, 996.0, 32)])
    G0 = base_T.pt(z[:, None] + 0 * t, t[None] + 0 * z[:, None])
    front_mask = smoothstep(38.0, -18.0, G0[..., 1])
    # 中心軸 (0, 10, z) から外側 260mm の点から内側へ探索し、必ず最前面（胸の表側）へ着地させる
    rad_dir = unit(np.stack([np.sin(t), -np.cos(t), np.zeros_like(t)], -1))
    axis_pt = np.stack([np.zeros_like(z), np.full_like(z, 10.0), z], -1)[:, None, :]
    r_hi = np.full((len(z), len(t)), 260.0)
    r_lo = np.full((len(z), len(t)), 20.0)
    for _ in range(18):
        rm = 0.5 * (r_lo + r_hi)
        Pm = axis_pt + rad_dir[None] * rm[..., None]
        inside = B_sdf(Pm) < 0.0
        r_lo = np.where(inside, rm, r_lo)
        r_hi = np.where(inside, r_hi, rm)
    G_f = axis_pt + rad_dir[None] * (0.5 * (r_lo + r_hi))[..., None]
    # 脇の上端だけ腕との融合面へなじませる
    G_a = shoulder(G0, S_arms, 0.0, "body")
    w_sh = smoothstep(1355.0, 1405.0, G0[..., 2]) * smoothstep(92.0, 136.0, np.abs(G0[..., 0])) * (1.0 - front_mask)
    G = lerp(lerp(G0, G_f, front_mask[..., None]), G_a, w_sh[..., None])
    G = to_neck(G, t, r=-1.4)
    # メッシュ自体と解析勾配の両方を確認し、滑らかな外向き法線を使う
    N_skin = unit(grad(B_sdf, G, 1.4))
    N_neck = unit((G - np.array([0.0, 22.0, 1500.0])) * [1, 1, 0])
    N_skin = unit(lerp(N_skin, N_neck, smoothstep(1476.0, 1502.0, G[..., 2])[..., None]))
    # 万一極端な下胸折れ目でわずかに逆を向いても、水平外向き成分で安全に補正
    N_rad = unit(np.stack([G[..., 0], G[..., 1] - 10.0, np.zeros_like(G[..., 2])], -1))
    N_skin = unit(np.where((N_skin * N_rad).sum(-1, keepdims=True) < 0.05, lerp(N_rad, N_skin, 0.25), N_skin))

    def p_skin(c):
        x, y, zz = np.moveaxis(c.P, -1, 0)
        ax = np.abs(x)
        fr = smoothstep(20.0, -50.0, y)
        clv = np.exp(-((zz - 1432.0 + .06 * ax) / 8.0) ** 2) * smoothstep(18, 42, ax) * smoothstep(120, 85, ax)
        clev = np.exp(-(ax / 14.0) ** 2) * smoothstep(1365.0, 1300.0, zz) * smoothstep(1220.0, 1265.0, zz)
        under = np.exp(-((zz - 1222.0 - .0025 * (ax - 55.0) ** 2) / 14.0) ** 2) * smoothstep(125, 85, ax)
        navel = np.exp(-(x / 4.0) ** 2 - ((zz - 1110.0) / 8.0) ** 2)
        c.shade(fr * (clv * .14 + clev * .24 + under * .20 + navel * .18), 1.0)

    o.sheet(G, "skin", "body", p_skin, True, None, N=N_skin, scale=.25, soft=(1.4, 1.4), out=((G - np.array([0.0, 6.0, 0.0])) * [1, 1, 0]).reshape(-1, 3))

    # 2. ハイウエスト黒サテン＆金刺繍ボトムス（深紅裏地と明確に分かれるよう少し長めの端正カット）
    hip = Form(HIPS, -1.8)
    z_bt = np.linspace(1078.0, 878.0, 36)
    t_bt = np.linspace(-PI, PI, 89)
    GB = hip.pt(z_bt[:, None] + 0 * t_bt, t_bt[None] + 0 * z_bt[:, None])
    def cut_shorts(P):
        ang = np.arctan2(P[..., 0], -P[..., 1])
        wt = 1046.0 + 28.0 * np.exp(-((np.abs(ang) - 0.55) / 0.42) ** 2) + 8.0 * np.exp(-(ang / 0.25) ** 2)
        hb = 898.0 + 28.0 * np.exp(-((np.abs(ang) - 1.57) / 0.72) ** 2)
        return np.minimum(wt - P[..., 2], P[..., 2] - hb)
    GB_lift = GB + unit((GB - np.array([0.0, 4.0, 0.0])) * [1, 1, 0]) * 3.8
    def p_shorts(c):
        x, y, zz = np.moveaxis(c.P, -1, 0)
        q = cut_shorts(c.P)
        c.p = np.maximum(c.p, smoothstep(8.0, 2.0, q))
        c.p = np.maximum(c.p, .85 * smoothstep(2.0, 0.4, np.abs(q - 11.5)))
        _baroque_scroll(c, smoothstep(1062, 1020, zz) * smoothstep(922, 965, zz) * smoothstep(42, 85, np.abs(x)), pitch=34.0, k=.72)
        _gothic_diamond(c, c.W * .5, 42.0, 16.0, 26.0, k=.94)
        c.g = np.maximum(c.g, c.p * .95)
    o.sheet(GB_lift, "shirt", "hips", p_shorts, True, None, hole=cut_shorts, thick=2.8, deep=6, lip="", lvl=2, line=smoothstep(1.0, 8.0, cut_shorts(GB_lift.reshape(-1, 3))))

    # 腰チェーン＆サファイア星ペンダント
    hip_f = lambda a, z: hip.pt(np.array(z), np.array(a)) + unit(np.array([np.sin(a), -np.cos(a), 0.0])) * 6.8
    p_l, p_c, p_r = hip_f(0.85, 1058.0), hip_f(0.0, 1030.0), hip_f(-0.85, 1058.0)
    p_bl, p_br = hip_f(2.2, 1052.0), hip_f(-2.2, 1052.0)
    gold_chain(o, p_l, p_c, sag=18.0, r=2.1, tag="hips", out_vec=[0, -1, 0], bow=12.0, n=28)
    gold_chain(o, p_c, p_r, sag=18.0, r=2.1, tag="hips", out_vec=[0, -1, 0], bow=12.0, n=28)
    gold_chain(o, p_l, p_bl, sag=16.0, r=1.9, tag="hips", out_vec=[1, 0, 0], bow=10.0, n=24)
    gold_chain(o, p_r, p_br, sag=16.0, r=1.9, tag="hips", out_vec=[-1, 0, 0], bow=10.0, n=24)
    p_drop = hip_f(0.92, 1044.0)
    n_drop = unit(np.array([0.8, -0.6, 0.0]))
    compass_star(o, p_drop + n_drop * 4.0, n_drop, R=18.0, depth=4.5, gem_r=4.8, tag="hips", n_pts=4, long_down=1.55)
    gold_tassel(o, p_drop + n_drop * 3.0 + [0, 0, -28.0], L=42.0, r=7.0, tag="hips")

    # 左太もものガーター（BARE 断面を使って密着させ、突き抜け・欠けを防ぐ）
    bare_L = Form([(z, x - 6.0, w, f, b, e) for z, x, w, f, b, e in BARE], 2.2)
    zt = np.array([826.0, 806.0])
    tt = np.linspace(-PI, PI, 49)
    GT = bare_L.pt(zt[:, None] + 0 * tt, tt[None] + 0 * zt[:, None])
    def p_garter(c):
        c.p = np.maximum(c.p, smoothstep(.16, .06, c.v) + smoothstep(.84, .94, c.v))
        c.g = np.maximum(c.g, c.p)
    o.sheet(GT, "leather", "legL", p_garter, True, None, out=(GT - GT.mean(1, keepdims=True)).reshape(-1, 3), lip="tb", thick=2.0, deep=3)
    gt_front = bare_L.pt(np.array(816.0), np.array(0.28)) + np.array([1.2, -3.0, 0.0])
    heart_ring(o, gt_front, np.array([0.28, -0.96, 0.0]), size=8.5, r_tube=1.8, tag="legL")
    gold_chain(o, hip_f(0.72, 1018.0), gt_front + [0, -1, 8], sag=16.0, r=1.5, tag="legL", out_vec=[0.6, -0.8, 0], bow=14.0, n=26)

    # 3. 黒サテン＆金刺繍ビキニトップ（やや広く豊かなカップ形、下胸バンドと隙間ゼロで接続）
    for s in (1, -1):
        u = np.linspace(0.0, 1.0, 35)
        v = np.linspace(0.0, 1.0, 35)
        uu, vv = np.meshgrid(u, v)
        z_top = 1344.0
        z_bot = 1218.0 + 14.0 * (uu * 2.0 - 1.0) ** 2
        Z_c = lerp(z_top, z_bot, vv)
        w_in = lerp(54.0, 10.0, vv ** .74)
        w_out = lerp(67.0, 124.0, vv ** .74)
        X_c = s * lerp(w_in, w_out, uu)
        C_raw = _press_on(B_sdf, X_c, Z_c, lift=1.6)
        N_c = unit(grad(B_sdf, C_raw, 1.2))
        def p_cup(c):
            ed = np.minimum(np.minimum(c.u, 1.0 - c.u), 1.0 - c.v)
            c.p = np.maximum(c.p, smoothstep(.095, .038, ed))
            c.p = np.maximum(c.p, .94 * smoothstep(.028, .012, np.abs(c.u - .52)))
            _baroque_scroll(c, smoothstep(.34, .12, ed) * (c.v > .12), pitch=20.0, k=.94)
            c.g = np.maximum(c.g, c.p * .96 + .30 * np.exp(-((c.u - .48) / .24) ** 2 - ((c.v - .42) / .26) ** 2))
        o.sheet(C_raw, "shirt", "body", p_cup, False, None, N=N_c, thick=2.0, lip="blr", deep=4, lvl=3, cast=.22, out=N_c.reshape(-1, 3))

        for pts_line, rad in ((C_raw[:, 0], 1.8), (C_raw[:, -1], 1.8), (C_raw[-1, :], 2.0), (C_raw[:, 18], 1.5)):
            _add_tube(o, pts_line + unit(grad(B_sdf, pts_line, 1.2)) * .7, rad, "metal", "body", n=6, dim=1.06, line=.42)

        apex = C_raw[0, 17]
        n_ap = unit(grad(B_sdf, apex, 1.2))
        heart_ring(o, apex + n_ap * 1.6 + [0, 0, 4.5], n_ap, size=5.0, r_tube=1.2, tag="body")
        diamond_charm(o, apex + n_ap * 2.4 + [0, 0, -5.0], n_ap, w=4.2, h=7.8, tag="body")

        st_pts = spline(np.array([
            apex + n_ap * 1.2 + [0, 0, 5.5],
            [s * 59.0, -104.0, 1404.0],
            [s * 54.0, -56.0, 1458.0],
            [s * 48.0, 14.0, 1474.0],
            [s * 34.0, 58.0, 1454.0],
        ], float), 28)
        st_proj = _project_surface(B_sdf, st_pts, gap=1.8, n=6)
        _add_tube(o, st_proj, 2.0, "shirt", "body", n=6, flat=.55, line=.50)
        mid_st = st_proj[8]
        n_ms = unit(grad(B_sdf, mid_st, 1.2))
        diamond_charm(o, mid_st + n_ms * 1.4, n_ms, w=4.0, h=6.0, tag="body")

        h_pt = _press_on(B_sdf, np.array(s * 50.0), np.array(1218.0), lift=2.6)
        n_h = unit(grad(B_sdf, h_pt, 1.2))
        heart_ring(o, h_pt, n_h, size=9.2, r_tube=1.8, tag="body")

        rb_z = np.linspace(1212.0, 1066.0, 24)
        rb_x = np.linspace(s * 50.0, s * 46.0, 24)
        rb_P = _press_on(B_sdf, rb_x, rb_z, lift=1.8)
        _add_tube(o, rb_P, 3.1, "shirt", "body", n=6, flat=.40, line=.50)
        low_pt = rb_P[-1]
        n_lp = unit(grad(B_sdf, low_pt, 1.2))
        diamond_charm(o, low_pt + n_lp * 1.5, n_lp, w=4.4, h=6.0, tag="body")

        mid_in = _press_on(B_sdf, np.linspace(s * 42.0, s * 5.0, 10), np.linspace(1220.0, 1230.0, 10), lift=1.8)
        _add_tube(o, mid_in, 2.0, "shirt", "body", n=6, flat=.52, line=.48)

    t_ub = np.linspace(0.56, 2 * PI - 0.56, 56)
    z_ub = np.array([1234.0, 1220.0])
    UB = base_T.pt(z_ub[:, None] + 0 * t_ub, t_ub[None] + 0 * z_ub[:, None])
    UB = _project_surface(B_sdf, UB, gap=1.2, n=5)
    def p_ub(c):
        c.p = np.maximum(c.p, smoothstep(.20, .08, c.v) + smoothstep(.80, .92, c.v))
        c.g = np.maximum(c.g, c.p * .95)
    o.sheet(UB, "shirt", "body", p_ub, False, None, lip="tb", thick=2.0, deep=3, lvl=2)

    # 4. 首にぴったり沿う黒チョーカー & シルクネクタイ + 大きめのサファイア十字ブローチ
    a_ck = np.linspace(-PI, PI, 65)
    z_ck_bot = 1464.0 + 16.0 * (1.0 - np.cos(a_ck)) * .5
    z_ck_top = z_ck_bot + 16.0
    CK = np.stack([
        np.stack([np.sin(a_ck) * 48.0, 20.0 - np.cos(a_ck) * 45.0, z_ck_top], 1),
        np.stack([np.sin(a_ck) * 51.0, 20.0 - np.cos(a_ck) * 48.0, z_ck_bot], 1),
    ])
    CK = _project_surface(B_sdf, CK, gap=1.6, n=6)
    def p_ck(c):
        c.p = np.maximum(c.p, smoothstep(.16, .05, c.v) + smoothstep(.84, .95, c.v))
        c.g = np.maximum(c.g, c.p * .90)
    o.sheet(CK, "shirt", "collar", p_ck, True, None, lip="tb", thick=2.0, deep=3, out=((CK - np.array([0, 20.0, 1480.0])) * [1, 1, .1]).reshape(-1, 3))

    # 結び目（チョーカーからそのまま繋がるよう、表面へ押し当てて立体化）
    kn_u = np.linspace(-1.0, 1.0, 11)
    kn_v = np.linspace(0.0, 1.0, 10)
    ku, kv = np.meshgrid(kn_u, kn_v)
    kw = lerp(17.5, 10.2, kv)
    kx = ku * kw
    kz = lerp(1474.0, 1436.0, kv)
    kn_lift = 3.2 + 8.5 * (1.0 - ku ** 2) * (0.55 + 0.45 * np.sin(kv * PI))
    KN = _press_on(B_sdf, kx, kz, lift=kn_lift)
    def p_kn(c):
        c.shade(np.exp(-((c.u - .30) / .18) ** 2) * .20 + smoothstep(.82, 1.0, c.v) * .24, 1.0)
        c.g = np.maximum(c.g, .44 * np.exp(-((c.u - .58) / .22) ** 2))
    o.sheet(KN, "shirt", "collar", p_kn, False, None, thick=5.5, lip="tblr", deep=4, lvl=4, out=np.tile([0.0, -0.94, 0.34], (KN.size // 3, 1)))

    # ネクタイの剣先: 胸元の谷間を自然にまたぎ、胸下はまっすぐ下へ垂れる
    tie_z = np.linspace(1442.0, 1142.0, 48)
    tie_u = np.linspace(-1.0, 1.0, 15)
    tu, tz = np.meshgrid(tie_u, tie_z)
    t_hw = np.interp(tz[:, 0], [1142, 1170, 1265, 1365, 1442], [1.5, 25.0, 23.0, 17.0, 10.2])[:, None]
    TX = tu * t_hw
    samp_y = []
    for zz in tie_z:
        pts_c = _press_on(B_sdf, np.linspace(-24.0, 24.0, 11), np.full(11, zz), lift=3.2)
        samp_y.append(pts_c[:, 1].min())
    samp_y = gaussian_filter1d(np.array(samp_y), 2.8)
    belly_y = np.interp(tie_z, [1142, 1195, 1245, 1295, 1375, 1442], [-128.0, -138.0, -158.0, -172.0, -142.0, -82.0])
    y_hang = np.minimum(samp_y, belly_y)
    y_hang = lerp(y_hang, belly_y, smoothstep(1250.0, 1195.0, tie_z) * .65)
    TY = y_hang[:, None] - 3.6 * (1.0 - tu ** 2)
    TG = np.stack([TX, TY, tz], -1)
    def p_tie(c):
        c.p = np.maximum(c.p, smoothstep(.072, .028, np.minimum(c.u, 1.0 - c.u)))
        _gothic_diamond(c, c.W * .5, c.H * .77, c.W * .34, c.H * .11, k=1.0)
        _gothic_diamond(c, c.W * .5, c.H * .61, c.W * .16, c.H * .05, k=.90)
        c.g = np.maximum(c.g, c.p * .96 + .32 * np.exp(-((c.u - .38) / .20) ** 2))
    o.sheet(TG, "shirt", "body", p_tie, False, None, thick=2.6, lip="blr", deep=4, lvl=4, cast=.26, out=np.tile([0.0, -1.0, 0.0], (TG.size // 3, 1)))

    # サファイア十字ブローチ（結び目の中心下寄りに密着）
    cb_pos = KN[6, 5] + np.array([0.0, -3.5, 0.0])
    cross_brooch(o, cb_pos, np.array([0.0, -0.92, 0.39]), w=20.0, h_up=19.0, h_dn=32.0, gem_r=7.2, tag="body")

    # 5. 肩掛けの豪華ゴシック軍服コート（襟・肩当て・マントのすき間を完全に閉じる）
    a_c = np.radians(np.linspace(38.0, 322.0, 57))
    fc = smoothstep(32.0, 125.0, np.abs((np.degrees(a_c) + 180.0) % 360.0 - 180.0))
    qc = np.linspace(0.0, 1.0, 7)[:, None]
    r_c = lerp(84.0, 68.0, qc) + 12.0 * (1.0 - fc)[None] * qc
    z_c = lerp(1442.0, lerp(1484.0, 1528.0, fc), qc)
    CC = np.stack([np.sin(a_c) * r_c, 18.0 - np.cos(a_c) * r_c * lerp(.90, 1.0, fc), z_c], -1)
    def p_collar(c):
        c.p = np.maximum(c.p, smoothstep(.09, .03, c.v) + smoothstep(.91, .97, c.v))
        for u0 in (.08, .92):
            _gothic_diamond(c, c.W * u0, c.H * .50, 20.0, 14.0, k=.96)
        c.g = np.maximum(c.g, c.p * .96)
    o.sheet(CC, "main", "collar", p_collar, False, None, thick=3.0, lip="tblr", lining="accent", deep=6, lvl=5, out=((CC - np.array([0, 18.0, 1490.0])) * [1, 1, .2]).reshape(-1, 3))
    _add_tube(o, CC[-1], 2.2, "metal", "collar", n=6, dim=1.08, line=.42)

    n_cp, m_cp = 121, 48
    g_deg = np.linspace(38.0, 322.0, n_cp)
    g_rad = np.radians(g_deg)
    q_cp = np.linspace(0.0, 1.0, m_cp)[:, None]
    wave = (np.sin(np.radians(g_deg * 8.0)) * .55 + np.sin(np.radians(g_deg * 15.0 + 30.0)) * .45)[None]
    fold_amp = 1.0 + .062 * wave * q_cp ** 1.05
    # 上端を首・立ち襟の内側へしっかり引き込み、側面から見た後ろの隙間を完全に塞ぐ
    rx = lerp(138.0, 286.0, q_cp ** .80)
    ry_f = lerp(70.0, 118.0, q_cp ** .90)
    ry_b = lerp(76.0, 218.0, q_cp ** .80)
    cx_cp = np.sin(g_rad)[None] * rx * fold_amp
    cy_cp = 22.0 - np.cos(g_rad)[None] * np.where(np.cos(g_rad)[None] > 0, ry_f, ry_b) * fold_amp
    hem_z = np.interp(np.abs(g_deg - 180.0), [0.0, 50.0, 98.0, 142.0], [428.0, 496.0, 588.0, 710.0])
    top_z = np.interp(np.abs(g_deg - 180.0), [0.0, 42.0, 92.0, 126.0, 142.0], [1480.0, 1472.0, 1452.0, 1434.0, 1422.0])
    Z_cp = lerp(top_z[None], hem_z[None], q_cp) - 8.0 * wave * q_cp
    arm_clear = smoothstep(1380.0, 1240.0, Z_cp) * smoothstep(95.0, 145.0, np.abs(cx_cp))
    cy_cp = cy_cp + 30.0 * arm_clear * smoothstep(45.0, -35.0, cy_cp)
    CP = np.stack([cx_cp, cy_cp, Z_cp], -1)

    def p_cape(c):
        c.p = np.maximum(c.p, smoothstep(.038, .016, 1.0 - c.v))
        c.p = np.maximum(c.p, .88 * smoothstep(.016, .005, np.abs(c.v - .93)))
        c.p = np.maximum(c.p, smoothstep(.020, .008, np.minimum(c.u, 1.0 - c.u)))
        _celestial_emblem(c, c.W * .50, c.H * .29, 76.0, k=.94)
        _celestial_emblem(c, c.W * .50, c.H * .73, 104.0, k=.96)
        _baroque_scroll(c, smoothstep(.78, .92, c.v) * smoothstep(.98, .93, c.v), pitch=46.0, k=.95)
        _baroque_scroll(c, smoothstep(.09, .01, np.minimum(c.u, 1.0 - c.u)) * (c.v > .12), pitch=38.0, k=.88)
        gd = 38.0 + (322.0 - 38.0) * c.u
        wc = np.sin(np.radians(gd * 8.0)) * .55 + np.sin(np.radians(gd * 15.0 + 30.0)) * .45
        g = np.gradient(wc, axis=1)
        g = g / (np.abs(g).max() + 1e-9)
        c.shade(np.clip(-g, 0, 1) * c.v, .28)
        c.g = np.maximum(c.g, c.p * .96)

    o.sheet(CP, "main", "long", p_cape, False, None, thick=3.2, lip="blr", lining="accent", deep=8, lvl=3, out=(CP * [1, 1, 0]).reshape(-1, 3))
    _add_tube(o, CP[-1], 3.2, "metal", "long", n=7, dim=1.06, line=.42)
    for col in (0, -1):
        _add_tube(o, CP[:, col], 2.8, "metal", "long", n=7, dim=1.04, line=.42)

    for z_idx in (6, 10):
        gold_chain(o, CP[z_idx, 24] + [0, 8, 0], CP[z_idx, 60] + [0, 10, -24], sag=24.0, r=2.0, tag="long", out_vec=[0, 1, 0], bow=12.0, n=26)
        gold_chain(o, CP[z_idx, 96] + [0, 8, 0], CP[z_idx, 60] + [0, 10, -24], sag=24.0, r=2.0, tag="long", out_vec=[0, 1, 0], bow=12.0, n=26)

    for col_slice, s in ((slice(0, 12), 1), (slice(-12, None), -1)):
        IP = CP[6:32, col_slice].copy()
        n_ip = unit((IP - np.array([0.0, 22.0, 0.0])) * [-1, -1, 0])
        IP = IP + n_ip * 3.8
        def p_inner(c):
            d1 = np.abs(np.mod(c.X + c.Y, 30.0) - 15.0)
            d2 = np.abs(np.mod(c.X - c.Y, 30.0) - 15.0)
            c.p = np.maximum(c.p, smoothstep(2.2, .6, np.minimum(d1, d2)) * .78)
            c.p = np.maximum(c.p, smoothstep(.08, .02, c.u if c.P[0, 0, 0] > 0 else 1.0 - c.u))
        o.sheet(IP, "lining", "long", p_inner, False, None, thick=1.8, lip="", lvl=2, out=n_ip.reshape(-1, 3))

    for s in (1, -1):
        u_sh = np.linspace(0.0, 1.0, 16)
        v_sh = np.linspace(0.0, 1.0, 16)
        us, vs = np.meshgrid(u_sh, v_sh)
        SX = s * lerp(68.0, 178.0, us)
        SY = lerp(-48.0, 88.0, vs)
        SZ = 1476.0 - 44.0 * us ** 1.65 - 22.0 * (vs - .46) ** 2
        SH = np.stack([SX, SY, SZ], -1)
        SH = _project_surface(S_arms, SH, gap=5.2, n=5)
        def p_sh(c):
            c.p = np.maximum(c.p, smoothstep(.18, .06, 1.0 - c.u) + smoothstep(.12, .04, c.v))
            c.g = np.maximum(c.g, c.p)
        o.sheet(SH, "main", "collar", p_sh, False, None, thick=3.2, lip="tblr", lining="accent", deep=5, lvl=6, out=np.tile([s * .28, -.10, .95], (SH.size // 3, 1)))

        # エポーレット組み紐（肩の丸みに密着）
        for r_idx in (4, 7, 10):
            gold_rope(o, SH[r_idx, 1:-1] + [0, 0, 4.0], r=3.0, pitch=12.0, tag="collar")
        # 肩先の短い金フリンジ（外肩に沿う）
        for r_idx in range(2, 12, 1):
            fp = SH[r_idx, -1] + [s * 2.0, 0.0, -2.0]
            gold_tassel(o, fp, L=38.0, r=4.0, tag="collar", tilt=(s * 4.0, 0.0))

        # 象徴的な白のワイド折り返しラペル（肩に沿いつつ外胸へ優雅に張り出す）
        lu = np.linspace(0.0, 1.0, 18)
        lv = np.linspace(0.0, 1.0, 24)
        uu, vv = np.meshgrid(lu, lv)
        LX_in = lerp(74.0, 118.0, vv) + 12.0 * np.sin(vv * PI)
        LX_out = lerp(152.0, 178.0, vv) + 14.0 * np.sin(vv * PI)
        LZ_top = lerp(1456.0, 1412.0, uu)
        LZ_bot = lerp(1248.0, 1286.0, uu)
        LX = s * lerp(LX_in, LX_out, uu)
        LZ = lerp(LZ_top, LZ_bot, vv)
        # 外側へ向かって奥（肩・背中側）へ丸く回り込ませる
        LY = lerp(-76.0, -138.0, vv) + lerp(-10.0, 42.0, uu ** 1.15) - 6.0 * np.sin(uu * PI)
        LP = np.stack([LX, LY, LZ], -1)
        d_lp = B_sdf(LP)
        push = np.maximum(16.0 - d_lp, 0.0)
        LP[..., 1] -= push * .84
        LP[..., 0] += s * push * .54
        def p_lapel(c):
            ed = np.minimum(np.minimum(c.u, 1.0 - c.u), np.minimum(c.v, 1.0 - c.v))
            c.p = np.maximum(c.p, smoothstep(.09, .035, ed))
            _baroque_scroll(c, smoothstep(.26, .10, ed) * (c.v > .12), pitch=24.0, k=.92)
            _gothic_diamond(c, c.W * .50, c.H * .68, 22.0, 32.0, k=.88)
            c.g = np.maximum(c.g, c.p * .95)
        n_lp_out = np.tile([s * .38, -.92, .10], (LP.size // 3, 1))
        o.sheet(LP, "sub", "body", p_lapel, False, None, thick=3.4, lip="tblr", lining="lining", deep=6, lvl=6, out=n_lp_out)
        for pts_l in (LP[0, :], LP[-1, :], LP[:, 0], LP[:, -1]):
            _add_tube(o, pts_l, 2.7, "metal", "body", n=7, dim=1.06, line=.42)

        # 白ラペル上の八芒星サファイアブローチ + 2 連鎖房
        br_pt = LP[9, 9]
        br_n = unit(np.array([s * .36, -.92, .12]))
        compass_star(o, br_pt + br_n * 5.0, br_n, R=30.0, depth=6.8, gem_r=7.8, tag="body", n_pts=8, long_down=1.28)
        t1 = br_pt + np.array([s * 12.0, -10.0, -68.0])
        t2 = br_pt + np.array([-s * 4.0, -10.0, -56.0])
        gold_chain(o, br_pt + br_n * 4.0, t1 + [0, 0, 6], sag=4.0, r=1.5, tag="body", n=16)
        gold_chain(o, br_pt + br_n * 4.0, t2 + [0, 0, 6], sag=4.0, r=1.5, tag="body", n=16)
        gold_tassel(o, t1, L=42.0, r=7.2, tag="body")
        gold_tassel(o, t2, L=36.0, r=6.2, tag="body")

        # エポーレットからブローチへ垂れる三重ゴールドチェーン
        sh_a = SH[3, -2] + [s * 2.0, -4.0, -2.0]
        sh_b = SH[1, -4] + [s * 2.0, -4.0, -2.0]
        gold_chain(o, sh_a, br_pt + br_n * 5.0, sag=44.0, r=2.2, tag="body", out_vec=[s * .7, -.7, 0], bow=20.0, n=36)
        gold_chain(o, sh_b, br_pt + br_n * 4.0, sag=26.0, r=1.9, tag="body", out_vec=[s * .6, -.8, 0], bow=14.0, n=32)
        gold_chain(o, sh_a + [0, 12, -2], br_pt + np.array([s * 24.0, -2.0, -28.0]), sag=58.0, r=2.0, tag="body", out_vec=[s * .9, -.4, 0], bow=24.0, n=40)
        # ラペル下端からマント前端へ流す飾緒ロープ
        low_sw = CP[18, 1 if s > 0 else -2] + np.array([s * 2.0, -6.0, 0.0])
        gold_rope(o, _catenary(br_pt + br_n * 3.0, low_sw, sag=46.0, n=28, out_vec=[s * .8, -.6, 0], bow=24.0), r=2.6, pitch=14.0, tag="body")

    return dict(F=B_sdf)
