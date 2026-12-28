"""儀礼装（regalia）。黒と白のワイドオープンラペル、深紅の裏地、金の装飾鎖と星形ブローチを組み合わせた豪華な衣装。"""
import numpy as np
from .core import *
from .tailor import *
from .sdf import capsule, ellipsoid, smin as sdf_smin
from .outfits import ARMW, ARMD, BARE, NAPE, sgn, to_neck

PI = np.pi


# ------------------------------------------------------------------ 装飾メッシュ部品
def _add_tube(o, P, r, role, tag, n=8, flat=1.0, N=None, dim=1.0, close=False, line=.40):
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
    _add_tube(o, P, rr, "metal", tag, n=8, dim=np.repeat(dim, 8), line=.38)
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
        _add_tube(o, Q, r * 0.72, "metal", tag, n=6, dim=d, line=.36)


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
    o.put(V, F, np.tile([[-1.0, 0.0]], (len(V), 1)), "metal", tag, None, .46, dim)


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
    o.put(V, F, np.tile([[-1.0, 0.0]], (len(V), 1)), role, tag, None, .45, dim)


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
        o.put(np.vstack(Vs), Fs, np.tile([[-1.0, 0.0]], (idx, 1)), "metal", tag, None, .42, np.concatenate(Ds))
    gem_dome(o, c + n * (depth * .45), n, gem_r * 1.32, 3.0, "metal", tag, facets=12)
    gem_dome(o, c + n * (depth * .68), n, gem_r, 5.2, "satin", tag, facets=10)


def heart_ring(o, c, normal, size=8.2, r_tube=1.45, tag="body", line=.34):
    c = np.asarray(c, float)
    right, up, n = _orient_basis(normal)
    t = np.linspace(0, 2 * PI, 44, endpoint=False)
    hx = 16.0 * np.sin(t) ** 3
    hz = 13.0 * np.cos(t) - 5.0 * np.cos(2 * t) - 2.0 * np.cos(3 * t) - np.cos(4 * t)
    P = c[None] + (right[None] * (hx / 16.0 * size)[:, None] + up[None] * ((hz + 1.5) / 16.0 * size)[:, None])
    _add_tube(o, P, r_tube, "metal", tag, n=10, flat=.70, N=n, close=True, dim=1.04, line=line)


def diamond_charm(o, c, normal, w=4.2, h=7.2, tag="body", line=.34):
    c = np.asarray(c, float)
    right, up, n = _orient_basis(normal)
    P = np.array([up * h, right * w, -up * h, -right * w])
    V = np.vstack([c + P, c + n * 2.2, c - n * 1.0])
    F = [(i, (i + 1) % 4, 4) for i in range(4)] + [((i + 1) % 4, i, 5) for i in range(4)]
    if np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][2]] - V[F[0][0]]) @ n < 0:
        F = [f[::-1] for f in F]
    o.put(V, F, np.tile([[-1.0, 0.0]], (6, 1)), "metal", tag, None, line, np.array([.95, 1.0, .86, 1.0, 1.15, .75]))


# ------------------------------------------------------------------ 身体 SDF（鎖骨下からなだらかにつながり、自然な重みと張りを持つ立体シルエット）
# pre-warp mm。大胸筋の立ち上がりと丸みを単一の滴型ロブへ統合し、段差や二重の膨らみを残さない
C_L = np.array([58.0, -98.0, 1338.0])
TOP_L = np.array([45.0, -70.0, 1412.0])
R_LO = 54.0
R_HI = 34.0
OPEN = np.radians(11.0)
DROP = 0.90
PERK = np.radians(11.0)


def _body_sdf_builder():
    base_T = torso(NAPE(-8.5), slim=True)
    arms = [Arm(s, ARMW, ARMD) for s in (1, -1)]

    def _one_lobe(Q, sx):
        q = np.stack([Q[:, 0] * sx, Q[:, 1], Q[:, 2]], 1)
        v = q - C_L
        s, k = np.sin(OPEN), np.cos(OPEN)
        vr = np.stack([v[:, 0] * k + v[:, 1] * s, -v[:, 0] * s + v[:, 1] * k, v[:, 2]], 1)
        tp, tc = np.sin(PERK), np.cos(PERK)
        vr = np.stack([vr[:, 0], vr[:, 1] * tc - vr[:, 2] * tp, vr[:, 1] * tp + vr[:, 2] * tc], 1)
        # 自然な張り感：上側をすっと長く流し、下側は丸く豊かに受け止める
        zn = vr[:, 2]
        vr[:, 2] = np.where(zn < 0.0, zn / DROP, zn / 1.18)
        t = TOP_L - C_L
        tr = np.array([t[0] * k + t[1] * s, -t[0] * s + t[1] * k, t[2]])
        tr = np.array([tr[0], tr[1] * tc - tr[2] * tp, tr[1] * tp + tr[2] * tc])
        tr[2] /= 1.18
        d_tail = capsule(vr, (0.0, -2.0, -2.0), tr, R_LO, R_HI)
        d_full = ellipsoid(vr, (1.0, -14.0, -2.0), (59.0, 68.0, 56.0))
        return sdf_smin(d_tail, d_full, 40.0)

    def torso_with_bust(P):
        P = np.asarray(P, float)
        orig_shape = P.shape
        Q = P.reshape(-1, 3)
        d0 = base_T(Q)
        z = Q[:, 2]
        xa = np.abs(Q[:, 0])
        front = smoothstep(20.0, -45.0, Q[:, 1])

        dL = _one_lobe(Q, 1.0)
        dR = _one_lobe(Q, -1.0)
        k_pair = 28.0 * smoothstep(1340.0, 1400.0, z) + 8.0 * smoothstep(1312.0, 1356.0, z)
        d_pair = sdf_smin(dL, dR, np.maximum(k_pair, 4.5))

        k_up = 54.0 * smoothstep(1340.0, 1432.0, z)
        k_side = 32.0 * smoothstep(64.0, 130.0, xa)
        k_dn = 22.0 + 6.0 * smoothstep(1314.0, 1280.0, z) * smoothstep(64.0, 16.0, xa)
        k_mid = 16.0 + 18.0 * smoothstep(1332.0, 1388.0, z)
        k_all = np.maximum(np.maximum(k_up, k_side), np.maximum(k_dn, k_mid))
        d_out = sdf_smin(d0, d_pair, k_all)

        top_fade = smoothstep(1474.0, 1438.0, z)
        d_res = d0 + (d_out - d0) * top_fade
        return lerp(d0, d_res, front).reshape(orig_shape[:-1])

    def full_with_arms(P):
        P = np.asarray(P, float)
        o = torso_with_bust(P)
        q = 26.0 * smoothstep(1330.0, 1395.0, P[..., 2]) + 1.0
        for g in arms:
            o = sdf_smin(o, g(P), q)
        return o

    return base_T, torso_with_bust, full_with_arms


def _project_surface(F, P, gap=0.0, n=8):
    Q = np.asarray(P, float).copy()
    for _ in range(n):
        d = F(Q) - gap
        g = unit(grad(F, Q, 1.0))
        Q = Q - g * (d * 0.78)[..., None]
    return Q


def _ray_hit(F, origins, dirs, r_lo=20.0, r_hi=130.0, gap=0.0, iters=18):
    """origins から dirs 方向へ二分探索して F(P) = gap へ確実に着地させる（隙間・裏返りゼロ）。"""
    O = np.asarray(origins, float)
    D = unit(np.asarray(dirs, float))
    lo = np.full(O.shape[:-1], float(r_lo))
    hi = np.full(O.shape[:-1], float(r_hi))
    for _ in range(iters):
        m = 0.5 * (lo + hi)
        inside = F(O + D * m[..., None]) < gap
        lo = np.where(inside, m, lo)
        hi = np.where(inside, hi, m)
    return O + D * (0.5 * (lo + hi))[..., None]


def _press_on(F, x, z, lift=0.0, y0=-275.0):
    P = np.stack(np.broadcast_arrays(np.asarray(x, float), y0, np.asarray(z, float)), -1).astype(float)
    for _ in range(38):
        P[..., 1] += np.clip(F(P) - lift, -28.0, 48.0) * 0.78
    P[..., 1] = np.minimum(P[..., 1], 40.0)
    return P


# ------------------------------------------------------------------ 模様・刺繍ヘルパー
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
    dx = c.X - cx
    dy = c.Y - cy
    r = np.hypot(dx, dy) + 1e-6
    ang = np.arctan2(dy, dx)
    rays4 = smoothstep(.18, .08, np.abs(np.sin(ang * 2.0))) * smoothstep(R * 1.05, R * .92, r) * (r > R * .12)
    diag = smoothstep(.11, .05, np.abs(np.cos(ang * 2.0))) * smoothstep(R * .68, R * .60, r) * (r > R * .16)
    ring1 = smoothstep(3.4, 1.6, np.abs(r - R * .48))
    ring2 = smoothstep(2.2, 1.0, np.abs(r - R * .56))
    core = smoothstep(R * .14, R * .10, r)
    pat = np.clip(rays4 * .96 + diag * .88 + ring1 + ring2 * .85 + core, 0.0, 1.0) * k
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
        e = 1.6 * np.sin(PI * np.linspace(.15, .85, len(q)))[:, None, None]
        g = np.array([np.interp(q, A.PY, v) for v in (A.w, A.d)])
        C = np.stack([np.interp(q, A.PY, A.C[:, i]) for i in range(3)], 1) + sh(q)
        SS = np.stack([np.interp(q, A.PY, A.S[:, i]) for i in range(3)], 1) * s
        H = C[:, None] + SS[:, None] * (np.sin(t)[None, :, None] * (g[0][:, None, None] + 1.0 + e)) + np.array([0, -1.0, 0]) * (np.cos(t)[None, :, None] * (g[1][:, None, None] + 1.0 + e))
        def p_cuff(c):
            c.p = np.maximum(c.p, smoothstep(.18, .08, c.v) + smoothstep(.82, .92, c.v))
            c.g = np.maximum(c.g, c.p)
        o.sheet(H, "shirt", "bare" + sgn(s), p_cuff, True, None, out=(H - C[:, None]).reshape(-1, 3), lip="tb", thick=1.8, deep=2.5)
        c_mid = C[3] + SS[3] * (g[0][3] + 2.2)
        gem_dome(o, c_mid, SS[3], 4.6, 2.8, "satin", "rigid" + sgn(s), facets=8)
        diamond_charm(o, c_mid - SS[3] * 0.4, SS[3], 6.0, 7.2, "rigid" + sgn(s))


def _regalia_legs_and_boots(o):
    for s in (1, -1):
        L = Form([(z, s * x - 6.0, w, f, b, e) for z, x, w, f, b, e in BARE])
        u = np.linspace(0, 1, 45)
        t = (-PI / 2 + 2 * PI * u) * s
        z_leg = np.concatenate([np.linspace(896, 580, 26), np.linspace(568, 430, 12)])
        G = L.pt(z_leg[:, None] + 0 * t, t[None] + 0 * z_leg[:, None])
        def p_leg(c):
            zz = c.P[..., 2]
            c.shade(np.exp(-((zz - 520) / 38) ** 2) * smoothstep(20, 80, c.P[..., 1]), .14)
        o.sheet(G, "skin", "leg" + sgn(s), p_leg, True, None, scale=.25, out=(G - G.mean(1, keepdims=True)).reshape(-1, 3))

        z_top_base = 528.0
        zb_rows = [(z, s * x - 6.0, w + 2.2, f - 2.4, b + 2.4, e) for z, x, w, f, b, e in BARE if 545 >= z >= 44]
        zb_rows = [(566.0, s * 73.5 - 6.0, 49.5, -55.0, 61.5, 2.1)] + zb_rows + [(26, s * 73.0 - 6.0, 41.0, -148.0, 88.0, 2.15), (18, s * 73.0 - 6.0, 39.5, -146.0, 85.0, 2.15)]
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

        o.sheet(BG, "leather", "leg" + sgn(s), p_boot, True, None, out=(BG - BG.mean(1, keepdims=True)).reshape(-1, 3), lip="t", thick=2.4, deep=5)
        _add_tube(o, BG[0], 1.8, "metal", "leg" + sgn(s), n=7, close=True, dim=1.02, line=.38)
        top_front = BG[1, 12]
        n_tf = unit(np.array([s * .14, -1.0, .18]))
        compass_star(o, top_front + n_tf * 1.8, n_tf, R=18.0, depth=3.8, gem_r=4.6, tag="leg" + sgn(s), n_pts=4, long_down=1.45)

        for zb in (142.0, 488.0):
            tg = "leg" + sgn(s) if zb > 400 else "shoe" + sgn(s)
            z_band = np.array([zb + 9.0, zb - 9.0])
            SB = B_form.pt(z_band[:, None] + 0 * tb, tb[None] + 0 * z_band[:, None])
            SB += unit((SB - np.array([cx, 10.0, 0.0])) * [1, 1, 0]) * 1.6
            o.sheet(SB, "leather", tg, None, True, None, out=(SB - SB.mean(1, keepdims=True)).reshape(-1, 3), lip="tb", thick=1.6, deep=2)
            bk = B_form.pt(np.array(zb), np.array(s * PI * .50)) + np.array([s * 2.2, 0.0, 0.0])
            heart_ring(o, bk, np.array([s * 1.0, -.12, 0.0]), size=8.0, r_tube=1.45, tag=tg)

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
    """儀礼装（チョーカー・上下別構成のインナー・ワイド白ラペル肩掛けマント）。"""
    o.bust = 0.0
    o.fa = 0.0
    base_T, B_sdf, S_arms = _body_sdf_builder()

    _regalia_arms(o, S_arms)
    _regalia_legs_and_boots(o)

    # 1. 上半身の素肌（192x160 の構造化四角グリッドを SDF 上へ投影＋接線方向リラックスで、ポリゴン感ゼロの滑らかな曲面に仕上げる）
    def _dense_axis(lo, hi, n, centers, endpoint=True):
        s = np.linspace(lo, hi, 2400, endpoint=endpoint)
        w = np.ones_like(s)
        for c, rad, amp in centers:
            d = s - c
            w += amp * np.exp(-(d / rad) ** 2)
        cdf = np.cumsum(w)
        cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
        return np.interp(np.linspace(0.0, 1.0, n, endpoint=endpoint), cdf, s)

    nz, nt = 160, 192
    z_rows = _dense_axis(1488.0, 996.0, nz, [(1346.0, 78.0, 3.0)])
    # 前面・胸囲・谷間に列を寄せて横方向も極めて滑らかにする（-PI..+PI を閉じて継ぎ目をなくす）
    th_cols = _dense_axis(-PI, PI, nt, [(0.0, 1.35, 1.1)], endpoint=False)
    zz_g, tt_g = np.meshgrid(z_rows, th_cols, indexing="ij")
    origins_t = np.stack([np.zeros_like(zz_g), np.full_like(zz_g, -10.0), zz_g], -1)
    dirs_t = np.stack([np.sin(tt_g), -np.cos(tt_g), np.zeros_like(tt_g)], -1)
    G = _ray_hit(B_sdf, origins_t, dirs_t, r_lo=25.0, r_hi=220.0, gap=0.0, iters=20)
    # 上下端を固定し、接線方向の格子緩和 + SDF 再投影で下胸〜谷間の四角面を均一かつ滑らかに整える
    for _ in range(10):
        nb_h = 0.5 * (np.roll(G, 1, axis=1) + np.roll(G, -1, axis=1))
        nb_v = np.empty_like(G)
        nb_v[1:-1] = 0.5 * nb_h[1:-1] + 0.25 * (G[:-2] + G[2:])
        step = nb_v[1:-1] - G[1:-1]
        g_n = unit(grad(B_sdf, G[1:-1], 1.0))
        tang = step - (step * g_n).sum(-1, keepdims=True) * g_n
        G[1:-1] = G[1:-1] + tang * 0.55
        d_g = B_sdf(G[1:-1])
        G[1:-1] = G[1:-1] - g_n * np.clip(d_g, -3.0, 3.0)[..., None] * 0.85

    verts = G.reshape(-1, 3)
    # ポリゴン面の平均法線ではなく、解析的 SDF 勾配の厳密な法線で完全に滑らかなシェーディングを行う
    N_skin = unit(grad(B_sdf, verts, 0.9))
    vx0, vy0, vz0 = verts[:, 0], verts[:, 1], verts[:, 2]
    w_uy = smoothstep(38.0, 6.0, np.abs(vx0)) * smoothstep(1348.0, 1396.0, vz0) * smoothstep(-85.0, -135.0, vy0)
    N_skin = unit(lerp(N_skin, np.array([0.0, -0.96, 0.28]), (w_uy * 0.34)[:, None]))
    N_neck = unit((verts - np.array([0.0, 22.0, 1500.0])) * [1, 1, 0])
    N_skin = unit(lerp(N_skin, N_neck, smoothstep(1474.0, 1488.0, verts[:, 2])[:, None]))
    faces_list = grid_faces(nz, nt, wrap=True)
    if (vertex_normals(verts, faces_list) * N_skin).sum() < 0:
        faces_list = [f[::-1] for f in faces_list]
    # 法線方向 7 mm 外側の SDF 距離で物理的な窪み度（0=凸/平坦、1=谷間や付け根の奥）を算出
    probe = 7.0
    occ = np.clip((probe - B_sdf(verts + N_skin * probe)) / 3.2, 0.0, 1.0)
    # 頂点 dim で自然な落ち影（下胸〜上腹部まで柔らかくつなぐ）・控えめなツヤ感を表現
    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]
    vax = np.abs(vx)
    fr = smoothstep(20.0, -45.0, vy)
    clv = np.exp(-((vz - 1440.0 + .06 * vax) / 8.0) ** 2) * smoothstep(18, 42, vax) * smoothstep(126, 90, vax)
    valley = np.exp(-(vax / 11.5) ** 2) * smoothstep(1372.0, 1344.0, vz) * smoothstep(1292.0, 1318.0, vz)
    under_curve = 1282.0 + .0016 * (vax - 58.0) ** 2
    cast_dn = smoothstep(under_curve + 24.0, under_curve + 2.0, vz) * smoothstep(under_curve - 24.0, under_curve - 2.0, vz) * smoothstep(118.0, 82.0, vax) * smoothstep(8.0, 26.0, vax)
    sh_ao = occ * smoothstep(1258.0, 1286.0, vz) * smoothstep(1435.0, 1405.0, vz)
    navel = np.exp(-(vx / 4.2) ** 2 - ((vz - 1110.0) / 8.0) ** 2)
    hi = np.exp(-((vax - 56.0) / 26.0) ** 2 - ((vz - 1372.0) / 24.0) ** 2) * smoothstep(-132.0, -172.0, vy)
    dim_skin = np.clip(1.0 + fr * (hi * .14 - clv * .10 - valley * .12 - cast_dn * .11 - sh_ao * .14 - navel * .18), 0.65, 1.16)
    in_chest = smoothstep(1258.0, 1284.0, vz) * smoothstep(1442.0, 1412.0, vz) * fr
    ln_crease = smoothstep(0.62, 0.14, occ)
    ln_skin = smoothstep(1486.0, 1478.0, vz) * lerp(1.0, np.maximum(ln_crease, 0.10), in_chest) * (1.0 - smoothstep(106.0, 126.0, vax) * smoothstep(1335.0, 1365.0, vz) * smoothstep(-35.0, 10.0, vy))
    o.put(verts, faces_list, np.tile([[-1.0, 0.0]], (len(verts), 1)), "skin", "body", N_skin, line=ln_skin, dim=dim_skin)
    # 首元リング（z=1488 → 1507 で頭部の首穴と完全一致）
    t_nk = np.linspace(-PI, PI, 97)
    z_nk = np.array([1488.0, 1484.0, 1480.0])
    G_nk = to_neck(base_T.pt(z_nk[:, None] + 0 * t_nk, t_nk[None] + 0 * z_nk[:, None]), t_nk, r=-1.4)
    N_nk = unit((G_nk - np.array([0.0, 22.0, 1500.0])) * [1, 1, 0])
    o.sheet(G_nk, "skin", "body", None, True, None, N=N_nk, scale=.25, line=np.repeat(smoothstep(1487.0, 1493.0, G_nk[:, 0, 2]), len(t_nk)), out=N_nk.reshape(-1, 3))

    # 2. メリハリのある腰まわり + 肌密着の黒サテン＆金刺繍ボトムス
    hips_rows = [(z, cx, hw + 9.0 * smoothstep(1060.0, 950.0, z), f, b + 8.0 * smoothstep(1060.0, 935.0, z), e) for z, cx, hw, f, b, e in HIPS]
    hip = Form(hips_rows, -1.2)
    z_bt = np.linspace(1078.0, 882.0, 36)
    t_bt = np.linspace(-PI, PI, 89)
    GB = hip.pt(z_bt[:, None] + 0 * t_bt, t_bt[None] + 0 * z_bt[:, None])
    def cut_shorts(P):
        ang = np.arctan2(P[..., 0], -P[..., 1])
        wt = 1046.0 + 28.0 * np.exp(-((np.abs(ang) - 0.55) / 0.42) ** 2) + 8.0 * np.exp(-(ang / 0.25) ** 2)
        hb = 898.0 + 28.0 * np.exp(-((np.abs(ang) - 1.57) / 0.72) ** 2)
        return np.minimum(wt - P[..., 2], P[..., 2] - hb)
    GB_lift = GB + unit((GB - np.array([0.0, 4.0, 0.0])) * [1, 1, 0]) * 1.3
    def p_shorts(c):
        x, y, zz = np.moveaxis(c.P, -1, 0)
        q = cut_shorts(c.P)
        c.p = np.maximum(c.p, smoothstep(8.0, 2.0, q))
        c.p = np.maximum(c.p, .85 * smoothstep(2.0, 0.4, np.abs(q - 11.5)))
        _baroque_scroll(c, smoothstep(1062, 1020, zz) * smoothstep(922, 965, zz) * smoothstep(42, 85, np.abs(x)), pitch=34.0, k=.72)
        _gothic_diamond(c, c.W * .5, 42.0, 16.0, 26.0, k=.94)
        c.g = np.maximum(c.g, c.p * .95)
    o.sheet(GB_lift, "shirt", "hips", p_shorts, True, None, hole=cut_shorts, thick=1.3, deep=3, lip="", lvl=2, line=smoothstep(1.0, 8.0, cut_shorts(GB_lift.reshape(-1, 3))))

    hip_f = lambda a, z: hip.pt(np.array(z), np.array(a)) + unit(np.array([np.sin(a), -np.cos(a), 0.0])) * 4.5
    p_l, p_c, p_r = hip_f(0.85, 1058.0), hip_f(0.0, 1030.0), hip_f(-0.85, 1058.0)
    p_bl, p_br = hip_f(2.2, 1052.0), hip_f(-2.2, 1052.0)
    gold_chain(o, p_l, p_c, sag=18.0, r=2.0, tag="hips", out_vec=[0, -1, 0], bow=10.0, n=28)
    gold_chain(o, p_c, p_r, sag=18.0, r=2.0, tag="hips", out_vec=[0, -1, 0], bow=10.0, n=28)
    gold_chain(o, p_l, p_bl, sag=16.0, r=1.8, tag="hips", out_vec=[1, 0, 0], bow=8.0, n=24)
    gold_chain(o, p_r, p_br, sag=16.0, r=1.8, tag="hips", out_vec=[-1, 0, 0], bow=8.0, n=24)
    p_drop = hip_f(0.92, 1044.0)
    n_drop = unit(np.array([0.8, -0.6, 0.0]))
    compass_star(o, p_drop + n_drop * 3.0, n_drop, R=18.0, depth=4.5, gem_r=4.8, tag="hips", n_pts=4, long_down=1.55)
    gold_tassel(o, p_drop + n_drop * 2.4 + [0, 0, -28.0], L=42.0, r=7.0, tag="hips")

    bare_L = Form([(z, x - 6.0, w, f, b, e) for z, x, w, f, b, e in BARE], 1.1)
    zt = np.array([826.0, 806.0])
    tt = np.linspace(-PI, PI, 49)
    GT = bare_L.pt(zt[:, None] + 0 * tt, tt[None] + 0 * zt[:, None])
    def p_garter(c):
        c.p = np.maximum(c.p, smoothstep(.16, .06, c.v) + smoothstep(.84, .94, c.v))
        c.g = np.maximum(c.g, c.p)
    o.sheet(GT, "leather", "legL", p_garter, True, None, out=(GT - GT.mean(1, keepdims=True)).reshape(-1, 3), lip="tb", thick=1.3, deep=2)
    gt_front = bare_L.pt(np.array(816.0), np.array(0.28)) + np.array([0.8, -1.8, 0.0])
    heart_ring(o, gt_front, np.array([0.28, -0.96, 0.0]), size=8.0, r_tube=1.45, tag="legL")
    gold_chain(o, hip_f(0.72, 1018.0), gt_front + [0, -1, 8], sag=16.0, r=1.5, tag="legL", out_vec=[0.6, -0.8, 0], bow=12.0, n=26)

    # 3. 肌に密着する黒サテン＆金刺繍ビキニトップ（下端のラインまで隙間なく包み、高分割＋高解像度テクスチャで精細に仕上げる）
    for s in (1, -1):
        origin = np.array([s * (C_L[0] + 1.0), C_L[1] + 8.0, C_L[2]])
        u = np.linspace(0.0, 1.0, 65)
        v = np.linspace(0.0, 1.0, 65)
        uu, vv = np.meshgrid(u, v)
        el_top = np.radians(40.0)
        el_bot = np.radians(-56.0) - np.radians(16.0) * np.sin(uu * PI)
        el = lerp(el_top, el_bot, vv)
        half_in = lerp(np.radians(8.0), np.radians(56.0), vv ** .55)
        half_out = lerp(np.radians(8.0), np.radians(76.0), vv ** .55)
        az_c = s * OPEN
        az = az_c + s * lerp(-half_in, half_out, uu)
        dirs = np.stack([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)], -1)
        C_raw = _ray_hit(B_sdf, np.broadcast_to(origin, dirs.shape), dirs, r_lo=20.0, r_hi=125.0, gap=0.45, iters=20)
        N_c = unit(grad(B_sdf, C_raw, 0.9))

        def p_cup(c):
            ed = np.minimum(np.minimum(c.u, 1.0 - c.u), 1.0 - c.v)
            c.p = np.maximum(c.p, smoothstep(.070, .026, ed))
            c.p = np.maximum(c.p, .94 * smoothstep(.020, .008, np.abs(c.u - .46)))
            _baroque_scroll(c, smoothstep(.28, .09, ed) * (c.v > .12), pitch=20.0, k=.94)
            c.g = np.maximum(c.g, c.p * .96 + .34 * np.exp(-((c.u - .46) / .24) ** 2 - ((c.v - .42) / .26) ** 2))

        o.sheet(C_raw, "shirt", "body", p_cup, False, None, N=N_c, thick=0.65, lip="", lvl=3, scale=2.4, cast=.08, line=.24, out=N_c.reshape(-1, 3))

        c_rib = 29
        for pts_line, rad in ((C_raw[:, 0], 0.90), (C_raw[:, -1], 0.90), (C_raw[-1, :], 1.05), (C_raw[:, c_rib], 0.80)):
            n_pl = unit(grad(B_sdf, pts_line, 0.9))
            _add_tube(o, pts_line + n_pl * 0.25, rad, "metal", "body", n=10, flat=.52, N=n_pl, dim=1.08, line=.22)

        apex = C_raw[0, c_rib]
        n_ap = unit(grad(B_sdf, apex, 0.9))
        heart_ring(o, apex + n_ap * 0.8, n_ap, size=4.6, r_tube=1.00, tag="body", line=.22)
        diamond_charm(o, apex + n_ap * 1.2 + [0, 0, -4.5], n_ap, w=3.6, h=6.4, tag="body", line=.22)

        # カップ頂点から肩口・首の付け根へ空中を一直線に渡す（強く張った状態を維持）
        sh_anchor = np.array([s * 52.0, -8.0, 1492.0])
        ts_f = np.linspace(0.0, 1.0, 36)
        st_front = apex[None] * (1.0 - ts_f[:, None]) + sh_anchor[None] * ts_f[:, None]
        for _ in range(14):
            d_st = B_sdf(st_front) - 0.85
            st_front = st_front + unit(grad(B_sdf, st_front, 1.0)) * np.maximum(-d_st, 0.0)[..., None] * 0.85
        st_over = spline(np.array([
            st_front[-1],
            [s * 48.0, 20.0, 1488.0],
            [s * 34.0, 56.0, 1474.0],
        ], float), 16)[1:]
        st_over = _project_surface(B_sdf, st_over, gap=0.80, n=10)
        st_all = np.vstack([st_front, st_over])
        _add_tube(o, st_all, 2.2, "shirt", "body", n=10, flat=.45, N=unit(grad(B_sdf, st_all, 1.0)), line=.28)

        # 胸下アンダーバンドからウエストへまっすぐ落ちる縦ストラップ（カップ下端中央と一直線に接続）
        bot_mid = C_raw[-1, c_rib]
        t_start = s * np.arctan2(abs(bot_mid[0]), max(-bot_mid[1], 1e-4))
        rb_z = np.linspace(1281.5, 1064.0, 40)
        rb_t = lerp(t_start, s * 0.44, np.linspace(0.0, 1.0, 40))
        rb_P = base_T.pt(rb_z, rb_t)
        rb_P = _project_surface(B_sdf, rb_P, gap=0.90, n=10)
        n_rb = unit(grad(B_sdf, rb_P, 0.9))
        _add_tube(o, rb_P, 2.25, "shirt", "body", n=10, flat=.34, N=n_rb, line=.28)
        # アンダーバンド前面に完全露出するハートリング留め具
        h_pt = rb_P[0] + n_rb[0] * 1.45
        heart_ring(o, h_pt, n_rb[0], size=8.4, r_tube=1.45, tag="body", line=.24)
        diamond_charm(o, rb_P[-1] + n_rb[-1] * 0.9, n_rb[-1], w=4.2, h=5.6, tag="body", line=.24)

    # 胸下の 360° 連続アンダーバンド（高分割で下胸の曲線へ滑らかに密着させる）
    t_ub = np.linspace(-PI, PI, 145)
    z_ub = np.linspace(1288.0, 1277.0, 6)
    UB = base_T.pt(z_ub[:, None] + 0 * t_ub, t_ub[None] + 0 * z_ub[:, None])
    UB = _project_surface(B_sdf, UB, gap=0.55, n=10)
    n_ub = unit(grad(B_sdf, UB, 0.9))
    def p_ub(c):
        c.p = np.maximum(c.p, smoothstep(.22, .08, c.v) + smoothstep(.78, .92, c.v))
        c.g = np.maximum(c.g, c.p * .95)
    o.sheet(UB, "shirt", "body", p_ub, True, None, N=n_ub, thick=0.75, lip="", lvl=2, line=.28, out=n_ub.reshape(-1, 3))

    # 4. 首にぴったり沿う黒金チョーカー（ネクタイは付けず、喉元に小ぶりなサファイア星飾りのみ）
    a_ck = np.linspace(-PI, PI, 97)
    z_ck_bot = 1468.0 + 14.0 * (1.0 - np.cos(a_ck)) * .5
    z_ck_rows = lerp(z_ck_bot[None] + 14.0, z_ck_bot[None], np.linspace(0.0, 1.0, 5)[:, None])
    r_w = lerp(48.0, 51.0, np.linspace(0.0, 1.0, 5)[:, None])
    r_d = lerp(45.0, 48.0, np.linspace(0.0, 1.0, 5)[:, None])
    CK = np.stack([np.sin(a_ck)[None] * r_w, 20.0 - np.cos(a_ck)[None] * r_d, z_ck_rows], -1)
    CK = _project_surface(B_sdf, CK, gap=0.90, n=8)
    def p_ck(c):
        c.p = np.maximum(c.p, smoothstep(.18, .06, c.v) + smoothstep(.82, .94, c.v))
        c.g = np.maximum(c.g, c.p * .92)
    o.sheet(CK, "shirt", "collar", p_ck, True, None, lip="", thick=1.2, line=.38, out=((CK - np.array([0, 20.0, 1480.0])) * [1, 1, .1]).reshape(-1, 3))
    ck_front = _press_on(B_sdf, np.array(0.0), np.array(1474.0), lift=2.2)
    compass_star(o, ck_front, np.array([0.0, -0.94, 0.34]), R=12.5, depth=3.6, gem_r=4.2, tag="collar", n_pts=4, long_down=1.35)

    # 5. 肩掛けの豪華ゴシック軍服コート（左右の胸を完全に開放するワイドな開き！）
    a_c = np.radians(np.linspace(44.0, 316.0, 57))
    fc = smoothstep(32.0, 125.0, np.abs((np.degrees(a_c) + 180.0) % 360.0 - 180.0))
    qc = np.linspace(0.0, 1.0, 7)[:, None]
    r_c = lerp(90.0, 68.0, qc) + 12.0 * (1.0 - fc)[None] * qc
    z_c = lerp(1436.0, lerp(1484.0, 1528.0, fc), qc)
    CC = np.stack([np.sin(a_c) * r_c, 18.0 - np.cos(a_c) * r_c * lerp(.90, 1.0, fc), z_c], -1)
    def p_collar(c):
        c.p = np.maximum(c.p, smoothstep(.09, .03, c.v) + smoothstep(.91, .97, c.v))
        for u0 in (.08, .92):
            _gothic_diamond(c, c.W * u0, c.H * .50, 20.0, 14.0, k=.96)
        c.g = np.maximum(c.g, c.p * .96)
    o.sheet(CC, "main", "collar", p_collar, False, None, thick=3.0, lip="tblr", lining="accent", deep=6, lvl=5, out=((CC - np.array([0, 18.0, 1490.0])) * [1, 1, .2]).reshape(-1, 3))
    _add_tube(o, CC[-1], 2.2, "metal", "collar", n=6, dim=1.08, line=.40)

    n_cp, m_cp = 121, 48
    g_deg = np.linspace(46.0, 314.0, n_cp)
    g_rad = np.radians(g_deg)
    q_cp = np.linspace(0.0, 1.0, m_cp)[:, None]
    wave = (np.sin(np.radians(g_deg * 8.0)) * .55 + np.sin(np.radians(g_deg * 15.0 + 30.0)) * .45)[None]
    fold_amp = 1.0 + .062 * wave * q_cp ** 1.05
    rx = lerp(146.0, 294.0, q_cp ** .80)
    ry_f = lerp(66.0, 118.0, q_cp ** .90)
    ry_b = lerp(82.0, 218.0, q_cp ** .80)
    cx_cp = np.sin(g_rad)[None] * rx * fold_amp
    cy_cp = 22.0 - np.cos(g_rad)[None] * np.where(np.cos(g_rad)[None] > 0, ry_f, ry_b) * fold_amp
    hem_z = np.interp(np.abs(g_deg - 180.0), [0.0, 50.0, 98.0, 134.0], [428.0, 496.0, 588.0, 710.0])
    top_z = np.interp(np.abs(g_deg - 180.0), [0.0, 42.0, 92.0, 122.0, 134.0], [1484.0, 1480.0, 1464.0, 1442.0, 1426.0])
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
        gd = 46.0 + (314.0 - 46.0) * c.u
        wc = np.sin(np.radians(gd * 8.0)) * .55 + np.sin(np.radians(gd * 15.0 + 30.0)) * .45
        g = np.gradient(wc, axis=1)
        g = g / (np.abs(g).max() + 1e-9)
        c.shade(np.clip(-g, 0, 1) * c.v, .28)
        c.g = np.maximum(c.g, c.p * .96)

    o.sheet(CP, "main", "long", p_cape, False, None, thick=3.2, lip="blr", lining="accent", deep=8, lvl=3, out=(CP * [1, 1, 0]).reshape(-1, 3))
    _add_tube(o, CP[-1], 3.2, "metal", "long", n=7, dim=1.06, line=.40)
    for col in (0, -1):
        _add_tube(o, CP[:, col], 2.8, "metal", "long", n=7, dim=1.04, line=.40)

    def _cp_chain(r0, c0, r1, c1, sag_rows=2.4, lift=4.8, r=2.0, n=28):
        ts = np.linspace(0.0, 1.0, n)
        rs = r0 + (r1 - r0) * ts + sag_rows * 4.0 * ts * (1.0 - ts)
        cs = c0 + (c1 - c0) * ts
        ir = np.clip(np.floor(rs).astype(int), 0, m_cp - 2)
        ic = np.clip(np.floor(cs).astype(int), 0, n_cp - 2)
        fr_i, fc_i = (rs - ir)[:, None], (cs - ic)[:, None]
        P = (CP[ir, ic] * (1 - fr_i) + CP[ir + 1, ic] * fr_i) * (1 - fc_i) + (CP[ir, ic + 1] * (1 - fr_i) + CP[ir + 1, ic + 1] * fr_i) * fc_i
        n_out = unit((P - np.array([0.0, 22.0, 0.0])) * [1, 1, 0])
        P = P + n_out * lift
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        rr = r * (0.78 + 0.34 * np.abs(np.sin(arc / 2.6)))
        dim = 0.88 + 0.24 * np.abs(np.sin(arc / 2.6))
        _add_tube(o, P, rr, "metal", "long", n=8, dim=np.repeat(dim, 8), line=.38)

    for z_idx in (5, 8):
        _cp_chain(z_idx, 24.0, z_idx + 1.4, 60.0, sag_rows=2.2, lift=5.0, r=2.0, n=28)
        _cp_chain(z_idx, 96.0, z_idx + 1.4, 60.0, sag_rows=2.2, lift=5.0, r=2.0, n=28)

    for col_slice in (slice(0, 12), slice(-12, None)):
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
        SX = s * lerp(60.0, 184.0, us)
        SY = lerp(-46.0, 88.0, vs)
        SZ = 1476.0 - 44.0 * us ** 1.65 - 22.0 * (vs - .46) ** 2
        SH = np.stack([SX, SY, SZ], -1)
        SH = _project_surface(S_arms, SH, gap=5.2, n=5)
        def p_sh(c):
            c.p = np.maximum(c.p, smoothstep(.18, .06, 1.0 - c.u) + smoothstep(.12, .04, c.v))
            c.g = np.maximum(c.g, c.p)
        o.sheet(SH, "main", "collar", p_sh, False, None, thick=3.2, lip="tblr", lining="accent", deep=5, lvl=6, out=np.tile([s * .28, -.10, .95], (SH.size // 3, 1)))

        for r_idx in (4, 7, 10):
            gold_rope(o, SH[r_idx, 1:-1] + [0, 0, 4.0], r=3.0, pitch=12.0, tag="collar")
        for r_idx in range(2, 12, 1):
            fp = SH[r_idx, -1] + [s * 2.0, 0.0, -2.0]
            gold_tassel(o, fp, L=38.0, r=4.0, tag="collar", tilt=(s * 4.0, 0.0))

        # ワイド白ラペル（外胸のカーブを完全に魅せるよう、従来より外側へ広く開く）
        lu = np.linspace(0.0, 1.0, 28)
        lv = np.linspace(0.0, 1.0, 36)
        uu, vv = np.meshgrid(lu, lv)
        LX_in = lerp(98.0, 160.0, vv) + 10.0 * np.sin(vv * PI)
        LX_out = lerp(170.0, 220.0, vv) + 12.0 * np.sin(vv * PI)
        LZ_top = lerp(1456.0, 1412.0, uu)
        LZ_bot = lerp(1282.0, 1316.0, uu)
        LX = s * lerp(LX_in, LX_out, uu)
        LZ = lerp(LZ_top, LZ_bot, vv)
        LY = lerp(-66.0, -108.0, vv) + lerp(-12.0, 44.0, uu ** 1.1) - 6.0 * np.sin(uu * PI)
        LP = np.stack([LX, LY, LZ], -1)
        d_lp = B_sdf(LP)
        push = np.maximum(16.0 - d_lp, 0.0)
        LP[..., 1] -= push * .70
        LP[..., 0] += s * push * .72
        def p_lapel(c):
            ed = np.minimum(np.minimum(c.u, 1.0 - c.u), np.minimum(c.v, 1.0 - c.v))
            c.p = np.maximum(c.p, smoothstep(.09, .035, ed))
            _baroque_scroll(c, smoothstep(.26, .10, ed) * (c.v > .12), pitch=24.0, k=.92)
            _gothic_diamond(c, c.W * .50, c.H * .68, 22.0, 32.0, k=.88)
            c.g = np.maximum(c.g, c.p * .95)
        n_lp_out = np.tile([s * .48, -.87, .10], (LP.size // 3, 1))
        o.sheet(LP, "sub", "body", p_lapel, False, None, thick=3.4, lip="tblr", lining="lining", deep=6, lvl=6, out=n_lp_out)
        for pts_l in (LP[0, :], LP[-1, :], LP[:, 0], LP[:, -1]):
            _add_tube(o, pts_l, 2.7, "metal", "body", n=10, dim=1.06, line=.40)

        br_pt = LP[14, 14]
        br_n = unit(np.array([s * .48, -.87, .12]))
        compass_star(o, br_pt + br_n * 5.0, br_n, R=30.0, depth=6.8, gem_r=7.8, tag="body", n_pts=8, long_down=1.28)
        t1 = br_pt + np.array([s * 12.0, -8.0, -68.0])
        t2 = br_pt + np.array([-s * 4.0, -8.0, -56.0])
        gold_chain(o, br_pt + br_n * 4.0, t1 + [0, 0, 6], sag=4.0, r=1.5, tag="body", n=16)
        gold_chain(o, br_pt + br_n * 4.0, t2 + [0, 0, 6], sag=4.0, r=1.5, tag="body", n=16)
        gold_tassel(o, t1, L=42.0, r=7.2, tag="body")
        gold_tassel(o, t2, L=36.0, r=6.2, tag="body")

        sh_a = SH[3, -2] + [s * 2.0, -4.0, -2.0]
        sh_b = SH[1, -4] + [s * 2.0, -4.0, -2.0]
        gold_chain(o, sh_a, br_pt + br_n * 5.0, sag=44.0, r=2.2, tag="body", out_vec=[s * .7, -.7, 0], bow=20.0, n=36)
        gold_chain(o, sh_b, br_pt + br_n * 4.0, sag=26.0, r=1.9, tag="body", out_vec=[s * .6, -.8, 0], bow=14.0, n=32)
        gold_chain(o, sh_a + [0, 12, -2], br_pt + np.array([s * 24.0, -2.0, -28.0]), sag=58.0, r=2.0, tag="body", out_vec=[s * .9, -.4, 0], bow=24.0, n=40)
        low_sw = CP[18, 1 if s > 0 else -2] + np.array([s * 2.0, -6.0, 0.0])
        gold_rope(o, _catenary(br_pt + br_n * 3.0, low_sw, sag=46.0, n=28, out_vec=[s * .8, -.6, 0], bow=24.0), r=2.6, pitch=14.0, tag="body")

    return dict(F=B_sdf)
