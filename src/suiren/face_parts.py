"""頭部グリッドを実際のメッシュにし、目・まつげ・眉・口内・耳と顔テクスチャを作る。"""
import numpy as np
from .core import *
from .head import *
from .head import C as HC
from .paint import *
from . import ear, eyes

EXPR = {
    "Blink": dict(blink_l=1, blink_r=1), "Blink_L": dict(blink_l=1), "Blink_R": dict(blink_r=1),
    "Wink_L": dict(wink_l=1), "Wink_R": dict(wink_r=1), "Joy": dict(joy=1), "Wide": dict(wide=1),
    "HalfLid": dict(squint=1), "EyeSad": dict(sad=1), "EyeAngry": dict(angry=1),
    **{k: dict(mouth=k, w=1) for k in ("JawOpen", "A", "I", "U", "E", "O", "Close", "Smile", "Grin", "Laugh", "Frown", "Pout")},
    "BrowUp": dict(brow="up", bw=1), "BrowAngry": dict(brow="angry", bw=1), "BrowSad": dict(brow="sad", bw=1),
}


def ex(**k):
    e = dict(NEUTRAL)
    e.update(k)
    return e


def eye_affecting(e):
    return bool(eye_weights(e, 1) or eye_weights(e, -1))


def split_folds(F, UV, base, keys, r=9.0):
    """口角のまわりの四角い面を、どの表情でも裏返らない向きの対角線で 2 つに分ける（分け方を描画側へ任せると、大きく開けた口で片方が折り返す）"""
    X, out, uvs = [base] + keys, [], []; c = np.array([[sg * 12.0, -78.5, 1487.0] for sg in (-1, 1)])
    for f, u in zip(F, UV):
        P = base[list(f)]
        if len(f) == 4 and np.abs(P.mean(0) - c).max(1).min() < r:
            n0 = np.cross(P[2] - P[0], P[3] - P[1]); worst = []
            for d in (((0, 1, 2), (0, 2, 3)), ((0, 1, 3), (1, 2, 3))):           # それぞれの分け方で、いちばん裏返りに近い表情を見る
                worst.append(min((np.cross(V[f[t[1]]] - V[f[t[0]]], V[f[t[2]]] - V[f[t[0]]]) @ n0) / (n0 @ n0) for V in X for t in d))
            for t in (((0, 1, 2), (0, 2, 3)), ((0, 1, 3), (1, 2, 3)))[int(worst[1] > worst[0])]:
                out.append(tuple(f[i] for i in t)); uvs.append([u[i] for i in t])
            continue
        out.append(f); uvs.append(u)
    return out, uvs


def split_jaw(F, UV, base, th, ph, face, z0=1448.0, z1=1532.0):
    """あごの線のまわりの四角い面を、本来の曲面に近い側の対角線で分ける。向きを描画側へ任せると、斜めに走る線がぎざぎざになる"""
    n, out, uvs = th.size, [], []; t, p = th.ravel(), ph.ravel()
    q = np.array([f if len(f) == 4 and max(f) < n else (0, 0, 0, 0) for f in F]); c = base[q].mean(1)
    use = (q.max(1) > 0) & (c[:, 2] > z0) & (c[:, 2] < z1) & (np.abs(c[:, 0]) > 14) & (np.ptp(t[q], 1) < 90)
    M = face.sk.surf(t[q].mean(1), p[q].mean(1)); a, b = ((base[q[:, i]] + base[q[:, j]]) / 2 for i, j in ((0, 2), (1, 3)))
    first = np.linalg.norm(a - M, axis=1) <= np.linalg.norm(b - M, axis=1)
    for f, u, k, d in zip(F, UV, use, first):
        for i in (((0, 1, 2), (0, 2, 3)) if d else ((0, 1, 3), (1, 2, 3))) if k else (range(len(f)),): out.append(tuple(f[j] for j in i)); uvs.append([u[j] for j in i])
    return out, uvs


def brow_mesh(face, e, side):
    n = 20
    c = spline(BROW, n)
    s = np.linspace(0, 1, n)
    if e["brow"] == "up":
        c = c + np.stack([0 * s, 3.6 + .8 * np.sin(s * np.pi)], 1) * e["bw"]
    if e["brow"] == "angry":
        c = c + np.stack([-1.8 * (1 - s), -4.6 * (1 - s) ** 1.2 + 1.8 * s], 1) * e["bw"]
    if e["brow"] == "sad":
        c = c + np.stack([-.6 * (1 - s), 3.8 * (1 - s) ** 1.3 - 2.0 * s], 1) * e["bw"]
    if e["joy"]:
        c = c + np.stack([0 * s, 1.6 + 0 * s], 1) * e["joy"]
    t = FP.brow_w * 1.18 * curve([0, .06, .25, .6, .85, 1], [2.0, 2.9, 2.9, 1.9, 1.0, .12])(s)
    S = lambda q: np.stack([np.interp(q, s, c[:, k]) for k in range(2)], -1)              # 中心線
    X, F, COL, LF = [], [], [], []

    def add(A, B, col, lift):
        o = len(X); X.extend(np.stack([A, B], 1).reshape(-1, 2)); COL.extend(np.repeat(col, 2, 0)); LF.extend([lift] * (2 * len(A)))
        F.extend((o + 2 * k, o + 2 * k + 2, o + 2 * k + 3, o + 2 * k + 1) for k in range(len(A) - 1))
    dark, pale = srgb(FP.brow_color), lerp(srgb(FP.brow_color), srgb("#b9b2c4"), .50)
    # 地: 肌に近い薄い色。眉頭は消えていく
    q = np.linspace(.05, .97, n)
    fill = lerp(srgb(FP.skin), pale, (.62 * smoothstep(.0, .30, q))[:, None])
    h = np.interp(q, s, t)[:, None] * .40
    add(S(q) - [0, 1] * h, S(q) + [0, 1] * h, fill, .42)
    # 毛: 下の縁から生えて、上の縁へ寝ながら流れる
    r = np.random.default_rng(5)
    roots = np.concatenate([np.linspace(-.01, .30, 15), np.linspace(.32, .80, 13)])
    for i, s0 in enumerate(roots):
        ln = lerp(.12, .30, smoothstep(0, .35, s0)) * r.uniform(.85, 1.15)
        v0 = r.uniform(-.52, -.25) if i % 3 else r.uniform(-.1, .2)
        v1 = np.clip(v0 + r.uniform(.65, .95), -.2, .52)
        k = np.linspace(0, 1, 6)
        q = np.minimum(s0 + ln * k, 1.0)
        e_ = lerp(k, k ** .75, 1 - smoothstep(0, .3, s0))
        P = S(np.clip(q, 0, 1)) + np.stack([np.minimum(q, 0) * 50, np.interp(q, s, t) * lerp(v0, v1, e_)], 1)
        w = .62 * FP.brow_w * np.sin(np.pi * np.clip(k * .86 + .14, 0, 1)) ** .8 * r.uniform(.75, 1.15) * lerp(.7, 1, smoothstep(0, .15, s0)) + .02
        T = unit(np.gradient(P, axis=0)); m = np.stack([-T[:, 1], T[:, 0]], 1) * w[:, None] * .5
        add(P - m, P + m, np.tile(lerp(dark, pale, r.uniform(0, .75)), (6, 1)), .60 + .02 * (i % 5))
    # 眉尻を細くまとめる 1 本
    q = np.linspace(.55, 1, 9); h = np.interp(q, s, t)[:, None] * .24 + .03
    add(S(q) - [0, 1] * h, S(q) + [0, 1] * h, np.tile(lerp(dark, pale, .15), (9, 1)), .72)
    X = np.array(X) * [side, 1]
    V = face.sk.on_face(X, np.array(LF))
    if side < 0:
        F = [f[::-1] for f in F]
    return V, F, np.array(COL)


# ---------------------------------------------------------------- 眼球（独立オブジェクト）
# 白目・虹彩・縁・瞳孔・光を別々のメッシュにする。色は頂点カラーで持ち、顔のテクスチャには混ぜない


def fan(P):
    """中心を加えて閉じた輪郭を塗りつぶす面"""
    n = len(P)
    return np.vstack([P, P.mean(0)]), [(k, (k + 1) % n, n) for k in range(n)]


# ---------------------------------------------------------------- assemble
def build(face):
    """顔まわりの部品を {名前: Mesh} で返す（単位 m）"""
    parts = {k: Mesh(k) for k in ("Suiren_Head", "Suiren_Brows", "Suiren_Mouth", "Suiren_MouthLine", "Suiren_Ears")}
    parts.update(eyes.build(face))
    exprs = {"": ex()}
    exprs.update({k: ex(**v) for k, v in EXPR.items()})
    sol = {k: face.head_points(e) for k, e in exprs.items() if not eye_affecting(e)}
    P0, cv0, _ = sol[""]
    face.rest = P0
    neck = face.neck_points(P0[-1], P0[-2])
    nr, nc = P0.shape[:2]
    G = np.concatenate([P0, neck])
    R = len(G)
    mask = np.ones((R - 1, nc), bool)
    mask[: nr - 1] = face.mask
    th, ph, _, _ = face.solve(ex())
    u, v = face.uv_of(th, ph)
    F, UV = [], []
    vn = np.linspace(.20, .0, R - nr + 1)
    u_all = np.vstack([u, np.tile(face.uv_of(face.th0, 0)[0], (R - nr, 1))])
    # 首と共有する最後の列だけ、首の絵の並び（元の列方位）に合わせる。手前の列まで合わせると、あごの影がずれて段になる
    u_all[nr - 1] = face.uv_of(face.th0, 0)[0]
    v_all = np.vstack([v, np.tile(vn[1:, None], (1, nc))])
    face.uv_grid = (u_all, v_all, G)
    idx = np.arange(R * nc).reshape(R, nc)
    for i in range(R - 1):
        for j in range(nc):
            if not mask[i, j]:
                continue
            k = (j + 1) % nc
            F.append((idx[i, j], idx[i + 1, j], idx[i + 1, k], idx[i, k]))
            uk = 1.0 if k == 0 else None
            UV.append([(u_all[i, j], v_all[i, j]), (u_all[i + 1, j], v_all[i + 1, j]),
                       (uk or u_all[i + 1, k], v_all[i + 1, k]), (uk or u_all[i, k], v_all[i, k])])
    # 頭頂をふさぐ
    F.append(tuple(idx[0])); UV.append([(u_all[0, j], .999) for j in range(nc)])
    base = G.reshape(-1, 3)
    H = parts["Suiren_Head"]
    keysV = {k: np.vstack([s[0].reshape(-1, 3), neck.reshape(-1, 3)]) * MM for k, s in sol.items() if k}
    col = np.ones((len(base), 3)); F, UV = split_jaw(F, UV, base, th, ph, face); F, UV = split_folds(F, UV, base, [k / MM for k in keysV.values()])
    H.add(base * MM, F, uv=UV, color=col, keys=keysV, tag="skin")
    # 穴の縁から内側への壁
    for name, (up, lo) in face.peri.items():
        loop = np.vstack([up, lo[::-1][1:-1]])
        n = len(loop)
        def ring(P):
            q = P[loop[:, 0], loop[:, 1]]
            c = q.mean(0)
            if name == "mouth":
                # 口の中は唇の縁からつながった袋。上下に広がってから奥で閉じる。側面が正面から見て真横を向くと、描画の誤差で頬に点が出るので、奥ほどすぼめる
                k = np.sqrt(np.clip(1 - np.concatenate([np.linspace(-1, 1, len(up)), np.linspace(1, -1, len(lo))[1:-1]]) ** 2, 0, 1))
                dz = np.stack([0 * k, 0 * k, np.where(np.arange(len(q)) < len(up), 5.0, -6.0) * k], 1)
                inn = q + (q - c) * [.04, 0, .04] + [0, 4.2, 0]
                return np.stack([q, inn, inn + (q - c) * [.22, 0, 0] + [0, 3.0, 0] + dz, inn + (q - c) * [-.12, 0, 0] + [0, 14, 0] + dz * .55,
                                 c + (q - c) * [.55, 0, .55] + dz * .5 + [0, 25, 0]])
            else:
                d = unit(np.array([-.25 * np.sign(c[0]), 1, 0]))
                # まぶたの厚みは眼球の面に触れるところで終わる
                inn = q + d * FP.lid * .7 + (q - c) * [.01, 0, .03]
                far = q + (q - c) * [.03, 0, .10]
                far[:, 1] = eye_ball(np.abs(far[:, 0]), far[:, 2]) + .8
            return np.stack([q, inn, far])
        W = ring(P0)
        rn = len(W)
        fw = grid_faces(rn, n, wrap=True) + ([tuple((rn - 1) * n + i for i in range(n))[::-1]] if name == "mouth" else [])
        Nn = vertex_normals(W.reshape(-1, 3), fw)
        cen = W[0].mean(0)
        if ((W.reshape(-1, 3) - cen) * Nn)[:, [0, 2]].sum() > 0:
            fw = [f[::-1] for f in fw]
        upn = len(up)
        t = np.zeros(n); t[:upn] = 1
        if name == "mouth":
            c0 = np.where(t[:, None] > 0, srgb("#7a2a30"), srgb("#d9766c")); c1 = np.tile(srgb("#7a2a2c"), (n, 1))
        else:
            c0 = np.where(t[:, None] > 0, srgb("#3c3139"), srgb("#d3a29b")); c1 = np.where(t[:, None] > 0, srgb("#2b242c"), srgb("#a98582"))
        cc = np.vstack([c0, c1, c1] if name != "mouth" else [c0, c1, np.tile(srgb("#4a151a"), (n, 1)), np.tile(srgb("#561a1d"), (n, 1)), np.tile(srgb("#5c1e20"), (n, 1))])
        ks = {k: ring(s[0]).reshape(-1, 3) * MM for k, s in sol.items() if k}
        H.add(W.reshape(-1, 3) * MM, fw, uv=np.tile([[.001, .999]], (rn * n, 1)), color=cc, keys=ks, tag=f"wall_{name}", mat=2 if name == "mouth" else 1)
    H.N = None
    ow = np.ones(len(H.V)); ow[len(base):] = 0
    for up, lo in face.peri.values():
        for r_, c_ in np.vstack([up, lo]):
            ow[np.ravel(idx[max(r_ - 1, 0):r_ + 2, max(c_ - 1, 0):c_ + 2])] = 0
    H.ow = ow
    V, F, c = mouth_line(face, P0, ex())
    parts["Suiren_MouthLine"].add(V * MM, F, color=c, keys={k: mouth_line(face, sol[k][0], e)[0] * MM for k, e in exprs.items() if k and e["mouth"]})
    # 眉と耳
    for side in (1, -1):
        V, F, c = brow_mesh(face, ex(), side)
        ks = {k: brow_mesh(face, e, side)[0] * MM for k, e in exprs.items() if k and (e["brow"] or e["joy"])}
        parts["Suiren_Brows"].add(V * MM, F, color=c, keys=ks)
        tg = "L" if side > 0 else "R"
        V, F, uv, c, w_ = ear.mesh(side); parts["Suiren_Ears"].add(V * MM, F, uv=uv, color=c, tag=tg)
        parts["Suiren_Ears"].ow = np.concatenate([getattr(parts["Suiren_Ears"], "ow", np.zeros(0)), w_])
    mouth_inside(parts["Suiren_Mouth"], face)
    return parts


def mouth_line(face, G, e):
    """口の上辺をなぞる線。口角で太く、中央で細い。表情ごとの輪郭にそのまま追従する"""
    up, lo = face.peri["mouth"]
    n = 25
    q = resample(G[up[:, 0], up[:, 1]], n)
    p = resample(G[lo[:, 0], lo[:, 1]], n)
    s = np.abs(np.linspace(-1, 1, n))
    t = curve([0, .32, .50, .75, .93, 1], [.24, .27, .42, .42, .24, .04])(s) * FP.mouth_line
    t = t * lerp(.80, 1, float(np.clip((q[n // 2, 2] - p[n // 2, 2]) / 1.3, 0, 1)))        # 閉じた口は細い 1 本の線にする
    out = q - [0, .62, 0]
    ext = np.sign(q[:, 0]) * smoothstep(.88, 1, s) * .5                # 口角の外へわずかに払う
    out[:, 0] += ext
    A, B = out - np.stack([0 * t, 0 * t, t * .9], 1), out + np.stack([0 * t, 0 * t, t], 1)
    V = np.stack([A, B], 1).reshape(-1, 3)
    F = [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(n - 1)]
    c = np.repeat(lerp(srgb("#a04a48"), srgb("#4a141b"), smoothstep(.22, .50, s)[:, None]), 2, 0)
    # 開いた口の下辺
    o = p - [0, .28, 0]
    gap = np.clip((q[:, 2] - p[:, 2]) / 6, 0, 1)
    t2 = .30 * gap * (1 - s ** 4)
    V = np.vstack([V, np.stack([o - np.stack([0 * t2, 0 * t2, t2], 1), o + np.stack([0 * t2, 0 * t2, t2 * .4], 1)], 1).reshape(-1, 3)])
    F += [tuple(i + 2 * n for i in f) for f in F]
    return V, F, np.vstack([c, np.tile(srgb("#b5564f"), (2 * n, 1))])


def mouth_inside(M, face):
    """口の中。上の歯は頭に固定し、下の歯・舌・口腔の下半分は顎と一緒に回る"""
    jaws = {k: v[2] for k, v in VISEMES.items() if v[2]}

    def keys(V, w, extra=None):
        out = {k: (V + jaw_move(V, a, w)) for k, a in jaws.items()}
        for k, d in (extra or {}).items():
            out[k] = out.get(k, V) + d
        return {k: v * MM for k, v in out.items()}
    up, lo = face.peri["mouth"]
    lip = {}
    for k, idx in (("up", up), ("lo", lo)):
        q = face.rest[idx[:, 0], idx[:, 1]]; lip[k] = q[np.argsort(q[:, 0])]
    y0 = float(np.interp(0, lip["up"][:, 0], lip["up"][:, 1]))
    gx = np.linspace(0, 20, 41)
    skin = np.max([face.sk.on_face(np.stack([gx, np.full(41, z)], 1), 0.0)[:, 1] for z in (1480, 1484, 1488, 1492)], 0)
    skin = np.maximum(skin - skin[0], .030 * gx ** 2) + y0                               # 顔の丸みより必ず内側に並べる

    def arch(x, back):
        """歯列の奥行き。中央は唇のすぐ裏、脇ほど奥へ回る"""
        return np.interp(np.abs(x), gx, skin) + back + .05 * np.abs(x)

    def band(half, z0, z1, back, round_, dim):
        """歯は 1 本ずつ描かず、ひと続きの白い帯にする（絵柄に合わせた省略）。z0 が見える側の端"""
        X, T = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(0, 1, 6)); a = np.abs(X); x = X * half
        z = lerp(z0 + round_ * a ** 2.2 * np.sign(z1 - z0), z1, T)
        V = np.stack([x, arch(x, back), z], -1).reshape(-1, 3); a, t = a.reshape(-1, 1), T.reshape(-1, 1)
        c = lerp(srgb("#f7efec"), srgb("#dcbdba"), np.clip(.9 * smoothstep(.45, 1, t) + .8 * smoothstep(.62, 1, a), 0, 1))    # 唇の影になる上側と、口の端だけを沈める
        return V, grid_faces(6, 41), lerp(c, srgb("#6d2f33"), dim)
    # 上: 頭に固定
    V, F, c = band(14.4, 1488.3, 1494.6, 1.3, .55, 0); hide = np.zeros_like(V); hide[:, 2] = 2.4        # すぼめた口では唇の裏に隠れる
    M.add(V * MM, F, color=c, keys={**{q: (V + hide) * MM for q in ("O", "U", "Pout")}, "Grin": (V - hide * .75) * MM})
    # 下: 歯を合わせた笑顔のときだけ、上の帯のすぐ下に続いて見える。口を開けると下唇の裏へ沈む
    V, F, c = band(12.6, 1489.2, 1484.6, 2.9, .3, .10); sink = np.zeros_like(V); sink[:, 1:] = 9.0, -2.4
    M.add(V * MM, F, color=c, keys=keys(V, np.ones(len(V)), {**{q: sink for q in jaws if q != "Grin"}, "Grin": sink * [0, 0, .5]}))
    # 舌: 先は下の歯の裏、奥へ向かって盛り上がり、暗くなる
    X, T = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(0, 1, 9))
    hw = 9.6 * np.sqrt(np.clip(1 - (1 - np.minimum(T * 2.6, 1)) ** 2 * .75, 0, 1))
    V = np.stack([X * hw, y0 + 6.2 + 14 * T + 2.2 * X ** 2 * (1 - T),
                  1484.4 + 6.0 * np.sin(T * np.pi * .52) - 2.4 * np.abs(X) ** 2.4 - .7 * np.exp(-(X / .16) ** 2)], -1).reshape(-1, 3)
    t = np.clip(T + .30 * np.abs(X) ** 3, 0, 1).reshape(-1, 1)
    c = lerp(lerp(srgb("#d07c74"), srgb("#a8443f"), smoothstep(0, .55, t)), srgb("#5a1c1e"), smoothstep(.50, 1.0, t))
    up_ = np.zeros_like(V); up_[:, 2] = 1.0 + 1.6 * T.reshape(-1)
    flat = np.zeros_like(V); flat[:, 2] = -1.6 * T.reshape(-1)
    M.add(V * MM, grid_faces(9, 13), color=c, keys=keys(V, np.full(len(V), .80), {"A": up_, "Laugh": up_ * .8, "O": up_ * .4, "U": flat}))


# ---------------------------------------------------------------- textures
def texels(face, s):
    """顔の絵の 1 点ずつが、頭と首のどこに当たるか。(位置 mm, 首かどうか, 左右の角度)"""
    U, Vv = np.meshgrid((np.arange(s) + .5) / s, (np.arange(s) + .5) / s)
    a = (U - .5) * 2
    inv_u = curve([0, .80, 1], [0, 75 / 180, 1])
    g = np.linspace(0, 1, 400)
    fu = curve([0, 75 / 180, 1], [0, .80, 1])(g)
    th = np.sign(a) * np.interp(np.abs(a), fu, g) * 180
    p = np.linspace(-90, 90, 800)
    ph = np.interp(Vv, curve([-90, -70, 45, 90], [.20, .24, .90, 1.0])(p), p)
    P = face.sk.surf(th, ph)
    # 首: 行方向に補間
    ug, vg, G = face.uv_grid
    nr = face.nhd
    ns = Vv < .20
    from scipy.interpolate import RegularGridInterpolator
    th0 = np.concatenate([face.th0, [180.0]])
    GN = G[nr - 1:]
    GN = np.concatenate([GN, GN[:, :1]], 1)
    vn = np.linspace(.20, 0, len(GN))
    f = RegularGridInterpolator((vn[::-1], th0), GN[::-1], bounds_error=False, fill_value=None)
    P[ns] = f(np.stack([Vv[ns], th[ns]], 1))
    return P, ns, th


def facing_up(P):
    """面の向きの上下成分。下を向いた面で -1"""
    N_ = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N_ /= np.linalg.norm(N_, axis=-1, keepdims=True) + 1e-9
    return N_[..., 2] * np.sign(np.median((N_ * (P - [0, 20, 1530])).sum(-1)))                       # 表裏は絵の全体で 1 つ。点ごとに決めると、あごの裏のへこんだ所で反転する


def paint_lift(face, out, size=1024):
    """柔らかい頬のマップ。1 枚の絵の R・G・B に別々の役目を持たせ、web/src/toon.js の SU_Skin が読む。

    R 影をおさえる強さ: 白い所ほど影が付きにくく、黒い所は光の向きどおりに影が付く。
    G 頬のまるみ: 見る向きに合わせて、正面を向く所は明るく、輪郭へ回り込む所ほど血色を足す。
    B 影の境目ににじむ赤み: 肌が光を少し通して見えるようにする。

    頬の面は光の境目がまだらになりやすく、斜めの影が乗ると凹んで見える。顔の前面を白くし、
    耳の側とあごの裏へ向かって黒くすることで、影の境目が輪郭に沿ったなめらかな線になる。
    """
    P, ns, th = texels(face, size); x, y, z = P[..., 0], P[..., 1], P[..., 2]
    lo = smoothstep(1540, 1505, z); e = 88 + 26 * lo                                 # 頬の横は、耳の下まで影を乗せない（設定画の斜め顔と同じ。三角の影が出ると頬がこけて見える）
    m = smoothstep(e, e - 34 * FP.lift_w, np.abs(th)) * smoothstep(1650, 1612, z)
    m = m * (1 - .85 * smoothstep(-1.5, 3.5, jaw_dist(y, z)) * smoothstep(1522, 1504, z)) * ~ns                      # あごの線の後ろには影が付く
    from scipy.ndimage import gaussian_filter
    m = gaussian_filter(m, size * .012, mode="nearest"); m[ns] = 0
    ax = np.abs(x); g = smoothstep(1462, 1500, z) * smoothstep(1546, 1518, z) * smoothstep(12, 44, ax) * smoothstep(46, 6, y) * ~ns
    g = np.maximum(g, .45 * smoothstep(1444, 1452, z) * smoothstep(1478, 1462, z) * smoothstep(-20, -44, y) * ~ns)          # あご先にも少し
    b = np.where(ns, .45, smoothstep(1600, 1560, z) * smoothstep(60, 10, y))
    g, b = (gaussian_filter(q, size * .010, mode="nearest") for q in (g, b))
    Image.fromarray((np.clip(np.stack([m, g, b], -1)[::-1], 0, 1) * 255 + .5).astype(np.uint8)).save(out)


def paint_face(face, out, size=2048):
    """顔と首のテクスチャ。各テクセルの 3D 位置に対して描く"""
    s = size; P, ns, th = texels(face, s)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    ax = np.abs(x)
    front = smoothstep(-5, -30, y)
    c = Canvas(s, s, FP.skin)
    lite = lerp(srgb(FP.skin), srgb("#fff4ec"), .55)
    c.mix(lite, .55 * blob(x, z, 0, 1595, 40, 26) * front)
    c.mix(lite, .30 * blob(ax, z, 36, 1500, 30, 24) * front)
    # 輪郭側と顎下の落ち影
    c.mix("#eebfae", .45 * smoothstep(52, 74, ax) * smoothstep(1450, 1500, z))
    # 頬と目元の赤み
    bs, ba = FP.blush_size, FP.blush
    c.mix("#f0a698", .40 * ba * blob(ax, z, 45, 1526, 16 * bs, 9.0 * bs) * front)
    c.mix("#ee9d94", .22 * ba * blob(ax, z, 38, 1532, 20 * bs, 6.0) * front)
    c.mix("#e59c8f", .30 * blob(ax, z, 42, 1556 + FP.eye_z, 19, 6.0) * front)
    c.mix("#d98a80", .30 * blob(ax, z, 56, 1546 + FP.eye_z, 8, 9) * front)
    c.mix("#e08f86", .42 * FP.eye_tint * blob(ax, z, 44, 1535.0 + FP.eye_z, 18, 3.6) * front)                # 下まぶたの赤み
    c.mix("#d9877d", .34 * FP.eye_tint * blob(ax, z, 40, 1554.0 + FP.eye_z, 19, 4.0) * front)                # 二重の幅の赤み
    # 頬の斜線（原画の細い 2 本）
    for sd in (1, -1):
        for x0, z0 in ((41.0, 1514.0), (45.4, 1514.6)):
            c.mix("#dc9186", .50 * ba * stroke(x * sd, z, [(x0 - 1.5, z0 - 2.4), (x0, z0), (x0 + 1.3, z0 + 2.6)], [.05, .30, .05], .35) * front)
    # 鼻: 本人の右側に落ちる影、中央の線、鼻孔、鼻先の光
    ns_, nl = FP.nose_shadow, FP.nose_line
    c.mix("#e2a898", .62 * ns_ * smoothstep(1.0, -.8, np.hypot((x + 2.0) / 8.6, (z - 1515.5) / 9.6) * 3 - 2.2) * smoothstep(-.7, -2.1, x) * front)
    c.mix("#e8b9a9", .30 * ns_ * blob(x, z, 3.0, 1509.0, 3.4, 3.0) * front)
    c.mix("#e8b5a5", .30 * ns_ * blob(ax, z, 13.5, 1553, 6.5, 9) * front)
    c.mix("#ffffff", .90 * blob(x, z, 3.0, 1519.2, 3.3, 3.5, 2.4) * front)
    c.mix("#ffffff", .22 * blob(x, z, 2.0, 1532, 2.2, 11) * front)
    c.mix("#8a4038", .85 * nl * stroke(x, z, [(-1.5, 1516.2), (-1.4, 1512.0), (-1.1, 1507.8)], [.20, 1.0, .35], .36) * front)
    for sd in (1, -1):
        c.mix("#8a4038", .55 * nl * FP.nostril * stroke(x * sd, z, [(2.9, 1510.0), (4.0, 1510.7), (5.8, 1509.5)], [.5, 1.25, .15], .36) * front)
    # 鼻の下のやわらかい影。鼻先の裏を向いた面だけに置き、穴を描かなくても鼻の高さが分かるようにする
    under = smoothstep(.05, -.45, facing_up(P)) * smoothstep(1514.0, 1509.5, z) * smoothstep(1503.0, 1507.0, z) * smoothstep(6.8, 2.2, ax) * front
    c.mix("#e39d92", .62 * FP.nose_under * under)
    # 鼻の穴（ふだんは描かない）: 下を向いた面に描くので、正面では細く、見上げると開いて見える
    for sd in (1, -1):
        q = face.sk.on_face(np.array([[4.1 * sd, 1509.4]]), 0.0)[0]
        n_ = unit(face.sk.on_face(np.array([[4.1 * sd, 1509.4]]), 1.0)[0] - q)
        e1 = unit(np.array([.96 * sd, .30, 0]) - n_ * (np.array([.96 * sd, .30, 0]) @ n_)); e2 = np.cross(n_, e1)
        D = P - q
        r_ = np.sqrt((D @ e1 / 2.15) ** 2 + (D @ e2 / 1.35) ** 2)
        c.mix("#c98a7d", .55 * FP.nostril * smoothstep(1.55, .85, r_) * front)
        c.mix("#7c332e", .85 * FP.nostril * smoothstep(1.02, .72, r_) * front)
        c.mix("#e0a393", .42 * FP.nose_shadow * stroke(x * sd, z, [(8.3, 1514.5), (9.3, 1511.6), (8.5, 1508.6), (6.4, 1507.4)], [.2, 1.1, .9, .2], .8) * front)
    # 口唇（mouth_w, mouth_z に追従）
    mx, mz = x / FP.mouth_w, z - FP.mouth_z
    amx = np.abs(mx)
    lip_u = 1488.6 + (np.interp(amx, [0, 3.6, 5.4, 9, 12.0], [1493.7, 1493.9, 1492.8, 1489.3, 1487.0]) - 1488.6) * FP.lip_up
    lip_l = 1487.4 + (np.interp(amx, [0, 4, 7, 9.5, 12.0], [1481.2, 1481.6, 1483.2, 1485.2, 1486.8]) - 1487.4) * FP.lip_lo
    inside = smoothstep(.8, -1.2, mz - lip_u) * smoothstep(-1.6, 2.6, mz - lip_l) * smoothstep(12.5, 5.5, amx) ** .7 * front
    upper = smoothstep(1487.0, 1489.2, mz)
    c.mix(FP.lip_color, .92 * FP.lip_a * inside * upper)
    c.mix(lerp(srgb(FP.lip_color), srgb("#ffc0b4"), .16), .88 * FP.lip_a * inside * (1 - upper))
    c.mix("#e4696a", .80 * FP.lip_a * smoothstep(1484.4, 1487.4, mz) * smoothstep(9.5, 4.0, amx) * inside * (1 - upper))             # 合わせ目に近いほど赤い
    c.mix("#ffffff", .92 * blob(mx, mz, 4.6, 1485.4, 1.35, .80, 2.6) * front)
    c.mix("#ffffff", .45 * blob(mx, mz, -3.6, 1485.2, 1.0, .6) * front)
    c.mix("#d79c8b", .62 * blob(mx, mz, .4, 1478.6, 6.2, 2.2, 2.8) * front)
    c.mix("#eebcac", .30 * blob(mx, mz, 0, 1498.5, 2.0, 3.6) * front)
    # 前髪が額に落とす影
    fringe = 1586 + 3 * np.sin(x * .22) - .010 * (x + 8) ** 2
    scalp = np.maximum(smoothstep(-12, 12, z - fringe), smoothstep(60, 74, ax) * smoothstep(1478, 1520, z))
    scalp = np.maximum(scalp, smoothstep(10, 40, y) * smoothstep(1484, 1510, z))                     # 髪に隠れる頭皮は一様な影にする
    c.mix("#d9968a", .36 * FP.fringe * scalp)
    # 顎の裏: 下を向いた面は首と同じ影の色へつなぐ
    nz = facing_up(P)
    c.mix("#dba292", .50 * (~ns) * smoothstep(-.50, -.86, nz) * smoothstep(1500, 1480, z) * smoothstep(-74, -56, y) * lerp(1, smoothstep(4, -2, jaw_dist(y, z)), smoothstep(-52, -40, y)))
    # あごの線の後ろは、首と同じ影の色にする。線の所で色が切り替わるので、斜めから見ても顔と首が分かれて見える
    under = (~ns) * smoothstep(-.6, 2.6, jaw_dist(y, z)) * smoothstep(1518, 1500, z) * smoothstep(-52, -40, y)
    c.mix("#c98878", .80 * under * lerp(1, .82, smoothstep(4, 20, jaw_dist(y, z))))
    # 首: 顎の落ち影
    neck = ns.astype(float)
    shade = 1404 + .016 * x ** 2 + .12 * x
    c.mix("#cb8e82", .72 * lerp(.42, 1.0, smoothstep(1398, 1444, z)) * neck * smoothstep(-9, 9, z - shade) * lerp(smoothstep(40, 15, y), 1, smoothstep(1430, 1468, z)))      # 付け根では、頭の側の色とつながる
    c.mix("#cf9384", .55 * neck * smoothstep(20, 60, y) * smoothstep(1395, 1420, z) * smoothstep(1468, 1430, z))
    c.mix("#e3ad9d", .55 * stroke(ax, z, [(6, 1358), (16, 1354), (40, 1352), (70, 1357)], [2.0, 3.0, 2.4, 1.0], 1.8) * smoothstep(10, -10, y))
    c.mix("#e3ad9d", .5 * blob(x, z, 0, 1356, 5.5, 6) * smoothstep(10, -10, y) * ns)
    # ここまでは元の肌色を基準に描いてある。肌色との比に直して、赤みを抑えてから睡蓮の肌色を掛ける
    r = np.clip(c.a, 1e-3, 1) / srgb(FP.skin); g = r.mean(-1, keepdims=True)
    c.a = srgb(FP.skin2) * (g + (r - g) * FP.skin_sat)
    return c.save(out)
