"""体格。設定画から起こした体（服の断面）を、女性の体つきへ整える。

服ごとに断面を書き直すと、布の重なりがあちこちで入れ替わる。そこで、体のまわりの空間を 1 つの式でなめらかに動かし、
軍服・私服・手・骨へ同じ式を掛ける。折り重なりのない変形なので、下の布が上の布を突き抜けることはない。
首から上は動かさない。座標は体の mm（x は本人の左が正、前が -y、床が 0）。数値は「元の何倍か」で書く。"""
import numpy as np
from .core import *

Y0 = -14.0                                                # 体の前後の中心（uniform.YS）
_c = lambda *q: curve(*zip(*sorted(q)))
#            高さ: 胴の横幅。肩をせまく、腰のくびれを深く、骨盤を広く
SX = _c((690, 1.0), (790, 1.018), (870, 1.045), (930, 1.065), (985, 1.055), (1056, .995), (1108, .925), (1150, .868), (1185, .848), (1208, .852), (1243, .862), (1278, .872), (1325, .884), (1372, .888), (1419, .890), (1452, .900), (1473, .935), (1495, 1.0), (1520, 1.0))
#            前と後ろの厚み。みぞおちから下腹と、腰の後ろをへこませ、お尻を後ろへ
SF = _c((690, 1.0), (790, .995), (930, .985), (985, .97), (1056, .915), (1108, .885), (1150, .855), (1185, .85), (1208, .858), (1243, .885), (1278, .935), (1325, .955), (1372, .935), (1419, .935), (1452, .96), (1495, 1.0), (1520, 1.0))
SB = _c((690, 1.0), (790, 1.032), (870, 1.075), (930, 1.11), (985, 1.10), (1056, 1.0), (1108, .93), (1150, .875), (1185, .85), (1243, .865), (1325, .88), (1372, .895), (1419, .92), (1452, .95), (1495, 1.0), (1520, 1.0))
# 腕の太さ（軸からの距離）と、脚の太さ・脚の軸の左右位置（元 → 後）
KA = _c((760, .92), (940, .92), (985, .92), (1050, .93), (1120, .92), (1200, .93), (1330, .94), (1400, .94), (1470, .93))
KL = _c((0, .90), (90, .90), (130, .88), (280, .92), (400, .96), (510, .93), (610, .97), (720, 1.0), (800, 1.015), (880, 1.015), (960, 1.0))
LX = _c((0, 74), (400, 74), (510, 74), (720, 72), (880, 70), (965, 68)); LX2 = _c((0, 58), (100, 58), (280, 60), (400, 61), (510, 63), (720, 67), (880, 69.5), (965, 69))
INSET, DROP = 17.0, 9.0                                   # 腕を内へ寄せる量と、肩先を下げる量（なで肩）
# 腕と胴の境目: 高さ → (胴のふち, 腕のふち)
BD = (_c((700, 238), (780, 238), (880, 216), (970, 198), (1050, 166), (1150, 128), (1240, 118), (1300, 116), (1360, 112), (1470, 105), (1520, 105)), _c((700, 264), (780, 264), (880, 250), (970, 242), (1050, 206), (1150, 158), (1240, 146), (1300, 158), (1360, 170), (1470, 165), (1520, 165)))


def _axis():
    from .tailor import Arm
    a = Arm(1); C = a.C + [0, Y0, 0]; d = unit(C[-1] - C[-12]); E = C[-1] + d * np.linspace(4, 240, 40)[:, None]; return np.vstack([C, E])


_A = None


def shape(P, waist=1.0):
    """体のまわりの点を動かす。waist: 胴のくびれをどれだけ掛けるか（腕と脚はいつも同じ）"""
    global _A
    if _A is None: _A = _axis()
    P = np.asarray(P, float); Q = P.reshape(-1, 3); x, y, z = Q.T; ax, s = np.abs(x), np.where(x < 0, -1.0, 1.0); zc = np.clip(z, 0, 1520); up = smoothstep(1500, 1470, z)
    m = lambda f: 1 + (f(np.clip(zc, 690, 1520)) - 1) * waist
    # 胴。前後の倍率は中心でなめらかに入れ替える。離れた裾（燕尾やドレス）ほど弱める
    far = smoothstep(300, 170, np.hypot(x, y - Y0)); k = smoothstep(-34, 34, y - Y0); sy = lerp(m(SF), m(SB), k); dT = np.stack([x * (m(SX) - 1), (y - Y0) * (sy - 1), -DROP * smoothstep(62, 140, ax) * smoothstep(1330, 1430, z)], 1) * np.where(z < 1000, far, 1)[:, None]
    # 胸もと。左右へなだらかに丸くして、板のような平らさをなくす。布が渡るので、真ん中はくぼませない
    dT[:, 1] -= 13.0 * waist * np.exp(-(np.maximum(ax - 30, 0) / 42) ** 2 - ((z - 1310) / np.where(z > 1310, 58, 40)) ** 2) * smoothstep(-10, -80, y - Y0)
    # 腕
    d = np.empty(len(Q)); C = np.empty((len(Q), 3)); q = Q * np.array([1, 1, 1.0]); q[:, 0] = ax
    for a in range(0, len(Q), 20000):
        D = ((q[a:a + 20000, None] - _A[None]) ** 2).sum(-1); i = D.argmin(1); j = np.clip(i, 1, len(_A) - 2); T = unit(_A[j + 1] - _A[j - 1]); r = q[a:a + 20000] - _A[i]; C[a:a + 20000] = _A[i] + T * (r * T).sum(1, keepdims=True)
    R = q - C; dA = R * ((KA(np.clip(C[:, 2], 760, 1470)) - 1) * smoothstep(190, 95, np.linalg.norm(R, axis=1)))[:, None] + np.array([-INSET, 0, -DROP]); hand = np.maximum(968 - C[:, 2], 0); dA += np.array([-.02, 0, .08]) * hand[:, None]; dA[:, 0] *= s       # 手は長さも少し縮める
    b0, b1 = BD[0](np.clip(z, 700, 1520)), BD[1](np.clip(z, 700, 1520)); w = smoothstep(b0, b1, ax) * smoothstep(715, 770, z)
    # 脚
    c, c2 = LX(np.clip(z, 0, 965)), LX2(np.clip(z, 0, 965)); lx = x + 6.0 - s * c; r = np.hypot(lx, y - Y0 - 4); win = smoothstep(150, 78, r) * smoothstep(955, 860, z); ft = smoothstep(110, 60, z); kl = KL(np.clip(z, 0, 960)); mid = smoothstep(0, 26, ax)
    dL = np.stack([(lx * (kl - 1) + s * (c2 - c)) * mid, (y - Y0 - 4) * (lerp(kl, .92, ft) - 1), 0 * z], 1) * lerp(win, smoothstep(235, 175, r), ft)[:, None]
    return (Q + ((dT * (1 - smoothstep(955, 860, z) * (1 - far) )[:, None] + dL) * (1 - w[:, None]) + dA * w[:, None]) * up[:, None]).reshape(P.shape)


def warp(V, N=None, arm=None, waist=1.0, sh=0.0):
    """頂点と向きを動かす。arm: 腕の骨の重みの合計。軍服の腕は左右の位置が sh だけずれているので、そろえてから動かし、元へ戻す"""
    o = 0 if arm is None else np.asarray(arm)[:, None] * np.array([sh, 0, 0]); f = lambda p: shape(p + o, waist) - o; W = f(V)
    if N is None: return W
    e = .8; J = np.stack([(f(V + d) - f(V - d)) / (2 * e) for d in np.eye(3) * e], -1); return W, unit(np.einsum("nji,nj->ni", np.linalg.inv(J), N))


ARMS = ("Shoulder", "UpperArm", "LowerArm", "Hand", "Index", "Middle", "Ring", "Little", "Thumb", "Cape")


def dress(m, waist=1.0, sh=0.0, low=False):
    """部品（m 単位）へ掛ける。low なら首から下だけ（顔の形のキーはそのまま使える）"""
    a = sum((v for k, v in (getattr(m, "W", None) or {}).items() if k.split("_")[0].rstrip("123") in ARMS or k.startswith("Cape")), np.zeros(len(m.V))); V = m.V / MM; i = np.nonzero(V[:, 2] < 1500)[0] if low else np.arange(len(V)); N = getattr(m, "N", None)
    if N is None: V[i] = warp(V[i], None, a[i], waist, sh)
    else: N = np.array(N, float); V[i], N[i] = warp(V[i], N[i], a[i], waist, sh); m.N = N
    if low: V[i] -= vertex_normals(V, m.F)[i] * (4.0 * smoothstep(1488, 1462, V[i, 2]))[:, None]          # 襟の中の肩は、どの服からも出ないように少し痩せさせる
    m.V = V * MM; return m


def move_bones(B, sh=0.0):
    out = {}
    for n, (h, t, p) in B.items():
        if n.startswith(("Head", "Hair", "Root", "Neck")): out[n] = (h, t, p); continue
        a = 1.0 if n[:-2].rstrip("123") in ("UpperArm", "LowerArm", "Hand", "Index", "Middle", "Ring", "Little", "Thumb") or n.startswith("Cape") else 0.0; q = shape(np.array([h, t], float) + [a * sh, 0, 0]) - [a * sh, 0, 0]
        if n.startswith("Shoulder"): q[1] = shape(np.array(t, float) + [sh, 0, 0]) - [sh, 0, 0]
        if n in ("Hips", "Spine", "Chest"): q = np.array([h, t], float)          # 背骨は動かさない
        out[n] = (tuple(q[0]), tuple(q[1]), p)
    return out
