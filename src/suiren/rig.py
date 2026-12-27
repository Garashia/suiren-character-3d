"""骨とウェイト。布や髪の揺れ物も骨にして、ブラウザ側で揺らす。座標は体の mm（前が -y）"""
import numpy as np
from .core import *
from .uniform import arm_frame, W_, YS

SK = {"FL": 32, "SL": 75, "BL": 128, "B": 180, "BR": -128, "SR": -75, "FR": -32}                       # 燕尾の骨の角度（前 0、左が正）
CP = {"F": -10, "S": 80, "B": 175}                                                                     # 片マント


def bones(J):
    """名前 → (根元, 先, 親)"""
    b = dict(Root=((0, 0, 0), (0, 0, 120), None), Hips=((-3, -4, 955), (-3, -6, 1060), "Root"), Spine=((-3, -6, 1060), (-3, -10, 1200), "Hips"), Chest=((-3, -10, 1200), (-1, -8, 1470), "Spine"), Neck=((-1, -6, 1470), (0, -6, 1556), "Chest"), Head=((0, -6, 1556), (0, -6, 1760), "Neck"))
    for s, k in ((1, "L"), (-1, "R")):
        x, z, _ = arm_frame(np.array([302.0, 500.0, 694.0]), s); y = [-10, -9, 2 + YS + 10]
        S, E, W = [np.array([x[i], y[i], z[i]]) for i in range(3)]; f = np.array([1.0, 1, 1]) if s > 0 else np.array([-1.0, 1, 1]); o = np.zeros(3) if s > 0 else np.array([(516 - 505) * -2 * 1.173, 0, 0]); w = lambda p: np.asarray(p) * f + o
        b["Shoulder_" + k] = ((s * 40, -8, 1440), tuple(S), "Chest"); b["UpperArm_" + k] = (tuple(S), tuple(E), "Shoulder_" + k); b["LowerArm_" + k] = (tuple(E), tuple(W), "UpperArm_" + k); b["Hand_" + k] = (tuple(W), tuple(w(J["Middle"][0])), "LowerArm_" + k)
        for n, P in J.items():
            for i in range(3): b[f"{n}{i + 1}_{k}"] = (tuple(w(P[i])), tuple(w(P[i + 1])), f"{n}{i}_{k}" if i else "Hand_" + k)
        px = lambda a, py: W_(a, py); l = (571, 572, 566.5) if s > 0 else (456, 449, 445.5)
        (hx, hz), (kx, kz), (ax, az) = W_(l[0], 780), W_(l[1], 1090), W_(l[2], 1410); b["UpperLeg_" + k] = ((float(hx), -6, float(hz)), (float(kx), 0, float(kz)), "Hips"); b["LowerLeg_" + k] = ((float(kx), 0, float(kz)), (float(ax), 8, float(az)), "UpperLeg_" + k); b["Foot_" + k] = ((float(ax), 8, float(az)), (float(ax), -90, 30), "LowerLeg_" + k)
    for n, a in SK.items():
        r = np.radians(a); d = np.array([np.sin(r), -np.cos(r), 0]); p = [np.array([d[0] * w, d[1] * q + YS + 10, z]) for w, q, z in ((120, 100, 1080), (175, 122, 905), (222, 138, 735), (250, 160, 560))]
        for i in range(3): b[f"Skirt{n}{i + 1}"] = (tuple(p[i]), tuple(p[i + 1]), f"Skirt{n}{i}" if i else "Hips")
    for n, a in CP.items():
        r = np.radians(a); d = np.array([np.sin(r), -np.cos(r), 0]); p = [np.array([c + d[0] * w, 6 + YS + d[1] * q, z]) for c, w, q, z in ((158, 46, 66, 1425), (163, 68, 88, 1310), (168, 84, 104, 1200))]
        for i in range(2): b[f"Cape{n}{i + 1}"] = (tuple(p[i]), tuple(p[i + 1]), f"Cape{n}{i}" if i else "Shoulder_L")
    for n, a in (("F", 0), ("R", -70), ("L", 70), ("BR", -140), ("BL", 140)):
        r = np.radians(a); d = np.array([np.sin(r), -np.cos(r), 0]); b["Hair" + n + "1"] = (tuple(np.array([0, -4, 1690]) + d * 60), tuple(np.array([0, -4, 1610]) + d * 96), "Head"); b["Hair" + n + "2"] = (tuple(np.array([0, -4, 1610]) + d * 96), tuple(np.array([0, -4, 1515]) + d * 92), "Hair" + n + "1")
    return b


def add(W, n, name, idx, w):
    W.setdefault(name, np.zeros(n))[idx] += w


def chain(z, stops):
    """高さ z を骨の列へ割り振る。stops = [(境目の z, 幅, 上の骨, 下の骨)...] 上から順"""
    out = {}; rest = np.ones(len(z))
    for e, w, up, dn in stops:
        k = smoothstep(e + w, e - w, z); out[up] = out.get(up, 0) + rest * (1 - k); rest = rest * k; last = dn
    out[last] = out.get(last, 0) + rest; return out


def angular(a, table):
    """角度 a を、両どなりの骨へ分ける"""
    ks = sorted(table, key=lambda k: table[k] % 360); th = np.array([table[k] % 360 for k in ks], float); a = a % 360; out = {k: np.zeros(len(a)) for k in ks}
    for i in range(len(ks)):
        t0, t1 = th[i], th[(i + 1) % len(ks)] + (360 if i == len(ks) - 1 else 0); aa = np.where(a < t0, a + 360, a) if i == len(ks) - 1 else a; m = (aa >= t0) & (aa < t1 + 1e-9); q = np.where(m, smoothstep(0, 1, (aa - t0) / max(t1 - t0, 1e-6)), 0); out[ks[i]] += np.where(m, 1 - q, 0); out[ks[(i + 1) % len(ks)]] += np.where(m, q, 0)
    return out


def part_weights(m, J, B):
    n = len(m.V); P = m.V / MM; W = {}; o = 0; elbow = W_(0, 500)[1]
    body = lambda z: chain(z, [(1205, 70, "Chest", "Spine"), (1070, 55, "Spine", "Hips")])
    for tag, c in m.vt:
        i = np.arange(o, o + c); p = P[i]; o += c; x, y, z = p.T; one = np.ones(c)
        if tag in ("torso", "chest", "panel", "hip"):
            if tag in ("panel", "hip"):
                w = {"Hips": one.copy()}; k = smoothstep(960, 760, z) * .55; s = smoothstep(-30, 30, x + 3); w["Hips"] -= k; w["UpperLeg_L"], w["UpperLeg_R"] = k * s, k * (1 - s)
            else: w = body(z)
        elif tag == "collar": w = {"Chest": smoothstep(1535, 1495, z), "Neck": 1 - smoothstep(1535, 1495, z)}
        elif tag[:3] == "arm":
            s = tag[3]; w = chain(z, [(elbow, 34, "UpperArm_" + s, "LowerArm_" + s)]); k = smoothstep(1425, 1455, z) * .35; w["UpperArm_" + s] = w["UpperArm_" + s] * (1 - k); w["Shoulder_" + s] = k
        elif tag[:4] == "cuff": w = {"LowerArm_" + tag[4]: one}
        elif tag[:4] == "epau":
            s = tag[4]; k = smoothstep(75, 130, np.abs(x)); w = {"Chest": 1 - k, "Shoulder_" + s: k * .78, "UpperArm_" + s: k * .22}
        elif tag[:4] == "hand":
            s = tag[4]; H, T = np.array(B["Hand_" + s][0]), None; names = [f"{f}{j}_{s}" for f in J for j in (1, 2, 3)]; D = []
            for q in names + ["Hand_" + s]:
                a, b = np.array(B[q][0]), np.array(B[q][1]); t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1); D.append(np.linalg.norm(p - a - t[:, None] * (b - a), axis=1) * (.8 if q[:4] == "Hand" else 1))
            D = np.array(D); k = np.exp(-((D - D.min(0)) / 3.2) ** 2); k /= k.sum(0); w = {q: k[j] for j, q in enumerate(names + ["Hand_" + s])}; g = smoothstep(H[2] + 10, H[2] + 32, z); w = {q: v * (1 - g) for q, v in w.items()}; w["LowerArm_" + s] = g
        elif tag[:3] == "leg":
            s = tag[3]; w = chain(z, [(905, 60, "Hips", "UpperLeg_" + s), (W_(0, 1090)[1], 45, "UpperLeg_" + s, "LowerLeg_" + s)])
        elif tag[:4] == "boot":
            s = tag[4]; w = chain(z, [(138, 26, "LowerLeg_" + s, "Foot_" + s)])
        elif tag == "skirt":
            a = np.degrees(np.arctan2(x * np.where(np.abs(x) > 0, 1, 1) / 1.35, -(y - YS))); g = angular(a, {k: v for k, v in SK.items()}); w = {}
            for k, v in g.items():
                for q, u in chain(z, [(1040, 50, "Hips", f"Skirt{k}1"), (905, 60, f"Skirt{k}1", f"Skirt{k}2"), (735, 60, f"Skirt{k}2", f"Skirt{k}3")]).items(): w[q] = w.get(q, 0) + v * u
        elif tag == "cape":
            a = np.degrees(np.arctan2(x - 165, -(y - 6 - YS))); a = np.where(a < -90, a + 360, a); w = {}
            g = {"F": smoothstep(78, -8, a), "B": smoothstep(82, 172, a)}; g["S"] = 1 - g["F"] - g["B"]
            for k, v in g.items():
                for q, u in chain(z, [(1395, 30, "Shoulder_L", f"Cape{k}1"), (1310, 45, f"Cape{k}1", f"Cape{k}2")]).items(): w[q] = w.get(q, 0) + v * u
        else: raise ValueError(tag)
        for k, v in w.items(): add(W, n, k, i, v)
    return W


def hair_weights(m):
    P = m.V / MM; n = len(P); a = np.degrees(np.arctan2(P[:, 0], -(P[:, 1] + 4))); g = angular(a, dict(F=0, R=-70, L=70, BR=-140, BL=140)); k1 = smoothstep(1665, 1590, P[:, 2]) * .75; k2 = smoothstep(1600, 1500, P[:, 2]); W = {"Head": 1 - np.maximum(k1, k2)}; W["Head"] = np.ones(n) - np.clip(k1 + k2, 0, 1)
    for k, v in g.items(): W[f"Hair{k}1"] = v * np.clip(k1 - k2 * .4, 0, 1) * 1.0; W[f"Hair{k}2"] = v * k2
    return W


def limit4(W):
    k = list(W); A = np.stack([np.broadcast_to(W[q], len(W[k[0]])) for q in k]).astype(float); A = np.clip(A, 0, None); o = np.sort(A, 0)[-4] if len(k) > 4 else 0; A = np.where(A >= o, A, 0); A /= np.maximum(A.sum(0), 1e-9); return {q: A[i] for i, q in enumerate(k) if A[i].max() > 1e-3}


def assign(parts, J):
    B = bones(J)
    for n, m in parts.items():
        m.W = {}
        if hasattr(m, "vt"): W = part_weights(m, J, B)
        elif n in ("Suiren_Hair", "Suiren_HairPlate", "Suiren_HairView"): W = hair_weights(m)
        elif n == "Suiren_Head":
            z = m.V[:, 2] / MM; f = smoothstep(1500, 1545, z); y = m.V[:, 1] / MM; f = np.where(z > 1530, np.maximum(f, smoothstep(6, -28, y)), f); W = {"Head": f, "Neck": (1 - f) * smoothstep(1448, 1478, z), "Chest": (1 - f) * (1 - smoothstep(1448, 1478, z))}
        else: W = {"Head": np.ones(len(m.V))}
        m.W = limit4(W)
    return B


def armature(B, objs, coll):
    import bpy
    from mathutils import Vector
    a = bpy.data.armatures.new("Suiren_Rig"); ob = bpy.data.objects.new("Suiren_Rig", a); coll.objects.link(ob); bpy.context.view_layer.objects.active = ob; bpy.ops.object.mode_set(mode="EDIT"); E = {}
    for n, (h, t, p) in B.items():
        e = a.edit_bones.new(n); e.head, e.tail = Vector(np.array(h, float) * MM), Vector(np.array(t, float) * MM); e.roll = 0; E[n] = e
        if p: e.parent = E[p]
    bpy.ops.object.mode_set(mode="OBJECT"); a.display_type = "STICK"; ob.show_in_front = True
    for o in objs:
        o.parent = ob; md = o.modifiers.new("Rig", "ARMATURE"); md.object = ob
    return ob
