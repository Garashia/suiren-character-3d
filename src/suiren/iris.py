"""元画像の瞳を、正面から見た円い絵に直す。art/eye_*.png は元画像の目の部分だけを 4 倍にした切り抜き"""
import os
import numpy as np, cv2
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter
from .core import smoothstep

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "art")
# 切り抜きの中の瞳: 中心、横と縦の半径、傾き（度）、見えている範囲の多角形、上に重なった髪の線
SRC = {
    "right": dict(c=(256, 162), r=(108, 100), rot=-14, vis=[(196, 158), (240, 122), (262, 112), (304, 106), (338, 122), (350, 146), (350, 170), (318, 193), (284, 218), (252, 243), (222, 243), (200, 232), (178, 212), (158, 190), (150, 172)],
                  hair=[[(278, 60), (278, 112)], [(316, 60), (318, 128), (322, 190)], [(222, 172), (206, 236)]], pupil=(259, 153), plum=.02),
    "left": dict(c=(216, 206), r=(110, 108), rot=-19, vis=[(128, 216), (196, 163), (240, 146), (292, 134), (312, 148), (318, 180), (316, 216), (300, 246), (262, 260), (214, 274), (160, 300), (142, 290), (126, 262)],
                 hair=[], pupil=(206, 208), plum=.03),
}


def _poly(c, X, Y, soft):
    """多角形の内側を 1、外側を 0 にした、境目のなめらかな面"""
    k = 8; n = X.shape[0]; m = np.zeros((n, n), np.uint8)
    q = np.stack([(np.array(c)[:, 0] + 1) / 2 * n, (1 - np.array(c)[:, 1]) / 2 * n], 1)
    cv2.fillPoly(m, [np.round(q * k).astype(np.int32)], 255, cv2.LINE_AA, 3); return gaussian_filter(m / 255.0, soft * n / 2)


def make(side, size=384, dull=False):
    """side の瞳の RGBA（0..1）。上が +y、円の縁が半径 1。dull は、瞳孔と光を消してくすませた「虚ろ」用"""
    S = SRC[side]; a = np.asarray(Image.open(os.path.join(ART, f"eye_{side}.png")).convert("RGB"), np.float32); h, w = a.shape[:2]
    m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.array(S["vis"], np.int32)], 255); m = cv2.erode(m, np.ones((5, 5), np.uint8))
    for l in S["hair"]: cv2.polylines(m, [np.array(l, np.int32)], False, 0, 9)
    p = S["pupil"]; cv2.ellipse(m, (int(p[0]), int(p[1])), (27, 36), 0, 0, 360, 0, -1)                  # 瞳孔と白い光は、下で描き直す
    a = cv2.inpaint(a.astype(np.uint8), 255 - m, 9, cv2.INPAINT_TELEA).astype(np.float32) / 255
    g = (np.arange(size) + .5) / size * 2 - 1; X, Y = np.meshgrid(g, -g); R = np.hypot(X, Y); T = np.degrees(np.arctan2(Y, X))
    k = np.minimum(1, .90 / np.maximum(R, 1e-6)); t = np.radians(S["rot"]); x, y = X * k, -Y * k
    u, v = S["c"][0] + (np.cos(t) * x - np.sin(t) * y) * S["r"][0], S["c"][1] + (np.sin(t) * x + np.cos(t) * y) * S["r"][1]
    o = np.stack([map_coordinates(a[..., c], [v, u], order=1, mode="nearest") for c in range(3)], -1)
    o = gaussian_filter(o, (2.2, 2.2, 0)); hexc = lambda s: np.array([int(s[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    mix = lambda o, c, m: o * (1 - m[..., None]) + (hexc(c) if isinstance(c, str) else c) * m[..., None]
    P = lambda c, soft=.012: _poly(c, X, Y, soft)
    # 元画像は赤い照明の中の絵なので、普段の光での色に戻す
    o = o * np.array([1.10, 1.17, 1.20]); g0 = o.mean(-1, keepdims=True); o = g0 + (o - g0) * 1.35
    if dull:
        o = gaussian_filter(o, (size * .06, size * .06, 0)); g0 = o.mean(-1, keepdims=True); o = (g0 + (o - g0) * .55) * .62
        o = mix(o, "#66789a" if side == "right" else "#7b6f9c", .55 * smoothstep(.2, -.5, Y)); o = mix(o, "#8f9bb4" if side == "right" else "#9c93b8", .38 * smoothstep(-.35, -.95, Y))
        o = mix(o, "#433b55", .85 * smoothstep(-.42, .30, Y)); o = mix(o, "#39324a", .55 * smoothstep(.62, .95, R)); o = mix(o, "#2b2539", .90 * smoothstep(.905, .935, R))
        return np.dstack([o.clip(0, 1), smoothstep(1.0, .965, R)])
    if side == "right":                                          # 本人の右目: 水色
        o = mix(o, "#7fb2dc", .50 * smoothstep(.25, -.15, Y) * smoothstep(1.0, .5, R)); o = mix(o, "#5d86c4", .45 * smoothstep(.45, 1.0, R) * smoothstep(.1, -.2, Y))
        o = mix(o, "#a9d3ec", .55 * P([(.06, -.06), (.62, .02), (.80, -.16), (.52, -.36), (.18, -.32)], .03))
        o = mix(o, "#d9e8f8", .62 * P([(-.26, -.10), (-.17, -.13), (-.42, -.84), (-.62, -.74)], .014))
        o = mix(o, "#f2e3d3", .86 * P([(-.30, -.50), (.02, -.40), (.36, -.36), (.50, -.44), (.40, -.72), (.12, -.88), (-.18, -.80)], .014))
        o = mix(o, "#fff6ea", .55 * P([(.02, -.44), (.20, -.42), (.12, -.84), (-.06, -.80)], .02))
        edge = .04 + .05 * X
        lines = [[(.62, .030), (1.02, .000), (1.02, -.060), (.62, -.010)], [(.74, -.20), (.95, -.27), (.93, -.33), (.74, -.235)]]; dots = [(.50, -.22, .055), (-.72, -.18, .035)]
    else:                                                        # 本人の左目: 薄紫、縁に水色
        o = mix(o, "#b79be0", .55 * smoothstep(.25, -.15, Y) * smoothstep(.75, .25, np.abs(X + .08))); o = mix(o, "#7fa6da", .55 * smoothstep(.40, .85, np.abs(X)) * smoothstep(.15, -.15, Y))
        o = mix(o, "#8fc0e6", .50 * P([(.30, -.02), (.80, .02), (.86, -.22), (.60, -.46), (.42, -.30)], .03))
        o = mix(o, "#d6cdf4", .55 * P([(-.92, -.10), (-.44, -.02), (-.40, -.10), (-.90, -.22)], .014))
        o = mix(o, "#f1e6d2", .86 * P([(-.44, -.56), (-.22, -.42), (.06, -.36), (.30, -.46), (.42, -.62), (.16, -.86), (-.20, -.86)], .014))
        o = mix(o, "#fffbee", .55 * P([(-.10, -.42), (.08, -.40), (.10, -.84), (-.10, -.84)], .02))
        edge = .03 - .03 * X
        lines = [[(.60, -.040), (1.02, -.110), (1.02, -.175), (.60, -.085)], [(.52, -.255), (.93, -.35), (.90, -.41), (.52, -.300)]]; dots = [(.62, .13, .050), (-.66, -.30, .035)]
    # 上半分の暗い紫。下の縁はくっきり、上へ行くほど濃い
    top = smoothstep(edge - .012, edge + .012, Y); o = mix(o, "#6f6689", .80 * top); o = mix(o, "#463d5a", .75 * top * smoothstep(.05, .75, Y)); o = mix(o, "#57507a", .30 * smoothstep(edge - .22, edge, Y) * (1 - top))
    # 縁: 上と横は太く、下は細い
    low = smoothstep(-.2, -.95, np.sin(np.radians(T))); wd = .125 - .065 * low
    o = mix(o, "#4c5186", .40 * smoothstep(1 - wd - .16, 1 - wd, R)); o = mix(o, "#29233a", (.96 - .20 * low) * smoothstep(1 - wd - .014, 1 - wd + .014, R))
    # 瞳孔と光
    e = np.hypot(X / .185, (Y + .16) / .275); o = mix(o, "#241d32", smoothstep(1.05, .97, e)); o = mix(o, "#5d4d70", .85 * smoothstep(.80, .62, e) * smoothstep(.04, -.31, Y)); o = mix(o, "#3a3049", .8 * smoothstep(.80, .62, e) * smoothstep(-.31, .04, Y))
    for q in lines: o = mix(o, "#ffffff", .95 * P(q, .008))
    for x0, y0, r0 in dots: o = mix(o, "#ffffff", .90 * smoothstep(r0 + .012, r0 - .012, np.hypot(X - x0, Y - y0)))
    hx, hy = -.045, -.045; o = mix(o, "#ffffff", P([(hx, hy + .125), (hx + .085, hy + .01), (hx + .015, hy - .115), (hx - .080, hy - .01)], .007)); o = mix(o, "#ffd9c0", .55 * P([(hx - .02, hy + .12), (hx + .03, hy + .12), (hx + .04, hy + .36), (hx, hy + .36)], .012))
    return np.dstack([o.clip(0, 1), smoothstep(1.0, .965, R)])


if __name__ == "__main__":
    import sys
    q = np.hstack([make("right", 480, "dull" in sys.argv), make("left", 480, "dull" in sys.argv)]); q = q[..., :3] * q[..., 3:] + (1 - q[..., 3:]) * .93
    b = Image.fromarray((q * 255).astype(np.uint8)); W = Image.new("RGB", (960, 600), (237, 237, 237)); W.paste(b, (0, 0)); W.paste(b.resize((200, 100), Image.LANCZOS), (60, 490)); W.paste(b.resize((100, 50), Image.LANCZOS), (400, 510)); W.save(sys.argv[1])
