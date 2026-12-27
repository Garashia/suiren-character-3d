"""設定画の切り出し。原本は docs/references/silver-prince/images、拡大版（4 倍）は work/up に置く"""
import os
import numpy as np
from PIL import Image
from .core import path

REF = lambda n: Image.open(path("docs", "references", "silver-prince", "images", n + ".png")).convert("RGB")


def up(n):
    """4 倍に拡大した設定画。無ければ、その場で補間して作る"""
    f = path("work", "up", n + ".png")
    if os.path.exists(f):
        return Image.open(f).convert("RGB")
    a = REF(n); return a.resize((a.width * 4, a.height * 4), Image.LANCZOS)


def head_crop(c, r):
    """全身図（02-body-8）の c 列 r 行から頭だけを切り出し、もう一度拡大した 横 700 px の絵。頭頂の上に 40 px の余白を残す"""
    f = path("work", f"headb_{c}{r}.png")
    if not os.path.exists(f):
        im = up("02-body-8"); x0, y0 = 313.5 * c, 627 * r; h = 277 / 3.18 / 2
        cx, top = {(2, 0): (773.4, 15.0), (0, 1): (159.2, 642.0), (2, 1): (790.0, 642.0)}[c, r]
        m = 40 * 2 * h / 700; im.crop([int(4 * v) for v in (cx - h, top - 3 - m, cx + h, top - 3 + 2 * h)]).resize((700, 740), Image.LANCZOS).save(f)
    return Image.open(f).convert("RGB")
