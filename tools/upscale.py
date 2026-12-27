"""設定画を 4 倍に拡大して work/up に置く（Real-CUGAN。この端末の中だけで動き、画像は外へ送らない）
使い方: python tools/upscale.py [設定画の名前 ...]   名前を省くと、制作で使う 10 枚すべて。Ubuntu では先に apt-get install libomp5-18 が要る"""
import os, sys
from PIL import Image
from realcugan_ncnn_py import Realcugan
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); SRC = os.path.join(ROOT, "docs/references/silver-prince/images"); DST = os.path.join(ROOT, "work/up")
names = sys.argv[1:] or [f[:-4] for f in sorted(os.listdir(SRC)) if f[:2] in ("00", "01", "02", "05", "07", "08", "09", "10", "11", "12")]
os.makedirs(DST, exist_ok=True); r = Realcugan(gpuid=-1, scale=2, noise=0, num_threads=os.cpu_count() or 4, model="models-se", tilesize=200)
for n in names:
    im = Image.open(os.path.join(SRC, n + ".png")).convert("RGB"); im = r.process_pil(r.process_pil(im)); im.save(os.path.join(DST, n + ".png")); print(n, im.size, flush=True)
