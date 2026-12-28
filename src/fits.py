"""私服を 1 着ずつ組み立てる。 使い方: python src/fits.py [名前...]   出力: work/model/fit/<名前>.glb と .webp
骨は体と同じ物を使うので、先に build.py で体（part_uniform.pkl）を作っておく"""
import sys, os, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
from PIL import Image
from suiren import blend as B, rig, outfits, figure
from suiren.tailor import SHIFT
from suiren.core import *

OUT = path("work", "model", "fit", "x")[:-2]; os.makedirs(OUT, exist_ok=True); os.makedirs(path("work", "tex", "x")[:-2], exist_ok=True)
_, J = pickle.load(open(path("work", "part_uniform.pkl"), "rb")); BN = figure.move_bones(rig.bones(J), SHIFT)
for name in sys.argv[1:] or outfits.ALL:
    t = time.time(); o = outfits.build(name); png = path("work", "tex", f"fit_{name}.png"); d = o.paint(png); o.finish(BN); B.reset(); c = B.collection("Fit"); m = bpy.data.materials.new("SU_Fit"); ob = B.to_object(o, m, c); a = rig.armature(BN, [ob], c)
    for x in bpy.data.objects: x.select_set(True)
    f = os.path.join(OUT, name + ".glb"); bpy.ops.export_scene.gltf(filepath=f, use_selection=True, export_format="GLB", export_yup=True, export_apply=False, export_morph=False, export_skins=True, export_animations=False, export_image_format="NONE", export_materials="EXPORT", export_vertex_color="ACTIVE", export_all_vertex_colors=False)
    im = Image.open(png); im.save(f[:-4] + ".webp", quality=88, method=4); im.resize((1024, 1024), Image.LANCZOS).save(f[:-4] + "-s.webp", quality=86, method=4); o.charts = []; o.info = None; pickle.dump(o, open(path("work", f"fit_{name}.pkl"), "wb"))
    print(f"[{time.time() - t:5.1f}s] {name} 点 {len(o.V)} 面 {len(o.F)} 絵 {d:.2f} px/mm {os.path.getsize(f) / 1e6:.2f} MB + {os.path.getsize(f[:-4] + '.webp') / 1e6:.2f} MB", flush=True)
