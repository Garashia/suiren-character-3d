"""睡蓮のモデルを組み立てる。 使い方: python src/build.py [--only head,hair,...] [--fast]
出力: work/model/（GLB と絵。ビューア用）と model/Suiren.blend"""
import sys, os, json, time, hashlib, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
from PIL import Image
from suiren import blend as B
from suiren.core import *
from suiren.place import head_to_world, HK

ARGS = sys.argv[1:]
ONLY = ARGS[ARGS.index("--only") + 1].split(",") if "--only" in ARGS else None
FAST = "--fast" in ARGS
WORK, TEX, OUT = path("work", "x")[:-2], path("work", "tex", "x")[:-2], path("work", "model", "tex", "x")[:-6]
PUB = os.path.join(OUT, "tex")
want = lambda k: ONLY is None or k in ONLY
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def simple(name, tex=None):
    """GLB に書き出すための材質。ブラウザ側は材質の名前だけを見て、自前の塗りに置き換える"""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; n.clear()
    o, b = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeBsdfPrincipled"); l.new(b.outputs[0], o.inputs[0]); b.inputs["Roughness"].default_value = .85
    v = n.new("ShaderNodeVertexColor"); v.layer_name = "Col"
    if tex and os.path.exists(tex):
        t = n.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(tex, check_existing=True); x = n.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = 1
        l.new(t.outputs[0], x.inputs[6]); l.new(v.outputs[0], x.inputs[7]); l.new(x.outputs[2], b.inputs["Base Color"])
        if "Hair" in name:                                       # 髪は絵の形に抜く
            g = n.new("ShaderNodeMath"); g.operation = "GREATER_THAN"; g.inputs[1].default_value = .5; l.new(t.outputs[1], g.inputs[0]); l.new(g.outputs[0], b.inputs["Alpha"])
        elif name == "SU_Eyes": l.new(t.outputs[1], b.inputs["Alpha"]); m.surface_render_method = "BLENDED"
    else:
        l.new(v.outputs[0], b.inputs["Base Color"])
    return m


def world_head(mesh):
    """頭の単位（mm、あご先 1447）で作った部品を、体の上の位置へ移す"""
    d = {k: v.copy() for k, v in mesh.keys.items()}
    mesh.V = head_to_world(mesh.V / MM) * MM
    mesh.keys = {k: v * HK for k, v in d.items()}
    return mesh


def main():
    os.makedirs(PUB + "-s", exist_ok=True)
    B.reset(); coll = {}; made = []
    def put(mesh, mats, group, **k):
        c = coll.setdefault(group, B.collection(group)); o = B.to_object(mesh, mats, c, **k); made.append(o); a = getattr(mesh, "attr", None) or {}
        if "bias" in a:                                          # 毛束の重なりの順（手前へ寄せる mm）
            me = o.data; v = np.empty(len(me.loops), int); me.loops.foreach_get("vertex_index", v); l = me.uv_layers.new(name="Bias"); l.data.foreach_set("uv", np.stack([a["bias"][v] / 16 + .5, 0 * a["bias"][v]], 1).astype(np.float32).ravel()); me.uv_layers.active_index = 0
        return o
    def stage(name, fn):
        """部位ごとに作った結果を残しておき、--only で選ばなかった部位は前の結果を使う"""
        f = os.path.join(WORK, f"part_{name}.pkl")
        if want(name) or not os.path.exists(f):
            r = fn(); pickle.dump(r, open(f, "wb")); log(name); return r
        return pickle.load(open(f, "rb"))
    def head():
        from suiren.head import Face, view_fields, MM
        from suiren import face_parts as fp, ear
        face = Face(); parts = fp.build(face); log("顔の形")
        if not FAST or not os.path.exists(os.path.join(TEX, "face.png")):
            fp.paint_face(face, os.path.join(TEX, "face.png"), 1024 if "--draft" in ARGS else 2048); fp.paint_lift(face, os.path.join(TEX, "face_lift.png"), 512); ear.paint(os.path.join(TEX, "ear.png"))
            from suiren import eyes; eyes.paint(*(os.path.join(TEX, n + ".png") for n in ("eyes_over", "eyes_under", "eyes"))); log("顔の絵")
        for n, m in parts.items():
            if n != "Suiren_Ears":
                for k, d in view_fields(m.V / MM).items(): m.keys[k] = d * MM          # 顔の向きごとの小さな補正。肌・目・眉・口に同じ式を掛ける
            if getattr(m, "ow", None) is not None:                 # 頂点カラーの A に輪郭線の太さを入れる
                m.C[:, 3] = np.where(m.ow > .5, 1, 0)
            world_head(m)
        return parts
    M = lambda n, t=None: simple(n, t and os.path.join(TEX, t))
    def hair():
        from suiren.head import Skull
        from suiren.hair import Hair, paint
        h = Hair(Skull()); r = h.build(); paint(os.path.join(TEX, "hair.png"), h.tile); h.bake(os.path.join(TEX, "dome.png"))
        for m in r.values():
            m.N = None if m.N is None else m.N; world_head(m)
        return r
    def uniform():
        from suiren import uniform as U
        r, J = U.build(); U.paint(os.path.join(TEX, "cloth.png")); return r, J
    parts = stage("head", head)
    from suiren import rig
    have = lambda n: want(n) or os.path.exists(os.path.join(WORK, f"part_{n}.pkl")); hr = stage("hair", hair) if have("hair") else {}; un, joints = stage("uniform", uniform) if have("uniform") else ({}, None)
    BN = rig.assign({**parts, **hr, **un}, joints) if joints else None
    if BN:                                                       # 重みを決めてから、体格を整える（骨も同じ式で動かす）
        from suiren import figure
        from suiren.tailor import SHIFT
        for n, m in un.items(): figure.dress(m, .6 if n != "Suiren_Hands" else 1.0, SHIFT, bust=1.0 if n != "Suiren_Hands" else 0.0)
        figure.dress(parts["Suiren_Head"], 1.0, 0, True, bust=0.0); BN = figure.move_bones(BN, SHIFT); log("体格")
    mats = dict(Suiren_Head=[M("SU_Skin", "face.png"), M("SU_LidWall"), M("SU_Mouth")], Suiren_Brows=M("SU_Brow"), Suiren_Mouth=M("SU_Mouth"), Suiren_MouthLine=M("SU_Lash"), Suiren_Ears=M("SU_Ear", "ear.png"))
    for n, m in parts.items():
        put(m, mats.get(n) or M("SU_Eyes", "eyes.png"), "Head")
    for n, m in hr.items():
        put(m, M({"Suiren_Hair": "SU_Hair", "Suiren_HairPlate": "SU_HairPlate", "Suiren_HairCap": "SU_HairCap"}[n], {"Suiren_Hair": "hair.png", "Suiren_HairPlate": "dome.png"}.get(n)), "Hair")
    for n, m in un.items():
        put(m, [M("SU_Cloth", "cloth.png"), M("SU_ClothB", "body.png")] if n == "Suiren_Uniform" else M(dict(Suiren_Uniform="SU_Cloth", Suiren_Gold="SU_Gold", Suiren_Gem="SU_Gem", Suiren_Hands="SU_SkinBody")[n], "cloth.png" if n == "Suiren_Uniform" else None), "Body")
    if BN: rig.armature(BN, list(made), B.collection("Rig")); log("骨", len(BN))
    log("部品", len(made))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "stage.blend"), compress=False)
    for o in bpy.data.objects: o.select_set("EyeStates" not in o.name)   # 公開ページは 1 枚の面の中で目の絵を入れ替える
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, "suiren.glb"), use_selection=True, export_format="GLB", export_yup=True, export_apply=False, export_morph=True, export_morph_normal=False, export_skins=True, export_animations=True,
                              export_image_format="NONE", export_materials="EXPORT", export_vertex_color="ACTIVE", export_all_vertex_colors=False)
    tex = []
    for f in sorted(os.listdir(TEX)):
        if f.endswith(".png") and f not in ("eyes.png", "iris.png") and not f.startswith("fit_"):      # fit_ は私服（fits.py が書き出す）
            # 顔はなめらかな濃淡だけなので、圧縮で段や輪が出ないよう無劣化にする
            n = f[:-4]; im = Image.open(os.path.join(TEX, f)); kw = dict(method=4, lossless=n.startswith("face"), exact=n.startswith("eyes")); im.save(os.path.join(PUB, n + ".webp"), quality=90, **kw); im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(os.path.join(PUB + "-s", n + ".webp"), quality=88, **kw); tex.append(n)
    json.dump(dict(tex=tex, mark=hashlib.sha256(b"".join(open(f, "rb").read() for f in [os.path.join(OUT, "suiren.glb")] + [os.path.join(PUB, n + ".webp") for n in tex])).hexdigest()[:8]), open(os.path.join(OUT, "info.json"), "w"))
    log("書き出し", round(os.path.getsize(os.path.join(OUT, "suiren.glb")) / 1e6, 2), "MB")
    if "--release" in ARGS:                                      # 配布用: 絵を埋め込んだ GLB と、.blend
        rel = path("work", "release", "x")[:-1]; os.makedirs(rel, exist_ok=True)
        for o in made:                                            # 基準の顔は口を閉じる
            o.select_set(True); kb = o.data.shape_keys
            for k, v in (("Close", 1.0),):
                if kb and k in kb.key_blocks: kb.key_blocks[k].value = v
        for o in bpy.data.objects:
            if o.type == "ARMATURE": o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=os.path.join(rel, "Suiren.glb"), use_selection=True, export_format="GLB", export_yup=True, export_apply=False, export_morph=True, export_morph_normal=False, export_skins=True, export_animations=False, export_image_format="WEBP", export_image_quality=88, export_materials="EXPORT", export_vertex_color="ACTIVE", export_all_vertex_colors=False)
        for i in bpy.data.images:
            if i.filepath: i.pack()
        bpy.ops.wm.save_as_mainfile(filepath=path("model", "Suiren.blend"), compress=True); log("配布用", round(os.path.getsize(os.path.join(rel, "Suiren.glb")) / 1e6, 1), round(os.path.getsize(path("model", "Suiren.blend")) / 1e6, 1), "MB")


main()
