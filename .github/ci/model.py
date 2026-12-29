"""Check published character, textures and costume cache keys without Blender."""
import hashlib
import json
import struct
from pathlib import Path


def check_glb(path):
    with path.open("rb") as f:
        magic, version, size, length, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, size) != (b"glTF", 2, path.stat().st_size):
            raise ValueError(f"{path}: invalid GLB header or file length")
        if kind != b"JSON" or length % 4 or not 0 < length <= size - 20:
            raise ValueError(f"{path}: invalid GLB JSON chunk")
        scene = json.loads(f.read(length))
    if scene["asset"]["version"] != "2.0" or not scene.get("meshes") or not scene.get("nodes"):
        raise ValueError(f"{path}: expected a glTF 2.0 scene with geometry")
    print(f"{path}: {len(scene['meshes'])} meshes")


model = Path("docs/model")
check_glb(model / "suiren.glb")
info = json.loads((model / "info.json").read_bytes())
if not info.get("tex") or not info.get("fit"):
    raise ValueError("Missing textures or outfits in info.json")
for name in info["tex"]:
    for folder in ("tex", "tex-s"):
        path = model / folder / (name + ".webp")
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty texture: {path}")
for name, expected in info["fit"].items():
    check_glb(model / "fit" / (name + ".glb"))
    digest = hashlib.sha256()
    for suffix in (".glb", ".webp", "-s.webp"):  # Same order as web/build.mjs
        digest.update((model / "fit" / (name + suffix)).read_bytes())
    if digest.hexdigest()[:10] != expected:
        raise ValueError(f"Outfit {name} is out of sync with info.json")
