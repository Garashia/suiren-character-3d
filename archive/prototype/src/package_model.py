"""Gzip a generated GLB and split its bytes for a static site deployment."""
from pathlib import Path
import gzip,json
model=Path(__file__).resolve().parents[1]/'docs'/'model'
data=gzip.compress((model/'suiren.glb').read_bytes(),compresslevel=9,mtime=0)
paths=[]
for i,start in enumerate(range(0,len(data),192*1024)):
    p=f'part-{i:03d}.bin'
    (model/p).write_bytes(data[start:start+192*1024])
    paths.append(p)
(model/'chunks.json').write_text(json.dumps(paths))
print(len(data), len(paths))
