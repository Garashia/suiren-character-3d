import bpy
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parents[1]
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=20;s.cycles.use_denoising=False
s.world=bpy.data.worlds.new('Preview world');s.world.color=(.22,.22,.22);s.render.film_transparent=True
s.render.resolution_x=640;s.render.resolution_y=780;s.render.resolution_percentage=100;s.view_settings.view_transform='AgX'
def lamp(name,loc,power,size):
    d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;o=bpy.data.objects.new(name,d);s.collection.objects.link(o);o.location=loc;o.rotation_euler=(Vector((0,0,.95))-o.location).to_track_quat('-Z','Y').to_euler()
lamp('A',(-2,-3,3),220,3);lamp('B',(2,-2,1.8),100,2);lamp('C',(1,2,2.4),140,2)
d=bpy.data.cameras.new('Camera');o=bpy.data.objects.new('Camera',d);s.collection.objects.link(o);s.camera=o;d.type='ORTHO'
for name,loc,target,scale in [('front',(0,-4,1.2),(0,0,.78),1.83),('side',(4,0,1.2),(0,0,.78),1.83),('back',(0,4,1.2),(0,0,.78),1.83),('face',(.1,-4,1.5),(0,0,1.43),.46)]:
    o.location=loc;o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler();d.ortho_scale=scale;s.render.image_settings.file_format='PNG';s.render.filepath=str(root/'docs'/f'view-{name}.png');bpy.ops.render.render(write_still=True)

from PIL import Image
for p in (root/"docs").glob("view-*.png"):
    Image.open(p).save(p.with_suffix(".webp"),quality=90,method=6)
