"""Suiren — original character variant built using Akane's mesh algorithms.
Run: blender -b -t 4 --python src/build_suiren.py
"""
import sys, os, math, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import bpy
import numpy as np
from akane import blend as B, scene, body, lower, limbs
from akane.core import Mesh, tube, spline, grid_faces, unit, srgb, to_lin
from akane.head import C, Skull
from mathutils import Vector
T=ROOT/'textures'; T.mkdir(exist_ok=True)
OUT=ROOT/'docs'/'model'; OUT.mkdir(parents=True,exist_ok=True)

def mat(name, color, rough=.72, metal=0.):
    m=bpy.data.materials.new(name); m.use_nodes=True
    b=m.node_tree.nodes.get('Principled BSDF'); b.inputs['Base Color'].default_value=(*to_lin(srgb(color)),1)
    b.inputs['Roughness'].default_value=rough; b.inputs['Metallic'].default_value=metal
    m.diffuse_color=(*to_lin(srgb(color)),1)
    return m

def make(name,V,F,material,coll,colors=None):
    m=Mesh(name); m.add(np.asarray(V)*.001,F,color=colors)
    return B.to_object(m,material,coll)

def hair(face,coll):
    navy=mat('Suiren | midnight indigo','#24364d')
    indigo=mat('Suiren | river blue','#334c65')
    light=mat('Suiren | blue highlights','#476b80')
    # cap derives from the actual skull radius. Hairline is an asymmetric swept arc.
    th=np.linspace(-180,180,120,endpoint=False)
    limit=np.interp(np.abs(th),[0,30,60,90,140,180],[43,39,24,-18,-42,-48])
    limit+=6*np.sin(np.radians(th))
    P=np.stack([face.sk.base(th,90+(limit-90)*u)+Skull.dir(th,90+(limit-90)*u)*5 for u in np.linspace(.01,1,36)])
    F=grid_faces(36,120,wrap=True); F.append(tuple(range(120)))
    make('Suiren_HairCap',P.reshape(-1,3),F,navy,coll)
    # Back and sides: independent tapered strands, flowing below the waist.
    rng=np.random.default_rng(157)
    def lock(name,points,width,depth,material):
        q=spline(points,39)
        u=np.linspace(0,1,len(q)); w=(.50+.65*np.sin(np.pi*u)**.55)*(1-u**5)+.022
        V,F,_=tube(q,np.stack([width*w,depth*w],axis=1),sides=12,up=[0,1,0])
        return make(name,V,F,material,coll)
    for i,a in enumerate(np.linspace(57,303,45)):
        a=((a+180)%360)-180
        r=math.radians(a); side=np.sign(a)
        p=face.sk.base(np.array([a]),np.array([54.]))[0]+Skull.dir(np.array([a]),np.array([54.]))[0]*10
        x=100*math.sin(r); y=23-115*math.cos(r)
        end=980+180*(abs(a)<90)+rng.uniform(-55,52)
        lock('Suiren_BackLock_%02d'%i,[p,(x,y,1550),(x*1.13,y+12,1390),(x*1.33+12*math.sin(i*.8),max(y,35)+23,1190),(x*1.18+23,y+44,end)],12.5+rng.uniform(-2,5),5.5, [navy,indigo,indigo,light][i%4])
    # A broad parted fringe sweeps from the right-hand part to the left temple.
    for i in range(13):
        a=-26+i*3.1
        p=face.sk.base(np.array([a]),np.array([74.]))[0]
        p=p+np.array([0,-6,8])
        endx=-75+i*7
        endz=1558+19*np.sin(i/12*np.pi)
        lock('Suiren_SweptFringe_%02d'%i,[p,(endx*.42,-77,1643),(endx*.82,-93,1603),(endx,-89,endz)],8.7,4.1,[indigo,navy,indigo,light][i%4])
    for side in [-1,1]:
        for i in range(4):
            lock('Suiren_Temple_%s_%d'%(side,i),[(side*(36+i*6),-56,1642),(side*(70+i*3),-67,1585),(side*(81+i*4),-48,1470),(side*(93+i*4),-12,1375+i*10)],7,4,indigo if i%2 else navy)

def decorate(coll):
    gold=mat('Suiren | antique brass','#d4a75b',.35,.6)
    jade=mat('Suiren | jade silk','#315a5c')
    cream=mat('Suiren | ivory piping','#e6dbc2')
    dark=mat('Suiren | dark leather','#263340')
    # High collar and diagonal placket create a distinct tailored travel outfit.
    for side in [-1,1]:
        points=[(side*49,-50,1401),(side*64,-51,1396),(side*72,-53,1379),(0,-64,1358)]
        v,f,_=tube(spline(points,24),3.2,sides=9,up=[0,1,0]); make('Collar piping',v,f,cream,coll)
    # Brass clasp and fine asymmetrical embroidered line on the torso's SDF surface.
    for i,z in enumerate([1308,1263,1218,1173]):
        x=20+(1308-z)*.18
        p=np.array([[x,-160,z]],float)
        lo,hi=-180.,0.
        for j in range(24):
            m=(lo+hi)/2;p[0,1]=m
            if body.shirt_sdf(p)[0]>0:lo=m
            else:hi=m
        y=(lo+hi)/2-4
        for dx in [-6,6]:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,radius=.005,location=((x+dx)*.001,y*.001,z*.001))
            o=bpy.context.object;o.name='Brass frog closure';o.scale=(1.25,.55,.75);o.data.materials.append(gold)
        v,f,_=tube(np.array([[x-6,y,z],[x,y-1,z+2],[x+6,y,z]]),1.6,sides=8,up=[0,0,1]);make('Clasp cord',v,f,gold,coll)
    # Waist belt made using the original SDF as a radial projection target.
    a=np.linspace(0,2*np.pi,96,endpoint=False);D=np.stack([np.sin(a),-np.cos(a),np.zeros_like(a)],1)
    verts=[]
    for z in [1050,1026]:
        center=np.array([0,12,z]);lo=np.full(96,30.);hi=np.full(96,220.)
        for j in range(20):
            m=(lo+hi)/2;d=body.shirt_sdf(center+D*m[:,None]);lo=np.where(d<0,m,lo);hi=np.where(d>=0,m,hi)
        verts.append(center+D*((lo+hi)/2+3)[:,None])
    make('Waist belt',np.vstack(verts),grid_faces(2,96,wrap=True),dark,coll)

def pbr_convert():
    # Preserve original baked base maps and per-vertex face colors for glTF export.
    palette={'AK_Shirt':'#315a5c','AK_Denim':'#343d4c','AK_Shoe':'#273642','AK_SkinBody':'#e5bda5'}
    for m in bpy.data.materials:
        if not m.name.startswith('AK_') or not m.use_nodes: continue
        n=m.node_tree.nodes; l=m.node_tree.links
        image=n.get('BaseTex').image if n.get('BaseTex') else None
        base=tuple(m.diffuse_color)
        n.clear(); o=n.new('ShaderNodeOutputMaterial'); b=n.new('ShaderNodeBsdfPrincipled')
        l.new(b.outputs['BSDF'],o.inputs['Surface']);b.inputs['Roughness'].default_value=.78
        if m.name in palette:
            b.inputs['Base Color'].default_value=(*to_lin(srgb(palette[m.name])),1);m.diffuse_color=b.inputs['Base Color'].default_value
        elif image:
            t=n.new('ShaderNodeTexImage');t.image=image;l.new(t.outputs['Color'],b.inputs['Base Color'])
        else:
            b.inputs['Base Color'].default_value=base
            if m.name in ('AK_Eye','AK_Lash','AK_Brow','AK_Mouth','AK_LidWall'):
                v=n.new('ShaderNodeVertexColor');v.layer_name='Col';l.new(v.outputs['Color'],b.inputs['Base Color'])
    for o in bpy.context.scene.objects:
        if o.type=='MESH':
            for mod in list(o.modifiers):
                if mod.name=='Outline':o.modifiers.remove(mod)

def main():
    B.reset()
    root=B.collection('Suiren');head=B.collection('Face',root);bodyc=B.collection('Body',root);hairc=B.collection('Long hair',root)
    face,parts,obs=scene.head_objects(head,str(T),size=768)
    print('FACE DONE',flush=True)
    hair(face,hairc)
    # Garment and hand topology inherit Akane's SDF/relax algorithms.
    meshes,bodyobs=scene.body_objects(bodyc,str(T),size=512)
    for o in list(bodyobs.values()):
        if 'earring' in o.name.lower():bpy.data.objects.remove(o,do_unlink=True)
    decorate(bodyc)
    pbr_convert()
    # Uniformly shorten stature and change overall proportions while retaining alignment.
    for o in list(bpy.context.scene.objects):
        if o.type!='MESH':continue
        o.name=o.name.replace('Akane','Suiren')
        o.scale.x*=.96;o.scale.y*=.92;o.scale.z*=.94
        o.location.x*=.96;o.location.y*=.92;o.location.z*=.94
        if o.data.shape_keys:
            for k in list(o.data.shape_keys.key_blocks)[1:]:
                if k.name not in ('Blink','Joy','Smile','A','Wide'):o.shape_key_remove(k)
    bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'Suiren.blend'),compress=True)
    bpy.ops.export_scene.gltf(filepath=str(OUT/'suiren.glb'),export_format='GLB',export_morph=True,export_materials='EXPORT')
    s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.use_denoising=False
    s.render.resolution_x=900;s.render.resolution_y=1000;s.render.resolution_percentage=100;s.world=bpy.data.worlds.new('Studio world');s.world.color=(.24,.24,.24)
    def lamp(name,loc,power,size):
        d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;o=bpy.data.objects.new(name,d);s.collection.objects.link(o);o.location=loc;o.rotation_euler=(Vector((0,0,.95))-o.location).to_track_quat('-Z','Y').to_euler()
    lamp('Key',(-2,-3,3),220,3);lamp('Fill',(2,-2,1.8),100,2);lamp('Rim',(1,2,2.4),140,2)
    d=bpy.data.cameras.new('Portrait');o=bpy.data.objects.new('Portrait',d);s.collection.objects.link(o);s.camera=o;o.location=(.34,-4,1.2);o.rotation_euler=(Vector((0,0,.78))-o.location).to_track_quat('-Z','Y').to_euler();d.type='ORTHO';d.ortho_scale=1.85
    s.view_settings.view_transform='AgX';s.render.image_settings.file_format='PNG';s.render.filepath=str(ROOT/'docs'/'portrait.png');bpy.ops.render.render(write_still=True)
    print('SUIREN SUCCESS',flush=True)
if __name__=='__main__':main()
