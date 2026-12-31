"""Minimal KN5 v6 writer, original implementation of the public binary format.

Independent validation uses an installed AcTools.dll (KunosSDK).
Format references are listed in REFERENCES.md; no existing Honjo assets used.
2026-12-23: materials may name a shader, properties and several texture slots (SHADERS below).
"""
from pathlib import Path
import struct
import numpy as np

# light answer measured in the game with a colour board (2026-12-24): sun part .20 gives the road the brightness of the sunny frames; .46 burnt out in clear weather
# shade of buildings, covers, tyres: ambient .54 (.40 left them a third darker than on the video, 2026-12-26)
BASE={'ksAmbient':0.54,'ksDiffuse':0.20,'ksSpecular':0.08,'ksSpecularEXP':20.0,'ksEmissive':0.0,'ksAlphaRef':0.5}
LAYERS=['txDiffuse','txMask','txDetailR','txDetailG','txDetailB','txDetailA','txDetailNM']
SLOT={'txDiffuse':0,'txMask':1,'txNormal':1,'txDetailR':2,'txDetailG':3,'txDetailB':4,'txDetailA':5,'txDetailNM':21}
MULTI={'multR':1.0,'multG':1.0,'multB':1.0,'multA':(1.0,1.0),'magicMult':1.0}
# shader: (extra properties with defaults, texture slots, alpha tested). Pair values go to the float2 field.
SHADERS={'ksPerPixel':({},['txDiffuse'],0),
         'ksPerPixelAT':({},['txDiffuse'],1),
         'ksTree':({},['txDiffuse'],1),
         'ksMultilayer':({**MULTI,'boh':(0.0,0.0)},LAYERS[:6],0),
         'ksMultilayer_fresnel_nm':({**MULTI,'fresnelC':0.0,'fresnelEXP':5.0,'fresnelMaxLevel':1.0,
                                     'tarmacSpecularMultiplier':1.0,'detailNMMult':(1.0,1.0)},LAYERS,0)}

def string(f,value):
    b=value.encode('utf-8'); f.write(struct.pack('<I',len(b))); f.write(b)

def node_header(f,kind,name,children=0):
    f.write(struct.pack('<I',kind)); string(f,name)
    f.write(struct.pack('<IB',children,1))

def dummy(f,name,matrix,children=0):
    node_header(f,1,name,children)
    f.write(np.asarray(matrix,dtype='<f4').tobytes())

def mesh(f,m,material_id):
    p=np.asarray(m['vertices'],dtype='<f4')
    normals=np.asarray(m['normals'],dtype='<f4')
    uv=np.asarray(m['uv'],dtype='<f4')
    tris=np.asarray(m['triangles'],dtype='<u2')
    assert len(p)<=65535 and tris.max()<len(p)
    assert np.isfinite(p).all() and np.isfinite(normals).all() and np.isfinite(uv).all()
    node_header(f,2,m['name'])
    f.write(struct.pack('<3B',int(m.get('cast_shadows',True)),1,0))
    f.write(struct.pack('<I',len(p)))
    tangent=np.tile([1,0,0],(len(p),1)).astype('<f4')
    # Tangents perpendicular to normal; planar ground UVs run along +X, so this is also the UV tangent there.
    tangent-=normals*normals[:,0,None]
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1),1e-8)[:,None]
    vertex=np.hstack((p,normals,uv,tangent)).astype('<f4')
    f.write(vertex.tobytes())
    f.write(struct.pack('<I',tris.size)); f.write(tris.tobytes())
    center=(p.min(axis=0)+p.max(axis=0))/2
    radius=np.linalg.norm(p-center,axis=1).max()
    f.write(struct.pack('<II2f3ffB',material_id,0,0.0,float(m.get('lod_out',10000.0)),*center,float(radius),int(m.get('render',True))))      # 0: only a collider, not drawn

def textures_of(mat):
    slots=SHADERS[mat.get('shader','ksPerPixel')][1]; extra=mat.get('textures',{})
    return [(s,SLOT[s],mat['texture'] if s=='txDiffuse' else extra[s]) for s in slots]

def write(path,meshes,markers,materials,texture_dir):
    texture_dir=Path(texture_dir)
    texture_names=list(dict.fromkeys(name for m in materials for _,_,name in textures_of(m)))
    with Path(path).open('wb') as f:
        f.write(b'sc6969'); f.write(struct.pack('<2I',6,0))
        f.write(struct.pack('<I',len(texture_names)))
        for name in texture_names:
            data=(texture_dir/name).read_bytes()
            f.write(struct.pack('<I',1)); string(f,Path(name).name)
            f.write(struct.pack('<I',len(data))); f.write(data)
        f.write(struct.pack('<I',len(materials)))
        for mat in materials:
            shader=mat.get('shader','ksPerPixel'); extra,_,alpha=SHADERS[shader]
            string(f,mat['name']); string(f,shader)
            blend=int(mat.get('blend',0)); f.write(struct.pack('<BBI',blend,0 if blend else alpha,1 if blend else 0)) # blend mode (1 = alpha), alpha test flag, depth mode (1 = no write, for strips on the road)
            properties={**BASE,'ksSpecular':mat.get('specular',0.08),**extra,**mat.get('props',{})}
            f.write(struct.pack('<I',len(properties)))
            for name,value in properties.items():
                string(f,name); pair=isinstance(value,(tuple,list))
                f.write(struct.pack('<f2f',0.0 if pair else value,*(value if pair else (0.0,0.0)))); f.write(bytes(28))
            slots=textures_of(mat); f.write(struct.pack('<I',len(slots)))
            for slot,index,name in slots:
                string(f,slot); f.write(struct.pack('<I',index)); string(f,Path(name).name)
        ids={m['name']:i for i,m in enumerate(materials)}
        dummy(f,'HONJO_REBUILT',np.eye(4),len(meshes)+len(markers))
        for m in meshes:
            mesh(f,m,ids[m['material']])
        for marker in markers:
            dummy(f,marker['name'],marker['matrix'])
