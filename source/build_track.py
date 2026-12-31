"""Build original Honjo practice track; KN5, editable scene and validation.

Run with Python 3.12 + requirements.txt. No existing mod geometry or textures
are copied. Reference acquisitions and calibration choices remain separate.
"""
from pathlib import Path
import json, math, struct, hashlib, csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import triangle
import shapely
from shapely import contains_xy
from shapely.geometry import MultiPolygon, Polygon, LineString, Point, box
from shapely.ops import unary_union, nearest_points
from scipy.ndimage import gaussian_filter
import geometry as g
import kn5
import lighting
import replay_cameras
import scenery
import vegetation
import land_cover
import object_textures
import dds
import roadside
import props
import colliders, road_cracks
import kerb_geometry
import final_area
from paint_surface import PavedTriangles

ROOT=g.ROOT
TRACK=ROOT/'content/tracks/honjo_rebuilt'
TEXTURES=g.SOURCE/'textures'
SCENE=g.SOURCE/'scene'
for p in [TRACK,TRACK/'data',TRACK/'ui',TRACK/'extension',TEXTURES,SCENE]: p.mkdir(parents=True,exist_ok=True)
ELEV=g.Elevation()
MESHES=[]; MARKERS=[]
MATERIALS=[]
VALIDATION=[]

def material(name,color,texture=None,specular=0.08,shader='ksPerPixel',props=None,textures=None,blend=0):
    if texture is None:
        texture=name.lower()+'.png'
        Image.new('RGB',(16,16),color).save(TEXTURES/texture)
    MATERIALS[:]=[m for m in MATERIALS if m['name']!=name]     # a later definition replaces an earlier one
    MATERIALS.append({'name':name,'texture':texture,'specular':specular,'color':list(color),'shader':shader,
                      'props':props or {},'textures':textures or {},**({'blend':blend} if blend else {})})
    return name

def texture_noise(name,color,amplitude=5,size=1024):
    rng=np.random.default_rng(1049)
    noise=rng.normal(0,amplitude,(size,size))
    coarse=gaussian_filter(rng.normal(0,1,(size,size)),sigma=28,mode='wrap')
    coarse/=coarse.std()
    data=np.clip(np.asarray(color)[None,None,:]+noise[:,:,None]+coarse[:,:,None]*2,0,255).astype('uint8')
    Image.fromarray(data).save(TEXTURES/name)

def wrap_noise(rng,size,sigma):
    a=gaussian_filter(rng.normal(0,1,(size,size)),sigma=sigma,mode='wrap'); return a/a.std()

def texture_asphalt(name,color,size=1024,seed=7):
    # Tileable: fine aggregate, sparse light stones, dark binder spots, soft mottling.
    rng=np.random.default_rng(seed); c=np.asarray(color,float)[None,None,:]
    lum=rng.normal(0,4.5,(size,size))+wrap_noise(rng,size,1.2)*4+wrap_noise(rng,size,40)*2.2+wrap_noise(rng,size,160)*1.6
    stones=gaussian_filter((rng.random((size,size))>0.985).astype(float),0.7,mode='wrap'); lum+=stones/stones.max()*26
    pits=gaussian_filter((rng.random((size,size))>0.992).astype(float),0.9,mode='wrap'); lum-=pits/pits.max()*16
    tint=wrap_noise(rng,size,90)[:,:,None]*np.array([0.5,0.35,0.0])[None,None,:]
    Image.fromarray(np.clip(c+lum[:,:,None]+tint,0,255).astype('uint8')).save(TEXTURES/name)

def texture_grass(name,size=1024,seed=11):
    # Tileable mixed verge grass: green and dry tufts, blade-scale noise, a few bare-earth spots.
    rng=np.random.default_rng(seed)
    green=np.array([94,105,58.]); dry=np.array([126,120,80.]); earth=np.array([112,100,80.])
    m=np.clip(0.5+0.22*wrap_noise(rng,size,34)+0.12*wrap_noise(rng,size,8),0.08,0.92)[:,:,None]
    e=np.clip((wrap_noise(rng,size,18)-2.1)*0.8,0,0.6)[:,:,None]
    base=green*(1-m)+dry*m; base=base*(1-e)+earth*e
    blades=rng.normal(0,13,(size,size))+gaussian_filter(rng.normal(0,1,(size,size)),(3.0,0.6),mode='wrap')*14
    Image.fromarray(np.clip(base+blades[:,:,None],0,255).astype('uint8')).save(TEXTURES/name)

texture_noise('gravel.png',(147,141,127),17,512)
material('GRAVEL',(147,141,127),'gravel.png',0.03,props={'ksAmbient':.40})
if not (TEXTURES/'gsi_terrain.png').exists(): Image.open(g.REF/'gsi_orthophoto.png').save(TEXTURES/'gsi_terrain.png')
# Ground (2026-12-23): wide colour map + mask + four tiling details, see make_ground.py for the maps.
WINDOW=json.loads((TEXTURES/'baked/window.json').read_text())
def window_uv(xy): return (np.asarray(xy)-[WINDOW['x0'],WINDOW['z0']])/[WINDOW['width_m'],WINDOW['depth_m']]
if not (TEXTURES/'baked/mask_red.dds').exists():
    dds.write(TEXTURES/'baked/mask_red.dds',np.tile(np.array([255,0,0,0],'uint8'),(16,16,1)),linear=False)
ROAD_LAYERS={'txMask':'baked/mask_red.dds','txDetailR':'baked/d_asphalt.dds','txDetailG':'baked/d_asphalt.dds',
             'txDetailB':'baked/d_asphalt.dds','txDetailA':'baked/d_asphalt.dds','txDetailNM':'baked/d_asphalt_nm.dds'}
ROAD_PROPS={'ksAmbient':.33,'ksDiffuse':.20,'ksSpecularEXP':9.0,'multR':1/1.6,'multG':1/1.6,'multB':1/1.6,'multA':(1/1.6,1/1.6),'magicMult':2.0,
            'fresnelC':0.0,'fresnelEXP':5.0,'fresnelMaxLevel':.31,'tarmacSpecularMultiplier':.08,'detailNMMult':(WINDOW['width_m']/1.6,WINDOW['depth_m']/1.6)}
# fresnelMaxLevel .45 -> .31 on 2026-12-25: towards the afternoon sun the far road was 1.54 times as bright as the near road in the game, 1.25 times in the onboard video (st 980), and hid the white lines
for name_ in ['ASPHALT','ASPHALT_ROUGH']: material(name_,(80,80,81),'baked/road.dds',0.10,'ksMultilayer_fresnel_nm',ROAD_PROPS,ROAD_LAYERS)
GROUND_LAYERS={'txDetailR':'baked/d_grass.dds','txDetailG':'baked/d_weed.dds','txDetailB':'baked/d_soil.dds','txDetailA':'baked/d_gravel.dds'}
GROUND_PROPS={'ksAmbient':.34,'ksDiffuse':.18,'ksSpecularEXP':6.0,'multR':1/2.4,'multG':1/3.2,'multB':1/3.2,'multA':(1/2.4,1/2.4),'magicMult':2.0}
material('GRASS_NEAR',(112,114,66),'baked/ground_near.dds',0.01,'ksMultilayer',{**GROUND_PROPS,'ksAmbient':.31,'ksDiffuse':.16},{'txMask':'baked/ground_near_mask.dds',**GROUND_LAYERS})
material('GRASS_SHORT',(112,114,66),'baked/ground_near.dds',0.01,'ksMultilayer',{**GROUND_PROPS,'ksAmbient':.31,'ksDiffuse':.16},{'txMask':'baked/ground_near_mask.dds',**GROUND_LAYERS})      # same ground, short 3D grass (lighting.py, configuration D)
material('GRASS_EARS',(112,114,66),'baked/ground_near.dds',0.01,'ksMultilayer',{**GROUND_PROPS,'ksAmbient':.31,'ksDiffuse':.16},{'txMask':'baked/ground_near_mask.dds',**GROUND_LAYERS})      # same ground under the cogon grass in ear: own name, so that CSP can grow ears there (lighting.py, configuration C)
material('GSI_TERRAIN',(110,108,75),'baked/ground_far.dds',0.01,'ksMultilayer',GROUND_PROPS,{'txMask':'baked/ground_far_mask.dds',**GROUND_LAYERS})
PLANT_PROPS={'ksAmbient':.36,'ksDiffuse':.20,'ksSpecularEXP':10.0,'ksAlphaRef':.30}
material('TREES',(51,60,26),'baked/trees.dds',0.0,'ksTree',PLANT_PROPS); material('TREES_FAR',(66,74,56),'baked/trees_far.dds',0.0,'ksTree',{**PLANT_PROPS,'ksAmbient':.38,'ksDiffuse':.24})
material('PLANTS',(77,78,39),'baked/plants.dds',0.0,'ksTree',{**PLANT_PROPS,'ksAmbient':.31,'ksDiffuse':.17})
material('GRASS_CARD',(88,88,46),'baked/grass_cards.dds',0.0,'ksTree',{**PLANT_PROPS,'ksAmbient':.29,'ksDiffuse':.18})
material('FOREST_STRIP',(51,60,30),'baked/forest_strip.dds',0.0,'ksTree',{**PLANT_PROPS,'ksAmbient':.44,'ksDiffuse':.18})
material('FOREST_BAND',(51,60,30),'baked/forest_band.dds',0.0,'ksTree',{**PLANT_PROPS,'ksAmbient':.46,'ksDiffuse':.24})
roadside.textures(TEXTURES,material)
final_area.textures(TEXTURES,material)
object_textures.make(TEXTURES,material)
props.textures(TEXTURES,material)
import surroundings
surroundings.textures(TEXTURES,material)
road_cracks.textures(TEXTURES,material)
material('FOREST_FAR',(58,72,42),'baked/canopy.dds',0.0,props={'ksAmbient':.43,'ksDiffuse':.20})
banner=Image.new('RGB',(1024,128),(217,217,207)); draw=ImageDraw.Draw(banner)
font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',68)
draw.text((512,64),'BRIDGESTONE',font=font,fill=(36,36,38),anchor='mm')
banner.save(TEXTURES/'gantry.png'); material('GANTRY',(217,217,207),'gantry.png')

def vertex_normals(p,t):
    vectors=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    normals=np.zeros_like(p)
    for i in range(3): np.add.at(normals,t[:,i],vectors)
    lengths=np.linalg.norm(normals,axis=1)
    normals/=np.maximum(lengths,1e-12)[:,None]
    normals[lengths<1e-12]=[0,1,0]
    return normals

WINDOW_MATERIALS={'ASPHALT','ASPHALT_ROUGH','GRASS_NEAR','GRASS_EARS','GRASS_SHORT'}

def add_mesh(name,p,t,mat,uv=None,ground=False,cast_shadows=True,normals=None,lod_out=10000.0):
    p=np.asarray(p,dtype=float); t=np.asarray(t,dtype=np.int32)
    if not len(t): return
    if ground:
        cross=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        flip=cross[:,1]<0; t[flip]=t[flip][:,[0,2,1]]
    cross=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    area=np.linalg.norm(cross,axis=1)/2
    if np.any(area<1e-10):
        t=t[area>=1e-10]
    normals=vertex_normals(p,t) if normals is None else np.asarray(normals)
    if mat in ('ASPHALT','ASPHALT_ROUGH'):      # shading only (the tyres use the triangles): on steeper faces seen from behind the asphalt shader returns no number and the whole screen turns black (game test 2026-12-25)
        normals=np.array(normals,float); h_=np.hypot(normals[:,0],normals[:,2]); f_=np.minimum(1,.07/np.maximum(h_,1e-9)); normals[:,0]*=f_; normals[:,2]*=f_; normals[:,1]=np.sqrt(1-(h_*f_)**2)
    tile=object_textures.TILE.get(mat,4.0)
    if uv is None and mat in WINDOW_MATERIALS: uv=window_uv(p[:,[0,2]])
    elif uv is None and mat.startswith('TYRE_') and len(p)%len(TYRE_UV)==0: uv=np.tile(TYRE_UV,(len(p)//len(TYRE_UV),1))
    elif uv is None and ground: uv=np.column_stack((p[:,0]/tile,p[:,2]/tile))
    elif uv is None: uv=object_textures.box_uv(p,normals,tile)
    else: uv=np.asarray(uv)
    if len(p)<=64000 and len(t)<=16000:
        MESHES.append({'name':name,'vertices':p,'triangles':t,'normals':normals,
            'uv':uv,'material':mat,'cast_shadows':cast_shadows,'lod_out':lod_out})
    else:
        # Smaller batches also keep vanilla AC's AI surface-normal queries
        # working. The original large road mesh loaded for tyre contact but
        # crashed AISpline::calculateNormals; the split mesh passed in game.
        # Split by faces while preserving positions, UVs and vertex normals.
        for i,part in enumerate(np.array_split(t,int(math.ceil(len(t)/16000)))):
            unique,inverse=np.unique(part,return_inverse=True)
            MESHES.append({'name':f'{name}_{i:02}','vertices':p[unique],
                'triangles':inverse.reshape(-1,3),'normals':normals[unique],
                'uv':uv[unique],'material':mat,'cast_shadows':cast_shadows,'lod_out':lod_out})

def despike(poly):
    """remove zero-width spikes left by polygon differences (edge out and back on itself); the outline is otherwise unchanged"""
    def ring(r):
        c=np.asarray(r.coords)[:-1]
        while len(c)>4:
            a=c-np.roll(c,1,axis=0);b=np.roll(c,-1,axis=0)-c
            turn=np.abs(np.degrees(np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(1))));bad=(turn>179)|(np.hypot(a[:,0],a[:,1])<1e-6)
            if not bad.any(): return c
            c=np.delete(c,int(np.where(bad)[0][0]),axis=0)
        return c
    return Polygon(ring(poly.exterior),[ring(r) for r in poly.interiors])

def triangulate(polygon,max_area,quality=True,lines=(),keep_edges=False,fine=()):
    verts=[]; segments=[]; holes=[]
    polygons=list(polygon.geoms) if hasattr(polygon,'geoms') else [polygon]
    for poly in polygons:
        if not isinstance(poly,Polygon) or poly.area<0.01: continue
        poly=despike(poly)
        for ring in [poly.exterior,*poly.interiors]:
            points=np.asarray(ring.coords)[:-1]
            if len(points)>8:                      # vertices closer than 1 cm only cause sub-mm slivers
                keep=[0]
                for i in range(1,len(points)):
                    if np.hypot(*(points[i]-points[keep[-1]]))>=.01: keep.append(i)
                if np.hypot(*(points[keep[-1]]-points[0]))<.01 and len(keep)>4: keep.pop()
                points=points[keep]
            start=len(verts); verts.extend(points.tolist())
            segments.extend([[start+i,start+(i+1)%len(points)] for i in range(len(points))])
        for ring in poly.interiors:
            hp=Polygon(ring).representative_point(); holes.append([hp.x,hp.y])
    for line in lines:
        points=np.asarray(line.coords)
        if len(points)<2: continue
        start=len(verts); verts.extend(points.tolist())
        segments.extend([[start+i,start+i+1] for i in range(len(points)-1)])
    regions=[]                                     # zones with smaller triangles inside the same mesh: (polygon, largest triangle)
    for zone,small in fine:
        zone=zone.intersection(polygon.buffer(-.05))
        for q in getattr(zone,'geoms',[zone]):
            if q.geom_type!='Polygon' or q.area<.3: continue
            points=np.asarray(q.simplify(.004).exterior.coords)[:-1]; start=len(verts); verts.extend(points.tolist()); segments.extend([[start+i,start+(i+1)%len(points)] for i in range(len(points))]); hp=q.representative_point(); regions.append([hp.x,hp.y,0,small])
    data={'vertices':np.asarray(verts),'segments':np.asarray(segments,dtype=np.int32)}
    if regions: data['regions']=np.asarray(regions)
    if holes: data['holes']=np.asarray(holes)
    # A finite Steiner budget avoids runaway quality refinement of sub-mm
    # slivers where independently buffered pit boundaries meet.
    budget=max(5000,int(polygon.area/max_area*2)+sum(int(q.area/a_*2) for q,a_ in fine))
    try: result=triangle.triangulate(data,f'p{"q20" if quality else ""}{"YY" if keep_edges else ""}a{max_area}{"a" if regions else ""}S{budget}Q')
    except RuntimeError:                           # near-touching pit edges: no quality refinement there, same outline
        print('  no quality refinement for area',round(polygon.area,1),flush=True)
        result=triangle.triangulate(data,f'pa{max_area}S{budget}Q')
    return result['vertices'],result['triangles']

def surface(name,poly,mat,area=0.35,road=True,uv_photo=False,lines=(),keep_edges=False,fine=()):
    if poly.is_empty: return
    print('Triangulating',name,'area',round(poly.area,1),flush=True)
    parts=[q for q in getattr(poly,'geoms',[poly]) if isinstance(q,Polygon) and q.area>=0.01]
    if len(parts)>1 and not len(lines):      # disjoint parts one by one: a leak in one ring cannot flood the others (2026-12-24)
        blocks=[];count=0
        for q in parts:
            for attempt in range(3):
                a,b=triangulate(q,area,quality=road,keep_edges=keep_edges,fine=[z for z in fine if z[0].intersects(q)])
                got=float(abs(np.cross(a[b[:,1]]-a[b[:,0]],a[b[:,2]]-a[b[:,0]])).sum()/2)
                if abs(got-q.area)<max(.02,q.area*.002): break
                print('  retry part',np.round(q.bounds,1),'area',round(q.area,2),'got',round(got,2),flush=True)
                r=[.004,.012,.03][attempt]; q=q.buffer(-r,join_style='mitre').buffer(r,join_style='mitre').simplify(.002); q=max(getattr(q,'geoms',[q]),key=lambda e:e.area)
            blocks.append((a,b+count));count+=len(a)
        xy=np.vstack([a for a,b in blocks]);t=np.vstack([b for a,b in blocks])
    else: xy,t=triangulate(poly,area,quality=road,lines=lines,keep_edges=keep_edges,fine=fine)
    print('Triangulated',name,'vertices',len(xy),'triangles',len(t),flush=True)
    heights=ELEV.road_height(xy) if road else ELEV.ground_height(xy)
    p=np.column_stack((xy[:,0],heights,xy[:,1]))
    uv=g.to_pixels(xy)/np.array([1792,1792]) if uv_photo else None
    add_mesh(name,p,t,mat,uv,True,False)
    VALIDATION.append({'surface':name,'vertices':len(p),'triangles':len(t),
        'polygon_area_m2':poly.area,'triangulated_area_m2':float(abs(np.cross(xy[t[:,1]]-xy[t[:,0]],xy[t[:,2]]-xy[t[:,0]])).sum()/2)})

PIT_PATH,PIT_TANGENT,PIT_STATION,PIT_LENGTH=g.smooth_path(g.to_world(g.TRACE.get('pitlane_route',g.TRACE['pitlane_centerline'])),.5)
PITS,PADDOCK=(shapely.segmentize(q,.7) for q in (g.PITS,g.PADDOCK))      # same corner points on both sides of the common border
lanes=[]                                           # finer asphalt in front of the S kerbs, where the road rises to the measured humps (2026-12-25)
for c_ in [c_ for c_ in g.TRACE['kerbs'] if c_['height_m']<.01]:
    pt_,_t,nn_,_s,_l=kerb_geometry.sample(g,c_); lanes.append((shapely.segmentize(Polygon(np.vstack((pt_-nn_*2.2,(pt_-nn_*.02)[::-1]))).buffer(0),.4),.055))
surface('1ROAD_MAIN',g.ROAD_MAIN if not g.APRON_AREA.is_empty else g.PAVEMENT,'ASPHALT',0.28,fine=lanes)
if not g.APRON_AREA.is_empty:
    strips=shapely.union_all([p for _a,p in g.STEP_STRIPS]) if g.STEP_STRIPS else Polygon()
    painted=[c_ for c_ in g.TRACE['kerbs'] if c_['height_m']<.01]; beds=[]
    for c_ in painted:                             # finer asphalt below paint that lies directly on a measured hump
        pt_,_t,nn_,_s,_l=kerb_geometry.sample(g,c_); beds.append((shapely.segmentize(Polygon(np.vstack((pt_-nn_*.3,(pt_+nn_*(c_['width_m']+.3))[::-1]))).buffer(0),.3),.03))
    surface('1ROAD_APRON',g.APRON_AREA.difference(strips),'ASPHALT_ROUGH',0.14,fine=beds)
    for n_,(a_,p_) in enumerate(g.STEP_STRIPS):      # asphalt beyond a measured step (2026-12-25): the face of the step (12 cm wide) keeps its own edge in the mesh
        p_=p_.intersection(g.APRON_AREA); p_=max(getattr(p_,'geoms',[p_]),key=lambda q:q.area); foot=LineString(a_.lines()[1]).intersection(p_.buffer(-.03)); foot=[q for q in getattr(foot,'geoms',[foot]) if q.geom_type=='LineString' and q.length>.3]
        surface(f'1ROAD_STEP{n_}',p_,'ASPHALT_ROUGH',.05,lines=foot)
surface('1PITLANE',PITS,'ASPHALT',0.5)
surface('1PADOCK_OUT',PADDOCK,'ASPHALT',1.0)
ALL_PAVED=g.ALL_PAVED
extent=Polygon(g.to_world([[0,0],[1792,0],[1792,1792],[0,1792]]))
near=g.OUTER.buffer(12,quad_segs=8).union(PITS.buffer(12,quad_segs=8)).union(PADDOCK.buffer(12,quad_segs=8)).difference(ALL_PAVED)
far=extent.difference(near.union(ALL_PAVED))
mid_zone=ALL_PAVED.buffer(48,quad_segs=6).simplify(.5)
near=near.buffer(-0.01,join_style='mitre').buffer(0.01,join_style='mitre')   # drop mm needles between pit and outer edges
if near.geom_type=='MultiPolygon':   # apron seams leave sub-0.01 m2 grass slivers
    near=MultiPolygon([q for q in near.geoms if q.area>=0.01])
# Verge strip as its own mesh: its outer ring gives the grass drop at the asphalt edge a 0.18 m step
# instead of a ramp to the next interior vertex (2026-12-09).
def clean_parts(poly,min_area=0.01):
    poly=poly.buffer(-0.005,join_style='mitre').buffer(0.005,join_style='mitre')
    parts=[q for q in getattr(poly,'geoms',[poly]) if isinstance(q,Polygon) and q.area>=min_area]
    return MultiPolygon(parts) if parts else Polygon()
band=shapely.segmentize(ALL_PAVED.buffer(g.VERGE_WIDTH_M,quad_segs=4).simplify(0.01),.5)       # short pieces: the strip follows the ground along the edge
heaps=shapely.union_all([shapely.segmentize(l.buffer(r['reach_m']+.15),.45) for r,l in g.RIDGES if 'add_m' in r]) if g.RIDGES else Polygon()
if ELEV.relief is not None and ELEV.relief.areas:      # finer ground beside the measured places (2026-12-25)
    heaps=heaps.union(shapely.segmentize(shapely.union_all([Polygon(np.vstack((a_.offset_line(a_.t[0]),a_.offset_line(a_.t[-1])[::-1]))).buffer(0) for a_ in ELEV.relief.areas]),.4))
heaps=clean_parts(heaps.intersection(near).difference(band.buffer(.05)))
ears=clean_parts(shapely.segmentize(shapely.union_all([land_cover.PLUME_L.buffer(-.35),land_cover.PLUME_R.buffer(-.35)]),.6).intersection(near).difference(band.buffer(.05)).difference(heaps.buffer(.3)))      # cogon grass in ear (2026-12-26)
short=clean_parts(shapely.segmentize(land_cover.SHORT,.6).intersection(near).difference(band.buffer(.05)).difference(heaps.buffer(.3)))      # inside the final corner (2026-12-26)
surface('1GRASS_NEAR',clean_parts(near.difference(band).difference(heaps).difference(ears).difference(short)),'GRASS_NEAR',1.5,False)
surface('1GRASS_SHORT',short,'GRASS_SHORT',.6,False,keep_edges=True)
surface('1GRASS_EARS',ears,'GRASS_EARS',.6,False,keep_edges=True)
if not heaps.is_empty: surface('1GRASS_HEAP',heaps,'GRASS_NEAR',.16,False,keep_edges=True)
surface('1GRASS_VERGE',shapely.segmentize(clean_parts(near.intersection(band)),.5),'GRASS_NEAR',0.6,False)
def edged(poly): return shapely.segmentize(clean_parts(poly),2.0)
surface('1GRASS_MID',edged(far.intersection(mid_zone)),'GSI_TERRAIN',9,False,True,keep_edges=True)
surface('1GRASS_TERRAIN',edged(far.difference(mid_zone)),'GSI_TERRAIN',40,False,True)

def ribbon(points,width,offset=0):
    p,t,s,length=g.smooth_path(np.asarray(points),0.5)
    n=np.column_stack((t[:,1],-t[:,0]))
    xy=np.stack((p+n*(offset-width/2),p+n*(offset+width/2)),axis=1).reshape(-1,2)
    h=ELEV.road_height(xy)+0.006
    verts=np.column_stack((xy[:,0],h,xy[:,1]))
    tris=[]
    for i in range(len(p)-1): tris.extend([[i*2,i*2+1,i*2+2],[i*2+1,i*2+3,i*2+2]])
    return verts,np.asarray(tris,dtype=np.int32)

def line(points,width=0.15,name='PAINT',mat='WHITE_PAINT'):
    p,t=ribbon(g.to_world(points),width)
    add_mesh(name,p,t,mat,ground=True,cast_shadows=False)

# Boundary white paint; kerb strips cover the paint where physically present.
AUTO_PAINT=g.TRACE.get('auto_boundary_paint',True)   # False since 2026-12-24: every line has its own position in paint_lines
for i,island in enumerate(g.ISLANDS if AUTO_PAINT else []):
    pixels=g.to_pixels(np.asarray(island.exterior.coords))[::4].tolist()
    openings=[o for o in g.TRACE.get('island_paint_openings',[]) if o['island']==i]
    if not openings:
        line(pixels,0.14,f'PAINT_ISLAND_{i}'); continue
    # Unpainted island edges seen onboard (asphalt meets grass with no line).
    p,t=ribbon(g.to_world(pixels),0.14)
    mids=p.reshape(-1,2,3).mean(axis=1)[:,[0,2]]; centers=(mids[1:]+mids[:-1])/2
    keep=np.ones(len(centers),dtype=bool)
    for o in openings:
        scope=Polygon(g.to_world(o['scope'])); keep&=~contains_xy(scope,centers[:,0],centers[:,1])
    add_mesh(f'PAINT_ISLAND_{i}',p,t[np.repeat(keep,2)],'WHITE_PAINT',ground=True,cast_shadows=False)
outline=g.to_world(g.TRACE['pavement_outer']+[g.TRACE['pavement_outer'][0]])
p,t=ribbon(outline,.12)
midpoints=p.reshape(-1,2,3).mean(axis=1)[:,[0,2]]
segment_centers=(midpoints[1:]+midpoints[:-1])/2
keep=np.ones(len(segment_centers),dtype=bool)
for opening in g.TRACE.get('outer_paint_openings',[]):
    center=g.to_world([opening['center']])[0]
    remove=np.linalg.norm(segment_centers-center,axis=1)<=opening['radius_m']
    if 'scope' in opening:
        scope=Polygon(g.to_world(opening['scope']))
        remove &= contains_xy(scope,segment_centers[:,0],segment_centers[:,1])
    keep &= ~remove
if AUTO_PAINT: add_mesh('PAINT_OUTER',p,t[np.repeat(keep,2)],'WHITE_PAINT',ground=True,cast_shadows=False)
paint_support=PavedTriangles(MESHES)
for marking in g.TRACE.get('paint_lines',[]):
    p,t=ribbon(g.to_world(marking['points']),marking['width_m'],marking.get('offset_m',0))
    try:
        p,t=paint_support.drape(p,t,marking.get('lift_m',.004))
    except ValueError as error:
        raise ValueError(f"{marking['name']}: {error}") from error
    add_mesh('PAINT_'+marking['name'],p,t,marking['material'],ground=True,cast_shadows=False)

# Physical curbs. Width/height are explicitly editable visual estimates.
CURB_METRICS=[]
import kerb_paint
KERB_SAMPLES=[kerb_geometry.sample(g,curb) for curb in g.TRACE['kerbs']]
KERB_UV=kerb_paint.paint(g.TRACE['kerbs'],[q[4] for q in KERB_SAMPLES],TEXTURES/'baked/kerbs.dds',TEXTURES/'baked/preview_kerbs.png')
material('KERB_PAINT',(100,102,104),'baked/kerbs.dds',0.045,props={'ksAmbient':.33,'ksDiffuse':.20})
for curb_index,curb in enumerate(g.TRACE['kerbs']):
    points,tangent,normal,s,length=KERB_SAMPLES[curb_index]
    offsets=np.array(curb['profile_offsets_fraction'])*curb['width_m']
    profile=np.array(curb['profile'])*curb['height_m']; fine_=np.concatenate([np.linspace(a_,b_,max(1,math.ceil((b_-a_)/.13)),endpoint=False) for a_,b_ in zip(offsets[:-1],offsets[1:])]+[offsets[-1:]]); profile=np.interp(fine_,offsets,profile); offsets=fine_; cross_count=len(profile)      # points every 13 cm: the paint follows the measured shape of the asphalt
    fade=np.minimum(1,np.minimum(s,length-s)/curb.get('end_ramp_m',1.2)); ratio=kerb_geometry.widths(curb,s)/curb['width_m']; fade=fade*np.clip(ratio/.7,0,1); offs=offsets[None,:]*ratio[:,None]      # tapered ends
    xy=points[:,None,:]+normal[:,None,:]*offs[:,:,None]
    heights=ELEV.road_height(xy.reshape(-1,2)).reshape(len(points),cross_count)+profile[None,:]*fade[:,None]
    vertices=np.stack((xy[:,:,0],heights,xy[:,:,1]),axis=-1).reshape(-1,3)
    uv=KERB_UV[curb_index](np.broadcast_to(s[:,None],(len(points),cross_count)),offs-offs[:,:1]).reshape(-1,2)
    j,k=np.meshgrid(np.arange(len(points)-1),np.arange(cross_count-1),indexing='ij'); a=(j*cross_count+k).ravel(); tris=np.concatenate((np.stack((a,a+1,a+cross_count),1),np.stack((a+1,a+cross_count+1,a+cross_count),1)))
    add_mesh('1KERB_'+curb['name'],vertices,tris,'KERB_PAINT',uv=uv,ground=True)
    if curb.get('white_teeth_length_m'):
        # These are paint on the paved inside apron, not extra physical steps.
        for q in np.arange(1.2,length-1.2,curb['white_teeth_step_m']):
            j=int(np.argmin(abs(s-q)))
            a=points[j]+normal[j]*(curb['width_m']*.62)
            b=a+normal[j]*curb['white_teeth_length_m']+tangent[j]*.35
            if curb.get('white_teeth_taper'):
                side=tangent[j]*curb['white_teeth_width_m']/2
                tip=side*curb['white_teeth_taper']
                xy=np.asarray([a-side,a+side,b+tip,b-tip])
                p=np.column_stack((xy[:,0],ELEV.road_height(xy)+.007,xy[:,1]));t=np.asarray([[0,1,2],[0,2,3]])
            else:p,t=ribbon([a,b],curb['white_teeth_width_m'])
            add_mesh('PAINT_FINAL_APRON_'+str(j),p,t,curb.get('white_teeth_material','WHITE_PAINT'),ground=True,cast_shadows=False)
    CURB_METRICS.append({'name':curb['name'],'length_m':length,'height_m':curb['height_m'],
                        'width_m':curb['width_m'],'status':'visual estimate, not surveyed'})

def box_mesh(center,size,yaw=0):
    center=np.asarray(center,dtype=float); size=np.asarray(size)
    p=np.array([[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1],[-1,1,-1],[1,1,-1],[1,1,1],[-1,1,1]],float)*size/2
    a=math.radians(yaw); R=np.array([[math.cos(a),0,-math.sin(a)],[0,1,0],[math.sin(a),0,math.cos(a)]])
    p=p@R.T+center
    t=np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]])
    n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    outward=p[t].mean(axis=1)-center
    flip=np.sum(n*outward,axis=1)<0; t[flip]=t[flip][:,[0,2,1]]
    # Flat shading uses per-face vertices, appropriate for buildings and rails.
    return p[t].reshape(-1,3),np.arange(t.size).reshape(-1,3)

def merge_parts(parts):
    vertices=[]; tris=[]; count=0
    for p,t in parts:
        vertices.append(p); tris.append(t+count); count+=len(p)
    return np.concatenate(vertices),np.concatenate(tris)

def add_box(name,center,size,mat,yaw=0):
    p,t=box_mesh(center,size,yaw); add_mesh(name,p,t,mat)

def barrier_positions(pixels,step=0.7):
    p,t,s,length=g.smooth_path(g.to_world(pixels),step)
    for i,point in enumerate(p):
        if g.PAVEMENT.covers(Point(point)):
            # Place protection on the grass side, never blocking the main road.
            island=min(g.ISLANDS,key=lambda island:island.distance(Point(point)))
            q=np.array(nearest_points(island,Point(point))[0].coords[0])
            interior=np.array(island.representative_point().coords[0])
            direction=interior-q; direction/=max(np.linalg.norm(direction),1e-9)
            p[i]=q+direction*1.1
    return p

TYRE_SIDES=12
TYRE_UV=np.array([[i*3/TYRE_SIDES,v] for v in (.01,.06,.44,.49,.79,.84,.93,.99) for i in range(TYRE_SIDES+1)])

def tyre_mesh(point,height,outer=0.33,inner=0.19):
    # Horizontal tyre ring with bevelled shoulders, closed cross section; one extra column for the texture seam.
    rings=[(outer-0.025,0),(outer,0.035),(outer,height-0.035),(outer-0.025,height),
           (inner+0.02,height),(inner,height-0.03),(inner,0.03),(inner+0.02,0)]
    p=[]; tris=[]; w=TYRE_SIDES+1
    for r,y in rings:
        for i in range(w):
            a=(i%TYRE_SIDES)*math.tau/TYRE_SIDES; p.append([point[0]+r*math.cos(a),point[1]+y,point[2]+r*math.sin(a)])
    for j in range(len(rings)):
        for i in range(TYRE_SIDES):
            a=j*w+i; b=a+1; c=((j+1)%len(rings))*w+i; d=c+1
            tris.extend([[a,b,c],[b,d,c]])
    return np.asarray(p),np.asarray(tris)

for i,group in enumerate(g.TRACE['tyre_groups']):
    positions=g.smooth_path(g.to_world(group['points']),.72)[0]
    if any(g.PAVEMENT.intersection(Point(p).buffer(.33)).area>.005 for p in positions):
        raise ValueError('Tyre row on main pavement: '+group['name'])
    for stripe in [0,1]:
        parts=[]
        rough=np.random.default_rng(700+i); wave=np.sin(np.arange(len(positions))*.55+i)+np.sin(np.arange(len(positions))*.21+2*i)      # old stacks: uneven height, a few knocked over or missing
        for j,xy in enumerate(positions):
            u=rough.random(6); white=bool(group['white_every'] and j%group['white_every']==0) or u[0]<.035
            if int(white)!=stripe or (u[1]<.05 and 0<j<len(positions)-1): continue
            h=ELEV.ground_height(xy)[0]-.03; tiers=max(1,group['tiers']+(-1 if wave[j]<-.75 or u[2]<.14 else 0)+(1 if wave[j]>1.35 else 0)); shift=np.zeros(2)
            for tier in range(tiers):
                q,tq=tyre_mesh([0,0,0],0.22,outer=.31+.035*rough.random()); a,b=np.radians(rough.normal(0,3.5 if tier==tiers-1 else 1.5,2)); q=np.asarray(q,float); q[:,1]+=q[:,0]*math.tan(a)+q[:,2]*math.tan(b); shift=shift+rough.normal(0,.03,2); parts.append((q+[xy[0]+shift[0],h+tier*0.215,xy[1]+shift[1]],tq))
        if parts:
            p,t=merge_parts(parts); add_mesh(f'1WALL_TYRES_{i}_{stripe}',p,t,'TYRE_DARK' if stripe==0 else 'TYRE_WHITE')

for i,rail in enumerate(g.TRACE['guardrails']):
    points,tangent,s,length=g.smooth_path(g.to_world(rail),2.0)
    parts=[]
    for j in range(len(points)-1):
        p0,p1=points[j],points[j+1]; mid=(p0+p1)/2
        h=ELEV.ground_height(mid)[0]; dist=np.linalg.norm(p1-p0)
        yaw=math.degrees(math.atan2(p1[1]-p0[1],p1[0]-p0[0]))
        for y in [0.46,0.70]: parts.append(box_mesh([mid[0],h+y,mid[1]],[dist+0.03,0.24,0.09],yaw))
        if j%2==0: parts.append(box_mesh([p0[0],h+0.40,p0[1]],[0.12,0.80,0.12]))
    p,t=merge_parts(parts); add_mesh(f'1WALL_GUARDRAIL_{i}',p,t,'STEEL')

for building in g.TRACE['buildings']:
    xy=g.to_world([building['center']])[0]; h=ELEV.road_height(xy)[0]
    sx,sz,sy=building['size_m']; yaw=building['heading_deg']; name=building['name']
    if 'canopy' in name:
        add_box('1WALL_'+name+'_ROOF',[xy[0],h+sy,xy[1]],[sx,0.15,sz],'ROOF',yaw)
        a=math.radians(yaw); rotation=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
        for u in np.linspace(-sx/2+0.3,sx/2-0.3,7):
            for v in [-sz/2+0.3,sz/2-0.3]:
                p=xy+rotation@np.array([u,v])
                add_box('1WALL_'+name+f'_POST_{u:.2f}_{v:.2f}',[p[0],h+sy/2,p[1]],[0.13,sy,0.13],'STEEL')
    else:
        add_box('1WALL_'+name,[xy[0],h+sy/2,xy[1]],[sx,sy,sz],'WALL_CREAM',yaw)
        add_box(name+'_ROOF',[xy[0],h+sy+0.14,xy[1]],[sx+0.4,0.28,sz+0.4],'ROOF',yaw)
        for k in range(max(2,int(sx//1.8))):
            a=math.radians(yaw);rot=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
            wxy=xy+rot@np.array([-sx/2+.7+k*1.8,-sz/2-.015])
            add_box(name+f'_WINDOW_{k}',[wxy[0],h+sy-1.1,wxy[1]],[1.0,1.1,0.02],'WINDOW',yaw)

# The observed bridge is on the diagonal final exit, before the main-straight
# timing stripe. The camera below still uses the original timing location.
sf=g.CENTER[0]; sfh=ELEV.road_height(sf)[0]
# the gate itself is built in pit_area.py (2026-12-24)
ROADSIDE_METRICS=roadside.build(g,ELEV,add_mesh,box_mesh,merge_parts,material,TEXTURES)
FINAL_AREA_METRICS=final_area.build(g,ELEV,add_mesh,box_mesh,merge_parts,tyre_mesh)
PADDOCK_BAYS=[ribbon(q_,.12) for q_ in surroundings.paddock_lines(g)]; add_mesh('PAINT_PADDOCK',*merge_parts(PADDOCK_BAYS),'WHITE_PAINT',ground=True,cast_shadows=False); print('parking lines',len(PADDOCK_BAYS),flush=True)
SURROUNDINGS=surroundings.build(g,ELEV,add_mesh,box_mesh,merge_parts); print('Surroundings',SURROUNDINGS,flush=True)
PROP_SHRUBS=props.build(g,ELEV,add_mesh,box_mesh,merge_parts,tyre_mesh)      # objects placed by triangulation, 2026 frames

# (2026-12-09) The 50/100/150 m braking boards were removed: the real track has none (onboard 5/17 st 70-160).

SCENERY_METRICS={'backdrop':scenery.backdrop(g,ELEV,add_mesh),
                 'structures':scenery.structures(g,ELEV,add_mesh,box_mesh,merge_parts)}
# Plants keep clear of every object built so far.
solid=[m for m in MESHES if not m['name'].startswith(('1ROAD','1PITLANE','1PADOCK','1GRASS','1KERB','PAINT','BACKDROP'))]
edges=np.concatenate([np.round(m['vertices'][m['triangles']][:,:,[0,2]]*4)/4 for m in solid]); edges=np.unique(edges.reshape(len(edges),-1),axis=0).reshape(-1,3,2)
KEEP_CLEAR=shapely.union_all(shapely.buffer(shapely.linestrings(edges),.15,quad_segs=1),grid_size=.01)
dem_grid,to_grid=scenery.dem5a(g)
SCENERY_METRICS['vegetation']=vegetation.build(g,ELEV,vegetation.Terrain(g,ELEV,dem_grid,to_grid),add_mesh,final_area.shrubs(g),KEEP_CLEAR,PROP_SHRUBS)
print('Scenery',SCENERY_METRICS,flush=True)

def marker(name,position,direction=None):
    m=np.eye(4)
    if direction is not None:
        direction=np.asarray(direction,dtype=float); direction/=np.linalg.norm(direction)
        tx,tz=direction
        m[0,:3]=[tz,0,-tx]; m[1,:3]=[0,1,0]; m[2,:3]=[tx,0,tz]
    m[3,:3]=position
    MARKERS.append({'name':name,'matrix':m.tolist()})

for i in range(12):
    station=(-6.0*i-4)%g.LENGTH; j=int(np.argmin(abs(g.STATIONS-station)))
    xy=g.CENTER[j]+g.LEFT[j]*(2.5 if i%2==0 else -2.5)
    marker(f'AC_START_{i}',[xy[0],ELEV.road_height(xy)[0]+0.12,xy[1]],g.TANGENT[j])
    # Pit boxes occupy a straight part of the separate pit lane, facing its exit.
    # Parking positions stay in the established paved pit strip; the open
    # entry-to-exit guidance passes beside them. Face westbound toward exit.
    if g.TRACE.get('final_area'):
        garage=g.TRACE['final_area']['rear_canopy'];a=math.radians(garage['yaw_deg'])
        across=np.array([math.cos(a),math.sin(a)]);direction=np.array([-across[1],across[0]])
        xy=g.to_world([garage['center']])[0]+across*((i-5.5)*(garage['width_m']-.7)/12)
    else:
        ps=65+i*5.6;j=int(np.argmin(abs(g.PIT_STATION-ps)))
        direction=-g.PIT_TANGENT[j];side=np.array([direction[1],-direction[0]])
        xy=g.PIT_PATH[j]+side*1.5
    if g.PAVEMENT.covers(Point(xy)):
        raise ValueError('Pit box overlaps the main circuit')
    marker(f'AC_PIT_{i}',[xy[0],ELEV.road_height(xy)[0]+0.12,xy[1]],direction)
for i,pixel in enumerate(g.TRACE['timing_pixels']):
    target=g.to_world([pixel])[0]; j=int(np.argmin(np.linalg.norm(g.CENTER-target,axis=1)))
    xy=g.CENTER[j]
    for side,direction in [('L',g.LEFT[j]),('R',-g.LEFT[j])]:
        w=g.ray_width(xy,direction)
        edge=xy+direction*(min(w,18)+1)
        marker(f'AC_TIME_{i}_{side}',[edge[0],ELEV.road_height(edge)[0]+0.5,edge[1]])
# Hotlap start sits 15 m before the control line (gate), not station 0.
_t0=g.to_world([g.TRACE['timing_pixels'][0]])[0]; _h=int(np.argmin(np.linalg.norm(g.CENTER-_t0,axis=1)))-30
marker('AC_HOTLAP_START_0',[g.CENTER[_h,0],ELEV.road_height(g.CENTER[_h])[0]+0.12,g.CENTER[_h,1]],g.TANGENT[_h])

# Visible finish stripe only; sector triggers do not imply painted stripes.
for i,pixel in enumerate([g.TRACE.get('finish_stripe_pixel',g.TRACE['timing_pixels'][0])]):
    target=g.to_world([pixel])[0]; j=int(np.argmin(np.linalg.norm(g.CENTER-target,axis=1)))
    w1=min(g.WIDTH_LEFT[j],18); w2=min(g.WIDTH_RIGHT[j],18)
    ends=np.array([g.CENTER[j]+g.LEFT[j]*w1,g.CENTER[j]-g.LEFT[j]*w2])
    p,t=ribbon(ends,0.18); add_mesh('PAINT_TIMING_'+str(i),p,t,'WHITE_PAINT',ground=True,cast_shadows=False)

# Worn starting boxes are visible on the main straight. Keep them visual only.
for i in range(14 if g.TRACE.get('grid_boxes',True) else 0):
    station=(8+i*6)%g.LENGTH;j=int(np.argmin(abs(g.STATIONS-station)))
    q=g.CENTER[j]+g.LEFT[j]*(2.6 if i%2==0 else -2.6)
    across=g.LEFT[j];forward=g.TANGENT[j]
    for a,b in [(q-across*.9,q+across*.9),(q-across*.9,q-across*.9-forward*1.3),(q+across*.9,q+across*.9-forward*1.3)]:
        p,t=ribbon([a,b],.08);add_mesh('PAINT_GRID_'+str(i)+'_'+str(len(MESHES)),p,t,'LINE_WORN',ground=True,cast_shadows=False)

def write_ini(name,text): (TRACK/'data'/name).write_text(text,encoding='utf-8')
definitions=[('ROAD',0.98,1,0,0),('KERB',0.92,1,0,0.08),('GRASS',0.58,0,0,0.08),
             ('PITLANE',0.97,1,1,0),('PADOCK_OUT',0.96,1,1,0)]      # never list WALL here: with an entry the walls count as ground to drive on, cars went through them or were thrown metres high (found 2026-12-31, tools/crash; no other track lists it)
sections=[]
for i,(key,friction,valid,pit,vibration) in enumerate(definitions):
    sections.append(f'[SURFACE_{i}]\nKEY={key}\nFRICTION={friction}\nDAMPING=0\nWAV=\nWAV_PITCH=0\nFF_EFFECT=NULL\nDIRT_ADDITIVE={1 if key=="GRASS" else 0}\nIS_VALID_TRACK={valid}\nBLACK_FLAG_TIME={5 if key=="GRASS" else 0}\nSIN_HEIGHT=0\nSIN_LENGTH=0\nIS_PITLANE={pit}\nVIBRATION_GAIN={vibration}\nVIBRATION_LENGTH=0.5\n')
write_ini('surfaces.ini','\n'.join(sections))
# pitch 25 = sun 65 deg high at its highest, as over Honjo in May (used by the game WITHOUT CSP; measured in the game 2026-12-26). Heading must stay 0: CSP adds it to the true compass direction it works out from the geotags.
write_ini('lighting.ini','[LIGHTING]\nSUN_PITCH_ANGLE=25\nSUN_HEADING_ANGLE=0\n')
write_ini('crew.ini','[HEADER]\nSIDE=1\n')
write_ini('groove.ini','[HEADER]\nGROOVES_NUMBER=0\n')
write_ini('audio_sources.ini','')
write_ini('sections.ini',replay_cameras.sections(g))
write_ini('cameras.ini',replay_cameras.cameras(g,ELEV))      # ten trackside cameras (2026-12-26)
(TRACK/'models.ini').write_text('[MODEL_0]\nFILE=honjo_rebuilt.kn5\nPOSITION=0,0,0\nROTATION=0,0,0\n',encoding='ascii')
lighting.write_csp_config(TRACK/'extension/ext_config.ini', MATERIALS)

def maps():
    """map.png for the map apps and the small picture of the course for the menus, both drawn like those of the tracks that come with the game: a thin white line, nothing else (2026-12-27; before: the whole paved area, much too small in the menu)"""
    from PIL import ImageFilter
    c=np.asarray(g.CENTER,float); c=c[:-1] if np.allclose(c[0],c[-1]) else c
    def line(size,at,wide,k=8):
        im=Image.new('L',(size[0]*k,size[1]*k),0); d=ImageDraw.Draw(im); q=(at*k).tolist(); r=wide*k/2
        d.line([tuple(a) for a in q+q[:2]],fill=255,width=round(wide*k))
        for x,y in q: d.ellipse((x-r,y-r,x+r,y+r),fill=255)
        return im.resize(size,Image.Resampling.BOX)
    minx,minz,maxx,maxz=g.OUTER.bounds; width=maxx-minx+40; height=maxz-minz+40; size=(int(math.ceil(width)),int(math.ceil(height)))
    m=line(size,c-(minx-20,minz-20),7.); im=Image.new('RGBA',size,(255,255,255,0)); im.putalpha(m); im.save(TRACK/'map.png')
    write_ini('map.ini',f'[PARAMETERS]\nWIDTH={width:.6f}\nHEIGHT={height:.6f}\nMARGIN=20\nSCALE_FACTOR=1\nMAX_SIZE=1600\nX_OFFSET={20-minx:.6f}\nZ_OFFSET={20-minz:.6f}\nDRAWING_SIZE=10\n')
    lo,hi=c.min(0),c.max(0); size=(365,192); s=min((size[0]-44)/(hi-lo)[0],(size[1]-34)/(hi-lo)[1])
    m=line(size,(c-(lo+hi)/2)*s+np.array(size)/2,5.); shade=Image.new('L',size,0); shade.paste(m,(1,2)); shade=shade.filter(ImageFilter.GaussianBlur(1.6)).point(lambda v:v*.55)
    im=Image.new('RGBA',size,(0,0,0,0)); im.putalpha(shade); top=Image.new('RGBA',size,(255,255,255,0)); top.putalpha(m); im.alpha_composite(top); im.save(TRACK/'ui/outline.png')
maps()

ui={'name':'Honjo Circuit (Rebuilt)',      # names and units written like those of the other tracks (2026-12-27)
    'description':'本庄サーキット（埼玉県本庄市）の非公式コース。路面の高さは国土地理院の標高データと車載動画から、線と縁石の位置は空撮から測りました。グリップは推定です。 Unofficial Honjo Circuit (Saitama, Japan), made from GSI tiles (processed) and measurements. Grip is estimated.',
    'tags':['circuit','Japan','minicircuit'],'geotags':[str(g.LAT),str(g.LON)],'country':'Japan',
    'city':'Honjo, Saitama','length':f'{g.LENGTH:.0f} m','width':'12-15 m',
    'pitboxes':'12','run':'clockwise','year':2026,'author':'bittermelon90','version':lighting.VERSION}
(TRACK/'ui/ui_track.json').write_text(json.dumps(ui,ensure_ascii=False,indent=2),encoding='utf-8')

# small white painted humps behind the front of the kerbs of hairpin 1 (2026-12-24). Visual only: their height is an estimate, the wheels run on the smooth kerb.
_q=np.linspace(-1,1,7); _a,_b=(v.ravel() for v in np.meshgrid(_q,_q,indexing='ij')); _k=np.array([i*7+j for i in range(6) for j in range(6)]); _tri=np.concatenate((np.stack((_k,_k+1,_k+7),1),np.stack((_k+1,_k+8,_k+7),1))); _P=[]
for x_,z_,yaw_,L_,W_,H_ in g.TRACE.get('kerb_humps',[]):
    u_,v_=_a*L_/2,_b*W_/2; P_=np.column_stack((x_+u_*math.cos(yaw_)-v_*math.sin(yaw_),z_+u_*math.sin(yaw_)+v_*math.cos(yaw_)))
    i_=min(range(len(KERB_SAMPLES)),key=lambda i:np.hypot(*(KERB_SAMPLES[i][0]-[x_,z_]).T).min()+9*('kamaboko' in g.TRACE['kerbs'][i]['name'])); pt_,_,n_,s_,len_=KERB_SAMPLES[i_]; c_=g.TRACE['kerbs'][i_]
    j_=np.argmin(((P_[:,None]-pt_[None])**2).sum(2),1); lat_=((P_-pt_[j_])*n_[j_]).sum(1); base_=np.interp(lat_,np.array(c_['profile_offsets_fraction'])*c_['width_m'],np.array(c_['profile'])*c_['height_m'])*np.minimum(1,np.minimum(s_[j_],len_-s_[j_])/c_.get('end_ramp_m',1.2))
    _P.append(np.column_stack((P_[:,0],ELEV.road_height(P_)+base_-.004+H_*np.clip((1-_a**4)*(1-_b**4),0,1)**.7,P_[:,1])))
if _P: add_mesh('KERB_HUMPS',np.concatenate(_P),np.concatenate([_tri+49*i for i in range(len(_P))]),'WHITE_PAINT',ground=True,cast_shadows=False)
# raised concrete ribs behind the kerbs of the final corner, hairpin 1 and corner 3 (2026-12-25): round section, the wheels feel them
_R=[[[],[],0],[[],[],0]]
for r_ in g.TRACE.get('kerb_ribs',[]):
    A_,B_=np.array(r_['p'],float); L_=float(np.hypot(*(B_-A_))); d_=(B_-A_)/L_; n_=np.array([-d_[1],d_[0]]); s_=np.unique(np.r_[0,.03,.07,.12,np.arange(.2,max(.21,L_-.15),.09),L_-.12,L_-.07,L_-.03,L_,r_['dark']*L_]).clip(0,L_); b_=np.sin(np.linspace(-1,1,9)*math.pi/2); S_,V_=np.meshgrid(s_,b_,indexing='ij'); q_=A_+d_*S_.reshape(-1,1)+n_*(V_*r_['w']/2).reshape(-1,1)
    e_=np.sqrt(np.clip(1-(1-np.clip(np.minimum(S_,L_-S_)/.12,0,1))**2,0,1)); h_=r_['h']*np.clip(1-V_**2,0,1)**.75*e_; base_=np.maximum(ELEV.road_height(q_),ELEV.ground_height(q_)); v_=np.column_stack((q_[:,0],base_-.0015+h_.ravel(),q_[:,1])); m_=len(b_); k_=np.array([i*m_+j for i in range(len(s_)-1) for j in range(m_-1)]); mid_=(s_[k_//m_]+s_[k_//m_+1])/2; t_=np.stack((np.stack((k_,k_+1,k_+m_),1),np.stack((k_+1,k_+m_+1,k_+m_),1)),1)
    for w_,sel_ in ((0,mid_>=r_['dark']*L_),(1,mid_<r_['dark']*L_)):
        if sel_.any(): _R[w_][0].append(v_); _R[w_][1].append(t_[sel_].reshape(-1,3)+_R[w_][2]); _R[w_][2]+=len(v_)
for (v_,t_,_),n_,m_ in zip(_R,('1KERB_RIBS','1KERB_RIBS_DARK'),('WHITE_PAINT','LINE_FAINT')):
    if v_: v_,t_=np.concatenate(v_),np.concatenate(t_); u_=np.unique(t_); i_=np.zeros(len(v_),int); i_[u_]=np.arange(len(u_)); add_mesh(n_,v_[u_],i_[t_],m_,ground=True,cast_shadows=False)
print('crumbs',road_cracks.crumbs(g,ELEV,add_mesh),flush=True)
print('colliders',colliders.build(g,ELEV,MESHES),flush=True)      # invisible bands round heaps of low things (2026-12-31)
print('Writing KN5...',flush=True)
print('cracks',road_cracks.build(g,ELEV,add_mesh),flush=True)      # last in the file: strips blended over the road are drawn after it
kn5.write(TRACK/'honjo_rebuilt.kn5',MESHES,MARKERS,MATERIALS,TEXTURES)
scene={'materials':MATERIALS,'markers':MARKERS,'meshes':[],
       'coordinate_system':'Assetto Corsa: X east, Y up, Z south; metres',
       'datum_m':ELEV.datum,'source_origin':[g.LAT,g.LON]}
for i,mesh in enumerate(MESHES):
    file=f'mesh_{i:03}.npz'; np.savez_compressed(SCENE/file,vertices=mesh['vertices'],triangles=mesh['triangles'],normals=mesh['normals'],uv=mesh['uv'])
    scene['meshes'].append({'name':mesh['name'],'material':mesh['material'],'file':file,'cast_shadows':mesh['cast_shadows'],'lod_out':mesh['lod_out'],'render':mesh.get('render',True)})
(SCENE/'scene.json').write_text(json.dumps(scene,indent=2),encoding='utf-8')

# Interchange source with explicit metres; existing Honjo assets are absent.
with (g.SOURCE/'honjo_rebuilt.obj').open('w',encoding='utf-8') as obj:
    obj.write('# Original Honjo rebuild; metres; X east Y up Z south\nmtllib honjo_rebuilt.mtl\n')
    offset=1
    for mesh in MESHES:
        if mesh['name'].startswith(('VEG_','1WALL_BAND')): continue          # plant cards stay in the kn5 and scene/ only
        obj.write('o '+mesh['name']+'\nusemtl '+mesh['material']+'\n')
        for v in mesh['vertices']: obj.write('v '+' '.join(f'{x:.6f}' for x in v)+'\n')
        for v in mesh['uv']: obj.write('vt '+f'{v[0]:.6f} {1-v[1]:.6f}'+'\n')
        for v in mesh['normals']: obj.write('vn '+' '.join(f'{x:.6f}' for x in v)+'\n')
        for tri in mesh['triangles']: obj.write('f '+' '.join(f'{i+offset}/{i+offset}/{i+offset}' for i in tri)+'\n')
        offset+=len(mesh['vertices'])
with (g.SOURCE/'honjo_rebuilt.mtl').open('w',encoding='utf-8') as mtl:
    for m in MATERIALS: mtl.write(f'newmtl {m["name"]}\nKd 1 1 1\nmap_Kd textures/{m["texture"]}\n\n')

with (g.SOURCE/'centerline.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f); w.writerow(['station_m','east_m','height_m','south_m','paved_ray_left_m','paved_ray_right_m'])
    for i,xy in enumerate(g.CENTER): w.writerow([g.STATIONS[i],xy[0],ELEV.road_height(xy)[0],xy[1],g.WIDTH_LEFT[i],g.WIDTH_RIGHT[i]])

validation={'kn5_bytes':(TRACK/'honjo_rebuilt.kn5').stat().st_size,'mesh_count':len(MESHES),
    'vertices':sum(len(m['vertices']) for m in MESHES),'triangles':sum(len(m['triangles']) for m in MESHES),
    'max_vertices_per_mesh':max(len(m['vertices']) for m in MESHES),'markers':MARKERS,
    'surfaces':VALIDATION,'kerbs':CURB_METRICS,'roadside':ROADSIDE_METRICS,'final_area':FINAL_AREA_METRICS,
    'max_triangles_per_mesh':max(len(m['triangles']) for m in MESHES),
    'scope':'Generated geometry and file structure. Runtime results are in game_validation.json.',
    'road_mesh_max_triangle_area_m2':0.32,'road_surface_mesh_and_visual_mesh':'same geometry',
    'scale_from':'Inverse Web Mercator + WGS84 azimuthal equidistant, no length scaling',
    'source_assets':'Original meshes/textures; GSI orthophoto on terrain with attribution'}
for v in VALIDATION:
    if abs(v['triangulated_area_m2']-v['polygon_area_m2'])>max(0.03,v['polygon_area_m2']*1e-6):
        raise ValueError('Surface triangulation area mismatch '+str(v))
(g.VERIFY/'build_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in validation.items() if k not in ['markers','kerbs','surfaces']},indent=2),flush=True)
print('DONE',str(TRACK),flush=True)
