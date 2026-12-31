"""Spatial QA of the exported mesh, not a game physics or surveyed-fit test."""
from pathlib import Path
import json, re, configparser, hashlib
import numpy as np
import shapely
from shapely.geometry import Point, LineString, Polygon
from scipy.spatial import cKDTree
import geometry as g

ROOT=g.ROOT; TRACK=ROOT/'content/tracks/honjo_rebuilt'
scene=json.loads((g.SOURCE/'scene/scene.json').read_text(encoding='utf-8'))
elev=g.Elevation(); loaded=[]; failures=[]
for spec in scene['meshes']:
    a=np.load(g.SOURCE/'scene'/spec['file'])
    p,t,n=a['vertices'],a['triangles'],a['normals']
    if not np.isfinite(p).all() or not np.isfinite(n).all(): failures.append(spec['name']+': nonfinite')
    if t.max()>=len(p) or t.min()<0 or len(p)>65535: failures.append(spec['name']+': index range')
    vectors=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    if np.any(np.linalg.norm(vectors,axis=1)<1e-10): failures.append(spec['name']+': zero area')
    if not np.allclose(np.linalg.norm(n,axis=1),1,atol=1e-5): failures.append(spec['name']+': normals')
    loaded.append((spec,p,t))

road=[(p,t) for spec,p,t in loaded if spec['name'].startswith('1ROAD')]
faces=np.concatenate([p[t] for p,t in road]); xz=faces[:,:,[0,2]]
tri_polys=shapely.polygons(xz); tree=shapely.STRtree(tri_polys)
max_face_area=float(shapely.area(tri_polys).max())

def raycast_height(xy):
    """Vertical intersections with the exported road triangles via barycentrics."""
    xy=np.atleast_2d(xy); pairs=tree.query(shapely.points(xy),predicate='intersects')
    result=np.full(len(xy),np.nan)
    if not pairs.size: return result
    qi,fi=pairs; v=xz[fi]; point=xy[qi]
    a,b,c=v[:,0],v[:,1],v[:,2]
    d0=b-a; d1=c-a; q=point-a
    det=d0[:,0]*d1[:,1]-d0[:,1]*d1[:,0]
    u=(q[:,0]*d1[:,1]-q[:,1]*d1[:,0])/det
    w=(d0[:,0]*q[:,1]-d0[:,1]*q[:,0])/det
    y=faces[fi,0,1]*(1-u-w)+faces[fi,1,1]*u+faces[fi,2,1]*w
    result[qi]=y
    return result

offsets=np.array([-4.,-2.,0.,2.,4.])
samples=(g.CENTER[:,None,:]+g.LEFT[:,None,:]*offsets[None,:,None]).reshape(-1,2)
inside=shapely.contains_xy(g.PAVEMENT,samples[:,0],samples[:,1])
heights=raycast_height(samples[inside]); missing=int(np.isnan(heights).sum())
error=heights-elev.road_height(samples[inside]); max_error=float(np.nanmax(abs(error)))
if missing: failures.append(f'{missing} road-ray misses inside intended pavement')
if max_face_area>0.32001: failures.append('Road triangles exceed density specification')
if max_error>0.015: failures.append('Road interpolation error exceeds 15 mm against the fitted DEM field')

footprints=[]
for m in scene['markers']:
    matrix=np.asarray(m['matrix']); name=m['name']
    if not np.allclose(matrix[:3,:3]@matrix[:3,:3].T,np.eye(3),atol=1e-6) or np.linalg.det(matrix[:3,:3])<0.99:
        failures.append(name+': invalid rotation')
    if not re.match(r'AC_(START|PIT)_\d+$',name) and name!='AC_HOTLAP_START_0': continue
    xy=matrix[3,[0,2]]; tangent=matrix[2,[0,2]]; right=matrix[0,[0,2]]
    corners=np.array([xy+tangent*a+right*b for a,b in [(-2.25,-.95),(-2.25,.95),(2.25,.95),(2.25,-.95)]])
    footprint=Polygon(corners); poly=g.PITS.union(g.PADDOCK) if name.startswith('AC_PIT') else g.PAVEMENT
    on_pavement=poly.buffer(0.005).covers(footprint)
    clearance=float(matrix[3,1]-elev.road_height(xy)[0])
    if not on_pavement: failures.append(name+': car footprint off driving pavement')
    if not 0.05<clearance<0.3: failures.append(name+': spawn height')
    footprints.append({'name':name,'car_4_5_by_1_9_m_on_pavement':bool(on_pavement),'spawn_height_m':clearance})

names=[m['name'] for m in scene['markers']]
required=[f'AC_{key}_{i}' for key in ['START','PIT'] for i in range(12)]+['AC_HOTLAP_START_0']
required += [f'AC_TIME_{i}_{side}' for i in range(3) for side in ['L','R']]
if any(name not in names for name in required): failures.append('Missing mandatory named markers')

def component_footprints(p,t):
    # Triangle-centroid filtering misses the bottom of tall walls. Weld only
    # coincident coordinates, then project each connected solid separately;
    # projecting an entire tyre row as one hull would fill its curved infield.
    unique,inverse=np.unique(np.round(p,6),axis=0,return_inverse=True)
    triangles=inverse[t];parent=np.arange(len(unique))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b,c in triangles:
        ra,rb,rc=find(a),find(b),find(c)
        parent[rb]=ra;parent[rc]=ra
    roots=np.asarray([find(i) for i in range(len(unique))]);order=np.argsort(roots)
    groups=np.split(order,np.flatnonzero(np.diff(roots[order]))+1)
    rel_y=unique[:,1]-elev.road_height(unique[:,[0,2]])
    result=[]
    for indices in groups:
        if rel_y[indices].min()>=2.0 or rel_y[indices].max()<=.05:continue
        result.append(shapely.MultiPoint(unique[indices][:,[0,2]]).convex_hull)
    return result

path=LineString(np.vstack([g.CENTER,g.CENTER[:1]])); obstacles=[];collision_parts=[]
pit_route=g.smooth_path(g.to_world(g.TRACE.get('pitlane_route',g.TRACE['pitlane_centerline'])),.5)[0]
pit_path=LineString(pit_route)
if not np.all(shapely.covers(g.ALL_PAVED,shapely.points(pit_route))):failures.append('Pit route has unpaved points')
for spec,p,t in loaded:
    if not spec['name'].startswith('1WALL'): continue
    relevant=[LineString(q) for q in p[t][:,:2,:][:,:,[0,2]] if np.ptp(q,axis=0).max()>1e-6] if '_BAND' in spec['name'] else component_footprints(p,t)      # bands: upright faces, seen from above a line
    if not relevant:continue
    collision_parts.extend((spec['name'],part) for part in relevant)
    distance=np.asarray([path.distance(part) for part in relevant])
    min_d=float(distance.min());check={'mesh':spec['name'],'minimum_part_footprint_to_path_m':min_d,'solid_parts':len(relevant)}
    if spec['name'].startswith('1WALL'):
        pit_distance=np.asarray([pit_path.distance(part) for part in relevant])
        check['minimum_part_footprint_to_pit_path_m']=float(pit_distance.min())
        if pit_distance.min()<1.2: failures.append(spec['name']+': intersects nominal pit car corridor')
    obstacles.append(check)
    if min_d<1.15: failures.append(spec['name']+': intersects nominal car corridor')

for m in scene['markers']:
    if not re.match(r'AC_(START|PIT)_\d+$',m['name']) and m['name']!='AC_HOTLAP_START_0':continue
    matrix=np.asarray(m['matrix']);xy=matrix[3,[0,2]];tangent=matrix[2,[0,2]];right=matrix[0,[0,2]]
    footprint=Polygon([xy+tangent*a+right*b for a,b in [(-2.25,-.95),(-2.25,.95),(2.25,.95),(2.25,-.95)]])
    hits=sorted(set(name for name,part in collision_parts if footprint.intersects(part)))
    if hits:failures.append(m['name']+': car footprint overlaps '+', '.join(hits))
    next(f for f in footprints if f['name']==m['name'])['solid_collider_overlaps']=hits

# Check the front and rear overhang through the gate and the turn at the
# exit tower. A centreline clearance alone can miss a hit on a tight turn.
swept_route, headings, stations, _ = g.smooth_path(g.to_world(g.TRACE['pitlane_route']), .2)
lateral = np.column_stack((headings[:, 1], -headings[:, 0]))
corners = np.stack([swept_route + a * headings + b * lateral
                    for a, b in [(2.25,.95), (-2.25,.95), (-2.25,-.95), (2.25,-.95)]], axis=1)
car_shapes = shapely.polygons(corners)
obstacle_tree = shapely.STRtree([part for _, part in collision_parts])
pairs = obstacle_tree.query(car_shapes, predicate='intersects')
hits = sorted({collision_parts[i][0] for i in pairs[1]})
off_pavement = np.flatnonzero(~shapely.covers(g.ALL_PAVED.buffer(.005), car_shapes))
if hits: failures.append('Pit vehicle body intersects ' + ', '.join(hits))
if len(off_pavement): failures.append('Pit vehicle body crosses pavement boundary')
pit_sweep = {'checked_poses':len(swept_route),'car_length_m':4.5,'car_width_m':1.9,
             'maximum_spacing_m':.2,'collider_hits':hits,'off_pavement_poses':len(off_pavement),
             'off_pavement_pixel_range':g.to_pixels(swept_route[off_pavement[[0,-1]]]).tolist() if len(off_pavement) else [],
             'collision_pixel_range':g.to_pixels(swept_route[np.unique(pairs[0])[[0,-1]]]).tolist() if hits else []}

surfaces=configparser.ConfigParser(); surfaces.read(TRACK/'data/surfaces.ini')
keys=[surfaces[s]['KEY'] for s in surfaces.sections()]
if 'WALL' in keys: failures.append('surfaces.ini lists WALL: walls would count as ground (cars are thrown up)')
keys.append('WALL')      # known to the game itself
for spec,_,_ in loaded:
    if spec['name'].startswith('1') and not any(spec['name'][1:].startswith(k) for k in keys):
        failures.append(spec['name']+': no surface definition')
for key in ['ROAD','KERB']:
    s=next(s for s in surfaces.sections() if surfaces[s]['KEY']==key)
    if surfaces[s].getfloat('SIN_HEIGHT')!=0: failures.append('Invented sinusoidal bumps')

curbs=[]
for spec,p,t in loaded:
    if not spec['name'].startswith('1KERB'): continue
    used=np.unique(t); lift=p[used,1]-elev.road_height(p[used][:,[0,2]])
    curbs.append({'mesh':spec['name'],'max_height_above_fitted_road_m':float(lift.max()),'min_height_m':float(lift.min())})
    if lift.min() < -0.002 or lift.max()>0.12: failures.append(spec['name']+': curb height out of envelope')

report={'status':'PASS' if not failures else 'FAIL','failures':failures,
    'mesh_count':len(loaded),'road_vertical_samples':int(inside.sum()),'road_missed_rays':missing,
    'road_max_triangle_plan_area_m2':max_face_area,'road_max_interpolation_error_m':max_error,
    'car_footprint_m':[4.5,1.9],'spawn_checks':footprints,'curb_heights':curbs,'pit_vehicle_sweep':pit_sweep,
    'collider_distance_checks':obstacles,'kn5_sha256':hashlib.sha256((TRACK/'honjo_rebuilt.kn5').read_bytes()).hexdigest(),
    'collider_check_method':'Vehicle-height overlap of connected solid-part footprints; includes tall-wall bases and parked-car footprint checks.',
    'limits':['Spatial sampling is not exhaustive.','Compared with a smoothed DEM field, not a surveyed road.',
              'These geometry checks do not establish measured grip or real-circuit driving accuracy.'],
    'scope':'Offline geometry checks. Runtime results are in game_validation.json.'}
(g.VERIFY/'physics_geometry_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ['spawn_checks','curb_heights','collider_distance_checks']},indent=2),flush=True)
if failures: raise SystemExit(1)
