"""Georeferenced metres, closed centreline, and masked DEM asphalt surface.

Requires numpy, scipy, shapely, pyproj, Pillow and triangle. Run from any cwd.
"""
from pathlib import Path
import json, math, os, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import CRS, Transformer
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, Point, LineString
from shapely import contains_xy

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'reference'
SOURCE = ROOT / 'source'
VERIFY = ROOT / 'verification'
VERIFY.mkdir(exist_ok=True)
TRACE = json.loads((SOURCE/'layout_trace.json').read_text(encoding='utf-8'))
META = json.loads((REF/'georeference.json').read_text(encoding='utf-8'))
LAT, LON = META['center_lat'], META['center_lon']
CRS_LOCAL = CRS.from_proj4(f'+proj=aeqd +lat_0={LAT} +lon_0={LON} +datum=WGS84 +units=m')
FORWARD = Transformer.from_crs('EPSG:4326',CRS_LOCAL,always_xy=True)
INVERSE = Transformer.from_crs(CRS_LOCAL,'EPSG:4326',always_xy=True)

def pixels_to_lonlat(pixels):
    p = np.asarray(pixels,dtype=float)
    gx = p[...,0]+META['tile_x0']*256
    gy = p[...,1]+META['tile_y0']*256
    n = 256*2**META['zoom']
    return np.stack((gx/n*360-180,np.degrees(np.arctan(np.sinh(math.pi*(1-2*gy/n))))),axis=-1)

def to_world(pixels):
    ll = pixels_to_lonlat(pixels)
    e,n = FORWARD.transform(ll[...,0],ll[...,1])
    return np.stack((e,-n),axis=-1) # AC X east, Z south; Y is height

def to_pixels(world):
    p=np.asarray(world)
    lon,lat=INVERSE.transform(p[...,0],-p[...,1])
    n=256*2**META['zoom']
    return np.stack(((lon+180)/360*n-META['tile_x0']*256,
        (1-np.arcsinh(np.tan(np.radians(lat)))/math.pi)/2*n-META['tile_y0']*256),axis=-1)

def smooth_path(points, step=0.5, closed=False):
    points=np.asarray(points,dtype=float)
    if closed:
        extended=np.vstack((points[-2:],points,points[:2]))
        chord=np.r_[0,np.cumsum(np.linalg.norm(np.diff(extended,axis=0),axis=1))]
        start,end=chord[2],chord[-2]
    else:
        extended=points
        chord=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        start,end=0,chord[-1]
    # Shape-preserving interpolation prevents long straights from bowing into
    # neighbouring grass islands, a serious defect of a sparse cubic spline.
    fx=PchipInterpolator(chord,extended[:,0]); fy=PchipInterpolator(chord,extended[:,1])
    trial_u=np.linspace(start,end,12000)
    trial=np.column_stack((fx(trial_u),fy(trial_u)))
    ds=np.linalg.norm(np.diff(trial,axis=0),axis=1)
    distance=np.r_[0,np.cumsum(ds)]
    count=max(3,int(math.ceil(distance[-1]/step)))
    stations=np.linspace(0,distance[-1],count,endpoint=not closed)
    uf=np.interp(stations,distance,trial_u)
    p=np.column_stack((fx(uf),fy(uf)))
    tangent=np.column_stack((fx.derivative()(uf),fy.derivative()(uf)))
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    return p,tangent,stations,float(distance[-1])

def polygon_from_pixels(points):
    p=smooth_path(to_world(points),0.45,True)[0]
    poly=Polygon(p)
    if not poly.is_valid:
        raise ValueError('Invalid traced boundary: '+str(points[:3]))
    return poly

OUTER=polygon_from_pixels(TRACE['pavement_outer'])
ISLANDS=[polygon_from_pixels(p) for p in TRACE['infield_islands']]
PAVEMENT=OUTER
for island in ISLANDS:
    PAVEMENT=PAVEMENT.difference(island)
# Paved run-off beyond the painted edge (2026-12-08): 'island' aprons are asphalt inside an
# island behind its kerb/paint (HP1); 'outer' aprons are pavement outside the painted edge
# (HP3 outside). TRACK_LIMIT is the painted area; PAVEMENT is everything asphalt.
from shapely.ops import unary_union
import shapely
APRONS=[]
for _a in TRACE.get('aprons',[]):
    _p=polygon_from_pixels(_a['points'])
    # Snap to the pavement/island outline so the shared edge has identical vertices (no slivers).
    _ref=ISLANDS[_a['island']] if _a['kind']=='island' else PAVEMENT
    _p=shapely.snap(_p,_ref,0.12).buffer(0)
    _p=_p.intersection(ISLANDS[_a['island']]) if _a['kind']=='island' else _p.intersection(PAVEMENT)
    APRONS.append((_a,_p.buffer(0)))
# asphalt beyond a measured step (road_relief.json, 2026-12-25): own strip whose inner border is the edge of the step
STEP_STRIPS=[]
if not os.environ.get('HONJO_OLD_SURFACE'):
    import road_relief as _rr
    for _q in _rr.Relief().areas:
        _p=_q.step_polygon()
        if _p is None: continue
        _p=Polygon(_p).buffer(0).intersection(PAVEMENT)
        for _b,_o in APRONS:
            if _b['kind']=='outer' and not _b.get('limit_only'): _p=_p.difference(_o.buffer(.001))
        _p=max(getattr(_p,'geoms',[_p]),key=lambda q:q.area); APRONS.append((dict(name=_q.d['name'],kind='outer',step=True),_p)); STEP_STRIPS.append((_q,_p))
TRACK_LIMIT=PAVEMENT
for _a,_p in APRONS:
    if _a['kind']=='outer' and not _a.get('limit_only'): TRACK_LIMIT=TRACK_LIMIT.difference(_p)
if APRONS:   # 1 cm mitred opening removes zero-area needles where the apron meets the outer edge
    TRACK_LIMIT=TRACK_LIMIT.buffer(-0.01,join_style='mitre').buffer(0.01,join_style='mitre')
if TRACK_LIMIT.geom_type=='MultiPolygon':   # drop slivers left along the outer edge
    TRACK_LIMIT=max(TRACK_LIMIT.geoms,key=lambda q:q.area)
for _a,_p in APRONS:
    if _a['kind']=='island': PAVEMENT=PAVEMENT.union(_p)
PAVEMENT=PAVEMENT.buffer(0)
APRON_AREA=PAVEMENT.difference(TRACK_LIMIT).buffer(0) if APRONS else Polygon()
if APRON_AREA.geom_type=='MultiPolygon':    # slivers stay in the main road mesh
    APRON_AREA=unary_union([q for q in APRON_AREA.geoms if q.area>0.5])
ROAD_MAIN=TRACK_LIMIT                        # main asphalt mesh
for _a,_p in APRONS:                         # asphalt beyond the white line: same surface, but outside the racing line's limits (2026-12-24)
    if _a.get('limit_only'): TRACK_LIMIT=TRACK_LIMIT.difference(_p)
TRACK_LIMIT=TRACK_LIMIT.buffer(0) if TRACK_LIMIT.geom_type=='Polygon' else max((q for q in TRACK_LIMIT.geoms if q.geom_type=='Polygon'),key=lambda q:q.area)

def apron_offset(world):
    """Height change on aprons: falls away from the painted edge at drop_per_m, capped."""
    import shapely
    world=np.atleast_2d(np.asarray(world,float)); off=np.zeros(len(world))
    for a,p in APRONS:
        drop=a.get('drop_per_m',0)
        if not drop: continue
        inside=contains_xy(p.buffer(0.05),world[:,0],world[:,1])
        if inside.any():
            d=shapely.distance(ROAD_MAIN,shapely.points(world[inside]))
            off[inside]-=drop*np.minimum(d,a.get('drop_cap_m',3.0))
    return off

def apron_skirt(world,fade=2.5):
    """Ground beside an apron starts at the apron's own edge height and fades to the terrain (no step at the shared edge)."""
    import shapely
    world=np.atleast_2d(np.asarray(world,float)); off=np.zeros(len(world)); best=np.full(len(world),fade)
    sm=lambda x:(lambda c:c*c*(3-2*c))(np.clip(x,0,1))
    for a,p in APRONS:
        if not a.get('drop_per_m',0): continue
        pts=shapely.points(world); d=shapely.distance(p,pts); k=(d<best)&~contains_xy(PAVEMENT,world[:,0],world[:,1])
        if not k.any(): continue
        near=shapely.get_coordinates(shapely.get_point(shapely.shortest_line(p,pts[k]),0)); rise=-a['drop_per_m']*np.minimum(shapely.distance(ROAD_MAIN,shapely.points(near)),a.get('drop_cap_m',3.0))
        off[k]=rise*(1-sm(d[k]/fade)); best[k]=d[k]
    return off
CENTER,TANGENT,STATIONS,LENGTH=smooth_path(to_world(TRACE['centerline']),0.5,True)
LEFT=np.column_stack((TANGENT[:,1],-TANGENT[:,0]))
# For a westbound car, LEFT points south, as it should in X/Z coordinates.

def ray_width(p,d):
    hit=TRACK_LIMIT.boundary.intersection(LineString([p,p+d*400]))
    if hit.is_empty:
        return np.nan
    coords=[]
    def extract(g):
        if hasattr(g,'geoms'):
            for s in g.geoms: extract(s)
        elif hasattr(g,'coords'): coords.extend(list(g.coords))
    extract(hit)
    distances=[np.dot(np.asarray(q)-p,d) for q in coords]
    positive=[v for v in distances if v>0.01]
    return min(positive) if positive else np.nan

WIDTH_LEFT=np.asarray([ray_width(p,d) for p,d in zip(CENTER,LEFT)])
WIDTH_RIGHT=np.asarray([ray_width(p,-d) for p,d in zip(CENTER,LEFT)])

# Keep the pit lane and paddock in the elevation fit too. A fit masked only
# by the racing pavement would abruptly switch to the slope near pit exits.
PIT_PATH,PIT_TANGENT,PIT_STATION,PIT_LENGTH=smooth_path(to_world(TRACE['pitlane_centerline']),0.5)
PITS=LineString(PIT_PATH).buffer(TRACE['pitlane_width_m']/2,quad_segs=16).difference(PAVEMENT)
PADDOCK=Polygon(to_world(TRACE['paddock_polygon'])).union(PITS).difference(PAVEMENT.union(PITS))
ALL_PAVED=PAVEMENT.union(PITS).union(PADDOCK)
# Aerial/onboard-confirmed asphalt at the entry gate was missing between the
# traced circuit and the old pit strip. Keep the established road elevation
# fit, then add the connector to the physical pit paving classification.
ELEVATION_FIT_PAVED=ALL_PAVED
if 'elevation_fit_pitlane_centerline' in TRACE:
    fit_path = smooth_path(to_world(TRACE['elevation_fit_pitlane_centerline']), 0.5)[0]
    ELEVATION_FIT_PAVED = PAVEMENT.union(
        LineString(fit_path).buffer(TRACE['pitlane_width_m']/2, quad_segs=16)
    ).union(Polygon(to_world(TRACE['paddock_polygon'])))
for connector in TRACE.get('pit_connectors',[]):
    PITS=PITS.union(Polygon(to_world(connector))).difference(PAVEMENT)
PADDOCK=Polygon(to_world(TRACE['paddock_polygon'])).union(PITS).difference(PAVEMENT.union(PITS))
ALL_PAVED=PAVEMENT.union(PITS).union(PADDOCK)
# Raised ground beside the track (2026-12-09, e.g. the S-bend insides): height on top of the terrain.
# Under a kerb (d < start_m) it ramps 0 -> edge_height_m, then rises to height_m over rise_m; fades out at
# the mound's far boundary.
MOUNDS=[]
for _m in TRACE.get('mounds',[]):
    _mp=Polygon(to_world(_m['points'])).buffer(0)
    MOUNDS.append((_m,_mp,_mp.exterior.difference(ALL_PAVED.buffer(0.5))))

# Grass verge sits a few cm below the asphalt edge (2026-12-09, estimate; onboard shows a worn drop-off
# at the white line). Not under kerbs or mounds, whose meshes meet the grass at their own height.
VERGE_DROP_M=TRACE.get('verge_drop_m',0.03); VERGE_WIDTH_M=0.18
_kz=[]
for _k in TRACE.get('kerbs',[]):
    _o=_k.get('profile_offsets_fraction',[0,1]); _r=_k['width_m']*max(abs(min(_o)),abs(max(_o)),1.0)+0.35
    _kz.append(LineString(to_world(_k['points'])).buffer(_r))
VERGE_KEEP_LEVEL=unary_union(_kz+[_mp.buffer(0.35) for _m,_mp,_f in MOUNDS]) if (_kz or MOUNDS) else Polygon()

def verge_drop(world,dist):
    import shapely
    world=np.atleast_2d(np.asarray(world,float)); dist=np.asarray(dist,float)
    sm=lambda x:(lambda c:c*c*(3-2*c))(np.clip(x,0,1))
    drop=VERGE_DROP_M*sm(dist/VERGE_WIDTH_M)*np.clip((2.5-dist)/2.0,0,1)
    near=drop>0
    if near.any() and not VERGE_KEEP_LEVEL.is_empty:
        drop[near]*=sm(shapely.distance(VERGE_KEEP_LEVEL,shapely.points(world[near]))/0.8)
    return drop

def mound_offset(world):
    import shapely
    world=np.atleast_2d(np.asarray(world,float)); off=np.zeros(len(world))
    sm=lambda x:(lambda c:c*c*(3-2*c))(np.clip(x,0,1))
    for m,p,far in MOUNDS:
        inside=contains_xy(p.buffer(0.05),world[:,0],world[:,1])
        if not inside.any(): continue
        pts=shapely.points(world[inside]); dp=shapely.distance(ALL_PAVED,pts)
        st,eh,H,rise=m.get('start_m',0.0),m.get('edge_height_m',0.0),m['height_m'],m['rise_m']
        h=np.where(dp<st,eh*np.clip(dp/max(st,1e-6),0,1),eh+(H-eh)*sm((dp-st)/rise))
        if not far.is_empty: h*=sm(shapely.distance(far,pts)/1.5)
        off[inside]+=h
    return off

# Earth that the lidar model does not show (2026-12-24, heights read from the onboard frames of 2026): a bank up to a level along
# a line ('level_m': flat crest, slope down on the far side, on the track side never steeper than front_slope), or a long heap ('add_m').
RIDGES=[(_r,LineString(to_world(_r['points']))) for _r in TRACE.get('ridges',[])]
HEAP_END={'HP2_heap_south':.66}      # height of a heap at its last point, where it gets lower towards the end (frame st 456, 2026-12-26)

def ridge_height(world,h,road,dist):
    import shapely
    add=np.zeros(len(world))      # heaps running into each other: the higher one counts
    for r,line in RIDGES:
        dl=shapely.distance(line,shapely.points(world)); near=(dl<r['reach_m'])&(dist>0)
        if not near.any(): continue
        x,z=world[near].T; q=dl[near]
        if 'add_m' in r:
            bumps=1+.05*np.sin(1.3*x+.7*z)+.035*np.sin(-1.7*x+2.9*z+1)+.03*np.sin(5.1*x+4.3*z+2)
            top=r['add_m']+(HEAP_END.get(r['name'],r['add_m'])-r['add_m'])*np.clip(shapely.line_locate_point(line,shapely.points(world[near]))/line.length,0,1)
            add[near]=np.maximum(add[near],top*bumps*np.clip(1-(q/r['reach_m'])**2,0,1)**1.3)
        else:
            top=r['level_m']+.10*np.sin(.55*x+.31*z)+.07*np.sin(1.3*z-.9*x)-r['back_slope']*np.maximum(0,q-r['crest_m'])
            front=road[near]+r['front_slope']*np.maximum(0,dist[near]-r['start_m'])
            v=np.minimum(top,front); a=h[near]; k=.02+.33*np.clip(dist[near]/1.6,0,1); m=np.clip(.5+.5*(v-a)/k,0,1)      # rounding fades out at the asphalt: no step at the edge
            h[near]=a*(1-m)+v*m+k*m*(1-m)
    d=np.maximum(0,dist-.1)       # the foot of a heap rises gently from the asphalt edge (2026-12-24: was a 25 cm step at the S exit)
    return h+np.minimum(add,.18*d+.12*d*d)

class Elevation:
    """1 m DEM: local quadratic fit (kernel 5 m) on the asphalt cells for the pavement, 1.5 m Gaussian for the terrain,
    plus the heights measured from the onboard video where the lidar model cannot show them (road_relief.py).

    The asphalt mask prevents the neighbouring cut slope from becoming fictitious road bumps. The lidar heights come in
    steps of 10 cm here; the fit keeps slopes up to the edge of the asphalt (2026-12-25: the masked mean used before
    halved the cross slope of the road), its rest of 24 mm is less than the rounding of the data (29 mm). HONJO_OLD_SURFACE=1 gives the
    surface used until 2026-12-24 (needed by the camera solutions made with it).
    """
    DATUM=None
    def __init__(self):
        paths=list((REF/'gsi/dem1a_png').glob('*.png'))
        coords=[tuple(map(int,re.search(r'(\d+)_(\d+)_(\d+)',p.stem).groups())) for p in paths]
        self.zoom=coords[0][0]
        self.x0=min(x for z,x,y in coords)
        self.y0=min(y for z,x,y in coords)
        xmax=max(x for z,x,y in coords); ymax=max(y for z,x,y in coords)
        grid=np.full(((ymax-self.y0+1)*256,(xmax-self.x0+1)*256),np.nan,np.float32)
        for path,(z,x,y) in zip(paths,coords):
            a=np.asarray(Image.open(path),dtype=np.int32)
            values=a[:,:,0]*65536+a[:,:,1]*256+a[:,:,2]
            h=np.where(values<2**23,values,values-2**24).astype(np.float32)*0.01
            h[values==2**23]=np.nan
            grid[(y-self.y0)*256:(y-self.y0+1)*256,(x-self.x0)*256:(x-self.x0+1)*256]=h
        if np.isnan(grid).any():
            from scipy.ndimage import distance_transform_edt
            good=distance_transform_edt(np.isnan(grid),return_distances=False,return_indices=True)
            grid=grid[tuple(good)]
        self.raw=grid
        self.m_per_pixel=META['scale_m_per_pixel_at_center']*2**(META['zoom']-self.zoom)
        self.terrain=gaussian_filter(grid,1.5/self.m_per_pixel)
        mask_img=Image.new('L',(grid.shape[1],grid.shape[0]),0)
        d=ImageDraw.Draw(mask_img)
        def coords(ring):
            pp=self.world_to_grid(np.asarray(ring.coords))
            return [(float(a),float(b)) for a,b in pp]
        polygons=list(ELEVATION_FIT_PAVED.geoms) if hasattr(ELEVATION_FIT_PAVED,'geoms') else [ELEVATION_FIT_PAVED]
        for polygon in polygons:
            d.polygon(coords(polygon.exterior),fill=255)
            for ring in polygon.interiors:
                d.polygon(coords(ring),fill=0)
        mask=np.asarray(mask_img,dtype=float)/255
        sigma=4.0/self.m_per_pixel
        # Robust refit: DEM cells inside the paved outline that sit more than
        # 0.12 m off the fit (embankment toe at 840-890 m, kerb walls) are
        # dropped, otherwise they tilt the asphalt by up to 6 % crossfall.
        paved_mask=mask
        for _ in range(4):
            denom=gaussian_filter(mask,sigma)
            filtered=gaussian_filter(grid*mask,sigma)/np.maximum(denom,1e-8)
            mask=paved_mask*(np.abs(grid-filtered)<0.12)
        denom=gaussian_filter(mask,sigma)
        filtered=gaussian_filter(grid*mask,sigma)/np.maximum(denom,1e-8)
        # Smooth transition away from the fitted asphalt prevents a height
        # jump at a mask threshold on adjacent runoff surfaces.
        weight=np.clip((denom-0.005)/0.025,0,1)
        self.pavement=filtered*weight+self.terrain*(1-weight)
        self.datum=float(self.sample(CENTER[:1],road=True)[0])       # the zero level stays the one of the earlier versions
        self.relief=None
        if not os.environ.get('HONJO_OLD_SURFACE'):
            self.pavement=self.fitted_surface(grid,paved_mask)
            import road_relief; self.relief=road_relief.Relief(self)

    def fitted_surface(self,grid,mask,sigma_m=5.0,tol=.11):
        """road surface: weighted local quadratic through the asphalt cells (moments by Gaussian filters), cells off the surface dropped, 10 cm rounding of the data corrected once"""
        import hashlib
        from math import comb
        from scipy.spatial import cKDTree as Tree
        key=hashlib.sha1(np.asarray(mask>.5).tobytes()+np.nan_to_num(grid).tobytes()+repr(('quad1',sigma_m,tol)).encode()).hexdigest(); cache=ROOT/'source/road_surface_fit.npz'    # 1 minute of work: kept until the outline of the asphalt changes
        if cache.exists():
            try:
                with np.load(cache) as q:
                    if str(q['key'])==key: return q['surface'].astype(float)
            except Exception: pass
        ys,xs=np.nonzero(mask>.5); m=26; win=np.s_[max(0,ys.min()-m):ys.max()+m+1,max(0,xs.min()-m):xs.max()+m+1]
        z0=grid[win].astype(float); w0=(mask[win]>.5).astype(float); yy,xx=np.mgrid[0:z0.shape[0],0:z0.shape[1]].astype(float); s=sigma_m/self.m_per_pixel; mean=float(z0[w0>0].mean())
        X,Y=(xx-xx.mean())/s,(yy-yy.mean())/s; basis=[(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]; f=lambda a:gaussian_filter(a,s,truncate=3.2)
        def fit(z,w):
            P={(i,j):f(w*X**i*Y**j) for i in range(5) for j in range(5-i)}; Z={(i,j):f(w*(z-mean)*X**i*Y**j) for i in range(3) for j in range(3-i)}
            moment=lambda D,i,j:sum(comb(i,a)*comb(j,b)*(-X)**(i-a)*(-Y)**(j-b)*D[a,b] for a in range(i+1) for b in range(j+1))
            W=P[0,0]; k=np.flatnonzero((W>2e-4).ravel()); A=np.zeros((len(k),6,6)); B=np.zeros((len(k),6)); d=W.ravel()[k]
            for a,(i,j) in enumerate(basis):
                B[:,a]=moment(Z,i,j).ravel()[k]/d
                for c,(u,v) in enumerate(basis): A[:,a,c]=moment(P,i+u,j+v).ravel()[k]/d
            A[:,range(3,6),range(3,6)]+=.005; A[:,1,1]+=.003; A[:,2,2]+=.003; h=np.full(z.size,np.nan); h[k]=np.linalg.solve(A,B[...,None])[:,0,0]+mean; return h.reshape(z.shape),W
        def robust(z):
            w=w0.copy()
            for _ in range(5): h,_W=fit(z,w); w=w0*(np.abs(z-np.nan_to_num(h,nan=1e3))<tol)
            return fit(z,w)
        first,W=robust(z0); second,_W=robust(np.where(w0>0,np.round(first/.1-.5)*.1+.05,z0)); h=2*first-second; h=np.where(np.abs(h-first)<.03,h,first)
        # beyond the asphalt the value of the nearest road cell counts (no running away of the parabola), then over to the terrain
        near=gaussian_filter(w0,1.0)>.12; good=near&np.isfinite(h); yx=np.column_stack(np.nonzero(good)); D,i=Tree(yx).query(np.column_stack((yy.ravel(),xx.ravel()))); D=D.reshape(z0.shape)*self.m_per_pixel; h=np.where(good,h,h[good][i].reshape(z0.shape))
        out=self.terrain.astype(float).copy(); k=np.clip((9-D)/5,0,1); k=k*k*(3-2*k); out[win]=h*k+out[win]*(1-k)
        tmp=cache.with_name(f'road_surface_fit_{os.getpid()}.npz'); np.savez_compressed(tmp,key=key,surface=out.astype(np.float32))
        try: os.replace(tmp,cache)
        except OSError: tmp.unlink(missing_ok=True)
        return out.astype(np.float32).astype(float)      # the same values as from the stored file

    def world_to_grid(self,world):
        pp=to_pixels(world)
        factor=2**(META['zoom']-self.zoom)
        gx=(pp[:,0]+META['tile_x0']*256)/factor-self.x0*256
        gy=(pp[:,1]+META['tile_y0']*256)/factor-self.y0*256
        return np.column_stack((gx,gy))

    def sample(self,world,road=False,raw=False):
        pp=self.world_to_grid(np.atleast_2d(world))
        arr=self.raw if raw else self.pavement if road else self.terrain
        return map_coordinates(arr,[pp[:,1],pp[:,0]],order=1,mode='nearest')

    def road_height(self,world):
        h=self.sample(world,road=True)-self.datum+apron_offset(world)
        return h if self.relief is None else h+self.relief.road(np.atleast_2d(np.asarray(world,float)))

    def ground_height(self,world):
        world=np.atleast_2d(world)
        heights=self.sample(world)-self.datum
        # Blend within 3 m of the pavement so roadside surfaces share its edge.
        from shapely import distance,points
        dist=distance(ALL_PAVED,points(world))
        blend=np.clip(1-dist/3,0,1)
        road=self.sample(world,road=True)-self.datum
        if self.relief is not None: road=road+self.relief.extra(world)
        h=heights*(1-blend)+road*blend+apron_skirt(world)+mound_offset(world)-verge_drop(world,dist)
        if RIDGES: h=ridge_height(world,h,road,dist)
        edge=dist<.012      # on the edge itself the ground takes exactly the height of the asphalt mesh (2026-12-24: rounding decided there between two heights 30 cm apart)
        if self.relief is not None and self.relief.areas:      # measured heights of the ground beside the S kerbs and the corner 3 exit
            w,dh=self.relief.ground(world); h=h*(1-w)+(road+dh)*w
        if edge.any(): h[edge]=self.road_height(world[edge])
        return h

def draw_trace_preview():
    im=Image.open(REF/'gsi_orthophoto.png').convert('RGBA')
    overlay=Image.new('RGBA',im.size,(0,0,0,0)); d=ImageDraw.Draw(overlay)
    d.line([tuple(v) for v in to_pixels(np.asarray(OUTER.exterior.coords))],fill=(0,230,255,255),width=2)
    for island in ISLANDS:
        d.line([tuple(v) for v in to_pixels(np.asarray(island.exterior.coords))],fill=(0,230,255,255),width=2)
    d.line([tuple(v) for v in to_pixels(CENTER)],fill=(255,216,60,255),width=2)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
    for station in np.arange(0,LENGTH,100):
        idx=int(np.argmin(abs(STATIONS-station))); p=to_pixels(CENTER[idx:idx+1])[0]
        d.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill=(255,216,60,255))
        d.text(tuple(p+np.array([4,4])),str(int(station)),font=font,fill='white',stroke_width=2,stroke_fill='black')
    image=Image.alpha_composite(im,overlay).convert('RGB').crop((630,620,1460,960)).resize((2075,850))
    canvas=Image.new('RGB',(2075,950),(20,28,32)); canvas.paste(image,(0,72))
    d=ImageDraw.Draw(canvas); title=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',28)
    d.text((24,16),f'Honjo | GSI orthophoto trace | reference lap path {LENGTH:.1f} m',font=title,fill='white')
    d.text((24,922),'Cyan: pavement boundaries   Yellow: reference lap path / stations (m)   Source: GSI tiles, processed',font=font,fill=(205,217,220))
    canvas.save(VERIFY/'orthophoto_overlay.png')

if __name__=='__main__':
    draw_trace_preview()
    inside=contains_xy(PAVEMENT,CENTER[:,0],CENTER[:,1])
    elev=Elevation()
    h=elev.road_height(CENTER)
    raw=elev.sample(CENTER,raw=True)-elev.datum
    slope=(np.roll(h,-1)-np.roll(h,1))/(2*LENGTH/len(h))
    cross=(elev.road_height(CENTER+LEFT*3)-elev.road_height(CENTER-LEFT*3))/6
    stats={'length_m':LENGTH,'coordinate_frame':'AEQD, metres, WGS84 origin '+str([LAT,LON]),
        'raw_paved_ray_span_percentiles_m':np.percentile(WIDTH_LEFT+WIDTH_RIGHT,[0,5,25,50,75,95,100]).tolist(),
        'ray_span_note':'Includes paved intersections and shortcuts; not the nominal course width.',
        'outside_centerline_samples':int(np.sum(~inside)),
        'outside_centerline_pixels':to_pixels(CENTER[~inside])[::10].tolist(),
        'elevation_datum_m':elev.datum,'road_height_range_m':[float(h.min()),float(h.max())],
        'elevation_difference_m':float(np.ptp(h)), 'max_grade_percent':float(abs(slope).max()*100),
        'max_crossfall_percent':float(abs(cross).max()*100),
        'raw_centerline_dem_range_m':[float(raw.min()),float(raw.max())],
        'raw_to_smooth_rms_m':float(np.sqrt(np.mean((raw-h)**2))),
        'pavement_area_m2':PAVEMENT.area,
        'dem_method':'GSI DEM1A, masked Gaussian sigma 4 m on pavement; terrain sigma 1.5 m',
        'limits':TRACE['estimate_notes']}
    (VERIFY/'geometry_metrics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed(SOURCE/'centerline.npz',center=CENTER,tangent=TANGENT,left=LEFT,
        station=STATIONS,height=h,width_left=WIDTH_LEFT,width_right=WIDTH_RIGHT)
    print(json.dumps(stats,ensure_ascii=False,indent=2))
