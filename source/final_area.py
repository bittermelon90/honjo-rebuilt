"""Final-corner structures reconstructed from sequential 2026 views.

Plan anchors use the saved GSI aerial. Heights, facade details and construction
sections are visual estimates. Generated textures contain no onboard pixels.
"""
import math
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point


def textures(folder, material):
    rng=np.random.default_rng(261014)
    colors={'FINAL_BUILDING_BLUE':(58,82,108),'FINAL_BUILDING_GREY':(152,156,151),
            'FINAL_FRAME':(185,186,176),'FINAL_ROOF':(149,151,144),
            'FINAL_WINDOW':(47,55,62),'FINAL_RETAINING':(107,95,72),
            'FINAL_PAINT_WORN':(178,179,169)}
    yy,xx=np.mgrid[:256,:256]
    for name,color in colors.items():
        grain=rng.normal(0,2.0,(256,256))
        shade=np.zeros((256,256))
        if name in ['FINAL_BUILDING_BLUE','FINAL_BUILDING_GREY']:
            shade-=np.where(xx%26<2,6,0)
            shade+=gaussian_filter(rng.normal(0,1,(256,256)),5)*8
        elif name=='FINAL_RETAINING':
            shade-=np.where(yy%17<3,15,0)
            shade+=np.sin(yy/4)*4
        elif name=='FINAL_ROOF':shade-=np.where(xx%14<3,8,0)
        elif name=='FINAL_PAINT_WORN':
            spots=gaussian_filter(rng.normal(0,1,(256,256)),2)
            shade-=np.clip((spots-.02)*160,0,90)
        rgb=np.clip(np.asarray(color)[None,None,:]+shade[:,:,None]+grain[:,:,None],0,255).astype('uint8')
        filename=name.lower()+'.png';Image.fromarray(rgb).save(folder/filename)
        material(name,color,filename,specular=.025 if name!='FINAL_WINDOW' else .18)


def build(g,elev,add_mesh,box_mesh,merge_parts,tyre_mesh):
    data=g.TRACE.get('final_area')
    if not data:return []
    metrics=[]

    def structure(spec,name):
        xy=g.to_world([spec['center']])[0]
        h=float(elev.road_height(xy)[0]);yaw=spec.get('yaw_deg',0)
        a=math.radians(yaw);u=np.array([math.cos(a),math.sin(a)]);v=np.array([-u[1],u[0]])
        def point(x,y,z):
            q=xy+u*x+v*z
            return [q[0],h+y,q[1]]
        def block(label,x,y,z,sx,sy,sz,mat,collide=False):
            p,t=box_mesh(point(x,y,z),[sx,sy,sz],yaw)
            add_mesh(('1WALL_' if collide else '')+name+'_'+label,p,t,mat)
        def windows(prefix,width,front,level,height,count,center_u=0):
            for i in range(count):
                x=center_u-width/2+(i+.5)*width/count
                block(prefix+'_FRAME_'+str(i),x,level,front,width/count-.08,height+.13,.045,'FINAL_FRAME')
                block(prefix+'_GLASS_'+str(i),x,level,front+(.03 if front>0 else -.03),width/count-.19,height,.02,'FINAL_WINDOW')
        def railing(prefix,start,end,z,level,height=1.0):
            count=max(2,int(math.ceil((end-start)/1.9)))
            for i,x in enumerate(np.linspace(start,end,count+1)):
                block(prefix+'_POST_'+str(i),x,level+height/2,z,.06,height,.06,'FINAL_FRAME')
            for i,dy in enumerate([.16,.50,height]):
                block(prefix+'_BAR_'+str(i),(start+end)/2,level+dy,z,end-start,.042,.042,'FINAL_FRAME')
        def stairs(prefix,x,z,width,rise,run,steps=14):
            parts=[]
            for i in range(steps):
                q=point(x,(i+.5)*rise/steps,z+i*run/steps)
                parts.append(box_mesh(q,[width,.075,run/steps+.025],yaw))
            p,t=merge_parts(parts);add_mesh('1WALL_'+name+'_'+prefix,p,t,'STEEL')
            # Stringers and rail posts convey the observed open stair, without
            # adding a solid triangular wall through the pit walking area.
            for side in [-1,1]:
                for i in range(0,steps,3):
                    block(prefix+'_RAIL_'+str(side)+'_'+str(i),x+side*width*.48,i*rise/steps+.48,z+i*run/steps,.04,.96,.04,'FINAL_FRAME')
        return xy,h,u,v,point,block,windows,railing,stairs

    if 'blue_office' in data:                       # since 2026-12-24 the office stands in pit_area.py
        spec=data['blue_office'];xy,h,u,v,point,block,windows,railing,stairs=structure(spec,'BLUE_OFFICE')
        w,dep,high=spec['width_m'],spec['depth_m'],spec['height_m']
        block('BODY',0,high/2,0,w,high,dep,'FINAL_BUILDING_BLUE',True)
        block('ROOF',0,high+.08,0,w+.5,.16,dep+.5,'FINAL_FRAME')
        for y in [0.12,2.78,high-.2]:block('FRONT_TRIM_'+str(y),0,y,dep/2+.04,w,.14,.10,'FINAL_FRAME')
        windows('UPPER',w-.65,dep/2+.035,4.25,1.10,4)
        windows('LOWER',w-.9,dep/2+.035,1.60,.85,3)
        aw,ad,ah=spec['annex_width_m'],spec['annex_depth_m'],spec['annex_height_m'];au=spec.get('annex_u_m',-.65)
        block('ANNEX',au,ah/2,dep/2+ad/2,aw,ah,ad,'FINAL_BUILDING_BLUE',True)
        block('ANNEX_ROOF',au,ah+.08,dep/2+ad/2,aw+.4,.16,ad+.6,'FINAL_FRAME')
        windows('ANNEX',aw-.9,dep/2+ad+.035,1.6,.85,3,center_u=au)
        for i,x in enumerate(np.linspace(-w/2+.2,w/2-.2,4)):
            block('PIPE_'+str(i),x,high/2,dep/2+.12,.075,high,.075,'FINAL_FRAME')
        stairs('SIDE_STAIR',-w/2-.7,-dep/2+.2,.9,2.75,3.4)
        railing('UPPER_SIDE',-w/2-.8,-w/2+.5,-dep/2+.2,2.75)
        metrics.append({'name':'Blue office','anchor_pixel':spec['center'],'height_m':high,'observed':'Two floors, lower front annex, pale trims and side stair'})

    if 'pavilion' in data:                          # since 2026-12-24 the pit house stands in pit_area.py
        spec=data['pavilion'];xy,h,u,v,point,block,windows,railing,stairs=structure(spec,'PIT_PAVILION')
        w,dep,level=spec['width_m'],spec['depth_m'],spec['deck_height_m']
        block('DECK',0,level,0,w,.20,dep,'FINAL_ROOF')
        # Upper rooms are on the side of the paddock, with an open track-facing
        # balcony. This replaces the missing tall track-front silhouette.
        front=-dep/2
        for i,room in enumerate(spec['rooms']):
            rw,rd,cu=room['width_m'],room['depth_m'],room['center_u_m']
            cy=level+spec['room_height_m']/2+.11;rz=(dep-rd)/2
            block('ROOM_'+str(i),cu,cy,rz,rw,spec['room_height_m'],rd,'FINAL_BUILDING_GREY')
            block('ROOM_ROOF_'+str(i),cu,level+spec['room_height_m']+.25,rz,rw+.5,.16,rd+.45,'FINAL_ROOF')
            windows('ROOM_'+str(i),rw-.45,rz-rd/2-.03,level+1.4,1.12,max(3,int(rw/1.7)),center_u=cu)
        for i,x in enumerate(np.linspace(-w/2+.5,w/2-.5,9)):
            for j,z in enumerate([-dep/2+.35,dep/2-.35]):
                block('COLUMN_'+str(i)+'_'+str(j),x,level/2,z,.13,level,.13,'STEEL',True)
        railing('BALCONY',-w/2+.05,w/2-.05,front-.04,level+.12,1.0)
        stairs('ACCESS_STAIR',w/2+.75,dep/2+.25,1.0,level,4.1)
        metrics.append({'name':'Pit-front pavilion','anchor_pixel':spec['center'],'roof_length_m':w,'deck_height_m':level,
                        'room_top_m':level+spec['room_height_m'],'observed':'Two upper rooms, balcony and open pit bays below'})

    spec=data['rear_canopy'];xy,h,u,v,point,block,windows,railing,stairs=structure(spec,'REAR_CANOPY')
    w,dep,high=spec['width_m'],spec['depth_m'],spec['height_m']
    import pit_area                               # corrugated sheets with a pale edge, as the frames st 936-944 show them through the open deck of the pit house (2026-12-26)
    top,under=pit_area.corrugated(xy-u*w/2-v*(dep/2-.45),xy+u*w/2-v*(dep/2-.45),v*dep,h+high+.06,h+high+.06,-.14,.245,.026,(0,0))
    add_mesh('REAR_CANOPY_ROOF',top[0],top[1],'ROOF_GREY',top[2]);add_mesh('REAR_CANOPY_ROOF_UNDER',under[0],under[1],'ROOF_DARK',under[2])
    block('EAVE',0,high-.02,-dep/2+.10,w,.10,.06,'TRIM_WHITE');block('EAVE_BACK',0,high+.10,dep/2-.10,w,.10,.06,'TRIM_WHITE')
    for i,x in enumerate(np.linspace(-w/2+.35,w/2-.35,13)):
        for j,z in enumerate([-dep/2+.2,dep/2-.2]):
            block('COLUMN_'+str(i)+'_'+str(j),x,high/2,z,.13,high,.13,'STEEL',j==0)      # the row toward the pit lane does not collide: AI cars drive into their boxes at an angle (2026-12-26)
    metrics.append({'name':'Rear pit canopy','anchor_pixel':spec['center'],'roof_length_m':w})

    if 'exit_tower' in data:                       # since 2026-12-24 the tower stands in props.py, about 14 m further west
        spec=data['exit_tower'];xy,h,u,v,point,block,windows,railing,stairs=structure(spec,'EXIT_TOWER')
        w,dep,high=spec['width_m'],spec['depth_m'],spec['height_m']
        block('BODY',0,high/2,0,w,high,dep,'FINAL_BUILDING_GREY',True)
        block('ROOF',0,high+.1,0,w+.6,.16,dep+.6,'FINAL_ROOF')
        for sign in [-1,1]:
            windows('UPPER_'+str(sign),w-.25,sign*(dep/2+.03),high-1.55,1.15,3)
        # Adjacent ground-floor glazed office and the exposed stair are separate
        # masses; the old tall rectangular block had neither.
        axy=g.to_world([spec['annex_center']])[0];ah=float(elev.road_height(axy)[0]);aw=spec['annex_width_m'];ad=spec['annex_depth_m'];aly=spec['annex_height_m']
        p,t=box_mesh([axy[0],ah+aly/2,axy[1]],[aw,aly,ad]);add_mesh('1WALL_EXIT_TOWER_ANNEX',p,t,'FINAL_BUILDING_GREY')
        p,t=box_mesh([axy[0],ah+aly+.1,axy[1]],[aw+.3,.15,ad+.3]);add_mesh('EXIT_TOWER_ANNEX_ROOF',p,t,'FINAL_ROOF')
        for k in range(4):
            xx=axy[0]-aw/2+(k+.5)*aw/4
            p,t=box_mesh([xx,ah+1.55,axy[1]-ad/2-.04],[aw/4-.15,1.65,.045]);add_mesh('EXIT_TOWER_ANNEX_GLASS_'+str(k),p,t,'FINAL_WINDOW')
        stairs('REAR_STAIR',-w/2-.65,dep/2+.15,.95,3.25,4.0)
        metrics.append({'name':'Exit tower','anchor_pixel':spec['center'],'height_m':high,'observed':'Narrow upper tower, ground office and stair'})

    for key in ['retaining_wall','approach_retaining_wall']:
        if key not in data: continue
        spec=data[key];path,tangent,s,length=g.smooth_path(g.to_world(spec['points']),1.1);parts=[]
        for a,b in zip(path[:-1],path[1:]):
            q=(a+b)/2;gh=float(elev.ground_height(q)[0]);yaw=math.degrees(math.atan2(*(b-a)[::-1]))
            parts.append(box_mesh([q[0],gh+spec['height_m']/2,q[1]],[np.linalg.norm(b-a)+.02,spec['height_m'],spec['width_m']],yaw))
        p,t=merge_parts(parts);add_mesh('FINAL_'+key.upper(),p,t,'FINAL_RETAINING')

    for spec in data['rails']:
        path,tangent,s,length=g.smooth_path(g.to_world(spec['points']),.65);parts=[];pads=[]
        behind=spec['name']=='Final_wall_rail'       # behind the yellow covers: upper edge 1.00 m, a pale beam that ends in a box after 56.5 m (frames st 944-964)
        for i,(a,b) in enumerate(zip(path[:-1],path[1:])):
            if behind and s[i]>56.2: break
            q=(a+b)/2;gh=float(elev.ground_height(q)[0]);yaw=math.degrees(math.atan2(*(b-a)[::-1]));dist=np.linalg.norm(b-a)
            for y in ([.36,.62,.885] if behind else [.42,.68,.945]):parts.append(box_mesh([q[0],gh+y,q[1]],[dist+.025,.235,.09 if behind else .065],yaw))
            if behind and s[i+1]>56.2:parts.append(box_mesh([b[0],gh+.90,b[1]],[.30,.22,.22],yaw))
            if i%3==0:parts.append(box_mesh([a[0],gh+.50,a[1]],[.10,1.0,.10]))
        p,t=merge_parts(parts);add_mesh('1WALL_'+spec['name'],p,t,'TUBE_WHITE' if behind else 'FINAL_FRAME')
        for n,(start,end) in enumerate(spec['pad_spans_m']):
            for q0 in np.arange(start,min(end,length),1.7):
                q1=min(q0+1.66,end,length);a=np.array([np.interp(q0,s,path[:,j]) for j in range(2)]);b=np.array([np.interp(q1,s,path[:,j]) for j in range(2)])
                q=(a+b)/2;gh=float(elev.ground_height(q)[0]);yaw=math.degrees(math.atan2(*(b-a)[::-1]))
                pads.append(box_mesh([q[0],gh+.44,q[1]],[max(.10,np.linalg.norm(b-a)),.80,.29],yaw))
        if pads:
            p,t=merge_parts(pads);add_mesh('1WALL_COVER_'+spec['name'],p,t,'PAD_TEAL')
        metrics.append({'name':spec['name'],'length_m':length,'type':'White metal rail with separately positioned teal fabric covers'})

    spec=data['gate_nose'];q=g.to_world([spec['center']])[0];gh=float(elev.road_height(q)[0]);parts=[]
    for i in range(spec['tiers']):parts.append(tyre_mesh([q[0],gh+i*.22,q[1]],.22,outer=spec['diameter_m']/2,inner=.20))
    p,t=merge_parts(parts);add_mesh('1WALL_PIT_GATE_NOSE',p,t,'TYRE_WHITE')

    return metrics


def shrubs(g):
    """Shrubs traced from the onboard: (x, z, height) for vegetation.py."""
    rng=np.random.default_rng(260517);data=g.TRACE['final_area'];out=[]
    for pixels in data['vegetation']['paths']:
        for q in g.smooth_path(g.to_world(pixels),data['vegetation']['spacing_m'])[0]:
            if g.ALL_PAVED.distance(Point(q))>=.8 and not(168<q[0]<246 and q[1]<-95):out.append((q[0],q[1],rng.uniform(*data['vegetation']['height_range_m'])))
    return out
