"""Original roadside geometry traced from the supplied 2026 recordings.

Dimensions remain editable estimates. Native AC walls are rigid colliders,
including covered foam/tyre blocks; their compression is not simulated.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon, LineString, Point

def textures(folder, material):
    rng=np.random.default_rng(260517)
    size=512;y,x=np.mgrid[0:size,0:size]/size
    # Faded paint and exposed grey concrete, without invented physical bumps.
    # Kerb paint moved to object_textures.py (2026-12-24): worn paint on asphalt, colours compared with the 2026 frames.
    for name,color in [('CONCRETE_GREY',(169,171,161)),('CONCRETE_TEAL',(94,137,136))]:
        noise=rng.normal(0,5,(size,size));stain=gaussian_filter(rng.normal(0,1,(size,size)),14);stain/=stain.std()
        rgb=np.clip(np.array(color)[None,None,:]+noise[:,:,None]+stain[:,:,None]*8-(y[:,:,None]>0.75)*9,0,255).astype('uint8')
        filename=name.lower()+'.png';Image.fromarray(rgb).save(folder/filename);material(name,color,filename,specular=.03)
    for name,color in [('PAD_YELLOW',(221,121,8)),('PAD_TEAL',(60,132,140)),('PAD_CREAM',(214,200,140))]:
        # Uneven vertical folds and diagonal sagging are albedo features. A
        # flat collider avoids artificial sawtooth collision responses.
        # The observed covers have broad sagging cloth and a few diagonals,
        # rather than an evenly ribbed surface.
        sag=np.sin(np.pi*x)**2*np.sin(np.pi*y)
        folds=np.sin(2*np.pi*(x*3.1+.20*np.sin(y*6)))
        diagonal=np.exp(-((y-(.26+.30*x))/0.025)**2)
        lower_fold=np.exp(-((y-(.86-.24*x))/0.032)**2)
        shade=1-.055*sag+.045*folds-.065*diagonal-.05*lower_fold
        seams=(x<.015)|(x>.985)|(y<.012)|(y>.988)
        shade[seams]*=.70
        dirt=rng.normal(0,2.5,(size,size))
        rgb=np.clip(np.array(color)[None,None,:]*shade[:,:,None]+dirt[:,:,None],0,255).astype('uint8')
        filename=name.lower()+'.png';Image.fromarray(rgb).save(folder/filename);material(name,color,filename,specular=.035)

def segmented(g, points, target):
    path,tangent,stations,length=g.smooth_path(g.to_world(points),.20)
    count=max(1,int(math.ceil(length/target)))
    boundaries=np.linspace(0,length,count+1)
    p=np.column_stack([np.interp(boundaries,stations,path[:,a]) for a in range(2)])
    return [(a,b,np.linalg.norm(b-a)) for a,b in zip(p[:-1],p[1:])]

def tapered_block(center,length,base_width,top_width,height,yaw):
    # Concrete protection: broad foot, sloping lower face and narrow top.
    local=[]
    for y,width in [(0,base_width),(.24*height,.92*base_width),(height,top_width)]:
        local.extend([[-length/2,y,-width/2],[length/2,y,-width/2],[length/2,y,width/2],[-length/2,y,width/2]])
    p=np.asarray(local,dtype=float);a=math.radians(yaw)
    rotation=np.array([[math.cos(a),0,-math.sin(a)],[0,1,0],[math.sin(a),0,math.cos(a)]])
    p=p@rotation.T+np.asarray(center);t=[[0,2,1],[0,3,2],[8,9,10],[8,10,11]]
    for j in range(2):
        for k in range(4):
            a=j*4+k;b=j*4+(k+1)%4;c=a+4;d=b+4;t.extend([[a,b,c],[b,d,c]])
    t=np.asarray(t);cent=np.asarray(center)+[0,height/2,0]
    n=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    flip=np.sum(n*(p[t].mean(axis=1)-cent),axis=1)<0;t[flip]=t[flip][:,[0,2,1]]
    return p[t].reshape(-1,3),np.arange(t.size).reshape(-1,3)

def build(g,elev,add_mesh,box_mesh,merge_parts,material,folder):
    metrics=[]
    for feature in g.TRACE.get('concrete_walls',[]):
        parts={};overlap=0
        for j,(p0,p1,length) in enumerate(segmented(g,feature['points'],feature['segment_m'])):
            mid=(p0+p1)/2;h=elev.ground_height(mid)[0]
            yaw=math.degrees(math.atan2(*(p1-p0)[::-1]));color=feature['color_cycle'][j%len(feature['color_cycle'])]
            shape=tapered_block([mid[0],h,mid[1]],max(.1,length-.035),feature['base_width_m'],feature['top_width_m'],feature['height_m'],yaw)
            parts.setdefault(color,[]).append(shape)
            footprint=LineString([p0,p1]).buffer(feature['base_width_m']/2,cap_style=2)
            overlap+=footprint.intersection(g.PAVEMENT).area
        for color,items in parts.items():
            p,t=merge_parts(items);add_mesh('1WALL_CONCRETE_'+feature['name']+'_'+color,p,t,color)
        metrics.append({'name':feature['name'],'type':'concrete','main_pavement_overlap_m2':float(overlap),
            'height_m':feature['height_m'],'dimensions':'visual estimate'})
    for feature in g.TRACE.get('sponge_barriers',[]):
        parts={};uvs={};overlap=0
        segments=segmented(g,feature['points'],feature['segment_m']) if 'spans_m' not in feature else []
        if 'spans_m' in feature:             # single covers read from the onboard: [from, to, colour] along the rail
            path,_,sp,_=g.smooth_path(g.to_world(feature['points']),.2);at=lambda q:np.array([np.interp(q,sp,path[:,k]) for k in (0,1)])
            segments=[(at(a),at(b),float(np.linalg.norm(at(b)-at(a)))) for a,b,_ in feature['spans_m'] if b<=sp[-1]+.5];feature=dict(feature,color_cycle=[c for _,_,c in feature['spans_m']])
        if 'preserve_segments_from' in feature:
            preserved=feature['preserve_segments_from']
            original=segmented(g,preserved['source_points'],feature['segment_m'])
            segments.extend(original[preserved['first_segment']:])
        for j,(p0,p1,length) in enumerate(segments):
            mid=(p0+p1)/2;h=elev.ground_height(mid)[0];d=(p1-p0)/length
            yaw=math.degrees(math.atan2(d[1],d[0]));color=feature['color_cycle'][j%len(feature['color_cycle'])]
            block_length=max(.1,length-feature['gap_m'])
            p,t=box_mesh([mid[0],h+feature['height_m']/2,mid[1]],[block_length,feature['height_m'],feature['width_m']],yaw)
            u=(p[:,[0,2]]-mid)@d/block_length+.5
            v=1-(p[:,1]-h)/feature['height_m']
            parts.setdefault(color,[]).append((p,t));uvs.setdefault(color,[]).append(np.column_stack((u,v)))
            footprint=LineString([mid-d*block_length/2,mid+d*block_length/2]).buffer(feature['width_m']/2,cap_style=2)
            overlap+=footprint.intersection(g.PAVEMENT).area
        for color,items in parts.items():
            p,t=merge_parts(items);add_mesh('1WALL_PAD_'+feature['name']+'_'+color,p,t,color,np.concatenate(uvs[color]))
        metrics.append({'name':feature['name'],'type':'covered pad','main_pavement_overlap_m2':float(overlap),
            'height_m':feature['height_m'],'collision':'rigid native AC wall; compression not simulated','dimensions':'visual estimate'})
    for feature in g.TRACE.get('fences',[]):
        parts=[]
        for p0,p1,length in segmented(g,feature['points'],feature['post_interval_m']):
            mid=(p0+p1)/2;h=elev.ground_height(mid)[0];yaw=math.degrees(math.atan2(*(p1-p0)[::-1]))
            bottom=feature['bottom_m'];height=feature['height_m']
            parts.append(box_mesh([p0[0],h+bottom+height/2,p0[1]],[.045,height,.045]))
            for y in np.arange(bottom,bottom+height+.01,.25):
                parts.append(box_mesh([mid[0],h+y,mid[1]],[length,.012,.012],yaw))
            for fraction in [.25,.5,.75]:
                p=p0+(p1-p0)*fraction
                parts.append(box_mesh([p[0],h+bottom+height/2,p[1]],[.012,height,.012]))
        p,t=merge_parts(parts);add_mesh('FENCE_'+feature['name'],p,t,feature.get('material','STEEL'))
    for feature in g.TRACE.get('billboards',[]):
        name=feature['name'];filename='billboard_'+name.lower()+'.png'
        image=Image.new('RGB',(1024,256),tuple(feature['background_rgb']));draw=ImageDraw.Draw(image)
        font=ImageFont.truetype('C:/Windows/Fonts/arialbi.ttf',145)
        if feature.get('subtext'):
            draw.text((512,100),feature.get('text',name),anchor='mm',font=font,fill=tuple(feature['text_rgb']))
            small=ImageFont.truetype('C:/Windows/Fonts/ariali.ttf',62)
            draw.text((512,205),feature['subtext'],anchor='mm',font=small,fill=tuple(feature['text_rgb']))
        else:
            draw.text((512,126),feature.get('text',name),anchor='mm',font=font,fill=tuple(feature['text_rgb']))
        image.save(folder/filename)
        mat=material('BILLBOARD_'+name,feature['background_rgb'],filename,specular=.04)
        xy=g.to_world([feature['center']])[0];h=elev.ground_height(xy)[0];a=math.radians(feature['heading_deg'])
        d=np.array([math.cos(a),math.sin(a)]);n=np.array([-d[1],d[0]])
        p0=xy-d*feature['width_m']/2;p1=xy+d*feature['width_m']/2
        p=np.array([[p0[0],h+feature['bottom_m'],p0[1]],[p1[0],h+feature['bottom_m'],p1[1]],
                    [p1[0],h+feature['bottom_m']+feature['height_m'],p1[1]],[p0[0],h+feature['bottom_m']+feature['height_m'],p0[1]]])
        front=p.copy();front[:,[0,2]]+=n*.025
        back=p.copy();back[:,[0,2]]-=n*.025
        add_mesh('BILLBOARD_'+name,np.vstack((front,back)),[[0,1,2],[0,2,3],[4,6,5],[4,7,6]],mat,
                 [[0,1],[1,1],[1,0],[0,0],[1,1],[0,1],[0,0],[1,0]])
        parts=[]
        for sign in [-1,1]:
            q=xy+d*feature['width_m']*.35*sign
            parts.append(box_mesh([q[0],h+(feature['bottom_m']+feature['height_m'])/2,q[1]],
                [.075,feature['bottom_m']+feature['height_m'],.075]))
        p,t=merge_parts(parts);add_mesh('BILLBOARD_POSTS_'+name,p,t,'STEEL')
    if any(m['main_pavement_overlap_m2']>.02 for m in metrics):
        raise ValueError('Roadside footprint intrudes on main pavement: '+str(metrics))
    return metrics
