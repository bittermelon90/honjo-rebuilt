"""Kerb references can be island edges, outer edges, or painted pavement apexes."""
import numpy as np
from shapely.geometry import Point
from shapely.ops import nearest_points

def widths(kerb,s):
    """width at the places s; 'width_profile' = [[m along the kerb, width m], ...] for kerbs with tapered ends (measured 2026-12-25)"""
    q=kerb.get('width_profile'); return np.interp(s,*np.array(q,float).T) if q else np.full(len(s),float(kerb['width_m']))

def sample(g,kerb):
    p,t,s,length=g.smooth_path(g.to_world(kerb['points']),.18)
    boundary=kerb.get('boundary','island')
    island=g.ISLANDS[kerb['island']] if 'island' in kerb else None
    if boundary=='island':
        p=np.array([nearest_points(island.boundary,Point(q))[0].coords[0] for q in p])
    elif boundary=='outer':
        p=np.array([nearest_points(g.OUTER.boundary,Point(q))[0].coords[0] for q in p])
    elif boundary!='explicit':
        raise ValueError('Unknown kerb reference: '+boundary)
    tangent=np.gradient(p,axis=0)
    norms=np.linalg.norm(tangent,axis=1)
    tangent[norms<1e-7]=t[norms<1e-7]
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1),1e-12)[:,None]
    candidate=np.column_stack((tangent[:,1],-tangent[:,0]))
    signs=[]
    for q,n in zip(p,candidate):
        if boundary=='outer' or kerb.get('toward')=='outer':
            a=not g.OUTER.covers(Point(q+n*.15));b=not g.OUTER.covers(Point(q-n*.15))
            direction=q-np.asarray(g.OUTER.representative_point().coords[0])
            if kerb.get('toward')=='outer':direction=np.asarray(nearest_points(g.OUTER.boundary,Point(q))[0].coords[0])-q
        else:
            a=island.covers(Point(q+n*.15));b=island.covers(Point(q-n*.15))
            near=np.asarray(nearest_points(island,Point(q))[0].coords[0])
            direction=near-q
            if np.linalg.norm(direction)<1e-7:direction=np.asarray(island.representative_point().coords[0])-q
        signs.append(1 if a else -1 if b else (1 if np.dot(direction,n)>=0 else -1))
    normal=candidate*np.asarray(signs)[:,None]
    return p,tangent,normal,s,length
