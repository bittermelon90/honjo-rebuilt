"""Clip a thin road marking to the exact triangles of its supporting surface."""
import numpy as np
import shapely


class PavedTriangles:
    def __init__(self, meshes):
        self.faces = np.concatenate([m['vertices'][m['triangles']] for m in meshes
                                     if m['name'].startswith(('1ROAD','1PITLANE','1PADOCK'))])
        projected = self.faces[:,:,[0,2]]
        # A boundary can contain a vertical seam with zero plan area.
        # Such faces do not support a horizontal road marking.
        valid = abs(np.linalg.det(projected[:,1:]-projected[:,:1])) > 1e-9
        self.faces = self.faces[valid]
        self.xz = projected[valid]
        self.polygons = shapely.polygons(self.xz)
        self.tree = shapely.STRtree(self.polygons)
        # Y = Y0 + gradient dot (XZ - XZ0) on a given pavement triangle.
        self.gradients = np.linalg.solve(self.xz[:,1:]-self.xz[:,:1],
                                 (self.faces[:,1:,1]-self.faces[:,:1,1])[:,:,None])[:,:,0]

    def drape(self, vertices, triangles, lift=.004):
        footprints = shapely.polygons(vertices[triangles][:,:,[0,2]])
        strip_idx, road_idx = self.tree.query(footprints, predicate='intersects')
        pieces = shapely.intersection(footprints[strip_idx], self.polygons[road_idx])
        output, indices = [], []
        area = 0.
        for polygon, face in zip(pieces, road_idx):
            if polygon.geom_type != 'Polygon' or polygon.area < 1e-8:
                continue
            xy = np.asarray(polygon.exterior.coords)[:-1]
            heights = self.faces[face,0,1] + (xy-self.xz[face,0]) @ self.gradients[face] + lift
            offset = len(output)
            output.extend(np.column_stack((xy[:,0],heights,xy[:,1])))
            for j in range(1,len(xy)-1):
                indices.append((offset,offset+j,offset+j+1))
            area += polygon.area
        total = float(shapely.area(footprints).sum())
        if area < total*.9995:
            raise ValueError(f'Marking leaves pavement: {area:.4f} of {total:.4f} square metres')
        return np.asarray(output),np.asarray(indices,dtype=np.int32)
