"""Fit complete UV0 islands inside a frame before rasterizing the artwork.

No changes to the Unit, vertex stream, scene clock or texture bindings.
Source rectangles and destination tiles are both disjoint. A transform
is constant over each triangle, including every vertex on its boundary.
"""
from compute_runtime import np

UNITS = 4096
PAD = 4
ALIGN = 16     # a whole BC block even two mips down
MAX_RECTS = 12


def intersects(a,b):
    return a[0]<b[2] and b[0]<a[2] and a[1]<b[3] and b[1]<a[3]


def enclose(a,b):
    return min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def components(tris):
    if not len(tris) or len(tris)>512 or not np.isfinite(tris).all() or np.max(np.abs(tris))>16:
        return []
    # Expand by at least one quantization unit for interpolation. Only
    # assign whole triangles, never truncate a face at an integer UV seam.
    lo=np.floor(tris.min(axis=1)*UNITS).astype(int)-1
    hi=np.ceil(tris.max(axis=1)*UNITS).astype(int)+1
    boxes=[]
    def insert(box):
        while True:
            for j,b in enumerate(boxes):
                if intersects(box,b):
                    box=enclose(box,boxes.pop(j))
                    break
            else:
                boxes.append(box)
                return
    for coords in np.column_stack((lo,hi)).tolist():
        insert(tuple(coords))
        if len(boxes)>48:
            return []
    while len(boxes)>MAX_RECTS:
        _,i,j=min((area(enclose(b,a))-area(a)-area(b),i,j)
                  for i,b in enumerate(boxes) for j,a in enumerate(boxes[:i]))
        insert(enclose(boxes.pop(i),boxes.pop(j)))
    return boxes


def tile_size(rect,side,zoom):
    def aligned(width):
        inner=(width*side*zoom+UNITS-1)//UNITS
        return (inner+2*PAD+ALIGN-1)//ALIGN*ALIGN
    return aligned(rect[2]-rect[0]),aligned(rect[3]-rect[1])


def dimensions(side, shape=None):
    """Width and height of a cell with exactly side**2 texels."""
    if shape is None:
        return side,side
    if side >= 128 and shape == "tall":
        return side//2,side*2
    if side >= 128 and shape == "wide":
        return side*2,side//2
    raise ValueError("动图帧格比例无效")


def cell_size(side, layout):
    return dimensions(side,layout[3] if layout and len(layout)==4 else None)


def grid_size(grid,layout):
    if not layout or len(layout)==3:
        return grid
    side=layout[0]
    w,h=cell_size(side,layout)
    cols,rows=grid
    if cols*side%w or rows*side%h:
        raise ValueError("动图帧格与图集尺寸不匹配")
    return cols*side//w,rows*side//h


def pack(boxes,side,zoom,shape=None):
    """Place largest islands first. Retain only maximal empty rectangles."""
    width,height=dimensions(side,shape)
    tiles=[(*tile_size(b,side,zoom),b) for b in boxes]
    if sum(w*h for w,h,b in tiles)>side*side:
        return
    free=[(0,0,width,height)]
    layout=[]
    for w,h,b in sorted(tiles,key=lambda t:(max(t[:2]),t[0]*t[1],t),reverse=True):
        fits=[r for r in free if r[2]-r[0]>=w and r[3]-r[1]>=h]
        if not fits:
            return
        x,y,_,_=min(fits,key=lambda r:(min(r[2]-r[0]-w,r[3]-r[1]-h),area(r),r))
        layout.append((*b,x,y))
        regions=set()
        for rect in free:
            if not intersects(rect,(x,y,x+w,y+h)):
                regions.add(rect)
                continue
            l,t,r,d=rect
            if l<x: regions.add((l,t,x,d))
            if t<y: regions.add((l,t,r,y))
            if r>x+w: regions.add((x+w,t,r,d))
            if d>y+h: regions.add((l,y+h,r,d))
        free=[a for a in regions if not any(a!=b and b[0]<=a[0] and b[1]<=a[1]
              and b[2]>=a[2] and b[3]>=a[3] for b in regions)]
    result=side,zoom,tuple(layout)
    return (*result,shape) if shape else result


def choose(tris,side,source_side,*,high=False,grid=(1,1)):
    # Very small source images have limited extra detail to recover.
    if (source_side<=32 and not high) or side<64:
        return None
    boxes=components(tris)
    if not boxes:
        return None
    target=4096 if high else 2048 if source_side<=256 else 3072
    # On a long panel the original UV island is often rotated by 90 degrees.
    # Try both axes at a fixed texel budget, preferring a square on ties.
    shapes=[None]
    if side>=128 and source_side>256:
        if grid[1]%2==0:
            shapes.append("tall")
        if grid[0]%2==0:
            shapes.append("wide")
    for zoom in range(min(24,target//side),1,-1):
        for shape in shapes:
            layout=pack(boxes,side,zoom,shape)
            if layout:
                return layout
    return None


def validate(layout):
    if (not isinstance(layout,(list,tuple)) or len(layout) not in (3,4)
            or len(layout)==4 and layout[3] not in ("tall","wide")):
        raise ValueError("动图精细图集格式错误")
    side,zoom,rects=layout[:3]
    if (type(side) is not int or side not in (64,128,256,512,1024) or
            type(zoom) is not int or not 2<=zoom<=24 or not 1<=len(rects)<=MAX_RECTS):
        raise ValueError("动图精细图集尺寸无效")
    width,height=cell_size(side,layout)
    src,dst=[],[]
    for rect in rects:
        if len(rect)!=6 or any(type(i) is not int for i in rect):
            raise ValueError("动图精细图集区域格式错误")
        l,t,r,b,x,y=rect
        w,h=tile_size(rect,side,zoom)
        a=(l,t,r,b)
        d=(x,y,x+w,y+h)
        if (not (-17*UNITS<=l<r<=17*UNITS and -17*UNITS<=t<b<=17*UNITS)
                or x%ALIGN or y%ALIGN or min(x,y)<0 or x+w>width or y+h>height
                or any(intersects(a,s) for s in src) or any(intersects(d,k) for k in dst)):
            raise ValueError("动图精细图集区域越界或重叠")
        src.append(a)
        dst.append(d)
    return layout


def shift(rect,side,zoom,shape=None):
    l,t,r,b,x,y=rect
    width,height=dimensions(side,shape)
    return ((x+PAD-l*side*zoom/UNITS)/width,(y+PAD-t*side*zoom/UNITS)/height)


def project(tris,layout):
    side,zoom,rects=validate(layout)[:3]
    shape=layout[3] if len(layout)>3 else None
    scale=side*zoom/np.array(dimensions(side,shape))
    result=np.empty_like(tris,dtype=np.float64)
    assigned=np.zeros(len(tris),bool)
    for rect in rects:
        lo=np.asarray(rect[:2])/UNITS
        hi=np.asarray(rect[2:4])/UNITS
        inside=((tris>=lo)&(tris<hi)).all(axis=(1,2))
        result[inside]=tris[inside].astype(np.float64)*scale+shift(rect,side,zoom,shape)
        assigned|=inside
    if not assigned.all() or result.min()<=0 or result.max()>=1:
        raise ValueError("动图精细图集缺少完整三角面")
    return result


def hlsl(layout):
    side,zoom,rects=validate(layout)[:3]
    shape=layout[3] if len(layout)>3 else None
    def offset(rect):
        x,y=shift(rect,side,zoom,shape)
        return f"float2({x:.10e},{y:.10e})"
    lines=[f"float2 offset = {offset(rects[0])};"]
    for rect in rects[1:]:
        l,t,r,b=(v/UNITS for v in rect[:4])
        condition=(f"all(source.xy >= float2({l:.10e},{t:.10e})) && "
                   f"all(source.xy < float2({r:.10e},{b:.10e}))")
        lines.append(f"offset = ({condition}) ? {offset(rect)} : offset;")
    lines.append("uv += offset;")
    return "\n".join(lines)
