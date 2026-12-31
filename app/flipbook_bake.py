"""One native UV raster per partition, reused for every animation cell."""
from bisect import bisect_right
from collections import OrderedDict
from fractions import Fraction
from itertools import accumulate
import math
from compute_runtime import np
import native_flipbook as fb
import native_motion as motion
import flipbook_detail as detail

# Lab-only candidate. A smaller local tile changes the coarsest available
# mip and can brighten individual edges. Never enable in ordinary baking.
ALIGNED_CROP_TRIAL = False


class FrameCache:
    """Decoded non-poster frames, shared only within one native output."""
    def __init__(self, limit=48 * 1024 * 1024):
        self.limit = limit
        self.used = 0
        self.frames = OrderedDict()

    def read(self, key, baker):
        if key in self.frames:
            self.frames.move_to_end(key)
            return self.frames[key]
        pixels = baker.source_images([{"imageHash": key}])[key]
        pixels.setflags(write=False)
        if pixels.nbytes <= self.limit:
            while self.used + pixels.nbytes > self.limit:
                self.used -= self.frames.popitem(last=False)[1].nbytes
            self.frames[key] = pixels
            self.used += pixels.nbytes
        return pixels


def timeline(layers):
    """Merge exact frame boundaries. Never resample a variable-rate GIF at a guessed FPS."""
    clips = {layer["layerId"]: layer["animation"] for layer in layers if layer.get("animation")}
    speeds = {clip["speed"] for clip in clips.values()}
    if len(speeds) == 1:
        speed = next(iter(speeds))
        ticks = {k:clip["durations"] for k,clip in clips.items()}
    else:
        # Use rational arithmetic to avoid adding phantom frames at coincident
        # boundaries, e.g. 30 ms at 1.5x and 40 ms at 2x.
        real = {k:[Fraction(ms) / Fraction(str(c["speed"])) for ms in c["durations"]]
                for k,c in clips.items()}
        denominator = math.lcm(*(ms.denominator for seq in real.values() for ms in seq))
        integers = {k:[int(ms*denominator) for ms in seq] for k,seq in real.items()}
        divisor = math.gcd(*(v for seq in integers.values() for v in seq))
        ticks = {k:[v//divisor for v in seq] for k,seq in integers.items()}
        speed = denominator / divisor
    periods = {key:sum(seq) for key,seq in ticks.items()}
    starts = {k:[0,*list(accumulate(seq))[:-1]] for k,seq in ticks.items()}
    finite = {k:periods[k]*clip["loops"] for k,clip in clips.items() if clip["loops"]}
    repeat = set(clips)-finite.keys()
    intro = 0
    if repeat:
        # After the last finite layer reaches its final frame, loop only the tail.
        intro = max((end - ticks[k][-1] for k,end in finite.items()),default=0)
        duration = intro + math.lcm(*(periods[k] for k in repeat))
        loops = 0
    elif len(set(finite.values())) == len(set(periods.values())) == 1:
        duration = next(iter(periods.values()))
        loops = next(iter(clips.values()))["loops"]
    else:
        duration = max(finite.values())
        loops = 1
    if duration > 16_777_215:
        raise ValueError("动图共同周期过长，请缩短时长或统一倍速")
    times = set()
    for key,period in periods.items():
        stop = min(duration,finite.get(key,duration))
        if (stop // period) * len(starts[key]) > fb.MAX_CELLS:
            raise ValueError("动图共同周期超过 256 格，请统一循环时长")
        times.update(t+s for t in range(0,stop,period) for s in starts[key] if t+s < stop)
        if len(times) > fb.MAX_CELLS:
            raise ValueError("重叠动图共有超过 256 个换帧点，请统一帧时长或倍速")
    times = sorted(times)
    durations = [end-t for t,end in zip(times,times[1:]+[duration])]
    sequence = [{k:c["frames"][-1 if t >= finite.get(k,duration) else
                                bisect_right(starts[k],t % periods[k])-1]
                 for k,c in clips.items()} for t in times]
    recipe = fb.profile(dict(durations=durations, speed=speed, loops=loops))
    if intro:
        recipe += ((),None,intro)
    return recipe,sequence


def atlas_timeline(layers):
    """Reuse an atlas cell only if every contributing image hash matches.
    Sequence timing, loop tail and last-frame hold remain in the shader.
    """
    recipe,frames = timeline(layers)
    seen,unique,order = {},[],[]
    for frame in frames:
        key = tuple(sorted(frame.items()))
        if key not in seen:
            seen[key] = len(unique)
            unique.append(frame)
        order.append(seen[key])
    if len(unique) == len(frames):
        return recipe,frames
    compact = fb.profile(dict(durations=recipe[5],speed=recipe[3],loops=recipe[4]),len(unique))
    return (*compact,(),None,fb.intro_ticks(recipe),1,tuple(order)),unique


def raster(baker, triangles, uvs, side, cancel, collapsed, layout=None):
    if collapsed:
        return (np.array([0]),np.array([0]),np.array(triangles),np.full((1,3),1/3))
    width,height=detail.cell_size(side,layout)
    size=side if width==height else np.array([width,height])
    owner = np.full((height,width),-1,np.int32)
    weights = np.zeros((height,width,3),np.float32)
    inside = np.zeros((height,width),bool)
    projected = detail.project(uvs[triangles],layout) if layout else None
    for index,tri in enumerate(triangles):
        if index % 128 == 0:
            cancel()
        coords = projected[index] if layout else uvs[tri]
        for x,y,bary,interior in baker.triangle_pixels(coords,size,True,coverage=True):
            write = interior | ~inside[y,x]
            x,y = x[write], y[write]
            owner[y,x] = tri
            weights[y,x] = bary[write]
            inside[y,x] = interior[write]
    y,x = np.nonzero(owner >= 0)
    return x,y,owner[y,x],weights[y,x]


def compact_mra(recipe, pixels, side):
    """Only share byte-identical complete cells, including the dilated edges."""
    if side >= 32:
        layout=fb.detail_layout(recipe)
        width,height=detail.cell_size(side,layout)
        cols,_=detail.grid_size(recipe[1:3],layout)
        first = pixels[:height,:width]
        for cell in range(1,fb.cell_count(recipe)):
            y,x = divmod(cell,cols)
            tile = pixels[y*height:(y+1)*height,x*width:(x+1)*width]
            if not np.array_equal(first,tile):
                break
        else:
            return (*recipe[:6], fb.tracks(recipe), "shared-mra", *recipe[8:]), np.ascontiguousarray(first)
    return recipe,pixels


def compact_region(recipe, x, y, side, margin):
    """Crop only if one aligned square contains the complete padded raster.

    The pixel density, BC block origins and barycentric samples stay fixed.
    Repeating UV0 by a power of two selects this square without per-material
    offsets or any changes to the packed vertex stream.
    """
    if side < 256 or not len(x):
        return recipe,x,y,side
    lo = (int(x.min())-margin,int(y.min())-margin)
    hi = (int(x.max())+margin,int(y.max())+margin)
    for repeat in (8,4,2):
        edge = side//repeat
        if edge < 128:
            continue
        left,top = (max(0,v)//edge*edge for v in lo)
        if (min(side-1,hi[0]) >= left+edge or min(side-1,hi[1]) >= top+edge):
            continue
        updated=(*recipe[:6],fb.tracks(recipe),None,fb.intro_ticks(recipe),repeat,*recipe[10:])
        return updated,x-left,y-top,edge
    return recipe,x,y,side


def quality(layers):
    modes={layer["animation"].get("detail","fine") for layer in layers if layer.get("animation")}
    return "high" if "high" in modes else "fine"


def panel_needs_detail(baker, indices, layers, masks, images, world, normals, uvs, density):
    """Compare the selected patch's UV area to its area in source pixels.
    Do not promote a small trim piece, an ordinary whole-UV background or
    an island that already has enough texels at the normal budget.
    """
    def area(tris):
        edges=tris[:,1:]-tris[:,:1]
        return .5*np.abs(edges[:,0,0]*edges[:,1,1]-edges[:,0,1]*edges[:,1,0]).sum()
    for layer in layers:
        if (not layer.get("animation") or layer.get("coverageMode")!="faces" or
                not layer.get("projection") or layer["projection"].get("type")=="cylinder"):
            continue
        faces=np.asarray(indices)[masks[layer["layerId"]][indices]]
        if not len(faces):
            continue
        h,w=images[layer["imageHash"]].shape[:2]
        projected,_=baker.projection_coordinates(world[faces].reshape(-1,3),np.repeat(normals[faces],3,axis=0),layer)
        crop=layer.get("crop",[0,0,1,1])
        source=area((np.clip(projected,crop[:2],crop[2:])*[w,h]).reshape(-1,3,2))
        if source>=256**2 and source>1.25*area(uvs[faces].astype(np.float64))*density**2:
            return True
    return False


def focus_groups(baker,indices,layers,masks,world,normals,uvs,side,source_side,high,cancel):
    """Prefer the visible projection. A conservative mask can include the back
    of the part. Probe once without relying on alpha or the first frame.
    Every remaining face still goes through the full bake, including thin edges.
    """
    if not 2<=len(indices)<=512 or side<64 or (source_side<=32 and not high):
        return [indices]
    base=detail.choose(uvs[indices],side,source_side,high=high)
    if base and base[1]>=6:
        return [indices]
    _,_,owners,bary=raster(baker,indices,uvs,min(512,side),cancel,False)
    points=np.einsum("ni,nij->nj",bary,world[owners])
    hits=set()
    for layer in layers:
        if layer.get("animation") and layer.get("kind") != "baseImage":
            valid=baker.projection_coordinates(points,normals[owners],layer)[1]
            hits.update(owners[valid & masks[layer["layerId"]][owners]].tolist())
    if not hits or len(hits)==len(indices):
        return [indices]
    front=[i for i in indices if i in hits]
    plan=detail.choose(uvs[front],side,source_side,high=high)
    if not plan or (base and plan[1]<=base[1]):
        return [indices]
    return [front,[i for i in indices if i not in hits]]


def surface(metadata, part, layers, masks, images, world, normals, uvs, brushes,
            root, cancel, *, collapsed=False, focus=False, whole_uv=False, frame_cache=None,
            recover_thin=True):
    import weapon_baker as baker
    recipe, frames = atlas_timeline(layers)
    _,cols,rows,*_ = recipe
    moving = [layer for layer in layers if baker.is_animated(layer)]
    slots = {layer["layerId"]:i+1 for i,layer in enumerate(moving)}
    static = any(not baker.is_animated(layer) and (layer["kind"] == "emission" or
                 layer.get("emission",{}).get("enabled")) for layer in layers)
    if moving:
        effects = tuple(motion.settings_for_shader(layer["emission"]) for layer in moving)
        tracks = ((("steady",),) if static else ()) + effects
        recipe = (*recipe[:6], tracks, *recipe[7:])
    nx,ny = fb.light_layout(recipe)
    # Keep a whole 4x4 BC block per frame even at minimum resolution.
    source_side = max(max(images[layer["imageHash"]].shape[:2]) for layer in layers if layer.get("animation"))
    # Do not spend the saved space on larger cells. Keep the same sampling
    # density as the unshared timeline, including independent light tracks.
    full = fb.profile(dict(durations=recipe[5],speed=recipe[3],loops=recipe[4]))+(fb.tracks(recipe),)
    orig_x,orig_y=fb.light_layout(full)
    budget=max(full[1]*orig_x,full[2]*orig_y,cols*nx,rows*ny)
    side = (max(4,64//rows) if collapsed else min(2048//budget, 1024 if source_side > 256 else 512))
    indices = metadata["triangles"]
    mode = quality(layers)
    layout = None
    if whole_uv:
        # One complete UV cell per frame. Moving the islands would break
        # repeated UVs and change the tiling on lower detail meshes.
        side = min((4096 if mode == "high" else 2048) // budget, 1024 if mode == "high" else side)
    elif not collapsed and not ALIGNED_CROP_TRIAL:
        high = mode=="high"
        if high:
            side = max(side,min(512,4096//budget))
        if focus and not part.get("ejectedCasing"):
            groups=focus_groups(baker,indices,layers,masks,world,normals,uvs,side,source_side,high,cancel)
            if len(groups)>1:
                refs=dict(zip(indices,metadata["refs"],strict=True))
                for j,group in enumerate(groups):
                    sub=dict(metadata,triangles=group,refs=[refs[i] for i in group],key=metadata["key"]+f"/area-{j}")
                    yield from surface(sub,part,layers,masks,images,world,normals,uvs,brushes,root,cancel,
                                       frame_cache=frame_cache)
                return
        geometry = uvs[indices]
        grid=(cols,rows)
        layout = detail.choose(geometry,side,source_side,high=high,grid=grid)
        # Fine mode normally stays at 2048. Large selected artwork may need
        # a larger atlas even at 1x playback. Preserve every timing boundary.
        limit=min(512,4096//budget)
        density=side*(layout[1] if layout else 1)
        if (not high and side<limit and source_side>256 and not part.get("ejectedCasing")
                and panel_needs_detail(baker,indices,layers,masks,images,world,normals,uvs,density)):
            larger=detail.choose(geometry,limit,source_side,grid=grid)
            if limit*(larger[1] if larger else 1)>density:
                side,layout=limit,larger
        # Small islands sometimes reach full density on a much smaller
        # map. Shrink only if every triangle retains at least that density.
        if layout:
            while side>128:
                smaller = detail.choose(geometry,side//2,source_side,high=high,grid=grid)
                if not smaller or smaller[0]*smaller[1] < layout[0]*layout[1]:
                    break
                layout=smaller
                side//=2
            recipe=(*recipe[:6],fb.tracks(recipe),None,fb.intro_ticks(recipe),1,fb.cell_order(recipe),layout)
    if side < 4 or side*max(cols*nx,rows*ny)>4096:
        raise ValueError("发光和帧数超过逐帧图集容量")
    if whole_uv:
        y,x = np.indices((side,side), dtype=np.int32).reshape(2,-1)
        owners = np.full(len(x),indices[0],np.int32)
        bary = np.broadcast_to(np.zeros(3,np.float32),(len(x),3))
    else:
        x,y,owners,bary = raster(baker,indices,uvs,side,cancel,collapsed,layout)
    # Many frames mean smaller tiles. A narrow UV triangle can lose all its
    # edge samples to its neighbours even though the projection covers it.
    # Repack only unrepresented faces once, before testing pixel opacity.
    if (recover_thin and not whole_uv and not collapsed and len(indices) > 1
            and not part.get("ejectedCasing") and any(
                l.get("animation") and l.get("projection") for l in layers)):
        represented = set(np.unique(owners).tolist())
        if represented and len(represented) < len(indices):
            missing = [i for i in indices if i not in represented]
            refs = dict(zip(indices, metadata["refs"], strict=True))
            extra = dict(metadata, key=metadata["key"] + "/thin", triangles=missing,
                         refs=[refs[i] for i in missing])
            yield from surface(extra, part, layers, masks, images, world, normals, uvs, brushes,
                               root, cancel, frame_cache=frame_cache, recover_thin=False)
            indices = [i for i in indices if i in represented]
            metadata = dict(metadata, triangles=indices, refs=[refs[i] for i in indices])
    if not len(owners):
        return
    margin = detail.PAD if layout else max(4,side//64)
    if ALIGNED_CROP_TRIAL and not collapsed:
        recipe,x,y,side = compact_region(recipe,x,y,side,margin)
    if whole_uv:
        xyz = directions = bary
        uv = (np.column_stack((x,y)).astype(np.float32)+.5)/side
    else:
        xyz = np.einsum("ni,nij->nj",bary,world[owners])
        directions = normals[owners]
        uv = np.einsum("ni,nij->nj",bary,uvs[owners])
    n = len(x)
    glass = part["surfaceRole"] == "glass"
    base = np.tile(baker.color("#56627f" if glass else "#656b78"), (n,1))
    params = np.tile(np.array([.05,.13,1,1] if glass else [.2,.65,1,1],np.float32),(n,1))
    for group in part.get("materialGroups",()):
        at = (owners * 3 >= group["start"]) & (owners * 3 < group["start"] + group["count"])
        if at.any():
            original = baker.original_values(part,int(owners[at][0]),uv[at],root)
            if original is not None:
                base[at],params[at] = original
    prepared = []
    for layer in layers:
        selected = masks[layer["layerId"]][owners].copy()
        if layer.get("coverageMode") == "quads" and "_nativeMask" not in layer:
            for tri in np.unique(owners[selected]):
                at = owners == tri
                selected[at] &= baker.layer_coverage(layer,part,tri,bary[at])
        entry = dict(layer, _sampleMask=selected)
        if layer.get("imageHash") and layer["kind"] != "baseImage":
            entry["_sampleUV"] = baker.projection_coordinates(xyz,directions,layer)
        prepared.append(entry)
    # No frame can contribute if the final raster is entirely outside all
    # projections. Preserve the stock face assignments without allocating
    # complete frame grids for an empty partition.
    if not collapsed and all(
            "_sampleUV" in p and not (p["_sampleMask"] & p["_sampleUV"][1]).any() for p in prepared):
        yield dict(**metadata,base=base[:1],parameters=params[:1],emission=np.zeros((1,1,3),np.float32),
                   untouchedTriangles=set(indices))
        return
    # Bake final linear color, material and light in layer order. Opaque or
    # transparent transitions restore the previous layers at each pixel.
    width,height=detail.cell_size(side,layout)
    cols,rows=detail.grid_size((cols,rows),layout)
    shape=(rows*height,cols*width)
    base_map = np.zeros((*shape,3),np.float32)
    # Most clips have identical metalness and roughness across every cell.
    # Allocate a second cell only if any sample actually changes.
    share_mra = side >= 32
    mra_map = np.ones((height,width,4) if share_mra else (*shape,4),np.float32)
    lit = bool(moving or static)
    light_shape = (shape[0]*ny,shape[1]*nx,4 if moving else 3)
    light_map = np.zeros(light_shape,np.float32) if lit else np.broadcast_to(np.zeros(3,np.float32),light_shape)
    phase = {i:baker.flow_position(layer["emission"],xyz) for i,layer in enumerate(moving,1)
             if layer["emission"]["mode"]=="flow"}
    used = np.zeros(n,bool)
    animation_hits = set()
    # The dilated border depends on the UV raster, never on frame opacity.
    # Record the source sample once and reuse it for every cell and channel.
    if not collapsed and not whole_uv:
        source = np.full((height,width),-1,np.int32)
        source[y,x] = np.arange(n,dtype=np.int32)
        baker.extend_texels(source >= 0,[source],margin)
        edge_y,edge_x = np.nonzero(source >= 0)
        edge = source[edge_y,edge_x]
    def write(tile, values):
        if collapsed:
            tile[:] = values[0]
        elif whole_uv:
            tile[:] = values.reshape(tile.shape)
        else:
            tile[edge_y,edge_x] = values[edge]
    if frame_cache is None:
        frame_cache = FrameCache()
    for cell,ids in enumerate(frames):
        cancel()
        current = dict(images)
        for layer in prepared:
            if layer.get("animation"):
                key = ids[layer["layerId"]]
                layer["imageHash"] = key
                if key not in current:
                    current[key] = frame_cache.read(key, baker)
        rgb, glow, material = baker.evaluate(xyz,directions,bary,0,part,prepared,current,original=(base,params),stock_uv=uv,
                                             prepared_brushes=brushes,color_coverage=used,animated_slots=slots,
                                             animation_hits=animation_hits)
        if not moving:
            glow = glow[None]
        if lit:
            used |= np.any(glow>0,axis=(0,2))
        left,top = (cell % cols) * width,(cell // cols) * height
        write(base_map[top:top+height,left:left+width], rgb)
        if share_mra:
            values = np.asarray(material,dtype=np.float32)
            if cell == 0:
                first_material = values
                write(mra_map, values)
            elif not np.array_equal(values,first_material):
                shared = mra_map
                mra_map = np.ones((*shape,4),np.float32)
                for prev in range(cell):
                    py,px = divmod(prev,cols)
                    mra_map[py*height:(py+1)*height,px*width:(px+1)*width] = shared
                share_mra = False
        if not share_mra:
            write(mra_map[top:top+height,left:left+width], material)
        if not lit:
            continue
        first = 1 if moving and not static else 0
        for index in range(first,len(glow)):
            offset = index - first
            x0 = left + (offset%nx)*shape[1]
            y0 = top + (offset//nx)*shape[0]
            tile = light_map[y0:y0+height,x0:x0+width]
            write(tile[:,:,:3], glow[index])
            if index in phase:
                write(tile[:,:,3], phase[index])
    if whole_uv:
        untouched = set() if used.any() else set(indices)
    else:
        untouched = set(indices) - set(map(int,owners[used]))
    if part.get("ejectedCasing") and len(untouched) != len(indices):
        untouched.clear()
    if share_mra:
        recipe = (*recipe[:6],fb.tracks(recipe),"shared-mra",*recipe[8:])
    yield dict(**metadata, base=base_map, emission=light_map, parameters=mra_map,
               untouchedTriangles=untouched, flipbook=recipe, frameSide=side, flipLayers=sorted(animation_hits))

