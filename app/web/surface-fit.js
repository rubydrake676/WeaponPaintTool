import * as THREE from 'three';

// Cross sections of the exterior in the decal's tangent frame. Each station
// stores support distances at 0, 30, 60 and 90 degrees, not mesh indices.
// This lets the same drawing survive changes in tessellation and native LOD.
const ROOT3 = Math.sqrt(3) / 2, TURN = 2 - Math.sqrt(3);
const COUNT = 49, clamp = THREE.MathUtils.clamp;
const cached = new WeakMap();
const v3 = a => new THREE.Vector3(...a);

function geometry(mesh) {
  const obj = mesh.geometry, assembled = mesh.userData.assembled;
  let data = cached.get(obj);
  if (data && data.matrix.equals(assembled)) return data;
  const positions = obj.attributes.position;
  const points = new Float32Array(positions.count * 3), box = new THREE.Box3();
  const v = new THREE.Vector3();
  for (let i = 0; i < positions.count; i++) {
    v.fromBufferAttribute(positions, i).applyMatrix4(assembled);
    v.toArray(points, i * 3);
    box.expandByPoint(v);
  }
  const span = box.getSize(v).toArray().sort((a, b) => a - b);
  data = { matrix: assembled.clone(), points, box, relief: clamp(span[1] * .065, .001, .012) };
  cached.set(obj, data);
  return data;
}

// A small chamfer, screw or slot under the cursor shouldn't steer the whole
// picture. Vote by nearby area, limiting the weight of very large triangles.
function stableNormal(data, origin, hitNormal, view) {
  const { points, relief } = data, radius = relief * 1.6;
  const tri = new THREE.Triangle(), n = new THREE.Vector3(), near = new THREE.Vector3();
  const clusters = [];
  for (let i = 0; i < points.length; i += 9) {
    tri.a.fromArray(points, i); tri.b.fromArray(points, i + 3); tri.c.fromArray(points, i + 6);
    tri.closestPointToPoint(origin, near);
    const r = near.distanceToSquared(origin) / (radius * radius);
    if (r >= 1) continue;
    tri.getNormal(n);
    if (n.dot(view) < .025) continue;
    const align = n.dot(hitNormal);
    if (align < -.1) continue;
    const weight = Math.min(tri.getArea(), radius * radius * .55) * (1 - r) ** 2 *
      (.35 + Math.max(0, align) ** 4) * (.55 + .45 * n.dot(view));
    if (!(weight > 0)) continue;
    let group = clusters.find(c => c.direction.dot(n) > .95);
    if (!group) {
      group = { direction: n.clone(), sum: new THREE.Vector3(), weight: 0 };
      clusters.push(group);
    }
    group.sum.addScaledVector(n, weight);
    group.weight += weight;
  }
  const best = clusters.sort((a, b) => b.weight - a.weight)[0];
  if (!best) return hitNormal.clone();
  const normal = best.sum.normalize();
  // Avoid slowly accumulating roll as the cursor crosses tiny bevels.
  for (const axis of ['x', 'y', 'z']) {
    if (Math.abs(normal[axis]) > .998) {
      const sign = Math.sign(normal[axis]);
      normal.set(0, 0, 0)[axis] = sign;
      break;
    }
  }
  return normal;
}

export function tangentBasis(normal, up, previous) {
  let u;
  if (previous && v3(previous.normal).dot(normal) > -.92) {
    u = v3(previous.u).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(v3(previous.normal), normal));
    u.addScaledVector(normal, -u.dot(normal));
  } else {
    u = up.clone().cross(normal);
  }
  if (u.lengthSq() < .0001) u.set(1, 0, 0).addScaledVector(normal, -normal.x);
  if (u.lengthSq() < .0001) u.set(0, 1, 0).addScaledVector(normal, -normal.y);
  u.normalize();
  return { u, v: normal.clone().cross(u).normalize(), normal };
}

function measureSections(xyz, axis, limits, relief, mode) {
  const local = mode !== 'housing', overlap = mode === 'assembly';
  const other = 1 - axis, lo = limits[other], hi = limits[other + 2];
  const span = hi - lo, stations = 2 * COUNT - 1;
  const rows = new Float64Array(stations * 8).fill(-Infinity);
  const samples = local && Array.from({ length: stations }, () => []);
  function sample(index, value, depth, facing) {
    if (local) {
      samples[index].push(value, depth, facing);
      const k = index * 8;
      rows[k + 3] = Math.max(rows[k + 3], value);
      rows[k + 7] = Math.max(rows[k + 7], -value);
      return;
    }
    for (let sign = 1, k = index * 8; sign >= -1; sign -= 2, k += 4) {
      const s = sign * value;
      rows[k] = Math.max(rows[k], depth);
      rows[k + 1] = Math.max(rows[k + 1], .5 * s + ROOT3 * depth);
      rows[k + 2] = Math.max(rows[k + 2], ROOT3 * s + .5 * depth);
      rows[k + 3] = Math.max(rows[k + 3], s);
    }
  }
  // Intersect triangle edges, including on long sparsely tessellated panels.
  for (let i = 0; i < xyz.length; i += 9) {
    let facing = 0;
    if (overlap) {
      const ax = xyz[i + 3] - xyz[i], ay = xyz[i + 4] - xyz[i + 1], az = xyz[i + 5] - xyz[i + 2];
      const bx = xyz[i + 6] - xyz[i], by = xyz[i + 7] - xyz[i + 1], bz = xyz[i + 8] - xyz[i + 2];
      const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      // Near-tangent strips on a round shoulder are part of the turn.
      // Only a front panel can stop the fold at a second depth.
      facing = Number(nz > 0 && nz * nz > .16 * (nx * nx + ny * ny + nz * nz));
    }
    for (let e = 0; e < 3; e++) {
      const a = i + e * 3, b = i + (e + 1) % 3 * 3;
      const start = (xyz[a + other] - lo) / span * (stations - 1);
      const end = (xyz[b + other] - lo) / span * (stations - 1);
      if (Math.abs(end - start) < 1e-7) continue;
      const left = Math.max(0, Math.ceil(Math.min(start, end) - 1e-6));
      const right = Math.min(stations - 1, Math.floor(Math.max(start, end) + 1e-6));
      for (let k = left; k <= right; k++) {
        const t = (k - start) / (end - start);
        sample(k, xyz[a + axis] + t * (xyz[b + axis] - xyz[a + axis]),
          xyz[a + 2] + t * (xyz[b + 2] - xyz[a + 2]), facing);
      }
    }
  }
  // A section through a grip can also intersect the magazine, a sling or
  // a distant stock. Support the turn only with points near this edge.
  // Keeping the two ends independent also avoids coupling opposite bevels.
  if (local) {
    const band = clamp(.45 * relief, .002, .005);
    const shoulder = overlap ? band : clamp(1.5 * relief, .003, .018);
    for (let i = 0; i < stations; i++) {
      const line = samples[i];
      for (let sign = 1, k = i * 8; sign >= -1; sign -= 2, k += 4) {
        // When two overlapping panels end at the same silhouette, the
        // recessed front is still a front, not a continuation of the side.
        // Winding is used only while measuring the common guide. Both
        // triangles at any seam still evaluate the same position-only UV.
        let cap = .18 * relief;
        if (overlap) {
          for (let j = 0; j < line.length; j += 3) {
            if (line[j + 2] && sign * line[j] >= rows[k + 3] - 1.5 * band)
              cap = Math.min(cap, line[j + 1] + .45 * relief);
          }
        }
        for (let j = 0; j < line.length; j += 3) {
          const s = sign * line[j], depth = Math.min(cap, line[j + 1]);
          if (s < rows[k + 3] - shoulder) continue;
          rows[k] = Math.max(rows[k], depth);
          rows[k + 1] = Math.max(rows[k + 1], .5 * s + ROOT3 * depth);
          rows[k + 2] = Math.max(rows[k + 2], ROOT3 * s + .5 * depth);
        }
      }
    }
  }
  const radius = clamp(Math.round(relief * 1.3 * (stations - 1) / span), 2, 8);
  const result = [];
  for (let wing = 0; wing < 2; wing++) {
    for (let k = 0; k < stations; k += 2) {
      const available = [];
      for (let j = Math.max(0, k - radius); j <= Math.min(stations - 1, k + radius); j++) {
        if (Number.isFinite(rows[j * 8])) available.push(j * 8 + wing * 4);
      }
      if (!available.length) {
        // No surface in a gap. Keep the edge out of reach of nearby details.
        const s = (wing ? -limits[axis] : limits[axis + 2]) + relief;
        result.push(0, s * .5, s * ROOT3, s);
      } else if (local) {
        // Median offsets relative to the edge, not unrelated absolute
        // supports from opposite sides of a large step in the silhouette.
        available.sort((a, b) => rows[a + 3] - rows[b + 3]);
        // Include the neighbouring half stations at an abrupt transition.
        const adjacent = available.filter(i => Math.abs(Math.floor(i / 8) - k) <= 1);
        const edge = Math.max(rows[available[Math.floor(available.length / 2)] + 3],
          ...adjacent.map(i => rows[i + 3]));
        const near = available.filter(i => Math.abs(rows[i + 3] - edge) <= .4 * relief);
        for (const [j, slope] of [0, .5, ROOT3].entries()) {
          const values = near.map(i => rows[i + j] - slope * rows[i + 3]).sort((a, b) => a - b);
          result.push(values[Math.floor((values.length - 1) / 2)] + slope * edge);
        }
        result.push(edge);
      } else {
        for (let j = 0; j < 4; j++) {
          const values = available.map(offset => rows[offset + j]).sort((a, b) => a - b);
          result.push(values[Math.floor((values.length - 1) * .5)]);
        }
      }
    }
  }
  return result;
}

// The housing, its rail and its knobs are a single drawing surface. A
// section through a knob must not move the fold on the entire tube. Estimate
// the usual front support along its length and limit only the *guide* to it.
// The vertices themselves (including the knob) still receive the artwork.
function housingProfiles(xyz, range, relief) {
  const vertical = measureSections(xyz, 1, range, relief, 'housing');
  const depths = Array.from({ length: COUNT }, (_, i) => vertical[i * 4]).sort((a, b) => a - b);
  const cap = depths[Math.floor(COUNT / 2)] + .25 * relief;
  for (let i = 2; i < xyz.length; i += 3) xyz[i] = Math.min(xyz[i], cap);
  const rows = measureSections(xyz, 1, range, relief, 'housing');
  const result = [];
  // Use the actual ends of the housing. Openings in the mount aren't ends.
  for (const edge of [range[2], -range[0]]) {
    for (let i = 0; i < COUNT; i++) result.push(cap, .5 * edge + ROOT3 * cap, ROOT3 * edge + .5 * cap, edge);
  }
  for (let i = 0; i < rows.length; i++) {
    const station = Math.floor(i / 4) % COUNT;
    result.push(.5 * rows[i] + .25 * rows[station ? i - 4 : i] + .25 * rows[station < COUNT - 1 ? i + 4 : i]);
  }
  return result;
}

function selectionKey(meshes) {
  return meshes.map(m => m.userData.part?.instanceId || '').sort().join('|');
}

// A single mesh can contain a butt pad, stock, strap loop and cheek rest.
// The silhouette alone cannot tell which of them hides the others. Rasterize
// the first surface in the decal frame once, independent of the live camera.
// The compact depth field travels with the drawing across native LODs.
function frontDepth(xyz, range, relief, back, front) {
  const dx = range[2] - range[0], dy = range[3] - range[1];
  const pitch = Math.max(.0012, Math.max(dx, dy) / 160);
  const width = Math.max(16, Math.ceil(dx / pitch));
  const height = Math.max(16, Math.ceil(dy / pitch));
  // Resolve narrow slots across long assemblies in the temporary buffer.
  // Keep the saved grid small even when the two axes differ greatly.
  const samples = (span, size) => Math.max(3, Math.min(Math.floor(800 / size), Math.ceil(span / size / .00016)));
  const nx = samples(dx, width), ny = samples(dy, height);
  const stride = nx * width + 1, sx = nx * width / dx, sy = ny * height / dy;
  const z = new Float32Array(stride * (ny * height + 1)).fill(back);
  for (let i = 0; i < xyz.length; i += 9) {
    const x = (xyz[i] - range[0]) * sx, y = (xyz[i+1] - range[1]) * sy;
    const ax = (xyz[i+3] - xyz[i]) * sx, ay = (xyz[i+4] - xyz[i+1]) * sy;
    const bx = (xyz[i+6] - xyz[i]) * sx, by = (xyz[i+7] - xyz[i+1]) * sy;
    const det = ax * by - ay * bx;
    if (det <= 1e-10) continue;
    const x0 = Math.max(0, Math.ceil(x + Math.min(0, ax, bx)));
    const x1 = Math.min(nx * width, Math.floor(x + Math.max(0, ax, bx)));
    const y0 = Math.max(0, Math.ceil(y + Math.min(0, ay, by)));
    const y1 = Math.min(ny * height, Math.floor(y + Math.max(0, ay, by)));
    const az = xyz[i+5] - xyz[i+2], bz = xyz[i+8] - xyz[i+2];
    for (let row = y0; row <= y1; row++) {
      for (let col = x0; col <= x1; col++) {
        const a = ((col-x) * by - (row-y) * bx) / det;
        const b = ((row-y) * ax - (col-x) * ay) / det;
        if (a < -1e-6 || b < -1e-6 || a + b > 1.000001) continue;
        const k = row * stride + col;
        z[k] = Math.max(z[k], xyz[i+2] + a * az + b * bz);
      }
    }
  }
  // Require the entire cell and a small border to be occluded. Preserve
  // visible seams, recessed details and registration across mesh LODs.
  const margin = clamp(3 * relief, .006, .015);
  const px = Math.ceil(nx / 3), py = Math.ceil(ny / 3);
  const values = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) for (let col = 0; col < width; col++) {
    const x0 = Math.max(0, col * nx - px), x1 = Math.min(width * nx, (col+1) * nx + px);
    const y0 = Math.max(0, row * ny - py), y1 = Math.min(height * ny, (row+1) * ny + py);
    let nearest = front;
    for (let y = y0; y <= y1 && nearest > back; y++) {
      const end = y * stride + x1;
      for (let i = y * stride + x0; i <= end; i++) nearest = Math.min(nearest, z[i]);
    }
    const floor = Math.min(0, nearest) - margin;
    values[row * width + col] = Math.max(0, Math.floor(255 * (floor - back) / (front - back)));
  }
  return { width, height, cells: btoa(String.fromCharCode(...values)) };
}

const decodedDepth = new WeakMap();
export function depthBytes(depth) {
  let data = decodedDepth.get(depth);
  if (!data) {
    data = Uint8Array.from(atob(depth.cells), ch => ch.charCodeAt(0));
    decodedDepth.set(depth, data);
  }
  return data;
}

function hiddenSurface(fit, x, y, z, travel) {
  if (!fit.depth || z >= 0) return false;
  const { width, height } = fit.depth;
  const [l, b, r, t] = fit.range;
  const col = clamp(Math.floor((x - l) * width / (r - l)), 0, width - 1);
  const row = clamp(Math.floor((y - b) * height / (t - b)), 0, height - 1);
  const fraction = depthBytes(fit.depth)[row * width + col] / 255;
  const floor = fraction * (fit.frontLimit + fit.reach) - fit.reach;
  // A real turn spends image length as it goes around the edge. A hidden
  // second surface would reuse the same texels at a much greater depth.
  return z + travel < floor;
}

export function measureSurface(mesh, origin, { u, v, normal }, meshes = [mesh]) {
  const parts = meshes.map(geometry);
  const relief = Math.max(...parts.map(part => part.relief));
  const xyz = new Float64Array(parts.reduce((sum, part) => sum + part.points.length, 0));
  let loX = 0, hiX = 0, loY = 0, hiY = 0, back = 0, front = 0;
  let i = 0;
  for (const { points } of parts) for (let j = 0; j < points.length; j += 3, i += 3) {
    const x = points[j] - origin.x, y = points[j + 1] - origin.y, z = points[j + 2] - origin.z;
    const a = xyz[i] = x * u.x + y * u.y + z * u.z;
    const b = xyz[i + 1] = x * v.x + y * v.y + z * v.z;
    const d = xyz[i + 2] = x * normal.x + y * normal.y + z * normal.z;
    loX = Math.min(loX, a); hiX = Math.max(hiX, a);
    loY = Math.min(loY, b); hiY = Math.max(hiY, b);
    back = Math.min(back, d);
    front = Math.max(front, d);
  }
  const range = [loX, loY, Math.max(loX + .0001, hiX), Math.max(loY + .0001, hiY)];
  const housing = parts.length === 1 && mesh.userData.part?.role === 'optic' && !mesh.userData.part.componentId?.startsWith('iron_');
  const mode = parts.length > 1 ? 'assembly' : 'body';
  const profiles = housing ? housingProfiles(xyz, range, relief) :
    [...measureSections(xyz, 0, range, relief, mode), ...measureSections(xyz, 1, range, relief, mode)];
  // Keep the reach of a body fold, but stop at the far wall of a tube.
  const reach = parts.length > 1 ? Math.max(relief, -back + .0003) :
    housing ? Math.max(relief * 3.6, -(back + front) * .5 + relief * .8) :
    clamp(-back + .0003, relief, Math.max(.04, 12 * relief));
  // Keep smoothing broad while measuring but confine the actual bend to
  // a narrow rim on a body panel. Tubular housings retain their roundover.
  return { range, profiles: profiles.map(x => Math.round(x * 1e6) * 1e-6),
    relief: housing ? relief : relief * .2, reach, frontLimit: front + .0003,
    sectionVersion: 3, selection: selectionKey(meshes), housing,
    ...(!housing && { depth: frontDepth(xyz, range, relief, -reach, front + .0003) }) };
}

export function fitSurface(mesh, local, faceNormal, view, up, previous = null, fromView = false, eyeOffset = null, meshes = [mesh]) {
  const origin = local.clone().applyMatrix4(mesh.userData.assembled);
  const hit = faceNormal.clone().applyNormalMatrix(new THREE.Matrix3().getNormalMatrix(mesh.userData.assembled));
  if (hit.dot(view) < 0) hit.negate();
  const housing = mesh.userData.part?.role === 'optic';
  // Use the broad side facing the user. A click on one small sloping step
  // must not tip the whole image. Keep explicit view alignment exact.
  const normal = fromView || housing ? view.clone() : stableNormal(geometry(mesh), origin, hit, view);
  if (!fromView) {
    // Remove foreshortening along the tube in a three-quarter side view.
    if (housing && Math.abs(normal.x) < .7) {
      normal.x = 0;
      normal.normalize();
    }
    for (const axis of ['y', 'z', 'x']) {
      const aim = housing ? normal : view;
      if (Math.abs(aim[axis]) > .92 && hit[axis] * Math.sign(aim[axis]) >= -.15) {
        const sign = Math.sign(aim[axis]);
        normal.set(0, 0, 0)[axis] = sign;
        break;
      }
    }
    if (normal.dot(hit) < -.15) normal.copy(view);
  }
  const basis = tangentBasis(normal, up, previous);
  const fit = measureSurface(mesh, origin, basis, meshes);
  // Freeze the placement perspective in the part's frame. This registers
  // recessed panels with the surrounding skin even at close zoom. Viewing
  // the part later must never change the paint. Oblique turns use arc length.
  if (eyeOffset && normal.dot(eyeOffset) > .92 * eyeOffset.length()) {
    fit.eye = [basis.u, basis.v, normal].map(axis => axis.dot(eyeOffset));
  }
  return { type: 'surface', origin: origin.toArray(), normal: normal.toArray(),
    u: basis.u.toArray(), v: basis.v.toArray(), fit, wrap: false };
}

export function upgradeSurfaceFit(mesh, layer, meshes = [mesh]) {
  const p = layer.projection;
  if (!mesh || !meshes.includes(mesh) || !layer.anchor?.assembledTransform || p.type !== 'surface' ||
      (p.fit?.frontLimit != null && p.fit.sectionVersion === 3 && p.fit.selection === selectionKey(meshes))) return;
  const anchor = layer.anchor;
  const delta = mesh.userData.assembled.clone().multiply(new THREE.Matrix4().set(...anchor.assembledTransform.flat()).invert());
  const origin = v3(p.origin).applyMatrix4(delta);
  const basis = Object.fromEntries(['normal', 'u', 'v'].map(k => [k, v3(p[k]).transformDirection(delta)]));
  // A click on a bevel could previously tip a lateral projection by 45°.
  // Transport its roll back to the broad side. Never reorient a custom view.
  if (p.fit?.frontLimit == null && mesh.userData.part.role === 'optic' && !p.fromView &&
      Math.abs(basis.normal.y) >= .6 && Math.abs(basis.normal.x) < .45) {
    const normal = new THREE.Vector3(0, Math.sign(basis.normal.y), 0);
    Object.assign(basis, tangentBasis(normal, basis.v, { normal: basis.normal.toArray(), u: basis.u.toArray() }));
  }
  const previous = p.fit;
  p.fit = measureSurface(mesh, origin, basis, meshes);
  if (previous?.eye) p.fit.eye = previous.eye;
  // Keep the same image pixel under the anchor when correcting an old
  // false fold. Preserve any deliberate translation, scale, crop and roll.
  if (previous?.frontLimit != null && layer.placement) {
    const pivot = fit => surfaceUV(fit, 0, 0, 0, 0, 0, 1);
    const shift = pivot(p.fit).sub(pivot(previous));
    for (const key of ['x', 'y']) layer.placement[key] = (layer.placement[key] || 0) + shift[key];
  }
  p.origin = origin.toArray();
  for (const k of ['normal', 'u', 'v']) p[k] = basis[k].toArray();
  anchor.assembledTransform = structuredClone(mesh.userData.part.assembledTransform);
}

function section(fit, id, at) {
  const j = id < 2 ? 1 : 0;
  const t = clamp((at - fit.range[j]) / (fit.range[j + 2] - fit.range[j]), 0, 1) * (COUNT - 1);
  const k = Math.min(COUNT - 2, Math.floor(t)), base = 4 * (id * COUNT + k);
  return [0, 1, 2, 3].map(i => THREE.MathUtils.lerp(fit.profiles[base + i], fit.profiles[base + i + 4], t - k));
}

// Translation between successive tangent lines is (h0+h1)*tan(turn/2).
// Their coordinates therefore agree on the shared edge, including chamfers.
function profileMap(h) {
  const offsets = [0];
  for (let j = 1; j < 4; j++) offsets.push(offsets[j - 1] + TURN * (h[j - 1] + h[j]));
  return offsets;
}

// Blend planar detail into an unfolded edge using position only. The loss
// is the distance saved by rounding a right angle. Both triangles at a seam
// get exactly the same coordinates even when their normals disagree.
function edgeBend(h, s, z, relief, falloff = null) {
  const loss = Math.max(0, h[0] + h[3] - TURN * (h[0] + 2 * (h[1] + h[2]) + h[3]));
  const weight = THREE.MathUtils.smoothstep(s - h[3], -relief - 1.5 * loss, 0);
  if (falloff) falloff.flat = Math.min(falloff.flat, 1 - weight);
  const depth = Math.max(0, h[0] - z);
  return weight * depth * depth / (depth + 1.5 * loss + 1e-8);
}

export function surfaceUV(fit, x, y, z, nx, ny, nz) {
  if (fit.frontLimit != null) {
    if (nz < -.2 || z < -fit.reach || z > fit.frontLimit) return null;
    const falloff = { flat: 1 };
    const bend = (id, s, at) => edgeBend(section(fit, id, at), s, z, fit.relief, falloff);
    const uv = new THREE.Vector2(x + bend(0, x, y) - bend(1, -x, y), y + bend(2, y, x) - bend(3, -y, x));
    if (hiddenSurface(fit, x, y, z, Math.max(Math.abs(uv.x - x), Math.abs(uv.y - y)))) return null;
    if (fit.eye) {
      const [ex, ey, ez] = fit.eye;
      const k = falloff.flat * clamp(z / Math.max(ez - z, .001), -.25, .25);
      uv.x += (x - ex) * k;
      uv.y += (y - ey) * k;
    }
    return uv;
  }
  const across = Math.abs(nx) > Math.abs(ny);
  const side = across ? nx : ny, sign = side < 0 ? -1 : 1;
  const s = sign * (across ? x : y);
  const h = section(fit, (across ? 0 : 2) + Number(side < 0), across ? y : x);
  const distances = [z - h[0], .5 * s + ROOT3 * z - h[1], ROOT3 * s + .5 * z - h[2], s - h[3]];
  const align = [nz, .5 * Math.abs(side) + ROOT3 * nz, ROOT3 * Math.abs(side) + .5 * nz, Math.abs(side)];
  let j = 0;
  if (nz < .9) {
    for (let k = 1; k <= 3; k++) {
      if (distances[k] + fit.relief * align[k] > distances[j] + fit.relief * align[j]) j = k;
    }
  }
  if (nz < -.2 || align[j] < .44 || z < -fit.reach || z > 1.6 * fit.relief ||
      Math.abs(distances[j]) > 1.65 * fit.relief) return null;
  const q = [s, ROOT3 * s - .5 * z, .5 * s - ROOT3 * z, -z][j] + profileMap(h)[j];
  return new THREE.Vector2(across ? sign * q : x, across ? y : sign * q);
}

// A single pair of sections through the artwork centre keeps the four
// handles usable over stepped geometry. The texture itself still samples
// each individual section, including the transitions between them.
export function guideSections(fit, x, y) {
  return [0, 1, 2, 3].map(id => {
    const h = section(fit, id, id < 2 ? y : x);
    return { h, b: profileMap(h) };
  });
}

// Invert the same continuous mapping on the support polygon. A single
// section through the centre prevents handles jumping at rail openings.
function edgeGuide(h, distance, fit, hidden) {
  const edge = Math.max(0, h[3]);
  const front = s => Math.min(h[0], (h[1] - .5 * s) / ROOT3, 2 * (h[2] - ROOT3 * s));
  const bend = (s, z) => s + edgeBend(h, s, z, fit.relief);
  const end = Math.max(-fit.reach, front(edge));
  const past = distance > bend(edge, end);
  if (past && hidden) return [edge, end];
  let lo = past ? -fit.reach : 0, hi = past ? end : edge;
  for (let i = 0; i < 16; i++) {
    const mid = (lo + hi) / 2;
    if (past ? bend(edge, mid) > distance : bend(mid, front(mid)) < distance) lo = mid;
    else hi = mid;
  }
  return past ? [edge, hi] : [hi, Math.max(-fit.reach, front(hi))];
}

export function surfacePoint(fit, x, y, guides = guideSections(fit, x, y), eye = null) {
  const result = new THREE.Vector3(x, y, 0);
  // Face-on, show the full image box even where it extends into air.
  // A silhouette through the centre of a slanted grip can miss its ends.
  if (fit.sectionVersion >= 2 && !fit.housing && eye?.z > .88) return result;
  for (let axis = 0; axis < 2; axis++) {
    const s = axis === 0 ? x : y, sign = s < 0 ? -1 : 1;
    const { h, b } = guides[2 * axis + Number(s < 0)];
    if (fit.frontLimit != null) {
      // A station may describe a distant end on a different level. It
      // cannot move the centre or an entire half of the selection box.
      const weight = fit.depth ? THREE.MathUtils.smoothstep(Math.abs(s) - h[3], -fit.relief, 0) *
        (1 - THREE.MathUtils.smoothstep(-h[0], 2 * fit.relief, 4 * fit.relief)) : 1;
      if (!weight) continue;
      const hidden = eye && eye.z > .05 && sign * eye.getComponent(axis) <= .035;
      const [pos, z] = edgeGuide(h, Math.abs(s), fit, hidden);
      result.setComponent(axis, THREE.MathUtils.lerp(s, sign * pos, weight));
      result.z = Math.min(result.z, z * weight);
      continue;
    }
    for (let j = 1; j <= 3; j++) {
      const start = b[j - 1] + 2 * (h[j] - ROOT3 * h[j - 1]);
      if (Math.abs(s) <= start) break;
      const sin = [0, .5, ROOT3, 1][j], cos = [1, ROOT3, .5, 0][j];
      // Keep handles at the silhouette if the artwork continues out of sight.
      const hidden = eye && eye.z > .05 && cos * eye.z + sign * sin * eye.getComponent(axis) <= .035;
      const d = (hidden ? start : Math.abs(s)) - b[j];
      const z = h[j] * cos - d * sin;
      result.z = Math.max(-fit.reach, Math.min(result.z, z));
      result.setComponent(axis, sign * (h[j] * sin + d * cos));
      if (hidden) break;
    }
  }
  return result;
}

export const PROFILE_COUNT = COUNT;
