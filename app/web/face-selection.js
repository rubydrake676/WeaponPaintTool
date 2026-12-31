// The preview is a triangle soup. Weld only the adjacency keys, never the
// render buffers. UV seams and split vertex normals must not split a panel.
const topology = new WeakMap();

function faceDot(normals, i, j) {
  const a = i * 3, b = j * 3;
  return normals[a] * normals[b] + normals[a + 1] * normals[b + 1] + normals[a + 2] * normals[b + 2];
}

function buildGraph(positions) {
  const count = positions.length / 9;
  const vertices = new Map(), points = [], edges = new Map();
  const neighbours = Array.from({ length: count }, () => []);
  const normals = new Float64Array(count * 3);
  function vertex(i) {
    const p = [0, 1, 2].map(j => Math.round(positions[i + j] * 1e6));
    const key = p.join(',');
    if (!vertices.has(key)) {
      vertices.set(key, points.length);
      points.push(i);
    }
    return vertices.get(key);
  }
  const edgeKey = (a, b) => a < b ? a + '/' + b : b + '/' + a;
  for (let face = 0; face < count; face++) {
    const i = face * 9;
    const ax = positions[i + 3] - positions[i], ay = positions[i + 4] - positions[i + 1], az = positions[i + 5] - positions[i + 2];
    const bx = positions[i + 6] - positions[i], by = positions[i + 7] - positions[i + 1], bz = positions[i + 8] - positions[i + 2];
    const x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx;
    const length = Math.hypot(x, y, z);
    if (length < 1e-12) continue;
    const ids = [vertex(i), vertex(i + 3), vertex(i + 6)];
    if (new Set(ids).size < 3) continue;
    normals.set([x / length, y / length, z / length], 3 * face);
    for (let j = 0; j < 3; j++) {
      const a = ids[j], b = ids[(j + 1) % 3], key = edgeKey(a, b);
      if (!edges.has(key)) edges.set(key, { a, b, faces: [] });
      edges.get(key).faces.push(face);
    }
  }
  function join(a, b) {
    neighbours[a].push(b);
    neighbours[b].push(a);
  }
  const incoming = new Map();
  for (const edge of edges.values()) {
    const { b, faces } = edge;
    if (faces.length === 2) join(faces[0], faces[1]);
    if (faces.length !== 1) continue;
    if (!incoming.has(b)) incoming.set(b, []);
    incoming.get(b).push(edge);
  }
  // A -> B can be shared with B -> M -> A. Check the actual split point
  // before rounding. A rounded midpoint can miss even a 50/50 split.
  // Only bridge a split across one flat surface, never over a bevel.
  const flat = Math.cos(Math.PI / 180);
  function interiorPoint(a, b, m) {
    const i = points[a], j = points[b], k = points[m];
    const x = positions[j] - positions[i], y = positions[j+1] - positions[i+1], z = positions[j+2] - positions[i+2];
    const u = positions[k] - positions[i], v = positions[k+1] - positions[i+1], w = positions[k+2] - positions[i+2];
    const length2 = x*x + y*y + z*z;
    const t = (u*x + v*y + w*z) / length2;
    // Both subedges must exceed a weld cell. Reject gaps and near-end slivers.
    if (t <= 0 || t >= 1 || Math.min(t, 1 - t) ** 2 * length2 < 1e-12) return false;
    return (u-t*x)**2 + (v-t*y)**2 + (w-t*z)**2 <= (2.5e-7)**2;
  }
  for (const { a, b, faces } of edges.values()) {
    if (faces.length !== 1) continue;
    let bridge;
    for (const left of incoming.get(a) || []) {
      const mid = left.a;
      if (mid === b || left.faces[0] === faces[0]) continue;
      const right = edges.get(edgeKey(b, mid));
      if (right?.faces.length !== 1 || right.a !== b || right.faces[0] === left.faces[0] ||
          right.faces[0] === faces[0] || !interiorPoint(a, b, mid)) continue;
      if (faceDot(normals, faces[0], left.faces[0]) < flat ||
          faceDot(normals, faces[0], right.faces[0]) < flat) continue;
      // Ambiguous or overlapping branches must not leak into another shell.
      if (bridge) { bridge = null; break; }
      bridge = [left.faces[0], right.faces[0]];
    }
    if (bridge) for (const face of bridge) join(faces[0], face);
  }
  return { normals, neighbours };
}

export function panelFaces(positions, seed, degrees = 24, blocked) {
  if (!topology.has(positions)) topology.set(positions, buildGraph(positions));
  const { normals, neighbours } = topology.get(positions);
  if (!neighbours[seed] || blocked?.has(seed) || faceDot(normals, seed, seed) < .99) return [];
  const cosine = Math.cos(degrees * Math.PI / 180);
  const crease = Math.cos(degrees * (2 / 3) * Math.PI / 180);
  const result = new Set([seed]);
  for (const current of result) {
    for (const next of neighbours[current]) {
      // Limit both a single crease and the accumulated turn around a tube.
      if (!result.has(next) && !blocked?.has(next) && faceDot(normals, seed, next) >= cosine &&
          faceDot(normals, current, next) >= crease) result.add(next);
    }
  }
  return [...result].sort((a, b) => a - b);
}

export function changeFaces(selection, id, faces, operation) {
  const next = operation === 'replace' ? {} : { ...selection };
  const selected = new Set(next[id]);
  for (const face of faces) {
    if (operation === 'remove') selected.delete(face);
    else selected.add(face);
  }
  if (selected.size) next[id] = [...selected].sort((a, b) => a - b);
  else delete next[id];
  return next;
}

export function faceMask(coverage, meshes) {
  const coverageSources = {};
  for (const id of Object.keys(coverage)) {
    if (!meshes.has(id)) throw new Error('部分选面未装配，请装配原部件或替换选区');
    const { unitId, count } = meshes.get(id).userData.part;
    coverageSources[id] = { unitId, count };
  }
  return { coverageMode: 'faces', coverage, coverageSources };
}

export function facesForPart(layer, part) {
  const id = part.paintSourceId || part.instanceId;
  const source = layer.coverageSources?.[id];
  return layer.coverageMode === 'faces' && source && source.unitId === part.unitId && source.count === part.count && !layer.migrationPending
    ? layer.coverage?.[id] || [] : [];
}

export function containsFace(layer, part, face) {
  if (layer.coverageMode === 'faces') return facesForPart(layer, part).includes(face);
  if (layer.coverageMode !== 'quads') return true;
  return (layer.coverage?.[part.paintSourceId || part.instanceId] || []).some(id => {
    const quad = part.quads[id];
    return quad && (quad[0] === face || quad[1] === face);
  });
}
