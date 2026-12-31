import * as THREE from 'three';
import { ClipLoader, frameAt } from './flipbook.js';
import { hasBrush, lightFrame, MAX_LIGHT_REGIONS } from './emission.js';
import { PROFILE_COUNT, depthBytes } from './surface-fit.js';
import { facesForPart } from './face-selection.js';

// Match surfaceUV and the native baker before applying placement, crop or light masks.
const surfaceFunctions = `
  uniform highp sampler2D fitSections;
  uniform highp sampler2D fitDepth;
  uniform vec4 fitRange;
  uniform vec3 fitBand, fitEye;
  vec4 paintSection(int row, float at) {
    vec2 range = row < 2 ? fitRange.yw : fitRange.xz;
    float station = clamp((at - range.x) / (range.y - range.x), 0., 1.) * ${PROFILE_COUNT - 1}.;
    int cell = min(int(station), ${PROFILE_COUNT - 2});
    return mix(texelFetch(fitSections, ivec2(cell,row), 0), texelFetch(fitSections, ivec2(cell+1,row), 0), station-float(cell));
  }
  vec2 edgeBend(vec4 h, float s, float z) {
    float loss = max(0., h.x + h.w - .267949192431123 * (h.x + 2.*(h.y + h.z) + h.w));
    float weight = smoothstep(-fitBand.x - 1.5 * loss, 0., s - h.w);
    float depth = max(0., h.x - z);
    return vec2(weight * depth * depth / (depth + 1.5 * loss + 1e-8), weight);
  }
`;
const surfaceMapping = `
  vec3 fn = vec3(dot(paintSurfaceNormal, paintU), dot(paintSurfaceNormal, paintV), dot(paintSurfaceNormal, paintNormal));
  if (fn.z < -.2 || pz < -fitBand.y) discard;
  if (fitBand.z > 0.) {
    if (pz > fitBand.z) discard;
    vec2 right = edgeBend(paintSection(0,py),px,pz);
    vec2 left = edgeBend(paintSection(1,py),-px,pz);
    vec2 top = edgeBend(paintSection(2,px),py,pz);
    vec2 bottom = edgeBend(paintSection(3,px),-py,pz);
    vec2 bend = vec2(right.x - left.x, top.x - bottom.x);
    if (pz < 0.) {
      vec2 cell = (vec2(px,py) - fitRange.xy) / (fitRange.zw - fitRange.xy);
      float limit = mix(-fitBand.y, fitBand.z, texture2D(fitDepth, cell).r);
      if (pz + max(abs(bend.x), abs(bend.y)) < limit) discard;
    }
    if (fitEye.z > 0.) {
      float planar = 1. - max(max(right.y,left.y),max(top.y,bottom.y));
      bend += (vec2(px,py) - fitEye.xy) * planar * clamp(pz / max(fitEye.z - pz, .001), -.25, .25);
    }
    px += bend.x;
    py += bend.y;
  } else {
  bool across = abs(fn.x) > abs(fn.y);
  float side = across ? fn.x : fn.y;
  float direction = side < 0. ? -1. : 1.;
  float s = direction * (across ? px : py);
  int row = (across ? 0 : 2) + (side < 0. ? 1 : 0);
  vec4 h = paintSection(row, across ? py : px);
  const float k = .866025403784439;
  vec4 dist = vec4(pz, .5*s + k*pz, k*s + .5*pz, s) - h;
  vec4 alignments = vec4(fn.z, .5*abs(side) + k*fn.z, k*abs(side) + .5*fn.z, abs(side));
  vec4 score = dist + fitBand.x * alignments;
  int best = 0;
  if (fn.z < .9) {
    for (int i=1; i<4; ++i) if (score[i] > score[best]) best = i;
  }
  if (alignments[best] < .44 || pz > 1.6*fitBand.x ||
      abs(dist[best]) > 1.65*fitBand.x) discard;
  vec3 turns = .267949192431123 * (h.xyz + h.yzw);
  vec4 arc = vec4(s, k*s - .5*pz, .5*s - k*pz, -pz) +
    vec4(0., turns.x, turns.x + turns.y, turns.x + turns.y + turns.z);
  if (across) px = direction * arc[best]; else py = direction * arc[best];
  }
  pz = 0.;
`;

function projectionNormals(geometry) {
  if (geometry.attributes.paintTriangleNormal) return;
  const positions = geometry.attributes.position;
  if (!positions) return;
  const values = new Float32Array(positions.count * 3);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  for (let index = 0; index < positions.count; index += 3) {
    a.fromBufferAttribute(positions, index); b.fromBufferAttribute(positions, index + 1); c.fromBufferAttribute(positions, index + 2);
    b.sub(a).cross(c.sub(a)).normalize();
    for (let corner = 0; corner < 3; corner++) values.set(b.toArray(), (index + corner) * 3);
  }
  geometry.setAttribute('paintTriangleNormal', new THREE.BufferAttribute(values, 3));
}

// Texture content stays shared. Dragging changes projection uniforms only.
export class LiveSurfaces {
  constructor(renderer) {
    this.renderer = renderer;
    this.textures = new Map();
    this.clips = new ClipLoader(hash => this.texture(`/images/${hash}.png`, true));
    this.loadingClip = false;
    this.materials = {};
    this.overlays = new Map();
    this.pending = Promise.resolve();
  }

  async setPack(hash) {
    this.pack = hash;
    const response = await fetch(`/native-materials/${hash}/materials.json`);
    this.materials = response.ok ? await response.json() : {};
  }

  texture(url, color = false, repeat = false) {
    const key = `${url}|${color}|${repeat}`;
    if (!this.textures.has(key)) {
      const promise = new THREE.TextureLoader().loadAsync(url).then(texture => {
        texture.flipY = false;
        texture.colorSpace = color ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        texture.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
        texture.wrapS = texture.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
        return texture;
      });
      this.textures.set(key, promise);
      promise.catch(() => { if (this.textures.get(key) === promise) this.textures.delete(key); });
    }
    return this.textures.get(key);
  }

  clipProgress() {
    if (!this.loadingClip) return '';
    let complete = 0, total = 0;
    for (const job of this.clips.jobs.values()) {
      complete += job.complete;
      total += job.total;
    }
    return total ? `正在载入动图 · ${complete} / ${total} 帧` : '正在准备贴花…';
  }

  async playbackTexture(layer, frames) {
    // Keep small, frequently repeating sequences resident. For larger clips
    // share a single upload target across the meshes of this layer. A copied
    // layer can have its own clock. Never mutate the cached source texture
    // (Texture.clone also shares its Source in Three.js).
    const poster = frames[0];
    const { width, height } = poster.image;
    const repeat = layer.kind === 'baseImage';
    if (!repeat && width * height * frames.length <= 2 * 1024 * 1024) return null;
    const key = 'playback/' + layer.layerId + '/' + layer.imageHash;
    if (!this.textures.has(key)) {
      const texture = new THREE.Texture(poster.image);
      texture.colorSpace = poster.colorSpace;
      texture.flipY = poster.flipY;
      texture.anisotropy = poster.anisotropy;
      if (repeat) texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
      texture.needsUpdate = true;
      this.textures.set(key, Promise.resolve(texture));
    }
    return this.textures.get(key);
  }

  regionMasks(regions) {
    const key = 'light-masks/' + regions.map(region => region.maskHash).join('/');
    if (!this.textures.has(key)) {
      const load = Promise.all(regions.map(async region => {
        const image = new Image();
        image.src = `/images/${region.maskHash}.png`;
        await image.decode();
        return image;
      })).then(images => {
        const scale = Math.min(1, 1200 / Math.max(images[0].width, images[0].height));
        const canvas = document.createElement('canvas');
        const width = canvas.width = Math.max(1, Math.round(images[0].width * scale));
        const height = canvas.height = Math.max(1, Math.round(images[0].height * scale));
        const context = canvas.getContext('2d', { willReadFrequently: true });
        const pixels = new Uint8Array(width * height * regions.length);
        for (const [index, image] of images.entries()) {
          context.clearRect(0, 0, width, height);
          context.drawImage(image, 0, 0, width, height);
          const rgba = context.getImageData(0, 0, width, height).data;
          const offset = index * width * height;
          for (let i = 0; i < width * height; i++) pixels[offset + i] = Math.round(rgba[i * 4] * rgba[i * 4 + 3] / 255);
        }
        const texture = new THREE.DataArrayTexture(pixels, width, height, regions.length);
        texture.format = THREE.RedFormat;
        texture.minFilter = texture.magFilter = THREE.LinearFilter;
        texture.needsUpdate = true;
        return texture;
      });
      this.textures.set(key, load);
      load.catch(() => this.textures.delete(key));
    }
    return this.textures.get(key);
  }

  async nativeMaterials(part) {
    const groups = part.materialGroups || [];
    const neutral = () => new THREE.MeshStandardMaterial({ color: '#656b78', roughness: .65, metalness: .2, side: THREE.DoubleSide });
    if (!groups.length) return { materials: [neutral()], groups: [] };
    const identities = [...new Set(groups.map(group => group.previewMaterial || group.material))];
    const materials = await Promise.all(identities.map(async identity => {
      const description = this.materials[identity];
      if (!description) return neutral();
      const [base, data, normal] = await Promise.all(['base', 'mra', 'normal'].map(channel =>
        this.texture(`/native-materials/${this.pack}/${description.files[channel]}`, channel === 'base', true)));
      const material = new THREE.MeshStandardMaterial({ color: 'white', map: base,
        metalnessMap: data, roughnessMap: data, metalness: 1, roughness: 1,
        normalMap: normal, side: THREE.DoubleSide, envMapIntensity: .85 });
      material.normalScale.set(1, -1);
      material.onBeforeCompile = shader => {
        shader.fragmentShader = shader.fragmentShader.replace('metalnessFactor *= texelMetalness.b;', 'metalnessFactor *= texelMetalness.r;');
      };
      material.userData.nativeMaterial = identity;
      return material;
    }));
    return { materials, groups: groups.map(group => ({ ...group, index: identities.indexOf(group.previewMaterial || group.material) })) };
  }

  clear() {
    this.generation = (this.generation || 0) + 1;
    this.clips.retire(this.generation);
    this.loadingClip = false;
    for (const overlay of this.overlays.values()) this.remove(overlay);
    this.overlays.clear();
  }

  async prune(meshes, artworkOnly = false) {
    const generation = this.generation;
    const used = new Set();
    for (const mesh of meshes.values()) {
      for (const material of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap']) if (material[key]) used.add(material[key]);
      }
    }
    for (const overlay of this.overlays.values()) {
      if (overlay.material.map) used.add(overlay.material.map);
      for (const texture of overlay.userData.frames || []) used.add(texture);
      const mask = overlay.userData.uniforms.paintMaskTexture.value;
      if (mask) used.add(mask);
      const regions = overlay.userData.uniforms.paintRegionMasks.value;
      if (regions) used.add(regions);
    }
    for (const [url, promise] of [...this.textures]) {
      // A new assembly can be loading stock textures before it replaces the
      // old meshes. Only the completed assembly pass can retire stock assets.
      if (artworkOnly && url.startsWith('/native-materials/')) continue;
      // The original request reports a failed read. It must not prevent
      // disposal of the remaining unused frames after a fast deletion.
      const texture = await promise.catch(() => null);
      if (generation !== this.generation) return;
      if (!texture || promise !== this.textures.get(url)) continue;
      if (!used.has(texture)) { texture.dispose(); this.textures.delete(url); }
    }
  }

  remove(overlay) {
    if (overlay.userData.imageHash) this.retiredTextures = true;
    overlay.removeFromParent();
    if (overlay.userData.ownsGeometry) overlay.geometry.dispose();
    overlay.material.dispose();
    overlay.userData.uniforms.paintBrushData.value?.dispose();
    overlay.userData.uniforms.fitSections?.value?.dispose();
    overlay.userData.uniforms.fitDepth?.value?.dispose();
  }

  applies(layer, part) {
    if (layer.enabled === false) return false;
    const target = layer.target || {};
    const identity = part.paintSourceId || part.instanceId;
    if (layer.coverageMode === 'faces' && !facesForPart(layer, part).length) return false;
    if (target.excludedComponentInstanceIds?.includes(identity)) return false;
    const listed = target.componentInstanceIds || [];
    if (part.role === 'ammo') {
      return listed.includes(identity) || Boolean(target.ammoHosts?.includes(part.hostEntityId)) ||
        (target.ammoHosts == null && listed.includes(part.ammoSyncSourceId));
    }
    if ((target.scope || 'assembly') === 'assembly') {
      return (target.assemblyWeaponIds || [layer.weaponId]).includes(part.hostEntityId);
    }
    return listed.includes(identity);
  }

  geometry(mesh, layer) {
    const part = mesh.userData.part;
    // Only projected decals must avoid landing on the far wall of a tube.
    // Whole-component textures retain all housing and mounting surfaces.
    const interior = layer.imageHash && layer.kind !== 'baseImage' ?
      mesh.userData.opticInterior : mesh.userData.opticObjectives;
    if (layer.coverageMode === 'faces') {
      // A separate overlay of original triangles keeps interpolation, UVs
      // and raycast face numbers intact. Do not subdivide or recompute normals.
      const geometry = new THREE.BufferGeometry();
      const faces = facesForPart(layer, part).filter(i => !interior?.has(i));
      for (const name of ['position', 'normal', 'uv']) {
        const { array, itemSize } = mesh.geometry.attributes[name];
        const width = 3 * itemSize, data = new Float32Array(faces.length * width);
        faces.forEach((face, i) => data.set(array.subarray(face * width, (face + 1) * width), i * width));
        geometry.setAttribute(name, new THREE.BufferAttribute(data, itemSize));
      }
      return geometry;
    }
    if (layer.coverageMode !== 'quads') {
      if (!interior) return mesh.geometry;
      // Filter the overlay only. Keep the native material and picking
      // geometry intact, including on multi-part and illuminated decals.
      const geometry = mesh.geometry.clone(), indices = [];
      for (let i = 0; i < geometry.attributes.position.count; i += 3) {
        if (!interior.has(i / 3)) indices.push(i, i + 1, i + 2);
      }
      geometry.clearGroups();
      geometry.setIndex(indices);
      return geometry;
    }
    const identity = part.paintSourceId || part.instanceId;
    const source = layer.coverageSources?.[identity];
    if (source && source.unitId !== part.unitId) return new THREE.BufferGeometry();
    const position = [], normal = [], uv = [];
    const sourcePosition = mesh.geometry.attributes.position;
    const sourceNormal = mesh.geometry.attributes.normal;
    const sourceUv = mesh.geometry.attributes.uv;
    const vertex = (triangle, weights) => {
      for (const [attribute, destination] of [[sourcePosition, position], [sourceNormal, normal], [sourceUv, uv]]) {
        for (let channel = 0; channel < attribute.itemSize; channel++) {
          destination.push(weights.reduce((sum, weight, corner) => sum + weight * attribute.array[(triangle * 3 + corner) * attribute.itemSize + channel], 0));
        }
      }
    };
    for (const index of layer.coverage?.[identity] || []) {
      const quad = part.quads[index];
      if (!quad) continue;
      const [triangle, other, corner] = quad;
      if (other >= 0) {
        for (const face of [triangle, other]) {
          if (interior && interior.has(face)) continue;
          for (let i = 0; i < 3; i++) vertex(face, [0, 1, 2].map(j => Number(i === j)));
        }
      } else {
        if (interior && interior.has(triangle)) continue;
        const a = [0, 1, 2].map(i => Number(i === corner));
        const b = [0, 1, 2].map(i => i === corner || i === (corner + 1) % 3 ? .5 : 0);
        const c = [1 / 3, 1 / 3, 1 / 3];
        const d = [0, 1, 2].map(i => i === corner || i === (corner + 2) % 3 ? .5 : 0);
        for (const weights of [a, b, c, a, c, d]) vertex(triangle, weights);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
    geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    return geometry;
  }

  async create(mesh, layer, order, geometryKey) {
    const generation = this.generation;
    const frames = layer.animation ? await this.clips.request(layer.animation, generation) : null;
    if (generation !== this.generation || (layer.animation && !frames)) return null;
    const geometry = this.geometry(mesh, layer);
    projectionNormals(geometry);
    const material = new THREE.MeshStandardMaterial({ color: 'white', roughness: .65, metalness: .2,
      transparent: true, depthWrite: false, polygonOffset: true,
      polygonOffsetFactor: -1, polygonOffsetUnits: -(order + 1), side: THREE.DoubleSide,
      toneMapped: !layer.imageHash && layer.kind !== 'emission' });
    const baseImage = layer.kind === 'baseImage';
    if (layer.imageHash && !layer.animation) material.map = await this.texture(`/images/${layer.imageHash}.png`, true, baseImage);
    const playback = frames && await this.playbackTexture(layer, frames);
    if (frames) material.map = playback || frames[0];
    const regions = layer.emission?.regions;
    const brush = hasBrush(layer);
    const surface = layer.projection?.type === 'surface';
    const maskTexture = layer.imageHash && layer.emission?.maskHash ? await this.texture(`/images/${layer.emission.maskHash}.png`) : null;
    const regionMasks = regions?.length ? await this.regionMasks(regions) : null;
    const uniforms = {
      ...(surface ? { fitSections: { value: null }, fitDepth: { value: null }, fitRange: { value: new THREE.Vector4() },
        fitBand: { value: new THREE.Vector3() }, fitEye: { value: new THREE.Vector3() } } : {}),
      paintOrigin: { value: new THREE.Vector3() }, paintU: { value: new THREE.Vector3(1, 0, 0) },
      paintV: { value: new THREE.Vector3(0, 0, 1) }, paintNormal: { value: new THREE.Vector3(0, -1, 0) },
      paintSize: { value: new THREE.Vector2(1, 1) }, paintMove: { value: new THREE.Vector2() },
      paintAngle: { value: 0 }, paintDepth: { value: 1 }, paintInward: { value: 0 }, paintCutoff: { value: .001 },
      paintCrop: { value: new THREE.Vector4(0, 0, 1, 1) }, paintAssembly: { value: mesh.userData.assembled.clone() },
      paintNormalMatrix: { value: new THREE.Matrix3().getNormalMatrix(mesh.userData.assembled) },
      paintLight: { value: new THREE.Color(0) }, paintOnlyLight: { value: 0 },
      paintSweep: { value: new THREE.Vector4(0, 0, 0, 0) }, paintSweepRange: { value: new THREE.Vector2(0, 1) },
      paintRegionMasks: { value: regionMasks }, paintRegionCount: { value: regions?.length || 0 },
      paintRegionColors: { value: Array.from({ length: MAX_LIGHT_REGIONS }, () => new THREE.Color(0)) },
      paintRegionTint: { value: new Float32Array(MAX_LIGHT_REGIONS) },
      paintCylinder: { value: 0 }, paintRadius: { value: .1 },
      paintBrushData: { value: null }, paintBrushCount: { value: 0 }, paintBrushWidth: { value: 1 }, paintBrushHardness: { value: .7 },
      paintMaskTexture: { value: maskTexture }, paintHasMask: { value: Number(Boolean(maskTexture)) }
    };
    material.onBeforeCompile = shader => {
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = `varying vec3 paintPosition; varying vec3 paintSurfaceNormal; attribute vec3 paintTriangleNormal;
        uniform mat4 paintAssembly; uniform mat3 paintNormalMatrix;\n` + shader.vertexShader;
      shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
        paintPosition = (paintAssembly * vec4(position, 1.0)).xyz;
        paintSurfaceNormal = normalize(paintNormalMatrix * paintTriangleNormal);`);
      shader.fragmentShader = `varying vec3 paintPosition; varying vec3 paintSurfaceNormal;
        ${surface ? surfaceFunctions : ''}
        uniform vec3 paintOrigin, paintU, paintV, paintNormal, paintLight;
        uniform vec2 paintSize, paintMove;
        uniform float paintAngle, paintDepth, paintInward, paintCutoff, paintOnlyLight, paintCylinder, paintRadius;
        uniform sampler2D paintMaskTexture; uniform float paintHasMask;
        uniform sampler2D paintBrushData; uniform int paintBrushCount; uniform float paintBrushWidth, paintBrushHardness;
        uniform vec4 paintCrop, paintSweep; uniform vec2 paintSweepRange;
        ${regionMasks ? `uniform highp sampler2DArray paintRegionMasks; uniform int paintRegionCount;
          uniform vec3 paintRegionColors[${MAX_LIGHT_REGIONS}]; uniform float paintRegionTint[${MAX_LIGHT_REGIONS}];` : ''}\n` + shader.fragmentShader;
      if (baseImage) {
        shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>', `
          vec2 imageUv = vMapUv * paintSize;
          vec4 artwork = texture2D(map, imageUv);
          if (artwork.a < .002) discard;
          diffuseColor *= artwork;`);
      } else if (layer.imageHash) {
        shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>', `
          vec3 relative = paintPosition - paintOrigin;
          float px = dot(relative, paintU), py = dot(relative, paintV), pz = dot(relative, paintNormal);
          ${surface ? surfaceMapping : `
          if (paintCylinder > 0.5) {
            float radius = length(vec2(px, pz));
            if (radius < .000001 || dot(paintSurfaceNormal, paintU) * px + dot(paintSurfaceNormal, paintNormal) * pz <= paintCutoff * radius) discard;
            px = paintRadius * atan(px, pz);
            pz = radius - paintRadius;
          }
          else if (dot(normalize(paintSurfaceNormal), paintNormal) <= paintCutoff) discard;
          `}
          vec2 xy = vec2(px, py) - paintMove;
          if (paintCylinder > 0.5) xy.x = mod(xy.x + 3.14159265359 * paintRadius, 6.28318530718 * paintRadius) - 3.14159265359 * paintRadius;
          float ca = cos(paintAngle), sa = sin(paintAngle);
          vec2 imageUv = vec2((ca * xy.x + sa * xy.y) / paintSize.x + .5, .5 - (-sa * xy.x + ca * xy.y) / paintSize.y);
          bool outsideDepth = paintInward > .5 ? pz > .00002 || pz < -paintDepth - .00002 : abs(pz) > paintDepth;
          if (outsideDepth || any(lessThan(imageUv, vec2(0.0))) || any(greaterThan(imageUv, vec2(1.0)))) discard;
          vec4 artwork = texture2D(map, mix(paintCrop.xy, paintCrop.zw, imageUv));
          if (artwork.a < .002) discard;
          diffuseColor *= artwork;`);
      }
      if (brush) {
        shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>', `
          float brushCoverage = 0.0;
          for (int stampIndex = 0; stampIndex < paintBrushCount; stampIndex++) {
            float column = (float(stampIndex) + .5) / paintBrushWidth;
            vec4 stamp = texture2D(paintBrushData, vec2(column, .25));
            vec3 stampNormal = texture2D(paintBrushData, vec2(column, .75)).xyz;
            vec3 brushRelative = paintPosition - stamp.xyz;
            float brushDepth = dot(brushRelative, stampNormal);
            float brushDistance = length(brushRelative - stampNormal * brushDepth) / stamp.w;
            float brushAlpha = 1.0 - smoothstep(paintBrushHardness, 1.0, brushDistance);
            if (dot(normalize(paintSurfaceNormal), stampNormal) > .05 && abs(brushDepth) <= stamp.w * .5) brushCoverage = max(brushCoverage, brushAlpha);
          }
          if (brushCoverage < .002) discard;
          diffuseColor.a *= brushCoverage;`);
      }
      shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        vec3 paintGlow = paintLight;
        vec3 paintRadiance = vec3(0.0);
        if (paintSweep.y > 0.0) {
          float progress = clamp((paintPosition.x - paintSweepRange.x) / (paintSweepRange.y - paintSweepRange.x), 0.0, 1.0);
          if (paintSweep.z > 0.5) progress = 1.0 - progress;
          float distanceToHead = paintSweep.x - progress;
          paintGlow *= smoothstep(0.0, paintSweep.y * 0.2, distanceToHead)
            * (1.0 - smoothstep(paintSweep.y * 0.2, paintSweep.y, distanceToHead));
        }
        ${regionMasks ? `
          vec2 regionUv = mix(paintCrop.xy, paintCrop.zw, imageUv);
          for (int i = 0; i < ${MAX_LIGHT_REGIONS}; i++) {
            if (i >= paintRegionCount) break;
            float mask = texture(paintRegionMasks, vec3(regionUv, float(i))).r;
            vec3 tint = mix(vec3(1.0), diffuseColor.rgb, paintRegionTint[i]);
            paintRadiance += paintGlow * paintRegionColors[i] * tint * mask;
          }
        ` : `
          ${layer.imageHash ? 'if (paintHasMask > .5) { vec4 lightMask = texture2D(paintMaskTexture, mix(paintCrop.xy, paintCrop.zw, imageUv)); paintGlow *= lightMask.r * lightMask.a; }' : ''}
          paintRadiance += diffuseColor.rgb * paintGlow;
        `}`);
      shader.fragmentShader = shader.fragmentShader.replace(
        'vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;',
        `// Preserve chromaticity at high brightness on the editor's SDR display.
        float peak = max(max(paintRadiance.r, paintRadiance.g), paintRadiance.b);
        vec3 lightColor = paintRadiance / max(peak, .00001);
        float coverage = 1.0 - exp(-1.4 * peak);
        vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;
        ${baseImage ? `// Roll off bright reflections on pale artwork before SDR clipping.
        // Scale all channels together to preserve the hue, then add glow below.
        float reflectedPeak = max(max(outgoingLight.r, outgoingLight.g), outgoingLight.b);
        if (reflectedPeak > .72) {
          float excess = reflectedPeak - .72;
          outgoingLight *= (.72 + .28 * excess / (.28 + excess)) / reflectedPeak;
        }` : ''}
        ${surface ? `// Narrow polished steps can clip the entire ink to white in the
        // SDR preview. Compress reflected highlights before adding any glow.
        if (fitBand.z > 0.) {
          vec3 limit = diffuseColor.rgb * 1.15 + .04;
          vec3 reflected = min(outgoingLight, limit) + .12 * max(vec3(0.), outgoingLight - limit);
          outgoingLight = mix(diffuseColor.rgb, reflected, .55);
        }` : ''}
        if (paintOnlyLight > .5) {
          diffuseColor.a *= coverage;
          outgoingLight = lightColor;
        } else {
          outgoingLight = mix(outgoingLight, lightColor, coverage);
        }`);
    };
    material.customProgramCacheKey = () => `live-paint-${Boolean(layer.imageHash)}-${brush}-${Boolean(regionMasks)}-${surface}-${baseImage}`;
    const overlay = new THREE.Mesh(geometry, material);
    overlay.renderOrder = 1 + order;
    overlay.userData = { layerId: layer.layerId, geometryKey, uniforms, frames, playback, baseImage,
      ownsGeometry: geometry !== mesh.geometry, parentMesh: mesh, imageHash: layer.imageHash };
    return overlay;
  }

  update(overlay, layer, meshes) {
    const material = overlay.material;
    const oneSide = layer.imageHash && layer.projection?.type !== 'cylinder' && layer.projection?.wrap === false;
    const side = hasBrush(layer) || oneSide ? THREE.FrontSide : THREE.DoubleSide;
    if (material.side !== side) { material.side = side; material.needsUpdate = true; }
    material.color.set(layer.imageHash || layer.kind === 'emission' ? '#ffffff' : layer.color || '#ffffff');
    material.opacity = layer.opacity ?? 1;
    material.roughness = layer.roughness ?? .65;
    material.metalness = layer.metalness ?? .2;
    const uniforms = overlay.userData.uniforms;
    const owner = overlay.userData.parentMesh;
    const mesh = meshes.get(owner.userData.part.paintSourceId) || owner;
    uniforms.paintAssembly.value.copy(mesh.userData.assembled);
    uniforms.paintNormalMatrix.value.getNormalMatrix(mesh.userData.assembled);
    if (hasBrush(layer)) {
      const part = mesh.userData.part;
      const stamps = layer.brush.stamps.filter(stamp => stamp.unitId === part.unitId &&
        (stamp.partId === part.instanceId || stamp.additionalPartIds?.includes(part.instanceId)));
      const key = JSON.stringify(stamps);
      if (overlay.userData.brushKey !== key) {
        const width = Math.max(1, stamps.length), values = new Float32Array(width * 8);
        for (const [index, stamp] of stamps.entries()) {
          const position = new THREE.Vector3(...stamp.position).applyMatrix4(mesh.userData.assembled);
          const normal = new THREE.Vector3(...stamp.normal).applyMatrix3(new THREE.Matrix3().getNormalMatrix(mesh.userData.assembled)).normalize();
          values.set([...position.toArray(), stamp.radius], index * 4);
          values.set([...normal.toArray(), 0], (width + index) * 4);
        }
        uniforms.paintBrushData.value?.dispose();
        const texture = new THREE.DataTexture(values, width, 2, THREE.RGBAFormat, THREE.FloatType);
        texture.needsUpdate = true;
        uniforms.paintBrushData.value = texture; uniforms.paintBrushCount.value = stamps.length; uniforms.paintBrushWidth.value = width;
        overlay.userData.brushKey = key;
      }
      uniforms.paintBrushHardness.value = layer.brush.hardness ?? .7;
    }
    const projection = layer.projection;
    if (layer.kind === 'baseImage') uniforms.paintSize.value.fromArray(layer.tiles || [1, 1]);
    if (projection) {
      const origin = new THREE.Vector3(...projection.origin);
      const u = new THREE.Vector3(...projection.u), v = new THREE.Vector3(...projection.v), normal = new THREE.Vector3(...projection.normal);
      const anchored = meshes.get(layer.anchor?.instanceId);
      if (anchored && layer.anchor.assembledTransform) {
        const delta = anchored.userData.assembled.clone().multiply(new THREE.Matrix4().set(...layer.anchor.assembledTransform.flat()).invert());
        origin.applyMatrix4(delta);
        const rotation = new THREE.Matrix3().setFromMatrix4(delta);
        u.applyMatrix3(rotation); v.applyMatrix3(rotation); normal.applyMatrix3(rotation);
      }
      uniforms.paintOrigin.value.copy(origin);
      uniforms.paintU.value.copy(u); uniforms.paintV.value.copy(v); uniforms.paintNormal.value.copy(normal);
      const placement = layer.placement || {};
      const scale = placement.scale || 1;
      const circumference = projection.type === 'cylinder' ? 2 * Math.PI * projection.radius : Infinity;
      uniforms.paintSize.value.set(Math.min(projection.width * scale, circumference), projection.height * scale);
      uniforms.paintMove.value.set(placement.x || 0, placement.y || 0);
      uniforms.paintAngle.value = THREE.MathUtils.degToRad(placement.angle || 0);
      if (projection.type === 'surface' && overlay.userData.fit !== projection.fit) {
        const fit = projection.fit;
        let texture = uniforms.fitSections.value;
        if (!texture) {
          texture = new THREE.DataTexture(new Float32Array(16 * PROFILE_COUNT), PROFILE_COUNT, 4, THREE.RGBAFormat, THREE.FloatType);
          uniforms.fitSections.value = texture;
        }
        texture.image.data.set(fit.profiles);
        texture.needsUpdate = true;
        const { width = 1, height = 1 } = fit.depth || {};
        const pixels = fit.depth ? depthBytes(fit.depth) : new Uint8Array(1);
        let depth = uniforms.fitDepth.value;
        if (depth?.image.width !== width || depth.image.height !== height) {
          depth?.dispose();
          depth = new THREE.DataTexture(pixels, width, height, THREE.RedFormat);
          uniforms.fitDepth.value = depth;
        } else depth.image.data = pixels;
        depth.needsUpdate = true;
        uniforms.fitRange.value.fromArray(fit.range);
        uniforms.fitBand.value.set(fit.relief, fit.reach, fit.frontLimit ?? 0);
        uniforms.fitEye.value.fromArray(fit.eye || [0, 0, 0]);
        overlay.userData.fit = fit;
      }
      uniforms.paintDepth.value = projection.depth ?? 1;
      uniforms.paintInward.value = Number(projection.depthMode === 'inward' && projection.type !== 'cylinder');
      uniforms.paintCutoff.value = projection.wrap === false ? (projection.cutoff ?? .001) : -2;
      uniforms.paintCrop.value.fromArray(layer.crop || [0, 0, 1, 1]);
      uniforms.paintCylinder.value = Number(projection.type === 'cylinder');
      uniforms.paintRadius.value = projection.radius || .1;
    }
    for (const [index, region] of (layer.emission?.regions || []).entries()) {
      uniforms.paintRegionColors.value[index].set(region.color);
      uniforms.paintRegionTint.value[index] = Number(Boolean(region.useImageColor));
    }
    // A refresh can change the light settings while the clip clock is paused.
    overlay.userData.lightTime = undefined;
    this.updateLight(overlay, layer, this.seconds || 0);
    uniforms.paintOnlyLight.value = Number(layer.kind === 'emission');
    overlay.visible = layer.enabled !== false;
  }

  updateLight(overlay, layer, seconds, steady = false) {
    const uniforms = overlay.userData.uniforms;
    const light = layer.emission || {};
    const frame = lightFrame(light, seconds);
    const strength = steady ? (light.mode === 'breathe' ? light.maximum : light.intensity) : frame.strength;
    const enabled = light.enabled || layer.kind === 'emission';
    uniforms.paintLight.value.set(light.regions?.length ? '#ffffff' : light.color || (layer.imageHash ? '#ffffff' : layer.color || '#ffffff'));
    uniforms.paintLight.value.multiplyScalar(enabled ? strength : 0);
    uniforms.paintSweep.value.set(frame.head, !steady && enabled && light.mode === 'flow' ? light.width : 0,
      Number(light.direction === 'frontToBack'), 0);
    if (light.range) uniforms.paintSweepRange.value.fromArray(light.range);
  }

  refresh(project, meshes) {
    const generation = this.generation = (this.generation || 0) + 1;
    this.loadingClip = false;
    const colors = [...(project.colors || [])].sort((a,b) => Number(a.kind === 'baseImage') - Number(b.kind === 'baseImage'));
    const layers = [...colors, ...project.layers];
    this.movingBackgrounds = colors.filter(item => item.kind === 'baseImage' && item.animation);
    const keys = new Set();
    const tasks = [];
    layers.forEach((layer, order) => {
      for (const [identity, mesh] of meshes) {
        if (!this.applies(layer, mesh.userData.part)) continue;
        const key = layer.layerId + '/' + identity;
        keys.add(key);
        const source = mesh.userData.part.paintSourceId || identity;
        const geometryKey = JSON.stringify([layer.kind, layer.coverageMode, layer.coverage?.[source], layer.coverageSources?.[source],
          layer.imageHash, layer.animation?.frames, layer.projection?.type === 'surface', layer.emission?.maskHash, layer.emission?.regions?.map(region => region.maskHash)]);
        let overlay = this.overlays.get(key);
        if (overlay && overlay.userData.geometryKey !== geometryKey) {
          this.remove(overlay);
          this.overlays.delete(key);
          overlay = null;
        }
        if (overlay) {
          overlay.renderOrder = 1 + order;
          overlay.material.polygonOffsetUnits = -(order + 1);
          this.update(overlay, layer, meshes);
        }
        else {
          if (layer.animation) this.loadingClip = true;
          tasks.push(this.create(mesh, layer, order, geometryKey).then(created => {
            if (!created) return;
            if (this.generation !== generation || !meshes.has(identity)) {
              this.remove(created);
              // The newer refresh may still be awaiting a shared material.
              // Never prune its textures before its overlays become visible.
              if (created.userData.imageHash && generation !== this.generation) {
                const latest = this.generation;
                this.pending.then(() => {
                  if (latest === this.generation && this.retiredTextures) return this.prune(meshes, true);
                }, () => {});
              }
              return;
            }
            mesh.add(created);
            this.overlays.set(key, created);
            this.update(created, layer, meshes);
          }));
        }
      }
    });
    if (this.clips.retire(generation)) this.retiredTextures = true;
    for (const [key, overlay] of this.overlays) {
      if (!keys.has(key)) { this.remove(overlay); this.overlays.delete(key); }
    }
    this.pending = Promise.allSettled(tasks).then(async results => {
      if (generation !== this.generation) return;
      const failure = results.find(result => result.status === 'rejected');
      if (failure || this.retiredTextures) {
        // A newer refresh can interrupt pruning while a discarded PNG is
        // still loading. Leave the cleanup pending for that refresh.
        this.retiredTextures = true;
        await this.prune(meshes, true);
        if (generation !== this.generation) return;
        this.retiredTextures = false;
      }
      if (failure) throw failure.reason;
    }).finally(() => {
      if (generation === this.generation) this.loadingClip = false;
    });
    return this.pending;
  }

  animate(project, meshes, seconds, steady = false, clipSeconds = seconds) {
    this.seconds = seconds;
    let changed = false;
    const layers = this.movingBackgrounds?.length ? this.movingBackgrounds.concat(project.layers) : project.layers;
    for (const layer of layers) {
      const movingLight = layer.emission?.mode === 'breathe' || layer.emission?.mode === 'flow';
      if (!movingLight && !layer.animation) continue;
      const frame = layer.animation && !steady ? frameAt(layer.animation, clipSeconds) : 0;
      for (const [identity] of meshes) {
        const overlay = this.overlays.get(layer.layerId + '/' + identity);
        if (overlay?.userData.frames) {
          const { frames, playback } = overlay.userData;
          if (!playback && overlay.material.map !== frames[frame]) {
            overlay.material.map = frames[frame];
            changed = true;
          } else if (playback && playback.image !== frames[frame].image) {
            playback.image = frames[frame].image;
            playback.needsUpdate = true;
            changed = true;
          }
        }
        if (overlay && movingLight && layer.emission.enabled !== false) {
          const clock = steady ? 0 : layer.animation ? clipSeconds : seconds;
          if (overlay.userData.lightTime !== clock || overlay.userData.steady !== steady) {
            this.updateLight(overlay, layer, clock, steady);
            overlay.userData.lightTime = clock;
            overlay.userData.steady = steady;
            changed = true;
          }
        }
      }
    }
    return changed;
  }
}
