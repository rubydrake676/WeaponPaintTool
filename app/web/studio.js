import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { LiveSurfaces } from './live-surfaces.js';
import { DecalEditor } from './decal-editor.js';
import { fitSurface, surfaceUV, upgradeSurfaceFit, tangentBasis } from './surface-fit.js';
import { panelFaces, changeFaces, faceMask, facesForPart, containsFace } from './face-selection.js';
import { selectionOutlines } from './selection-outline.js';
import { rebindAmmoLayer } from './ammo-mapping.js';
import { DEFAULT_LIGHT, LIGHT_MODES, imageLightMode, originalImageLight, customImageLight } from './emission.js';
import { LightRegionEditor } from './light-region-editor.js';
import { brushPath } from './brush-path.js';
import { frameAt, installTimeline } from './flipbook.js';
import { installBaseImages, withoutPaintTargets } from './base-image.js';
import { importVideo, isMP4 } from './video-import.js';

const $ = selector => document.querySelector(selector);
const clone = value => structuredClone(value);
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
const state = { project: null, catalog: null, assembly: null, category: 'primary', layerId: null,
  undo: [], redo: [], meshes: new Map(), tool: 'select', library: [], jobId: null, stock: null,
  loadGeneration: 0, migrationTarget: null, brushShapes: { paint: 'freehand', lightPaint: 'freehand' } };
let gestureBefore = null;
let saveTimer;
let saveVersion = 0;
let recoveryQueue = Promise.resolve();
let openingProject = false;
let toastTimer;
let cameraTimer;

async function api(path, data) {
  const binary = data instanceof Blob;
  const response = await fetch(path, data === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': binary ? data.type : 'application/json' },
    body: binary ? data : JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) throw Object.assign(new Error(result.error || '本地请求失败'), { details: result.details, status: response.status });
  return result;
}

function projectPackHash(project) {
  const locks = project.assetLocks;
  if (project.activePackKey != null) return locks[project.activePackKey];
  return locks['builtin.1'] ?? Object.values(locks)[0];
}

function projectCatalog(project) {
  return api('/api/catalog?packHash=' + encodeURIComponent(projectPackHash(project)));
}

function toast(message, error = false) {
  const element = $('#toast');
  element.textContent = message;
  element.hidden = false;
  element.classList.toggle('error', error);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { element.hidden = true; }, error ? 10000 : 4500);
  $('#status').textContent = message;
}

function handleError(error) {
  console.error(error);
  toast(error.message || String(error), true);
}

function connect(selector, event, handler) {
  $(selector).addEventListener(event, async e => {
    try { await handler(e); } catch (error) { handleError(error); }
  });
}

function activeLayer() {
  return state.project?.layers.find(layer => layer.layerId === state.layerId);
}

const isArtwork = layer => Boolean(layer?.imageHash && layer.kind !== 'emission');
const activeDecal = () => isArtwork(activeLayer()) ? activeLayer() : null;
const isBrushTool = tool => tool === 'paint' || tool === 'lightPaint';

function editableLayer() {
  const layer = activeLayer();
  const view = state.project.viewState;
  if (layer?.target?.scope === 'components' || layer?.coverageMode === 'faces') return layer;
  if (layer && view.exploded && !view.selected.length) {
    const anchor = layer.anchor?.instanceId || layer.target?.componentInstanceIds?.[0];
    if (!anchor || !state.meshes.has(anchor)) throw new Error('先选择要编辑的部件');
    view.selected = [anchor]; view.selectedQuads = {}; view.paintScope = 'selection';
  }
  if (!layer || view.paintScope === 'assembly' && !view.exploded || !view.selected.length) return layer;
  const ids = [...new Set(view.selected.map(id => state.meshes.get(id)).filter(Boolean)
    .map(mesh => paintMesh(mesh).userData.part).filter(part => applies(layer, part)).map(part => part.instanceId))];
  if (!ids.length) throw new Error('先选择此图层所属的部件');
  const targets = layer.target?.componentInstanceIds || [];
  if (layer.target?.scope === 'components' && targets.length === ids.length && targets.every(id => ids.includes(id))) return layer;
  const local = clone(layer);
  local.layerId = crypto.randomUUID();
  local.target = { scope: 'components', componentInstanceIds: ids, assemblyWeaponIds: [...state.assembly.linkedWeaponIds] };
  for (const key of ['coverage', 'coverageSources']) {
    if (local[key]) local[key] = Object.fromEntries(Object.entries(local[key]).filter(([id]) => ids.includes(id)));
  }
  if (local.imageHash) {
    const oldAnchor = state.meshes.get(layer.anchor?.instanceId);
    if (oldAnchor && layer.anchor.assembledTransform) {
      const delta = oldAnchor.userData.assembled.clone().multiply(new THREE.Matrix4().set(...layer.anchor.assembledTransform.flat()).invert());
      local.projection.origin = new THREE.Vector3(...local.projection.origin).applyMatrix4(delta).toArray();
      const rotation = new THREE.Matrix3().setFromMatrix4(delta);
      for (const axis of ['u', 'v', 'normal']) local.projection[axis] = new THREE.Vector3(...local.projection[axis]).applyMatrix3(rotation).toArray();
    }
    const mesh = state.meshes.get(ids[0]);
    local.anchor = { instanceId: ids[0], localPosition: new THREE.Vector3(...local.projection.origin)
      .applyMatrix4(mesh.userData.assembled.clone().invert()).toArray(), assembledTransform: clone(mesh.userData.part.assembledTransform) };
  }
  layer.target ||= { scope: 'assembly', assemblyWeaponIds: [layer.weaponId] };
  layer.target.excludedComponentInstanceIds = [...new Set([...(layer.target.excludedComponentInstanceIds || []), ...ids])];
  state.project.layers.splice(state.project.layers.indexOf(layer) + 1, 0, local);
  state.layerId = local.layerId;
  return local;
}

function selectLayer(layer) {
  const view = state.project.viewState;
  state.layerId = layer.layerId;
  if (layer.target?.scope === 'components' && !view.selected.some(id => {
    const mesh = state.meshes.get(id);
    return mesh && layer.target.componentInstanceIds.includes(paintMesh(mesh).userData.part.instanceId);
  })) {
    view.selected = layer.target.componentInstanceIds.filter(id => state.meshes.has(id));
    view.selectedQuads = {}; view.paintScope = 'selection';
  } else if ((layer.target?.scope || 'assembly') === 'assembly' && !view.selected.length && !view.exploded) {
    view.paintScope = 'assembly';
  }
  setTool('select');
  showInspector('layers');
  for (const row of $('#layers').children) row.classList.toggle('active', row.dataset.layerId === layer.layerId);
  renderEditor();
}

function activeWeapon() {
  return state.catalog.weapons.find(weapon => weapon.weaponId === state.project.activeWeaponId);
}

function currentWeaponState() {
  const weapon = activeWeapon();
  state.project.weapons[weapon.weaponId] ||= {
    magazine: weapon.defaultMagazine,
    installed: Object.fromEntries(weapon.attachments.map(item => [item.variantId, item.default !== false])),
    includeRelated: false,
    accessories: Object.fromEntries([...weapon.attachments, ...weapon.magazines].filter(item => item.default).map(item => [item.role, item.variantId]))
  };
  const assembly = state.project.weapons[weapon.weaponId];
  assembly.accessories ||= Object.fromEntries([...weapon.attachments, ...weapon.magazines].filter(item => item.default).map(item => [item.role, item.variantId]));
  if (assembly.magazine) assembly.accessories.magazine ||= assembly.magazine;
  return state.project.weapons[weapon.weaponId];
}

function updateHistoryButtons() {
  $('#undo').disabled = state.undo.length === 0;
  $('#redo').disabled = state.redo.length === 0;
}

function writeRecovery(snapshot) {
  // Camera changes can share a revision. Serialize requests in the order in
  // which the snapshots were taken, including the last one before closing.
  const job = recoveryQueue.then(() => api('/api/autosave', { project: snapshot }));
  recoveryQueue = job.catch(() => {});
  return job.then(result => {
    if (!result.saved) throw new Error('自动保存中已有更新的版本。请用「保存工程」另存当前修改。');
  });
}

async function flushRecovery() {
  ++saveVersion;
  clearTimeout(saveTimer);
  if (cameraTimer) {
    clearTimeout(cameraTimer);
    cameraTimer = null;
    if (state.project) rememberCamera();
  }
  if (state.project) await writeRecovery(clone(state.project));
  else await recoveryQueue;
}

function scheduleSave() {
  clearTimeout(saveTimer);
  const version = ++saveVersion;
  $('#save-state').textContent = '有修改';
  saveTimer = setTimeout(async () => {
    const snapshot = clone(state.project);
    try {
      await writeRecovery(snapshot);
      if (version === saveVersion) $('#save-state').textContent = '已自动保存';
    } catch (error) {
      if (version === saveVersion) {
        $('#save-state').textContent = '自动保存失败';
        handleError(error);
      }
    }
  }, 650);
}

function recordEdit(before) {
  state.project.revision += 1;
  state.undo.push(before);
  if (state.undo.length > 80) state.undo.shift();
  state.redo = [];
  updateHistoryButtons();
  scheduleSave();
}

function commit(change, options = {}) {
  const before = clone(state.project);
  change();
  recordEdit(before);
  if (options.assembly) {
    loadAssembly(false).catch(handleError);
  } else if (options.viewOnly) {
    applyVisibility();
    renderComponents();
    renderSelectionGeometry();
  } else if (options.colorOnly) {
    refreshAppearance();
  } else {
    renderLayers();
    renderComponents();
    refreshAppearance();
  }
  if (options.editor !== false) renderEditor();
}

async function restoreHistory(direction) {
  const source = direction === 'undo' ? state.undo : state.redo;
  const destination = direction === 'undo' ? state.redo : state.undo;
  if (!source.length) return;
  const current = state.project;
  destination.push(clone(state.project));
  const revision = state.project.revision + 1;
  state.project = source.pop();
  state.project.revision = revision;
  state.layerId = state.project.layers.some(layer => layer.layerId === state.layerId) ? state.layerId : null;
  state.category = activeWeapon().category;
  renderCatalog();
  // Keep the current viewpoint while editing a layer. Switching models or
  // undoing an exploded view needs the camera that framed that assembly.
  const resetCamera = current.activeWeaponId !== state.project.activeWeaponId ||
    current.viewState.exploded !== state.project.viewState.exploded;
  if (!resetCamera) rememberCamera();
  await loadAssembly(resetCamera);
  renderEditor();
  updateHistoryButtons();
  scheduleSave();
}

// Mesh data stays in unit space. Explosion changes only each display matrix.
const renderer = new THREE.WebGLRenderer({ canvas: $('#scene'), antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.domElement.tabIndex = 0;
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1;
const appearance = new LiveSurfaces(renderer);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, .002, 1000);
camera.up.set(0, 0, 1);
camera.position.set(.3, -2.3, .7);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = .10;
controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
const modelRoot = new THREE.Group();
scene.add(modelRoot);
const selections = new THREE.Group();
scene.add(selections);
const hemisphere = new THREE.HemisphereLight(0xf4f5ff, 0x73727d, 2.1);
hemisphere.up.set(0, 0, 1);
hemisphere.position.set(0, 0, 1);
scene.add(hemisphere);
const keyLight = new THREE.DirectionalLight(0xfff6ea, 2.6);
keyLight.position.set(1, -1.5, 2.3);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0xcbd9ff, 1.8);
rimLight.position.set(-1, 1.2, 1);
scene.add(rimLight);
const environmentScene = new THREE.Scene();
environmentScene.background = new THREE.Color('#a5a6b2');
for (const [position, size, intensity] of [
  [[0, 0, 4], [8, 3, .1], 7], [[4, 2, 0], [.1, 6, 4], 3], [[-4, -2, 0], [.1, 5, 5], 1.7]
]) {
  const card = new THREE.Mesh(new THREE.BoxGeometry(...size), new THREE.MeshBasicMaterial({ color: new THREE.Color().setScalar(intensity) }));
  card.position.set(...position);
  environmentScene.add(card);
}
const pmrem = new THREE.PMREMGenerator(renderer);
const environmentTarget = pmrem.fromScene(environmentScene, .08);
scene.environment = environmentTarget.texture;
environmentScene.children.forEach(object => { object.geometry.dispose(); object.material.dispose(); });
pmrem.dispose();
const raycaster = new THREE.Raycaster();
const outlineResolution = new THREE.Vector2();
const mouse = new THREE.Vector2();
let elapsedSeconds = 0;
let lastFrameTime = performance.now();
let displayDistance = 0;
let distanceVelocity = 0;
let distanceAcceleration = 0;
let distanceTransition = null;
let pointerStart = null;
let sceneDirty = true;
let orbitActive = true;
const orbitPosition = new THREE.Vector3(), orbitTarget = new THREE.Vector3();
function invalidateScene() { sceneDirty = true; }
function wakeOrbit() { orbitActive = true; invalidateScene(); }
for (const event of ['start', 'change', 'end']) controls.addEventListener(event, wakeOrbit);
renderer.domElement.addEventListener('webglcontextrestored', invalidateScene);
for (const event of ['click', 'input', 'change', 'close', 'toggle', 'visibilitychange']) {
  document.addEventListener(event, invalidateScene, true);
}

function resize() {
  invalidateScene();
  const bounds = $('#viewport').getBoundingClientRect();
  renderer.setSize(bounds.width, bounds.height, false);
  outlineResolution.set(bounds.width, bounds.height);
  camera.aspect = bounds.width / Math.max(bounds.height, 1);
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe($('#viewport'));

function smoothstep(value) {
  return value ** 3 * (value * (6 * value - 15) + 10);
}

function animateDistance(target, immediate = false) {
  if (immediate) {
    displayDistance = target;
    distanceVelocity = 0;
    distanceAcceleration = 0;
    distanceTransition = null;
    return;
  }
  const duration = .6;
  const delta = target - displayDistance;
  const velocity = distanceVelocity * duration;
  const acceleration = distanceAcceleration * duration * duration;
  distanceTransition = {
    start: performance.now(), duration,
    coefficients: [displayDistance, velocity, acceleration / 2,
      10 * delta - 6 * velocity - 1.5 * acceleration,
      -15 * delta + 8 * velocity + 1.5 * acceleration,
      6 * delta - 3 * velocity - .5 * acceleration], target
  };
}

function updateDistance(now) {
  if (!distanceTransition) return;
  const transition = distanceTransition;
  const t = Math.min(1, (now - transition.start) / (transition.duration * 1000));
  const c = transition.coefficients;
  displayDistance = c.reduce((sum, value, index) => sum + value * t ** index, 0);
  distanceVelocity = c.slice(1).reduce((sum, value, index) => sum + (index + 1) * value * t ** index, 0) / transition.duration;
  distanceAcceleration = c.slice(2).reduce((sum, value, index) => sum + (index + 2) * (index + 1) * value * t ** index, 0) / (transition.duration ** 2);
  if (t === 1) {
    displayDistance = transition.target;
    distanceVelocity = 0;
    distanceAcceleration = 0;
    distanceTransition = null;
  }
}

function applyDisplayTransforms(factor = displayDistance) {
  const restored = new Set(state.project?.viewState.restoredParts || []);
  for (const mesh of state.meshes.values()) {
    const matrix = mesh.userData.assembled;
    matrix.decompose(mesh.position, mesh.quaternion, mesh.scale);
    mesh.userData.explosionFactor = restored.has(mesh.userData.part.instanceId) ? 0 : factor;
    mesh.position.addScaledVector(mesh.userData.delta, mesh.userData.explosionFactor);
    mesh.position.add(mesh.userData.workspaceOffset);
    mesh.updateMatrixWorld();
  }
  for (const outline of selections.children) {
    const mesh = state.meshes.get(outline.userData.instanceId);
    if (mesh) outline.matrix.copy(mesh.matrixWorld);
  }
}

let clipSeconds = 0;
const timeline = installTimeline({ getLayer: activeLayer, editableLayer, commit, getTime: () => clipSeconds,
  setTime: time => { clipSeconds = time; }, notify: toast, progress: () => appearance.clipProgress() });
function animate(now) {
  requestAnimationFrame(animate);
  if (timeline.playing && !appearance.loadingClip) clipSeconds += Math.max(0, (now - lastFrameTime) / 1000);
  elapsedSeconds += Math.max(0, (now - lastFrameTime) / 1000);
  lastFrameTime = now;
  if (distanceTransition) {
    updateDistance(now);
    invalidateScene();
  }
  if (controls.enabled && orbitActive) {
    orbitPosition.copy(camera.position);
    orbitTarget.copy(controls.target);
    controls.update();
    // Damping continues after pointer release. Once settled, stop recomputing
    // the same spherical coordinates (and accumulating round-off at rest).
    orbitActive = orbitPosition.distanceToSquared(camera.position) > 1e-18 ||
      orbitTarget.distanceToSquared(controls.target) > 1e-18;
    if (orbitActive) invalidateScene();
  }
  const animated = state.project && appearance.animate(state.project, state.meshes, elapsedSeconds, timeline.armory, clipSeconds);
  timeline.redraw();
  // The canvas preserves its last frame. Keep the timeline clock running, but
  // only submit a draw for changed geometry, a new clip frame or moving light.
  if (!sceneDirty && !animated) return;
  const updateGuides = sceneDirty;
  sceneDirty = false;
  if (updateGuides) applyDisplayTransforms();
  renderer.render(scene, camera);
  if (updateGuides) decalEditor.render(displayDistance);
}
requestAnimationFrame(animate);

function rememberCamera() {
  state.project.viewState.camera = { position: camera.position.toArray(), target: controls.target.toArray() };
}

controls.addEventListener('end', () => {
  if (!state.project) return;
  clearTimeout(cameraTimer);
  cameraTimer = setTimeout(() => {
    cameraTimer = null;
    rememberCamera();
    scheduleSave();
  }, 250);
});

function modelBounds(expanded = true) {
  const bounds = new THREE.Box3();
  for (const mesh of state.meshes.values()) {
    if (!mesh.visible) continue;
    const box = new THREE.Box3().setFromBufferAttribute(mesh.geometry.attributes.position);
    const matrix = mesh.userData.assembled.clone();
    const position = new THREE.Vector3().setFromMatrixPosition(matrix).add(mesh.userData.workspaceOffset);
    if (expanded && !state.project.viewState.restoredParts?.includes(mesh.userData.part.instanceId)) position.add(mesh.userData.delta);
    matrix.setPosition(position);
    bounds.union(box.applyMatrix4(matrix));
  }
  return bounds;
}

function frameModel(view, direction, expanded) {
  const bounds = modelBounds(expanded);
  if (bounds.isEmpty()) return;
  const center = bounds.getCenter(new THREE.Vector3());
  const size = bounds.getSize(new THREE.Vector3());
  const tangent = Math.tan(THREE.MathUtils.degToRad(view.fov / 2));
  const distance = Math.max(size.z, size.x / view.aspect, size.y * .6) / (2 * tangent) * 1.35;
  view.position.copy(center).addScaledVector(direction, Math.max(distance, .25));
  view.near = Math.max(.0005, distance / 1000);
  view.far = Math.max(100, distance * 100);
  view.updateProjectionMatrix();
  view.lookAt(center);
  return center;
}

function fitView(direction = null, expanded = state.project?.viewState.exploded) {
  const center = frameModel(camera, direction || camera.position.clone().sub(controls.target).normalize(), expanded);
  if (!center) return;
  controls.target.copy(center);
  controls.update();
  invalidateScene();
  if (state.project) rememberCamera();
}

function chooseView(direction) {
  if (!state.project || !state.meshes.size) return;
  fitView(direction);
  // The preset buttons do not fire the OrbitControls 'end' event.
  scheduleSave();
}

function disposeMaterial(material) {
  material.dispose();
}

function clearModel() {
  appearance.clear();
  state.lastHit = null;
  for (const mesh of state.meshes.values()) {
    mesh.geometry.dispose();
    (Array.isArray(mesh.material) ? mesh.material : [mesh.material]).forEach(disposeMaterial);
    modelRoot.remove(mesh);
  }
  state.meshes.clear();
  clearSelectionGeometry();
}

async function loadAssembly(resetCamera = false) {
  clearTimeout(cameraTimer);
  cameraTimer = null;
  state.faceDraft = {};
  const generation = ++state.loadGeneration;
  $('#loading').hidden = false;
  $('#loading-text').textContent = '载入真实武器模型';
  currentWeaponState();
  const snapshot = clone(state.project);
  const assembly = await api('/api/assembly', { project: snapshot });
  if (generation !== state.loadGeneration) return;
  const packHash = projectPackHash(snapshot);
  await appearance.setPack(packHash);
  if (generation !== state.loadGeneration) return;
  const unitIds = [...new Set(assembly.parts.filter(part => part.active && !part.previewOmitted).map(part => part.unitId))];
  const buffers = new Map(await Promise.all(unitIds.map(async id => {
    const response = await fetch(`/models/${packHash}/${id.slice(2)}.bin`);
    if (!response.ok) throw new Error('模型数据读取失败');
    return [id, await response.arrayBuffer()];
  })));
  if (generation !== state.loadGeneration) return;
  const native = new Map(await Promise.all(assembly.parts.filter(part => part.active && !part.previewOmitted).map(async part =>
    [part.instanceId, await appearance.nativeMaterials(part)])));
  if (generation !== state.loadGeneration) {
    for (const entry of native.values()) entry.materials.forEach(disposeMaterial);
    return;
  }
  clearModel();
  state.assembly = assembly;
  state.project.links = assembly.links;
  Object.assign(state.project.weapons, assembly.states);
  const activeIds = new Set(assembly.parts.filter(part => part.active && !part.previewOmitted).map(part => part.instanceId));
  state.project.viewState.selected = state.project.viewState.selected.filter(identity => activeIds.has(identity));
  state.project.viewState.restoredParts = (state.project.viewState.restoredParts || []).filter(identity => activeIds.has(identity));
  state.project.viewState.selectedQuads = Object.fromEntries(Object.entries(state.project.viewState.selectedQuads).filter(([identity]) => activeIds.has(identity)));
  for (const part of assembly.parts.filter(part => part.active && !part.previewOmitted)) {
    const source = new Float32Array(buffers.get(part.unitId), part.offset, part.count * 8);
    const positions = new Float32Array(part.count * 3);
    const normals = new Float32Array(part.count * 3);
    const uv = new Float32Array(part.count * 2);
    for (let index = 0; index < part.count; index++) {
      positions.set(source.subarray(index * 8, index * 8 + 3), index * 3);
      normals.set(source.subarray(index * 8 + 3, index * 8 + 6), index * 3);
      uv.set(source.subarray(index * 8 + 6, index * 8 + 8), index * 2);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geometry.computeBoundingSphere();
    const entry = native.get(part.instanceId);
    for (const group of entry.groups) geometry.addGroup(group.start, group.count, group.index);
    const mesh = new THREE.Mesh(geometry, entry.materials);
    mesh.userData = { part, assembled: new THREE.Matrix4().set(...part.assembledTransform.flat()),
      delta: new THREE.Vector3(...part.explosionDelta), workspaceOffset: new THREE.Vector3(...(part.workspaceOffset || [0, 0, 0])) };
    if (part.opticObjectives?.length) mesh.userData.opticObjectives = new Set(part.opticObjectives);
    if (part.opticInterior?.length || part.opticObjectives?.length) {
      mesh.userData.opticInterior = new Set([...(part.opticInterior || []), ...(part.opticObjectives || [])]);
    }
    mesh.visible = !(state.project.viewState.hiddenParts || []).includes(part.instanceId);
    modelRoot.add(mesh);
    state.meshes.set(part.instanceId, mesh);
  }
  const sample = assembly.parts.find(part => part.active && part.displayAmmoSample);
  if (sample) {
    for (const layer of [...(state.project.colors || []), ...state.project.layers]) {
      const updated = rebindAmmoLayer(layer, sample);
      if (updated !== layer) Object.assign(layer, updated);
    }
  }
  let upgradedDepth = false;
  for (const layer of state.project.layers) {
    // Rebuild the old facet-dependent fit in memory only, once the exact
    // part is present. A dormant variant must keep its own anchor.
    if (layer.imageHash && layer.projection?.type === 'surface') {
      if (layer.coverageMode === 'faces') continue;
      upgradeSurfaceFit(state.meshes.get(layer.anchor?.instanceId), layer, projectionMeshes(layer));
      continue;
    }
    if (!layer.imageHash || (layer.projection.type || 'plane') !== 'plane' || layer.projection.depthMode === 'inward') continue;
    const bounds = layerBounds(layer);
    if (bounds.isEmpty()) continue;
    layer.projection = frontPlaneProjection(layer.projection, bounds, true);
    upgradedDepth = true;
  }
  if (upgradedDepth) { state.project.revision += 1; scheduleSave(); }
  animateDistance(smoothstep(state.project.viewState.exploded ? state.project.viewState.distance : 0), true);
  applyDisplayTransforms();
  $('#weapon-title').textContent = assembly.weapon.label;
  $('#weapon-native').textContent = assembly.weapon.unitId;
  $('#project-name').value = state.project.name;
  $('#mesh-info').textContent = assembly.linkedWeaponIds.length > 1 ? assembly.linkedWeaponIds.map(id => state.catalog.weapons.find(item => item.weaponId === id).label).join('  ＋  ') :
    [`${state.meshes.size} 个部件`, assembly.weapon.catalogNote].filter(Boolean).join(' · ');
  if (resetCamera) {
    const saved = state.project.viewState.camera;
    if (saved) { camera.position.fromArray(saved.position); controls.target.fromArray(saved.target); wakeOrbit(); }
    else fitView(new THREE.Vector3(.15, -1, .14).normalize());
  }
  renderAssemblyControls();
  renderLayers();
  renderComponents();
  renderSelectionGeometry();
  setEnvironment();
  temporaryBrush = null;
  setTool('select');
  $('#loading').hidden = true;
  $('#status').textContent = '工作台已就绪';
  window.__studioReady = true;
  await refreshAppearance();
  if (generation !== state.loadGeneration) return;
  await appearance.prune(state.meshes);
  if (generation !== state.loadGeneration) return;
  if (resetCamera && [...state.project.layers, ...(state.project.colors || [])].some(layer => layer.animation)) timeline.restart();
}

function renderCatalog() {
  $('#categories').replaceChildren();
  for (const [id, label] of Object.entries(state.catalog.categories)) {
    const button = document.createElement('button');
    button.textContent = label;
    button.role = 'tab';
    button.classList.toggle('active', id === state.category);
    button.setAttribute('aria-selected', String(id === state.category));
    button.addEventListener('click', () => { state.category = id; renderCatalog(); });
    $('#categories').append(button);
  }
  const normalize = value => String(value ?? '').normalize('NFKC').toLowerCase().replace(/[\s_\-‐‑–—/]+/g, '');
  const search = normalize($('#search').value);
  const weapons = state.catalog.weapons.filter(weapon => weapon.category === state.category &&
    (!search || [weapon.label, weapon.englishName, weapon.unitId, weapon.weaponId, ...(weapon.searchAliases || [])]
      .some(value => normalize(value).includes(search))));
  const labels = new Map();
  for (const item of weapons) labels.set(item.label, (labels.get(item.label) || 0) + 1);
  $('#weapon-list').replaceChildren();
  for (const weapon of weapons) {
    const row = document.createElement('button');
    row.className = 'weapon-row';
    row.classList.toggle('active', weapon.weaponId === state.project.activeWeaponId);
    row.classList.toggle('unavailable', weapon.status !== 'ready');
    row.dataset.weaponId = weapon.weaponId;
    const duplicate = labels.get(weapon.label) > 1;
    const subtitle = weapon.status === 'ready' ? (weapon.catalogNote || (duplicate ? '资源 ' + weapon.unitId.slice(-6) : '')) : weapon.reason;
    row.innerHTML = `<span class="weapon-name">${escapeHTML(weapon.label)}</span>${subtitle ? `<span class="weapon-code">${escapeHTML(subtitle)}</span>` : ''}`;
    row.title = weapon.nativePath + '\n' + weapon.entityId;
    row.addEventListener('click', async () => {
      if (weapon.status !== 'ready') { toast(weapon.reason, true); return; }
      if (weapon.weaponId === state.project.activeWeaponId) return;
      try {
        commit(() => {
          state.project.activeWeaponId = weapon.weaponId;
          state.project.viewState.selected = [];
          state.project.viewState.selectedQuads = {};
          state.project.viewState.paintScope = 'selection';
          state.project.viewState.camera = null;
          state.layerId = null;
        }, { editor: false });
        renderCatalog();
        await loadAssembly(true);
        renderEditor();
      } catch (error) { handleError(error); }
    });
    $('#weapon-list').append(row);
  }
  $('#catalog-count').textContent = weapons.length + ' 件';
}

function renderAssemblyControls() {
  $('#attachments').replaceChildren();
  const roles = { optic: '瞄具', magazine: '弹匣与装填件', muzzle: '枪口', underbarrel: '下挂配件' };
  for (const identity of state.assembly.linkedWeaponIds) {
    const host = state.catalog.weapons.find(item => item.weaponId === identity);
    const assembly = state.project.weapons[identity];
    const items = [...host.attachments, ...host.magazines].filter(item => host.category !== 'support' || item.default);
    if (state.assembly.linkedWeaponIds.length > 1 && items.length) {
      const title = document.createElement('p');
      title.className = 'attachment-host';
      title.textContent = host.label;
      $('#attachments').append(title);
    }
    for (const [role, defaultTitle] of Object.entries(roles)) {
      const variants = items.filter(item => item.role === role);
      if (!variants.length) continue;
      const chosen = variants.find(item => item.variantId === assembly.accessories[role]);
      const paired = Boolean(chosen?.secondary);
      const battery = paired && chosen.label.includes('散热器');
      const title = paired ? (battery ? '第一散热器' : '第一装填件') : defaultTitle;
      const label = document.createElement('label');
      label.className = 'field';
      label.textContent = title;
      if (variants.length === 1) {
        label.className = 'fixed-attachment';
        const focusable = chosen && !chosen.empty && !chosen.unavailable;
        const value = focusable ? accessoryFocusButton(identity, chosen.variantId, chosen.label)
          : document.createElement('strong');
        if (!focusable) value.textContent = variants[0].label.replace('（原装）', '');
        label.append(value);
        $('#attachments').append(label);
      } else {
        const select = document.createElement('select');
        select.dataset.attachmentRole = role;
        select.dataset.hostId = identity;
        select.setAttribute('aria-label', title);
        for (const item of variants) {
          const option = new Option(item.label + (item.unavailable ? '（缺少模型）' : ''), item.variantId);
          option.disabled = Boolean(item.unavailable);
          if (item.unavailable) option.title = item.unavailable;
          select.add(option);
        }
        select.value = assembly.accessories[role];
        select.addEventListener('change', () => commit(() => {
          assembly.accessories[role] = select.value;
          if (role === 'magazine') assembly.magazine = select.value;
          state.project.viewState.selectedQuads = {};
          state.project.viewState.paintScope = 'selection';
        }, { assembly: true }));
        label.append(select);
        $('#attachments').append(label);
      }
      if (paired) {
        const secondary = document.createElement('div');
        secondary.className = 'fixed-attachment';
        secondary.textContent = battery ? '第二散热器' : '第二装填件';
        secondary.append(accessoryFocusButton(identity, chosen.variantId + '_secondary', chosen.secondary.label || chosen.label));
        $('#attachments').append(secondary);
      }
    }
  }
  if (!$('#attachments').children.length) $('#attachments').innerHTML = '<p class="empty">此装备没有独立配件。</p>';

}

function accessoryFocusButton(host, variant, label) {
  const button = document.createElement('button');
  button.textContent = label.replace('（原装）', '');
  const part = state.assembly.parts.find(item => item.active && item.hostEntityId === host &&
    item.variantId === variant && item.role !== 'ammo');
  if (part) {
    button.dataset.accessoryInstance = part.instanceId;
    button.addEventListener('click', () => {
      const row = [...document.querySelectorAll('#components [data-instance-id]')]
        .find(item => item.dataset.instanceId === part.instanceId);
      row?.click();
      $('#color-panel').closest('details').open = true;
      $('#components .component-row.active')?.scrollIntoView({ block: 'nearest' });
    });
  }
  return button;
}

function applyVisibility() {
  invalidateScene();
  const hidden = new Set(state.project.viewState.hiddenParts || []);
  for (const [identity, mesh] of state.meshes) mesh.visible = !hidden.has(identity);
}

function renderComponents() {
  if (!state.assembly) return;
  const selected = state.project.viewState.selected;
  $('#components').replaceChildren();
  const all = document.createElement('button');
  all.textContent = '选择枪身与配件';
  all.disabled = Boolean(state.project.viewState.exploded);
  all.classList.toggle('active', state.project.viewState.paintScope === 'assembly');
  all.addEventListener('click', () => {
    if (state.tool === 'faces' || state.tool === 'copyPanel') setTool('select');
    state.layerId = null;
    state.project.viewState.selected = [];
    state.project.viewState.selectedQuads = {};
    state.project.viewState.paintScope = 'assembly';
    renderComponents(); renderLayers(); renderEditor(); renderSelectionGeometry(); scheduleSave();
  });
  $('#components').append(all);
  let previousHost;
  for (const part of state.assembly.parts.filter(part => part.active && !part.previewOmitted)) {
    if (state.assembly.linkedWeaponIds.length > 1 && part.hostEntityId !== previousHost) {
      const title = document.createElement('p');
      title.className = 'component-host';
      title.textContent = part.hostLabel;
      $('#components').append(title);
      previousHost = part.hostEntityId;
    }
    const row = document.createElement('div');
    row.className = 'component-row';
    const hidden = (state.project.viewState.hiddenParts || []).includes(part.instanceId);
    row.classList.toggle('is-hidden', hidden);
    const button = document.createElement('button');
    button.className = 'component-select';
    button.innerHTML = `<span>${escapeHTML(part.label)}</span>${part.role === 'ammo' || part.paintSourceId ? '<small>涂装同步</small>' : ''}`;
    button.dataset.instanceId = part.instanceId;
    button.classList.toggle('active', selected.includes(part.instanceId));
    button.addEventListener('click', e => {
      if (state.tool === 'faces' || state.tool === 'copyPanel') setTool('select');
      state.layerId = null;
      state.project.viewState.paintScope = 'selection';
      state.lastHit = null;
      state.project.viewState.hiddenParts = (state.project.viewState.hiddenParts || []).filter(id => id !== part.instanceId);
      applyVisibility();
      state.project.viewState.selected = e.ctrlKey || e.shiftKey ?
        selected.includes(part.instanceId) ? selected.filter(id => id !== part.instanceId) : [...selected, part.instanceId] : [part.instanceId];
      state.project.viewState.selectedQuads = {};
      renderComponents(); renderLayers(); renderEditor(); renderSelectionGeometry(); scheduleSave();
    });
    const visibility = document.createElement('button');
    visibility.className = 'visibility-button';
    visibility.textContent = hidden ? '显示' : '隐藏';
    visibility.setAttribute('aria-label', (hidden ? '显示' : '隐藏') + part.label);
    visibility.dataset.visibilityId = part.instanceId;
    visibility.addEventListener('click', () => commit(() => {
      const identities = new Set(state.project.viewState.hiddenParts || []);
      if (hidden) identities.delete(part.instanceId);
      else identities.add(part.instanceId);
      state.project.viewState.hiddenParts = [...identities];
    }, { viewOnly: true, editor: false }));
    row.append(button, visibility);
    $('#components').append(row);
  }
  const count = Object.values(state.project.viewState.selectedQuads || {}).reduce((sum, values) => sum + values.length, 0);
  const whole = state.project.viewState.paintScope === 'assembly';
  const ammo = state.assembly.parts.find(part => part.displayAmmoSample);
  const ammoOption = $('#paint-scope option[value=ammo]');
  ammoOption.hidden = ammoOption.disabled = !ammo;
  ammoOption.textContent = state.assembly.parts.some(p => p.active && p.ejectedCasing) ? '弹药与抛壳' : '弹药';
  $('#paint-scope').value = whole ? 'assembly' :
    ammo && selected.length === 1 && selected[0] === ammo.instanceId ? 'ammo' : 'selection';
  const available = whole || selected.some(id => state.meshes.has(id));
  for (const id of ['import-image', 'import-cylinder', 'add-text', 'add-emission']) $('#' + id).disabled = !available;
  renderFaceControls();
  $('#paint-color').disabled = $('#paint-hex').disabled = !available && state.tool !== 'paint';
  $('#paint-scope option[value=assembly]').disabled = Boolean(state.project.viewState.exploded);
  const picking = state.tool === 'faces' || state.tool === 'copyPanel';
  $('#restore-color').disabled = picking || !selected.length || count > 0 || whole || !available;
  $('#restore-color').textContent = '还原部件';
  $('#restore-color').title = picking ? '请退出选面后再还原整个部件的配色' : '选择完整部件后恢复该部件配色';
  const selectedParts = selected.filter(id => state.meshes.has(id));
  $('#restore-selected').disabled = !state.project.viewState.exploded || !selectedParts.length;
  $('#restore-selected').textContent = selectedParts.length && selectedParts.every(id => state.project.viewState.restoredParts?.includes(id)) ? '拆开所选' : '归位所选';
  $('#explode').textContent = state.project.viewState.exploded ? '装配全部' : '拆解部件';
  renderPaintPanel();
}

function targetForNewLayer() {
  const selected = state.project.viewState.selected.map(id => state.meshes.get(id)).filter(Boolean);
  const ids = [...new Set(selected.map(mesh => paintMesh(mesh).userData.part.instanceId))];
  const whole = state.project.viewState.paintScope === 'assembly' && !state.project.viewState.exploded;
  if (!whole && !ids.length) throw new Error('请先选择部件');
  const ammoParts = whole ? [] : ids.map(id => state.meshes.get(id).userData.part).filter(part => part.role === 'ammo');
  const ammo = ammoParts[0];
  const target = { scope: whole ? 'assembly' : 'components', componentInstanceIds: whole ? [] : ids,
    assemblyWeaponIds: [state.project.activeWeaponId] };
  let ammoSource;
  if (ammo) {
    target.ammoHosts = [...new Set(ammoParts.map(part => part.hostEntityId))];
    const mesh = state.meshes.get(ammo.instanceId);
    const bounds = new THREE.Box3().setFromBufferAttribute(mesh.geometry.attributes.position);
    ammoSource = { unitId: ammo.unitId, componentId: ammo.componentId, instanceId: ammo.instanceId,
      bounds: [bounds.min.toArray(), bounds.max.toArray()], assembledTransform: clone(ammo.assembledTransform) };
  }
  return { target, coverageMode: 'whole', coverage: {}, coverageSources: {}, ...(ammoSource ? { ammoSource } : {}) };
}

function newLayer(kind, extra = {}) {
  const layer = { layerId: crypto.randomUUID(), weaponId: state.project.activeWeaponId, kind,
    name: kind === 'fill' ? '颜色填充' : kind === 'emission' ? '发光' : '图片', enabled: true,
    opacity: 1, color: $('#paint-color').value, roughness: .65, metalness: .2,
    ...(extra.target ? {} : targetForNewLayer()), ...extra };
  commit(() => { state.project.layers.push(layer); state.layerId = layer.layerId; });
  return layer;
}

function layerTargetLabel(layer) {
  if (layer.coverageMode === 'faces') {
    const ids = Object.keys(layer.coverage);
    const names = ids.map(id => state.assembly.parts.find(part => part.instanceId === id)?.label || '未装配部件');
    return names.join('、') + (layer.migrationPending ? ' · 选面待复核' : ' · 已限定选面');
  }
  if (isArtwork(layer) && layer.target?.scope === 'assembly') return '自由贴花';
  if (layer.target?.scope === 'assembly') return '整体装配';
  const ids = layer.target?.componentInstanceIds || [];
  const labels = ids.map(id => state.assembly.parts.find(part => part.instanceId === id)?.label ||
    (layer.migrationPending ? '待重新绑定部件' : '未装配部件'));
  return labels.join('、') + (layer.coverageMode === 'quads' ? ' · 历史局部涂装' : '');
}

function layerInWorkspace(layer) {
  const hosts = state.assembly.linkedWeaponIds;
  if (!layer.target || (layer.target.scope || 'assembly') === 'assembly') {
    return (layer.target?.assemblyWeaponIds || [layer.weaponId]).some(identity => hosts.includes(identity));
  }
  return (layer.target?.componentInstanceIds || []).some(identity => hosts.includes(identity.split('/')[0]));
}

function renderLayers() {
  const layers = state.project.layers.filter(layerInWorkspace);
  $('#layers').replaceChildren();
  if (!layers.length) $('#layers').innerHTML = '<p class="empty">点击“添加贴花”或拖到模型上。支持图片、GIF、APNG、动态 WebP 和 MP4 视频。</p>';
  for (const layer of [...layers].reverse()) {
    const row = document.createElement('div');
    row.className = 'layer-row';
    row.classList.toggle('active', layer.layerId === state.layerId);
    row.dataset.layerId = layer.layerId;
    row.draggable = true;
    const effect = layer.kind === 'emission' || layer.emission?.enabled ? LIGHT_MODES[layer.emission?.mode || 'static'] : '';
    const description = [layer.animation && layer.animation.frames.length + ' 帧', layerTargetLabel(layer), effect].filter(Boolean).join(' · ');
    row.innerHTML = `<span class="layer-icon">${layer.imageHash ? `<img src="/images/${layer.imageHash}.png" alt="">` : layer.kind === 'emission' ? '✦' : '■'}</span><span class="layer-info"><strong class="layer-name" title="双击重命名">${escapeHTML(layer.name)}</strong><small>${escapeHTML(description)}</small></span><button class="layer-visible" aria-label="${layer.enabled ? '隐藏图层' : '显示图层'}"><span class="visibility-dot ${layer.enabled !== false ? 'is-visible' : ''}"></span></button>`;
    if (!layer.imageHash) row.querySelector('.layer-icon').style.color = layer.emission?.color || layer.color;
    row.addEventListener('click', event => {
      if (event.target.closest('input')) return;
      selectLayer(layer);
    });
    row.querySelector('.layer-name').addEventListener('dblclick', event => { event.stopPropagation(); renameLayer(layer); });
    row.querySelector('.layer-visible').addEventListener('click', e => { e.stopPropagation(); commit(() => { layer.enabled = !layer.enabled; }); });
    const remove = document.createElement('button');
    remove.className = 'layer-delete'; remove.textContent = '×'; remove.setAttribute('aria-label', '删除图层 ' + layer.name);
    remove.addEventListener('click', event => { event.stopPropagation(); state.layerId = layer.layerId; deleteLayer(); });
    row.append(remove);
    row.addEventListener('contextmenu', event => {
      event.preventDefault();
      event.stopPropagation();
      selectLayer(layer);
      openContextMenu(event, [
        ...(isArtwork(layer) ? [
        { label: layer.coverageMode === 'faces' ? '编辑选面' : '限定选面', action: () => setTool('faces') },
        { label: '裁剪图片', action: () => { decalEditor.crop = true; } },
        { label: oppositeSideLabel(layer), action: copyToOppositeSide },
        { label: '绑定当前部件', disabled: !state.project.viewState.selected.length && state.project.viewState.paintScope !== 'assembly', action: () => {
          const target = targetForNewLayer();
          commit(() => { Object.assign(layer, target); delete layer.migrationPending; });
        } },
        { label: '贴合另一个表面', action: () => setTool('place') },
        ] : []),
        { label: '复制图层', action: duplicateLayer },
        { label: '上移', action: () => moveLayer(layer, 1) },
        { label: '下移', action: () => moveLayer(layer, -1) },
        { label: '重命名', action: () => renameLayer(layer) },
        null,
        { label: '删除图层', action: deleteLayer, danger: true }
      ]);
    });
    row.addEventListener('dragstart', e => e.dataTransfer.setData('text/plain', layer.layerId));
    row.addEventListener('dragover', e => e.preventDefault());
    row.addEventListener('drop', e => {
      e.preventDefault();
      const identity = e.dataTransfer.getData('text/plain');
      if (identity === layer.layerId) return;
      commit(() => {
        const index = state.project.layers.findIndex(item => item.layerId === identity);
        if (index < 0) return;
        const [moved] = state.project.layers.splice(index, 1);
        const destination = state.project.layers.indexOf(layer);
        state.project.layers.splice(destination, 0, moved);
      });
    });
    $('#layers').append(row);
  }
}

function renameLayer(layer) {
  const row = [...$('#layers').children].find(item => item.dataset.layerId === layer.layerId);
  const name = row?.querySelector('.layer-name');
  if (!name || name.querySelector('input')) return;
  const input = document.createElement('input');
  input.className = 'layer-rename'; input.value = layer.name; input.maxLength = 120;
  input.setAttribute('aria-label', '图层名称');
  row.draggable = false;
  name.replaceChildren(input);
  let finished = false;
  const finish = save => {
    if (finished) return;
    finished = true;
    const value = input.value.trim();
    if (save && value && value !== layer.name) commit(() => { layer.name = value; });
    else renderLayers();
  };
  input.addEventListener('blur', () => finish(true));
  input.addEventListener('keydown', event => {
    event.stopPropagation();
    if (event.key === 'Enter' || event.key === 'Escape') { event.preventDefault(); finish(event.key === 'Enter'); }
  });
  input.focus(); input.select();
}

function renderEditor() {
  invalidateScene();
  const layer = activeLayer();
  if (decalEditor.editingId !== state.layerId) {
    decalEditor.crop = false;
    decalEditor.editingId = state.layerId;
  }
  renderToolHint();
  const imageLight = isArtwork(layer);
  document.querySelector('[data-tool="select"]').classList.toggle('active', state.tool === 'select' && !imageLight);
  if (state.tool === 'faces') renderSelectionGeometry();
  else if (imageLight || layer?.kind === 'emission') clearSelectionGeometry();
  $('#layer-properties').hidden = isBrushTool(state.tool) || !imageLight && layer?.kind !== 'emission';
  $('#layer-property-name').textContent = layer?.name || '';
  $('#layer-property-target').textContent = layer ? layerTargetLabel(layer) : '';
  $('#decal-properties').hidden = !imageLight;
  timeline.render();
  renderLightEditor();
  if (imageLight) {
    const cylinder = layer.projection.type === 'cylinder';
    const surface = layer.projection.type === 'surface';
    const panel = layer.projection.panel === true;
    $('#edit-faces').textContent = layer.coverageMode === 'faces' ? '编辑选面' : '限定选面';
    const side = layer.projection.side || planeSide(layer.projection.normal);
    const end = isEndSide(side);
    $('#copy-to-back').textContent = oppositeSideLabel(layer);
    $('#decal-side').closest('label').hidden = cylinder || surface || panel;
    for (const option of $('#decal-side').options) {
      option.hidden = option.value === 'view' ? side !== 'view' : isEndSide(option.value) !== end;
    }
    $('#decal-side').value = side;
    for (const option of $('#decal-projection').options) {
      if (['plane', 'end'].includes(option.value)) option.hidden = surface || cylinder || panel;
      if (option.value === 'panel') option.hidden = !panel && layer.coverageMode !== 'faces';
      if (option.value === 'surface') option.textContent = surface && layer.projection.fromView ? '表面贴合 · 按视角' : '表面贴合';
    }
    $('#decal-projection').value = panel ? 'panel' : surface ? 'surface' : cylinder ? 'cylinder' : end ? 'end' : 'plane';
    $('#cylinder-settings').hidden = !cylinder;
    $('#decal-axis').value = String(layer.projection.axis ?? 'auto');
    $('#decal-angle').value = Number((layer.placement.angle || 0).toFixed(2));
    $('#decal-scale').value = Number((layer.placement.scale || 1).toFixed(3));
    $('#decal-x').value = Number(((layer.placement.x || 0) * 1000).toFixed(3));
    $('#decal-y').value = Number(((layer.placement.y || 0) * 1000).toFixed(3));
    if (cylinder) {
      const scale = layer.placement.scale || 1;
      $('#decal-wrap').value = Math.min(360, Number(THREE.MathUtils.radToDeg(layer.projection.width * scale / layer.projection.radius).toFixed(1)));
      $('#decal-wrap-height').value = Number((layer.projection.height * scale * 1000).toFixed(2));
    }
  }
}

function applies(layer, part) {
  return appearance.applies(layer, part);
}

function refreshAppearance() {
  if (!state.assembly) return Promise.resolve();
  invalidateScene();
  const pending = appearance.refresh(state.project, state.meshes);
  pending.then(invalidateScene, error => { invalidateScene(); handleError(error); });
  return pending;
}

const baseImages = installBaseImages({
  library: () => state.library,
  importFile: async file => {
    const image = await importMedia(file);
    if (!image) return null;
    state.library = await api('/api/library');
    renderLibrary();
    return image;
  }
});

function renderPaintPanel() {
  const container = $('#components');
  for (const part of state.assembly.parts.filter(part => part.active && !part.previewOmitted)) {
    const row = [...container.querySelectorAll('.component-row')].find(item => item.querySelector('[data-instance-id]')?.dataset.instanceId === part.instanceId);
    if (!row) continue;
    row.querySelector('.color-choice')?.remove();
    row.dataset.colorPart = part.instanceId;
    row.classList.toggle('active', state.project.viewState.selected.includes(part.instanceId));
    const palette = document.createElement('div');
    palette.className = 'color-choice';
    const colors = [...(state.project.colors || [])].reverse().filter(item => item.coverageMode !== 'quads' && applies(item, part));
    const latest = colors.find(item => item.kind !== 'baseImage');
    const background = colors.find(item => item.kind === 'baseImage');
    const current = latest?.color || '#808080';
    palette.innerHTML = '<input type="color"><button type="button" class="part-base" aria-haspopup="dialog">底图图片</button>';
    const color = palette.querySelector('[type=color]'), button = palette.querySelector('.part-base');
    color.value = current;
    color.setAttribute('aria-label', part.label + '颜色');
    button.classList.toggle('active', Boolean(background));
    button.title = background ? part.label + ' · ' + background.name : '为' + part.label + '设置底图图片或输入色值';
    button.setAttribute('aria-label', part.label + '底图图片');
    const paintTarget = part.paintSourceId || part.instanceId;
    const target = { target: { scope: 'components', componentInstanceIds: [paintTarget], assemblyWeaponIds: [...state.assembly.linkedWeaponIds],
      ...(part.role === 'ammo' ? { ammoHosts: [part.hostEntityId] } : {}) }, coverageMode: 'whole', coverage: {}, coverageSources: {} };
    const selectPart = () => {
      if (state.tool === 'faces' || state.tool === 'copyPanel') setTool('select');
      state.project.viewState.selected = [part.instanceId]; state.project.viewState.selectedQuads = {};
      state.project.viewState.paintScope = 'selection'; state.layerId = null;
      for (const item of container.children) item.classList.toggle('active', item.dataset.colorPart === part.instanceId);
      renderEditor(); renderSelectionGeometry();
    };
    color.addEventListener('input', () => { selectPart(); previewColor(target, color.value); });
    color.addEventListener('change', () => { finishColorGesture(); renderComponents(); });
    button.addEventListener('click', () => baseImages.open(part, background, latest?.color, (image, hex) => {
      commit(() => {
        selectPart();
        if (hex) writeColor(target, hex);
        const colors = state.project.colors;
        const previous = colors.indexOf(background);
        let layerId;
        if (previous >= 0) {
          const remaining = withoutPaintTargets(background, [part]);
          if (remaining) colors[previous] = remaining;
          else {
            colors.splice(previous, 1);
            layerId = background.layerId;
          }
        }
        if (image) colors.push({ ...target, ...image, enabled: true, kind: 'baseImage',
          layerId: layerId || crypto.randomUUID(), weaponId: state.project.activeWeaponId });
      });
      if (image?.animation) timeline.restart();
      $('#status').textContent = part.label + (image ? ' · 已应用底图图片' : background ? ' · 已移除底图' : ' · 已应用配色');
    }));
    row.insertBefore(palette, row.querySelector('.visibility-button'));
  }
}

function writeColor(target, color) {
  const key = JSON.stringify([target.target, target.coverageMode, target.coverage]);
  state.project.colors ||= [];
  const index = state.project.colors.findIndex(item => item.kind !== 'baseImage' && JSON.stringify([item.target, item.coverageMode, item.coverage]) === key);
  const existing = index >= 0 ? state.project.colors.splice(index, 1)[0] : { layerId: crypto.randomUUID(), weaponId: state.project.activeWeaponId, kind: 'fill', name: '部件配色', enabled: true, opacity: 1, roughness: .65, metalness: .2 };
  state.project.colors.push({ ...existing, ...target, color });
  state.layerId = null;
}

function applyColor(target = targetForNewLayer(), color = $('#paint-color').value) {
  commit(() => writeColor(target, color), { colorOnly: true });
  renderPaintPanel();
  $('#status').textContent = '颜色已应用到所选目标';
}

let colorBefore = null;
function previewColor(target, color) {
  colorBefore ||= clone(state.project);
  writeColor(target, color);
  refreshAppearance();
}

function finishColorGesture() {
  if (!colorBefore) return;
  recordEdit(colorBefore);
  colorBefore = null;
  renderEditor();
  renderPaintPanel();
}

function showInspector(name) {
  for (const button of document.querySelectorAll('[data-inspector]')) {
    const active = button.dataset.inspector === name;
    button.classList.toggle('active', active);
    button.setAttribute('aria-selected', String(active));
  }
  for (const id of ['layers', 'materials']) $('#' + id + '-panel').hidden = id !== name;
}

function lightSettings(layer) {
  const baseline = isArtwork(layer) ? { color: '#ffffff', intensity: 2, maximum: 2 } : { color: layer.color || DEFAULT_LIGHT.color };
  return { ...DEFAULT_LIGHT, ...baseline, ...layer.emission };
}

const lightControls = $('#light-template').content.firstElementChild.cloneNode(true);
$('#layer-light-host').append(lightControls);

const lightFields = {
  color: 'emission-color', intensity: 'emission-strength', mode: 'emission-effect',
  minimum: 'light-minimum', maximum: 'light-maximum', period: 'light-period',
  speed: 'light-speed', width: 'light-width', direction: 'light-direction'
};

function renderLightEditor() {
  if (!state.project) return;
  const image = $('#mask-dialog').open;
  const layer = activeLayer();
  const inline = layer?.kind === 'emission' && !image && !isBrushTool(state.tool);
  const mode = imageLightMode(layer?.emission);
  const original = isArtwork(layer) && mode === 'original' && !image;
  if (isArtwork(layer)) {
    for (const button of document.querySelectorAll('[data-image-light]')) {
      button.setAttribute('aria-pressed', String(button.dataset.imageLight === mode));
    }
    $('#image-light-hint').textContent = mode === 'original'
      ? (layer.animation ? '逐帧跟随原图颜色，透明处不发光。' : '按每个像素的原色发光，透明处不发光。')
      : mode === 'custom' ? '已使用自定义区域。切换原色发光会保留这些区域。' : '选「原色发光」即可让整张贴花发光。';
  }
  const host = $(image ? '#image-light-host' : original ? '#original-light-host' : '#layer-light-host');
  if (lightControls.parentElement !== host) host.append(lightControls);
  $('#layer-light-host').hidden = !inline;
  $('#original-light-host').hidden = !original;
  if (!image && !inline && !original) return;
  const light = image ? lightRegions.settings : lightSettings(layer);
  if (image) $('#emission-enabled').checked = light.enabled;
  lightControls.hidden = image && !light.enabled;
  $('#light-color-field').hidden = image || original;
  $('#light-strength-field').hidden = light.mode === 'breathe';
  $('#breathe-controls').hidden = light.mode !== 'breathe';
  $('#flow-controls').hidden = light.mode !== 'flow';
  for (const [key, id] of Object.entries(lightFields)) {
    $('#' + id).value = key === 'width' ? Math.round(light[key] * 10000) / 100 : light[key];
  }
}

function setFlowRange(light, bounds) {
  if (light.mode !== 'flow') return light;
  if (bounds.isEmpty()) throw new Error('请先选择流光覆盖的部件');
  return { ...light, range: [bounds.min.x, Math.max(bounds.min.x + .0001, bounds.max.x)] };
}

function writeLightControl(key, input) {
  const image = $('#mask-dialog').open;
  const layer = image ? state.project.layers.find(item => item.layerId === lightRegions.layerId) : activeLayer();
  if (!layer) return;
  const light = image ? { ...lightRegions.settings } : lightSettings(layer);
  if (input.type === 'number' && (!input.value || !input.checkValidity())) {
    renderLightEditor();
    throw new Error('发光参数超出输入范围');
  }
  const value = input.type === 'number' ? input.valueAsNumber : input.value;
  light[key] = key === 'width' ? value / 100 : value;
  if (key === 'minimum') light.maximum = Math.max(light.minimum, light.maximum);
  if (key === 'maximum') light.minimum = Math.min(light.minimum, light.maximum);
  const updated = light.mode === 'flow' && !light.range ? setFlowRange(light, layerBounds(layer)) : light;
  if (image) {
    lightRegions.settings = updated;
    renderLightEditor();
  } else commit(() => { layer.emission = updated; });
}

function setEnvironment() {
  hemisphere.intensity = 2.1;
  keyLight.intensity = 2.6;
  rimLight.intensity = 1.8;
  scene.environmentIntensity = .8;
}

// A draft belongs to the current picking gesture. Committed masks belong
// to one image layer and never implicitly restrict brushes or base textures.
function currentFaces() {
  const layer = activeDecal();
  if (!layer) return state.faceDraft || {};
  return layer.coverageMode === 'faces' && !layer.migrationPending ? layer.coverage : {};
}

function renderFaceControls() {
  const editing = state.tool === 'faces';
  $('#face-controls').hidden = !editing;
  $('#paint-scope').disabled = editing;
  $('#paint-scope option[value=selection]').textContent = editing ? '所选面' : '所选部件';
  if (!editing) return;
  const layer = activeDecal(), coverage = currentFaces();
  const count = Object.values(coverage).reduce((n, faces) => n + faces.length, 0);
  $('#face-summary').textContent = (layer ? '当前贴花' : '新贴花') + (count ? ' · 已选 ' + count + ' 面' : ' · 点击面板');
  $('#face-fit').hidden = $('#face-unlock').hidden = !layer || !count;
  $('#face-done').textContent = layer ? '完成' : count ? '添加贴花' : '退出选面';
  $('#paint-scope').value = 'selection';
  for (const id of ['import-image', 'import-cylinder', 'add-text']) $('#' + id).disabled = !count;
  $('#add-emission').disabled = true;
  for (const button of document.querySelectorAll('[data-face-op]')) {
    const active = state.faceOperation === button.dataset.faceOp;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  }
}

function selectPanel(hit, event) {
  const mesh = paintMesh(hit.object), part = mesh.userData.part, id = part.instanceId;
  const layer = activeDecal();
  if (part.role === 'ammo') return toast('同步弹药使用多个模型，请切换到视角工具，按部件贴花');
  const copying = state.tool === 'copyPanel';
  if (copying && !layer) return setTool('select');
  if (!copying && layer && !applies({ ...layer, enabled: true, coverageMode: 'whole' }, part)) {
    return toast('请在当前贴花所属的部件上选面');
  }
  const faces = panelFaces(mesh.geometry.attributes.position.array, hit.faceIndex,
    Number($('#face-angle').value), mesh.userData.opticInterior);
  if (!faces.length) return toast('此处为受保护区域或无效表面');
  if (copying) {
    const copy = clone(layer);
    Object.assign(copy, faceMask({ [id]: faces }, state.meshes), {
      layerId: crypto.randomUUID(), name: layer.name + ' 副本',
      target: { scope: 'components', componentInstanceIds: [id], assemblyWeaponIds: [part.hostEntityId] }
    });
    delete copy.ammoSource;
    delete copy.migrationPending;
    alignToPanel(copy);
    commit(() => {
      state.project.layers.splice(state.project.layers.indexOf(layer) + 1, 0, copy);
      state.layerId = copy.layerId;
      state.project.viewState.selected = [id];
    });
    setTool('select');
    return;
  }
  const operation = event.ctrlKey ? 'remove' : event.shiftKey ? 'add' : state.faceOperation;
  const current = currentFaces();
  const next = changeFaces(current, id, faces, operation);
  if (layer && !Object.keys(next).length) return toast('需保留至少一块面。要恢复原范围，请点“解除限制”');
  if (JSON.stringify(current) === JSON.stringify(next)) return;
  if (operation !== 'remove') state.lastHit = hit;
  if (layer) {
    const mask = faceMask(next, state.meshes);
    commit(() => {
      Object.assign(layer, mask);
      delete layer.migrationPending;
    });
  } else {
    state.faceDraft = next;
    Object.assign(state.project.viewState, { selected: Object.keys(next), selectedQuads: {}, paintScope: 'selection' });
    renderComponents();
    renderSelectionGeometry();
  }
}

function artworkTarget() {
  if (state.tool !== 'faces') return targetForNewLayer();
  const coverage = currentFaces(), ids = Object.keys(coverage);
  if (!ids.length) throw new Error('先单击要贴图的面板');
  return { target: { scope: 'components', componentInstanceIds: ids, assemblyWeaponIds: [...state.assembly.linkedWeaponIds] },
    ...faceMask(coverage, state.meshes) };
}

function clearSelectionGeometry() {
  invalidateScene();
  for (const outline of [...selections.children]) { outline.geometry.dispose(); outline.material.dispose(); selections.remove(outline); }
}

function renderSelectionGeometry() {
  clearSelectionGeometry();
  const view = state.project.viewState;
  const editing = state.tool === 'faces';
  if (!editing && (activeDecal() || activeLayer()?.kind === 'emission' || isBrushTool(state.tool))) return;
  const panel = editing && (activeDecal() || faceMask(currentFaces(), state.meshes));
  for (const [identity, mesh] of state.meshes) {
    if (!mesh.visible) continue;
    const selected = editing ? facesForPart(panel, mesh.userData.part) : view.selectedQuads?.[identity] || [];
    const whole = !editing && (view.paintScope === 'assembly' || view.selected.includes(identity) && !selected.length);
    if (!selected.length && !whole) continue;
    const mask = panel || { coverageMode: whole ? 'whole' : 'quads', coverage: { [identity]: selected } };
    const geometry = appearance.geometry(mesh, mask);
    const fillGeometry = geometry === mesh.geometry ? geometry.clone() : geometry;
    const fill = new THREE.Mesh(fillGeometry, new THREE.MeshBasicMaterial({ color: '#3474ff', transparent: true,
      opacity: editing && activeDecal() ? .1 : .23, side: THREE.DoubleSide, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -3 }));
    const order = editing ? 2100 : 9;
    fill.matrixAutoUpdate = false; fill.userData.instanceId = identity; fill.renderOrder = order; selections.add(fill);
    for (const [index, outline] of selectionOutlines(fillGeometry, whole, outlineResolution).entries()) {
      if (editing) outline.material.transparent = true;
      outline.matrixAutoUpdate = false; outline.userData.instanceId = identity;
      outline.renderOrder = order + 1 + index; selections.add(outline);
    }
  }
  applyDisplayTransforms();
}

function setTool(tool, placeFromView = false) {
  tool = ['place', 'paint', 'lightPaint', 'faces', 'copyPanel'].includes(tool) ? tool : 'select';
  if (tool !== 'faces' || state.tool !== 'faces') {
    state.faceDraft = {};
    state.faceOperation = 'replace';
  }
  state.placeFromView = tool === 'place' && placeFromView;
  if (tool !== state.tool) finishBrush();
  state.tool = tool;
  if (state.project) state.project.viewState.mode = tool;
  $('#brush-controls').hidden = !isBrushTool(tool);
  $('#paint-color').closest('label').hidden = tool === 'lightPaint';
  $('#brush-light-color').hidden = tool !== 'lightPaint';
  if (isBrushTool(tool)) $('#brush-shape').value = state.brushShapes[tool];
  if (!isBrushTool(tool)) $('#brush-cursor').hidden = true;
  decalEditor.interactive = tool === 'select';
  controls.enableRotate = true;
  document.querySelectorAll('[data-tool]').forEach(button => button.classList.toggle('active', button.dataset.tool === tool && (tool === 'faces' || !activeDecal())));
  $('[data-tool=faces]').setAttribute('aria-pressed', String(tool === 'faces'));
  $('[data-tool=paint]').setAttribute('aria-pressed', String(tool === 'paint'));
  $('#paint-emission').setAttribute('aria-pressed', String(tool === 'lightPaint'));
  $('#scene').style.cursor = tool === 'select' ? 'grab' : 'crosshair';
  renderToolHint();
  renderComponents();
  renderEditor();
  if (tool !== 'faces') renderSelectionGeometry();
}

function renderToolHint() {
  const shape = state.brushShapes[state.tool];
  const hint = { freehand: '拖动绘制', line: '从起点拖到终点', curve: '拖出弧线 · Shift 切换弯曲方向',
    circle: '从圆心向外拖出半径' }[shape];
  $('#viewport-hint').textContent = state.tool === 'copyPanel' ? '旋转视图后点击目标面板，副本将铺满该面 · Esc 取消' :
    state.tool === 'faces' ?
    (activeDecal() ? '点击面板限制当前贴花' : '点击面板后直接添加贴花或文字') + ' · Shift 加选 · Ctrl 减选 · 拖动旋转' :
    state.tool === 'place' ? (state.placeFromView ? '转到想要的视角，单击表面确定朝向' : '单击模型表面重新定位') + ' · Esc 取消' :
    state.tool === 'select' && activeDecal()?.projection.panel ? '拖动图片调整构图 · 拖边角缩放 · Alt＋拖动旋转视图' :
    state.tool === 'select' && activeDecal()?.projection.type === 'surface' ?
      (activeDecal().projection.fromView ? '按视角贴合 · 重新定位恢复自动朝向' : '拖动图片沿表面移动 · 拖边角缩放') + ' · Alt＋拖动旋转视图' :
    hint ? hint + ' · Alt＋拖动旋转' : '拖动旋转 · 单击选择部件 · Ctrl 多选 · 按住 B 临时画笔';
}

function hitTest(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.set((event.clientX - rect.left) / rect.width * 2 - 1, 1 - (event.clientY - rect.top) / rect.height * 2);
  raycaster.setFromCamera(mouse, camera);
  return raycaster.intersectObjects([...state.meshes.values()].filter(mesh => mesh.visible), false)[0];
}

function paintMesh(mesh) {
  return state.meshes.get(mesh.userData.part.paintSourceId) || mesh;
}

function selectHit(hit, event) {
  const part = hit.object.userData.part;
  state.lastHit = hit;
  state.project.viewState.paintScope = 'selection';
  state.layerId = null;
  const previous = state.project.viewState.selected;
  state.project.viewState.selected = event.shiftKey || event.ctrlKey
    ? previous.includes(part.instanceId) ? previous.filter(id => id !== part.instanceId) : [...previous, part.instanceId]
    : [part.instanceId];
  state.project.viewState.selectedQuads = {};
  renderComponents(); renderLayers(); renderEditor(); renderSelectionGeometry(); scheduleSave();
}

function surfaceTarget(hit, layer) {
  if (!hit) return null;
  const mesh = paintMesh(hit.object), part = mesh.userData.part;
  if (!applies(layer, part) || mesh.userData.opticInterior?.has(hit.faceIndex)) return null;
  if (!containsFace(layer, part, hit.faceIndex)) return null;
  const local = hit.object.worldToLocal(hit.point.clone());
  const origin = local.clone().applyMatrix4(mesh.userData.assembled);
  const normal = hit.face.normal.clone().applyNormalMatrix(new THREE.Matrix3().getNormalMatrix(mesh.userData.assembled));
  return { mesh, part, hit, local, origin, normal };
}

function attachSurface(layer, target, grab = null, fromView = false, direction = null, up = null) {
  const { mesh, part, hit, local } = target;
  const old = layer.projection, previous = grab ? old : null;
  const view = direction || (fromView && previous ? new THREE.Vector3(...previous.normal) :
    !fromView ? camera.getWorldDirection(new THREE.Vector3()).negate() :
    camera.position.clone().sub(hit.point).normalize());
  const projection = fitSurface(mesh, local, hit.face.normal, view,
    up || new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1), previous, fromView,
    direction ? null : camera.position.clone().sub(hit.point), projectionMeshes(layer));
  if (fromView) projection.fromView = true;
  layer.projection = { ...projection, width: old.width, height: old.height };
  layer.anchor = { instanceId: part.instanceId, triangle: hit.faceIndex, localPosition: local.toArray(),
    assembledTransform: clone(part.assembledTransform) };
  // The filtered exterior can sit slightly above an inset or a bevel.
  // Keep the texel under the pointer even when changing the local frame.
  const component = axis => target.normal.dot(new THREE.Vector3(...projection[axis]));
  const offset = surfaceUV(projection.fit, 0, 0, 0, component('u'), component('v'), component('normal'));
  layer.placement.x = (offset?.x || 0) - (grab?.x || 0);
  layer.placement.y = (offset?.y || 0) - (grab?.y || 0);
}

function placeHit(hit) {
  const layer = activeLayer();
  if (!layer?.imageHash) { toast('请先选择一个贴花图层'); return; }
  const target = surfaceTarget(hit, layer);
  if (!target) { toast('请在此贴花所属的部件内选择表面'); return; }
  commit(() => {
    const editable = editableLayer(), projection = editable.projection;
    if (projection.type === 'cylinder') {
      const frame = decalEditor.frame(editable, false);
      const delta = target.origin.clone().sub(frame.axisOrigin);
      editable.placement.x = projection.radius * Math.atan2(delta.dot(frame.radialU), delta.dot(frame.radialNormal));
      editable.placement.y = delta.dot(frame.v);
      return;
    }
    attachSurface(editable, target, null, state.placeFromView);
  });
  state.lastHit = hit;
  setTool('select');
}

const decalEditor = new DecalEditor({ canvas: renderer.domElement, viewport: $('#viewport'), camera, controls,
  layer: activeDecal, meshes: () => state.meshes, applies,
  surfaceHit: (event, layer) => surfaceTarget(hitTest(event), layer),
  moveSurface: (layer, target, grab) => attachSurface(layer, target, grab, Boolean(layer.projection.fromView)),
  displayAnchor: identity => state.project.viewState.selected.map(id => state.meshes.get(id))
    .find(mesh => mesh?.userData.part.paintSourceId === identity),
  begin: () => {
    gestureBefore = clone(state.project);
    state.gestureLayerId = state.layerId;
    try { editableLayer(); } catch (error) { gestureBefore = null; handleError(error); return false; }
    closeContextMenu();
  },
  change: () => { refreshAppearance(); renderSelectionGeometry(); },
  end: changed => {
    if (changed && gestureBefore) {
      recordEdit(gestureBefore);
      renderLayers(); renderEditor();
    } else if (gestureBefore && state.layerId !== state.gestureLayerId) {
      state.project = gestureBefore; state.layerId = state.gestureLayerId;
      renderLayers(); refreshAppearance();
    }
    gestureBefore = null;
  }
});
let lastPointer = null;
let paintStroke = null;
let temporaryBrush = null;

function paintSurface(event) {
  const hit = hitTest(event);
  if (!hit) return;
  const mesh = paintMesh(hit.object), part = mesh.userData.part;
  if (paintStroke.ids.length && !paintStroke.ids.includes(part.instanceId)) return;
  if (paintStroke.lockFirst) {
    paintStroke.ids = [part.instanceId];
    paintStroke.lockFirst = false;
  }
  const position = hit.object.worldToLocal(hit.point.clone());
  const radius = THREE.MathUtils.clamp(Number($('#brush-size').value) || 8, .5, 60) / 1000;
  const previous = paintStroke.layer?.brush.stamps.at(-1);
  if (previous?.partId === part.instanceId && new THREE.Vector3(...previous.position).distanceTo(position) < radius * .3) return;
  if (!paintStroke.layer || paintStroke.layer.brush.stamps.length >= 4096) {
    const light = paintStroke.light;
    const layer = { layerId: crypto.randomUUID(), weaponId: state.project.activeWeaponId,
      kind: light ? 'emission' : 'stroke', name: light ? '手绘发光' : '画笔', enabled: true,
      opacity: paintStroke.opacity, color: paintStroke.color, roughness: .65, metalness: .2,
      target: { scope: 'components', componentInstanceIds: [], assemblyWeaponIds: [state.project.activeWeaponId] },
      coverageMode: 'whole', coverage: {}, brush: { hardness: .7, shape: paintStroke.shape, stamps: [] } };
    if (light) layer.emission = { ...light };
    state.project.layers.push(layer); paintStroke.layer = layer;
  }
  const layer = paintStroke.layer;
  if (!layer.target.componentInstanceIds.includes(part.instanceId)) layer.target.componentInstanceIds.push(part.instanceId);
  if (part.role === 'ammo') {
    layer.target.ammoHosts = [part.hostEntityId];
    const bounds = new THREE.Box3().setFromBufferAttribute(mesh.geometry.attributes.position);
    layer.ammoSource = { unitId: part.unitId, componentId: part.componentId, instanceId: part.instanceId,
      bounds: [bounds.min.toArray(), bounds.max.toArray()], assembledTransform: clone(part.assembledTransform) };
  }
  layer.brush.stamps.push({ position: position.toArray(), normal: hit.face.normal.toArray(), radius,
    partId: part.instanceId, unitId: part.unitId });
  paintStroke.changed = true;
}

function drawBrushGuide(stroke, end) {
  const canvas = $('#brush-guide');
  if (!stroke) { canvas.hidden = true; return; }
  const rect = renderer.domElement.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width));
  canvas.height = Math.max(1, Math.round(rect.height));
  const context = canvas.getContext('2d');
  const points = brushPath(stroke.shape, stroke.start, end, 3, end.shiftKey);
  canvas.hidden = false;
  context.beginPath();
  points.forEach(({ clientX, clientY }, index) => {
    const x = clientX - rect.left, y = clientY - rect.top;
    if (index) context.lineTo(x, y);
    else context.moveTo(x, y);
  });
  context.lineWidth = 4; context.strokeStyle = '#fff'; context.stroke();
  context.lineWidth = 2; context.strokeStyle = stroke.color; context.stroke();
}

renderer.domElement.addEventListener('pointerdown', event => {
  if (!isBrushTool(state.tool) || event.button !== 0 || event.altKey || paintStroke) return;
  const shape = state.brushShapes[state.tool];
  const hit = hitTest(event);
  if (!hit && shape === 'freehand') return;
  const selected = state.project.viewState.selected.map(id => state.meshes.get(id)).filter(Boolean);
  const lightTool = state.tool === 'lightPaint';
  const whole = lightTool && state.project.viewState.paintScope === 'assembly' && !state.project.viewState.exploded;
  const ids = whole ? [] : selected.map(mesh => paintMesh(mesh).userData.part.instanceId);
  if (!whole && !ids.length && hit) ids.push(paintMesh(hit.object).userData.part.instanceId);
  const color = $(lightTool ? '#paint-light-color' : '#paint-color').value;
  const light = lightTool ? { ...DEFAULT_LIGHT, color, enabled: true } : null;
  event.preventDefault(); event.stopImmediatePropagation();
  renderer.domElement.focus({ preventScroll: true });
  colorBefore = clone(state.project);
  controls.enabled = false;
  renderer.domElement.setPointerCapture(event.pointerId);
  const start = { clientX: event.clientX, clientY: event.clientY };
  paintStroke = { pointerId: event.pointerId, ids, lockFirst: !whole && !ids.length, light,
    shape, color, opacity: Number($('#brush-opacity').value) / 100, start, lastPoint: start };
  if (shape === 'freehand') {
    paintSurface(event);
    refreshAppearance();
  } else drawBrushGuide(paintStroke, event);
}, true);
renderer.domElement.addEventListener('pointermove', event => {
  if (!paintStroke || event.pointerId !== paintStroke.pointerId) return;
  if (paintStroke.shape !== 'freehand') { drawBrushGuide(paintStroke, event); return; }
  const previous = paintStroke.lastPoint;
  const distance = Math.hypot(event.clientX - previous.clientX, event.clientY - previous.clientY);
  const steps = Math.max(1, Math.ceil(distance / Math.max(3, (state.brushRadiusPixels || 8) * .35)));
  for (let index = 1; index <= steps; index++) paintSurface({
    clientX: previous.clientX + (event.clientX - previous.clientX) * index / steps,
    clientY: previous.clientY + (event.clientY - previous.clientY) * index / steps
  });
  paintStroke.lastPoint = { clientX: event.clientX, clientY: event.clientY };
  refreshAppearance();
}, true);
function finishBrush(event) {
  if (!paintStroke || event?.pointerId !== undefined && event.pointerId !== paintStroke.pointerId) return;
  if (paintStroke.shape !== 'freehand' && event?.type === 'pointerup') {
    const samples = brushPath(paintStroke.shape, paintStroke.start, event,
      Math.max(2, (state.brushRadiusPixels || 8) * .28), event.shiftKey);
    for (const point of samples) paintSurface(point);
    if (paintStroke.changed) refreshAppearance();
  }
  const { changed, pointerId, layer, light } = paintStroke;
  paintStroke = null;
  drawBrushGuide(null);
  pointerStart = null;
  controls.enabled = true;
  if (renderer.domElement.hasPointerCapture(pointerId)) renderer.domElement.releasePointerCapture(pointerId);
  if (changed) {
    state.layerId = light && layer ? layer.layerId : null;
    finishColorGesture();
  }
  else colorBefore = null;
  renderLayers(); renderComponents(); renderEditor();
}
window.addEventListener('pointerup', finishBrush, true);
window.addEventListener('pointercancel', finishBrush, true);
renderer.domElement.addEventListener('lostpointercapture', finishBrush);

function releaseTemporaryBrush() {
  if (!temporaryBrush) return;
  const previous = temporaryBrush;
  temporaryBrush = null;
  finishBrush();
  state.layerId = previous.layerId;
  setTool(previous.tool);
  if (previous.tool === 'faces' && previous.generation === state.loadGeneration) {
    state.faceDraft = previous.draft;
    state.faceOperation = previous.operation;
    renderFaceControls();
  }
  renderLayers(); renderEditor();
}
window.addEventListener('keyup', event => {
  if (event.code === 'KeyB' || event.key.toLowerCase() === 'b') releaseTemporaryBrush();
});
window.addEventListener('blur', () => { finishBrush(); releaseTemporaryBrush(); });
document.addEventListener('visibilitychange', () => {
  if (document.hidden) { finishBrush(); releaseTemporaryBrush(); }
});
renderer.domElement.addEventListener('pointermove', event => {
  const cursor = $('#brush-cursor');
  const hit = isBrushTool(state.tool) && !event.altKey ? hitTest(event) : null;
  cursor.hidden = !hit;
  if (!hit) return;
  const rect = $('#viewport').getBoundingClientRect();
  const radius = THREE.MathUtils.clamp(Number($('#brush-size').value) || 8, .5, 60) / 1000;
  const pixels = radius / Math.max(hit.distance, .001) * rect.height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
  state.brushRadiusPixels = pixels;
  cursor.style.left = `${event.clientX - rect.left}px`; cursor.style.top = `${event.clientY - rect.top}px`;
  cursor.style.width = cursor.style.height = `${Math.max(2, pixels * 2)}px`;
});
renderer.domElement.addEventListener('pointerleave', () => { $('#brush-cursor').hidden = true; });
renderer.domElement.addEventListener('pointerdown', event => { pointerStart = { x: event.clientX, y: event.clientY, button: event.button, moved: false }; });
renderer.domElement.addEventListener('pointermove', event => {
  if (pointerStart && Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 5) {
    pointerStart.moved = true;
    closeContextMenu();
  }
});
renderer.domElement.addEventListener('pointerup', event => {
  const start = pointerStart;
  pointerStart = null;
  lastPointer = start;
  if (event.button !== 0 || !start || start.moved) return;
  try {
    const hit = hitTest(event);
    if (!hit) return;
    if (state.tool === 'select') selectHit(hit, event);
    else if (state.tool === 'faces' || state.tool === 'copyPanel') selectPanel(hit, event);
    else if (state.tool === 'place') placeHit(hit);
  } catch (error) { handleError(error); }
});
renderer.domElement.addEventListener('contextmenu', event => {
  event.preventDefault();
  if (state.tool === 'faces' || state.tool === 'copyPanel') return;
  if (lastPointer?.button === 2 && lastPointer.moved) return;
  const hit = hitTest(event);
  if (hit && !hitIsSelected(hit)) selectHit(hit, {});
  if (hit) state.lastHit = hit;
  const hasTarget = state.project.viewState.paintScope === 'assembly' || state.project.viewState.selected.length > 0;
  const items = [
    { label: '选择颜色', action: () => {
      if ($('#assembly-content').hidden) $('#assembly-toggle').click();
      $('#color-panel').parentElement.open = true;
      $('#paint-color').click();
    }, disabled: !hasTarget },
    { label: '给选区添加贴花', action: () => $('#import-image').click(), disabled: !hasTarget },
    { label: '给选区添加文字', action: () => $('#add-text').click(), disabled: !hasTarget },
    null
  ];
  if (hit) {
    const identity = hit.object.userData.part.instanceId;
    items.push({ label: '仅显示此部件', action: () => {
      state.project.viewState.selected = [identity];
      $('#isolate').click();
    } });
    items.push({ label: '隐藏此部件', action: () => commit(() => {
      state.project.viewState.hiddenParts = [...new Set([...(state.project.viewState.hiddenParts || []), identity])];
    }, { viewOnly: true, editor: false }) });
  }
  items.push({ label: '显示全部部件', action: () => $('#show-all').click() },
    { label: '清除选区', action: () => $('#clear-selection').click() },
    { label: '适应视图', action: () => chooseView() });
  openContextMenu(event, items);
});
renderer.domElement.addEventListener('dragover', event => { event.preventDefault(); event.dataTransfer.dropEffect = 'copy'; });
renderer.domElement.addEventListener('drop', async event => {
  event.preventDefault();
  if (state.tool === 'copyPanel') return;
  const point = { clientX: event.clientX, clientY: event.clientY };
  try {
    const hit = hitTest(point);
    if (!hit) throw new Error('请把图片拖到模型表面');
    if (state.tool === 'faces') {
      if (!Object.keys(currentFaces()).length) selectPanel(hit, event);
      if (!currentFaces()[paintMesh(hit.object).userData.part.instanceId]?.includes(hit.faceIndex)) throw new Error('请把图片拖到所选面内');
    } else if (!hitIsSelected(hit) && state.project.viewState.paintScope !== 'assembly') selectHit(hit, {});
    state.lastHit = hit;
    const files = [...event.dataTransfer.files].filter(item => isMP4(item) || item.type.startsWith('image/') || /\.(apng|gif|webp|png|jpe?g|bmp)$/i.test(item.name));
    if (!files.length) throw new Error('请拖入图片或 MP4 视频');
    await importArtwork(files, artworkTarget());
  } catch (error) { handleError(error); }
});

async function importMedia(file) {
  if (isMP4(file)) return importVideo(file, api);
  return api('/api/import', { data: await fileData(file), name: file.name });
}

async function importArtwork(files, target = null, mode = 'surface') {
  const project = state.project, generation = state.loadGeneration;
  const failures = [];
  let imported = 0, placed = 0;
  for (const file of files) {
    try {
      const image = await importMedia(file);
      if (!image) continue;
      imported++;
      if (target && state.project === project && state.loadGeneration === generation) {
        addImageLayer(image, 'decal', mode, clone(target));
        placed++;
      }
    } catch (error) {
      failures.push(file.name + ' · ' + error.message);
    }
  }
  if (imported) {
    state.library = await api('/api/library');
    renderLibrary();
  }
  if (failures.length || (target && placed < imported)) {
    const note = target ? '，已贴到模型 ' + placed + ' 项' : '';
    const reason = failures.length ? failures.slice(0, 2).join('。') : '装配已切换，请从素材库重新放置';
    toast('已导入 ' + imported + '/' + files.length + ' 项' + note + '。' + reason, true);
  }
}

async function fileData(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('文件读取失败'));
    reader.readAsDataURL(file);
  });
}

function renderLibrary() {
  $('#image-library').replaceChildren();
  for (const image of state.library) {
    const tile = document.createElement('button');
    tile.className = 'image-card';
    tile.dataset.imageHash = image.hash;
    tile.innerHTML = `<img src="/images/${image.hash}.png" alt=""><span>${escapeHTML(image.name)}</span>`;
    tile.title = image.name + (image.animation ? ' · ' + image.sourceFormat + ' · ' +
      (image.sourceSize ? image.sourceSize.join(' × ') + ' → ' : '') + image.width + ' × ' + image.height : '');
    if (image.animation) tile.querySelector('span').textContent = (image.sourceFormat === 'MP4' ? 'MP4 · ' : '') +
      image.animation.frames.length + ' 帧 · ' + image.name;
    tile.addEventListener('click', () => {
      try { addImageLayer(image); } catch (error) { handleError(error); }
    });
    tile.addEventListener('contextmenu', event => {
      event.preventDefault();
      const hasTarget = state.project.viewState.paintScope === 'assembly' || state.project.viewState.selected.length > 0;
      openContextMenu(event, [
        { label: '表面贴合', disabled: !hasTarget, action: () => addImageLayer(image) },
        { label: '曲面环绕', disabled: !hasTarget, action: () => addImageLayer(image, 'decal', 'cylinder') },
        null,
        { label: '删除素材', danger: true, action: async () => {
        state.library = await api('/api/library/remove', { hash: image.hash });
        renderLibrary();
      } }]);
    });
    const remove = document.createElement('span');
    remove.className = 'image-remove'; remove.textContent = '×'; remove.setAttribute('role', 'button');
    remove.setAttribute('aria-label', '删除素材 ' + image.name); remove.tabIndex = 0;
    const removeImage = async event => {
      event.preventDefault(); event.stopPropagation();
      try { state.library = await api('/api/library/remove', { hash: image.hash }); renderLibrary(); }
      catch (error) { handleError(error); }
    };
    remove.addEventListener('click', removeImage);
    remove.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') removeImage(event); });
    tile.append(remove);
    $('#image-library').append(tile);
  }
  if (!state.library.length) $('#image-library').innerHTML = '<p class="empty">点击“导入素材”添加图片或 MP4 视频。</p>';
}

function hitIsSelected(hit) {
  return state.project.viewState.selected.includes(hit.object.userData.part.instanceId);
}

function layerBounds(layer) {
  const bounds = new THREE.Box3();
  for (const mesh of state.meshes.values()) {
    if (!mesh.userData.part.paintSourceId && applies({ ...layer, enabled: true }, mesh.userData.part)) {
      bounds.union(new THREE.Box3().setFromBufferAttribute(mesh.geometry.attributes.position).applyMatrix4(mesh.userData.assembled));
    }
  }
  return bounds;
}

function frontPlaneProjection(projection, bounds, preserveReach = false) {
  if (bounds.isEmpty()) return projection;
  const normal = new THREE.Vector3(...projection.normal).normalize();
  const origin = new THREE.Vector3(...projection.origin);
  const front = new THREE.Vector3(), rear = new THREE.Vector3();
  for (const axis of ['x', 'y', 'z']) {
    front[axis] = normal[axis] >= 0 ? bounds.max[axis] : bounds.min[axis];
    rear[axis] = normal[axis] >= 0 ? bounds.min[axis] : bounds.max[axis];
  }
  const shift = front.clone().sub(origin).dot(normal) + .00002;
  const depth = preserveReach ? projection.depth + shift : front.clone().sub(rear).dot(normal) + .00004;
  return { ...projection, origin: origin.addScaledVector(normal, shift).toArray(), normal: normal.toArray(),
    depth: Math.max(.0001, depth), depthMode: 'inward' };
}

const planeDirections = {
  front: { normal: [0, -1, 0], label: '右侧', opposite: 'back' },
  back: { normal: [0, 1, 0], label: '左侧', opposite: 'front' },
  rear: { normal: [-1, 0, 0], label: '枪尾', opposite: 'muzzle' },
  muzzle: { normal: [1, 0, 0], label: '枪口端', opposite: 'rear' },
  top: { normal: [0, 0, 1], label: '顶部', opposite: 'bottom', up: [0, 1, 0] },
  bottom: { normal: [0, 0, -1], label: '底部', opposite: 'top', up: [0, 1, 0] }
};

function planeSide(normal) {
  const direction = new THREE.Vector3(...normal).normalize();
  return Object.keys(planeDirections).find(side =>
    direction.dot(new THREE.Vector3(...planeDirections[side].normal)) > .99999) || 'view';
}

function isEndSide(side) {
  return ['rear', 'muzzle', 'top', 'bottom'].includes(side);
}

function lateralSide() {
  return camera.position.y - controls.target.y <= 0 ? 'front' : 'back';
}

function planeOrientation(side) {
  const direction = planeDirections[side];
  const normal = new THREE.Vector3(...direction.normal);
  const v = new THREE.Vector3(...(direction.up || [0, 0, 1]));
  return { side, normal, v, u: v.clone().cross(normal) };
}

function projectionMeshes(layer) {
  return [...state.meshes.values()].filter(mesh => !mesh.userData.part.paintSourceId &&
    applies({ ...layer, enabled: true }, mesh.userData.part));
}

function projectionPoints(meshes, layer) {
  const points = [];
  for (const mesh of meshes) {
    const geometry = layer ? appearance.geometry(mesh, layer) : mesh.geometry;
    const positions = geometry.attributes.position;
    for (let index = 0; positions && index < positions.count; index++) {
      points.push(new THREE.Vector3().fromBufferAttribute(positions, index).applyMatrix4(mesh.userData.assembled));
    }
    if (geometry !== mesh.geometry) geometry.dispose();
  }
  return points;
}


function cylinderProjection(meshes, points, axis) {
  const bounds = new THREE.Box3().setFromPoints(points);
  const origin = bounds.getCenter(new THREE.Vector3());
  const direction = new THREE.Vector3();
  if (axis === 'auto' && meshes.length === 1) {
    const mesh = meshes[0], size = mesh.userData.part.localBounds[1].map((value, i) => value - mesh.userData.part.localBounds[0][i]);
    direction.setComponent(size.indexOf(Math.max(...size)), 1).transformDirection(mesh.userData.assembled);
  } else {
    const size = bounds.getSize(new THREE.Vector3()).toArray();
    direction.setComponent(axis === 'auto' ? size.indexOf(Math.max(...size)) : Number(axis), 1);
  }
  const normal = planeOrientation(lateralSide()).normal;
  normal.addScaledVector(direction, -normal.dot(direction));
  if (normal.lengthSq() < 1e-8) normal.set(0, 0, 1).addScaledVector(direction, -direction.z);
  normal.normalize();
  const u = new THREE.Vector3().crossVectors(direction, normal).normalize();
  let minHeight = Infinity, maxHeight = -Infinity, radius = .0001;
  const offset = new THREE.Vector3();
  for (const point of points) {
    offset.copy(point).sub(origin);
    radius = Math.max(radius, Math.hypot(offset.dot(u), offset.dot(normal)));
    const height = offset.dot(direction);
    minHeight = Math.min(minHeight, height); maxHeight = Math.max(maxHeight, height);
  }
  origin.addScaledVector(direction, (minHeight + maxHeight) / 2);
  return { type: 'cylinder', origin: origin.toArray(), u: u.toArray(), v: direction.toArray(),
    normal: normal.toArray(), axis, radius, width: 2 * Math.PI * radius,
    height: Math.max(.001, maxHeight - minHeight + .0001), depth: radius + .001, cutoff: .02, wrap: true };
}

// Use a real triangle under the cursor or near the visual centre of the
// selected geometry. A bounding-box centre can lie in air between parts.
function findSurface(layer, preferred = null) {
  const candidates = [...state.meshes.values()].filter(mesh => mesh.visible && applies(layer, paintMesh(mesh).userData.part));
  if (!candidates.length) throw new Error('请先显示要贴图的部件');
  const bounds = new THREE.Box3(), ray = new THREE.Raycaster();
  for (const mesh of candidates) {
    mesh.updateWorldMatrix(true, false);
    mesh.geometry.computeBoundingBox();
    bounds.union(mesh.geometry.boundingBox.clone().applyMatrix4(mesh.matrixWorld));
  }
  const cast = point => {
    ray.set(camera.position, point.clone().sub(camera.position).normalize());
    for (const hit of ray.intersectObjects(candidates, false)) {
      const target = surfaceTarget(hit, layer);
      if (target) return target;
    }
  };
  if (!preferred && state.lastHit && candidates.includes(state.lastHit.object)) {
    const last = state.lastHit;
    const projected = last.point.clone().project(camera);
    if (Math.abs(projected.x) <= 1 && Math.abs(projected.y) <= 1) {
      const target = cast(last.point);
      if (target && target.hit.point.distanceTo(last.point) < .0001) return target;
    }
  }
  const center = bounds.getCenter(new THREE.Vector3());
  const target = preferred && cast(preferred) || cast(center);
  if (target) return target;
  const tri = new THREE.Triangle(), midpoint = new THREE.Vector3(), chosen = new THREE.Vector3();
  let best = Infinity;
  for (const mesh of candidates) {
    const geometry = appearance.geometry(mesh, layer);
    const positions = geometry.attributes.position;
    for (let index = 0; positions && index < positions.count; index += 3) {
      if (!['quads', 'faces'].includes(layer.coverageMode) && mesh.userData.opticInterior?.has(index / 3)) continue;
      tri.a.fromBufferAttribute(positions, index); tri.b.fromBufferAttribute(positions, index + 1); tri.c.fromBufferAttribute(positions, index + 2);
      tri.getMidpoint(midpoint).applyMatrix4(mesh.matrixWorld);
      const score = midpoint.distanceToSquared(center) / Math.max(1e-5, Math.sqrt(tri.getArea()));
      if (score < best) { chosen.copy(midpoint); best = score; }
    }
    if (geometry !== mesh.geometry) geometry.dispose();
  }
  const fallback = Number.isFinite(best) && cast(chosen);
  if (!fallback) throw new Error('请在模型上单击要贴图的位置');
  return fallback;
}

// Orient the image in the area-weighted tangent plane of the selected skin.
// The rectangle keeps its aspect ratio. Only the overlay controls membership.
function panelProjection(layer, aspect) {
  const meshes = projectionMeshes(layer);
  const points = projectionPoints(meshes, layer);
  if (!points.length) throw new Error('所选面当前不可用，请重新选面');
  const normal = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3();
  for (let i = 0; i < points.length; i += 3) {
    normal.add(a.subVectors(points[i + 1], points[i]).cross(b.subVectors(points[i + 2], points[i])));
  }
  if (normal.lengthSq() < 1e-24) throw new Error('选面的朝向相互抵消，请分开贴图');
  normal.normalize();
  const { u, v } = tangentBasis(normal, new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1));
  for (let i = 0; i < points.length; i += 3) {
    const direction = a.subVectors(points[i + 1], points[i]).cross(b.subVectors(points[i + 2], points[i])).normalize();
    if (direction.dot(normal) <= .001) throw new Error('选面朝向差异过大，请将背面分开贴图或使用曲面环绕');
  }
  const box = new THREE.Box3();
  for (const p of points) box.expandByPoint(a.set(p.dot(u), p.dot(v), p.dot(normal)));
  const mid = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
  const margin = .003;
  const origin = u.clone().multiplyScalar(mid.x).addScaledVector(v, mid.y).addScaledVector(normal, box.max.z + margin);
  const mesh = meshes[0], part = mesh.userData.part;
  const width = Math.max(size.x, size.y * aspect, .0001) * 1.002;
  return { type: 'plane', panel: true, origin: origin.toArray(), normal: normal.toArray(),
    u: u.toArray(), v: v.toArray(), width, height: width / aspect,
    depth: size.z + 2 * margin, depthMode: 'inward', wrap: false, cutoff: .001,
    anchor: { instanceId: part.instanceId, assembledTransform: clone(part.assembledTransform),
      localPosition: origin.clone().applyMatrix4(mesh.userData.assembled.clone().invert()).toArray() } };
}

function alignToPanel(layer) {
  const crop = layer.crop || [0, 0, 1, 1];
  const aspect = layer.imageAspect ? layer.imageAspect * (crop[2] - crop[0]) / (crop[3] - crop[1]) :
    layer.projection.width / layer.projection.height;
  const { anchor, ...projection } = panelProjection(layer, aspect);
  Object.assign(layer, { projection, anchor, placement: { x: 0, y: 0, angle: 0, scale: 1 } });
}

function fitSelectedFaces() {
  const layer = activeDecal();
  if (layer?.coverageMode !== 'faces') return;
  commit(() => alignToPanel(layer));
  setTool('select');
}

function selectionProjection(image, target, mode) {
  if (target.coverageMode === 'faces' && mode === 'surface') {
    return panelProjection(target, image.width / image.height);
  }
  if (mode === 'surface') {
    const layer = { ...target, weaponId: state.project.activeWeaponId, projection: {}, placement: {} };
    attachSurface(layer, findSurface(layer));
    const { projection, anchor } = layer, [left, bottom, right, top] = projection.fit.range;
    const aspect = image.width / image.height;
    projection.width = Math.max(.001, .8 * Math.min(right - left, (top - bottom) * aspect, .25, .14 * aspect));
    projection.height = projection.width / aspect;
    return { ...projection, anchor, placement: layer.placement };
  }
  const visible = projectionMeshes({ ...target, weaponId: state.project.activeWeaponId }).filter(mesh => mesh.visible ||
    state.project.viewState.selected.some(id => state.meshes.get(id)?.userData.part.paintSourceId === mesh.userData.part.instanceId));
  const bounds = new THREE.Box3();
  for (const mesh of visible) {
    bounds.union(new THREE.Box3().setFromBufferAttribute(mesh.geometry.attributes.position).applyMatrix4(mesh.userData.assembled));
  }
  if (bounds.isEmpty()) throw new Error('所选部件当前不可见');
  const center = bounds.getCenter(new THREE.Vector3());
  const mesh = visible[0];
  const projection = cylinderProjection(visible, projectionPoints(visible, target), 'auto');
  return { ...projection,
    anchor: { instanceId: mesh.userData.part.instanceId, localPosition: center.clone().applyMatrix4(mesh.userData.assembled.clone().invert()).toArray(),
      assembledTransform: clone(mesh.userData.part.assembledTransform) } };
}

function addImageLayer(image, kind = 'decal', mode = 'surface', target = artworkTarget()) {
  const { anchor, placement, ...projection } = selectionProjection(image, target, mode);
  newLayer(kind, {
    ...target,
    name: image.name, imageHash: image.hash, imageAspect: image.width / image.height, projection, anchor,
    ...(image.animation ? { animation: clone(image.animation), color: '#ffffff' } : {}),
    placement: { x: 0, y: 0, ...placement, angle: 0, scale: 1 }, crop: [0, 0, 1, 1]
  });
  setTool('select');
  renderComponents();
  renderSelectionGeometry();
  decalEditor.crop = false;
  if (image.animation) timeline.restart();
  toast(image.animation ? '已载入 ' + image.animation.frames.length + ' 帧' +
    (image.sourceSize ? '，已等比缩至 ' + image.width + ' × ' + image.height : '，可在图层面板拖动时间轴') :
    projection.panel ? '已按比例铺满选面，可拖动图片调整构图' :
    mode === 'cylinder' ? '拖动曲面上的图片，或在图层下方设置环绕范围' : '拖动图片自动贴合表面，拖边角缩放，拖圆点旋转');
}

function setDecalProjection(type, axis = 'auto', side = null) {
  const layer = activeLayer();
  if (!layer?.imageHash) return;
  if (type === 'panel') return fitSelectedFaces();
  if (type === 'surface') {
    try {
      const target = findSurface({ ...layer, enabled: true }, decalEditor.frame(layer).origin);
      commit(() => {
        const cylinder = layer.projection.type === 'cylinder';
        attachSurface(layer, target);
        if (cylinder) layer.projection.width = layer.projection.height * (layer.imageAspect || 1);
      });
    } finally { renderEditor(); }
    return;
  }
  const meshes = projectionMeshes(layer);
  const points = projectionPoints(meshes, layer);
  if (!points.length) return;
  const bounds = new THREE.Box3().setFromPoints(points);
  const center = bounds.getCenter(new THREE.Vector3());
  let projection;
  if (type === 'cylinder') {
    projection = cylinderProjection(meshes, points, axis);
  } else {
    const aspect = layer.imageAspect || layer.projection.width / layer.projection.height;
    const currentSide = layer.projection.side;
    const direction = side || (type === 'end' ? (isEndSide(currentSide) ? currentSide : 'rear')
      : ['front', 'back'].includes(currentSide) ? currentSide : lateralSide());
    const { normal, u, v } = planeOrientation(direction);
    const horizontal = points.map(point => point.dot(u));
    const vertical = points.map(point => point.dot(v));
    const extent = values => values.reduce((maximum, value) => Math.max(maximum, value), -Infinity) - values.reduce((minimum, value) => Math.min(minimum, value), Infinity);
    const width = Math.max(.001, Math.min(extent(horizontal), extent(vertical) * aspect) * .88);
    projection = frontPlaneProjection({ type: 'plane', side: direction, origin: center.toArray(),
      u: u.toArray(), v: v.toArray(), normal: normal.toArray(), width, height: width / aspect,
      depth: .001, cutoff: .02, wrap: isEndSide(direction) ? false : layer.projection.wrap ?? true }, bounds);
  }
  commit(() => {
    layer.projection = projection;
    const mesh = meshes[0];
    layer.anchor = { instanceId: mesh.userData.part.instanceId, assembledTransform: clone(mesh.userData.part.assembledTransform),
      localPosition: center.clone().applyMatrix4(mesh.userData.assembled.clone().invert()).toArray() };
    Object.assign(layer.placement, { x: 0, y: 0, scale: 1, ...(type === 'cylinder' ? { angle: 0 } : {}) });
  });
}

function moveLayer(layer, direction) {
  commit(() => {
    const visible = state.project.layers.filter(layerInWorkspace);
    const next = visible[visible.indexOf(layer) + direction];
    if (!next) return;
    const first = state.project.layers.indexOf(layer);
    const second = state.project.layers.indexOf(next);
    [state.project.layers[first], state.project.layers[second]] = [state.project.layers[second], state.project.layers[first]];
  });
}

function closeContextMenu() {
  $('#context-menu').hidden = true;
}

function openContextMenu(event, items) {
  const menu = $('#context-menu');
  menu.replaceChildren();
  for (const item of items) {
    const element = document.createElement(item ? 'button' : 'div');
    if (!item) element.className = 'menu-separator';
    else {
      element.textContent = item.label;
      element.setAttribute('role', 'menuitem');
      element.disabled = Boolean(item.disabled);
      element.classList.toggle('danger', Boolean(item.danger));
      element.addEventListener('click', async () => {
        closeContextMenu();
        try { await item.action(); } catch (error) { handleError(error); }
      });
    }
    menu.append(element);
  }
  menu.hidden = false;
  menu.style.left = Math.max(6, Math.min(event.clientX, innerWidth - menu.offsetWidth - 8)) + 'px';
  menu.style.top = Math.max(6, Math.min(event.clientY, innerHeight - menu.offsetHeight - 8)) + 'px';
}

document.addEventListener('pointerdown', event => { if (!$('#context-menu').contains(event.target)) closeContextMenu(); });
window.addEventListener('resize', closeContextMenu);

function duplicateLayer() {
  const original = activeLayer();
  if (!original) return;
  const duplicate = clone(original);
  duplicate.layerId = crypto.randomUUID();
  duplicate.name += ' 副本';
  commit(() => {
    const index = state.project.layers.indexOf(original);
    state.project.layers.splice(index + 1, 0, duplicate);
    state.layerId = duplicate.layerId;
  });
}

function oppositeSideLabel(layer) {
  if (layer.coverageMode === 'faces') return '复制到另一面';
  const side = layer.projection.side || planeSide(layer.projection.normal);
  const opposite = layer.projection.type === 'cylinder' ? null : planeDirections[side]?.opposite;
  return '复制到' + (planeDirections[opposite]?.label || '对面');
}

function copyToOppositeSide() {
  const original = activeLayer();
  if (!original?.imageHash) return;
  if (original.coverageMode === 'faces') {
    setTool('copyPanel');
    toast('请单击副本要铺满的面板，按 Esc 取消');
    return;
  }
  const bounds = layerBounds(original);
  if (bounds.isEmpty()) throw new Error('请先装配此贴花所属的部件');
  const duplicate = clone(original);
  duplicate.layerId = crypto.randomUUID();
  duplicate.placement ||= { x: 0, y: 0, angle: 0, scale: 1 };
  const side = original.projection.side || planeSide(original.projection.normal);
  const destination = original.projection.type === 'cylinder' ? 'view' : planeDirections[side]?.opposite || 'view';
  const projection = duplicate.projection;
  const anchored = state.meshes.get(original.anchor?.instanceId);
  if (anchored && original.anchor.assembledTransform) {
    const delta = anchored.userData.assembled.clone()
      .multiply(new THREE.Matrix4().set(...original.anchor.assembledTransform.flat()).invert());
    projection.origin = new THREE.Vector3(...projection.origin).applyMatrix4(delta).toArray();
    const rotation = new THREE.Matrix3().setFromMatrix4(delta);
    for (const axis of ['u', 'v', 'normal']) {
      projection[axis] = new THREE.Vector3(...projection[axis]).applyMatrix3(rotation).toArray();
    }
  }
  if (projection.type === 'surface') {
    if (!anchored) throw new Error('请先装配原贴花所在的部件');
    const local = new THREE.Vector3(...projection.origin).applyMatrix4(anchored.userData.assembled.clone().invert());
    const direction = new THREE.Vector3(...projection.normal).normalize();
    const point = anchored.localToWorld(local);
    const ray = new THREE.Raycaster(point.clone().addScaledVector(direction, -bounds.getSize(new THREE.Vector3()).length() - .01), direction);
    const hit = ray.intersectObject(anchored, false).find(item =>
      item.point.clone().sub(point).dot(direction) < -.0001 && !anchored.userData.opticInterior?.has(item.faceIndex));
    const target = surfaceTarget(hit, { ...duplicate, enabled: true, coverageMode: 'whole' });
    if (!target) throw new Error('沿当前方向没有找到对面，请用“重新定位”选择落点');
    attachSurface(duplicate, target, null, false, direction.negate(), new THREE.Vector3(...projection.v));
    if (projection.fit.eye) {
      const [ex, ey, ez] = projection.fit.eye;
      duplicate.projection.fit.eye = [-ex, ey, ez];
    }
    duplicate.placement.x = -(original.placement.x || 0);
    duplicate.placement.y = original.placement.y || 0;
    duplicate.placement.angle = -(original.placement.angle || 0);
  } else if (projection.type === 'cylinder') {
    const halfTurn = Math.PI * projection.radius;
    duplicate.placement.x = THREE.MathUtils.euclideanModulo((duplicate.placement.x || 0) + 2 * halfTurn, 2 * halfTurn) - halfTurn;
  } else {
    const center = bounds.getCenter(new THREE.Vector3());
    const normal = new THREE.Vector3(...projection.normal).normalize();
    const origin = new THREE.Vector3(...projection.origin);
    projection.origin = origin.addScaledVector(normal, -2 * origin.clone().sub(center).dot(normal)).toArray();
    projection.normal = normal.negate().toArray();
    projection.u = projection.u.map(value => -value);
    projection.side = destination;
    duplicate.placement.x = -(duplicate.placement.x || 0);
    duplicate.placement.angle = -(duplicate.placement.angle || 0);
  }
  // The copy faces its own side. Its rectangle replaces any front-only quad selection.
  projection.wrap = false;
  duplicate.coverageMode = 'whole';
  duplicate.coverage = {};
  duplicate.coverageSources = {};
  const mesh = anchored || [...state.meshes.values()].find(item => applies({ ...original, enabled: true }, item.userData.part));
  if (projection.type !== 'surface') duplicate.anchor = { instanceId: mesh.userData.part.instanceId,
    localPosition: new THREE.Vector3(...projection.origin).applyMatrix4(mesh.userData.assembled.clone().invert()).toArray(),
    assembledTransform: clone(mesh.userData.part.assembledTransform) };
  duplicate.name += ' ' + (planeDirections[destination]?.label || '对面') + '副本';
  commit(() => {
    state.project.layers.splice(state.project.layers.indexOf(original) + 1, 0, duplicate);
    state.layerId = duplicate.layerId;
  });
  decalEditor.crop = false;
  toast('已创建独立副本，可切换视角查看和编辑');
}

function deleteLayer() {
  const layer = activeLayer();
  if (!layer) return;
  commit(() => { state.project.layers.splice(state.project.layers.indexOf(layer), 1); state.layerId = null; });
}

async function saveProject() {
  const version = ++saveVersion;
  $('#save-state').textContent = '正在封装工程';
  const snapshot = clone(state.project);
  try {
    const result = await api('/api/save', { project: snapshot });
    if (version === saveVersion) $('#save-state').textContent = '工程已保存';
    toast('工程已保存到 ' + result.path);
    return result;
  } catch (error) {
    if (version === saveVersion) $('#save-state').textContent = '工程保存失败';
    throw error;
  }
}

async function openProject(data) {
  if (openingProject) return;
  openingProject = true;
  try {
    await flushRecovery();
    await loadProject(data);
    $('#save-state').textContent = '已打开工程';
  } catch (error) {
    if (state.project) scheduleSave();
    throw error;
  } finally {
    openingProject = false;
  }
}

async function loadProject(data) {
  const project = await api('/api/open', data);
  state.catalog = await projectCatalog(project);
  state.project = project;
  timeline.restart();
  setStockStatus(state.stock);
  $('#search').value = '';
  state.layerId = null;
  state.undo = [];
  state.redo = [];
  state.category = activeWeapon().category;
  state.library = await api('/api/library');
  $('.workspace').hidden = false;
  $('#stock-screen').hidden = true;
  renderCatalog();
  renderLibrary();
  await loadAssembly(true);
  renderEditor();
  updateHistoryButtons();
  $('#open-dialog').close();
  toast(usesEmbeddedAssets() ? '已加载工程内嵌模型。请在「工程 → 资产」中迁移并另存，再使用最新版目录。' : '工程已恢复');
}

async function capturePreview(steadyLighting = false) {
  $('.workspace').inert = true;
  $('.app-header').inert = true;
  try {
    return await captureFrozenPreview(steadyLighting);
  } finally {
    $('.workspace').inert = false;
    $('.app-header').inert = false;
  }
}

async function captureFrozenPreview(steadyLighting) {
  const snapshot = clone(state.project);
  await refreshAppearance();
  // Do not change the editor's orbit target, damping, orientation or clip planes.
  const previewCamera = camera.clone();
  const originalDistance = displayDistance;
  const visibility = new Map([...state.meshes].map(([identity, mesh]) => [identity, mesh.visible]));
  const layers = [...(snapshot.colors || []), ...snapshot.layers];
  for (const mesh of state.meshes.values()) {
    const part = mesh.userData.part;
    mesh.visible = !part.detachedAmmoSample || layers.some(layer => applies(layer, part));
  }
  selections.visible = false;
  try {
    applyDisplayTransforms(0);
    const endDecal = snapshot.layers.find(layer => layer.enabled !== false && layer.imageHash &&
      layerInWorkspace(layer) && layer.projection.type !== 'cylinder' && Math.abs(layer.projection.normal[0]) > .75);
    const angle = endDecal ? Math.sign(endDecal.projection.normal[0]) * .9 : .16;
    frameModel(previewCamera, new THREE.Vector3(angle, -1, .15).normalize(), false);
    setEnvironment('neutral');
    if (steadyLighting) appearance.animate(snapshot, state.meshes, elapsedSeconds, true);
    renderer.render(scene, previewCamera);
    const canvas = document.createElement('canvas');
    canvas.width = 1400;
    canvas.height = 900;
    const context = canvas.getContext('2d');
    const gradient = context.createRadialGradient(700, 400, 20, 700, 420, 850);
    gradient.addColorStop(0, '#fffefa');
    gradient.addColorStop(1, '#e6e5e8');
    context.fillStyle = gradient;
    context.fillRect(0, 0, canvas.width, canvas.height);
    const source = renderer.domElement;
    const scale = Math.min(1280 / source.width, 710 / source.height);
    const width = source.width * scale;
    const height = source.height * scale;
    context.drawImage(source, (1400 - width) / 2, 90 + (710 - height) / 2, width, height);
    context.fillStyle = '#303645';
    context.font = '26px "Microsoft YaHei UI", sans-serif';
    context.fillText(state.assembly.linkedWeaponIds.map(id => state.catalog.weapons.find(item => item.weaponId === id).label).join('  ＋  '), 50, 55);
    context.fillStyle = '#535d73';
    context.font = '16px "Microsoft YaHei UI", sans-serif';
    context.fillText('离线工作台预览', 50, 855);
    return { project: snapshot, preview: canvas.toDataURL('image/png'), previewRevision: snapshot.revision };
  } finally {
    for (const [identity, visible] of visibility) state.meshes.get(identity).visible = visible;
    applyDisplayTransforms(originalDistance);
    selections.visible = true;
    setEnvironment();
    if (steadyLighting) appearance.animate(state.project, state.meshes, elapsedSeconds, timeline.armory, clipSeconds);
    renderer.render(scene, camera);
  }
}

function setExportBusy(busy) {
  $('#export-name').disabled = busy;
  $('#start-export').disabled = busy;
  $('#export-progress').hidden = !busy;
  $('#cancel-export').hidden = !state.jobId || !busy;
  if (!busy) $('#job-status').textContent = '';
}

async function pollJob() {
  if (!state.jobId) return;
  let job;
  try {
    job = await api('/api/export-status?jobId=' + state.jobId);
  } catch (error) {
    if (error.status >= 400 && error.status < 500) {
      state.jobId = null;
      setExportBusy(false);
      $('#export-result').textContent = error.message;
      return;
    }
    // The worker may still be writing the ZIP. Avoid submitting another copy.
    $('#job-message').textContent = '正在重新获取进度…';
    setTimeout(() => pollJob().catch(handleError), 2000);
    return;
  }
  if (job.state === 'running') {
    $('#job-progress').value = job.progress || 0;
    $('#job-message').textContent = job.message;
    $('#job-elapsed').textContent = `已用 ${Math.floor(job.elapsedSeconds)} 秒`;
    $('#job-status').textContent = job.message;
    setTimeout(() => pollJob().catch(handleError), 700);
    return;
  }
  state.jobId = null;
  setExportBusy(false);
  const result = $('#export-result');
  if (job.state === 'complete') {
    const urlPath = job.result.relativePath.split('/').map(encodeURIComponent).join('/');
    result.innerHTML = `已导出 <a href="/download/${urlPath}" download>${escapeHTML(job.result.relativePath)}</a><p>${escapeHTML(job.result.path)}</p>`;
    if (job.result.audit?.uncoveredAnimations?.length) {
      const note = document.createElement('p');
      note.textContent = '有动画图层未覆盖可见表面，未写入安装包。';
      result.append(note);
    }
    toast('导出完成');
  } else {
    result.textContent = job.message;
    if (!$('#export-dialog').open) toast(job.message, job.state !== 'cancelled');
  }
}

const lightRegions = new LightRegionEditor($('#mask-dialog'), {
  saveMask: async (name, data) => (await api('/api/import', { name, purpose: 'mask', data })).hash,
  apply: (identity, regions, settings) => {
    const layer = state.project.layers.find(item => item.layerId === identity);
    if (!isArtwork(layer)) throw new Error('图片图层已变化，请重新打开');
    commit(() => {
      layer.emission = { ...settings, regions };
      delete layer.emission.maskHash;
    });
  },
  onOpen: renderLightEditor,
  onClose: renderLightEditor,
  onError: handleError
});

connect('#search', 'input', renderCatalog);
connect('#project-name', 'change', () => commit(() => {
  state.project.name = $('#project-name').value.trim() || '我的武器涂装';
}));
connect('#paint-color', 'input', () => {
  $('#paint-hex').value = $('#paint-color').value;
  if (state.tool !== 'paint' && (state.project.viewState.selected.length || state.project.viewState.paintScope === 'assembly')) previewColor(targetForNewLayer(), $('#paint-color').value);
});
connect('#paint-color', 'change', finishColorGesture);
connect('#paint-hex', 'change', () => {
  if (!/^#[0-9a-f]{6}$/i.test($('#paint-hex').value)) throw new Error('请输入 #RRGGBB 颜色');
  $('#paint-color').value = $('#paint-hex').value;
  if (state.tool !== 'paint' && (state.project.viewState.selected.length || state.project.viewState.paintScope === 'assembly')) applyColor();
});
connect('#brush-opacity', 'input', event => { $('#brush-opacity-value').value = event.target.value + '%'; });
connect('#brush-shape', 'change', event => {
  if (!isBrushTool(state.tool)) return;
  state.brushShapes[state.tool] = event.target.value;
  renderToolHint();
});
connect('#decal-depth', 'input', event => {
  const layer = activeLayer();
  const value = Number(event.target.value);
  if (!layer?.imageHash || !Number.isFinite(value) || value < .1 || value > 2000) return;
  commit(() => { editableLayer().projection.depth = value / 1000; }, { editor: false });
});
connect('#decal-fullwrap', 'change', event => {
  const layer = activeLayer();
  if (!layer?.imageHash) return;
  commit(() => { editableLayer().projection.wrap = event.target.checked; });
});
connect('#decal-projection', 'change', event => setDecalProjection(event.target.value));
connect('#edit-faces', 'click', () => setTool('faces'));
connect('#face-done', 'click', () => {
  if (!activeDecal() && Object.keys(currentFaces()).length) $('#import-image').click();
  else setTool('select');
});
connect('#face-fit', 'click', fitSelectedFaces);
connect('#face-unlock', 'click', () => {
  const layer = activeDecal();
  if (layer?.coverageMode !== 'faces') return;
  commit(() => Object.assign(layer, { coverageMode: 'whole', coverage: {}, coverageSources: {} }));
  setTool('select');
});
for (const button of document.querySelectorAll('[data-face-op]')) button.addEventListener('click', () => {
  state.faceOperation = button.dataset.faceOp;
  renderFaceControls();
});
connect('#place-decal', 'click', () => setTool('place'));
connect('#view-decal', 'click', () => setTool('place', true));
connect('#decal-side', 'change', event => setDecalProjection(isEndSide(event.target.value) ? 'end' : 'plane', 'auto', event.target.value));
connect('#decal-axis', 'change', event => setDecalProjection('cylinder', event.target.value));
connect('#decal-angle', 'change', event => {
  const value = Number(event.target.value);
  if (activeLayer()?.imageHash && Number.isFinite(value)) commit(() => { editableLayer().placement.angle = value; });
});
connect('#decal-scale', 'change', event => {
  const value = Number(event.target.value);
  if (activeLayer()?.imageHash && value >= .01 && value <= 50) commit(() => { editableLayer().placement.scale = value; });
  else { renderEditor(); toast('缩放范围为 0.01 到 50'); }
});
for (const axis of ['x', 'y']) connect('#decal-' + axis, 'change', event => {
  const value = Number(event.target.value);
  if (activeLayer()?.imageHash && Number.isFinite(value)) commit(() => { editableLayer().placement[axis] = value / 1000; });
});
connect('#decal-wrap', 'change', event => {
  const value = Number(event.target.value);
  if (activeLayer()?.projection.type !== 'cylinder' || !(value > 0 && value <= 360)) return;
  commit(() => {
    const layer = editableLayer();
    layer.projection.width = THREE.MathUtils.degToRad(value) * layer.projection.radius / (layer.placement.scale || 1);
  });
});
connect('#decal-wrap-height', 'change', event => {
  const value = Number(event.target.value);
  if (activeLayer()?.projection.type !== 'cylinder' || !Number.isFinite(value) || value < .1) return;
  commit(() => {
    const layer = editableLayer();
    layer.projection.height = value / (1000 * (layer.placement.scale || 1));
  });
});
connect('#add-emission', 'click', () => {
  const target = targetForNewLayer();
  const settings = { ...DEFAULT_LIGHT, enabled: true, color: $('#paint-light-color').value };
  const layer = newLayer('emission', { ...target, name: '部件发光', color: settings.color, emission: settings });
  selectLayer(layer);
});
for (const [key, id] of Object.entries(lightFields)) connect('#' + id, 'change', event => writeLightControl(key, event.target));
connect('#emission-enabled', 'change', event => {
  lightRegions.settings.enabled = event.target.checked;
  renderLightEditor();
});
connect('#image-light-off', 'click', () => {
  const layer = activeDecal();
  if (!layer?.emission?.enabled) return;
  commit(() => { layer.emission = { ...layer.emission, enabled: false }; });
});
connect('#image-light-original', 'click', () => {
  const layer = activeDecal();
  if (!layer || imageLightMode(layer.emission) === 'original') return;
  const light = originalImageLight(lightSettings(layer));
  commit(() => { layer.emission = light; });
});
connect('#edit-light-regions', 'click', () => {
  const layer = activeDecal();
  if (layer) {
    const frame = layer.animation && !timeline.armory ? frameAt(layer.animation, clipSeconds) : 0;
    const source = layer.emission?.customColors ? { ...layer, emission: customImageLight(layer.emission) } : layer;
    return lightRegions.open(source, customImageLight(lightSettings(layer)), frame);
  }
});
connect('#restore-color', 'click', () => commit(() => {
  const ids = state.project.viewState.selected.map(id => state.meshes.get(id)).filter(Boolean)
    .map(mesh => paintMesh(mesh).userData.part.instanceId);
  const selectedParts = state.assembly.parts.filter(part => part.active && ids.includes(part.instanceId));
  state.project.colors = state.project.colors.map(layer =>
    withoutPaintTargets(layer, selectedParts.filter(part => applies(layer, part)))).filter(Boolean);
  for (const layer of state.project.layers.filter(layer => layer.kind === 'stroke')) {
    layer.brush.stamps = layer.brush.stamps.filter(stamp => {
      const keep = [stamp.partId, ...(stamp.additionalPartIds || [])].filter(id => !ids.includes(id));
      if (!keep.length) return false;
      stamp.partId = keep[0];
      if (keep.length > 1) stamp.additionalPartIds = keep.slice(1);
      else delete stamp.additionalPartIds;
      return true;
    });
    layer.target.componentInstanceIds = layer.target.componentInstanceIds.filter(id => !ids.includes(id));
    if (ids.some(id => state.meshes.get(id)?.userData.part.role === 'ammo')) layer.target.ammoHosts = [];
  }
  state.project.layers = state.project.layers.filter(layer => layer.kind !== 'stroke' || layer.brush.stamps.length);
}));
for (const button of document.querySelectorAll('[data-inspector]')) button.addEventListener('click', () => showInspector(button.dataset.inspector));
connect('#crop-image', 'click', () => { decalEditor.crop = !decalEditor.crop; });
connect('#copy-to-back', 'click', copyToOppositeSide);
connect('#finish-image', 'click', () => { state.layerId = null; decalEditor.crop = false; renderLayers(); renderEditor(); renderSelectionGeometry(); });

connect('#undo', 'click', () => restoreHistory('undo'));
connect('#redo', 'click', () => restoreHistory('redo'));
connect('#save-project', 'click', saveProject);
connect('#new-project', 'click', async () => {
  if (!state.stock.ready) {
    await showAssetManagement();
    return;
  }
  if (state.project.layers.length || state.project.colors.length) await saveProject();
  await flushRecovery();
  state.project = await api('/api/new', {});
  state.catalog = await projectCatalog(state.project);
  setStockStatus(state.stock);
  $('#search').value = '';
  state.layerId = null;
  state.undo = [];
  state.redo = [];
  updateHistoryButtons();
  state.category = activeWeapon().category;
  renderCatalog();
  await loadAssembly(true);
  renderEditor();
  scheduleSave();
});
connect('#open-project', 'click', async () => {
  const projects = await api('/api/projects');
  const list = $('#saved-projects');
  const render = () => {
    list.replaceChildren();
    for (const project of projects.sort((a, b) => b.modified - a.modified)) {
      const row = document.createElement('div');
      row.className = 'project-row';
      const button = document.createElement('button');
      button.className = 'project-item';
      button.textContent = project.name;
      button.addEventListener('click', () => openProject({ path: project.path }).catch(handleError));
      const remove = document.createElement('button');
      remove.className = 'project-delete';
      remove.textContent = '删除';
      remove.title = '删除此保存的工程版本';
      remove.addEventListener('click', async () => {
        if (!await confirmAssetDelete(`删除工程「${project.name}」？此操作不可恢复。`, '删除工程')) return;
        await api('/api/project-delete', { path: project.path, currentProjectId: state.project.projectId });
        const index = projects.indexOf(project);
        if (index >= 0) projects.splice(index, 1);
        render();
        toast('已删除工程 ' + project.name);
      });
      row.append(button, remove);
      list.append(row);
    }
    if (!projects.length) list.innerHTML = '<p class="empty">保存的工程会显示在这里。</p>';
  };
  render();
  $('#open-dialog').showModal();
});
connect('#browse-project', 'click', () => $('#project-input').click());
connect('#project-input', 'change', async event => {
  const file = event.target.files[0];
  try {
    if (file) await openProject({ data: await fileData(file) });
  } finally {
    event.target.value = '';
  }
});
connect('#assembly-toggle', 'click', () => {
  const content = $('#assembly-content');
  content.hidden = !content.hidden;
  $('#assembly-toggle').setAttribute('aria-expanded', String(!content.hidden));
  $('#assembly-arrow').textContent = content.hidden ? '‹' : '›';
});
connect('#paint-scope', 'change', () => {
  const scope = $('#paint-scope').value;
  state.project.viewState.paintScope = scope === 'assembly' ? 'assembly' : 'selection';
  if (scope === 'ammo') {
    const part = state.assembly.parts.find(p => p.displayAmmoSample);
    if (!part) return;
    state.layerId = null;
    state.lastHit = null;
    state.project.viewState.hiddenParts = (state.project.viewState.hiddenParts || []).filter(id => id !== part.instanceId);
    applyVisibility();
    state.project.viewState.selected = [part.instanceId];
    state.project.viewState.selectedQuads = {};
    renderLayers();
    renderEditor();
  } else if (scope === 'selection' && state.project.viewState.selected.length === 1 &&
             state.meshes.get(state.project.viewState.selected[0])?.userData.part.displayAmmoSample) {
    state.project.viewState.selected = [];
    state.project.viewState.selectedQuads = {};
  }
  if (state.project.viewState.paintScope === 'assembly') {
    state.project.viewState.selected = [];
    state.project.viewState.selectedQuads = {};
  }
  renderComponents();
  renderLightEditor();
  renderSelectionGeometry();
  if (scope === 'ammo') {
    if ($('#assembly-content').hidden) $('#assembly-toggle').click();
    $('#color-panel').closest('details').open = true;
    const field = $('#components .component-row.active .part-base');
    field?.scrollIntoView({ block: 'nearest' });
    field?.focus({ preventScroll: true });
  }
  scheduleSave();
});
connect('#isolate', 'click', () => {
  if (!state.project.viewState.selected.length) { toast('先选择需要保留显示的部件'); return; }
  commit(() => {
    const selected = new Set(state.project.viewState.selected);
    const hidden = new Set(state.project.viewState.hiddenParts || []);
    for (const identity of state.meshes.keys()) {
      if (selected.has(identity)) hidden.delete(identity);
      else hidden.add(identity);
    }
    state.project.viewState.hiddenParts = [...hidden];
  }, { viewOnly: true, editor: false });
  fitView();
});
connect('#show-all', 'click', () => commit(() => { state.project.viewState.hiddenParts = []; }, { viewOnly: true, editor: false }));
connect('#restore-selected', 'click', () => {
  const selected = state.project.viewState.selected.filter(id => state.meshes.has(id));
  if (!state.project.viewState.exploded || !selected.length) return;
  commit(() => {
    const restored = new Set(state.project.viewState.restoredParts || []);
    const separate = selected.every(id => restored.has(id));
    for (const identity of selected) {
      if (separate) restored.delete(identity);
      else restored.add(identity);
    }
    state.project.viewState.restoredParts = [...restored];
  }, { viewOnly: true, editor: false });
  applyDisplayTransforms();
});
connect('#explode', 'click', () => {
  const before = clone(state.project);
  state.project.viewState.exploded = !state.project.viewState.exploded;
  state.project.viewState.restoredParts = [];
  state.project.viewState.paintScope = 'selection';
  if (state.project.viewState.exploded) state.project.viewState.distance = 1;
  animateDistance(smoothstep(state.project.viewState.exploded ? state.project.viewState.distance : 0));
  renderAssemblyControls();
  renderComponents(); renderSelectionGeometry();
  fitView(null, state.project.viewState.exploded);
  recordEdit(before);
});
connect('#fit', 'click', () => chooseView());
connect('#front', 'click', () => chooseView(new THREE.Vector3(0, -1, 0)));
connect('#back', 'click', () => chooseView(new THREE.Vector3(0, 1, 0)));
connect('#rear', 'click', () => chooseView(new THREE.Vector3(-1, 0, 0)));
document.querySelectorAll('[data-tool]').forEach(button => button.addEventListener('click', () => {
  temporaryBrush = null;
  const tool = button.dataset.tool;
  if (tool !== 'faces' || !activeDecal()) state.layerId = null;
  setTool(state.tool === tool ? 'select' : tool);
  renderLayers();
}));
connect('#clear-selection', 'click', () => {
  if (state.tool === 'faces') {
    if (activeDecal()) return toast('如需取消贴花的选面范围，请点“解除限制”');
    state.faceDraft = {};
  }
  state.project.viewState.paintScope = 'selection';
  state.lastHit = null;
  state.project.viewState.selectedQuads = {};
  state.project.viewState.selected = [];
  renderComponents(); renderSelectionGeometry(); scheduleSave();
});
for (const [button, mode] of [['import-image', 'surface'], ['import-cylinder', 'cylinder']]) {
  connect('#' + button, 'click', () => {
    $('#image-input').dataset.projectionMode = mode;
    $('#image-input').click();
  });
}
connect('#import-library', 'click', () => $('#library-input').click());
connect('#library-input', 'change', async event => {
  const files = [...event.target.files];
  event.target.value = '';
  if (files.length) await importArtwork(files);
});
connect('#image-input', 'change', async event => {
  const mode = event.target.dataset.projectionMode || 'surface';
  delete event.target.dataset.projectionMode;
  const files = [...event.target.files];
  event.target.value = '';
  if (files.length) await importArtwork(files, artworkTarget(), mode);
});
connect('#add-text', 'click', () => $('#text-dialog').showModal());
connect('#text-color', 'input', () => { $('#text-hex').value = $('#text-color').value; });
connect('#text-hex', 'change', () => {
  if (!/^#[0-9a-f]{6}$/i.test($('#text-hex').value)) throw new Error('请输入 #RRGGBB 颜色');
  $('#text-color').value = $('#text-hex').value;
});
connect('#create-text', 'click', async () => {
  const input = $('#text-content'), button = $('#create-text');
  if (!input.value.trim()) { input.setCustomValidity('请输入文字'); input.reportValidity(); return; }
  const target = artworkTarget(), generation = state.loadGeneration;
  button.disabled = true;
  try {
    const image = await api('/api/text', { text: input.value, color: $('#text-color').value });
    state.library = await api('/api/library');
    renderLibrary();
    if (state.loadGeneration !== generation || !$('#text-dialog').open) return;
    addImageLayer(image, 'text', 'surface', target);
    $('#text-dialog').close();
  } finally { button.disabled = false; }
});
connect('#text-content', 'input', event => event.target.setCustomValidity(''));
connect('#clip-check', 'click', async event => {
  const button = event.currentTarget, status = $('#clip-check-result');
  const layer = activeLayer(), revision = state.project.revision;
  if (!layer?.animation) return;
  button.disabled = true;
  status.textContent = '检查中…';
  try {
    const plan = await api('/api/export-plan', { project: state.project });
    if (layer !== activeLayer() || state.project.revision !== revision) return;
    const grids = plan.flipbookLayouts.filter(row => row.layers.includes(layer.layerId));
    const labels = {fine: '精细', high: '高清'};
    const dimensions = [...new Set(grids.map(row =>
      labels[row.detail ?? 'fine'] + ' · 容量 ' + (row.columns * row.rows) + ' 格，' +
      row.steps + ' 个时段使用 ' + row.cells + ' 格'))];
    status.textContent = plan.issues[0]?.message || (grids.length
      ? '布局预检通过 · ' + dimensions.join(' / ') : '当前装配未使用此动图');
  } catch (error) { status.textContent = error.message; }
  finally { button.disabled = false; }
});
connect('#export', 'click', () => {
  const name = $('#export-name');
  if (!name.disabled) {
    if (name.dataset.projectId !== state.project.projectId || !name.value.trim()) {
      name.dataset.projectId = state.project.projectId;
      name.value = state.project.name;
    }
    $('#export-result').replaceChildren();
  }
  $('#export-dialog').showModal();
});
connect('#export-form', 'submit', async event => {
  event.preventDefault();
  const name = $('#export-name');
  if (name.disabled) return;
  const packageName = name.value.trim();
  const result = $('#export-result');
  if (!packageName) {
    name.focus();
    result.textContent = '请输入包名';
    return;
  }
  setExportBusy(true);
  result.replaceChildren();
  $('#job-progress').value = 0;
  $('#job-elapsed').textContent = '';
  $('#job-message').textContent = '正在检查工程…';
  try {
    const project = state.project;
    const revision = project.revision;
    const originalQuality = $('#export-original-quality').checked;
    const plan = await api('/api/export-plan', { project, originalQuality });
    if (!plan.canExport) throw new Error(plan.issues[0]?.message || '当前工程没有可导出的涂装。');
    if (state.project !== project || project.revision !== revision) throw new Error('工程已更改，请重新导出。');
    $('#job-message').textContent = '正在生成预览…';
    const request = await capturePreview(Object.keys(plan.animatedLayers).length > 0);
    const job = await api('/api/export', { ...request, packageName, scope: 'current', originalQuality });
    state.jobId = job.jobId;
    setExportBusy(true);
    await pollJob();
  } catch (error) {
    setExportBusy(false);
    result.textContent = error.message;
    if (!$('#export-dialog').open) handleError(error);
  }
});
connect('#cancel-export', 'click', async () => {
  if (state.jobId) await api('/api/export-cancel', { jobId: state.jobId });
});
function setMigrationTarget(target, label) {
  state.migrationTarget = target;
  $('#migration-section').hidden = !target;
  $('#migration-target').textContent = label || '';
  $('#component-remap').value = '{}';
  $('#component-remap').disabled = false;
  $('#migrate-project').disabled = !target;
  $('#migration-report').textContent = '';
}

function formatImportedTime(value) {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '' : ' · 导入于 ' + date.toLocaleString('zh-CN', { hour12: false });
}

async function renderAssetList() {
  const [packs, stock] = await Promise.all([api('/api/asset-packs'), api('/api/stock-status')]);
  setStockStatus(stock);
  const projectLocks = new Set(Object.values(state.project.assetLocks || {}));
  const visible = packs.filter(pack => {
    const manifest = pack.manifest;
    return manifest.catalogHash === projectPackHash(state.project)
      || projectLocks.has(manifest.catalogHash)
      || pack.id === state.migrationTarget
      || pack.id.startsWith('stock/');
  });
  $('#asset-info').innerHTML = visible.map(pack => {
    const manifest = pack.manifest;
    const installed = pack.id.startsWith('installed/');
    const current = manifest.catalogHash === projectPackHash(state.project) ? ' · 当前工程' : '';
    const active = pack.active ? ' · 新工程默认' : '';
    const name = manifest.displayName || (manifest.packId + ' / ' + manifest.version);
    const targetLabel = manifest.displayName ? (manifest.displayName + ' / ' + manifest.version) : (manifest.packId + ' / ' + manifest.version);
    const imported = formatImportedTime(pack.importedAt);
    const migrate = installed && manifest.catalogHash !== projectPackHash(state.project)
      ? `<button class="pack-migrate" data-target="${escapeHTML(pack.id)}" data-label="${escapeHTML(targetLabel)}">迁移到此版本</button>`
      : '';
    const savedUsers = Array.isArray(pack.savedUsers) ? pack.savedUsers : [];
    const inUse = pack.inUse || projectLocks.has(manifest.catalogHash) || savedUsers.length > 0;
    const remove = installed
      ? `<button class="pack-delete" data-id="${escapeHTML(pack.id)}" data-label="${escapeHTML(targetLabel)}" ${inUse ? 'disabled title="当前工程、自动保存或已保存工程仍在使用此资产；请先删除相关工程版本"' : ''}>删除</button>`
      : '';
    const savedInfo = savedUsers.length
      ? `<p class="subtle">已保存工程 ${escapeHTML(savedUsers.length)} 处在用：${escapeHTML(savedUsers.join('、'))}（删除对应工程版本后可删资产）</p>`
      : '';
    const actions = (migrate || remove) ? `<div class="button-row">${migrate}${remove}</div>` : '';
    return `<h3>${escapeHTML(name)}</h3><p class="capability">${escapeHTML(manifest.packId)} / ${escapeHTML(manifest.version)} · ${escapeHTML(manifest.units)} 个原生 Unit · 构建 ${escapeHTML(manifest.gameBuild)}${escapeHTML(current)}${escapeHTML(active)}${escapeHTML(imported)}</p>${savedInfo}${actions}`;
  }).join('');
  const imported = packs.find(pack => pack.id === state.migrationTarget);
  if (imported) {
    const manifest = imported.manifest;
    const label = manifest.displayName ? (manifest.displayName + ' / ' + manifest.version) : (manifest.packId + ' / ' + manifest.version);
    setMigrationTarget(imported.id, `迁移目标为 ${label}`);
  } else if (!(state.migrationTarget && state.migrationTarget.startsWith('installed/'))) {
    setMigrationTarget(stock.ready && stock.packHash !== projectPackHash(state.project) ? 'builtin' : null,
      `迁移目标为默认资产（构建 ${stock.cachedBuild}）`);
  } else {
    setMigrationTarget(null, '');
  }
}

async function showAssetManagement() {
  await renderAssetList();
  $('#assets-dialog').showModal();
}

let assetNameResolve = null;
function askAssetName(defaultName, title = '命名导入资产') {
  return new Promise(resolve => {
    const dialog = $('#asset-name-dialog');
    $('#asset-name-title').textContent = title;
    $('#asset-name-input').value = defaultName || '';
    const previous = assetNameResolve;
    assetNameResolve = resolve;
    if (previous) previous(null);
    dialog.addEventListener('close', () => {
      if (assetNameResolve === resolve) { assetNameResolve = null; resolve(null); }
    }, { once: true });
    dialog.showModal();
    $('#asset-name-input').focus();
    $('#asset-name-input').select();
  });
}
connect('#asset-name-form', 'submit', event => {
  event.preventDefault();
  const value = $('#asset-name-input').value.trim();
  if (!value) return;
  const resolve = assetNameResolve;
  assetNameResolve = null;
  $('#asset-name-dialog').close();
  if (resolve) resolve(value);
});
connect('#asset-name-cancel', 'click', () => $('#asset-name-dialog').close());

let assetDeleteResolve = null;
function confirmAssetDelete(message, title = '删除资产') {
  return new Promise(resolve => {
    const dialog = $('#asset-delete-dialog');
    $('#asset-delete-title').textContent = title;
    $('#asset-delete-message').textContent = message;
    assetDeleteResolve = resolve;
    dialog.addEventListener('close', () => {
      if (assetDeleteResolve === resolve) { assetDeleteResolve = null; resolve(false); }
    }, { once: true });
    dialog.showModal();
  });
}
connect('#asset-delete-confirm', 'click', () => {
  const resolve = assetDeleteResolve;
  assetDeleteResolve = null;
  $('#asset-delete-dialog').close();
  if (resolve) resolve(true);
});
connect('#asset-delete-cancel', 'click', () => $('#asset-delete-dialog').close());

connect('#assets', 'click', showAssetManagement);
connect('#asset-info', 'click', async event => {
  const migrate = event.target.closest?.('.pack-migrate');
  if (migrate) {
    setMigrationTarget(migrate.dataset.target, `迁移目标为 ${migrate.dataset.label}`);
    return;
  }
  const remove = event.target.closest?.('.pack-delete');
  if (!remove) return;
  if (!await confirmAssetDelete(`删除资产「${remove.dataset.label}」？此操作不可恢复。`)) return;
  const result = await api('/api/assets/delete', {
    id: remove.dataset.id,
    currentLocks: Object.values(state.project.assetLocks || {})
  });
  if (state.migrationTarget === remove.dataset.id) state.migrationTarget = null;
  await renderAssetList();
  toast('已删除资产 ' + result.displayName);
});
connect('#import-pack', 'click', () => $('#pack-input').click());
connect('#pack-input', 'change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  const data = await fileData(file);
  const name = await askAssetName(file.name.replace(/\.[^.]+$/, ''), '命名导入资产');
  event.target.value = '';
  if (!name) return;
  const result = await api('/api/assets/import', { data, name });
  state.migrationTarget = result.id;
  await renderAssetList();
  $('#migration-report').textContent = JSON.stringify(result, null, 2);
});
connect('#import-patch', 'click', () => $('#patch-input').click());
connect('#patch-input', 'change', async event => {
  const files = [...event.target.files];
  if (!files.length) return;
  const report = $('#patch-report');
  const base = files[0].name.replace(/\.patch_\d+(\.(gpu_resources|stream))?$/, '');
  const defaultName = '导入 ' + (base || '外部补丁');
  const filesData = await Promise.all(files.map(async file => ({ name: file.name, data: await fileData(file) })));
  event.target.value = '';
  const name = await askAssetName(defaultName, '命名导入资产');
  if (!name) return;
  report.textContent = '正在合并外部补丁与游戏资产…';
  try {
    const result = await api('/api/import-patch', {
      label: name,
      files: filesData
    });
    report.textContent = JSON.stringify(result.report, null, 2);
    const existing = Object.keys(state.project.assetLocks || {})
      .some(key => key.startsWith(result.packId + '.'));
    if (existing) {
      // Same patch asset already backs this project: keep the painted project
      // and offer the new version as its migration target.
      state.migrationTarget = `installed/${result.packId}/${result.version}`;
      await renderAssetList();
      setMigrationTarget(`installed/${result.packId}/${result.version}`,
        `迁移目标为 ${name} / ${result.version}`);
      report.textContent = '已导入补丁新版本。点击「迁移并另存工程」即可把当前工程迁移到该版本；选面贴花会按原来的枪身位置映射。\n'
        + JSON.stringify(result.report, null, 2);
      return;
    }
    $('#assets-dialog').close();
    await openProject({ path: result.saved.relativePath });
  } catch (error) {
    report.textContent = error.message;
  }
});
connect('#migrate-project', 'click', async () => {
  const button = $('#migrate-project');
  button.disabled = true;
  try {
    await migrateProject();
  } finally {
    button.disabled = !state.migrationTarget;
  }
});

async function migrateProject() {
  await flushRecovery();
  const result = await api('/api/migrate', { project: state.project, targetPack: state.migrationTarget, componentRemap: JSON.parse($('#component-remap').value) });
  const catalog = await projectCatalog(result.project);
  await api('/api/save', { project: result.project });
  await writeRecovery(result.project);
  state.project = result.project;
  state.catalog = catalog;
  setStockStatus(state.stock);
  $('#search').value = '';
  state.layerId = null;
  state.undo = [];
  state.redo = [];
  state.category = activeWeapon().category;
  renderCatalog();
  updateHistoryButtons();
  $('#migration-report').textContent = JSON.stringify({ layers: result.report, retiredContent: result.project.migration.retiredContent }, null, 2);
  $('#component-remap').disabled = true;
  $('#migration-target').textContent = '迁移副本已保存';
  state.migrationTarget = null;
  await loadAssembly(true);
  toast('迁移工程已另存为新版本');
}

window.addEventListener('keydown', event => {
  if (event.key === 'Escape') closeContextMenu();
  const editing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') { event.preventDefault(); saveProject().catch(handleError); return; }
  if (document.querySelector('dialog[open]')) return;
  if (event.key === 'Escape') {
    temporaryBrush = null;
    if (['place', 'faces', 'copyPanel'].includes(state.tool)) { setTool('select'); return; }
    state.layerId = null;
    setTool('select'); renderLayers(); renderEditor();
    return;
  }
  if (editing) return;
  if (event.ctrlKey && event.key.toLowerCase() === 'z') { event.preventDefault(); finishBrush(); restoreHistory(event.shiftKey ? 'redo' : 'undo').catch(handleError); }
  if (event.ctrlKey && event.key.toLowerCase() === 'y') { event.preventDefault(); finishBrush(); restoreHistory('redo').catch(handleError); }
  if (event.ctrlKey && event.key.toLowerCase() === 'd') { event.preventDefault(); duplicateLayer(); }
  if (event.key === 'Delete') deleteLayer();
  if (event.key.toLowerCase() === 'f') chooseView();
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key.toLowerCase() === 'b' && !event.repeat && !temporaryBrush) {
    event.preventDefault();
    temporaryBrush = { tool: state.tool, layerId: state.layerId, generation: state.loadGeneration,
      draft: state.faceDraft, operation: state.faceOperation };
    state.layerId = null; setTool('paint'); renderLayers(); renderEditor();
  }
  if (event.key.toLowerCase() === 'v') { temporaryBrush = null; state.layerId = null; setTool('select'); renderEditor(); }
});

window.studio = {
  getModel: () => modelRoot,
  getProject: () => clone(state.project),
  getAssembly: () => clone(state.assembly),
  capturePreview,
  requestClose: async () => {
    try {
      await flushRecovery();
      window.chrome?.webview?.postMessage('studio-save-layout');
      window.chrome?.webview?.postMessage('studio-close-approved');
    } catch (error) { handleError(error); }
  }
};

const stockLabels = { unit: '模型', material: '材质', texture: '纹理' };

function showStockMessage(message, details) {
  for (const element of document.querySelectorAll('[data-stock-status]')) element.textContent = message;
  for (const element of document.querySelectorAll('[data-stock-details]')) {
    element.hidden = !details;
    element.open = false;
    if (!details) continue;
    const entries = details.resources.map(row => `${stockLabels[row.kind] || row.kind} ${row.id}`);
    if (!entries.length && details.log) entries.push(details.log.trim());
    if (details.diagnosticPath) entries.push('', `诊断文件 ${details.diagnosticPath}`);
    element.querySelector('pre').textContent = entries.join('\n');
  }
}

function usesEmbeddedAssets() {
  return state.project && projectPackHash(state.project) !== state.stock.packHash;
}

function setStockStatus(stock) {
  state.stock = stock;
  const messages = [];
  if (stock.installedBuild) messages.push(`本机游戏构建 ${stock.installedBuild}`);
  if (stock.cachedBuild) messages.push(`默认资产构建 ${stock.cachedBuild}`);
  if (!stock.ready || stock.buildMismatch) messages.push(`随附配方构建 ${stock.supportedBuilds.join('、')}`);
  if (stock.buildMismatch) messages.push('游戏与当前配方构建不同，请先核对安装目录和工具版本');
  if (usesEmbeddedAssets())
    messages.push(stock.ready ? '该工程使用内嵌资产。迁移并另存后可使用当前目录，请复核有变化的选面和笔触' : '该工程使用内嵌资产，请先准备本机游戏资源再迁移工程');
  $('#assets').textContent = stock.buildMismatch ? '资产（构建不同）' : usesEmbeddedAssets() ? '资产（内嵌）' : '资产';
  showStockMessage(messages.join('。'));
}

for (const selector of ['#choose-stock', '#prepare-stock-again']) {
  connect(selector, 'click', () => {
    if (!window.chrome?.webview) throw new Error('请在桌面程序中选择游戏目录');
    window.chrome.webview.postMessage('stock-choose-folder');
  });
}
connect('#open-stock-project', 'click', () => $('#project-input').click());
for (const name of ['bilibili', 'github']) {
  connect('#author-' + name, 'click', event => {
    if (!window.chrome?.webview) return;
    event.preventDefault();
    window.chrome.webview.postMessage('author-open-' + name);
  });
}
window.chrome?.webview?.addEventListener('message', async event => {
  if (event.data?.type === 'author-link-error') {
    toast(event.data.message, true);
    return;
  }
  if (event.data?.type !== 'stock-folder') return;
  const buttons = document.querySelectorAll('[data-choose-stock]');
  for (const button of buttons) button.disabled = true;
  showStockMessage('正在校验本机游戏资源…');
  try {
    await flushRecovery();
    await api('/api/prepare-stock', { gameDirectory: event.data.path });
    location.reload();
  } catch (error) {
    const details = error.details;
    const messages = [error.message];
    if (details) {
      messages.push(`本机构建 ${details.installedBuild || '未识别'}，配方构建 ${details.targetBuild}`);
      const counts = Object.entries(details.counts).map(([kind, count]) => `${stockLabels[kind] || kind} ${count} 项`);
      if (counts.length) messages.push(counts.join('，'));
    }
    showStockMessage(messages.join('。'), details);
  } finally {
    for (const button of buttons) button.disabled = false;
  }
});

async function start() {
  const [stock, recovery] = await Promise.all([api('/api/stock-status'), api('/api/recovery?details=1')]);
  const restored = recovery.project;
  state.project = restored;
  setStockStatus(stock);
  if (!restored) {
    $('.workspace').hidden = true;
    $('#stock-screen').hidden = false;
    $('#status').textContent = '等待准备游戏资源';
    window.__studioReady = true;
    return;
  }
  [state.catalog, state.library] = await Promise.all([projectCatalog(state.project), api('/api/library')]);
  state.category = activeWeapon().category;
  state.project.viewState.selectedQuads ||= {};
  state.project.viewState.paintScope ||= 'selection';
  state.project.colors ||= [];
  if (state.project.viewState.interactionVersion !== 3) {
    Object.assign(state.project.viewState, { selected: [], selectedQuads: {}, selectionMode: 'component', paintScope: 'selection', interactionVersion: 3 });
  }
  state.project.viewState.selectionMode = 'component'; state.project.viewState.selectedQuads = {};
  renderCatalog();
  renderLibrary();
  renderEditor();
  updateHistoryButtons();
  await loadAssembly(true);
  $('#save-state').textContent = state.project.revision ? '已恢复工作台' : '新工程';
  if (recovery.source === 'previous.json') {
    $('#save-state').textContent = '已恢复上一份备份';
    toast('最近的自动保存不可用，已读取上一份备份。请核对最近的修改并保存工程。', true);
  } else if (recovery.source === 'unavailable') {
    $('#save-state').textContent = '未能恢复工作台';
    toast('自动保存和备份均不可用。可从「工程」打开之前保存的文件。', true);
  } else if (usesEmbeddedAssets()) toast('已恢复工程内嵌模型，迁移入口在「工程 → 资产」。');
  const job = await api('/api/export-status');
  if (job?.state === 'running') {
    state.jobId = job.jobId;
    $('#export-name').value = state.project.name;
    setExportBusy(true);
    pollJob().catch(handleError);
  }
}

start().catch(error => {
  window.__startupError = error.message;
  $('#loading-text').textContent = error.message;
  handleError(error);
});
