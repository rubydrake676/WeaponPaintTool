import { frameAt } from './flipbook.js';

// A migrated fill or base image can be shared by several components. Keep
// dormant variants and the unedited components on their original layer.
export function withoutPaintTargets(layer, parts) {
  if (!parts.length) return layer;
  const removed = new Set(parts.map(part => part.paintSourceId || part.instanceId));
  const ammoHosts = new Set(parts.filter(part => part.role === 'ammo').map(part => part.hostEntityId));
  const target = { ...layer.target };
  if (target.ammoHosts) target.ammoHosts = target.ammoHosts.filter(host => !ammoHosts.has(host));
  if (target.scope === 'components') {
    target.componentInstanceIds = (target.componentInstanceIds || []).filter(id => !removed.has(id));
    if (!target.componentInstanceIds.length && !target.ammoHosts?.length) return null;
  } else {
    target.excludedComponentInstanceIds = [...new Set([...(target.excludedComponentInstanceIds || []), ...removed])];
  }
  return { ...layer, target };
}

// Keep pending changes outside the project. Applying creates one undo step.
export function installBaseImages({ library, importFile }) {
  const dialog = document.querySelector('#base-dialog');
  const el = id => dialog.querySelector('#base-' + id);
  const file = el('file'), list = el('library'), preview = el('preview');
  const x = el('x'), y = el('y'), opacity = el('opacity');
  const color = el('color'), hex = el('hex'), error = el('error');
  const speed = el('speed'), loops = el('loops'), detail = el('detail');
  let draft, current, originalColor, apply, generation = 0, busy = false;
  let timer;

  function animatePattern() {
    cancelAnimationFrame(timer);
    const animation = draft?.animation;
    if (!animation) return;
    const clip = { ...animation, speed: +speed.value, loops: +loops.value };
    const start = performance.now();
    let previous = -1;
    const draw = now => {
      if (!dialog.open || draft?.animation !== animation) return;
      const index = frameAt(clip, (now - start) / 1000);
      if (previous !== index) {
        el('pattern').style.backgroundImage = 'url("/images/' + clip.frames[index] + '.png")';
        previous = index;
      }
      timer = requestAnimationFrame(draw);
    };
    timer = requestAnimationFrame(draw);
  }

  function showError(message = '') {
    error.hidden = !message;
    error.textContent = message;
  }

  function setLibrary(open) {
    list.hidden = !open;
    el('library-toggle').setAttribute('aria-expanded', String(open));
    list.replaceChildren();
    if (!open) return;
    for (const item of library()) {
      const button = document.createElement('button'), img = new Image(), name = document.createElement('span');
      button.className = 'image-card';
      button.classList.toggle('active', draft?.imageHash === item.hash);
      button.title = item.name;
      img.alt = '';
      img.loading = 'lazy';
      img.src = '/images/' + item.hash + '.png';
      name.textContent = item.name;
      button.append(img, name);
      button.onclick = () => choose(item);
      list.append(button);
    }
    if (!list.children.length) list.textContent = '还没有素材，可从本地选择图片或 MP4 视频。';
  }

  function update() {
    const pattern = el('pattern');
    const tiles = control => Math.max(1, Math.min(16, Math.round(+control.value || 1)));
    pattern.style.backgroundSize = (100 / tiles(x)) + '% ' + (100 / tiles(y)) + '%';
    pattern.style.opacity = opacity.value / 100;
    el('percent').value = opacity.value + '%';
    for (const control of [x, y, opacity, el('remove')]) control.disabled = !draft || busy;
    for (const control of [el('import'), el('library-toggle'), preview]) control.disabled = busy;
    el('apply').disabled = busy || (!draft && !current && !hex.value.trim());
  }

  function render() {
    showError();
    setLibrary(false);
    const clip = draft?.animation;
    el('motion').hidden = !clip;
    el('empty').hidden = !!draft;
    el('name').textContent = draft ? (clip ? clip.frames.length + ' 帧 · ' : '') + draft.name : '选择图片';
    el('name').title = el('name').textContent;
    el('pattern').style.backgroundImage = draft ? 'url("/images/' + draft.imageHash + '.png")' : '';
    if (clip) {
      speed.value = clip.speed;
      loops.value = clip.loops;
      detail.value = clip.detail === 'high' ? 'high' : 'fine';
    }
    animatePattern();
    update();
  }

  function choose(image) {
    draft = { name: image.name, imageHash: image.hash };
    if (image.animation) draft.animation = structuredClone(image.animation);
    render();
  }

  async function load(item) {
    if (busy || !item) return;
    const ticket = generation;
    busy = true;
    setLibrary(false);
    showError();
    update();
    el('name').textContent = '正在导入…';
    try {
      const image = await importFile(item);
      if (ticket === generation) {
        if (image) choose(image);
        else render();
      }
    } catch (e) {
      if (ticket === generation) {
        render();
        showError(e.message);
      }
    } finally {
      if (ticket === generation) { busy = false; update(); }
    }
  }

  el('library-toggle').onclick = () => setLibrary(list.hidden);
  el('import').onclick = preview.onclick = () => file.click();
  file.onchange = () => { const item = file.files[0]; file.value = ''; load(item); };
  preview.ondragover = event => { event.preventDefault(); preview.classList.add('dragging'); };
  preview.ondragleave = () => preview.classList.remove('dragging');
  preview.ondrop = event => {
    event.preventDefault();
    preview.classList.remove('dragging');
    load(event.dataTransfer.files[0]);
  };
  for (const control of [x, y, opacity]) control.oninput = update;
  speed.onchange = loops.onchange = () => {
    if (speed.validity.valid && loops.validity.valid) animatePattern();
  };
  color.oninput = () => { hex.value = color.value; showError(); update(); };
  const normalize = () => hex.value.trim().replace(/^#?([a-f0-9]{6})$/i, '#$1').toLowerCase();
  hex.oninput = () => {
    const value = normalize();
    if (/^#[a-f0-9]{6}$/.test(value)) color.value = value;
    showError();
    update();
  };
  el('remove').onclick = () => { draft = null; render(); };
  el('cancel').onclick = () => dialog.close();
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    generation++;
    cancelAnimationFrame(timer);
    draft = current = apply = null;
    el('pattern').style.backgroundImage = '';
    setLibrary(false);
  });
  el('apply').onclick = () => {
    const value = normalize();
    if (value && !/^#[a-f0-9]{6}$/.test(value)) {
      showError('请输入六位十六进制色值，例如 #3366CC。');
      hex.focus();
      return;
    }
    if (draft) {
      const inputs = draft.animation ? [x, y, speed, loops] : [x, y];
      if (!inputs.every(input => input.reportValidity())) return;
      draft.tiles = [+x.value, +y.value];
      draft.opacity = +opacity.value / 100;
      if (draft.animation) Object.assign(draft.animation, { speed: +speed.value, loops: +loops.value, detail: detail.value });
    }
    const changed = value && value !== originalColor;
    if (changed || draft || current) apply(draft, changed ? value : null);
    dialog.close();
  };
  return {
    open(part, background, fill, onApply) {
      generation++;
      busy = false;
      current = background;
      apply = onApply;
      draft = background ? { name: background.name, imageHash: background.imageHash } : null;
      if (background?.animation) draft.animation = structuredClone(background.animation);
      originalColor = (fill || '').toLowerCase();
      hex.value = originalColor;
      color.value = originalColor || '#808080';
      [x.value, y.value] = background?.tiles || [1, 1];
      opacity.value = Math.round(100 * (background?.opacity ?? 1));
      el('title').textContent = '底图图片 · ' + part.label;
      el('hint').textContent = '图片按部件原有的纹理坐标铺满各面，透明处显示下方底色。贴花和笔触保留在上方。' +
        (part.role === 'ammo' ? '弹药与抛壳同步更改。' : '');
      render();
      dialog.showModal();
    }
  };
}
