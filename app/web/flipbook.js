// One bounded queue per workbench. A layer copied to other parts can share
// source frames even when the copies use different speeds or loop counts.
export class ClipLoader {
  constructor(load) {
    this.load = load;
    this.jobs = new Map();
    this.active = 0;
  }

  request(clip, generation) {
    const key = clip.frames.join('/');
    let job = this.jobs.get(key);
    if (!job) {
      job = { key, sources: clip.frames.slice(), frames: [], next: 0, complete: 0, total: clip.frames.length };
      job.pending = new Promise((resolve, reject) => { job.resolve = resolve; job.reject = reject; });
      this.jobs.set(key, job);
    }
    job.generation = generation;
    this.pump();
    return job.pending;
  }

  // A refresh requests all current clips synchronously before retiring old
  // jobs. In-flight reads may finish but cannot complete a replacement job.
  retire(generation) {
    let changed = false;
    for (const [key, job] of this.jobs) {
      if (job.generation === generation) continue;
      this.jobs.delete(key);
      job.resolve(null);
      changed = true;
    }
    return changed;
  }

  pump() {
    while (this.active < 6) {
      const job = [...this.jobs.values()].find(item => item.next < item.total);
      if (!job) return;
      // Round-robin across different clips when opening a layered project.
      this.jobs.delete(job.key);
      this.jobs.set(job.key, job);
      this.read(job, job.next++);
    }
  }

  async read(job, i) {
    this.active++;
    try {
      const texture = await this.load(job.sources[i]);
      if (this.jobs.get(job.key) !== job) return;
      job.frames[i] = texture;
      if (++job.complete === job.total) {
        this.jobs.delete(job.key);
        job.resolve(job.frames);
      }
    } catch (error) {
      if (this.jobs.get(job.key) !== job) return;
      this.jobs.delete(job.key);
      job.reject(error);
    } finally {
      this.active--;
      this.pump();
    }
  }
}

// All viewports and components read one timeline. Scrubbing never modifies the project.
export function frameAt(clip, seconds) {
  const total = clip.durations.reduce((a,b) => a + b, 0);
  const time = clipTime(clip, seconds);
  if (clip.loops && time >= total * clip.loops) return clip.frames.length - 1;
  let phase = time % total;
  for (let index = 0; index < clip.frames.length; ++index) {
    if (phase < clip.durations[index]) return index;
    phase -= clip.durations[index];
  }
  return clip.frames.length - 1;
}

// Avoid selecting the previous frame when a typed exact boundary such as
// 1.001 s rounds to 1000.9999999999999 ms in JavaScript.
function clipTime(clip, seconds) {
  const t = Math.max(0, seconds * 1000 * clip.speed);
  const rounded = Math.round(t);
  return Math.abs(t - rounded) <= Number.EPSILON * Math.max(1,t) * 2 ? rounded : t;
}

export function playbackNote(clip) {
  const length = clip.durations.reduce((a,b) => a+b,0) * clip.loops / clip.speed;
  const end = length < 100 ? Number(length.toFixed(3)) + ' 毫秒' : Number((length/1000).toFixed(3)) + ' 秒';
  return (clip.loops ? '场景开始约 ' + end + '后播完，晚出现时可能只看到末帧。' : '按场景时间循环。') +
    '军械库按首帧设计，实际显示以游戏为准。';
}

export function startOf(clip, frame) {
  return (clip.durations.slice(0, frame).reduce((a, b) => a + b, 0) + .001) / (clip.speed * 1000);
}

export function installTimeline({ getLayer, editableLayer, commit, setTime, getTime, notify, progress }) {
  const $ = selector => document.querySelector(selector);
  const play = $('#clip-play'), slider = $('#clip-seek'), ms = $('#clip-delay');
  const strip = $('#clip-strip'), compare = $('#clip-armory');
  const activity = $('#clip-activity');
  const scene = $('#clip-second'), clock = $('#clip-clock'), now = $('#clip-now');
  let playing = true, last = -1, bound = null;
  const armory = () => compare.checked && bound != null && bound === getLayer()?.layerId;
  function setMode(checked) {
    compare.checked = checked;
    for (const el of [play, ms, $('#clip-speed'), $('#clip-loops')]) el.disabled = checked;
    last = -1;
    strip.querySelector('[aria-current]')?.removeAttribute('aria-current');
  }
  compare.onchange = () => { setMode(compare.checked); redraw(); };
  function redraw() {
    const layer = getLayer(), clip = layer?.animation;
    if (!clip || bound !== layer.layerId) return;
    const finished = clip.loops && !armory() &&
      clipTime(clip, getTime()) >= clip.loops * clip.durations.reduce((a,b) => a+b,0);
    if (clock.open) {
      const value = armory() ? '首帧对照' : getTime().toFixed(playing ? 1 : 3) + ' 秒';
      if (now.textContent !== value) now.textContent = value;
    } else if (now.textContent) now.textContent = '';
    const message = progress() || (finished ? '已播完，停在末帧。点“重播”从头开始。' : '');
    if (activity.textContent !== message) {
      activity.textContent = message;
      activity.hidden = !message;
    }
    const frame = armory() ? 0 : frameAt(clip, getTime());
    if (frame === last) return;
    strip.children[last]?.removeAttribute('aria-current');
    last = frame;
    const current = strip.children[frame];
    if (current) {
      current.setAttribute('aria-current','true');
      if (!playing || armory()) reveal(current);
    }
    slider.value = frame;
    $('#clip-step').textContent = (frame + 1) + ' / ' + clip.frames.length;
    if (document.activeElement !== ms) ms.value = clip.durations[frame];
  }
  function reveal(item) {
    const area = strip.getBoundingClientRect(), box = item.getBoundingClientRect();
    if (box.left < area.left) strip.scrollLeft += box.left - area.left - 3;
    if (box.right > area.right) strip.scrollLeft += box.right - area.right + 3;
  }
  function pause(stop) {
    playing = !stop;
    play.textContent = playing ? '暂停' : '播放';
    play.setAttribute('aria-label', playing ? '暂停全部动图' : '播放全部动图');
    if (stop && strip.children[last]) reveal(strip.children[last]);
  }
  function seek() {
    const clip = getLayer()?.animation;
    if (!clip) return;
    if (compare.checked) setMode(false);
    pause(true);
    setTime(startOf(clip, +slider.value));
    redraw();
  }
  play.onclick = () => {
    const clip = getLayer().animation;
    if (!playing && clip.loops && clipTime(clip, getTime()) >=
        clip.loops * clip.durations.reduce((a,b) => a+b, 0)) setTime(0);
    pause(playing);
  };
  const restart = () => { setMode(false); setTime(0); pause(false); redraw(); };
  function jump() {
    const t = scene.valueAsNumber;
    if (!scene.reportValidity() || !Number.isSafeInteger(Math.trunc(t * 8000))) {
      notify('请输入有效的非负场景秒数',true);
      return;
    }
    setMode(false);
    pause(true);
    setTime(t);
    redraw();
  }
  $('#clip-jump').onclick = jump;
  scene.onkeydown = event => {
    if (event.key === 'Enter') { event.preventDefault(); jump(); }
  };
  $('#clip-restart').onclick = restart;
  slider.oninput = seek;
  ms.onfocus = seek;
  function render() {
    const layer = getLayer(), clip = layer?.animation;
    $('#clip-panel').hidden = !clip;
    if (!clip || bound !== layer.layerId) setMode(false);
    bound = clip ? layer.layerId : null;
    last = -1;
    $('#clip-check-result').textContent = '';
    strip.querySelector('[aria-current]')?.removeAttribute('aria-current');
    if (!clip) { strip.replaceChildren(); delete strip.dataset.key; return; }
    const key = clip.frames.join('/');
    if (strip.dataset.key !== key) {
      strip.dataset.key = key;
      strip.replaceChildren(...clip.frames.map((hash,i) => {
        const button = document.createElement('button');
        const thumb = new Image();
        thumb.loading = 'lazy';
        thumb.alt = '';
        thumb.src = '/images/' + hash + '.png';
        button.append(thumb,document.createElement('span'));
        button.onclick = () => { slider.value = i; seek(); };
        return button;
      }));
    }
    clip.durations.forEach((delay,i) => {
      strip.children[i].lastElementChild.textContent = delay + ' ms';
      strip.children[i].title = '第 ' + (i+1) + ' 帧 · ' + delay + ' 毫秒';
    });
    $('#clip-note').textContent = playbackNote(clip);
    slider.max = clip.frames.length - 1;
    $('#clip-speed').value = clip.speed;
    $('#clip-loops').value = clip.loops;
    $('#clip-opacity').value = Math.round((layer.opacity ?? 1) * 100);
    $('#clip-detail').value = clip.detail === 'high' ? 'high' : 'fine';
    $('#clip-detail-note').textContent = (clip.detail === 'high'
      ? '图集边长上限 4096，烘焙更慢，内存占用更高。'
      : '自动匹配贴花比例，较大的选面贴花可使用 4096 图集。') + '只影响重新导出的结果。';
    const duration = clip.durations.reduce((a,b) => a+b,0) / clip.speed;
    $('#clip-length').textContent = duration < 10 ? Number(duration.toFixed(3)) + ' 毫秒 / 轮' :
      (duration / 1000).toFixed(2) + ' 秒 / 轮';
    pause(!playing);
    redraw();
  }
  $('#clip-detail').onchange = event => {
    const layer = getLayer(), value = event.currentTarget.value;
    if (!layer?.animation || layer.layerId !== bound || value === (layer.animation.detail ?? 'fine')) return;
    try {
      commit(() => { editableLayer().animation.detail = value; });
    } catch (error) { render(); notify(error.message, true); }
  };
  for (const key of ['delay', 'speed', 'loops', 'opacity']) {
    const field = $('#clip-' + key);
    field.onchange = () => {
      const layer = getLayer(), clip = layer?.animation;
      if (!clip || layer.layerId !== bound) return;
      if (!field.value || !field.checkValidity()) {
        notify('请检查数值范围', true);
        field.value = key === 'delay' ? clip.durations[last] : key === 'opacity' ? Math.round(layer.opacity * 100) : clip[key];
        return;
      }
      const at = last, value = +field.value;
      try {
        commit(() => {
          const target = editableLayer();
          if (key === 'delay') target.animation.durations[at] = value;
          else if (key === 'opacity') target.opacity = value / 100;
          else target.animation[key] = value;
          if (key !== 'opacity') setTime(startOf(target.animation, at));
        });
        if (key === 'delay') ms.value = value;
      } catch (error) { render(); notify(error.message, true); }
    };
  }
  return { render, redraw, restart, get playing() { return playing && !armory(); }, get armory() { return armory(); } };
}

