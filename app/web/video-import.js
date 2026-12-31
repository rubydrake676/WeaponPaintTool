// WebView2 reads the local movie. Only scaled pixels and their timing cross
// the loopback connection. The workbench and the game use the same flipbook.
const PIXELS = 32 * 1024 * 1024, MAX_FRAMES = 256, MAX_EDGE = 2048;
const MAX_MS = 16_777_215;
export const isMP4 = file => /\.mp4$/i.test(file.name) || file.type === 'video/mp4';

export function videoPlan(width, height, startMs, endMs, fps) {
  const durationMs = endMs - startMs;
  if (![width, height, startMs, endMs, fps].every(Number.isSafeInteger) ||
      width <= 0 || height <= 0 || Math.max(width, height) > 65535 || fps < 1 || fps > 60 ||
      startMs < 0 || durationMs < 2 || durationMs > MAX_MS) {
    throw new Error('请选择有效的视频片段，结束时间必须晚于起点');
  }
  const count = Math.min(MAX_FRAMES, Math.max(2, Math.round(durationMs * fps / 1000)));
  const scale = Math.min(1, MAX_EDGE / Math.max(width, height), Math.sqrt(PIXELS / (width * height * count)));
  const w = Math.max(1, Math.floor(width * scale)), h = Math.max(1, Math.floor(height * scale));
  return { sourceSize: [width, height], width: w, height: h, startMs, durationMs, count };
}

export function sampleTime(plan, index) {
  // Stay off frame boundaries, where MP4 timebase rounding is visible.
  return (plan.startMs + (index + .5) * plan.durationMs / plan.count) / 1000;
}

function mediaEvent(movie, event, signal, action) {
  return new Promise((resolve, reject) => {
    const clean = () => {
      clearTimeout(timeout);
      movie.removeEventListener(event, ready);
      movie.removeEventListener('error', failure);
      signal.removeEventListener('abort', abort);
    };
    const ready = () => { clean(); resolve(); };
    const failure = () => {
      clean();
      reject(new Error('无法解码这段视频。请检查文件是否完整，建议使用 H.264 编码的 MP4。'));
    };
    const abort = () => { clean(); reject(signal.reason); };
    const timeout = setTimeout(failure, 20000);
    movie.addEventListener(event, ready);
    movie.addEventListener('error', failure);
    signal.addEventListener('abort', abort);
    if (signal.aborted) return abort();
    try { action(); } catch { failure(); }
  });
}

async function extract(movie, file, plan, signal, report) {
  const canvas = document.createElement('canvas');
  canvas.width = plan.width;
  canvas.height = plan.height;
  const ctx = canvas.getContext('2d', { alpha: false, willReadFrequently: true });
  if (!ctx) throw new Error('画面缓冲区不可用，请关闭其他窗口后重试');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  const pieces = [JSON.stringify({ ...plan, name: Array.from(file.name).slice(0, 120).join('') }) + '\n'];
  for (let index = 0; index < plan.count; index++) {
    await mediaEvent(movie, 'seeked', signal, () => { movie.currentTime = sampleTime(plan, index); });
    signal.throwIfAborted();
    if (movie.readyState < 2 || movie.videoWidth !== plan.sourceSize[0] || movie.videoHeight !== plan.sourceSize[1])
      throw new Error('视频中途缺少画面或分辨率发生变化，请缩短片段');
    ctx.drawImage(movie, 0, 0, plan.width, plan.height);
    const pixels = ctx.getImageData(0, 0, plan.width, plan.height).data;
    pieces.push(new Blob([pixels]));
    report(index + 1);
  }
  return new Blob(pieces, { type: 'application/octet-stream' });
}

export async function importVideo(file, api) {
  const el = id => document.querySelector('#video-' + id);
  const dialog = el('dialog'), movie = el('preview'), submit = el('import');
  const cancel = el('cancel'), play = el('play'), seek = el('seek');
  const start = el('start'), end = el('end'), fps = el('fps'), info = el('info');
  const progress = el('progress'), status = el('status'), error = el('error');
  if (dialog.open) throw new Error('请先完成正在导入的视频');
  const url = URL.createObjectURL(file);
  const controller = new AbortController(), { signal } = controller;
  let loading = true, saving = false, extracting = false, plan, duration;
  const seconds = ms => (ms / 1000).toFixed(3);
  const listen = (target, event, fn) => target.addEventListener(event, fn, { signal });
  let clock;
  const pause = () => { cancelAnimationFrame(clock); movie.pause(); play.textContent = '播放片段'; };
  const showError = message => {
    error.hidden = !message;
    error.textContent = message;
  };
  const controls = () => {
    const busy = loading || extracting || saving;
    for (const field of [start, end, fps, seek, el('mark-start'), el('mark-end')]) field.disabled = busy;
    play.disabled = submit.disabled = busy || !plan;
    cancel.disabled = saving;
    cancel.textContent = extracting ? '停止抽帧' : '取消';
    progress.hidden = !(extracting || saving);
  };
  const display = () => {
    if (signal.aborted || loading) return;
    const now = Math.round(movie.currentTime * 1000);
    seek.value = now;
    el('time').textContent = seconds(now) + ' / ' + seconds(duration) + ' 秒';
  };
  const recalculate = () => {
    pause();
    plan = null;
    showError('');
    info.textContent = '';
    try {
      const from = Math.round(start.valueAsNumber * 1000), to = Math.round(end.valueAsNumber * 1000);
      if (to > duration || from < 0) throw new Error('片段超出原视频时长');
      plan = videoPlan(movie.videoWidth, movie.videoHeight, from, to, +fps.value);
      const rate = plan.count * 1000 / plan.durationMs;
      const limit = plan.count === MAX_FRAMES && rate < +fps.value ? ' · 已按 256 帧上限降帧' : '';
      info.textContent = seconds(plan.durationMs) + ' 秒 / 轮 · ' + plan.count + ' 帧 · ' +
        Number(rate.toFixed(2)) + ' 帧/秒 · ' + plan.width + ' × ' + plan.height + limit;
    } catch (e) { showError(e.message); }
    controls();
  };
  const stop = () => { if (!saving) controller.abort(); };
  listen(dialog, 'cancel', event => { event.preventDefault(); stop(); });
  listen(cancel, 'click', stop);
  listen(seek, 'input', () => { pause(); movie.currentTime = +seek.value / 1000; display(); });
  listen(movie, 'timeupdate', display);
  listen(movie, 'seeked', display);
  listen(movie, 'ended', pause);
  const updatePreview = () => {
    if (!plan || movie.paused || signal.aborted) return;
    display();
    if (movie.currentTime >= (plan.startMs + plan.durationMs) / 1000) pause();
    else clock = requestAnimationFrame(updatePreview);
  };
  for (const field of [start, end, fps]) listen(field, 'input', recalculate);
  listen(start, 'change', () => { if (plan) movie.currentTime = plan.startMs / 1000; });
  for (const [key, field] of [['start', start], ['end', end]]) {
    listen(el('mark-' + key), 'click', () => { field.value = seconds(+seek.value); recalculate(); });
  }
  listen(play, 'click', async () => {
    if (!movie.paused) return pause();
    if (!plan) return;
    movie.currentTime = plan.startMs / 1000;
    play.textContent = '暂停';
    try { await movie.play(); updatePreview(); }
    catch (e) { if (!signal.aborted && e.name !== 'AbortError') { pause(); showError('无法播放视频预览'); } }
  });
  try {
    pause();
    showError('');
    el('name').textContent = file.name;
    el('time').textContent = info.textContent = start.value = end.value = '';
    fps.value = '24';
    progress.value = seek.value = 0;
    status.textContent = '正在读取本地视频…';
    controls();
    dialog.showModal();
    await mediaEvent(movie, 'loadeddata', signal, () => { movie.muted = true; movie.src = url; });
    signal.throwIfAborted();
    duration = Math.round(movie.duration * 1000);
    if (!Number.isSafeInteger(duration) || duration < 2 || !movie.videoWidth || !movie.videoHeight)
      throw new Error('未找到可用的视频画面或有效时长，请使用带视频轨道的 MP4');
    loading = false;
    start.min = end.min = start.value = '0';
    start.max = end.max = seconds(duration);
    end.value = seconds(Math.min(duration, MAX_MS));
    seek.max = duration;
    status.textContent = duration > MAX_MS ? '已选前 ' + seconds(MAX_MS) + ' 秒，可修改起止位置' : '';
    recalculate();
    display();
    const chosen = await new Promise(resolve => {
      listen(submit, 'click', () => { if (plan) resolve(plan); });
      signal.addEventListener('abort', () => resolve(null), { once: true });
    });
    if (!chosen || signal.aborted) return null;
    pause();
    extracting = true;
    controls();
    progress.max = chosen.count;
    progress.value = 0;
    const frames = await extract(movie, file, chosen, signal, index => {
      progress.value = index;
      status.textContent = '正在提取画面 ' + index + ' / ' + chosen.count;
    });
    signal.throwIfAborted();
    saving = true;
    extracting = false;
    status.textContent = '正在写入素材库…';
    progress.removeAttribute('value');
    controls();
    return await api('/api/import-video', frames);
  } catch (e) {
    if (signal.aborted) return null;
    throw e;
  } finally {
    controller.abort();
    pause();
    movie.removeAttribute('src');
    movie.load();
    URL.revokeObjectURL(url);
    dialog.close();
  }
}
