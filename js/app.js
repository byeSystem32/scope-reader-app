import { Scanner } from './scanner.js';
import { release } from './mosaic.js';
import { rowsToText } from './words.js';
import { processFiles, runCamera, listCameras } from './sources.js';
import { makeSim, wordAccuracy } from './sim.js';
import { apply, compose, ransacSimilarity } from './geom.js';
import { native, call, copyText, shareFile, resetConnections } from './native.js';
import { findScope, runScope, savedSource, streamSummary, READER_VERSION, JpegSplitter, recordScope, finishRecording, isRecording, recordingProgress, streamStats } from './scope.js';

// Development aid: ?fakescope=mjpeg pretends a borescope is plugged in.
const fake = new URLSearchParams(location.search).get('fakescope');
if (fake !== null) (await import('./fake-scope.js')).install(fake || 'mjpeg');
if (native.available) resetConnections();

const $ = (id) => document.getElementById(id);
const els = {
  stage: $('stage'), video: $('video'), status: $('status'), progress: $('progress'), bar: $('bar'),
  importBtn: $('btn-import'), liveBtn: $('btn-live'), stopBtn: $('btn-stop'), file: $('file'),
  cameraRow: $('camera-row'), camera: $('camera'), minimap: $('minimap'), stats: $('stats'),
  rotateBtn: $('btn-rotate'), demoBtn: $('btn-demo'), newBtn: $('btn-new'),
  page: $('page'), copyBtn: $('btn-copy'), hint: $('hint'),
  scopeTab: $('tab-scope'), scopeState: $('scope-state'), scopeLog: $('scope-log'),
  scopeFind: $('btn-scope-find'), scopeCopy: $('btn-scope-copy'), scopeFull: $('btn-scope-full'), scopeSource: $('btn-scope-source'),
  readReport: $('btn-read-report'), readPictures: $('btn-read-pictures'),
  scopeReload: $('btn-scope-reload'), readerVersion: $('reader-version'),
  pictureBtn: $('btn-picture'), picture: $('picture'), pictureImg: $('picture-img'), pictureNote: $('picture-note'), pictureShare: $('btn-picture-share'),
  scopeRecord: $('btn-scope-record'), scopeReshare: $('btn-scope-reshare'),
};

const scanner = new Scanner();
els.stage.insertBefore(scanner.work, els.status);

let job = null; // the running source, if any: { cancelled }
let assembled = { rows: [], words: 0, confirmed: 0, placed: [] };
let assembledAt = -1;
let renderQueued = false;
let notice = null; // a status message that overrides the reader's own (while looking for the scope)
let scopeBusy = false; // the Scope tab is running a search
let scopeReport = '';

const STATUS = {
  loading: ['Loading reader…'],
  ready: ['Ready'],
  orienting: ['Finding text…'],
  tracking: ['Reading'],
  lost: ['Lost — go back over text already scanned', true],
  blurry: ['Too blurry — hold steady', true],
  nodetail: ['Nothing to read here', true],
};

// ---------- rendering ----------

function renderPage() {
  const page = els.page;
  page.textContent = '';
  if (!assembled.rows.length) {
    const p = document.createElement('p');
    p.className = 'empty';
    p.textContent = 'Nothing scanned yet.';
    page.appendChild(p);
    return;
  }
  let para = null;
  assembled.rows.forEach((row, i) => {
    if (!para || row.breakBefore) {
      para = document.createElement('p');
      page.appendChild(para);
    } else {
      // Lines on the object are rarely the width of the screen: let the text reflow.
      para.appendChild(document.createTextNode(' '));
    }
    row.tokens.forEach((tok, k) => {
      if (k) para.appendChild(document.createTextNode(' '));
      if (tok.gap) {
        const s = document.createElement('span');
        s.className = 'gap';
        s.textContent = '…';
        para.appendChild(s);
      } else if (tok.confirmed) {
        para.appendChild(document.createTextNode(tok.text));
      } else {
        const s = document.createElement('span');
        s.className = 'tentative';
        s.textContent = tok.text;
        para.appendChild(s);
      }
    });
  });
}

function renderMinimap() {
  const c = els.minimap;
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  if (!W || !H) return;
  if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const map = scanner.map;
  if (!map.keyframes.length) return;

  const U = map.upright();
  const b = map.bounds();
  const pad = 8;
  const s = Math.min((W - 2 * pad) / Math.max(1, b.x1 - b.x0), (H - 2 * pad) / Math.max(1, b.y1 - b.y0));
  const ox = (W - s * (b.x1 - b.x0)) / 2 - s * b.x0;
  const oy = (H - s * (b.y1 - b.y0)) / 2 - s * b.y0;
  const quad = (T, w, h) => {
    ctx.beginPath();
    [[0, 0], [w, 0], [w, h], [0, h]].forEach(([x, y], i) => {
      const [gx, gy] = apply(T, x, y);
      if (i) ctx.lineTo(gx * s + ox, gy * s + oy); else ctx.moveTo(gx * s + ox, gy * s + oy);
    });
    ctx.closePath();
  };

  ctx.fillStyle = '#f1f1f1';
  for (const k of map.keyframes) { quad(compose(U, k.pose), k.w, k.h); ctx.fill(); }
  for (const w of assembled.placed) {
    ctx.fillStyle = w.confirmed ? '#111' : '#aaa';
    ctx.fillRect(w.x0 * s + ox, w.y0 * s + oy, Math.max(1, (w.x1 - w.x0) * s), Math.max(1, (w.y1 - w.y0) * s));
  }
  if (scanner.view && job) {
    ctx.strokeStyle = scanner.status === 'tracking' || scanner.status === 'orienting' ? '#111' : '#bbb';
    ctx.lineWidth = 1.5;
    quad(compose(U, scanner.view.pose), scanner.view.w, scanner.view.h);
    ctx.stroke();
  }
}

function render() {
  renderQueued = false;
  const loading = scanner.status === 'loading';
  let [label, warn] = STATUS[scanner.status] || [scanner.status];
  // Followed, but soft for a while now: say so, or the scan carries on over print no one will be able to read.
  if (scanner.softFocus && ['tracking', 'orienting', 'blurry'].includes(scanner.status)) [label, warn] = ['Blurry here — slow down, or move the scope nearer or further until the print is sharp', true];
  els.status.textContent = recordNote() || notice || (!job && !loading ? (scanner.map.keyframes.length ? 'Ready — add more to continue this scan' : 'Ready') : label);
  els.status.classList.toggle('warn', !notice && !isRecording() && !!warn && !!job);

  if (assembledAt !== scanner.words.observations) {
    assembledAt = scanner.words.observations;
    assembled = scanner.words.assemble();
    renderPage();
  }
  renderMinimap();

  const kf = scanner.map.keyframes.length;
  els.stats.textContent = kf
    ? `${assembled.words} words (${assembled.confirmed} confirmed by 2+ readings) · ${scanner.words.observations} readings · ${kf} map patches`
    : '';

  const idle = !job && !loading;
  els.importBtn.disabled = !idle;
  els.liveBtn.disabled = !idle;
  els.demoBtn.disabled = !idle;
  els.newBtn.disabled = !idle || !kf;
  els.rotateBtn.disabled = loading || !kf;
  els.stopBtn.hidden = !job;
  els.scopeFind.textContent = scopeBusy ? 'Stop' : 'Find the scope';
  els.scopeFind.disabled = !!job && !scopeBusy;
  els.scopeFull.disabled = !!job;
  els.scopeCopy.disabled = !scopeReport;
  els.stage.classList.toggle('busy', !!job || kf > 0);
}

function queueRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(render);
}
scanner.onChange = queueRender;

// ---------- running sources ----------

async function run(live, fn, video = live) {
  if (job) return;
  const token = { cancelled: false };
  job = token;
  els.stage.classList.toggle('live', video);
  els.progress.hidden = live;
  els.bar.style.width = '0%';
  queueRender();
  try {
    await fn(token);
  } catch (err) {
    console.error(err);
    alert(err.message || String(err));
  } finally {
    job = null;
    notice = null;
    finishRecording(); // a recording cannot outlast the pictures
    els.stage.classList.remove('live');
    els.progress.hidden = true;
    await scanner.save();
    queueRender();
  }
}

const feed = (src, w, h, opts) => scanner.feed(src, w, h, opts);
const setProgress = (p) => { els.bar.style.width = `${Math.round(p * 100)}%`; };

els.importBtn.addEventListener('click', () => els.file.click());
els.file.addEventListener('change', () => {
  const files = Array.from(els.file.files || []);
  els.file.value = '';
  if (files.length) run(false, (token) => processFiles(files, els.video, feed, token, setProgress));
});

async function refreshCameras() {
  const cams = await listCameras();
  const current = els.camera.value;
  els.camera.textContent = '';
  cams.forEach((cam, i) => {
    const o = document.createElement('option');
    o.value = cam.deviceId;
    o.textContent = cam.label || `Camera ${i + 1}`;
    els.camera.appendChild(o);
  });
  if (cams.some((cam) => cam.deviceId === current)) els.camera.value = current;
  els.cameraRow.hidden = cams.length < 2 || !cams[0].label;
}

function startLive(deviceId) {
  return run(true, async (token) => {
    const task = runCamera(deviceId, els.video, feed, token);
    // Camera names only become visible once permission is granted.
    setTimeout(() => refreshCameras().catch(() => {}), 1500);
    await task;
  });
}
els.liveBtn.addEventListener('click', () => {
  if (native.available) startScope();
  else startLive(els.cameraRow.hidden ? null : els.camera.value);
});
els.camera.addEventListener('change', async () => {
  if (!job) return;
  job.cancelled = true;
  while (job) await new Promise((r) => setTimeout(r, 50));
  startLive(els.camera.value);
});
navigator.mediaDevices?.addEventListener?.('devicechange', () => refreshCameras().catch(() => {}));

els.stopBtn.addEventListener('click', () => { if (job) job.cancelled = true; });

// Yield to the browser between frames (a message task is not throttled the way timers are).
const breathe = () => new Promise((resolve) => {
  const ch = new MessageChannel();
  ch.port1.onmessage = () => resolve();
  ch.port2.postMessage(0);
});

async function runSim(options) {
  const sim = makeSim(options);
  sim.log = [];
  let i = 0;
  await run(false, async (token) => {
    for (const frame of sim.frames()) {
      if (token.cancelled) break;
      await feed(frame, sim.width, sim.height, { live: false });
      const loc = scanner.lastLoc;
      sim.log.push({
        truth: sim.truth,
        est: loc ? apply(loc.pose, scanner.view.w / 2, scanner.view.h / 2) : null,
        status: scanner.status, created: !!(loc && loc.created), diag: loc && loc.diag,
        rejected: !loc && scanner.status === 'lost' ? scanner.map.lastTried : null,
      });
      setProgress(++i / sim.total);
      await breathe(); // let the screen repaint
    }
  });
  return sim;
}

els.demoBtn.addEventListener('click', async () => {
  if (scanner.map.keyframes.length && !confirm('The demo replaces the current scan. Continue?')) return;
  await scanner.newScan();
  runSim();
});

els.newBtn.addEventListener('click', async () => {
  if (!confirm('Erase this scan and start a new one?')) return;
  await scanner.newScan();
});

els.rotateBtn.addEventListener('click', () => {
  if (scanner.words.observations && !confirm('Rotating re-reads the text from scratch. Words read so far are cleared; the map is kept. Continue?')) return;
  scanner.rotateText();
});

els.copyBtn.addEventListener('click', async () => {
  try {
    await copyText(rowsToText(assembled.rows, { reflow: true }));
    els.copyBtn.textContent = 'Copied';
  } catch {
    els.copyBtn.textContent = 'Copy failed';
  }
  setTimeout(() => { els.copyBtn.textContent = 'Copy'; }, 1500);
});

// The stitched picture of the page, as an alternative to the typed text.
let pictureUrl = '';
let pictureFile = null;
async function showPicture(show) {
  els.picture.hidden = !show;
  els.page.hidden = show;
  els.copyBtn.hidden = show;
  els.pictureBtn.textContent = show ? 'Show text' : 'Page picture';
  els.pictureShare.hidden = true;
  if (!show) return;
  els.pictureNote.textContent = 'Stitching the page…';
  try {
    // A phone can run short of memory for a big picture: if the full size fails, a smaller one usually works.
    let made = null;
    let blob = null;
    let smaller = '';
    for (const size of [{}, { maxSide: 2400, maxArea: 3e6 }]) {
      try {
        made = await scanner.pagePicture(size);
        if (!made) break;
        blob = await new Promise((r) => made.canvas.toBlob(r, 'image/jpeg', 0.9));
        if (!blob) throw new Error(`the phone could not save a picture of ${made.canvas.width} x ${made.canvas.height}`);
        break;
      } catch (err) {
        if (made) release(made.canvas);
        blob = null;
        if (size.maxSide) throw err;
        scanner.pictureError = scanner.pictureError || `saving it: ${err.message || err}`;
        smaller = ' Made smaller than usual because the full size failed.';
      }
    }
    if (!made) {
      els.pictureImg.removeAttribute('src');
      els.pictureNote.textContent = 'Nothing scanned yet.';
      return;
    }
    const drawn = { views: made.views, parts: made.parts, failed: made.failed, width: made.canvas.width, height: made.canvas.height };
    release(made.canvas);
    if (pictureUrl) URL.revokeObjectURL(pictureUrl);
    pictureUrl = URL.createObjectURL(blob);
    els.pictureImg.src = pictureUrl;
    pictureFile = new File([blob], 'scanned-page.jpg', { type: 'image/jpeg' });
    els.pictureShare.hidden = !(native.available || (navigator.canShare && navigator.canShare({ files: [pictureFile] })));
    els.pictureNote.textContent = `Stitched from ${drawn.views} views of the page (${drawn.width} x ${drawn.height})${drawn.parts > 1 ? `, in ${drawn.parts} separate parts that could not be joined` : ''}${drawn.failed ? `; ${drawn.failed} view(s) could not be drawn` : ''}. Grey areas were never seen.${smaller} Touch and hold the picture to copy or share it.`;
  } catch (err) {
    els.pictureNote.textContent = `The page picture could not be made (${err.message || err}). Tap Copy reading report in the Scope tab and send it.`;
  }
}
els.pictureBtn.addEventListener('click', () => showPicture(els.picture.hidden));
els.pictureShare.addEventListener('click', () => {
  if (pictureFile) pictureFile.arrayBuffer().then((b) => shareFile(pictureFile.name, new Uint8Array(b), 'image/jpeg')).catch((err) => { if (err && err.name !== 'AbortError') alert(err.message || String(err)); });
});

// ---------- the borescope (iPhone app only) ----------

const SCOPE_RESULT = {
  ok: 'Scope found. Go to the Scan tab and tap Live scope.',
  nolink: 'No scope detected. Plug it into the iPhone and try again.',
  denied: 'iOS is blocking the connection. In Settings, open Privacy & Security, then Local Network, and turn on Scope Reader.',
  silent: 'The scope is connected but did not answer. If iOS has just asked about your local network, tap Find the scope again. Otherwise tap Copy report and send the report.',
  stalled: 'The scope stopped sending pictures. Unplug it, plug it back in and tap Live scope again: the scan carries on from where it was. If it keeps happening, tap Copy report and send the report.',
  unknown: 'The scope answered, but not in a way this version understands yet. Tap Copy report and send the report so this scope can be supported.',
};

function scopeLine(line) {
  els.scopeLog.textContent += line + '\n';
}

/** Search for the scope, filling in the Scope tab as it goes. */
async function searchScope(token, full = false) {
  els.scopeLog.textContent = '';
  scopeReport = '';
  const progress = (text) => { notice = text; els.scopeState.textContent = text; queueRender(); };
  progress('Looking for the scope…');
  let found;
  try {
    found = await findScope({ log: scopeLine, progress, full, token });
  } catch (err) {
    scopeLine(`Stopped: ${err.message || err}`);
    found = { source: null, reason: 'unknown', report: els.scopeLog.textContent };
  }
  notice = null;
  scopeReport = found.report;
  // A scope that was sending pictures a moment ago and is now silent has stalled; it is not an unknown kind of scope.
  if (found.reason === 'unknown' && streamStats.quiet.length) found.reason = 'stalled';
  els.scopeState.textContent = token.cancelled ? 'Stopped.' : SCOPE_RESULT[found.reason] || SCOPE_RESULT.unknown;
  queueRender();
  return found;
}

function startScope() {
  return run(true, async (token) => {
    scanner.resetDiagnostics();
    let source = savedSource();
    for (let attempt = 0; attempt < 2 && !token.cancelled; attempt++) {
      if (!source) {
        const found = await searchScope(token);
        if (token.cancelled) return;
        if (!found.source) throw new Error(`${SCOPE_RESULT[found.reason] || SCOPE_RESULT.unknown}\n\nThe Scope tab has the details.`);
        source = found.source;
      }
      try {
        await runScope(source, feed, token);
        return;
      } catch (err) {
        // The remembered address no longer works: look for the scope afresh, once.
        if (attempt) throw err;
        source = null;
      }
    }
  }, false);
}

// Record the scope's pictures as they arrive, to replay and study elsewhere.
const recordNote = () => {
  if (!isRecording()) return '';
  const p = recordingProgress();
  return p.frames ? `Recording: ${Math.max(0, 10 - Math.floor(p.seconds))} s left. Sweep across the text as usual.` : 'Recording starts with the first picture from the scope…';
};
let clip = null;
async function shareClip() {
  try {
    await shareFile(clip.name, clip.bytes, 'video/x-motion-jpeg');
  } catch (err) {
    if (err && err.name !== 'AbortError') alert(err.message || String(err));
  }
}
els.scopeRecord.addEventListener('click', async () => {
  if (isRecording()) return;
  if (job && scopeBusy) { alert('Wait for the search to finish, then try again.'); return; }
  const recorded = recordScope(10);
  const ticker = setInterval(queueRender, 500);
  els.scopeRecord.disabled = true;
  if (!job) startScope();
  document.querySelector('.tabs button[data-view="scan"]').click();
  const made = await recorded;
  clearInterval(ticker);
  els.scopeRecord.disabled = false;
  queueRender();
  if (!made.frames) { alert('No pictures arrived from the scope, so nothing was recorded.'); return; }
  clip = { name: `scope-clip-${made.frames}-pictures-${Math.max(1, Math.round(made.seconds))}s.mjpeg`, bytes: made.bytes };
  els.scopeReshare.hidden = false;
  els.scopeReshare.textContent = `Share recording again (${(made.bytes.length / 1e6).toFixed(1)} MB)`;
  await shareClip();
});
els.scopeReshare.addEventListener('click', () => { if (clip) shareClip(); });

function runScopeSearch(full) {
  scopeBusy = true;
  return run(true, (token) => searchScope(token, full), false).finally(() => { scopeBusy = false; queueRender(); });
}

els.scopeFind.addEventListener('click', () => {
  if (scopeBusy) { if (job) job.cancelled = true; } else runScopeSearch(false);
});
els.scopeFull.addEventListener('click', () => runScopeSearch(true));
els.scopeCopy.addEventListener('click', async () => {
  try {
    await copyText(scopeReport);
    els.scopeCopy.textContent = 'Copied';
  } catch {
    els.scopeCopy.textContent = 'Copy failed';
  }
  setTimeout(() => { els.scopeCopy.textContent = 'Copy report'; }, 1500);
});

function copyReadingReport(button, pictures) {
  button.addEventListener('click', async () => {
    const label = button.textContent;
    try {
      const text = `Reading report (reader ${READER_VERSION})\n${streamSummary()}\n${scanner.readingReport({ pictures })}`;
      await copyText(text);
      button.textContent = `Copied (${Math.ceil(text.length / 1000)}k characters)`;
    } catch (err) {
      button.textContent = 'Copy failed';
    }
    setTimeout(() => { button.textContent = label; }, 2500);
  });
}
copyReadingReport(els.readReport, false);
copyReadingReport(els.readPictures, true);

// The reader's files ship inside the iPhone app. Switching to the online copy
// picks up reader updates without reinstalling the app.
const ONLINE_COPY = 'https://byesystem32.github.io/scope-reader-app/index.html';
let usingOnlineCopy = false;
els.scopeSource.addEventListener('click', async () => {
  const goOnline = !usingOnlineCopy;
  if (!confirm(goOnline ? 'Load the latest version from the internet? This needs a connection each time the app starts; without one the built-in version is used.' : 'Go back to the version built into the app?')) return;
  try {
    await call('setSource', { url: goOnline ? ONLINE_COPY : '' });
  } catch (err) {
    alert(err.message || String(err));
  }
});

if (native.available) {
  els.scopeTab.hidden = false;
  els.liveBtn.textContent = 'Live scope';
  els.hint.textContent = 'Plug the borescope into the iPhone and tap Live scope. Sweep slowly, and go over the text more than once.';
  // Say which reader is running, so it is plain whether an update has arrived.
  const online = location.protocol === 'https:';
  const describe = (app, wanted) => {
    const where = online ? 'the latest online version' : wanted ? 'built into the app (the online version could not be reached)' : 'built into the app';
    els.readerVersion.textContent = `Reader ${READER_VERSION}, ${where}.${app ? ` App ${app.version} (build ${app.build}).` : ''}`;
  };
  describe(null, false);
  Promise.all([call('getSource').catch(() => null), call('info').catch(() => null)]).then(([r, app]) => {
    usingOnlineCopy = !!(r && r.url);
    els.scopeSource.textContent = usingOnlineCopy ? 'Use built-in version' : 'Use latest online version';
    describe(app, usingOnlineCopy);
  });
}

// Fetch the reader again. The online copy is otherwise only looked up when the
// app starts, and the phone may keep serving saved files for a while.
els.scopeReload.addEventListener('click', async () => {
  els.scopeReload.disabled = true;
  els.scopeReload.textContent = 'Checking…';
  try {
    if (location.protocol === 'https:') {
      const files = new Set([location.href.split(/[?#]/)[0]]);
      for (const e of performance.getEntriesByType('resource')) {
        // The big libraries in vendor/ do not change between reader versions.
        if (e.name.startsWith(`${location.origin}/`) && !e.name.includes('/vendor/')) files.add(e.name.split('#')[0]);
      }
      await Promise.all([...files].map((url) => fetch(url, { cache: 'reload' }).catch(() => null)));
      if (window.caches) await Promise.all((await caches.keys()).map((key) => caches.delete(key)));
    }
  } catch (err) {
    console.warn(err);
  }
  location.reload();
});

// ---------- tabs ----------

document.querySelectorAll('.tabs button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${btn.dataset.view}`));
    queueRender();
  });
});

// ---------- lifecycle ----------

setInterval(() => scanner.save(), 4000);
document.addEventListener('visibilitychange', () => { if (document.hidden) scanner.save(); });
window.addEventListener('resize', queueRender);

const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
if ('serviceWorker' in navigator && !local) {
  navigator.serviceWorker.register('sw.js').catch((err) => console.warn('Offline support unavailable', err));
}

renderPage();
scanner.init().then(
  () => { refreshCameras().catch(() => {}); queueRender(); },
  (err) => { console.error(err); els.status.textContent = 'Could not load the reader: ' + (err.message || err); },
);

// Test hook: sweep the simulated scope over known text and score the result.
window.scopeTest = async (options = {}) => {
  if (!options.keep) await scanner.newScan();
  scanner.skipOcr = !!options.skipOcr;
  const t0 = performance.now();
  const sim = await runSim(options);
  scanner.skipOcr = false;

  // Compare where each frame was placed with where the simulator really put it.
  const located = sim.log.filter((r) => r.est);
  const src = new Float32Array(located.flatMap((r) => r.est));
  const dst = new Float32Array(located.flatMap((r) => r.truth));
  const fit = ransacSimilarity(src, dst, located.length, { thresh: 40, minScale: 0.05, maxScale: 20 });
  const misplaced = [];
  if (fit) {
    located.forEach((r, n) => {
      const [x, y] = apply(fit.T, r.est[0], r.est[1]);
      r.error = Math.hypot(x - r.truth[0], y - r.truth[1]);
      if (r.error > 40) misplaced.push({ frame: sim.log.indexOf(r), error: Math.round(r.error), created: r.created, ...r.diag });
    });
  }
  const errors = located.map((r) => r.error).filter((e) => e !== undefined).sort((a, b) => a - b);
  const round = (d) => d && d.support !== undefined && { count: d.count, matches: d.matches, overlap: d.overlap, support: +d.support.toFixed(2), sdMin: +d.sdMin.toFixed(3), sdMax: +d.sdMax.toFixed(3) };
  const good = located.filter((r) => r.diag && r.error <= 40).map((r) => r.diag);
  const pct = (arr, p) => arr.slice().sort((a, b) => a - b)[Math.floor(p * (arr.length - 1))];
  const localization = {
    frames: sim.log.length, located: located.length, misplaced: misplaced.length,
    // How far frames were placed from where they really were, in page pixels (a letter is about 30 wide).
    error: errors.length ? { median: Math.round(errors[errors.length >> 1]), p90: Math.round(errors[Math.floor(errors.length * 0.9)]), max: Math.round(errors[errors.length - 1]) } : null,
    statuses: sim.log.reduce((acc, r) => { acc[r.status] = (acc[r.status] || 0) + 1; return acc; }, {}),
    misplacedDetail: misplaced.slice(0, 12).map((m) => ({ frame: m.frame, error: m.error, created: m.created, ...round(m) })),
    goodP5: good.length ? { count: pct(good.map((d) => d.count), 0.05), support: +pct(good.map((d) => d.support), 0.05).toFixed(2), sdMin: +pct(good.map((d) => d.sdMin), 0.05).toFixed(3), sdMax: +pct(good.map((d) => d.sdMax), 0.05).toFixed(3) } : null,
    rejectedMax: (() => {
      const rej = sim.log.map((r) => r.rejected).filter(Boolean);
      return rej.length ? { n: rej.length, count: Math.max(...rej.map((d) => d.count)), support: +Math.max(...rej.map((d) => d.support)).toFixed(2), top: rej.sort((a, b) => b.support - a.support).slice(0, 3).map(round) } : null;
    })(),
    goodMin: good.length ? { count: pct(good.map((d) => d.count), 0), support: +pct(good.map((d) => d.support), 0).toFixed(2), sdMin: +pct(good.map((d) => d.sdMin), 0).toFixed(3), sdMax: +pct(good.map((d) => d.sdMax), 0).toFixed(3) } : null,
  };
  const result = scanner.words.assemble();
  const text = rowsToText(result.rows);
  return {
    accuracy: +wordAccuracy(sim.lines.join(' '), text).toFixed(3),
    text,
    words: result.words,
    confirmed: result.confirmed,
    readings: scanner.words.observations,
    keyframes: scanner.map.keyframes.length,
    islands: scanner.map.islands,
    phiDeg: +((scanner.map.phi * 180) / Math.PI).toFixed(1),
    seconds: +((performance.now() - t0) / 1000).toFixed(1),
    localization,
  };
};
window.scanner = scanner;

/**
 * Development aid: run a recording made with "Record 10 seconds" through the
 * reader. `from` is a URL (for example 'clips/scope-clip.mjpeg') or a File.
 *   every - use every n-th picture;  read - false skips text recognition
 */
window.replayClip = async (from, { every = 1, read = true, fresh = true, onFrame = null } = {}) => {
  const data = new Uint8Array(await (typeof from === 'string' ? (await fetch(from)).arrayBuffer() : from.arrayBuffer()));
  const frames = [];
  const splitter = new JpegSplitter(64 << 20);
  for (let i = 0; i < data.length; i += 1 << 16) for (const f of splitter.push(data.subarray(i, i + (1 << 16)))) frames.push(f.slice());
  if (fresh) await scanner.newScan();
  scanner.resetDiagnostics();
  scanner.skipOcr = !read;
  const status = {};
  let size = '';
  for (let i = 0; i < frames.length; i += every) {
    const bmp = await createImageBitmap(new Blob([frames[i]], { type: 'image/jpeg' }));
    size = `${bmp.width}x${bmp.height}`;
    await scanner.feed(bmp, bmp.width, bmp.height, {});
    status[scanner.status] = (status[scanner.status] || 0) + 1;
    if (onFrame) await onFrame(i, bmp);
    bmp.close();
    queueRender();
  }
  scanner.skipOcr = false;
  return { pictures: frames.length, size, status, patches: scanner.map.keyframes.length, detached: scanner.map.patches() - 1, lens: scanner.lensK, views: scanner.page.size, parts: scanner.page.parts, placed: scanner.page.stats };
};
