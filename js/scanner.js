// The pipeline: frame -> locate on the map -> upright crop -> OCR -> votes.

import { loadVision, extract, prepareForReading, straighten, describe, trouble, visionMemory } from './vision.js';
import { LensLearner, lensGeometry, savedLens, saveLens } from './lens.js';
import { estimateTextAngle } from './orient.js';
import { SpatialMap } from './mapper.js';
import { WordMap } from './words.js';
import { initOCR, recognize } from './ocr.js';
import { apply, compose, invert, rotation, scaling, scaleOf, angleOf } from './geom.js';
import { loadSession, saveSession, clearSession, savePicture, loadPictures } from './store.js';
import { PagePicture, release } from './mosaic.js';

const WORK_MAX = 640; // frames are located at this size (long side, px)
const OCR_MAX = 1400; // frames are read at up to this size
const MIN_CONF = 60; // ignore OCR words below this confidence
const MIN_FRAGMENT_CONF = 40; // cut-off words read less confidently; their votes are checked against each other instead
const BLUR_GATE = 0.35; // a frame this much softer than the recent sharpest is skipped
const HAS_ALNUM = /[A-Za-z0-9]/;

const keep = (list, item, max) => { list.push(item); if (list.length > max) list.shift(); };
const median = (list) => (list.length ? list.slice().sort((a, b) => a - b)[list.length >> 1] : 0);
const range = (list, digits = 0) => (list.length ? `${Math.min(...list).toFixed(digits)} / ${median(list).toFixed(digits)} / ${Math.max(...list).toFixed(digits)}` : 'none');

/** Measurements kept while scanning, for the reading report. */
function newDiagnostics() {
  return {
    frames: 0, sizes: {}, status: {}, sharp: [], landmarks: [], inliers: [], support: [], feedMs: [],
    reads: [], orient: [], ocrMs: [], best: null, bestSharp: 0, bestAt: 0,
  };
}

function makeCanvas(w = 1, h = 1) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

export class Scanner {
  constructor() {
    this.map = new SpatialMap();
    this.words = new WordMap();
    this.work = makeCanvas();
    this.workCtx = this.work.getContext('2d', { willReadFrequently: true });
    this.snap = makeCanvas();
    this.ocrCanvas = makeCanvas();
    this.pixel = makeCanvas();
    this.pixelCtx = this.pixel.getContext('2d', { willReadFrequently: true });
    this.status = 'loading';
    this.onChange = () => {};
    this.epoch = 0;
    this.ocrBusy = false;
    this.ocrZoom = 1;
    this.sharpRef = 0;
    this.view = null; // where the current frame sits on the map
    this.lastRead = null;
    this.frames = 0;
    this.reads = 0;
    this.dirty = false;
    this.debug = [];
    this.diag = newDiagnostics();
    this.lensK = savedLens(); // how bowed the lens is (see lens.js); 0 = not at all
    this.lensNext = null; // a better value, waiting for the next new scan
    this.lensLearner = new LensLearner();
    this.learnLens = true;
    this.page = new PagePicture(); // the stitched picture of the page (see mosaic.js)
    this.page.onStore = (view, slot) => {
      const epoch = this.epoch;
      // Not while a new scan is clearing the store: the picture would outlive its scan.
      Promise.resolve(this.clearing).then(() => (epoch === this.epoch ? savePicture(view, slot) : null)).catch((err) => console.warn('Could not save a page picture', err));
    };
  }

  resetDiagnostics() {
    this.diag = newDiagnostics();
  }

  async init() {
    await Promise.all([loadVision(), initOCR()]);
    try {
      const saved = await loadSession();
      if (saved) {
        this.map.restore(saved.map);
        this.words.restore(saved.words);
        // The saved map was drawn with the lens straightened this much; keep to it.
        if (Number.isFinite(saved.lens)) this.lensK = saved.lens;
        this.page.restore(await loadPictures());
      }
    } catch (err) {
      console.warn('Could not restore the saved scan', err);
    }
    this._set('ready');
  }

  _set(status) {
    this.status = status;
    this.onChange();
  }

  async save() {
    if (!this.dirty) return;
    this.dirty = false;
    try {
      await saveSession({ map: this.map.serialize(), words: this.words.serialize(), lens: this.lensK });
    } catch (err) {
      console.warn('Could not save the scan', err);
    }
  }

  async newScan() {
    this._restart();
    this.clearing = clearSession();
    await this.clearing;
    this._set('ready');
  }

  _restart() {
    this.epoch++;
    this.map.reset();
    this.words.reset();
    this.view = null;
    this.lastRead = null;
    this.sharpRef = 0;
    this.sharpBest = 0;
    this.softRun = 0;
    this.softFocus = false;
    this.ocrZoom = 1;
    this.reads = 0;
    this.page.reset();
    if (this.lensNext !== null) {
      this.lensK = this.lensNext;
      this.lensNext = null;
    }
  }

  /**
   * Learn how bowed the lens is from the way landmarks move between frames.
   * A clearly better value is used at once while the scan is young (the map
   * drawn so far is restarted: it was drawn through the wrong lens), and
   * otherwise from the next new scan.
   */
  _learnLens(feat, w, h) {
    const learner = this.lensLearner;
    if (!this.learnLens || !learner.offer(feat, w, h, this.lensK)) return false;
    if (learner.pairs < 6 || learner.pairs % 3) return false;
    const current = this.lensNext !== null ? this.lensNext : this.lensK;
    const est = learner.estimate(current);
    if (!est || Math.abs(est.k - current) < 0.03 || est.margin < 1.12) return false;
    saveLens(est.k);
    this.lensNext = est.k;
    if (this.reads >= 25) return false;
    this._restart();
    this.clearing = clearSession().catch(() => {});
    this.dirty = true;
    return true;
  }

  /**
   * One picture of everything scanned: { canvas, views, parts }, or null if
   * there is nothing yet. The page is turned so its lines of text run level
   * and, as far as the text recogniser can tell, the right way up.
   */
  /**
   * The stitched page, each part turned level and the right way up.
   * Returns { canvas, views, parts, ... } or null when nothing is scanned.
   * What went wrong, if anything, is kept in `pictureError` for the report.
   */
  async pagePicture(options = {}) {
    this.pictureError = '';
    let stage = 'laying out the views';
    try {
      if (options.level === false) return await this.page.render(options);
      // A small draft is enough to see which way the lines run.
      const draft = await this.page.render({ ...options, maxSide: 1000, maxArea: 1e6, main: true });
      if (!draft) return null;
      const turns = new Map();
      for (const a of draft.areas) {
        if (a.w < 60 || a.h < 60) continue;
        try {
          const k = Math.min(1, 420 / Math.max(a.w, a.h));
          const c = makeCanvas(Math.max(1, Math.round(a.w * k)), Math.max(1, Math.round(a.h * k)));
          const ctx = c.getContext('2d', { willReadFrequently: true });
          ctx.drawImage(draft.canvas, a.x, a.y, a.w, a.h, 0, 0, c.width, c.height);
          const est = estimateTextAngle(ctx.getImageData(0, 0, c.width, c.height));
          release(c);
          if (est && est.confidence >= 1.1) turns.set(a.part, -est.angle);
        } catch (err) {
          this.pictureError = `finding the text direction: ${describe(err)}`; // the page is still worth having unlevelled
        }
      }
      release(draft.canvas);
      stage = 'drawing the page';
      const made = await this.page.render({ ...options, turns });
      if (!made || !turns.size) return made;
      // Level, but possibly upside down: whichever way reads better wins, part by part.
      try {
        const piece = (a, max, flip) => {
          const k = Math.min(1, max / Math.max(a.w, a.h));
          const c = makeCanvas(Math.max(1, Math.round(a.w * k)), Math.max(1, Math.round(a.h * k)));
          const ctx = c.getContext('2d', { willReadFrequently: true });
          if (flip) { ctx.translate(c.width, c.height); ctx.rotate(Math.PI); }
          ctx.drawImage(made.canvas, a.x, a.y, a.w, a.h, 0, 0, c.width, c.height);
          return c;
        };
        const score = async (a, flip) => {
          const c = piece(a, 1400, flip);
          let total = 0;
          try {
            for (const w of await recognize(c)) {
              const letters = w.text.replace(/[^A-Za-z0-9]/g, '').length;
              if (letters >= 2 && w.conf >= 65) total += (w.conf / 100) * Math.min(letters, 8);
            }
          } finally {
            release(c);
          }
          return total;
        };
        const biggest = made.areas.filter((a) => turns.has(a.part) && a.w >= 60 && a.h >= 60).sort((p, q) => q.w * q.h - p.w * p.h).slice(0, 4);
        for (const a of biggest) {
          const up = await score(a, false);
          const down = await score(a, true);
          if (down > 1.3 * up + 1) {
            const turned = piece(a, Infinity, true);
            made.canvas.getContext('2d').drawImage(turned, a.x, a.y);
            release(turned);
          }
        }
      } catch (err) {
        console.warn('Could not check which way up the page is', err);
      }
      return made;
    } catch (err) {
      this.pictureError = `${stage}: ${describe(err)}`;
      throw new Error(this.pictureError);
    }
  }

  /** Manual override: turn the text a quarter turn and re-read from here on. */
  rotateText() {
    this.epoch++;
    this.map.phi += Math.PI / 2;
    this.map.orientLocked = true;
    this.words.reset();
    this.lastRead = null;
    this.dirty = true;
    this._set(this.status);
  }

  /**
   * Feed one frame. `source` is anything drawable (video, image, canvas).
   *   live  - frames keep coming whether or not we keep up; never block on OCR
   *   still - a standalone photo: always read it when located, and if it shares nothing with the map start a new patch
   */
  async feed(source, w, h, options) {
    const t0 = performance.now();
    this.lastFeat = null;
    await this._feed(source, w, h, options);
    this._note(w, h, performance.now() - t0);
  }

  /** Record what happened to this frame, for the reading report. */
  _note(w, h, ms) {
    const d = this.diag;
    const feat = this.lastFeat;
    if (!feat) return;
    d.frames++;
    d.sizes[`${w}x${h}`] = (d.sizes[`${w}x${h}`] || 0) + 1;
    d.status[this.status] = (d.status[this.status] || 0) + 1;
    keep(d.sharp, feat.sharp, 400);
    keep(d.landmarks, feat.n, 400);
    keep(d.feedMs, ms, 400);
    const loc = this.lastLoc;
    if (loc && loc.diag && loc.diag.support !== undefined) {
      keep(d.inliers, loc.diag.count, 400);
      keep(d.support, loc.diag.support, 400);
    }
    // Keep a copy of the sharpest recent frame, as the scope sent it.
    const now = performance.now();
    if (feat.sharp > d.bestSharp || now - d.bestAt > 6000) {
      d.bestSharp = feat.sharp;
      d.bestAt = now;
      if (!d.best) d.best = makeCanvas();
      d.best.width = this.work.width;
      d.best.height = this.work.height;
      d.best.getContext('2d').drawImage(this.work, 0, 0);
      d.bestStatus = this.status;
    }
  }

  async _feed(source, w, h, { live = false, still = false } = {}) {
    if (this.status === 'loading' || !w || !h) return;
    this.frames++;
    this.lastLoc = null;
    const ws = Math.min(1, WORK_MAX / Math.max(w, h));
    const ww = Math.round(w * ws);
    const wh = Math.round(h * ws);
    if (this.work.width !== ww || this.work.height !== wh) {
      this.work.width = ww;
      this.work.height = wh;
    }
    this.workCtx.drawImage(source, 0, 0, ww, wh);
    const img = straighten(this.workCtx.getImageData(0, 0, ww, wh), this.lensK, lensGeometry);
    const feat = extract(img);
    this.lastFeat = { sharp: feat.sharp, n: feat.n };

    this.sharpRef = Math.max(feat.sharp, this.sharpRef * 0.985);
    // Against the best this scan has shown (forgotten only slowly): a long stretch well below it means the
    // scope is nearer or further than it can focus, which no amount of holding still will cure.
    this.sharpBest = Math.max(feat.sharp, (this.sharpBest || 0) * 0.999);
    this.softRun = feat.n >= 30 && feat.sharp < 0.45 * this.sharpBest ? (this.softRun || 0) + 1 : 0;
    this.softFocus = this.softRun >= 8;
    // Skip frames much softer than the scan's recent best: they cannot be read
    // or located reliably, and a sharper view of the same spot will come along.
    const usable = feat.sharp >= BLUR_GATE * this.sharpRef && feat.n >= 30;
    if (usable && this._learnLens(feat, ww, wh)) return this._set('ready'); // start again with the lens straightened

    // The stitched page picture follows the scan on its own (see mosaic.js).
    // It is shown every frame, soft ones included: it needs them to keep
    // track of where the scope is going.
    const storing = this.page.offer(source, w, h, { feat, ww, wh, lensK: this.lensK });
    if (storing && !live) await storing;
    if (feat.sharp < BLUR_GATE * this.sharpRef) return this._set('blurry');
    if (feat.n < 30) return this._set('nodetail');

    const loc = this.map.localize(feat, ww, wh, {
      budget: live ? 6 : 150,
      islandAfter: still ? 1 : live ? 25 : 8,
      mergeBudget: live ? 2 : 10,
      still,
    });
    this.lastLoc = loc;
    if (!loc) return this._set('lost');
    if (loc.created) this.dirty = true;
    if (loc.merge) {
      // Two patches joined: carry the words read on the absorbed one across.
      const R = this.map.upright();
      this.words.rebase(loc.merge.from, loc.merge.to, compose(R, compose(loc.merge.X, invert(R))));
      this.lastRead = null;
      this.dirty = true;
    }
    this.view = { pose: loc.pose, w: ww, h: wh };
    this._set(this.map.orientLocked ? 'tracking' : 'orienting');

    if (this.ocrBusy || this.skipOcr || loc.tentative) return;
    const U = compose(this.map.upright(), loc.pose);
    const center = apply(U, ww / 2, wh / 2);
    if (!still && this.lastRead && this.map.orientLocked) {
      // Skip frames that show what we just read; a nudge of the scope is enough for a fresh vote.
      const moved = Math.hypot(center[0] - this.lastRead[0], center[1] - this.lastRead[1]);
      if (moved < 0.03 * Math.min(ww, wh) * scaleOf(U)) return;
    }

    // Snapshot now: a live source will have moved on by the time OCR finishes.
    const ss = Math.min(1, OCR_MAX / Math.max(w, h));
    const sw = Math.round(w * ss);
    const sh = Math.round(h * ss);
    this.snap.width = sw;
    this.snap.height = sh;
    this.snap.getContext('2d').drawImage(source, 0, 0, sw, sh);
    this.pixelCtx.drawImage(this.snap, 0, 0, 1, 1);
    const p = this.pixelCtx.getImageData(0, 0, 1, 1).data;
    // Even out the lighting on the picture as the scope gave it, before it is
    // turned upright: next to the blank corners added by turning, the dark rim
    // of the view would otherwise be left as a black band across the letters.
    straighten(this.snap, this.lensK, lensGeometry);
    const evened = prepareForReading(this.snap);
    const job = this._read({
      sw, sh, workPerSnap: ws / ss, pose: loc.pose, island: loc.islandId, merges: this.map.merges, img, center,
      fill: evened ? '#fff' : `rgb(${p[0]},${p[1]},${p[2]})`, epoch: this.epoch,
    });
    if (live) job.catch((err) => console.error(err));
    else await job;
  }

  /** Draw the snapshot rotated upright; returns the snap->canvas transform. */
  _drawUpright(f, theta, k) {
    const lin = [k * Math.cos(theta), k * Math.sin(theta), 0, 0];
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of [[0, 0], [f.sw, 0], [f.sw, f.sh], [0, f.sh]]) {
      const [px, py] = apply(lin, x, y);
      x0 = Math.min(x0, px); x1 = Math.max(x1, px);
      y0 = Math.min(y0, py); y1 = Math.max(y1, py);
    }
    const T = [lin[0], lin[1], -x0, -y0];
    const c = this.ocrCanvas;
    c.width = Math.ceil(x1 - x0);
    c.height = Math.ceil(y1 - y0);
    const ctx = c.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = f.fill;
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.imageSmoothingQuality = 'high';
    ctx.setTransform(T[0], T[1], -T[1], T[0], T[2], T[3]);
    ctx.drawImage(this.snap, 0, 0);
    return T;
  }

  /** OCR the snapshot as seen with the map rotated by `phi`. */
  async _ocrAt(f, phi, maxSide) {
    const U = compose(rotation(phi), f.pose); // work px -> upright coords
    let k = Math.min(1, maxSide / Math.max(f.sw, f.sh)) * this.ocrZoom;
    k = Math.min(k, 2400 / Math.max(f.sw, f.sh));
    const T = this._drawUpright(f, angleOf(U), k);
    const fromCanvas = invert(T); // canvas px -> snap px
    const M = compose(U, compose(scaling(f.workPerSnap), fromCanvas)); // canvas px -> upright
    const started = performance.now();
    const raw = await recognize(this.ocrCanvas);
    keep(this.diag.ocrMs, performance.now() - started, 60);
    const side = Math.min(f.sw, f.sh);
    const boxInside = (x0, y0, x1, y1, margin) => {
      for (const [x, y] of [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) {
        const [sx, sy] = apply(fromCanvas, x, y);
        if (sx < margin || sy < margin || sx > f.sw - margin || sy > f.sh - margin) return false;
      }
      return true;
    };
    const obs = [];
    const frags = [];
    let score = 0;
    const heights = [];
    for (const w of raw) {
      if (!HAS_ALNUM.test(w.text)) continue;
      if (!boxInside(w.x0, w.y0, w.x1, w.y1, 0.015 * side)) {
        // The word runs off the edge of the view. Keep the characters that are
        // fully visible as a fragment; fragments from other frames complete it.
        const frag = w.conf >= MIN_FRAGMENT_CONF ? this._fragment(w, (s) => boxInside(s.x0, s.y0, s.x1, s.y1, 0.03 * side)) : null;
        if (frag) {
          const a = apply(M, frag.x0, w.y0);
          const b = apply(M, frag.x1, w.y1);
          frags.push({ text: frag.text, conf: w.conf, x0: a[0], y0: a[1], x1: b[0], y1: b[1] });
        }
        continue;
      }
      if (w.conf < MIN_CONF) continue;
      const a = apply(M, w.x0, w.y0);
      const b = apply(M, w.x1, w.y1);
      obs.push({ text: w.text, conf: w.conf, x0: a[0], y0: a[1], x1: b[0], y1: b[1] });
      heights.push(w.y1 - w.y0);
      const letters = w.text.replace(/[^A-Za-z0-9]/g, '').length;
      if (letters >= 2 && w.conf >= 65) score += (w.conf / 100) * Math.min(letters, 8);
    }
    heights.sort((p, q) => p - q);
    return {
      obs, frags, score, medianHeight: heights.length ? heights[heights.length >> 1] : 0,
      // For the reading report: what the recogniser said before any filtering.
      seen: {
        canvas: `${this.ocrCanvas.width}x${this.ocrCanvas.height}`, zoom: +this.ocrZoom.toFixed(2), words: raw.length,
        sample: raw.slice(0, 16).map((w) => `${w.text}:${Math.round(w.conf)}`).join(' '),
        heights: raw.length ? Math.round(median(raw.map((w) => w.y1 - w.y0))) : 0,
      },
    };
  }

  /** The longest run of fully visible characters in a word that is cut by the frame edge. */
  _fragment(w, visible) {
    let best = null;
    let run = null;
    for (const s of w.syms) {
      if (s.t && s.t.length === 1 && visible(s)) {
        if (!run) run = { text: '', x0: s.x0, x1: s.x1 };
        run.text += s.t;
        run.x1 = s.x1;
        if (!best || run.text.length > best.text.length) best = run;
      } else {
        run = null;
      }
    }
    return best && best.text.length >= 3 && best.text.length < w.syms.length ? best : null;
  }

  async _read(f) {
    this.ocrBusy = true;
    try {
      let result = null;
      if (!this.map.orientLocked) {
        result = await this._findOrientation(f);
        if (!result) return;
      } else {
        result = await this._ocrAt(f, this.map.phi, OCR_MAX);
      }
      if (f.epoch !== this.epoch) return; // the scan was reset while we were reading
      if (f.merges !== this.map.merges) return; // the map was rearranged meanwhile; this reading's position is stale
      keep(this.diag.reads, { ...result.seen, kept: result.obs.length, pieces: result.frags.length }, 8);
      for (const o of result.obs) this.words.add({ ...o, island: f.island });
      for (const o of result.frags) this.words.addFragment({ ...o, island: f.island });
      // Keep letters in the size range the recogniser likes.
      if (result.medianHeight && result.medianHeight < 18) this.ocrZoom = Math.min(1.7, this.ocrZoom * 1.3);
      else if (result.medianHeight > 110) this.ocrZoom = Math.max(0.5, this.ocrZoom * 0.75);
      this.lastRead = f.center;
      this.reads++;
      this.dirty = true;
      this._set(this.status === 'orienting' ? 'tracking' : this.status);
    } finally {
      this.ocrBusy = false;
    }
  }

  /**
   * Decide which way is up. The line direction comes from the image itself;
   * OCR on both candidates settles the remaining upside-down ambiguity.
   */
  async _findOrientation(f) {
    const est = estimateTextAngle(f.img);
    this.debug.push({ orient: est && { deg: (est.angle * 180) / Math.PI, confidence: est.confidence } });
    const attempt = { deg: est ? Math.round((est.angle * 180) / Math.PI) : null, confidence: est ? +est.confidence.toFixed(2) : 0 };
    keep(this.diag.orient, attempt, 6);
    if (!est || est.confidence < 1.15) return null;
    const base = -est.angle - angleOf(f.pose);
    const tries = [];
    for (const phi of [base, base + Math.PI]) {
      tries.push({ phi, ...(await this._ocrAt(f, phi, 1000)) });
      if (f.epoch !== this.epoch) return null;
    }
    tries.sort((a, b) => b.score - a.score);
    this.debug.push({ orientScores: tries.map((t) => +t.score.toFixed(2)) });
    attempt.scores = tries.map((t) => +t.score.toFixed(1));
    attempt.seen = tries.map((t) => `[${t.seen.words} words, letter height ${t.seen.heights}px] ${t.seen.sample}`);
    if (tries[0].score < 4 || tries[0].score < 1.4 * tries[1].score + 0.5) return null;
    this.map.phi = tries[0].phi;
    this.map.orientLocked = true;
    // The reading was made in the winning orientation, so it is already valid.
    return tries[0];
  }

  /**
   * A plain-text account of how reading is going, for troubleshooting.
   * With `pictures`, two small JPEGs are appended as text: the sharpest recent
   * frame, and the image most recently handed to the text recogniser.
   */
  readingReport({ pictures = false } = {}) {
    const d = this.diag;
    const count = (o) => Object.entries(o).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join(', ') || 'none';
    const result = this.words.assemble();
    const lines = [
      `Frames processed: ${d.frames}; picture size: ${count(d.sizes)}`,
      `Outcome per frame: ${count(d.status)}`,
      `Sharpness (min / median / max): ${range(d.sharp, 1)}; reference ${this.sharpRef.toFixed(1)}`,
      `Landmarks per frame (min / median / max): ${range(d.landmarks)}`,
      `Match to map, landmarks agreeing (min / median / max): ${range(d.inliers)}; support ${range(d.support, 2)}`,
      `Time per frame, ms (min / median / max): ${range(d.feedMs)}; per text reading: ${range(d.ocrMs)}`,
      `Map: ${this.map.keyframes.length} patches, ${this.map.islands} detached; text direction ${this.map.orientLocked ? `locked at ${Math.round((this.map.phi * 180) / Math.PI)} deg` : 'not found yet'}`,
      `Page picture: ${this.page.size} views (${this.page.shots} pictures) in ${this.page.parts} part(s), scope slant ${Math.round((this.page.lean.th * 180) / Math.PI)} degrees towards ${Math.round((this.page.lean.ph * 180) / Math.PI)}; frames placed ${this.page.stats.placed} of ${this.page.stats.frames} (${this.page.stats.followed} by following the motion), not recognised ${this.page.stats.lost}${this.pictureError ? `; last picture failed while ${this.pictureError}` : ''}`,
      `Picture memory in use by the reader: ${visionMemory()} MB; errors survived: ${trouble.errors}`,
      `Lens bend: straightening by ${this.lensK}${this.lensNext !== null ? ` (${this.lensNext} from the next new scan)` : ''}; measured ${(() => { const e = this.lensLearner.estimate(this.lensK); return e ? `${e.k} from ${this.lensLearner.pairs} pairs of frames (agreement ${e.share.toFixed(2)}, ${e.margin.toFixed(2)}x the current setting)` : 'not yet (the view has to move across the page)'; })()}`,
      `Readings: ${this.reads}; words on the page: ${result.words} (${result.confirmed} confirmed)`,
    ];
    if (d.orient.length) {
      lines.push('Finding the text direction (latest attempts):');
      for (const a of d.orient) {
        lines.push(`  line angle ${a.deg} deg, confidence ${a.confidence}${a.scores ? `, scores ${a.scores.join(' vs ')}` : ' (too low to try reading)'}`);
        for (const s of a.seen || []) lines.push(`    ${s.slice(0, 220)}`);
      }
    }
    if (d.reads.length) {
      lines.push('Latest readings (word:confidence as the recogniser gave them):');
      for (const r of d.reads) lines.push(`  ${r.canvas} zoom ${r.zoom}, ${r.words} words, letter height ${r.heights}px, kept ${r.kept} + ${r.pieces} pieces: ${r.sample.slice(0, 220)}`);
    }
    const text = result.rows.map((row) => row.tokens.map((t) => (t.gap ? '…' : t.text)).join(' ')).join(' / ');
    lines.push(`Text so far: ${text.slice(0, 400) || '(none)'}`);
    if (pictures) {
      const shot = (canvas, width, quality) => {
        if (!canvas || canvas.width < 2) return '(none)';
        const k = Math.min(1, width / canvas.width);
        const c = makeCanvas(Math.round(canvas.width * k), Math.round(canvas.height * k));
        c.getContext('2d').drawImage(canvas, 0, 0, c.width, c.height);
        return c.toDataURL('image/jpeg', quality);
      };
      lines.push(`PICTURE frame (${d.bestStatus || '-'}): ${shot(d.best, 480, 0.55)}`);
      lines.push(`PICTURE recogniser input: ${shot(this.reads || d.orient.length ? this.ocrCanvas : null, 560, 0.5)}`);
    }
    return lines.join('\n');
  }
}
