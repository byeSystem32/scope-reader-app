// The page picture: one image of everything scanned, stitched from many
// narrow views. This is what a vision model can read where word-by-word
// reading cannot: a fraction or an integral is a two-dimensional shape.
//
// A hand-held scope looks at the page at a slant, and at much the same slant
// all through a scan. With that slant taken out, two views of the page differ
// only by a shift, a turn and a zoom. So the page picture keeps its own
// record of the scan:
//
//   - The slant, learned from the scan itself and kept for the next one.
//   - A chain of "key views". Each new frame is matched, landmark by
//     landmark, against the key view being followed; the shift, turn and
//     zoom between them (slant taken out) places the frame. When the frame
//     has moved far enough it becomes the next key view, tied to every
//     earlier view it overlaps. When landmarks fail, the frame is followed
//     from the one before by comparing the two pictures as a whole.
//   - For every key view, a few of the sharpest pictures seen near it (lens
//     bend taken out, lighting evened).
//
// The plane the views are placed in is the page seen from straight above, so
// drawing the page is a matter of putting each picture in its place and, spot
// by spot, letting the crispest picture show.

import { matchDescriptors, hamming, findHomography, focusMap, warpGrey, warpField, enlarge, straighten, prepareForReading, thumbnail, alignThumbs, describe } from './vision.js';
import { lensGeometry } from './lens.js';
import { ransacSimilarity, fitSimilarity, spreadOf } from './geom.js';

const PIC_MAX = 1000; // stored pictures are this big (long side, px)
const BETTER = 1.12; // a view must be this much sharper to replace the one kept
const BACKGROUND = 201; // grey level of parts of the page never seen
const COARSE = 4; // views are weighed against each other on a grid this many times coarser than the page picture
const DECISIVE = 24; // how firmly the crisper of two views wins (1 = an even mix, large = winner takes all); a mix of two views that are a pixel or two apart doubles every letter
const MIN_MATCHES = 24;
const MIN_INLIERS = 18;
const MAX_VIEWS = 400;
const PICS_PER_VIEW = 3; // pictures kept per key view...
const PIC_APART = 0.09; // ...each at least this far from the others (as a share of the picture's shorter side)
const MAX_PICS = 700;
/** Give a canvas's memory back now. Phones cap the memory of all canvases together and are slow to reclaim it. */
export function release(canvas) {
  if (canvas) { canvas.width = 0; canvas.height = 0; }
}

const FOCAL = 0.9; // the lens's focal length as a share of the picture's width (a view about 70 degrees wide corner to corner)
const THUMB = 160; // whole-picture comparison is done at this width, px

// ---- 3x3 matrices, row by row ----
const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const mul = (a, b) => {
  const o = new Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[3 * r + c] = a[3 * r] * b[c] + a[3 * r + 1] * b[3 + c] + a[3 * r + 2] * b[6 + c];
  return o;
};
const inv = (m) => {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map((v) => v / det);
};
const applyH = (m, x, y) => {
  const w = m[6] * x + m[7] * y + m[8];
  return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w];
};
/** How much a transform magnifies area around (x, y). */
const areaScale = (m, x, y) => {
  const e = 2;
  const [ax, ay] = applyH(m, x - e, y), [bx, by] = applyH(m, x + e, y);
  const [cx, cy] = applyH(m, x, y - e), [dx, dy] = applyH(m, x, y + e);
  return Math.abs((bx - ax) * (dy - cy) - (by - ay) * (dx - cx)) / (4 * e * e);
};

/** A transform between two views must keep the frame a sensible, unflipped four-sided shape. */
function sane(H, w, h) {
  const q = [[0, 0], [w, 0], [w, h], [0, h]].map(([x, y]) => (H[6] * x + H[7] * y + H[8] > 0.2 ? applyH(H, x, y) : null));
  if (q.includes(null)) return false;
  let area = 0;
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = q[i], [bx, by] = q[(i + 1) % 4], [cx, cy] = q[(i + 2) % 4];
    const cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx);
    if (cross <= 0) return false; // folded over or mirrored
    area += ax * by - bx * ay;
  }
  area = Math.abs(area) / 2;
  return area > 0.15 * w * h && area < 6 * w * h;
}

/**
 * The scope is held like a pen: at a slant to the paper, and at much the same
 * slant all through a scan. Turning the picture as if the lens had been
 * tipped back by that slant (`th` radians, towards direction `ph` in the
 * picture) gives the view from straight above, and in that view two pictures
 * of the page differ only by a shift, a turn and a zoom. That is a far
 * firmer thing to fit to a few landmarks along one line of print than a free
 * perspective transform, which has room to bend itself around their noise.
 * Returns the 3x3 transform for a picture of w x h, leaving the middle of the
 * picture where it is and at its own size.
 */
function rectifier(th, ph, w, h) {
  if (!(th > 1e-4)) return I3;
  const f = FOCAL * w;
  const K = [f, 0, w / 2, 0, f, h / 2, 0, 0, 1];
  const ux = Math.sin(ph), uy = -Math.cos(ph), c = Math.cos(th), s = Math.sin(th), C = 1 - c;
  const G = mul(K, mul([c + ux * ux * C, ux * uy * C, uy * s, ux * uy * C, c + uy * uy * C, -ux * s, -uy * s, ux * s, c], inv(K)));
  const [mx, my] = applyH(G, w / 2, h / 2);
  const k = 1 / Math.sqrt(areaScale(G, w / 2, h / 2));
  return mul([k, 0, w / 2 - k * mx, 0, k, h / 2 - k * my, 0, 0, 1], G);
}

/** Points (interleaved x, y; n of them) seen through a transform. */
function through(M, pts, n) {
  const out = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) {
    const x = pts[2 * i], y = pts[2 * i + 1];
    const w = M[6] * x + M[7] * y + M[8];
    out[2 * i] = (M[0] * x + M[1] * y + M[2]) / w;
    out[2 * i + 1] = (M[3] * x + M[4] * y + M[5]) / w;
  }
  return out;
}

/** A shift/turn/zoom [a, b, tx, ty] as a 3x3 matrix. */
const simM = (T) => [T[0], -T[1], T[2], T[1], T[0], T[3], 0, 0, 1];

/** The shift/turn/zoom that best maps src onto dst (n pairs), setting aside pairs that stray. Returns a 3x3 matrix or null. */
function steadyFit(src, dst, n) {
  let idx = Array.from({ length: n }, (_, i) => i);
  let T = null;
  for (let round = 0; round < 3 && idx.length >= 3; round++) {
    T = fitSimilarity(src, dst, idx);
    if (!T) return null;
    const err = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      err[k] = Math.hypot(T[0] * src[2 * k] - T[1] * src[2 * k + 1] + T[2] - dst[2 * k], T[1] * src[2 * k] + T[0] * src[2 * k + 1] + T[3] - dst[2 * k + 1]);
    }
    const sorted = idx.map((k) => err[k]).sort((p, q) => p - q);
    const limit = Math.max(1.5, 2.5 * sorted[sorted.length >> 1]);
    const next = [];
    for (let k = 0; k < n; k++) if (err[k] <= limit) next.push(k);
    if (next.length === idx.length || next.length < 3) break;
    idx = next;
  }
  return T ? simM(T) : null;
}

const LINK_MAX = 80; // landmark pairs kept per link between two key views
const LEAN_KEY = 'scope-lean';
const FIRST_LEAN = { th: 0.49, ph: 5.62 };

export class PagePicture {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.small = document.createElement('canvas');
    this.onStore = null; // (view) => void, for saving
    this.tune = { firm: 45, spread: 0.03, settle: true, learn: true, follow: 4 };
    // The slant the scope is held at (see rectifier). Learned from each scan and kept for the next;
    // until one has been learned, the slant measured in this scope's first recordings (28 degrees).
    this.lean = { ...FIRST_LEAN };
    try {
      const saved = JSON.parse(localStorage.getItem(LEAN_KEY) || 'null');
      if (saved && saved.th >= 0 && saved.th < 1.1 && Number.isFinite(saved.ph)) this.lean = { th: saved.th, ph: saved.ph };
    } catch { /* no saved slant */ }
    this.rectifiers = new Map();
    this.leanTag = 0; // goes up whenever the slant in use changes
    this.reset();
  }

  reset() {
    this.views = []; // key views: { id, part, S, H, links, rel, n, pts, desc, w, h, pic }
    this.nextId = 1;
    this.current = null; // the key view being followed
    this.parts = 0; // separate stretches of the scan that could not be joined
    this.lost = 0;
    this.sharpRef = 0;
    this.cursor = 0;
    this.generation = (this.generation || 0) + 1;
    this.changes = (this.changes || 0) + 1;
    this.stats = { frames: 0, placed: 0, followed: 0, lost: 0 };
    this.shots = 0; // pictures kept
    this.linked = 0; // key views tied to others by shared landmarks
    this.leanAt = 0; // `linked` when the slant was last worked out
    this.leanNext = 3;
    this.leanPrior = { ...this.lean };
    this.tilt = null;
    this._forget();
  }

  /** Use this slant from now on (radians), laying out afresh everything placed so far. */
  setLean(th, ph) {
    this.lean = { th, ph };
    this.leanTag++;
    this.rectifiers.clear();
    this._layout();
  }

  /** The transform that takes the slant out of a picture of w x h (see rectifier). */
  G(w, h) {
    const key = `${w}x${h}`;
    let G = this.rectifiers.get(key);
    if (!G) this.rectifiers.set(key, (G = rectifier(this.lean.th, this.lean.ph, w, h)));
    return G;
  }

  /** Drop the memory of the previous frame (used to follow the view when landmarks fail). */
  _forget() {
    this.prev = null;
    this.step = null;
    this.misses = 0;
  }

  /**
   * A movement of the view, given as a transform between two pictures (a
   * point of this one -> the same spot in the other, in picture pixels), as
   * the shift, turn and zoom it amounts to with the slant taken out. `tie`
   * may carry the landmark pairs the transform was found from, which say it
   * better. Used to work a placement out again after the slant has changed.
   */
  _steady(tie, w, h) {
    const G = this.G(w, h);
    if (tie.pairs && tie.pairs.src.length >= 2 * 12) {
      const n = tie.pairs.src.length / 2;
      const S = steadyFit(through(G, tie.pairs.src, n), through(G, tie.pairs.dst, n), n);
      if (S) return S;
    }
    const pts = [];
    for (let y = 0.15; y < 0.9; y += 0.175) for (let x = 0.15; x < 0.9; x += 0.14) pts.push(x * w, y * h);
    const n = pts.length / 2;
    const T = fitSimilarity(through(G, pts, n), through(mul(G, tie.H), pts, n), Array.from({ length: n }, (_, i) => i));
    return T ? simM(T) : null;
  }

  /**
   * Follow the view from the previous frame by comparing the two pictures
   * as a whole. Returns { S (frame -> the part's plane), cc, M } or null.
   */
  _follow(thumb, ww, wh) {
    const prev = this.prev;
    if (!prev || this.misses >= 3) return null;
    // Start from the last known motion: the hand keeps moving the same way.
    const fit = (this.step && alignThumbs(prev.thumb, thumb, this.step, this.tune.follow)) || alignThumbs(prev.thumb, thumb, null, this.tune.follow);
    if (!fit || fit.cc < 0.85) return null;
    const [a, b, tx, c, d, ty] = fit.M;
    const det = a * d - b * c;
    if (det < 0.6 || det > 1.6 || Math.hypot(tx, ty) > 0.3 * THUMB) return null; // not a believable step between two frames
    const s = ww / THUMB;
    // M takes the previous frame to this one; placing this frame needs the reverse, at landmark size.
    // (The thumbnails already have the slant taken out, so this is the shift, turn and zoom on the page itself.)
    const back = mul([s, 0, 0, 0, s, 0, 0, 0, 1], mul(inv([a, b, tx, c, d, ty, 0, 0, 1]), [1 / s, 0, 0, 0, 1 / s, 0, 0, 0, 1]));
    return { S: mul(mul(prev.via.S, prev.rel), back), cc: fit.cc, M: fit.M };
  }

  get size() {
    return this.views.length;
  }

  restore(list) {
    // (tag -1: placed under the slant of the time, so every placement is worked out again under the one in use now.)
    const picture = (pic) => ({ ...pic, tag: -1, at: pic.at || [0, 0], blob: new Blob([pic.bytes], { type: 'image/jpeg' }) });
    const byId = new Map();
    for (const v of list.filter((r) => !r.slot).sort((a, b) => a.id - b.id)) {
      if (!v.H || !v.pic) continue;
      // Scans saved by earlier versions were laid out another way: they are still shown, but not added to.
      const legacy = !v.S || !v.links;
      const pic = picture(v.pic);
      const view = { ...v, rel: v.rel ? { ...v.rel, tag: -1 } : v.rel, legacy, c: applyH(v.H, v.w / 2, v.h / 2), pic, pics: [pic] };
      this.views.push(view);
      byId.set(v.id, view);
      this.shots++;
      this.nextId = Math.max(this.nextId, v.id + 1);
      this.parts = Math.max(this.parts, v.part + 1);
      if (!legacy && v.links.length) this.linked++;
    }
    // The further pictures of each view.
    for (const r of list) {
      const view = r.slot && r.pic ? byId.get(r.id) : null;
      if (!view || view.legacy) continue;
      view.pics[r.slot] = picture(r.pic);
      this.shots++;
    }
    this._layout();
    this.current = this.views.filter((v) => !v.legacy).pop() || null;
    this.leanNext = Math.max(3, 2 * this.linked);
    this.changes++;
  }

  /**
   * How two sets of landmarks line up: src (a frame of w x h) onto dst (a key
   * view), n pairs. With the slant taken out of both, the frame is placed by
   * shift, turn and zoom. A free perspective fit is made as well, but only
   * to tell which pairs are true: when the slant in use does not explain
   * them (it is still being learned, or the hand tipped), the frame is
   * placed by the best shift/turn/zoom for all the true pairs.
   * Returns { H (frame -> view, in picture pixels), S (the same with the
   * slant taken out), inliers, spread, pairs } or null.
   */
  _pair(src, dst, n, w, h, view, thresh = 3) {
    const Gs = this.G(w, h), Gd = this.G(view.w, view.h);
    const rs = through(Gs, src, n), rd = through(Gd, dst, n);
    const sim = ransacSimilarity(rs, rd, n, { thresh, iters: 200 });
    const full = findHomography(src, dst, n, thresh);
    let S = null, idx = null;
    if (sim && (!full || sim.count >= 0.75 * full.inliers)) {
      S = simM(sim.T);
      idx = sim.inliers;
    } else if (full && full.inliers >= MIN_INLIERS) {
      const m = full.idx.length;
      const fs = new Float32Array(2 * m), fd = new Float32Array(2 * m);
      full.idx.forEach((k, q) => { fs[2 * q] = rs[2 * k]; fs[2 * q + 1] = rs[2 * k + 1]; fd[2 * q] = rd[2 * k]; fd[2 * q + 1] = rd[2 * k + 1]; });
      S = steadyFit(fs, fd, m);
      idx = full.idx;
    } else if (sim) {
      S = simM(sim.T);
      idx = sim.inliers;
    }
    if (!S || !idx || idx.length < 3) return null;
    // The pairs worth keeping as the tie between the two views: those a free fit agrees with, when there is one.
    const keep = full && full.inliers >= 0.75 * idx.length ? full.idx : idx;
    const stride = Math.max(1, Math.ceil(keep.length / LINK_MAX));
    const ps = [], pd = [];
    for (let q = 0; q < keep.length; q += stride) { const k = keep[q]; ps.push(src[2 * k], src[2 * k + 1]); pd.push(dst[2 * k], dst[2 * k + 1]); }
    return {
      H: mul(inv(Gd), mul(S, Gs)),
      S,
      inliers: idx.length,
      spread: spreadOf(src, idx).sdMin / Math.min(w, h),
      pairs: { src: new Float32Array(ps), dst: new Float32Array(pd) },
    };
  }

  /** How this frame lines up with a key view: { H (frame -> view), S, inliers, ... } or null. */
  _match(feat, view, w, h) {
    const m = matchDescriptors(feat.desc, feat.n, view.desc, view.n, 0.8, 64);
    if (m.length < MIN_MATCHES) return null;
    const src = new Float32Array(2 * m.length);
    const dst = new Float32Array(2 * m.length);
    m.forEach(([i, j], q) => {
      src[2 * q] = feat.pts[2 * i]; src[2 * q + 1] = feat.pts[2 * i + 1];
      dst[2 * q] = view.pts[2 * j]; dst[2 * q + 1] = view.pts[2 * j + 1];
    });
    const fit = this._pair(src, dst, m.length, w, h, view);
    if (!fit || fit.inliers < MIN_INLIERS || fit.inliers < 0.3 * m.length || !sane(fit.H, w, h)) return null;
    return this._confirm(feat, view, fit, w, h);
  }

  /**
   * With a first placement in hand, every landmark of the frame has a
   * predicted spot in the key view. Looking for its twin right there finds
   * many more shared landmarks than matching by appearance alone (print is
   * full of look-alike corners), and the placement is then fitted again on
   * all of them.
   */
  _confirm(feat, view, fit, w, h) {
    const CELL = 8, REACH = 5;
    if (!view.grid) {
      view.grid = new Map();
      for (let j = 0; j < view.n; j++) {
        const key = Math.floor(view.pts[2 * j] / CELL) + 4096 * Math.floor(view.pts[2 * j + 1] / CELL);
        const cell = view.grid.get(key);
        if (cell) cell.push(j); else view.grid.set(key, [j]);
      }
    }
    const src = [], dst = [];
    let shared = 0; // landmarks of the frame that fall inside the key view
    for (let i = 0; i < feat.n; i++) {
      const [px, py] = applyH(fit.H, feat.pts[2 * i], feat.pts[2 * i + 1]);
      if (px < 0 || py < 0 || px >= view.w || py >= view.h) continue;
      shared++;
      let best = 71, bestJ = -1;
      const gx = Math.floor(px / CELL), gy = Math.floor(py / CELL);
      for (let cy = gy - 1; cy <= gy + 1; cy++) {
        for (let cx = gx - 1; cx <= gx + 1; cx++) {
          const cell = view.grid.get(cx + 4096 * cy);
          if (!cell) continue;
          for (const j of cell) {
            if (Math.abs(view.pts[2 * j] - px) > REACH || Math.abs(view.pts[2 * j + 1] - py) > REACH) continue;
            const d = hamming(feat.desc, i, view.desc, j);
            if (d < best) { best = d; bestJ = j; }
          }
        }
      }
      if (bestJ >= 0) { src.push(feat.pts[2 * i], feat.pts[2 * i + 1]); dst.push(view.pts[2 * bestJ], view.pts[2 * bestJ + 1]); }
    }
    let out = fit;
    if (src.length / 2 >= 1.15 * fit.inliers) {
      const again = this._pair(new Float32Array(src), new Float32Array(dst), src.length / 2, w, h, view, 2.5);
      if (again && again.inliers >= fit.inliers && sane(again.H, w, h)) out = again;
    }
    // A true placement is confirmed all over the shared area; a coincidence
    // (the same word elsewhere on the page) only where the coincidence is.
    out.support = out.inliers / Math.max(1, shared);
    return out;
  }

  /**
   * Offer a frame (its landmarks `feat` were found at ww x wh). Returns a
   * promise while a picture is being stored, otherwise null.
   */
  offer(source, w, h, { feat, ww, wh, lensK }) {
    this.stats.frames++;
    this.sharpRef = Math.max(feat.sharp, this.sharpRef * 0.985);
    const soft = feat.sharp < 0.6 * this.sharpRef;
    // A small copy of this frame, kept until the next one.
    const sm = this.small;
    sm.width = THUMB;
    sm.height = Math.max(8, Math.round((THUMB * h) / w));
    const sctx = sm.getContext('2d', { willReadFrequently: true });
    sctx.drawImage(source, 0, 0, sm.width, sm.height);
    // With the slant taken out, so that from one frame to the next it only shifts, turns and zooms.
    const thumb = thumbnail(sctx.getImageData(0, 0, sm.width, sm.height), this.lean.th > 1e-4 ? this.G(sm.width, sm.height) : null);
    // Where the frame is, is remembered against a key view, so that it stays right when the views are laid out afresh.
    const remember = (via, rel, M = null) => {
      this.prev = { via, rel, thumb };
      this.step = M;
      this.misses = 0;
    };
    const begin = () => {
      const stored = this._addView(source, w, h, feat, ww, wh, I3, this.parts++, lensK, [], null);
      remember(this.current, I3);
      return stored;
    };

    if (!this.current) return feat.n >= 50 ? begin() : null;

    // Where is this frame? The view being followed first, then its recent
    // neighbours, then (when lost) a few of the others each frame.
    let found = null;
    let view = null;
    const tried = new Set();
    const attempt = (v, jump = false) => {
      if (!v || v.legacy || tried.has(v) || found) return;
      tried.add(v);
      const fit = this._match(feat, v, ww, wh);
      if (!fit) return;
      // Carrying on from where we were needs less proof than turning up somewhere else on the page.
      if (jump ? fit.support < 0.3 || fit.inliers < 40 || fit.spread < 0.05 : fit.support < 0.12) return;
      found = fit;
      view = v;
    };
    if (feat.n >= 50) attempt(this.current);
    const at = this.views.indexOf(this.current);
    for (let d = 1; d <= 3 && !found && feat.n >= 50; d++) { attempt(this.views[at - d]); attempt(this.views[at + d]); }
    // Landmarks failed (a soft picture, or too little print in view): follow
    // the motion from the previous frame instead.
    let followed = null;
    if (!found && (followed = this._follow(thumb, ww, wh))) {
      const part = this.prev.via.part;
      view = this.current.part === part ? this.current : this.views.filter((v) => v.part === part).pop();
      if (view) {
        const rel = mul(inv(view.S), followed.S);
        found = { H: mul(inv(this.G(view.w, view.h)), mul(rel, this.G(ww, wh))), S: rel, inliers: 0, spread: 1, support: 1, followed: true, cc: followed.cc };
      }
    }
    if (!found && this.lost >= 3 && feat.n >= 50) {
      for (let i = 0; i < 6 && !found; i++) attempt(this.views[(this.cursor + i) % this.views.length], true);
      this.cursor = (this.cursor + 6) % this.views.length;
    }
    if (!found) {
      this.lost++;
      this.stats.lost++;
      this.misses++;
      // Nothing recognisable for a while: the scope has jumped to unseen
      // paper. Carry on as a separate part of the page.
      if (this.lost >= 25 && !soft && feat.n >= 50 && this.views.length < MAX_VIEWS) {
        this.lost = 0;
        this._forget();
        return begin();
      }
      return null;
    }
    this.lost = 0;
    this.stats.placed++;
    if (found.followed) this.stats.followed++;
    this.current = view;
    const S = mul(view.S, found.S); // frame -> this part's plane, slant taken out
    remember(view, found.S, followed ? followed.M : null);

    // Far enough from the key view to become the next one?
    const [cx, cy] = applyH(found.H, ww / 2, wh / 2);
    const moved = Math.hypot(cx - ww / 2, cy - wh / 2) / Math.min(ww, wh);
    const zoom = Math.sqrt(areaScale(found.H, ww / 2, wh / 2));
    const far = moved > 0.22 || zoom > 1.3 || zoom < 0.77 || (!found.followed && found.inliers < 45);
    // Only a well-supported placement may anchor more of the page: a key view
    // in the wrong place misleads every view placed after it.
    const firm = found.followed ? found.cc >= 0.9 && feat.n >= 30 : found.inliers >= this.tune.firm && found.spread >= this.tune.spread;
    if (far && firm && (!soft || moved > 0.34) && this.views.length < MAX_VIEWS) {
      let links = found.pairs && found.pairs.src.length >= 24 ? [{ to: view.id, src: found.pairs.src, dst: found.pairs.dst }] : [];
      let place = S;
      const settled = this._settle(feat, ww, wh, S, view.part);
      if (settled) {
        place = settled.S;
        if (settled.links.some((l) => l.to === view.id)) links = settled.links;
        else links = links.concat(settled.links);
      }
      const step = mul(inv(view.S), place);
      const stored = this._addView(source, w, h, feat, ww, wh, place, view.part, lensK, links, { to: view.id, S: step, H: mul(inv(this.G(view.w, view.h)), mul(step, this.G(ww, wh))), tag: this.leanTag });
      remember(this.current, I3, followed ? followed.M : null);
      return stored;
    }
    // Otherwise it may still be a better picture of the same spot.
    if (!view.pending && firm && moved < 0.3 && view.pics.length) {
      const at = [(cx - ww / 2) / Math.min(ww, wh), (cy - wh / 2) / Math.min(ww, wh)];
      const slot = this._slot(view, at, feat.sharp, soft);
      if (slot >= 0) return this._capture(view, slot, source, w, h, feat.sharp, S, ww, lensK, at, { H: found.H, pairs: found.pairs || null });
    }
    return null;
  }

  /**
   * Place a new key view against everything it overlaps, not only the view it
   * was followed from. Placing each view against the one before lets small
   * errors pile up along the chain, so that a second pass over the same paper
   * lands beside the first instead of on it. Here the landmarks shared with
   * every nearby key view vote together on one placement. `S` is the
   * placement from the chain, used as the starting guess. Returns { S, links }
   * (the landmark pairs that tie this view to each neighbour) or null.
   */
  _settle(feat, ww, wh, S, part) {
    if (!this.tune.settle) return null;
    const G = this.G(ww, wh);
    const H = mul(S, G);
    const [cx, cy] = applyH(H, ww / 2, wh / 2);
    const scale = Math.sqrt(areaScale(H, ww / 2, wh / 2));
    const reach = scale * Math.min(ww, wh);
    const near = this.views
      .filter((v) => v.part === part && !v.legacy)
      .map((v) => ({ v, d: Math.hypot(v.c[0] - cx, v.c[1] - cy) }))
      .filter((o) => o.d < 1.1 * reach)
      .sort((p, q) => p.d - q.d)
      .slice(0, 5);
    if (near.length < 2) return null;
    const src = [], dst = [], raw = [], who = [];
    let used = 0;
    for (const { v } of near) {
      const m = matchDescriptors(feat.desc, feat.n, v.desc, v.n, 0.8, 64);
      let kept = 0;
      for (const [i, j] of m) {
        const x = feat.pts[2 * i], y = feat.pts[2 * i + 1];
        const [gx, gy] = applyH(v.H, v.pts[2 * j], v.pts[2 * j + 1]);
        const [px, py] = applyH(H, x, y);
        // Only landmarks that land roughly where the chain expects: the same word elsewhere on the page must not vote.
        if (Math.hypot(gx - px, gy - py) > 0.12 * reach) continue;
        const [rx, ry] = applyH(G, x, y);
        src.push(rx, ry);
        dst.push(gx, gy);
        raw.push(x, y, v.pts[2 * j], v.pts[2 * j + 1]);
        who.push(v.id);
        kept++;
      }
      if (kept >= 12) used++;
    }
    if (used < 2 || src.length < 2 * 50) return null;
    const fit = ransacSimilarity(new Float32Array(src), new Float32Array(dst), src.length / 2, { thresh: 3 * scale, iters: 200, minScale: 0.5 * scale, maxScale: 2 * scale });
    if (!fit || fit.count < 40) return null;
    const out = simM(fit.T);
    if (!sane(mul(inv(H), mul(out, G)), ww, wh)) return null;
    const links = new Map();
    for (const k of fit.inliers) {
      let l = links.get(who[k]);
      if (!l) links.set(who[k], (l = { to: who[k], src: [], dst: [] }));
      if (l.src.length < 2 * LINK_MAX) { l.src.push(raw[4 * k], raw[4 * k + 1]); l.dst.push(raw[4 * k + 2], raw[4 * k + 3]); }
    }
    return { S: out, links: [...links.values()].filter((l) => l.src.length >= 24).map((l) => ({ to: l.to, src: new Float32Array(l.src), dst: new Float32Array(l.dst) })) };
  }

  _addView(source, w, h, feat, ww, wh, S, part, lensK, links, rel) {
    const H = mul(S, this.G(ww, wh));
    const view = { id: this.nextId++, part, S, H, c: applyH(H, ww / 2, wh / 2), links, rel, n: feat.n, pts: feat.pts, desc: feat.desc, w: ww, h: wh, pics: [], pic: { blob: null, sharp: 0 } };
    this.views.push(view);
    this.current = view;
    this.changes++;
    if (links.length) {
      this.linked++;
      // Every so often, with more of the page to go by, work out the slant again.
      if (this.linked >= this.leanNext) { this.leanNext = 2 * this.linked; this._learnLean(); }
    }
    return this._capture(view, 0, source, w, h, feat.sharp, view.S, ww, lensK, [0, 0]);
  }

  /**
   * Keep this frame as one of a key view's pictures (number `slot`; 0 is its
   * main one). S places the frame (at landmark size, slant taken out) in the
   * part's plane; `at` is how far its middle is from the key view's, and
   * `tie` what the placement against the key view was found from.
   */
  _capture(view, slot, source, w, h, sharp, S, ww, lensK, at, tie = null) {
    const k = Math.min(1, PIC_MAX / Math.max(w, h));
    const c = this.canvas;
    c.width = Math.round(w * k);
    c.height = Math.round(h * k);
    c.getContext('2d', { willReadFrequently: true }).drawImage(source, 0, 0, c.width, c.height);
    straighten(c, lensK, lensGeometry);
    prepareForReading(c);
    // The picture is kept by where it sits against its key view, so it follows when the views are laid out afresh.
    const focus = focusMap(c.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, c.width, c.height));
    const pic = { blob: null, sharp, w: c.width, h: c.height, s: ww / c.width, rel: mul(inv(view.S), S), tie, tag: this.leanTag, at, focus, H: null };
    const generation = this.generation;
    view.pending = true;
    return new Promise((resolve) => {
      c.toBlob((blob) => {
        if (generation === this.generation) {
          view.pending = false;
          if (blob) {
            pic.blob = blob;
            if (!view.pics[slot]) this.shots++;
            view.pics[slot] = pic;
            if (slot === 0) view.pic = pic;
            this._seat(view);
            this.changes++;
            if (this.onStore) this.onStore(view, slot);
          }
        }
        resolve();
      }, 'image/jpeg', 0.9);
    });
  }

  /** Work out where a view's pictures go from where the view is. */
  _seat(view) {
    for (const pic of view.pics || []) {
      if (!pic || !pic.rel) continue;
      // Placed under another slant: work its place against the view out again.
      if (pic.tie && pic.tag !== this.leanTag) {
        pic.rel = this._steady(pic.tie, view.w, view.h) || pic.rel;
        pic.tag = this.leanTag;
      }
      pic.H = mul(mul(view.S, pic.rel), mul(this.G(view.w, view.h), [pic.s, 0, 0, 0, pic.s, 0, 0, 0, 1]));
    }
  }

  /**
   * Is this frame worth keeping as a picture for the key view it was placed
   * against, and as which? Each key view keeps a few pictures taken a little
   * apart: a slanted close-up is only in focus across a band, and which band
   * changes as the scope moves, so one picture per view leaves soft patches.
   * `at` is where the frame's middle is against the view's; returns the
   * picture's number, or -1.
   */
  _slot(view, at, sharp, soft) {
    let near = -1, gap = Infinity;
    view.pics.forEach((pic, i) => {
      if (!pic) return;
      const d = Math.hypot(pic.at[0] - at[0], pic.at[1] - at[1]);
      if (d < gap) { gap = d; near = i; }
    });
    if (near < 0) return -1;
    // A new spot: keep it, while there is room.
    if (gap >= PIC_APART && view.pics.length < PICS_PER_VIEW && this.shots < MAX_PICS) return soft ? -1 : view.pics.length;
    // Otherwise it must better the picture it would stand in for.
    return sharp > BETTER * view.pics[near].sharp ? near : -1;
  }

  /**
   * Lay out every view afresh from what ties it to earlier ones: the landmark
   * pairs it shares with them, or failing that the movement it was followed
   * by. Needed whenever the slant in use changes.
   */
  _layout() {
    const byId = new Map();
    for (const v of this.views) {
      byId.set(v.id, v);
      if (v.legacy) continue;
      const G = this.G(v.w, v.h);
      let S = null;
      const src = [], dst = [];
      for (const l of v.links || []) {
        const to = byId.get(l.to);
        if (!to || to === v || to.legacy) continue;
        const n = l.src.length / 2;
        const a = through(G, l.src, n), b = through(to.H, l.dst, n);
        for (let i = 0; i < 2 * n; i++) { src.push(a[i]); dst.push(b[i]); }
      }
      if (src.length >= 2 * 12) S = steadyFit(src, dst, src.length / 2);
      if (!S && v.rel && byId.get(v.rel.to)) {
        if (v.rel.H && v.rel.tag !== this.leanTag) {
          v.rel.S = this._steady(v.rel, v.w, v.h) || v.rel.S;
          v.rel.tag = this.leanTag;
        }
        S = mul(byId.get(v.rel.to).S, v.rel.S);
      }
      if (S) v.S = S;
      v.H = mul(v.S, G);
      v.c = applyH(v.H, v.w / 2, v.h / 2);
      this._seat(v);
    }
    this.changes++;
  }

  /**
   * Work out the slant the scope is held at, from the landmark pairs that
   * tie the key views together: the right slant is the one under which each
   * pair of views differs by a shift, turn and zoom and nothing more.
   * Returns true when the slant in use changed (and the views were laid out
   * afresh).
   */
  _learnLean() {
    this.leanAt = this.linked;
    if (!this.tune.learn) return false;
    const byId = new Map(this.views.map((v) => [v.id, v]));
    let all = [];
    for (const v of this.views) {
      if (v.legacy) continue;
      for (const l of v.links || []) {
        const to = byId.get(l.to);
        if (to && l.src.length >= 2 * 16) all.push({ src: l.src, dst: l.dst, n: l.src.length / 2, w: v.w, h: v.h, tw: to.w, th: to.h, idx: Array.from({ length: l.src.length / 2 }, (_, i) => i) });
      }
    }
    if (all.length < 3) return false;
    if (all.length > 60) { const step = all.length / 60; all = Array.from({ length: 60 }, (_, i) => all[Math.floor(i * step)]); }
    const prior = this.leanPrior;
    const px = prior.th * Math.cos(prior.ph), py = prior.th * Math.sin(prior.ph);
    const cost = (th, ph) => {
      let sum = 0, count = 0;
      for (const l of all) {
        const G = rectifier(th, ph, l.w, l.h), Gt = l.tw === l.w && l.th === l.h ? G : rectifier(th, ph, l.tw, l.th);
        const B = inv(Gt);
        const X = through(G, l.src, l.n), Y = through(Gt, l.dst, l.n);
        const T = fitSimilarity(X, Y, l.idx);
        if (!T) continue;
        for (let k = 0; k < l.n; k++) {
          // Where the fit puts this landmark in the other view, against where it was seen there (in picture pixels).
          const sx = T[0] * X[2 * k] - T[1] * X[2 * k + 1] + T[2], sy = T[1] * X[2 * k] + T[0] * X[2 * k + 1] + T[3];
          const q = B[6] * sx + B[7] * sy + B[8];
          const ex = (B[0] * sx + B[1] * sy + B[2]) / q - l.dst[2 * k], ey = (B[3] * sx + B[4] * sy + B[5]) / q - l.dst[2 * k + 1];
          const e = (ex * ex + ey * ey) / 9;
          sum += e < 1 ? e : 1;
          count++;
        }
      }
      // With little to go by, stay near the slant already known.
      const dx = th * Math.cos(ph) - px, dy = th * Math.sin(ph) - py;
      return (count ? sum / count : 1) + 0.12 * (dx * dx + dy * dy);
    };
    const D = Math.PI / 180;
    const now = cost(this.lean.th, this.lean.ph);
    let best = { th: this.lean.th, ph: this.lean.ph, c: now };
    const flat = cost(0, 0);
    if (flat < best.c) best = { th: 0, ph: 0, c: flat };
    for (let th = 6; th <= 54; th += 6) {
      for (let ph = 0; ph < 360; ph += 15) {
        const c = cost(th * D, ph * D);
        if (c < best.c) best = { th: th * D, ph: ph * D, c };
      }
    }
    for (let step = 4 * D; step > 0.4 * D; step /= 2) {
      for (let again = true; again; ) {
        again = false;
        for (const [dt, dp] of [[step, 0], [-step, 0], [0, 2 * step], [0, -2 * step]]) {
          const th = Math.min(56 * D, Math.max(0, best.th + dt)), ph = best.ph + dp;
          const c = cost(th, ph);
          if (c < best.c - 1e-9) { best = { th, ph, c }; again = true; }
        }
      }
    }
    this.tilt = { degrees: best.th / D, towards: ((best.ph / D) % 360 + 360) % 360, fit: best.c, before: flat, links: all.length };
    // A slant that barely fits better than the one in use is not worth disturbing the page for.
    const changed = best.c < 0.95 * now;
    if (changed) {
      this.lean = { th: best.th, ph: ((best.ph % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI) };
      this.leanTag++;
      this.rectifiers.clear();
      this._layout();
    }
    // With enough of a scan behind it, the slant is worth starting the next scan with.
    if (all.length >= 6) {
      try { localStorage.setItem(LEAN_KEY, JSON.stringify(this.lean)); } catch { /* not kept, then */ }
    }
    return changed;
  }

  /**
   * Lay one part of the page flat. The views are placed in the plane of the
   * part's first picture, and the scope usually looks at the paper at a
   * slant: in that plane the page runs away in perspective, and a long sweep
   * comes out as a wedge that grows without end. The fix is to find how the
   * first picture was tilted against the paper.
   *
   * Only the right tilt makes every view a possible photograph of flat paper:
   * a square on the paper must come from a camera that sees its two sides at
   * right angles and equally long, in every view at once (the same condition
   * a camera is calibrated with from pictures of a flat chequerboard). The
   * tilt that fits the views best is searched for directly. Changes of
   * distance and of slant along the way do no harm.
   * Returns the 3x3 transform to apply after each picture's own.
   */
  _flatten(views) {
    const first = views[0];
    const [mx, my] = applyH(first.pic.H, first.pic.w / 2, first.pic.h / 2);
    const centre = [1, 0, -mx, 0, 1, -my, 0, 0, 1];
    if (views.length < 3) return centre;
    // The plane is measured in the first view's landmark pixels, with the lens axis through its middle.
    const K0 = [FOCAL * first.w, 0, first.w / 2, 0, FOCAL * first.w, first.h / 2, 0, 0, 1];
    const K0i = inv(K0);
    const cams = views.map((v) => ({ Ki: inv([FOCAL * v.pic.w, 0, v.pic.w / 2, 0, FOCAL * v.pic.w, v.pic.h / 2, 0, 0, 1]), H: v.pic.H }));
    // The turn of the lens that brings the paper square-on, for a tilt of
    // `th` towards direction `ph` in the picture.
    const flat = (th, ph) => {
      const ux = Math.sin(ph), uy = -Math.cos(ph), c = Math.cos(th), s = Math.sin(th), C = 1 - c;
      return mul(K0, mul([c + ux * ux * C, ux * uy * C, uy * s, ux * uy * C, c + uy * uy * C, -ux * s, -uy * s, ux * s, c], K0i));
    };
    const cost = (th, ph) => {
      const F = flat(th, ph);
      let sum = 0;
      for (const cam of cams) {
        const B = mul(cam.Ki, inv(mul(F, cam.H))); // paper -> this view's lens
        const dot = B[0] * B[1] + B[3] * B[4] + B[6] * B[7];
        const n1 = B[0] * B[0] + B[3] * B[3] + B[6] * B[6], n2 = B[1] * B[1] + B[4] * B[4] + B[7] * B[7];
        const e = (dot * dot) / (n1 * n2) + ((n1 - n2) / (n1 + n2)) ** 2;
        sum += Number.isFinite(e) ? Math.min(e, 0.3) : 0.3; // one mistracked view must not decide
      }
      // When the views say little either way, prefer no tilt.
      return sum / cams.length + 0.004 * (th / 0.8) ** 2;
    };
    let best = { th: 0, ph: 0, c: cost(0, 0) };
    const untilted = best.c;
    const D = Math.PI / 180;
    for (let th = 5; th <= 60; th += 5) {
      for (let ph = 0; ph < 360; ph += 15) {
        const c = cost(th * D, ph * D);
        if (c < best.c) best = { th: th * D, ph: ph * D, c };
      }
    }
    for (let step = 4 * D; step > 0.2 * D; step /= 2) {
      for (let again = true; again; ) {
        again = false;
        for (const [dt, dp] of [[step, 0], [-step, 0], [0, 2 * step], [0, -2 * step]]) {
          const th = Math.min(62 * D, Math.max(0, best.th + dt)), ph = best.ph + dp;
          const c = cost(th, ph);
          if (c < best.c - 1e-9) { best = { th, ph, c }; again = true; }
        }
      }
    }
    this.tilt = { degrees: best.th / D, towards: best.ph / D, fit: best.c, before: untilted };
    // A tilt that barely fits better than none is noise, and acting on it would bend the page for nothing.
    if (best.c > 0.6 * untilted) return centre;
    return flat(best.th, best.ph);
  }

  /**
   * Stitch the page. Returns { canvas, views, parts } or null when nothing
   * has been kept yet. `turn` rotates the result (radians); `turns` (a Map
   * of part -> radians) does so part by part, since parts that could not be
   * joined each lie their own way. `areas` in the result says where each
   * part ended up in the picture.
   */
  async render({ maxSide = 4096, maxArea = 8e6, turn = 0, turns = null, main = false } = {}) {
    if (this.linked !== this.leanAt) this._learnLean();
    const ready = this.views.filter((v) => v.pic && v.pic.blob && v.pic.H);
    if (!ready.length) return null;
    const byPart = new Map();
    for (const v of ready) { if (!byPart.has(v.part)) byPart.set(v.part, []); byPart.get(v.part).push(v); }
    // Biggest part first; lone views of a part that never grew are left out when there is something better.
    let parts = [...byPart.values()].sort((p, q) => q.length - p.length);
    if (parts[0].length >= 3) parts = parts.filter((p) => p.length >= 2);
    // Lay each part out, one below the other.
    const placed = [];
    let width = 0, height = 0;
    for (const views of parts) {
      const id = views[0].part;
      const angle = turns && turns.has(id) ? turns.get(id) : turn;
      const R = [Math.cos(angle), -Math.sin(angle), 0, Math.sin(angle), Math.cos(angle), 0, 0, 0, 1];
      // Views placed by this version already lie flat; a scan saved by an earlier one is flattened here.
      const L = mul(R, views.some((v) => v.legacy) ? this._flatten(views) : I3);
      // Every picture kept for these views (or, for a quick draft, only each view's main one).
      const items = [];
      for (const v of views) {
        for (const pic of main || !v.pics ? [v.pic] : v.pics) if (pic && pic.blob && pic.H) items.push({ v, pic, T: mul(L, pic.H) });
      }
      // Draw at about the pictures' own size.
      const sizes = items.map(({ pic, T }) => Math.sqrt(areaScale(T, pic.w / 2, pic.h / 2))).sort((p, q) => p - q);
      const k = 1 / sizes[sizes.length >> 1];
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const it of items) {
        it.T = mul([k, 0, 0, 0, k, 0, 0, 0, 1], it.T);
        // A view that reaches the horizon of the flattened page cannot be drawn.
        const depth = [[0, 0], [it.pic.w, 0], [it.pic.w, it.pic.h], [0, it.pic.h]].map(([x, y]) => (it.T[6] * x + it.T[7] * y + it.T[8]) / (it.T[6] * it.pic.w / 2 + it.T[7] * it.pic.h / 2 + it.T[8]));
        if (!(Math.min(...depth) > 0.2) || !Number.isFinite(k)) { it.skip = true; continue; }
        it.box = boxOf(it.T, it.pic.w, it.pic.h);
        // A view stretched absurdly is a tracking mistake: leave it out.
        if ((it.box.x1 - it.box.x0) * (it.box.y1 - it.box.y0) > 9 * it.pic.w * it.pic.h) { it.skip = true; continue; }
        x0 = Math.min(x0, it.box.x0); x1 = Math.max(x1, it.box.x1);
        y0 = Math.min(y0, it.box.y0); y1 = Math.max(y1, it.box.y1);
      }
      const kept = items.filter((it) => !it.skip);
      if (!kept.length) continue;
      placed.push({ id, items: kept, x0, y0, top: height, w: x1 - x0, h: y1 - y0 });
      width = Math.max(width, x1 - x0);
      height += y1 - y0 + 40;
    }
    if (!placed.length) return null;
    height -= 40;
    const S = Math.min(1, maxSide / width, maxSide / height, Math.sqrt(maxArea / (width * height)));
    if (!(S > 0) || !Number.isFinite(width * height)) throw new Error('the views could not be laid out');
    const out = document.createElement('canvas');
    const W = (out.width = Math.max(1, Math.round(width * S)));
    const Hh = (out.height = Math.max(1, Math.round(height * S)));
    const ctx = out.getContext('2d');
    if (!ctx) throw new Error(`no room for a picture of ${W} x ${Hh}`);
    const scratch = document.createElement('canvas');
    const load = async (pic) => {
      const bitmap = await createImageBitmap(pic.blob);
      scratch.width = pic.w;
      scratch.height = pic.h;
      const sctx = scratch.getContext('2d', { willReadFrequently: true });
      sctx.drawImage(bitmap, 0, 0);
      bitmap.close();
      return sctx.getImageData(0, 0, pic.w, pic.h);
    };
    // Every spot of the page is seen by several views, and they are not
    // equally good there: one was moving, one was out of focus on that side,
    // one has the spot at its dim rim. So each view is weighed spot by spot
    // by how crisp it is there, and the crispest takes nearly all of the say.
    // First pass: add up the weights. Second pass: draw each view by its
    // share of them.
    const qw = Math.ceil(W / COARSE) + 1, qh = Math.ceil(Hh / COARSE) + 1;
    const total = new Float64Array(qw * qh);
    const items = [];
    let failed = 0;
    for (const part of placed) {
      for (const it of part.items) {
        try {
          const { pic, T, box } = it;
          if (!pic.focus) pic.focus = focusMap(await load(pic));
          // Into the page picture's pixels: scale, then shift so this part sits at its place.
          const ox = -part.x0, oy = -part.y0 + part.top;
          const M = mul([S, 0, S * ox, 0, S, S * oy, 0, 0, 1], T);
          const bx = COARSE * Math.max(0, Math.floor((S * (box.x0 + ox)) / COARSE) - 1), by = COARSE * Math.max(0, Math.floor((S * (box.y0 + oy)) / COARSE) - 1);
          const cw = Math.min(qw - bx / COARSE, Math.ceil((S * (box.x1 + ox)) / COARSE) + 1 - bx / COARSE), ch = Math.min(qh - by / COARSE, Math.ceil((S * (box.y1 + oy)) / COARSE) + 1 - by / COARSE);
          if (cw < 2 || ch < 2) continue;
          it.M = mul([1, 0, -bx, 0, 1, -by, 0, 0, 1], M);
          it.at = { bx, by, cw, ch };
          // A view that had to be enlarged is that much less crisp on the page.
          it.gain = 1 / Math.max(0.05, Math.sqrt(areaScale(M, pic.w / 2, pic.h / 2)));
          const weight = this._weigh(it);
          for (let y = 0, i = 0; y < ch; y++) {
            for (let x = 0, o = (by / COARSE + y) * qw + bx / COARSE; x < cw; x++, i++, o++) total[o] += weight[i];
          }
          items.push(it);
        } catch (err) {
          // One view that cannot be drawn must not cost the whole page.
          failed++;
          this.lastError = describe(err);
        }
      }
    }
    // A picture that is bettered everywhere it reaches adds nothing: leave it
    // out (and take its weight back out), which saves opening it at all.
    const used = [];
    for (const it of items) {
      const { bx, by, cw, ch } = it.at;
      const weight = this._weigh(it);
      let most = 0;
      for (let y = 0, i = 0; y < ch; y++) {
        for (let x = 0, o = (by / COARSE + y) * qw + bx / COARSE; x < cw; x++, i++, o++) {
          if (weight[i] > most * total[o]) most = weight[i] / total[o];
        }
      }
      if (most >= 0.12) { used.push(it); continue; }
      for (let y = 0, i = 0; y < ch; y++) {
        for (let x = 0, o = (by / COARSE + y) * qw + bx / COARSE; x < cw; x++, i++, o++) total[o] = Math.max(0, total[o] - weight[i]);
      }
    }
    const SCALE = 240; // shares are added up in whole steps of 1/240
    const sum = new Uint16Array(W * Hh); // brightness x share
    const cover = new Uint8Array(W * Hh); // share so far
    let count = 0;
    for (const it of used) {
      try {
        const { bx, by, cw, ch } = it.at;
        const weight = this._weigh(it);
        for (let y = 0, i = 0; y < ch; y++) {
          for (let x = 0, o = (by / COARSE + y) * qw + bx / COARSE; x < cw; x++, i++, o++) weight[i] = total[o] > 0 ? weight[i] / total[o] : 0;
        }
        const share = enlarge(Float32Array.from(weight), cw, ch, COARSE);
        const bw = Math.min(W - bx, cw * COARSE), bh = Math.min(Hh - by, ch * COARSE);
        const grey = warpGrey(await load(it.pic), it.M, bw, bh);
        for (let y = 0; y < bh; y++) {
          let o = (by + y) * W + bx, i = y * cw * COARSE, g = y * bw;
          for (let x = 0; x < bw; x++, o++, i++, g++) {
            const a = (share[i] * SCALE + 0.5) | 0;
            if (!a) continue;
            const c = cover[o] + a;
            if (c > 255) continue;
            cover[o] = c;
            sum[o] += grey[g] * a;
          }
        }
        count++;
      } catch (err) {
        failed++;
        this.lastError = describe(err);
      }
    }
    release(scratch);
    if (!count) { release(out); throw new Error(`none of the views could be drawn (${this.lastError || 'unknown reason'})`); }
    // Onto the canvas, a band at a time (a second full-size copy would not fit on a phone).
    const BAND = 256;
    const band = ctx.createImageData(W, Math.min(BAND, Hh));
    for (let top = 0; top < Hh; top += BAND) {
      const rows = Math.min(BAND, Hh - top);
      const d = band.data;
      for (let i = 0, o = top * W, p = 0; i < rows * W; i++, o++, p += 4) {
        const c = cover[o];
        const v = c >= SCALE ? sum[o] / c : (sum[o] + (SCALE - c) * BACKGROUND) / SCALE;
        d[p] = d[p + 1] = d[p + 2] = v;
        d[p + 3] = 255;
      }
      ctx.putImageData(band, 0, top, 0, 0, W, rows);
    }
    const areas = placed.map((p) => ({ part: p.id, x: 0, y: Math.round(S * p.top), w: Math.min(out.width, Math.round(S * p.w)), h: Math.min(out.height - Math.round(S * p.top), Math.round(S * p.h)) }));
    return { canvas: out, views: count, pictures: items.length, parts: placed.length, failed, areas };
  }

  /** How much say a view has at each spot of its place in the page picture (on the coarse grid). */
  _weigh(it) {
    const f = it.pic.focus;
    const { cw, ch } = it.at;
    // Focus squares -> picture pixels -> page pixels -> coarse grid, each counted from pixel centres.
    const up = [f.cell, 0, f.cell / 2 - 0.5, 0, f.cellY, f.cellY / 2 - 0.5, 0, 0, 1];
    const down = [1 / COARSE, 0, 0.5 / COARSE - 0.5, 0, 1 / COARSE, 0.5 / COARSE - 0.5, 0, 0, 1];
    const field = warpField(f, mul(down, mul(it.M, up)), cw, ch);
    const power = this.tune.decisive || DECISIVE;
    const weight = new Float64Array(field.length); // the powers run far beyond what a 32-bit number holds
    for (let i = 0; i < weight.length; i++) weight[i] = ((field[i] * it.gain) / 32) ** power;
    return weight;
  }
}

function boxOf(T, w, h) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of [[0, 0], [w, 0], [w, h], [0, h]]) {
    const [gx, gy] = applyH(T, x, y);
    x0 = Math.min(x0, gx); x1 = Math.max(x1, gx);
    y0 = Math.min(y0, gy); y1 = Math.max(y1, gy);
  }
  return { x0, y0, x1, y1 };
}

