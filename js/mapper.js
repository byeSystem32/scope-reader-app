// The persistent spatial map.
//
// Every frame from the scope is located on one shared 2D "surface" coordinate
// system by matching its visual landmarks against stored keyframes. Because the
// keyframes (landmark positions + descriptors) are saved, a later pass over the
// same text lands on the same coordinates, so repeated scans reinforce the same
// words instead of producing duplicates.

import { matchDescriptors, hamming } from './vision.js';
import { IDENT, apply, compose, invert, rotation, scaleOf, angleOf, angleDiff, ransacSimilarity, fitSimilarity, spreadOf } from './geom.js';

const MIN_FEATURES = 30; // a frame needs this many landmarks to be usable
const PROPOSE_INLIERS = 8; // appearance-only matches needed to propose an alignment
const MIN_INLIERS = 14; // verified landmarks needed to consider it at all
const CELL = 8; // grid cell for landmark lookups, px
const TWIN_RADIUS = 4; // a landmark's twin must be within this many px of where the alignment predicts
const TWIN_BITS = 64; // ...and differ in at most this many of its 256 descriptor bits
// What it takes to believe a frame's location. "support" is the share of the
// landmarks that should be common to frame and keyframe which really agree;
// "spread" is how wide an area they cover (fraction of the frame's short side).
// Tuned on simulated sweeps; real footage may want these loosened or tightened.
// In simulated sweeps true locations score 0.27-0.66 support, coincidental ones ~0.12.
const STRONG = { inliers: 40, support: 0.25, spread: 0.1 }; // trusted outright, may extend the map
const WEAK = { inliers: 30, support: 0.2, spread: 0.08 }; // trusted only right beside the previous frame
const CERTAIN = { inliers: 60, support: 0.4, shared: 0.4 }; // trusted even when it is a jump elsewhere on the map ("shared" = part of the frame the two views have in common)
const MAX_KEYFRAMES = 800;

export class SpatialMap {
  constructor() {
    this.reset();
  }

  reset() {
    this.keyframes = [];
    this.nextId = 1;
    this.islands = 0;
    this.phi = 0; // rotation that turns map coordinates into upright-text coordinates
    this.orientLocked = false;
    this.lastGood = null; // { pose, w, h } of the last located frame
    this.lostFrames = 0;
    this.checkedSinceLost = 0;
    this.cursor = 0;
    this.weakStreak = 0;
    this.merges = 0;
    this.mergeCursor = 0;
  }

  /** How many separate, not-yet-connected patches the map has. */
  patches() {
    return this.keyframes.length ? 1 + this.islands - this.merges : 0;
  }

  /**
   * While following one patch, keep checking whether the view also matches a
   * different patch. If it does, the two are the same surface: slide one onto
   * the other so they become a single patch. Returns { from, to, X } where X
   * maps the absorbed patch's coordinates into the surviving one's.
   */
  _tryMerge(feat, w, h, pose, island, budget) {
    const others = this.keyframes.filter((k) => k.island !== island);
    if (!others.length) return null;
    for (let i = 0; i < Math.min(budget, others.length); i++) {
      const kf = others[(this.mergeCursor + i) % others.length];
      const r = this._match(feat, w, h, kf);
      // Joining patches rearranges the map, so only do it on overwhelming evidence.
      if (!r || r.count < CERTAIN.inliers || r.support < CERTAIN.support || r.overlap < CERTAIN.shared * feat.n || r.sdMax < STRONG.spread || r.sdMin < 0.03) continue;
      // The frame's pose in the other patch, and the transform between patches.
      const there = compose(kf.pose, r.T);
      let from = island, to = kf.island;
      let X = compose(there, invert(pose)); // this patch -> other patch
      if (to > from) { [from, to] = [to, from]; X = invert(X); } // the older patch survives
      for (const k of this.keyframes) {
        if (k.island !== from) continue;
        k.pose = compose(X, k.pose);
        k.center = apply(k.pose, k.w / 2, k.h / 2);
        k.island = to;
      }
      this.merges++;
      this.mergeCursor = 0;
      return { from, to, X };
    }
    this.mergeCursor = (this.mergeCursor + budget) % others.length;
    return null;
  }

  /** Map coords -> upright coords (text reads left-to-right, top-to-bottom). */
  upright() {
    return rotation(this.phi);
  }

  _addKeyframe(feat, w, h, pose, island) {
    const kf = { id: this.nextId++, pose, w, h, n: feat.n, pts: feat.pts, desc: feat.desc, island };
    kf.center = apply(pose, w / 2, h / 2);
    this.keyframes.push(kf);
    return kf;
  }

  /** Keyframe landmarks bucketed on a coarse grid, for "what is near here?" lookups. */
  _grid(kf) {
    if (!kf._grid) {
      const grid = new Map();
      for (let j = 0; j < kf.n; j++) {
        const key = Math.floor(kf.pts[2 * j] / CELL) + 4096 * Math.floor(kf.pts[2 * j + 1] / CELL);
        const cell = grid.get(key);
        if (cell) cell.push(j); else grid.set(key, [j]);
      }
      Object.defineProperty(kf, '_grid', { value: grid, enumerable: false });
    }
    return kf._grid;
  }

  /**
   * Does this frame show the same surface as this keyframe, and if so how do
   * the two line up?
   *   1. Propose: match landmarks by appearance alone and find the alignment
   *      most of them agree on.
   *   2. Verify: under that alignment every shared landmark has a predicted
   *      position. Count the frame's landmarks that really find their twin
   *      there. A true alignment is confirmed all over the shared area; a
   *      coincidental one (a repeated word) only where the coincidence is.
   */
  _match(feat, w, h, kf) {
    const m = matchDescriptors(feat.desc, feat.n, kf.desc, kf.n);
    if (m.length < PROPOSE_INLIERS) return null;
    const src = new Float32Array(2 * m.length);
    const dst = new Float32Array(2 * m.length);
    for (let i = 0; i < m.length; i++) {
      const [a, b] = m[i];
      src[2 * i] = feat.pts[2 * a];
      src[2 * i + 1] = feat.pts[2 * a + 1];
      dst[2 * i] = kf.pts[2 * b];
      dst[2 * i + 1] = kf.pts[2 * b + 1];
    }
    const proposal = ransacSimilarity(src, dst, m.length, { thresh: 3.5 });
    if (!proposal || proposal.count < PROPOSE_INLIERS) return null;

    const grid = this._grid(kf);
    let T = proposal.T;
    let result = null;
    for (let pass = 0; pass < 2; pass++) {
      const from = [], to = [];
      let overlap = 0;
      for (let i = 0; i < feat.n; i++) {
        const fx = feat.pts[2 * i], fy = feat.pts[2 * i + 1];
        const x = T[0] * fx - T[1] * fy + T[2];
        const y = T[1] * fx + T[0] * fy + T[3];
        if (x < 0 || y < 0 || x > kf.w || y > kf.h) continue;
        overlap++;
        const gx = Math.floor(x / CELL), gy = Math.floor(y / CELL);
        let best = TWIN_BITS + 1, bestJ = -1;
        for (let cy = gy - 1; cy <= gy + 1; cy++) {
          for (let cx = gx - 1; cx <= gx + 1; cx++) {
            const cell = grid.get(cx + 4096 * cy);
            if (!cell) continue;
            for (const j of cell) {
              const dx = kf.pts[2 * j] - x, dy = kf.pts[2 * j + 1] - y;
              if (dx * dx + dy * dy > TWIN_RADIUS * TWIN_RADIUS) continue;
              const d = hamming(feat.desc, i, kf.desc, j);
              if (d < best) { best = d; bestJ = j; }
            }
          }
        }
        if (bestJ >= 0) { from.push(fx, fy); to.push(kf.pts[2 * bestJ], kf.pts[2 * bestJ + 1]); }
      }
      const count = from.length / 2;
      if (count < MIN_INLIERS) return null;
      const idx = Array.from({ length: count }, (_, i) => i);
      const refined = fitSimilarity(from, to, idx);
      if (!refined) return null;
      const spread = spreadOf(from, idx);
      result = {
        T: refined, count, matches: m.length, overlap, support: count / Math.max(1, overlap),
        sdMin: spread.sdMin / Math.min(w, h), sdMax: spread.sdMax / Math.min(w, h),
      };
      T = refined;
    }
    return result;
  }

  /** Keyframes ordered by how likely they are to overlap the current view. */
  _order() {
    const kfs = this.keyframes.slice();
    if (this.lastGood) {
      const [cx, cy] = apply(this.lastGood.pose, this.lastGood.w / 2, this.lastGood.h / 2);
      const d = (k) => (k.center[0] - cx) ** 2 + (k.center[1] - cy) ** 2;
      kfs.sort((p, q) => d(p) - d(q));
    } else {
      kfs.reverse();
    }
    return kfs;
  }

  /** Is this pose a believable next step from the last located frame? */
  _plausible(pose, w, h, needConfirmed = false) {
    if (!this.lastGood || this.lostFrames > 3) return false;
    if (needConfirmed && this.lastGood.tentative) return false;
    const last = this.lastGood.pose;
    const a = apply(pose, w / 2, h / 2);
    const b = apply(last, this.lastGood.w / 2, this.lastGood.h / 2);
    const s = scaleOf(last);
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) > 0.75 * Math.min(w, h) * s) return false;
    const ratio = scaleOf(pose) / s;
    if (ratio > 1.33 || ratio < 0.75) return false;
    return Math.abs(angleDiff(angleOf(pose), angleOf(last))) < 0.4;
  }

  _needsKeyframe(pose, w, h) {
    if (this.keyframes.length >= MAX_KEYFRAMES) return false;
    const [cx, cy] = apply(pose, w / 2, h / 2);
    let near = null;
    let best = Infinity;
    for (const k of this.keyframes) {
      const d = (k.center[0] - cx) ** 2 + (k.center[1] - cy) ** 2;
      if (d < best) { best = d; near = k; }
    }
    const s = scaleOf(pose);
    const size = Math.min(w, h) * s;
    if (Math.sqrt(best) > 0.25 * size) return true;
    const ratio = s / scaleOf(near.pose);
    if (ratio > 1.3 || ratio < 0.77) return true;
    return Math.abs(angleDiff(angleOf(pose), angleOf(near.pose))) > 0.35;
  }

  /** Bounds of everything mapped so far, in upright coordinates. */
  bounds() {
    const U = this.upright();
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const k of this.keyframes) {
      const T = compose(U, k.pose);
      for (const [x, y] of [[0, 0], [k.w, 0], [k.w, k.h], [0, k.h]]) {
        const [gx, gy] = apply(T, x, y);
        if (gx < x0) x0 = gx; if (gx > x1) x1 = gx;
        if (gy < y0) y0 = gy; if (gy > y1) y1 = gy;
      }
    }
    return { x0, y0, x1, y1 };
  }

  /**
   * The view shares nothing with the map (a separate photo, or the scope jumped
   * to unseen text). Start a detached patch below everything mapped so far and
   * keep reading; its words appear as a separate block of text.
   */
  _startIsland(feat, w, h) {
    const b = this.bounds();
    const ref = this.lastGood ? this.lastGood.pose : IDENT;
    const lin = [ref[0], ref[1], 0, 0];
    const s = scaleOf(lin);
    const half = 0.75 * Math.max(w, h) * s;
    const target = apply(rotation(-this.phi), b.x0 + half, b.y1 + 2 * h * s + half);
    const c = apply(lin, w / 2, h / 2);
    const pose = [lin[0], lin[1], target[0] - c[0], target[1] - c[1]];
    this.islands++;
    return this._addKeyframe(feat, w, h, pose, this.islands);
  }

  /**
   * Locate a frame on the map, extending the map when the frame reaches new
   * territory. Returns { pose, inliers, created, island } or null when lost.
   *   budget      - how many extra keyframes may be searched this frame when lost
   *   islandAfter - consecutive lost frames before starting a detached patch
   */
  localize(feat, w, h, { budget = 6, islandAfter = 25, mergeBudget = 2, still = false } = {}) {
    if (feat.n < MIN_FEATURES) return null;

    if (!this.keyframes.length) {
      this._addKeyframe(feat, w, h, IDENT, 0);
      this.lastGood = { pose: IDENT, w, h };
      return { pose: IDENT, inliers: feat.n, created: true, island: false, islandId: 0 };
    }

    const order = this._order();
    // Text looks like itself: the same letters and words recur, so a handful of
    // agreeing landmarks can point at the wrong place. A match is "strong" when
    // a good share of the landmarks that should be shared really agree, over an
    // area and not just one word. Anything weaker is only believed when it puts
    // the frame right next to where the previous frame was.
    this.lastTried = null; // diagnostics: the best candidate seen, accepted or not
    let best = null; // best strong match
    let weak = null; // best weak-but-plausible match, a fallback
    const tryKf = (kf) => {
      const r = this._match(feat, w, h, kf);
      if (!r) return;
      r.kf = kf;
      r.pose = compose(kf.pose, r.T);
      r.strong = r.count >= STRONG.inliers && r.support >= STRONG.support && r.sdMax >= STRONG.spread && r.sdMin >= 0.03;
      if (!this.lastTried || r.count > this.lastTried.count) this.lastTried = { count: r.count, matches: r.matches, overlap: r.overlap, support: r.support, sdMin: r.sdMin, sdMax: r.sdMax, strong: r.strong, plausible: this._plausible(r.pose, w, h) };
      if (r.strong) {
        if (!best || r.count > best.count) best = r;
      } else if (r.count >= WEAK.inliers && r.support >= WEAK.support && r.sdMax >= WEAK.spread && this._plausible(r.pose, w, h, true)) {
        if (!weak || r.count > weak.count) weak = r;
      }
    };

    const nTrack = Math.min(4, order.length);
    for (let i = 0; i < nTrack; i++) {
      tryKf(order[i]);
      if (best && best.count >= 60) break;
    }
    if (!best) {
      // Nothing convincing nearby: look further afield before settling.
      const rest = order.length - nTrack;
      const m = Math.min(budget, rest);
      for (let i = 0; i < m; i++) {
        tryKf(order[nTrack + ((this.cursor + i) % rest)]);
        if (best && best.count >= 40) break;
      }
      this.cursor = best || !rest ? 0 : (this.cursor + m) % rest;
      this.checkedSinceLost += nTrack + m;
    }
    // A weak match may bridge a frame or two, never carry the tracking on its own.
    if (!best && weak && this.weakStreak < 2) {
      best = weak;
      this.weakStreak++;
    } else if (best) {
      this.weakStreak = 0;
    }

    // A strong match that lands far from the previous frame is a jump. Text can
    // genuinely resemble other text, so unless the evidence is overwhelming a
    // jump is only pencilled in: followed for one frame, but nothing is read
    // from it or added to the map until the next frame agrees.
    let tentative = false;
    if (best && best.strong && !this._plausible(best.pose, w, h)) {
      const certain = best.count >= CERTAIN.inliers && best.support >= CERTAIN.support && best.overlap >= CERTAIN.shared * feat.n;
      if (!certain) {
        if (still) { if (best.support < 0.3) best = null; } // a lone photo has no next frame to confirm it
        else tentative = true;
      }
    }

    if (best) {
      let pose = best.pose;
      let islandId = best.kf.island;
      let merge = null;
      if (best.strong && !tentative && this.patches() > 1) {
        merge = this._tryMerge(feat, w, h, pose, islandId, mergeBudget);
        if (merge && merge.from === islandId) {
          pose = compose(merge.X, pose);
          islandId = merge.to;
        }
      }
      this.lastGood = { pose, w, h, tentative };
      this.lostFrames = 0;
      this.checkedSinceLost = 0;
      let created = false;
      // Only a strong, settled match may extend the map: a keyframe in the
      // wrong place would mislead every frame after it.
      if (best.strong && !tentative && this._needsKeyframe(pose, w, h)) {
        this._addKeyframe(feat, w, h, pose, islandId);
        created = true;
      }
      return {
        pose, inliers: best.count, created, island: false, islandId, merge, tentative,
        diag: { count: best.count, matches: best.matches, overlap: best.overlap, support: best.support, sdMin: best.sdMin, sdMax: best.sdMax, kf: best.kf.id, strong: best.strong },
      };
    }

    this.lostFrames++;
    if (this.lostFrames >= islandAfter && this.checkedSinceLost >= this.keyframes.length) {
      const kf = this._startIsland(feat, w, h);
      this.lastGood = { pose: kf.pose, w, h };
      this.lostFrames = 0;
      this.checkedSinceLost = 0;
      return { pose: kf.pose, inliers: feat.n, created: true, island: true, islandId: kf.island };
    }
    return null;
  }

  serialize() {
    return {
      nextId: this.nextId,
      islands: this.islands,
      merges: this.merges,
      phi: this.phi,
      orientLocked: this.orientLocked,
      keyframes: this.keyframes.map((k) => ({
        id: k.id, pose: k.pose, w: k.w, h: k.h, n: k.n, pts: k.pts, desc: k.desc, island: k.island,
      })),
    };
  }

  restore(data) {
    this.reset();
    if (!data) return;
    this.nextId = data.nextId;
    this.islands = data.islands || 0;
    this.merges = data.merges || 0;
    this.phi = data.phi || 0;
    this.orientLocked = !!data.orientLocked;
    this.keyframes = data.keyframes.map((k) => ({ ...k, center: apply(k.pose, k.w / 2, k.h / 2) }));
  }
}
