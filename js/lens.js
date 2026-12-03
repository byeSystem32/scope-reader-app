// Lens bend. A borescope's tiny wide lens magnifies the middle of the view
// more than the rim, so straight lines of print come out bowed. That matters
// far more to the map than to the eye: the same patch of paper changes shape
// as it crosses the view, and frames stop agreeing on where things are.
//
// The bend is modelled with one number k: a point at distance r from the
// centre of the picture really belongs at r * (1 + k * (r/R)^2), where R is
// the centre-to-corner distance. k = 0 is a perfect lens; positive k is the
// usual bowed-outward ("barrel") look.
//
// k is learned from the pictures themselves (LensLearner below): when the
// scope moves across flat paper, landmarks seen in two frames must be related
// by one shift/turn/zoom. Only the right k makes that true for all of them.

import { matchDescriptors } from './vision.js';
import { ransacSimilarity } from './geom.js';

const STORE = 'scope-lens';
const K_MIN = -0.15, K_MAX = 0.6, K_STEP = 0.025;
const KS = [];
for (let k = K_MIN; k <= K_MAX + 1e-9; k += K_STEP) KS.push(+k.toFixed(3));

export function savedLens() {
  try {
    const v = JSON.parse(localStorage.getItem(STORE) || 'null');
    return v && Number.isFinite(v.k) && v.k >= K_MIN && v.k <= K_MAX ? v.k : 0;
  } catch {
    return 0;
  }
}

export function saveLens(k) {
  try {
    localStorage.setItem(STORE, JSON.stringify({ k }));
  } catch { /* private mode: the value is simply learned again next time */ }
}

/**
 * The geometry of straightening a w x h picture for bend k.
 * The straightened picture has the same size; it is scaled so that it is
 * covered completely by the original (a little of the rim is cropped).
 *   toBent(x, y)  - straightened position -> position in the original
 */
export function lensGeometry(k, w, h) {
  const cx = w / 2, cy = h / 2;
  const R = Math.hypot(cx, cy);
  const rim = Math.min(cx, cy) / R;
  const s = 1 / (1 + k * (k > 0 ? rim * rim : 1));
  // ratio[i] = (distance in the original) / (distance when straightened),
  // tabulated over straightened distance 0..R.
  const N = 1024;
  const ratio = new Float32Array(N + 1);
  let d = 0;
  for (let i = 0; i <= N; i++) {
    const u = i / N;
    // Solve d * (1 + k d^2) * s = u for d (Newton, starting from the last answer).
    for (let it = 0; it < 8; it++) {
      const f = d * (1 + k * d * d) * s - u;
      d -= f / ((1 + 3 * k * d * d) * s);
    }
    ratio[i] = u > 0 ? d / u : 1 / s;
  }
  const toBent = (x, y) => {
    const dx = x - cx, dy = y - cy;
    const t = Math.min(N - 1e-3, (Math.hypot(dx, dy) / R) * N);
    const i = t | 0;
    const q = ratio[i] + (ratio[i + 1] - ratio[i]) * (t - i);
    return [cx + dx * q, cy + dy * q];
  };
  return { toBent, ratio, N, R, cx, cy };
}

/** Learns the bend from pairs of frames as the scope moves. */
export class LensLearner {
  constructor() {
    this.votes = new Float32Array(KS.length);
    this.pairs = 0;
    this.weight = 0;
    this.ref = null;
    this.tick = 0;
    this.geometry = null;
  }

  /**
   * Offer a frame's landmarks (found on a picture straightened with `k`).
   * Returns true when a new pair of frames was weighed.
   */
  offer(feat, w, h, k) {
    if (feat.n < 80 || this.pairs >= 400) return false;
    if (++this.tick % 2) return false;
    // Work in the original picture's coordinates, measured from its centre in units of R.
    const g = this.geometry && this.geometry.key === `${k}:${w}:${h}` ? this.geometry : (this.geometry = { key: `${k}:${w}:${h}`, ...lensGeometry(k, w, h) });
    const pts = new Float32Array(2 * feat.n);
    for (let i = 0; i < feat.n; i++) {
      const [x, y] = k ? g.toBent(feat.pts[2 * i], feat.pts[2 * i + 1]) : [feat.pts[2 * i], feat.pts[2 * i + 1]];
      pts[2 * i] = (x - g.cx) / g.R;
      pts[2 * i + 1] = (y - g.cy) / g.R;
    }
    const cur = { pts, desc: feat.desc, n: feat.n, R: g.R };
    const ref = this.ref;
    if (!ref || ref.R !== g.R) { this.ref = cur; return false; }
    const m = matchDescriptors(ref.desc, ref.n, cur.desc, cur.n, 0.75, 60);
    if (m.length < 60) { this.ref = cur; return false; }
    const moves = m.map(([i, j]) => Math.hypot(cur.pts[2 * j] - ref.pts[2 * i], cur.pts[2 * j + 1] - ref.pts[2 * i + 1])).sort((a, b) => a - b);
    // The bend only shows when the view has moved a good way.
    if (moves[moves.length >> 1] < 0.2) return false;

    const n = m.length;
    const src = new Float32Array(2 * n);
    const dst = new Float32Array(2 * n);
    // Older pairs count for a little less each time, so a different scope is picked up eventually.
    for (let c = 0; c < KS.length; c++) this.votes[c] *= 0.985;
    this.weight = this.weight * 0.985 + 1;
    const SCALE = 400; // back to roughly pixel units, for the agreement threshold
    // (the threshold grows with k as the average landmark is pushed outward, so no k is favoured)
    for (let c = 0; c < KS.length; c++) {
      const kc = KS[c];
      for (let q = 0; q < n; q++) {
        const [i, j] = m[q];
        let x = ref.pts[2 * i], y = ref.pts[2 * i + 1];
        let f = SCALE * (1 + kc * (x * x + y * y));
        src[2 * q] = x * f; src[2 * q + 1] = y * f;
        x = cur.pts[2 * j]; y = cur.pts[2 * j + 1];
        f = SCALE * (1 + kc * (x * x + y * y));
        dst[2 * q] = x * f; dst[2 * q + 1] = y * f;
      }
      const fit = ransacSimilarity(src, dst, n, { thresh: 1.5 * (1 + kc / 3), iters: 120 });
      this.votes[c] += fit ? fit.count / n : 0;
    }
    this.pairs++;
    this.ref = cur;
    return true;
  }

  /** The best-supported bend so far: { k, margin } where margin compares it with `current`. */
  estimate(current = 0) {
    if (!this.pairs) return null;
    let best = 0;
    for (let c = 1; c < KS.length; c++) if (this.votes[c] > this.votes[best]) best = c;
    let k = KS[best];
    if (best > 0 && best < KS.length - 1) {
      // Parabola through the peak and its neighbours.
      const a = this.votes[best - 1], b = this.votes[best], c = this.votes[best + 1];
      const den = a - 2 * b + c;
      if (den < 0) k += (K_STEP * 0.5 * (a - c)) / den;
    }
    const at = Math.max(0, Math.min(KS.length - 1, Math.round((current - K_MIN) / K_STEP)));
    return { k: +k.toFixed(3), margin: this.votes[at] > 0 ? this.votes[best] / this.votes[at] : Infinity, share: this.votes[best] / this.weight };
  }
}
