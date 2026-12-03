// 2D similarity transforms (rotation + uniform scale + translation).
// Stored as [a, b, tx, ty]:   x' = a*x - b*y + tx,   y' = b*x + a*y + ty

export const IDENT = [1, 0, 0, 0];

export function apply(T, x, y) {
  return [T[0] * x - T[1] * y + T[2], T[1] * x + T[0] * y + T[3]];
}

/** compose(A, B): apply B first, then A. */
export function compose(A, B) {
  return [
    A[0] * B[0] - A[1] * B[1],
    A[1] * B[0] + A[0] * B[1],
    A[0] * B[2] - A[1] * B[3] + A[2],
    A[1] * B[2] + A[0] * B[3] + A[3],
  ];
}

export function invert(T) {
  const d = T[0] * T[0] + T[1] * T[1];
  const a = T[0] / d;
  const b = -T[1] / d;
  return [a, b, -(a * T[2] - b * T[3]), -(b * T[2] + a * T[3])];
}

export const scaleOf = (T) => Math.hypot(T[0], T[1]);
export const angleOf = (T) => Math.atan2(T[1], T[0]);
export const rotation = (phi) => [Math.cos(phi), Math.sin(phi), 0, 0];
export const scaling = (s) => [s, 0, 0, 0];

export function angleDiff(a, b) {
  let d = a - b;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return d;
}

/** Least-squares similarity mapping src -> dst over the selected point pairs. */
export function fitSimilarity(src, dst, idx) {
  const n = idx.length;
  let px = 0, py = 0, qx = 0, qy = 0;
  for (const i of idx) {
    px += src[2 * i]; py += src[2 * i + 1];
    qx += dst[2 * i]; qy += dst[2 * i + 1];
  }
  px /= n; py /= n; qx /= n; qy /= n;
  let sa = 0, sb = 0, sd = 0;
  for (const i of idx) {
    const ux = src[2 * i] - px, uy = src[2 * i + 1] - py;
    const vx = dst[2 * i] - qx, vy = dst[2 * i + 1] - qy;
    sa += vx * ux + vy * uy;
    sb += vy * ux - vx * uy;
    sd += ux * ux + uy * uy;
  }
  if (sd < 1e-9) return null;
  const a = sa / sd, b = sb / sd;
  return [a, b, qx - (a * px - b * py), qy - (b * px + a * py)];
}

function mulberry32(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Robustly estimate the similarity that maps src points onto dst points.
 * src/dst are interleaved [x0, y0, x1, y1, ...] arrays holding n pairs.
 * Returns { T, count, inliers } or null.
 */
export function ransacSimilarity(src, dst, n, opts = {}) {
  const { iters = 300, thresh = 3, minScale = 0.4, maxScale = 2.5 } = opts;
  if (n < 3) return null;
  const rand = mulberry32(n * 7919 + 17);
  const t2 = thresh * thresh;
  let bestCount = 0;
  let bestT = null;

  for (let it = 0; it < iters; it++) {
    const i = (rand() * n) | 0;
    let j = (rand() * (n - 1)) | 0;
    if (j >= i) j++;
    const T = fitSimilarity(src, dst, [i, j]);
    if (!T) continue;
    const s = scaleOf(T);
    if (s < minScale || s > maxScale) continue;
    let count = 0;
    for (let k = 0; k < n; k++) {
      const x = T[0] * src[2 * k] - T[1] * src[2 * k + 1] + T[2] - dst[2 * k];
      const y = T[1] * src[2 * k] + T[0] * src[2 * k + 1] + T[3] - dst[2 * k + 1];
      if (x * x + y * y < t2) count++;
    }
    if (count > bestCount) {
      bestCount = count;
      bestT = T;
      if (count > 0.8 * n) break;
    }
  }
  if (!bestT) return null;

  // Refine on the consensus set (twice, so the set can grow once).
  let T = bestT;
  let idx = [];
  for (let pass = 0; pass < 2; pass++) {
    idx = [];
    for (let k = 0; k < n; k++) {
      const x = T[0] * src[2 * k] - T[1] * src[2 * k + 1] + T[2] - dst[2 * k];
      const y = T[1] * src[2 * k] + T[0] * src[2 * k + 1] + T[3] - dst[2 * k + 1];
      if (x * x + y * y < t2) idx.push(k);
    }
    if (idx.length < 3) return null;
    const R = fitSimilarity(src, dst, idx);
    if (!R) return null;
    T = R;
  }
  return { T, count: idx.length, inliers: idx, ...spreadOf(src, idx) };
}

/**
 * How widely a set of points is spread, along its widest and narrowest
 * directions (standard deviations). Matches bunched on one word are weak
 * evidence (the same word may appear elsewhere); matches spread over an area
 * are strong.
 */
export function spreadOf(src, idx) {
  let mx = 0, my = 0;
  for (const k of idx) { mx += src[2 * k]; my += src[2 * k + 1]; }
  mx /= idx.length; my /= idx.length;
  let sxx = 0, syy = 0, sxy = 0;
  for (const k of idx) {
    const dx = src[2 * k] - mx, dy = src[2 * k + 1] - my;
    sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
  }
  sxx /= idx.length; syy /= idx.length; sxy /= idx.length;
  const tr = sxx + syy;
  const disc = Math.sqrt(Math.max(0, (sxx - syy) ** 2 / 4 + sxy * sxy));
  return {
    sdMax: Math.sqrt(Math.max(0, tr / 2 + disc)),
    sdMin: Math.sqrt(Math.max(0, tr / 2 - disc)),
  };
}
