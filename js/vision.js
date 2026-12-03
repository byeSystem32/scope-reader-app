// Visual landmarks: ORB keypoints + binary descriptors (via OpenCV.js) and a
// small Hamming matcher. These are the "dots in space" the map is built from.

let cv = null;
let orb = null;
let dilateKernel = null;
let keep = 700; // landmarks kept per frame
const DETECT = 1000; // landmarks detected before thinning
const CELL_SHARE = 3; // a grid cell may hold up to this many times its even share
const GRID_X = 8, GRID_Y = 6;

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error('Failed to load ' + src));
    document.head.appendChild(s);
  });
}

export const tuning = { cellShare: CELL_SHARE, keep: 700 };

/** OpenCV errors that were caught and survived, for the report. */
export const trouble = { errors: 0 };

/** How much memory OpenCV has taken from the phone so far, in MB (it never gives any back). */
export function visionMemory() {
  if (!cv) return 0;
  const m = new cv.Mat(1, 1, cv.CV_8UC1);
  try { return Math.round(m.data.buffer.byteLength / 1048576); } finally { m.delete(); }
}

/** An error as text; OpenCV reports its own as bare numbers. */
export function describe(err) {
  if (typeof err === 'number') {
    try { return `OpenCV: ${cv.exceptionFromPtr(err).msg}`; } catch { return `OpenCV error ${err}`; }
  }
  return String((err && err.message) || err);
}

export async function loadVision(maxFeatures = 700) {
  if (cv) return;
  await loadScript(new URL('../vendor/opencv/opencv.js', import.meta.url).href);
  let mod = window.cv;
  if (mod instanceof Promise) mod = await mod;
  else if (!mod.Mat) await new Promise((r) => (mod.onRuntimeInitialized = r));
  cv = mod;
  keep = maxFeatures;
  orb = new cv.ORB(DETECT);
  dilateKernel = cv.Mat.ones(5, 5, cv.CV_8U);
}

/**
 * Extract landmarks from an RGBA ImageData.
 * Returns { n, pts: Float32Array(2n), desc: Uint32Array(8n), sharp }.
 */
export function extract(imageData) {
  const src = cv.matFromImageData(imageData);
  const gray = new cv.Mat();
  const small = new cv.Mat();
  const peaks = new cv.Mat();
  const light = new cv.Mat();
  const lightFull = new cv.Mat();
  const flat = new cv.Mat();
  const lap = new cv.Mat();
  const mean = new cv.Mat();
  const std = new cv.Mat();
  const mask = new cv.Mat();
  const des = new cv.Mat();
  const kp = new cv.KeyPointVector();
  try {
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    // Flatten the lighting. A scope's LEDs light the middle of the view far
    // more than the edges, and that gradient changes how the same patch of
    // surface looks depending on where in the frame it sits, which defeats
    // matching. Estimate the illumination (brightest nearby surface, smoothed)
    // at low resolution and divide it out.
    const lw = Math.max(8, Math.round(gray.cols / 8));
    const lh = Math.max(8, Math.round(gray.rows / 8));
    cv.resize(gray, small, new cv.Size(lw, lh), 0, 0, cv.INTER_AREA);
    cv.dilate(small, peaks, dilateKernel);
    cv.GaussianBlur(peaks, light, new cv.Size(0, 0), 4);
    cv.resize(light, lightFull, new cv.Size(gray.cols, gray.rows), 0, 0, cv.INTER_LINEAR);
    cv.divide(gray, lightFull, flat, 200, -1);
    // Sharpness = how crisp the crispest edges are (a high percentile of the
    // Laplacian's magnitude). Unlike an average, this does not drop just
    // because there is less text in view.
    cv.Laplacian(flat, lap, cv.CV_64F);
    const lv = lap.data64F;
    const hist = new Uint32Array(512);
    let samples = 0;
    for (let i = 0; i < lv.length; i += 3) {
      const a = Math.abs(lv[i]);
      hist[a > 511 ? 511 : a | 0]++;
      samples++;
    }
    let sharp = 511;
    for (let acc = 0; sharp > 0; sharp--) {
      acc += hist[sharp];
      if (acc >= samples * 0.005) break;
    }

    orb.detectAndCompute(flat, mask, kp, des);
    // The strongest corners bunch up in the bright, sharp centre of the view,
    // but frames overlap each other at their edges. Keep the best few in every
    // cell of a grid so each part of the frame can be recognised again.
    const total = Math.min(kp.size(), des.rows);
    const all = new Array(total);
    for (let i = 0; i < total; i++) {
      const k = kp.get(i);
      all[i] = { i, x: k.pt.x, y: k.pt.y, r: k.response };
    }
    all.sort((a, b) => b.r - a.r);
    const cap = Math.ceil((keep / (GRID_X * GRID_Y)) * tuning.cellShare);
    const counts = new Uint16Array(GRID_X * GRID_Y);
    const chosen = [];
    for (const k of all) {
      const cx = Math.min(GRID_X - 1, Math.floor((k.x / imageData.width) * GRID_X));
      const cy = Math.min(GRID_Y - 1, Math.floor((k.y / imageData.height) * GRID_Y));
      if (counts[cy * GRID_X + cx] >= cap) continue;
      counts[cy * GRID_X + cx]++;
      chosen.push(k);
      if (chosen.length >= tuning.keep) break;
    }
    const n = chosen.length;
    const pts = new Float32Array(2 * n);
    const bytes = new Uint8Array(32 * n);
    const data = des.data;
    for (let j = 0; j < n; j++) {
      const k = chosen[j];
      pts[2 * j] = k.x;
      pts[2 * j + 1] = k.y;
      bytes.set(data.subarray(32 * k.i, 32 * k.i + 32), 32 * j);
    }
    return { n, pts, desc: new Uint32Array(bytes.buffer), sharp };
  } finally {
    for (const m of [src, gray, small, peaks, light, lightFull, flat, lap, mean, std, mask, des, kp]) m.delete();
  }
}

export const reading = { flatten: true, low: 0, high: 0.92 };

/**
 * Prepare a picture for the text recogniser, in place: even out the lighting
 * and bring washed-out ink back.
 *
 * The recogniser separates ink from paper with a single brightness cut-off
 * for the whole picture. Through a scope that fails: the LED washes out the
 * middle and leaves the edges dark, so one cut-off turns part of the view
 * solid black or solid white. Here the paper's brightness is estimated around
 * every point and each pixel is expressed relative to it: anything nearly as
 * bright as the paper becomes white, anything clearly darker becomes black.
 */
export function prepareForReading(canvas) {
  if (!reading.flatten) return false;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const src = cv.matFromImageData(image);
  const gray = new cv.Mat();
  const small = new cv.Mat();
  const peaks = new cv.Mat();
  const paper = new cv.Mat();
  try {
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    // Work out the lighting at low resolution: letters shrink to specks there,
    // so the brightest value nearby is the paper.
    const k = 96 / Math.max(gray.cols, gray.rows);
    const size = new cv.Size(Math.max(8, Math.round(gray.cols * k)), Math.max(8, Math.round(gray.rows * k)));
    cv.resize(gray, small, size, 0, 0, cv.INTER_AREA);
    cv.dilate(small, peaks, dilateKernel);
    cv.GaussianBlur(peaks, peaks, new cv.Size(0, 0), 2.5);
    cv.resize(peaks, paper, new cv.Size(gray.cols, gray.rows), 0, 0, cv.INTER_LINEAR);

    const g = gray.data, light = paper.data, out = image.data;
    const low = reading.low;
    const gain = 255 / (reading.high - reading.low);
    for (let i = 0, p = 0; i < g.length; i++, p += 4) {
      const local = light[i] < 24 ? 24 : light[i];
      let v = (g[i] / local - low) * gain;
      v = v < 0 ? 0 : v > 255 ? 255 : v;
      out[p] = out[p + 1] = out[p + 2] = v;
      out[p + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  } finally {
    for (const m of [src, gray, small, peaks, paper]) m.delete();
  }
  return true;
}

// Look-up maps for straightening, per picture size and bend.
const lensMaps = new Map();

function lensMap(geometry, k, w, h) {
  const key = `${w}x${h}:${k}`;
  let m = lensMaps.get(key);
  if (m) return m;
  if (lensMaps.size >= 4) {
    for (const old of lensMaps.values()) { old.x.delete(); old.y.delete(); }
    lensMaps.clear();
  }
  const { ratio, N, R, cx, cy } = geometry(k, w, h);
  const x = new cv.Mat(h, w, cv.CV_32FC1);
  const y = new cv.Mat(h, w, cv.CV_32FC1);
  const mx = x.data32F, my = y.data32F;
  for (let row = 0, i = 0; row < h; row++) {
    const dy = row + 0.5 - cy;
    for (let col = 0; col < w; col++, i++) {
      const dx = col + 0.5 - cx;
      const t = Math.min(N - 1e-3, (Math.sqrt(dx * dx + dy * dy) / R) * N);
      const j = t | 0;
      const q = ratio[j] + (ratio[j + 1] - ratio[j]) * (t - j);
      mx[i] = cx + dx * q - 0.5;
      my[i] = cy + dy * q - 0.5;
    }
  }
  m = { x, y };
  lensMaps.set(key, m);
  return m;
}

/**
 * Take the lens bend out of a picture (see lens.js). Accepts an ImageData
 * (returns a new one) or a canvas (changed in place).
 */
export function straighten(target, k, geometry) {
  if (!k) return target;
  const isCanvas = typeof target.getContext === 'function';
  const ctx = isCanvas ? target.getContext('2d', { willReadFrequently: true }) : null;
  const image = isCanvas ? ctx.getImageData(0, 0, target.width, target.height) : target;
  const map = lensMap(geometry, k, image.width, image.height);
  const src = cv.matFromImageData(image);
  const dst = new cv.Mat();
  try {
    cv.remap(src, dst, map.x, map.y, cv.INTER_LINEAR, cv.BORDER_REPLICATE);
    const out = new ImageData(new Uint8ClampedArray(dst.data), image.width, image.height);
    if (!isCanvas) return out;
    ctx.putImageData(out, 0, 0);
    return target;
  } finally {
    src.delete();
    dst.delete();
  }
}

/**
 * The perspective transform that best maps src points onto dst points
 * (interleaved [x0, y0, x1, y1, ...], n pairs), ignoring pairs that disagree.
 * Returns { H: nine numbers row by row, inliers, idx (which pairs agree) } or null.
 */
export function findHomography(src, dst, n, thresh = 3) {
  if (n < 4) return null;
  const a = cv.matFromArray(n, 1, cv.CV_32FC2, src.subarray(0, 2 * n));
  const b = cv.matFromArray(n, 1, cv.CV_32FC2, dst.subarray(0, 2 * n));
  const mask = new cv.Mat();
  let H = null;
  try {
    H = cv.findHomography(a, b, cv.RANSAC, thresh, mask);
    if (!H || H.empty() || H.rows !== 3) return null;
    const idx = [];
    for (let i = 0; i < mask.data.length; i++) if (mask.data[i]) idx.push(i);
    const h = Array.from(H.data64F);
    return h.every(Number.isFinite) && Math.abs(h[8]) > 1e-9 ? { H: h.map((v) => v / h[8]), inliers: idx.length, idx } : null;
  } catch {
    trouble.errors++; // an OpenCV error here can damage its memory: worth knowing about
    return null;
  } finally {
    a.delete();
    b.delete();
    mask.delete();
    if (H) H.delete();
  }
}

/**
 * A small grey copy of a picture with the lighting evened out, for comparing
 * whole pictures (see alignThumbs): { w, h, data, mask } with data a
 * Float32Array around zero. It lives in ordinary memory, nothing needs
 * releasing. With `G` (a 3x3 transform) the thumbnail shows the picture as
 * seen through it.
 */
export function thumbnail(imageData, G = null) {
  const src = cv.matFromImageData(imageData);
  const gray = new cv.Mat();
  const light = new cv.Mat();
  const out = new cv.Mat();
  const seen = new cv.Mat();
  let M = null, ones = null;
  try {
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    // The LED's pattern of light stays put in the view while the paper moves:
    // divide it out, or the comparison would lock onto the light instead.
    cv.GaussianBlur(gray, light, new cv.Size(0, 0), imageData.width / 13);
    cv.divide(gray, light, out, 160, -1);
    cv.GaussianBlur(out, out, new cv.Size(0, 0), 1);
    let mask = null;
    if (G) {
      // Seen through G (the scope's slant taken out), part of the thumbnail shows nothing: `mask` says which part does.
      M = cv.matFromArray(3, 3, cv.CV_64F, G);
      ones = new cv.Mat(out.rows, out.cols, cv.CV_8UC1, new cv.Scalar(255));
      const size = new cv.Size(out.cols, out.rows);
      cv.warpPerspective(ones, seen, M, size, cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
      cv.warpPerspective(out, gray, M, size, cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
      mask = new Uint8Array(seen.data);
    }
    const d = G ? gray.data : out.data;
    const data = new Float32Array(d.length);
    let mean = 0, count = 0;
    for (let i = 0; i < d.length; i++) if (!mask || mask[i]) { mean += d[i]; count++; }
    mean /= count || 1;
    for (let i = 0; i < d.length; i++) data[i] = !mask || mask[i] ? d[i] - mean : 0;
    return { w: out.cols, h: out.rows, data, mask };
  } finally {
    src.delete();
    gray.delete();
    light.delete();
    out.delete();
    seen.delete();
    if (M) M.delete();
    if (ones) ones.delete();
  }
}

/** The same picture at half the size (each pixel the mean of four). */
function halve(t) {
  const w = t.w >> 1, h = t.h >> 1;
  const data = new Float32Array(w * h);
  const mask = t.mask ? new Uint8Array(w * h) : null;
  for (let y = 0, i = 0; y < h; y++) {
    const r = 2 * y * t.w;
    for (let x = 0; x < w; x++, i++) {
      const j = r + 2 * x;
      data[i] = 0.25 * (t.data[j] + t.data[j + 1] + t.data[j + t.w] + t.data[j + t.w + 1]);
      if (mask) mask[i] = t.mask[j] && t.mask[j + 1] && t.mask[j + t.w] && t.mask[j + t.w + 1] ? 1 : 0;
    }
  }
  return { w, h, data, mask };
}

/** A thumbnail at full, half and quarter size, each with its brightness slopes (worked out once). */
function levels(t) {
  if (t.levels) return t.levels;
  const out = [t, halve(t)];
  out.push(halve(out[1]));
  for (const l of out) {
    const { w, h, data, mask } = l;
    l.gx = new Float32Array(w * h);
    l.gy = new Float32Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1, i = y * w + 1; x < w - 1; x++, i++) {
        if (mask && !(mask[i] && mask[i + 1] && mask[i - 1] && mask[i + w] && mask[i - w])) continue; // nothing seen here
        l.gx[i] = 0.5 * (data[i + 1] - data[i - 1]);
        l.gy[i] = 0.5 * (data[i + w] - data[i - w]);
      }
    }
  }
  t.levels = out;
  return out;
}

/** Solve a small linear system in place (Gaussian elimination with pivoting); false when it has no single answer. */
function solve(A, b, n) {
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r * n + c]) > Math.abs(A[p * n + c])) p = r;
    if (Math.abs(A[p * n + c]) < 1e-12) return false;
    if (p !== c) {
      for (let k = 0; k < n; k++) { const t = A[c * n + k]; A[c * n + k] = A[p * n + k]; A[p * n + k] = t; }
      const t = b[c]; b[c] = b[p]; b[p] = t;
    }
    for (let r = c + 1; r < n; r++) {
      const f = A[r * n + c] / A[c * n + c];
      if (!f) continue;
      for (let k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
      b[r] -= f * b[c];
    }
  }
  for (let c = n - 1; c >= 0; c--) {
    let v = b[c];
    for (let k = c + 1; k < n; k++) v -= A[c * n + k] * b[k];
    b[c] = v / A[c * n + c];
  }
  return true;
}

/**
 * One size of the alignment: improve W (a, b, tx, c, d, ty, about the
 * middle of the picture) so that `after` seen through W agrees with
 * `before`. Each round asks what small extra move of `before` would explain
 * the remaining differences, and undoes that move in W. `freedom` says what
 * kind of move is allowed: 2 = a shift, 3 = shift and turn, 4 = shift, turn
 * and zoom.
 */
function settle(T, I, W, rounds, freedom) {
  const { w, h } = T;
  const cx = (w - 1) / 2, cy = (h - 1) / 2;
  const N = freedom;
  const A = new Float64Array(N * N), g = new Float64Array(N), sd = new Float64Array(N);
  for (let round = 0; round < rounds; round++) {
    A.fill(0);
    g.fill(0);
    let n = 0;
    for (let y = 1; y < h - 1; y++) {
      const yc = y - cy;
      for (let x = 1, i = y * w + 1; x < w - 1; x++, i++) {
        const gx = T.gx[i], gy = T.gy[i];
        if (gx === 0 && gy === 0) continue; // flat paper says nothing about the move
        const xc = x - cx;
        const u = W[0] * xc + W[1] * yc + W[2] + cx, v = W[3] * xc + W[4] * yc + W[5] + cy;
        if (!(u >= 0 && v >= 0 && u < w - 1 && v < h - 1)) continue;
        const u0 = u | 0, v0 = v | 0, fu = u - u0, fv = v - v0, j = v0 * w + u0;
        if (I.mask && !(I.mask[j] && I.mask[j + 1] && I.mask[j + w] && I.mask[j + w + 1])) continue;
        const seen = (I.data[j] * (1 - fu) + I.data[j + 1] * fu) * (1 - fv) + (I.data[j + w] * (1 - fu) + I.data[j + w + 1] * fu) * fv;
        const e = seen - T.data[i];
        sd[0] = gx; sd[1] = gy;
        if (N === 3) sd[2] = gy * xc - gx * yc;
        else if (N === 4) { sd[2] = gx * xc + gy * yc; sd[3] = gy * xc - gx * yc; }
        for (let r = 0; r < N; r++) {
          g[r] += sd[r] * e;
          for (let c = r; c < N; c++) A[r * N + c] += sd[r] * sd[c];
        }
        n++;
      }
    }
    if (n < 0.15 * w * h) return null; // too little in common to tell
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < r; c++) A[r * N + c] = A[c * N + r];
      A[r * N + r] *= 1.0005;
    }
    if (!solve(A, g, N)) return null;
    // The small move as a = 1 + ..., b, c, d = 1 + ..., and its shift.
    const tx = g[0], ty = g[1];
    let a = 1, b = 0, c = 0, d = 1;
    if (N === 3) { b = -g[2]; c = g[2]; }
    else if (N === 4) { a = 1 + g[2]; b = -g[3]; c = g[3]; d = 1 + g[2]; }
    const det = a * d - b * c;
    if (!(Math.abs(det) > 0.2)) return null;
    // W <- W after undoing that move.
    const ia = d / det, ib = -b / det, ic = -c / det, id = a / det;
    const itx = -(ia * tx + ib * ty), ity = -(ic * tx + id * ty);
    W = [W[0] * ia + W[1] * ic, W[0] * ib + W[1] * id, W[0] * itx + W[1] * ity + W[2], W[3] * ia + W[4] * ic, W[3] * ib + W[4] * id, W[3] * itx + W[4] * ity + W[5]];
    if (!W.every(Number.isFinite)) return null;
    if (Math.hypot(tx, ty) < 0.02 && Math.hypot(a - 1, b, c, d - 1) * w < 0.04) break;
  }
  return W;
}

/** How well `after` seen through W agrees with `before`: 1 is identical, 0 unrelated. Null when too little overlaps. */
function agreement(T, I, W) {
  const { w, h } = T;
  const cx = (w - 1) / 2, cy = (h - 1) / 2;
  let n = 0, st = 0, si = 0, stt = 0, sii = 0, sti = 0;
  for (let y = 0; y < h; y++) {
    const yc = y - cy;
    for (let x = 0, i = y * w; x < w; x++, i++) {
      const xc = x - cx;
      const u = W[0] * xc + W[1] * yc + W[2] + cx, v = W[3] * xc + W[4] * yc + W[5] + cy;
      if (!(u >= 0 && v >= 0 && u < w - 1 && v < h - 1)) continue;
      const u0 = u | 0, v0 = v | 0, fu = u - u0, fv = v - v0, j = v0 * w + u0;
      if ((T.mask && !T.mask[i]) || (I.mask && !(I.mask[j] && I.mask[j + 1] && I.mask[j + w] && I.mask[j + w + 1]))) continue;
      const seen = (I.data[j] * (1 - fu) + I.data[j + 1] * fu) * (1 - fv) + (I.data[j + w] * (1 - fu) + I.data[j + w + 1] * fu) * fv;
      const t = T.data[i];
      n++; st += t; si += seen; stt += t * t; sii += seen * seen; sti += t * seen;
    }
  }
  if (n < 0.4 * w * h) return null;
  const vt = stt - (st * st) / n, vi = sii - (si * si) / n;
  if (!(vt > 1e-6 && vi > 1e-6)) return null;
  return (sti - (st * si) / n) / Math.sqrt(vt * vi);
}

/**
 * How the view moved between two thumbnails, found by sliding one picture
 * over the other until they agree as a whole, coarse picture first. Unlike
 * landmark matching this still works on soft pictures with only a word or
 * two in view.
 * Returns { M, cc }: M = [a, b, tx, c, d, ty] takes a point of `before` to
 * its place in `after`; cc (0..1) is how well the two then agree. Null when
 * they cannot be brought into agreement. `guess` is a starting M.
 *
 * (Written out here instead of using OpenCV's findTransformECC, which
 * reports failure by throwing; in this build each throw damages OpenCV's
 * memory, and a scan with many unrecognisable frames soon runs out of it.)
 */
export function alignThumbs(before, after, guess = null, freedom = 4) {
  if (!before || !after || before.w !== after.w || before.h !== after.h) return null;
  const A = levels(before), B = levels(after);
  const cx = (before.w - 1) / 2, cy = (before.h - 1) / 2;
  // About the middle of the picture, where shift and turn do not mix.
  let W = guess ? [guess[0], guess[1], guess[0] * cx + guess[1] * cy + guess[2] - cx, guess[3], guess[4], guess[3] * cx + guess[4] * cy + guess[5] - cy] : [1, 0, 0, 0, 1, 0];
  for (let l = A.length - 1; l >= 0; l--) {
    const s = 1 << l;
    let at = [W[0], W[1], W[2] / s, W[3], W[4], W[5] / s];
    // Coarse picture: the shift. Then the turn and zoom. (Also allowing stretch and slant was tried: with
    // one line of print in view it drifts, and views end up too distorted to draw.)
    if (l === 2) at = settle(A[l], B[l], at, 14, 2);
    else at = settle(A[l], B[l], at, 10, freedom);
    if (!at) return null;
    W = [at[0], at[1], at[2] * s, at[3], at[4], at[5] * s];
  }
  const cc = agreement(A[0], B[0], W);
  if (cc === null || !Number.isFinite(cc)) return null;
  return { M: [W[0], W[1], W[2] + cx - W[0] * cx - W[1] * cy, W[3], W[4], W[5] + cy - W[3] * cx - W[4] * cy], cc };
}

const FOCUS_CELL = 8; // crispness is judged in squares of this many pixels

/**
 * How crisp each part of a picture is, for choosing between two views of the
 * same spot: { w, h, cell, data } with one value per square of FOCUS_CELL
 * pixels. A slanted close-up is only in focus across a band of the view, and
 * a moving one is smeared all over, so one number per picture is not enough.
 * The values already fade towards the rim of the picture: the middle of a
 * view is its best part (brightest, least bent by the lens).
 */
export function focusMap(imageData) {
  const src = cv.matFromImageData(imageData);
  const gray = new cv.Mat();
  const lap = new cv.Mat();
  const mag = new cv.Mat();
  const small = new cv.Mat();
  try {
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    // The scope's heavy compression leaves blocky edges that would pass for detail.
    cv.GaussianBlur(gray, gray, new cv.Size(0, 0), 1);
    cv.Laplacian(gray, lap, cv.CV_16S);
    cv.convertScaleAbs(lap, mag, 2, 0);
    // The crispest edge nearby, so that a word counts the same whether its letters are dense or sparse.
    cv.dilate(mag, mag, dilateKernel);
    const w = Math.max(4, Math.round(imageData.width / FOCUS_CELL)), h = Math.max(4, Math.round(imageData.height / FOCUS_CELL));
    cv.resize(mag, small, new cv.Size(w, h), 0, 0, cv.INTER_AREA);
    cv.GaussianBlur(small, small, new cv.Size(0, 0), 1.5);
    const d = small.data;
    const data = new Float32Array(w * h);
    const rim = 0.14 * Math.min(w, h);
    for (let y = 0, i = 0; y < h; y++) {
      const ny = (2 * (y + 0.5)) / h - 1;
      for (let x = 0; x < w; x++, i++) {
        const nx = (2 * (x + 0.5)) / w - 1;
        const edge = Math.min(x + 0.5, w - x - 0.5, y + 0.5, h - y - 0.5) / rim;
        const fade = (edge >= 1 ? 1 : edge * edge * (3 - 2 * edge)) * (1 - 0.18 * (nx * nx + ny * ny));
        data[i] = (d[i] + 3) * fade; // the small constant settles blank paper, where no view is crisper than another
      }
    }
    return { w, h, cell: imageData.width / w, cellY: imageData.height / h, data };
  } finally {
    src.delete();
    gray.delete();
    lap.delete();
    mag.delete();
    small.delete();
  }
}

/** Draw a picture, in grey, as seen through perspective transform H into a w x h image (a Uint8Array). */
export function warpGrey(imageData, H, w, h) {
  const src = cv.matFromImageData(imageData);
  const gray = new cv.Mat();
  const M = cv.matFromArray(3, 3, cv.CV_64F, H);
  const dst = new cv.Mat();
  try {
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    cv.warpPerspective(gray, dst, M, new cv.Size(w, h), cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
    return new Uint8Array(dst.data);
  } finally {
    src.delete();
    gray.delete();
    M.delete();
    dst.delete();
  }
}

/** The same for a grid of numbers ({ w, h, data }), zero outside it. Returns a Float32Array of w x h. */
export function warpField(field, H, w, h) {
  const src = cv.matFromArray(field.h, field.w, cv.CV_32FC1, field.data);
  const M = cv.matFromArray(3, 3, cv.CV_64F, H);
  const dst = new cv.Mat();
  try {
    cv.warpPerspective(src, dst, M, new cv.Size(w, h), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0));
    return new Float32Array(dst.data32F);
  } finally {
    src.delete();
    M.delete();
    dst.delete();
  }
}

/** A grid of numbers (w x h) enlarged `times` over, smoothly. Returns a Float32Array. */
export function enlarge(data, w, h, times) {
  const src = cv.matFromArray(h, w, cv.CV_32FC1, data);
  const dst = new cv.Mat();
  try {
    cv.resize(src, dst, new cv.Size(w * times, h * times), 0, 0, cv.INTER_LINEAR);
    return new Float32Array(dst.data32F);
  } finally {
    src.delete();
    dst.delete();
  }
}

function popcount(v) {
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

/** Number of differing bits between descriptor i of A and descriptor j of B. */
export function hamming(A, i, B, j) {
  const o = i * 8, p = j * 8;
  return popcount(A[o] ^ B[p]) + popcount(A[o + 1] ^ B[p + 1]) + popcount(A[o + 2] ^ B[p + 2]) + popcount(A[o + 3] ^ B[p + 3]) +
    popcount(A[o + 4] ^ B[p + 4]) + popcount(A[o + 5] ^ B[p + 5]) + popcount(A[o + 6] ^ B[p + 6]) + popcount(A[o + 7] ^ B[p + 7]);
}

/**
 * Match descriptors A -> B (Uint32Array, 8 words each) with Lowe's ratio test.
 * Returns an array of [indexInA, indexInB].
 */
export function matchDescriptors(A, nA, B, nB, ratio = 0.8, maxDist = 70) {
  const out = [];
  if (nB < 2) return out;
  for (let i = 0; i < nA; i++) {
    const o = i * 8;
    const a0 = A[o], a1 = A[o + 1], a2 = A[o + 2], a3 = A[o + 3];
    const a4 = A[o + 4], a5 = A[o + 5], a6 = A[o + 6], a7 = A[o + 7];
    let best = 257, second = 257, bestJ = -1;
    for (let j = 0; j < nB; j++) {
      const p = j * 8;
      let d = popcount(a0 ^ B[p]) + popcount(a1 ^ B[p + 1]) + popcount(a2 ^ B[p + 2]) + popcount(a3 ^ B[p + 3]);
      if (d >= second) continue;
      d += popcount(a4 ^ B[p + 4]) + popcount(a5 ^ B[p + 5]) + popcount(a6 ^ B[p + 6]) + popcount(a7 ^ B[p + 7]);
      if (d < best) {
        second = best;
        best = d;
        bestJ = j;
      } else if (d < second) {
        second = d;
      }
    }
    if (bestJ >= 0 && best <= maxDist && best < ratio * second) out.push([i, bestJ]);
  }
  return out;
}
