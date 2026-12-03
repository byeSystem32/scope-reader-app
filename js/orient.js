// Finds the direction text lines run in a frame, at any angle.
//
// A borescope has no "up", so text can arrive rotated arbitrarily. Text lines
// form parallel bands: projecting the image's edge energy onto the axis
// perpendicular to the lines gives a sharply peaked profile, while any other
// angle smears it. We search for the angle with the peakiest profile.
// The result is ambiguous by 180 degrees; the OCR pass resolves that.

export function estimateTextAngle(img) {
  const { width: w, height: h, data } = img;
  const step = Math.max(1, Math.round(Math.max(w, h) / 220));
  const sw = Math.floor(w / step);
  const sh = Math.floor(h / step);
  if (sw < 16 || sh < 16) return null;

  // Block-averaged grayscale.
  const g = new Float32Array(sw * sh);
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      let sum = 0;
      for (let dy = 0; dy < step; dy++) {
        let o = ((y * step + dy) * w + x * step) * 4;
        for (let dx = 0; dx < step; dx++, o += 4) sum += data[o] * 0.299 + data[o + 1] * 0.587 + data[o + 2] * 0.114;
      }
      g[y * sw + x] = sum / (step * step);
    }
  }

  // Edge energy inside the inscribed circle (so every angle sees the same area).
  const cx = (sw - 1) / 2;
  const cy = (sh - 1) / 2;
  const R = Math.min(cx, cy) - 1;
  const xs = [], ys = [], es = [];
  let total = 0, total2 = 0, count = 0;
  for (let y = 1; y < sh - 1; y++) {
    for (let x = 1; x < sw - 1; x++) {
      const dx = x - cx, dy = y - cy;
      if (dx * dx + dy * dy > R * R) continue;
      const i = y * sw + x;
      const e = Math.abs(g[i + 1] - g[i - 1]) + Math.abs(g[i + sw] - g[i - sw]);
      xs.push(dx); ys.push(dy); es.push(e);
      total += e; total2 += e * e; count++;
    }
  }
  if (!count) return null;
  const mean = total / count;
  const cut = mean + 0.5 * Math.sqrt(Math.max(0, total2 / count - mean * mean));
  const px = [], py = [], pe = [];
  for (let i = 0; i < count; i++) {
    if (es[i] > cut) { px.push(xs[i]); py.push(ys[i]); pe.push(es[i]); }
  }
  if (px.length < 40) return null;

  const nb = 2 * Math.ceil(R) + 3;
  const bins = new Float32Array(nb);
  const score = (alpha) => {
    bins.fill(0);
    const s = Math.sin(alpha), c = Math.cos(alpha);
    for (let i = 0; i < px.length; i++) {
      const t = -px[i] * s + py[i] * c + R + 1;
      const b = t | 0;
      const f = t - b;
      bins[b] += pe[i] * (1 - f);
      bins[b + 1] += pe[i] * f;
    }
    let acc = 0;
    for (let i = 0; i < nb; i++) acc += bins[i] * bins[i];
    return acc;
  };

  const DEG = Math.PI / 180;
  const coarse = [];
  let best = -Infinity, bestA = 0;
  for (let a = -90; a < 90; a += 2) {
    const sc = score(a * DEG);
    coarse.push(sc);
    if (sc > best) { best = sc; bestA = a; }
  }
  for (let a = bestA - 2; a <= bestA + 2; a += 0.25) {
    const sc = score(a * DEG);
    if (sc > best) { best = sc; bestA = a; }
  }
  const sorted = coarse.slice().sort((p, q) => p - q);
  const median = sorted[sorted.length >> 1] || 1;
  return { angle: bestA * DEG, confidence: best / median };
}
