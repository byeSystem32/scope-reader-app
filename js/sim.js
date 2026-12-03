// A simulated borescope, for trying the pipeline without hardware.
// It renders a page of text and sweeps a small, tilted, wobbling window across
// it, so no single frame ever holds a whole sentence.

export const SIM_LINES = [
  'The inspection port is located behind the',
  'lower access panel. Remove four screws and',
  'slide the cover toward the rear of the unit.',
  'Serial number 48-2071-B must match the plate',
  'before any service work is started. Record',
  'all readings in the maintenance log book.',
];

function rng(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function makePage(lines, rand, paper) {
  const font = '600 60px Georgia, "Times New Roman", serif';
  const pitch = 104;
  const pad = 110;
  const probe = document.createElement('canvas').getContext('2d');
  probe.font = font;
  const width = Math.ceil(Math.max(...lines.map((l) => probe.measureText(l).width))) + 2 * pad;
  const height = pad * 2 + pitch * lines.length;
  const page = document.createElement('canvas');
  page.width = width;
  page.height = height;
  const ctx = page.getContext('2d');
  ctx.fillStyle = paper === 'white' ? '#f6f6f4' : '#e4e0d6';
  ctx.fillRect(0, 0, width, height);
  // Surface grain, like a label or a painted plate.
  for (let i = 0; i < (width * height) / 220; i++) {
    const v = 150 + Math.floor(rand() * 90);
    ctx.fillStyle = `rgba(${v},${v - 6},${v - 18},${paper === 'white' ? 0.12 : 0.35})`;
    ctx.fillRect(rand() * width, rand() * height, 1 + rand() * 2, 1 + rand() * 2);
  }
  ctx.font = font;
  ctx.fillStyle = '#1b1a18';
  ctx.textBaseline = 'alphabetic';
  lines.forEach((line, i) => ctx.fillText(line, pad, pad + pitch * i + 62));
  return { page, width, height, pad, pitch };
}

/**
 * A page that mixes sentences with typeset equations (fractions, a root,
 * powers and subscripts, an integral and a sum with limits), for trying the
 * stitched page picture. Returns the same shape as makePage.
 */
function makeMathPage(rand, paper) {
  const width = 1560, height = 1120, pad = 110;
  const page = document.createElement('canvas');
  page.width = width;
  page.height = height;
  const ctx = page.getContext('2d');
  ctx.fillStyle = paper === 'white' ? '#f6f6f4' : '#e4e0d6';
  ctx.fillRect(0, 0, width, height);
  for (let i = 0; i < (width * height) / 220; i++) {
    const v = 150 + Math.floor(rand() * 90);
    ctx.fillStyle = `rgba(${v},${v - 6},${v - 18},${paper === 'white' ? 0.12 : 0.35})`;
    ctx.fillRect(rand() * width, rand() * height, 1 + rand() * 2, 1 + rand() * 2);
  }
  ctx.fillStyle = ctx.strokeStyle = '#1b1a18';
  ctx.textBaseline = 'alphabetic';
  const font = (size, italic) => `${italic ? 'italic ' : ''}600 ${size}px Georgia, "Times New Roman", serif`;
  // Tiny layout kit: every piece knows its width, its reach above and below the baseline, and how to draw itself.
  const t = (text, size = 60, italic = true) => {
    ctx.font = font(size, italic);
    const w = ctx.measureText(text).width;
    return { w, up: size * 0.72, down: size * 0.24, draw(x, y) { ctx.font = font(size, italic); ctx.fillText(text, x, y); } };
  };
  const n = (text, size = 60) => t(text, size, false);
  const gap = (w) => ({ w, up: 0, down: 0, draw() {} });
  const row = (...items) => ({
    w: items.reduce((a, b) => a + b.w, 0), up: Math.max(...items.map((i) => i.up)), down: Math.max(...items.map((i) => i.down)),
    draw(x, y) { for (const i of items) { i.draw(x, y); x += i.w; } },
  });
  const raise = (item, dy) => ({ w: item.w, up: item.up + dy, down: item.down - dy, draw(x, y) { item.draw(x, y - dy); } });
  const sup = (text) => raise(t(text, 38), 30);
  const sub = (text) => raise(t(text, 38), -16);
  const frac = (a, b) => {
    const w = Math.max(a.w, b.w) + 20;
    const axis = 20; // the bar sits this far above the baseline
    return {
      w: w + 12, up: axis + 10 + a.up + a.down, down: -axis + 10 + b.up + b.down,
      draw(x, y) {
        ctx.fillRect(x + 6, y - axis - 2, w, 4);
        a.draw(x + 6 + (w - a.w) / 2, y - axis - 10 - a.down);
        b.draw(x + 6 + (w - b.w) / 2, y - axis + 10 + b.up);
      },
    };
  };
  const root = (a) => ({
    w: a.w + 50, up: a.up + 16, down: a.down,
    draw(x, y) {
      const top = y - a.up - 10, bottom = y + a.down;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(x + 2, y - 18); ctx.lineTo(x + 12, y - 26); ctx.lineTo(x + 24, bottom); ctx.lineTo(x + 38, top); ctx.lineTo(x + a.w + 48, top);
      ctx.stroke();
      a.draw(x + 42, y);
    },
  });
  // A big operator with its limits: beside it (integral) or above and below (sum).
  const integral = (lo, hi) => {
    const sign = n('∫', 110);
    const a = t(lo, 36), b = t(hi, 36);
    return { w: sign.w + Math.max(a.w, b.w) + 4, up: 92, down: 44, draw(x, y) { sign.draw(x, y + 26); a.draw(x + sign.w - 6, y + 44); b.draw(x + sign.w + 8, y - 62); } };
  };
  const sum = (lo, hi) => {
    const sign = n('Σ', 92);
    const a = t(lo, 34), b = t(hi, 34);
    const w = Math.max(sign.w, a.w, b.w);
    return { w: w + 8, up: 100, down: 60, draw(x, y) { sign.draw(x + (w - sign.w) / 2, y + 22); a.draw(x + (w - a.w) / 2, y + 58); b.draw(x + (w - b.w) / 2, y - 62); } };
  };

  const lines = [
    'The deflection at the middle of the beam is',
    'and its natural frequency follows from',
    'Total energy over one cycle is found from',
  ];
  const equations = [
    row(t('δ'), n(' = '), frac(row(n('5'), t('wL'), sup('4')), row(n('384'), t('EI')))),
    row(t('f'), n(' = '), frac(n('1'), row(n('2'), t('π'))), gap(10), root(frac(t('k'), t('m')))),
    row(t('E'), n(' = '), integral('0', 'T'), t('P'), n('('), t('t'), n(')'), gap(12), t('dt'), n(' = '), sum('i = 1', 'n'), gap(8), t('x'), sub('i'), sup('2')),
  ];
  let y = pad + 40;
  lines.forEach((line, i) => {
    n(line).draw(pad, y);
    y += 170;
    equations[i].draw(pad + 150, y);
    y += 150;
  });
  return { page, width, height, lines };
}

/**
 * Returns { lines, total, frames() } where frames() yields canvases.
 *   tilt    - how far the scope is rotated relative to the text, in degrees
 *   stepX   - sweep speed in page pixels per frame (smaller = more redundancy)
 *   falloff - how dark the edges of the view are (0 = evenly lit, 1 = black)
 *   glare   - how strongly the LED washes out the middle of the view (0..1)
 *   barrel  - lens distortion: how much straight lines bow outward (0 = none, 0.3 = a wide-angle scope)
 *   view    - page pixels visible across the frame (smaller = closer, bigger letters)
 *   paper   - 'white' for plain white paper instead of a grainy label
 *   math    - a page of sentences and typeset equations instead of plain lines
 */
export function makeSim({ seed = 7, tilt = 112, stepX = 46, lines = SIM_LINES, falloff = 0.5, glare = 0, barrel = 0, view = 450, paper = '', math = false } = {}) {
  const rand = rng(seed);
  const made = math ? makeMathPage(rand, paper) : makePage(lines, rand, paper);
  const { page, width, height } = made;
  if (math) lines = made.lines;
  const FW = 800, FH = 600; // frame size
  const VW = view; // page pixels visible across the frame: 450 is about 14 characters
  const warp = barrel ? makeBarrel(FW, FH, barrel) : null;
  const zoom0 = FW / VW;
  const viewH = FH / zoom0;

  // Serpentine sweep: left-to-right, drop down, right-to-left, ...
  const path = [];
  const xs = [];
  for (let x = VW * 0.42; x <= width - VW * 0.42; x += stepX) xs.push(x);
  let dir = 1;
  for (let y = viewH * 0.4; y <= height - viewH * 0.4 + 1; y += viewH * 0.45) {
    const row = dir > 0 ? xs : xs.slice().reverse();
    for (const x of row) path.push([x, y]);
    dir = -dir;
  }

  const frame = document.createElement('canvas');
  frame.width = FW;
  frame.height = FH;
  const ctx = frame.getContext('2d', { willReadFrequently: !!barrel });
  const base = (tilt * Math.PI) / 180;

  function* frames() {
    for (let i = 0; i < path.length; i++) {
      const [px, py] = path[i];
      const theta = base + 0.07 * Math.sin(i * 0.31) + (rand() - 0.5) * 0.03;
      const zoom = zoom0 * (1 + 0.06 * Math.sin(i * 0.17));
      const cx = px + (rand() - 0.5) * 14;
      const cy = py + (rand() - 0.5) * 22;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.filter = i % 11 === 5 ? 'blur(7px)' : 'none'; // an occasional shaky frame
      ctx.fillStyle = '#3a3936';
      ctx.fillRect(0, 0, FW, FH);
      ctx.translate(FW / 2, FH / 2);
      ctx.rotate(theta);
      ctx.scale(zoom, zoom);
      ctx.drawImage(page, -cx, -cy);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.filter = 'none';
      // LED falloff toward the edges.
      const g = ctx.createRadialGradient(FW / 2, FH / 2, FH * 0.25, FW / 2, FH / 2, FW * 0.75);
      g.addColorStop(0, 'rgba(0,0,0,0)');
      g.addColorStop(1, `rgba(0,0,0,${falloff})`);
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, FW, FH);
      if (glare) {
        // The LED's reflection off white paper: a washed-out patch, a little off centre.
        const hot = ctx.createRadialGradient(FW * 0.54, FH * 0.47, 0, FW * 0.54, FH * 0.47, FH * 0.42);
        hot.addColorStop(0, `rgba(255,255,255,${glare})`);
        hot.addColorStop(1, 'rgba(255,255,255,0)');
        ctx.fillStyle = hot;
        ctx.fillRect(0, 0, FW, FH);
      }
      if (warp) ctx.putImageData(warp(ctx.getImageData(0, 0, FW, FH)), 0, 0);
      sim.truth = [cx, cy]; // where on the page this frame is really centred
      sim.truthPose = { cx, cy, theta, zoom };
      yield frame;
    }
  }

  const sim = { lines, total: path.length, width: FW, height: FH, frames, truth: null, page };
  return sim;
}

/** A wide-angle lens: straight lines bow outward, more so toward the edges. */
function makeBarrel(w, h, k) {
  const cx = w / 2, cy = h / 2;
  const R2 = cx * cx + cy * cy;
  // For every output pixel, where in the undistorted picture it comes from.
  const mapX = new Float32Array(w * h);
  const mapY = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = x - cx, dy = y - cy;
      const f = (1 + (k * (dx * dx + dy * dy)) / R2) / (1 + k);
      mapX[y * w + x] = cx + dx * f;
      mapY[y * w + x] = cy + dy * f;
    }
  }
  return (img) => {
    const src = img.data;
    const out = new ImageData(w, h);
    const dst = out.data;
    for (let i = 0; i < w * h; i++) {
      const sx = mapX[i], sy = mapY[i];
      const x0 = Math.max(0, Math.min(w - 2, Math.floor(sx)));
      const y0 = Math.max(0, Math.min(h - 2, Math.floor(sy)));
      const fx = sx - x0, fy = sy - y0;
      const a = (y0 * w + x0) * 4, b = a + 4, c = a + w * 4, d = c + 4;
      for (let ch = 0; ch < 3; ch++) {
        dst[i * 4 + ch] = (src[a + ch] * (1 - fx) + src[b + ch] * fx) * (1 - fy) + (src[c + ch] * (1 - fx) + src[d + ch] * fx) * fy;
      }
      dst[i * 4 + 3] = 255;
    }
    return out;
  };
}

/** Word-level accuracy of `got` against `truth` (1 = identical word sequence). */
export function wordAccuracy(truth, got) {
  const a = truth.split(/\s+/).filter(Boolean);
  const b = got.split(/\s+/).filter((w) => w && w !== '…');
  const prev = new Array(b.length + 1).fill(0).map((_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let diag = prev[0];
    prev[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = prev[j];
      prev[j] = Math.min(prev[j] + 1, prev[j - 1] + 1, diag + (a[i - 1] === b[j - 1] ? 0 : 1));
      diag = tmp;
    }
  }
  return 1 - prev[b.length] / Math.max(1, a.length);
}
