// Redundant OCR: every reading of a word is pinned to its place on the map.
// Readings that land on the same place vote on what the word says, so a few
// bad frames (blur, glare, a cut-off edge) are outvoted by the good ones.

const MERGE_IOU = 0.45;
const TENTATIVE_WEIGHT = 0.56; // a single sighting needs confidence >= 75 to be shown
const MAX_FRAGMENTS = 5000;

function iou(a, b) {
  const ix = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
  const iy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
  if (ix <= 0 || iy <= 0) return 0;
  const inter = ix * iy;
  return inter / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter);
}

/**
 * Align a group of overlapping fragments into one string. Starting from one
 * fragment, each other fragment is slid to where its letters agree with the
 * consensus so far (its position on the map says roughly where to look), then
 * every letter position takes a vote.
 */
function consensus(group, seedIndex) {
  const seed = group[seedIndex];
  let cols = Array.from(seed.text, (ch) => ({ votes: { [ch]: seed.w }, n: 1 }));
  let x0 = seed.x0, x1 = seed.x1;
  let ySum0 = seed.y0 * seed.w, ySum1 = seed.y1 * seed.w, wSum = seed.w;
  let used = 1;
  const top = (col) => {
    let ch = '', w = -1;
    for (const k in col.votes) if (col.votes[k] > w) { w = col.votes[k]; ch = k; }
    return ch;
  };

  for (let g = 0; g < group.length; g++) {
    if (g === seedIndex) continue;
    const f = group[g];
    const str = cols.map(top);
    const cw = (x1 - x0) / cols.length;
    const k0 = Math.round((f.x0 - x0) / cw);
    let best = null;
    for (let k = k0 - 2; k <= k0 + 2; k++) {
      const lo = Math.max(0, k);
      const hi = Math.min(cols.length, k + f.text.length);
      const overlap = hi - lo;
      if (overlap < 2) continue;
      let match = 0;
      for (let i = lo; i < hi; i++) if (str[i] === f.text[i - k]) match++;
      const miss = overlap - match;
      if (miss > Math.floor(overlap / 4)) continue;
      const score = match - 2 * miss - 0.4 * Math.abs(k - k0);
      if (!best || score > best.score) best = { k, score };
    }
    if (!best) continue;
    let k = best.k;
    if (k < 0) {
      cols = Array.from({ length: -k }, () => ({ votes: {}, n: 0 })).concat(cols);
      k = 0;
    }
    for (let i = 0; i < f.text.length; i++) {
      if (k + i >= cols.length) cols.push({ votes: {}, n: 0 });
      const col = cols[k + i];
      col.votes[f.text[i]] = (col.votes[f.text[i]] || 0) + f.w;
      col.n++;
    }
    x0 = Math.min(x0, f.x0);
    x1 = Math.max(x1, f.x1);
    ySum0 += f.y0 * f.w; ySum1 += f.y1 * f.w; wSum += f.w;
    used++;
  }
  return {
    text: cols.map(top).join(''),
    solid: cols.every((c) => c.n >= 2),
    used, x0, x1, y0: ySum0 / wSum, y1: ySum1 / wSum,
  };
}

function winner(slot) {
  let best = null;
  for (const text in slot.cands) {
    const c = slot.cands[text];
    if (!best || c.w > best.w || (c.w === best.w && c.n > best.n)) best = { text, w: c.w, n: c.n };
  }
  return best;
}

export class WordMap {
  constructor() {
    this.reset();
  }

  reset() {
    this.slots = [];
    this.frags = [];
    this.observations = 0;
  }

  /**
   * A partial reading of a word that did not fit in the view:
   * { text, conf, x0, y0, x1, y1 } covering only the characters that were visible.
   */
  addFragment(obs) {
    this.frags.push({ text: obs.text, w: (obs.conf / 100) ** 2, x0: obs.x0, y0: obs.y0, x1: obs.x1, y1: obs.y1, island: obs.island || 0 });
    if (this.frags.length > MAX_FRAGMENTS) this.frags.splice(0, this.frags.length - MAX_FRAGMENTS);
    this.observations++;
  }

  /**
   * Words too long to ever fit in one view exist only as overlapping fragments
   * ("inspecti", "spection", ...). Group the fragments that sit on the same
   * ink and align them letter by letter into one consensus word.
   */
  _stitch(kept) {
    const area = (b) => (b.x1 - b.x0) * (b.y1 - b.y0);
    const inter = (a, b) => {
      const ix = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
      const iy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
      return ix > 0 && iy > 0 ? ix * iy : 0;
    };
    // Fragments of a word that has since been read whole are no longer needed.
    const free = [];
    this.frags = this.frags.filter((f) => {
      const cover = kept.find((k) => inter(f, k) > 0.3 * area(f));
      if (!cover) free.push(f);
      return !cover || !cover.confirmed;
    });
    if (free.length < 2) return [];

    free.sort((a, b) => a.x0 - b.x0);
    const parent = free.map((_, i) => i);
    const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
    for (let i = 0; i < free.length; i++) {
      const a = free[i];
      for (let j = i + 1; j < free.length && free[j].x0 < a.x1; j++) {
        const b = free[j];
        const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
        if (oy < 0.5 * Math.min(a.y1 - a.y0, b.y1 - b.y0)) continue;
        if (Math.min(a.x1, b.x1) - b.x0 < 0.2 * (a.y1 - a.y0)) continue;
        parent[find(i)] = find(j);
      }
    }
    const groups = new Map();
    free.forEach((f, i) => {
      const r = find(i);
      if (!groups.has(r)) groups.set(r, []);
      groups.get(r).push(f);
    });

    const out = [];
    for (const group of groups.values()) {
      if (group.length < 2) continue;
      let best = null;
      for (let seed = 0; seed < Math.min(3, group.length); seed++) {
        const c = consensus(group, seed);
        if (!best || c.used > best.used) best = c;
      }
      if (best.used < 2) continue;
      // A stitched word must not swallow a neighbour that was read whole (this
      // happens when one reading missed the space between them): give the
      // neighbour its letters back, or drop the stitch if it sits in the middle.
      let { text, x0, x1 } = best;
      let ok = true;
      for (const k of kept) {
        const oy = Math.min(best.y1, k.y1) - Math.max(best.y0, k.y0);
        if (oy < 0.5 * Math.min(best.y1 - best.y0, k.y1 - k.y0)) continue;
        const ox = Math.min(x1, k.x1) - Math.max(x0, k.x0);
        if (ox < 0.5 * (k.x1 - k.x0)) continue;
        const cw = (x1 - x0) / text.length;
        if (k.x1 >= x1 - cw) {
          const cut = Math.round((x1 - k.x0) / cw) + 1; // the neighbour's letters and the space before it
          text = text.slice(0, Math.max(0, text.length - cut)).trimEnd();
          x1 = k.x0 - cw;
        } else if (k.x0 <= x0 + cw) {
          const cut = Math.round((k.x1 - x0) / cw) + 1;
          text = text.slice(cut).trimStart();
          x0 = k.x1 + cw;
        } else {
          ok = false;
        }
        if (!ok || text.length < 3) { ok = false; break; }
      }
      if (!ok || text.length < 3 || !/[A-Za-z0-9]/.test(text)) continue;
      out.push({
        text, confirmed: best.solid, score: best.used, sightings: best.used,
        x0, x1, y0: best.y0, y1: best.y1,
      });
    }
    return out;
  }

  /** obs: { text, conf (0-100), x0, y0, x1, y1 } in upright map coordinates. */
  add(obs) {
    const weight = (obs.conf / 100) ** 2;
    const h = obs.y1 - obs.y0;
    const w = obs.x1 - obs.x0;
    const cx = (obs.x0 + obs.x1) / 2;
    const cy = (obs.y0 + obs.y1) / 2;

    let target = null;
    let bestIou = MERGE_IOU;
    let anchored = null;
    const island = obs.island || 0;
    for (const s of this.slots) {
      if (s.island !== island) continue;
      if (s.x1 < obs.x0 - w || s.x0 > obs.x1 + w || s.y1 < obs.y0 - h || s.y0 > obs.y1 + h) continue;
      const v = iou(s, obs);
      if (v >= bestIou) { bestIou = v; target = s; }
      // Same word read again slightly out of place (map drift): still the same slot.
      if (!anchored && obs.text.length >= 3 && s.cands[obs.text]) {
        const dx = Math.abs((s.x0 + s.x1) / 2 - cx);
        const dy = Math.abs((s.y0 + s.y1) / 2 - cy);
        if (dx < 0.6 * w && dy < 0.9 * h) anchored = s;
      }
    }
    target = target || anchored;

    if (!target) {
      target = { x0: obs.x0, y0: obs.y0, x1: obs.x1, y1: obs.y1, wsum: 0, n: 0, cands: {}, island };
      this.slots.push(target);
    }
    const tw = target.wsum + weight;
    if (tw > 0) {
      for (const k of ['x0', 'y0', 'x1', 'y1']) target[k] = (target[k] * target.wsum + obs[k] * weight) / tw;
    }
    target.wsum = tw;
    target.n++;
    const c = target.cands[obs.text] || (target.cands[obs.text] = { w: 0, n: 0 });
    c.w += weight;
    c.n++;
    this.observations++;
  }

  /**
   * Two patches of the map turned out to be the same surface. Move everything
   * read on patch `from` onto patch `to` (X maps upright coordinates across)
   * and pool the votes of words that now coincide.
   */
  rebase(from, to, X) {
    const k = Math.hypot(X[0], X[1]);
    const move = (b) => {
      const cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
      const hw = ((b.x1 - b.x0) / 2) * k, hh = ((b.y1 - b.y0) / 2) * k;
      const nx = X[0] * cx - X[1] * cy + X[2];
      const ny = X[1] * cx + X[0] * cy + X[3];
      b.x0 = nx - hw; b.x1 = nx + hw; b.y0 = ny - hh; b.y1 = ny + hh;
      b.island = to;
    };
    for (const f of this.frags) if (f.island === from) move(f);
    const moved = this.slots.filter((s) => s.island === from);
    this.slots = this.slots.filter((s) => s.island !== from);
    for (const m of moved) {
      move(m);
      let target = null, best = MERGE_IOU;
      for (const s of this.slots) {
        if (s.island !== to) continue;
        const v = iou(s, m);
        if (v >= best) { best = v; target = s; }
      }
      if (!target) { this.slots.push(m); continue; }
      const tw = target.wsum + m.wsum;
      if (tw > 0) for (const key of ['x0', 'y0', 'x1', 'y1']) target[key] = (target[key] * target.wsum + m[key] * m.wsum) / tw;
      target.wsum = tw;
      target.n += m.n;
      for (const text in m.cands) {
        const c = target.cands[text] || (target.cands[text] = { w: 0, n: 0 });
        c.w += m.cands[text].w;
        c.n += m.cands[text].n;
      }
    }
    this.observations++;
  }

  /** Resolve votes and overlaps into a clean set of placed words. */
  resolved() {
    const cand = [];
    for (const s of this.slots) {
      const win = winner(s);
      if (!win) continue;
      const confirmed = win.n >= 2;
      if (!confirmed && win.w < TENTATIVE_WEIGHT) continue;
      cand.push({
        text: win.text, confirmed, score: win.w + (confirmed ? 1000 : 0), sightings: s.n,
        x0: s.x0, y0: s.y0, x1: s.x1, y1: s.y1,
      });
    }
    // Where two readings split the same ink differently ("bore" + "scope" vs
    // "borescope"), keep the better-supported one.
    cand.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const c of cand) {
      const area = (c.x1 - c.x0) * (c.y1 - c.y0);
      let clash = false;
      for (const k of kept) {
        const ix = Math.min(c.x1, k.x1) - Math.max(c.x0, k.x0);
        const iy = Math.min(c.y1, k.y1) - Math.max(c.y0, k.y0);
        if (ix <= 0 || iy <= 0) continue;
        if (ix * iy > 0.3 * Math.min(area, (k.x1 - k.x0) * (k.y1 - k.y0))) { clash = true; break; }
      }
      if (!clash) kept.push(c);
    }
    return kept.concat(this._stitch(kept));
  }

  /**
   * Turn placed words into reading order.
   * Returns { rows: [{ tokens: [{ text, confirmed } | { gap: true }], breakBefore }], words, confirmed }.
   */
  assemble() {
    const words = this.resolved();
    const out = { rows: [], words: words.length, confirmed: words.filter((w) => w.confirmed).length, placed: words };
    if (!words.length) return out;

    const heights = words.map((w) => w.y1 - w.y0).sort((a, b) => a - b);
    const H = heights[heights.length >> 1];

    // Link each word to the word that follows it on the same line.
    const pairs = [];
    for (let i = 0; i < words.length; i++) {
      const a = words[i];
      for (let j = 0; j < words.length; j++) {
        if (i === j) continue;
        const b = words[j];
        const gap = b.x0 - a.x1;
        if (gap > 2.2 * H || gap < -0.5 * H) continue;
        if ((b.x0 + b.x1) / 2 <= (a.x0 + a.x1) / 2) continue;
        const overlap = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
        if (overlap < 0.5 * Math.min(a.y1 - a.y0, b.y1 - b.y0)) continue;
        pairs.push([Math.max(gap, 0) + Math.abs((a.y0 + a.y1) / 2 - (b.y0 + b.y1) / 2) * 0.5, i, j]);
      }
    }
    pairs.sort((p, q) => p[0] - q[0]);
    const next = new Int32Array(words.length).fill(-1);
    const prev = new Int32Array(words.length).fill(-1);
    for (const [, i, j] of pairs) {
      if (next[i] === -1 && prev[j] === -1) { next[i] = j; prev[j] = i; }
    }

    // Chains of linked words are line segments.
    const segments = [];
    for (let i = 0; i < words.length; i++) {
      if (prev[i] !== -1) continue;
      const seg = { words: [], x0: Infinity, x1: -Infinity, cy: 0 };
      for (let k = i; k !== -1; k = next[k]) {
        const w = words[k];
        seg.words.push(w);
        seg.x0 = Math.min(seg.x0, w.x0);
        seg.x1 = Math.max(seg.x1, w.x1);
        seg.cy += (w.y0 + w.y1) / 2;
      }
      seg.cy /= seg.words.length;
      segments.push(seg);
    }

    // Segments at the same height with unscanned space between them share a row.
    segments.sort((a, b) => a.cy - b.cy || a.x0 - b.x0);
    const rows = [];
    for (const seg of segments) {
      let row = null;
      for (let r = rows.length - 1; r >= 0 && rows[r].cy > seg.cy - 2 * H; r--) {
        if (Math.abs(rows[r].cy - seg.cy) > 0.5 * H) continue;
        // Same height and (near enough) side by side: one line.
        const beside = (s) => Math.min(seg.x1, s.x1) - Math.max(seg.x0, s.x0) < 0.3 * Math.min(seg.x1 - seg.x0, s.x1 - s.x0);
        if (rows[r].segs.every(beside)) { row = rows[r]; break; }
      }
      if (!row) { row = { segs: [], cy: 0 }; rows.push(row); }
      row.segs.push(seg);
      row.cy = row.segs.reduce((a, s) => a + s.cy, 0) / row.segs.length;
    }
    rows.sort((a, b) => a.cy - b.cy);

    const gaps = [];
    for (let i = 1; i < rows.length; i++) gaps.push(rows[i].cy - rows[i - 1].cy);
    const pitch = gaps.length ? gaps.slice().sort((a, b) => a - b)[gaps.length >> 1] : 0;

    rows.forEach((row, i) => {
      row.segs.sort((a, b) => a.x0 - b.x0);
      const tokens = [];
      row.segs.forEach((seg, k) => {
        if (k) tokens.push({ gap: true });
        for (const w of seg.words) tokens.push({ text: w.text, confirmed: w.confirmed });
      });
      const gap = i ? rows[i].cy - rows[i - 1].cy : 0;
      out.rows.push({ tokens, breakBefore: i > 0 && gap > Math.max(1.7 * pitch, 2.5 * H) });
    });
    return out;
  }

  serialize() {
    return { slots: this.slots, frags: this.frags, observations: this.observations };
  }

  restore(data) {
    this.reset();
    if (!data) return;
    this.slots = data.slots || [];
    this.frags = data.frags || [];
    this.observations = data.observations || 0;
  }
}

/**
 * Plain text of the assembled rows. By default each physical line of the
 * scanned object is its own line; with reflow, lines run together and only
 * paragraph gaps are kept.
 */
export function rowsToText(rows, { reflow = false } = {}) {
  let out = '';
  rows.forEach((r, i) => {
    if (i) out += r.breakBefore ? '\n\n' : reflow ? ' ' : '\n';
    out += r.tokens.map((t) => (t.gap ? '…' : t.text)).join(' ');
  });
  return out;
}
