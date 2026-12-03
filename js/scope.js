// The borescope link (iPhone app only).
//
// Plugged into an iPhone, the scope appears as a wired network link rather
// than a camera. This file finds the scope on that link, works out how it
// sends its picture, and then reads the picture stream frame by frame.
// findScope() also writes a plain-text report of everything it saw, so an
// unfamiliar scope can be supported from the report alone.

import { call, tcp, udp, udpListen, toText } from './native.js';

/** Shown at the top of the report, to tell which version of this file produced it. */
export const READER_VERSION = '13';

// ---------- splitting a byte stream into JPEG pictures ----------

/**
 * Finds complete JPEG images in a stream of bytes, whatever is wrapped around
 * them (HTTP multipart headers, a vendor's own framing, nothing at all).
 * The image is walked segment by segment, so an embedded thumbnail or a
 * stray FF D9 inside a table does not end a picture early.
 */
export class JpegSplitter {
  constructor(limit = 16 << 20) {
    this.buf = new Uint8Array(1 << 18);
    this.len = 0;
    this.start = -1; // where the current picture begins, or -1 while looking for one
    this.pos = 0; // how far the bytes have been examined
    this.inScan = false; // inside compressed image data
    this.limit = limit;
  }

  push(chunk) {
    if (this.len + chunk.length > this.buf.length) {
      if (this.len + chunk.length > this.limit) { this.len = 0; this.start = -1; this.pos = 0; this.inScan = false; }
      let size = this.buf.length;
      while (size < this.len + chunk.length) size *= 2;
      if (size !== this.buf.length) {
        const bigger = new Uint8Array(size);
        bigger.set(this.buf.subarray(0, this.len));
        this.buf = bigger;
      }
    }
    this.buf.set(chunk, this.len);
    this.len += chunk.length;

    const out = [];
    for (;;) {
      if (this.start < 0) {
        const at = this._findStart();
        if (at < 0) break;
        this.start = at;
        this.pos = at + 2;
        this.inScan = false;
      }
      const state = this._walk();
      if (state === 'more') break;
      if (state === 'done') out.push(this.buf.slice(this.start, this.pos));
      else this.pos = this.start + 2; // not a picture after all: look further on
      this.start = -1;
    }
    this._compact();
    return out;
  }

  _findStart() {
    const b = this.buf.subarray(0, this.len);
    let p = this.pos;
    for (;;) {
      const q = b.indexOf(0xff, p);
      if (q < 0) { this.pos = this.len; return -1; }
      if (q + 2 >= this.len) { this.pos = q; return -1; }
      if (b[q + 1] === 0xd8 && b[q + 2] === 0xff) return q;
      p = q + 1;
    }
  }

  _walk() {
    const b = this.buf.subarray(0, this.len);
    const n = this.len;
    let p = this.pos;
    for (;;) {
      if (this.inScan) {
        const q = b.indexOf(0xff, p);
        if (q < 0) { p = n; break; }
        if (q + 1 >= n) { p = q; break; }
        const m = b[q + 1];
        if (m === 0x00 || (m >= 0xd0 && m <= 0xd7)) { p = q + 2; continue; } // stuffed byte or restart marker
        if (m === 0xff) { p = q + 1; continue; }
        if (m === 0xd9) { this.pos = q + 2; return 'done'; }
        this.inScan = false; // another segment (tables or the next scan)
        p = q;
        continue;
      }
      if (p + 2 > n) break;
      if (b[p] !== 0xff) return 'bad';
      const m = b[p + 1];
      if (m === 0xff) { p += 1; continue; }
      if (m === 0xd9) { this.pos = p + 2; return 'done'; }
      if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) { p += 2; continue; }
      if (p + 4 > n) break;
      const size = (b[p + 2] << 8) | b[p + 3];
      if (size < 2) return 'bad';
      if (p + 2 + size > n) break;
      p += 2 + size;
      if (m === 0xda) this.inScan = true;
    }
    this.pos = p;
    return 'more';
  }

  _compact() {
    const keepFrom = this.start >= 0 ? this.start : this.pos;
    if (keepFrom <= 0) return;
    this.buf.copyWithin(0, keepFrom, this.len);
    this.len -= keepFrom;
    this.pos -= keepFrom;
    if (this.start >= 0) this.start = 0;
  }
}

// ---------- pictures sent as UDP fragments ----------
//
// A common family of scopes (found at 192.168.10.123) sends nothing until it
// receives a 24-byte "heartbeat" on UDP port 8031 or 8030, then streams each
// JPEG picture as a run of UDP packets. Two packet layouts are in use.

/** 99 99 01 00 followed by zeros: "I am here, keep sending". Repeated twice a second. */
const HEARTBEAT = new Uint8Array(24);
HEARTBEAT.set([0x99, 0x99, 0x01, 0x00]);

/** A read-only question for the scope's control port (UDP 50000). */
function controlPacket(command, sequence) {
  const bytes = new Uint8Array(24);
  const view = new DataView(bytes.buffer);
  view.setUint16(0, 0x9999, true);
  view.setUint16(2, command, true);
  view.setUint32(4, sequence, true);
  return bytes;
}

/**
 * Newer firmware inverts one byte of every picture; which one follows from
 * two numbers in the packet header. Inverting it again restores the picture.
 */
export function flipIndex(sequence, size) {
  if (!size) return 0;
  const mixed = (((sequence ^ size) >>> 0) + (size | 1)) >>> 0;
  return ((mixed ^ size) >>> 0) % size;
}

export class FragmentAssembler {
  constructor() {
    this.frames = new Map(); // key -> { total, got, parts: Map(seq -> bytes), flip }
    this.layout = null; // 'short' (24-byte header) or 'long' (51-byte header)
    this.detail = '';
    this.packets = 0;
    this.completed = 0;
    this.rejected = 0;
  }

  /** Returns a complete JPEG when this packet finishes one, otherwise null. */
  push(p) {
    this.packets++;
    const view = new DataView(p.buffer, p.byteOffset, p.byteLength);

    // 24-byte header: 66 01 first / 66 03 middle / 66 02 last.
    if (p.length > 24 && p[0] === 0x66 && p[1] >= 1 && p[1] <= 3) {
      const frame = view.getUint16(2, true);
      const total = view.getUint32(4, true);
      const seq = view.getUint16(12, true);
      const len = view.getUint16(14, true);
      const tilt = view.getUint32(16, true);
      if (24 + len > p.length) return null;
      this.layout = 'short';
      return this._add(`${frame}:${tilt}`, total, seq, p.subarray(24, 24 + len), null);
    }

    // 51-byte header: 99 99 03 00.
    if (p.length > 51 && p[0] === 0x99 && p[1] === 0x99 && p[2] === 0x03 && p[3] === 0x00) {
      const plain = view.getUint32(16, true);
      const frame = view.getUint32(25, true);
      const total = view.getUint32(29, true);
      const index = view.getUint16(33, true);
      const len = view.getUint16(37, true);
      const sequence = view.getUint32(39, true);
      const body = len && 51 + len <= p.length ? p.subarray(51, 51 + len) : p.subarray(51);
      this.layout = 'long';
      this.detail = `format ${p[24]}, ${view.getUint16(43, true)}x${view.getUint16(45, true)}, ${view.getUint16(35, true)} packets per picture, plain flag ${plain}`;
      return this._add(String(frame), total, index, body, plain === 0 ? sequence : null);
    }
    return null;
  }

  _add(key, total, seq, body, flip) {
    if (!total || total > (8 << 20)) return null;
    let f = this.frames.get(key);
    if (!f) {
      // Pictures that never completed (a lost packet) are dropped as newer ones arrive.
      while (this.frames.size >= 4) this.frames.delete(this.frames.keys().next().value);
      f = { total, got: 0, parts: new Map(), flip };
      this.frames.set(key, f);
    }
    if (f.parts.has(seq)) return null;
    f.parts.set(seq, body);
    f.got += body.length;
    if (f.got < f.total) return null;

    this.frames.delete(key);
    const jpeg = new Uint8Array(f.total);
    let at = 0;
    for (const k of Array.from(f.parts.keys()).sort((a, b) => a - b)) {
      const part = f.parts.get(k);
      if (at >= f.total) break;
      const piece = part.subarray(0, f.total - at);
      jpeg.set(piece, at);
      at += piece.length;
    }
    if (f.flip !== null) jpeg[flipIndex(f.flip, f.total)] ^= 0xff;
    if (jpeg[0] !== 0xff || jpeg[1] !== 0xd8) { this.rejected++; return null; }
    this.completed++;
    return jpeg;
  }
}

/**
 * A UDP conversation with the scope. Normally answers come back from the port
 * we wrote to. `loose` also accepts answers from any other port of the scope.
 */
async function udpChannel(host, port, opts, loose, onPacket, onClose) {
  const others = [];
  const args = { ethernet: opts.ethernet, timeout: 1500 };
  if (opts.localPort && !loose) args.localPort = opts.localPort;
  let listener = null;
  if (loose) {
    args.localPort = 20000 + Math.floor(Math.random() * 40000);
    listener = await udpListen(args.localPort, opts);
    listener.onAccept = (sock) => { others.push(sock); sock.onData = onPacket; };
  }
  let sock;
  try {
    sock = await udp(host, port, args);
  } catch (err) {
    if (listener) listener.close();
    if (!args.localPort || loose) throw err;
    // The steady port could not be had: any port will do.
    delete args.localPort;
    opts.localPort = 0;
    sock = await udp(host, port, args);
  }
  sock.onClose = onClose || null;
  sock.onData = onPacket;
  return {
    send: (bytes) => sock.send(bytes),
    close() {
      sock.onData = null;
      sock.onClose = null;
      sock.close();
      for (const s of others) s.close();
      if (listener) listener.close();
    },
  };
}

/**
 * Send `payload` to a UDP port (repeating it like a heartbeat) and report what
 * comes back within `ms`: packets, a first complete picture if there is one,
 * or the fact that the port is closed.
 */
async function udpTry(host, port, opts, ms, { payload = HEARTBEAT, loose = false, wantFrame = true } = {}) {
  const asm = new FragmentAssembler();
  const r = { packets: 0, bytes: 0, first: null, sizes: {}, frame: null, closed: null, error: null };
  let channel = null;
  let beat = null;
  await new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    const finish = () => { clearTimeout(timer); resolve(); };
    udpChannel(host, port, opts, loose, (p) => {
      r.packets++;
      r.bytes += p.length;
      if (!r.first) r.first = p;
      r.sizes[p.length] = (r.sizes[p.length] || 0) + 1;
      const jpeg = asm.push(p);
      if (jpeg && !r.frame) r.frame = jpeg;
      if (r.frame ? wantFrame : !wantFrame) finish();
    }, (error) => { r.closed = error || 'closed'; finish(); }).then((c) => {
      channel = c;
      c.send(payload).catch(() => {});
      beat = setInterval(() => c.send(payload).catch(() => {}), 500);
    }, (err) => { r.error = String(err.message || err); finish(); });
  });
  clearInterval(beat);
  if (channel) channel.close();
  r.layout = asm.layout;
  r.detail = asm.detail;
  r.completed = asm.completed;
  r.rejected = asm.rejected;
  return r;
}

const INFO_FIELDS = ['brand', 'model', 'hardware', 'firmware', 'fw_date', 'manufacturer', 'stream_type', 'cam_brightness'];

/** Ask the scope what it is (read-only), for the report. */
async function describeScope(host, opts, say) {
  const r = await udpTry(host, 50000, opts, 900, { payload: controlPacket(0x1060, 1), wantFrame: false });
  if (!r.first) {
    say(`  UDP 50000 (control): ${r.closed ? 'closed' : r.error || 'no answer'}`);
    return;
  }
  const p = r.first;
  let text = `  UDP 50000 (control): answered ${p.length} bytes: ${dump(p, 24)}`;
  const start = p.indexOf(0x7b); // "{"
  if (start >= 0) {
    try {
      const info = JSON.parse(new TextDecoder().decode(p.subarray(start, p.lastIndexOf(0x7d) + 1)));
      const known = INFO_FIELDS.filter((k) => info[k] !== undefined).map((k) => `${k}=${info[k]}`).join(', ');
      // Other fields can hold Wi-Fi names and passwords: list their names only.
      const rest = Object.keys(info).filter((k) => !INFO_FIELDS.includes(k)).join(', ');
      text = `  UDP 50000 (control): ${known || 'no known fields'}${rest ? ` (other fields: ${rest})` : ''}`;
    } catch { /* not JSON: keep the raw bytes */ }
  }
  say(text);
}

const UDP_VIDEO_PORTS = [8031, 8030, 8032];
const UDP_OTHER_PORTS = [8033, 51521, 20000, 10900, 7060, 8080, 554, 5000, 5004, 6666, 8888, 9999, 1234, 40005, 58080, 10000, 8000, 8554];

function udpLine(port, r) {
  if (r.error) return `  UDP ${port}: could not send (${r.error})`;
  if (!r.packets) return `  UDP ${port}: ${r.closed ? `closed (${String(r.closed).slice(0, 60)})` : 'no answer to the heartbeat'}`;
  const sizes = Object.entries(r.sizes).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([size, n]) => `${n}x${size}`).join(', ');
  return `  UDP ${port}: ${r.packets} packets, ${r.bytes} bytes (sizes ${sizes}); layout ${r.layout || 'unknown'}${r.detail ? ` [${r.detail}]` : ''}; ${r.completed} picture(s)${r.rejected ? `, ${r.rejected} rejected` : ''}\n    first packet: ${dump(r.first, 64)}`;
}

/** Try the UDP heartbeat protocol. Returns picture sources (possibly none). */
async function probeUdp(host, opts, say, token) {
  await describeScope(host, opts, say);
  for (const loose of [false, true]) {
    for (const port of UDP_VIDEO_PORTS) {
      if (token && token.cancelled) return [];
      const r = await udpTry(host, port, opts, loose ? 2000 : 3000, { loose });
      if (!loose || r.packets) say(udpLine(port, r) + (loose ? ' (answers came from another port)' : ''));
      if (r.frame) return [{ kind: 'udp', host, port, loose, ethernet: opts.ethernet, mode: 'stream', label: `UDP port ${port}`, frame: r.frame }];
    }
  }
  return [];
}

/** Which other UDP ports react to the heartbeat? For the report only. */
async function sweepUdp(host, opts, say, token) {
  const results = await pool(UDP_OTHER_PORTS, 6, (port) => udpTry(host, port, opts, 800), token);
  const quiet = [];
  const closed = [];
  results.forEach((r, i) => {
    if (!r) return;
    if (r.packets) say(udpLine(UDP_OTHER_PORTS[i], r));
    else if (r.closed) closed.push(UDP_OTHER_PORTS[i]);
    else quiet.push(UDP_OTHER_PORTS[i]);
  });
  say(`  other UDP ports: closed ${closed.join(', ') || 'none'}; silent ${quiet.join(', ') || 'none'}`);
}

async function decodable(jpeg) {
  try {
    const bmp = await createImageBitmap(new Blob([jpeg], { type: 'image/jpeg' }));
    const size = { w: bmp.width, h: bmp.height };
    bmp.close?.();
    return size.w > 0 && size.h > 0 ? size : null;
  } catch {
    return null;
  }
}

// ---------- addresses ----------

const isV4 = (s) => /^\d{1,3}(\.\d{1,3}){3}$/.test(s);
const ipNum = (s) => s.split('.').reduce((a, b) => a * 256 + Number(b), 0);
const ipStr = (n) => [Math.floor(n / 16777216), Math.floor(n / 65536) % 256, Math.floor(n / 256) % 256, n % 256].join('.');
const unique = (list) => Array.from(new Set(list));

/** The phone's wired links and where a scope is most likely to be on them. */
export async function linkInfo() {
  const info = await call('info');
  const eth = info.ethernet || {};
  const names = new Set(eth.interfaces || []);
  const v4 = (info.interfaces || []).filter((i) => i.family === 'v4' && i.up === '1' && isV4(i.addr) && !i.addr.startsWith('127.'));
  let links = v4.filter((i) => names.has(i.name));
  // If iOS does not report the link as usable, fall back to any wired-style interface that has an address.
  if (!links.length) links = v4.filter((i) => /^en[1-9]\d*$/.test(i.name));
  const gateways = (eth.gateways || []).map((g) => g.replace(/:\d+$/, '')).filter(isV4);
  return { info, links, gateways, wired: !!eth.available };
}

function subnet(link) {
  const ip = ipNum(link.addr);
  const size = Math.max(4, 4294967296 - ipNum(link.mask && isV4(link.mask) ? link.mask : '255.255.255.0'));
  const net = ip - (ip % size);
  return { ip, net, size };
}

function likelyHosts(link, gateways) {
  const { ip, net, size } = subnet(link);
  const inside = (n) => n > net && n < net + size - 1 && n !== ip;
  const guesses = [net + 1, net + size - 2, ip - 1, ip + 1, net + 2, net + 100, net + 123].filter(inside).map(ipStr);
  return unique([...gateways, ...guesses]).filter((h) => h !== link.addr);
}

function nearbyHosts(link) {
  const { ip, net, size } = subnet(link);
  const from = size <= 256 ? net : ip - (ip % 256);
  const count = Math.min(size, 256);
  const out = [];
  for (let n = from + 1; n < from + count - 1; n++) if (n !== ip) out.push(ipStr(n));
  return out;
}

// ---------- scanning ----------

const SWEEP_PORTS = [80, 554, 8080, 7060, 8888, 8554, 8000, 81];
const EXTRA_PORTS = [
  1935, 3333, 4444, 5000, 5001, 5555, 6666, 7060, 7070, 7777, 8000, 8001, 8008, 8030, 8031, 8080, 8081, 8088, 8090,
  8554, 8686, 8888, 8899, 9000, 9001, 9090, 9999, 10000, 10005, 10080, 20000, 34567, 40005, 50000, 50001, 55555, 60000,
];
const QUICK_PORTS = unique([...Array.from({ length: 1024 }, (_, i) => i + 1), ...EXTRA_PORTS]);
const ALL_PORTS = Array.from({ length: 65535 }, (_, i) => i + 1);
const HTTP_PATHS = [
  '/?action=stream', '/stream', '/video', '/mjpeg', '/live', '/videostream.cgi', '/stream.mjpg', '/video.mjpg',
  '/mjpeg/1', '/cam.mjpg', '/livestream', '/video_feed', '/snapshot.jpg', '/?action=snapshot', '/image.jpg', '/shot.jpg', '/capture',
];

async function pool(items, limit, fn, token) {
  const out = new Array(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length && !(token && token.cancelled)) {
      const k = next++;
      out[k] = await fn(items[k], k);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return out;
}

/** 'open', 'refused' (something is at that address but not on that port) or the error text. */
async function check(host, port, opts) {
  try {
    (await tcp(host, port, opts)).close();
    return 'open';
  } catch (err) {
    const text = String(err.message || err);
    return /refused|rawValue: 61\b/i.test(text) ? 'refused' : text;
  }
}

async function scanPorts(host, ports, opts, token, onProgress) {
  const open = [];
  const errors = {};
  let done = 0;
  let refused = 0;
  await pool(ports, 48, async (port) => {
    const r = await check(host, port, opts);
    if (r === 'open') open.push(port);
    else if (r === 'refused') refused++;
    else errors[r.slice(0, 70)] = (errors[r.slice(0, 70)] || 0) + 1;
    if (++done % 500 === 0 && onProgress) onProgress(done, ports.length);
  }, token);
  open.sort((a, b) => a - b);
  return { open, refused, errors };
}

async function aliveHosts(hosts, opts, token) {
  const alive = [];
  await pool(hosts, 12, async (host) => {
    const results = await Promise.all(SWEEP_PORTS.map((port) => check(host, port, opts)));
    if (results.some((r) => r === 'open' || r === 'refused')) alive.push(host);
  }, token);
  return alive.sort((a, b) => ipNum(a) - ipNum(b));
}

// ---------- asking a port what it is ----------

const httpGet = (host, port, path) =>
  `GET ${path} HTTP/1.1\r\nHost: ${host}${port === 80 ? '' : ':' + port}\r\nUser-Agent: ScopeReader/1\r\nAccept: */*\r\nConnection: close\r\n\r\n`;

function dump(bytes, n = 40) {
  const b = Array.from(bytes.subarray(0, n));
  const hex = b.map((x) => x.toString(16).padStart(2, '0')).join(' ');
  const ascii = b.map((x) => (x >= 32 && x < 127 ? String.fromCharCode(x) : '.')).join('');
  return `${hex}  |${ascii}|`;
}

/**
 * Connect, optionally say something, and collect what comes back for up to
 * `ms`, stopping early once `wantFrames` pictures have arrived.
 */
async function grab(host, port, opts, send, ms, { max = 800000, wantFrames = 2 } = {}) {
  let sock;
  try {
    sock = await tcp(host, port, { ...opts, timeout: 2000 });
  } catch (err) {
    return { error: String(err.message || err), bytes: new Uint8Array(0), frames: [], ended: true, total: 0 };
  }
  const parts = [];
  const frames = [];
  const splitter = new JpegSplitter();
  let total = 0;
  let ended = false;
  await new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    const finish = () => { clearTimeout(timer); resolve(); };
    sock.onClose = () => { ended = true; finish(); };
    sock.onData = (chunk) => {
      parts.push(chunk);
      total += chunk.length;
      for (const f of splitter.push(chunk)) frames.push(f);
      if (frames.length >= wantFrames || total >= max) finish();
    };
    if (send) sock.send(send).catch(() => {});
  });
  sock.onData = null;
  sock.onClose = null;
  sock.close();
  const bytes = new Uint8Array(Math.min(total, max));
  let at = 0;
  for (const p of parts) {
    if (at >= bytes.length) break;
    const piece = p.subarray(0, bytes.length - at);
    bytes.set(piece, at);
    at += piece.length;
  }
  return { bytes, frames, ended, total };
}

function parseHttp(bytes) {
  const text = toText(bytes, 6000);
  const end = text.indexOf('\r\n\r\n');
  const head = (end < 0 ? text : text.slice(0, end)).split('\r\n');
  const headers = {};
  for (const line of head.slice(1)) {
    const k = line.indexOf(':');
    if (k > 0) headers[line.slice(0, k).trim().toLowerCase()] = line.slice(k + 1).trim();
  }
  return { status: head[0] || '', headers, body: end < 0 ? '' : text.slice(end + 4) };
}

async function exploreHttp(host, port, opts, root, say, token) {
  const sources = [];
  const base = { host, port, ethernet: opts.ethernet };
  const r = parseHttp(root.bytes);
  const type = r.headers['content-type'] || '?';
  say(`  ${port}: web server. ${r.status}; server: ${r.headers.server || '?'}; type: ${type}`);
  if (/text|html|json|xml/i.test(type) && r.body.trim()) say(`    page: ${r.body.replace(/\s+/g, ' ').trim().slice(0, 400)}`);
  if (root.frames.length) {
    sources.push({ ...base, send: httpGet(host, port, '/'), mode: root.frames.length > 1 || !root.ended ? 'stream' : 'snapshot', label: `http://${host}:${port}/`, frame: root.frames[0] });
  }

  // Addresses the page itself points at are the best guesses for the stream.
  const linked = [];
  for (const m of r.body.matchAll(/(?:src|href|url)\s*[=:(]\s*["']?([^"'\s)>]+)/gi)) {
    let path = m[1];
    const abs = path.match(/^https?:\/\/[^/]+(\/.*)?$/i);
    if (abs) path = abs[1] || '/';
    if (!path.startsWith('/')) path = '/' + path.replace(/^\.\//, '');
    if (!/\.(css|js|ico|png|gif|svg|woff2?)(\?|$)/i.test(path)) linked.push(path);
  }

  let shown = 0;
  for (const path of unique([...linked.slice(0, 10), ...HTTP_PATHS])) {
    if (path === '/' || (token && token.cancelled)) continue;
    if (sources.some((s) => s.mode === 'stream')) break;
    const g = await grab(host, port, opts, httpGet(host, port, path), 2500);
    if (!g.bytes.length) continue;
    const h = parseHttp(g.bytes);
    const ok = / 200\b/.test(h.status);
    if ((ok || g.frames.length) && shown++ < 10) {
      say(`    ${path}: ${h.status}; ${h.headers['content-type'] || '?'}; ${g.frames.length} picture(s)${g.ended ? ', then closed' : ''}`);
    }
    if (g.frames.length) {
      const stream = g.frames.length > 1 || !g.ended || /multipart/i.test(h.headers['content-type'] || '');
      sources.push({ ...base, send: httpGet(host, port, path), mode: stream ? 'stream' : 'snapshot', label: `http://${host}:${port}${path}`, frame: g.frames[0] });
    }
  }
  return sources;
}

async function exploreRtsp(host, port, opts, first, say) {
  say(`  ${port}: RTSP video server. ${toText(first.bytes, 300).replace(/\r\n/g, ' / ').trim()}`);
  for (const path of ['', '/live', '/stream', '/video', '/h264', '/11', '/stream0', '/live/ch00_0', '/cam']) {
    const ask = `DESCRIBE rtsp://${host}:${port}${path} RTSP/1.0\r\nCSeq: 2\r\nAccept: application/sdp\r\nUser-Agent: ScopeReader\r\n\r\n`;
    const g = await grab(host, port, opts, ask, 1200, { max: 6000 });
    const text = toText(g.bytes, 3000);
    const status = text.split('\r\n')[0] || 'no answer';
    say(`    DESCRIBE ${path || '/'}: ${status}`);
    if (/ 200\b/.test(status)) {
      for (const line of text.split('\r\n')) if (/^(m=|a=rtpmap|a=control|a=fmtp|a=framerate|a=framesize)/.test(line)) say(`      ${line.slice(0, 160)}`);
      break;
    }
  }
}

async function probePort(host, port, opts, say, token) {
  const base = { host, port, ethernet: opts.ethernet };

  // Does it start talking by itself?
  const passive = await grab(host, port, opts, null, 900);
  if (passive.error) { say(`  ${port}: open, but a second connection failed (${passive.error})`); return []; }
  if (passive.bytes.length) {
    say(`  ${port}: sends data as soon as you connect (${passive.total} bytes): ${dump(passive.bytes)}`);
    if (passive.frames.length) return [{ ...base, send: '', mode: 'stream', label: `pictures on port ${port}`, frame: passive.frames[0] }];
    return [];
  }

  // A web server?
  const root = await grab(host, port, opts, httpGet(host, port, '/'), 1800);
  if (toText(root.bytes, 5) === 'HTTP/') return exploreHttp(host, port, opts, root, say, token);
  if (root.bytes.length) {
    say(`  ${port}: answers a web request with ${root.total} bytes: ${dump(root.bytes)}`);
    if (toText(root.bytes, 5) === 'RTSP/') await exploreRtsp(host, port, opts, root, say);
    if (root.frames.length) return [{ ...base, send: httpGet(host, port, '/'), mode: 'stream', label: `pictures on port ${port}`, frame: root.frames[0] }];
    return [];
  }

  // A video (RTSP) server?
  const rtsp = await grab(host, port, opts, `OPTIONS rtsp://${host}:${port}/ RTSP/1.0\r\nCSeq: 1\r\nUser-Agent: ScopeReader\r\n\r\n`, 1200, { max: 6000 });
  if (toText(rtsp.bytes, 5) === 'RTSP/') await exploreRtsp(host, port, opts, rtsp, say);
  else if (rtsp.bytes.length) say(`  ${port}: answers a video request with: ${dump(rtsp.bytes)}`);
  else say(`  ${port}: open, but silent (no answer to web or video requests)`);
  return [];
}

// ---------- finding the scope ----------

const SOURCE_KEY = 'scope-source';

export function savedSource() {
  try { return JSON.parse(localStorage.getItem(SOURCE_KEY) || 'null'); } catch { return null; }
}

function saveSource(source) {
  try {
    if (source) localStorage.setItem(SOURCE_KEY, JSON.stringify(source));
    else localStorage.removeItem(SOURCE_KEY);
  } catch { /* storage unavailable: just look again next time */ }
}

/**
 * Look for the scope and for a picture stream on it.
 * Returns { source, report, reason }: `source` can be handed to runScope();
 * `report` is the full text of what was found, for troubleshooting.
 */
export async function findScope({ log = () => {}, progress = () => {}, full = false, token = null } = {}) {
  const lines = [];
  const say = (line = '') => { lines.push(line); log(line); };
  const result = (source, reason) => {
    saveSource(source);
    return { source, reason, report: lines.join('\n') };
  };

  const { info, links, gateways, wired } = await linkInfo();
  say(`Scope Reader ${info.version || '?'} (build ${info.build || '?'}), reader ${READER_VERSION}, iOS ${info.system || '?'}`);
  say(`Wired link: ${wired ? 'yes' : 'no'}; interfaces: ${(info.ethernet?.interfaces || []).join(', ') || 'none'}; routers: ${(info.ethernet?.gateways || []).join(', ') || 'none'}`);
  const wiredNames = new Set(info.ethernet?.interfaces || []);
  for (const i of info.interfaces || []) {
    if (i.up !== '1' || !(wiredNames.has(i.name) || /^(en|bridge|anpi)\d+$/.test(i.name))) continue;
    say(`  ${i.name}: ${i.addr}${i.mask ? ' mask ' + i.mask : ''}`);
  }
  // What happened in the last live session, if there was one: this is what
  // tells a scope that went quiet from an app that stopped asking.
  if (streamStats.started) say(`Last live session (began ${Math.round((Date.now() - streamStats.started) / 1000)} s ago): ${streamSummary()}`);
  if (!links.length) {
    say('No wired link with an address. Is the scope plugged in?');
    return result(null, 'nolink');
  }

  const opts = { ethernet: wired, timeout: 400 };
  const sources = [];
  let anyHost = false;
  let denied = false;

  for (const link of links) {
    if (token && token.cancelled) break;
    say('');
    say(`Link ${link.name} (${link.addr}):`);
    progress('Looking for the scope…');
    let hosts = await aliveHosts(likelyHosts(link, gateways), opts, token);
    if (!hosts.length) {
      say('  nothing at the usual addresses; checking every address nearby');
      hosts = await aliveHosts(nearbyHosts(link), opts, token);
    }
    if (!hosts.length) {
      // Say why, using the first likely address as the example.
      const example = likelyHosts(link, gateways)[0];
      const why = example ? await check(example, 80, opts) : 'no address to try';
      say(`  no device answered. Example: ${example || '-'} port 80 -> ${why}`);
      if (/polic|denied|permission|prohibit|rawValue: (1|13|50|65)\b/i.test(why)) denied = true;
      continue;
    }
    anyHost = true;

    for (const host of hosts) {
      if (token && token.cancelled) break;
      // Most scopes that plug into an iPhone use the UDP heartbeat protocol: try that first.
      progress(`Asking ${host} for its picture…`);
      const viaUdp = await probeUdp(host, opts, say, token);
      for (const s of viaUdp) sources.push(s);
      if (viaUdp.length && !full) continue;

      progress(`Checking ${host}…`);
      const scan = await scanPorts(host, full ? ALL_PORTS : QUICK_PORTS, opts, token, (done, total) => progress(`Checking ${host}: ${Math.round((100 * done) / total)}%`));
      const other = Object.entries(scan.errors).map(([k, v]) => `${v}x ${k}`).join('; ');
      say(`  ${host}: open ports ${scan.open.join(', ') || 'none'} (${full ? 'all 65535' : QUICK_PORTS.length} checked; ${scan.refused} closed${other ? '; ' + other : ''})`);
      for (const port of scan.open.slice(0, 16)) {
        if (token && token.cancelled) break;
        progress(`Asking ${host} port ${port}…`);
        for (const s of await probePort(host, port, opts, say, token)) sources.push(s);
      }
      if (!sources.length && !(token && token.cancelled)) {
        progress(`Checking ${host} (UDP)…`);
        await sweepUdp(host, opts, say, token);
      }
    }
  }

  // Keep the first source whose pictures really decode; prefer a continuous stream.
  sources.sort((a, b) => (a.mode === 'stream' ? 0 : 1) - (b.mode === 'stream' ? 0 : 1));
  for (const s of sources) {
    const size = await decodable(s.frame);
    say(`Picture source: ${s.label} (${s.mode}) -> ${size ? `${size.w}x${size.h}` : 'does not decode'}`);
    if (size) {
      const { frame, ...source } = s;
      say('');
      say('Result: live picture found.');
      return result(source, 'ok');
    }
  }
  say('');
  if (denied) say('Result: iOS is blocking the connection. Allow "Local Network" for Scope Reader in Settings > Privacy & Security.');
  else if (!anyHost) say('Result: the link is up but nothing answered on it.');
  else if (streamStats.quiet.length) say('Result: the scope still answers, but it has stopped sending pictures.');
  else say('Result: the scope answered, but not with a picture stream this version understands.');
  return result(null, denied ? 'denied' : anyHost ? 'unknown' : 'silent');
}

// ---------- reading the picture stream ----------

/** How the current (or last) live session is going, for the reading report. */
export const streamStats = { label: '', started: 0, received: 0, shown: 0, undecodable: 0, size: '', assembler: null, lastPicture: 0, beats: 0, beatErrors: 0, beatError: '', beatGap: 0, beatTimes: [], quiet: [], reopened: 0, readerErrors: 0, readerError: '', port: '' };
const freshStats = () => ({ started: Date.now(), received: 0, shown: 0, undecodable: 0, size: '', assembler: null, lastPicture: 0, beats: 0, beatErrors: 0, beatError: '', beatGap: 0, beatTimes: [], quiet: [], reopened: 0, readerErrors: 0, readerError: '', port: '' });

/**
 * The scope went quiet in the middle of a session. Note when, and how the
 * keep-alive signal was doing just before: a long gap there points at this
 * app, a steady signal points at the scope.
 */
function noteQuiet() {
  const s = streamStats;
  const last = s.lastPicture;
  const near = s.beatTimes.filter((t) => t >= last - 6000 && t <= last + 1500);
  let gap = 0;
  for (let i = 1; i < near.length; i++) gap = Math.max(gap, near[i] - near[i - 1]);
  if (s.quiet.length < 8) s.quiet.push({ after: Math.round((last - s.started) / 1000), pictures: s.received, gap, beats: near.length });
}

// What earlier live sessions looked like when they ended. Starting again
// after the scope went quiet must not wipe the record of how it went quiet.
const earlier = [];

export function streamSummary() {
  const now = sessionSummary();
  return [now, ...earlier.map((e) => `Earlier session (ended ${Math.round((Date.now() - e.ended) / 1000)} s ago): ${e.text}`)].join('\n');
}

function sessionSummary() {
  const s = streamStats;
  if (!s.started) return 'Scope stream: not started';
  const secs = Math.max(1, (Date.now() - s.started) / 1000);
  const a = s.assembler;
  const udp = a ? `; packets ${a.packets}, layout ${a.layout || 'unknown'}${a.detail ? ` [${a.detail}]` : ''}, pictures rejected ${a.rejected}` : '';
  const beats = s.beats ? `\nKeep-alive: sent ${s.beats}, failed ${s.beatErrors}${s.beatError ? ` (${s.beatError})` : ''}, longest gap ${s.beatGap} ms; last picture ${s.lastPicture ? `${Math.round((Date.now() - s.lastPicture) / 1000)} s ago` : 'never'}; reconnected ${s.reopened} time(s)${s.port ? `; pictures came on ${s.port}` : ''}${s.readerErrors ? `; reader failed on ${s.readerErrors} picture(s), last: ${s.readerError}` : ''}` : '';
  const quiet = s.quiet.map((q) => `\nScope went quiet after ${q.after} s (${q.pictures} pictures); keep-alive just before: ${q.beats} sent, longest gap ${q.gap} ms`).join('');
  return `Scope stream: ${s.label}; pictures ${s.size || '?'}; received ${s.received} (${(s.received / secs).toFixed(1)}/s), processed ${s.shown} (${(s.shown / secs).toFixed(1)}/s), undecodable ${s.undecodable}${udp}${beats}${quiet}`;
}

// A short recording of the scope's pictures exactly as they arrive, for
// troubleshooting: the file is simply the JPEGs one after another, which
// replayClip() in app.js (and most video tools, as "MJPEG") can read back.
const RECORD_MAX = 16e6; // bytes
const recording = { on: false, frames: [], bytes: 0, started: 0, seconds: 0, resolve: null };

/** Record the next `seconds` of pictures. Resolves to { bytes, frames, seconds }. */
export function recordScope(seconds = 10) {
  return new Promise((resolve) => {
    Object.assign(recording, { on: true, frames: [], bytes: 0, started: 0, seconds, resolve });
  });
}

export const isRecording = () => recording.on;

/** How far along the recording is: { frames, seconds } so far. */
export const recordingProgress = () => ({ frames: recording.frames.length, seconds: recording.started ? (Date.now() - recording.started) / 1000 : 0 });

/** End the recording now (it also ends by itself when the time or size is reached). */
export function finishRecording() {
  const r = recording;
  if (!r.on) return;
  r.on = false;
  const bytes = new Uint8Array(r.bytes);
  let at = 0;
  for (const f of r.frames) { bytes.set(f, at); at += f.length; }
  const result = { bytes, frames: r.frames.length, seconds: r.started ? (Date.now() - r.started) / 1000 : 0 };
  r.frames = [];
  r.resolve(result);
}

function record(jpeg) {
  const r = recording;
  if (!r.started) r.started = Date.now(); // the clock starts with the first picture
  r.frames.push(jpeg.slice());
  r.bytes += jpeg.length;
  if (Date.now() - r.started >= r.seconds * 1000 || r.bytes >= RECORD_MAX) finishRecording();
}

/** Start receiving pictures over TCP (MJPEG, snapshots, raw JPEGs). Returns a function that stops it. */
async function openTcpStream(source, opts, onFrame, onEnd) {
  const sock = await tcp(source.host, source.port, opts);
  const splitter = new JpegSplitter();
  sock.onClose = () => onEnd();
  sock.onData = (chunk) => { for (const jpeg of splitter.push(chunk)) onFrame(jpeg); };
  if (source.send) sock.send(source.send).catch(() => {});
  return () => {
    sock.onData = null;
    sock.onClose = null;
    sock.close();
  };
}

/**
 * The port on the phone that the scope's pictures are asked to come to.
 * Asking from the same port every time means that a scope which goes on
 * sending to wherever the last scan was listening still reaches the next
 * scan. (Unproven for this scope; the report says which way pictures came.)
 */
function steadyPort() {
  try {
    let p = +localStorage.getItem('scope-port');
    if (!(p >= 21000 && p < 61000)) {
      p = 21000 + Math.floor(Math.random() * 40000);
      localStorage.setItem('scope-port', String(p));
    }
    return p;
  } catch {
    return 0;
  }
}

/** Start receiving pictures over UDP: keep the heartbeat going and join the fragments. */
async function openUdpStream(source, opts, onFrame, onEnd) {
  const asm = new FragmentAssembler();
  streamStats.assembler = asm;
  // The scope stops sending when the keep-alive signal stops. The signal is
  // sent on a timer and also whenever packets arrive, so that it keeps going
  // on time while the reader is busy with a picture.
  let channel = null;
  let lastBeat = 0;
  const beat = () => {
    const now = Date.now();
    const s = streamStats;
    if (lastBeat) s.beatGap = Math.max(s.beatGap, now - lastBeat);
    lastBeat = now;
    s.beats++;
    s.beatTimes.push(now);
    if (s.beatTimes.length > 40) s.beatTimes.shift();
    channel.send(HEARTBEAT).catch((err) => { s.beatErrors++; s.beatError = String((err && err.message) || err).slice(0, 80); });
  };
  channel = await udpChannel(source.host, source.port, opts, !!source.loose, (packet) => {
    if (channel && Date.now() - lastBeat >= 400) beat();
    const jpeg = asm.push(packet);
    if (jpeg) onFrame(jpeg);
  }, () => onEnd());
  beat();
  const timer = setInterval(() => { if (Date.now() - lastBeat >= 400) beat(); }, 250);
  return () => {
    clearInterval(timer);
    channel.close();
  };
}

/**
 * Feed the scope's pictures to the reader until token.cancelled is set.
 * Only the newest picture is kept while the reader is busy, so the view
 * never lags behind the scope.
 */
export async function runScope(source, feed, token) {
  const opts = { ethernet: !!source.ethernet, timeout: 4000 };
  const open = source.kind === 'udp' ? openUdpStream : openTcpStream;
  let failures = 0;
  if (streamStats.started && (streamStats.received || streamStats.beats)) {
    earlier.unshift({ ended: streamStats.ended || Date.now(), text: sessionSummary() });
    earlier.length = Math.min(earlier.length, 3);
  }
  Object.assign(streamStats, freshStats(), { label: source.label || '' });
  let opened = 0;
  call('keepAwake', { on: true }).catch(() => {});
  try {
    while (!token.cancelled) {
      let latest = null;
      let ended = false;
      let wake = null;
      let got = 0;
      let stop;
      try {
        // Every other attempt uses the steady port, the ones between any free port, in case one of the two does not work.
        const attempt = { ...opts, localPort: opened % 2 ? 0 : steadyPort() };
        stop = await open(source, attempt, (jpeg) => { latest = jpeg; if (!got) streamStats.port = attempt.localPort ? 'the steady port' : 'a fresh port'; got++; streamStats.received++; streamStats.lastPicture = Date.now(); if (recording.on) record(jpeg); if (wake) wake(); }, () => { ended = true; if (wake) wake(); });
        if (opened++) streamStats.reopened++;
      } catch (err) {
        if (++failures >= 3) throw new Error('Lost the connection to the scope. Check that it is plugged in, then try again.');
        await new Promise((r) => setTimeout(r, 400));
        continue;
      }

      let idle = 0;
      let bad = 0;
      try {
        while (!token.cancelled) {
          if (!latest) {
            if (ended) break;
            await new Promise((r) => { wake = r; setTimeout(r, 1000); });
            wake = null;
            if (!latest && ++idle >= 5) { // five seconds with no picture: reconnect
              if (got) noteQuiet();
              break;
            }
            continue;
          }
          idle = 0;
          const jpeg = latest;
          latest = null;
          let bmp;
          try {
            bmp = await createImageBitmap(new Blob([jpeg], { type: 'image/jpeg' }));
          } catch {
            streamStats.undecodable++;
            continue; // a damaged picture: wait for the next
          }
          streamStats.shown++;
          streamStats.size = `${bmp.width}x${bmp.height}`;
          try {
            await feed(bmp, bmp.width, bmp.height, { live: true });
            bad = 0;
          } catch (err) {
            // One picture the reader chokes on must not end the scan.
            const text = typeof err === 'number' ? `OpenCV error ${err}` : String((err && err.message) || err);
            streamStats.readerErrors++;
            streamStats.readerError = text.slice(0, 160);
            if (++bad >= 30) throw new Error(`The reader keeps failing on the pictures (${streamStats.readerError}). In the Scope tab, tap Check for updates to restart it; the scan is kept.`);
          } finally {
            bmp.close?.();
          }
        }
      } finally {
        stop();
      }
      if (got) failures = 0;
      else if (++failures >= 3) throw new Error('The scope stopped sending pictures.');
      if (source.mode !== 'stream') await new Promise((r) => setTimeout(r, 30));
    }
  } finally {
    streamStats.ended = Date.now();
    call('keepAwake', { on: false }).catch(() => {});
  }
}
