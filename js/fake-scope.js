// A pretend borescope for trying the scope link in an ordinary browser:
// open the app with ?fakescope=udp (or udp51, mjpeg, raw, snapshot, silent).
//   udp      - UDP heartbeat protocol, 24-byte fragment headers, port 8031
//   udp51    - the same with 51-byte headers and the inverted byte, port 8030
//   mjpeg    - MJPEG over HTTP;  raw - bare JPEGs on a TCP port
//   snapshot - one JPEG per HTTP request;  silent - an open port that says nothing
//
// It stands in for the iPhone app's side of the bridge (see native.js): a
// wired link at 192.168.10.100 with a scope at 192.168.10.1 that serves the
// simulated sweep from sim.js as JPEG pictures.

import { setTransport, toBase64, toBytes, fromBase64, toText } from './native.js';
import { makeSim } from './sim.js';
import { flipIndex } from './scope.js';

const PORTS = { mjpeg: [80, 8080], raw: [7060], snapshot: [80], silent: [8030], udp: [], udp51: [] };
const UDP_PORTS = { udp: [8031, 50000], udp51: [8030, 50000] };
const REFUSED = 'POSIXErrorCode(rawValue: 61): Connection refused';

export function install(kind = 'mjpeg') {
  const open = PORTS[kind] || PORTS.mjpeg;
  const openUdp = UDP_PORTS[kind] || [];
  const SCOPE = openUdp.length ? '192.168.10.123' : '192.168.10.1';
  const socks = new Map();
  let nextSock = 1;
  let frames = null;
  const recv = (msg) => setTimeout(() => window.__scopeNative.recv(msg), 0);

  async function nextJpeg() {
    if (!frames) frames = makeSim({ stepX: 30 }).frames();
    let step = frames.next();
    if (step.done) { frames = makeSim({ stepX: 30, seed: 11 }).frames(); step = frames.next(); }
    const blob = await new Promise((r) => step.value.toBlob(r, 'image/jpeg', 0.85));
    return new Uint8Array(await blob.arrayBuffer());
  }

  function deliver(sock, bytes) {
    // Arrive in pieces, as a real connection would.
    for (let i = 0; i < bytes.length; i += 9000) {
      if (!socks.has(sock)) return;
      recv({ ev: 'data', sock, b64: toBase64(bytes.subarray(i, i + 9000)) });
    }
  }

  function end(sock) {
    if (socks.delete(sock)) recv({ ev: 'close', sock });
  }

  async function stream(sock, wrap) {
    while (socks.has(sock)) {
      const jpeg = await nextJpeg();
      deliver(sock, wrap(jpeg));
      await new Promise((r) => setTimeout(r, 70));
    }
  }

  // One picture as UDP packets, in either of the two layouts real scopes use.
  let frameNo = 0;
  function fragments(jpeg, long) {
    const out = [];
    const size = jpeg.length;
    const frame = ++frameNo;
    const CHUNK = 1390;
    const count = Math.ceil(size / CHUNK);
    let data = jpeg;
    if (long) {
      data = jpeg.slice();
      data[flipIndex(frame * 7919, size)] ^= 0xff;
    }
    for (let i = 0; i < count; i++) {
      const body = data.subarray(i * CHUNK, (i + 1) * CHUNK);
      const head = new Uint8Array(long ? 51 : 24);
      const v = new DataView(head.buffer);
      if (long) {
        v.setUint16(0, 0x9999, true); v.setUint16(2, 3, true);
        head[24] = 1;
        v.setUint32(25, frame, true); v.setUint32(29, size, true);
        v.setUint16(33, i + 1, true); v.setUint16(35, count, true); v.setUint16(37, body.length, true);
        v.setUint32(39, frame * 7919, true); v.setUint16(43, 800, true); v.setUint16(45, 600, true);
      } else {
        head[0] = 0x66; head[1] = i === 0 ? 1 : i === count - 1 ? 2 : 3;
        v.setUint16(2, frame & 0xffff, true); v.setUint32(4, size, true);
        v.setUint16(12, i, true); v.setUint16(14, body.length, true); v.setUint32(16, 0x0123, true);
      }
      const packet = new Uint8Array(head.length + body.length);
      packet.set(head);
      packet.set(body, head.length);
      out.push(packet);
    }
    return out;
  }

  async function streamUdp(sock, long) {
    const s = socks.get(sock);
    while (socks.has(sock) && Date.now() - s.heard < 2000 && !window.__fakeScopeQuiet) { // stops when the heartbeat does
      // The app hands UDP packets over in batches.
      recv({ ev: 'data', sock, many: fragments(await nextJpeg(), long).map(toBase64) });
      await new Promise((r) => setTimeout(r, 70));
    }
    s.streaming = false;
  }

  function udpSend(sock, s, bytes) {
    if (!openUdp.includes(s.port)) { socks.delete(sock); recv({ ev: 'close', sock, error: REFUSED }); return; }
    if (bytes[0] !== 0x99 || bytes[1] !== 0x99) return;
    if (s.port === 50000) {
      const body = toBytes(JSON.stringify({ brand: 'Fake', model: 'F-1', firmware: '1.0', ssid: 'not-for-the-report' }));
      const reply = new Uint8Array(24 + body.length);
      reply.set(bytes.subarray(0, 8));
      new DataView(reply.buffer).setUint32(12, body.length, true);
      reply.set(body, 24);
      recv({ ev: 'data', sock, b64: toBase64(reply) });
    } else if (bytes[2] === 1) {
      // For trying out a scope that stops sending and stays quiet: set window.__fakeScopeQuiet.
      if (window.__fakeScopeQuiet) return;
      s.heard = Date.now();
      if (!s.streaming) { s.streaming = true; streamUdp(sock, kind === 'udp51'); }
    }
  }

  const multipart = (jpeg) => {
    const head = toBytes(`--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpeg.length}\r\n\r\n`);
    const out = new Uint8Array(head.length + jpeg.length + 2);
    out.set(head);
    out.set(jpeg, head.length);
    out.set([13, 10], head.length + jpeg.length);
    return out;
  };

  async function http(sock, request) {
    const path = (request.match(/^GET (\S+)/) || [])[1] || '/';
    const reply = (status, type, body) => {
      const data = typeof body === 'string' ? toBytes(body) : body;
      deliver(sock, toBytes(`HTTP/1.1 ${status}\r\nServer: fake-scope\r\nContent-Type: ${type}\r\nContent-Length: ${data.length}\r\nConnection: close\r\n\r\n`));
      deliver(sock, data);
      end(sock);
    };
    if (kind === 'mjpeg' && path === '/stream') {
      deliver(sock, toBytes('HTTP/1.1 200 OK\r\nServer: fake-scope\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n'));
      stream(sock, multipart);
    } else if (kind === 'snapshot' && path === '/snapshot.jpg') {
      reply('200 OK', 'image/jpeg', await nextJpeg());
    } else if (path === '/') {
      reply('200 OK', 'text/html', kind === 'mjpeg' ? '<html><body><img src="/stream"></body></html>' : '<html><body>camera</body></html>');
    } else {
      reply('404 Not Found', 'text/plain', 'not found');
    }
  }

  setTransport(({ id, op, args }) => {
    const ok = (result) => recv({ re: id, result });
    const fail = (error) => recv({ re: id, error });
    switch (op) {
      case 'info':
        return ok({
          version: 'fake', build: '0', system: 'browser',
          // Like the real scope: the UDP kinds have a link with an address but no router.
          ethernet: openUdp.length ? { available: false, interfaces: [], gateways: [] } : { available: true, interfaces: ['en2'], gateways: [`${SCOPE}:0`] },
          interfaces: [
            { name: 'en0', family: 'v4', addr: '192.168.1.23', mask: '255.255.255.0', up: '1' },
            { name: openUdp.length ? 'en4' : 'en2', family: 'v4', addr: '192.168.10.100', mask: '255.255.255.0', up: '1' },
          ],
        });
      case 'tcpOpen': {
        if (args.host !== SCOPE) return setTimeout(() => fail('timeout'), 30);
        if (!open.includes(args.port)) return fail(REFUSED);
        const sock = nextSock++;
        socks.set(sock, { port: args.port, asked: false });
        ok({ sock });
        if (kind === 'raw') setTimeout(() => stream(sock, (jpeg) => jpeg), 0);
        return undefined;
      }
      case 'udpOpen': {
        if (args.host !== SCOPE) return setTimeout(() => fail('timeout'), 30);
        const sock = nextSock++;
        socks.set(sock, { port: args.port, udp: true, heard: 0, streaming: false });
        return ok({ sock });
      }
      case 'udpListen':
        return ok({ listener: nextSock++ });
      case 'send': {
        const s = socks.get(args.sock);
        if (!s) return fail('That connection is closed');
        ok(true);
        if (s.udp) return udpSend(args.sock, s, fromBase64(args.b64));
        if (!s.asked && (kind === 'mjpeg' || kind === 'snapshot')) {
          s.asked = true;
          http(args.sock, toText(fromBase64(args.b64)));
        }
        return undefined;
      }
      case 'close':
        socks.delete(args.sock);
        return ok(true);
      case 'reset':
        socks.clear();
        return ok(true);
      case 'copy':
        window.__fakeScopeClipboard = args.text;
        return ok(true);
      case 'fileBegin':
        window.__fakeScopeFile = { name: args.name, parts: [], shared: false };
        return ok(true);
      case 'fileChunk':
        window.__fakeScopeFile.parts.push(fromBase64(args.b64));
        return ok(true);
      case 'fileShare':
        window.__fakeScopeFile.shared = true;
        return ok(true);
      case 'getSource':
        return ok({ url: '' });
      case 'keepAwake':
      case 'setSource':
        return ok(true);
      default:
        return fail(`Unknown request: ${op}`);
    }
  });
}
