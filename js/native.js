// Bridge to the iPhone app that wraps this page (ios/App/NativeBridge.swift).
//
// A web page on an iPhone cannot open a plain network connection to a device
// on the local wired link, which is how the borescope presents itself. Inside
// the iPhone app the page can ask the app for sockets instead. In a normal
// browser none of this is available and `native.available` is false.

let post = null;
const handler = window.webkit?.messageHandlers?.scope;
if (handler) post = (msg) => handler.postMessage(msg);

let nextId = 1;
const pending = new Map(); // request id -> { resolve, reject }
const sockets = new Map(); // socket id -> Socket
const listeners = new Map(); // listener id -> { onAccept }
const watchers = new Set(); // callbacks for other events

export const native = {
  get available() { return !!post; },
};

/** For tests: stand in for the iPhone app. `fn(msg)` receives what the page sends. */
export function setTransport(fn) {
  post = fn;
}

export function onEvent(fn) {
  watchers.add(fn);
  return () => watchers.delete(fn);
}

// The app calls this for every answer and every event.
window.__scopeNative = {
  recv(msg) {
    if (msg.re !== undefined) {
      const p = pending.get(msg.re);
      if (!p) return;
      pending.delete(msg.re);
      if (msg.error !== undefined) p.reject(new Error(msg.error));
      else p.resolve(msg.result);
      return;
    }
    if (msg.sock !== undefined && (msg.ev === 'data' || msg.ev === 'close')) {
      const sock = sockets.get(msg.sock);
      if (!sock) return;
      if (msg.ev === 'close') sock._closed(msg.error);
      else if (msg.many) for (const b64 of msg.many) sock._data(fromBase64(b64)); // a batch of UDP packets
      else sock._data(fromBase64(msg.b64));
      return;
    }
    if (msg.ev === 'accept') {
      // A sender reached one of our UDP listeners: it becomes a socket of its own.
      const listener = listeners.get(msg.listener);
      const sock = new Socket(msg.sock);
      if (listener && listener.onAccept) listener.onAccept(sock, msg.from);
      else sock.close();
      return;
    }
    for (const fn of watchers) fn(msg);
  },
};

export function call(op, args = {}) {
  if (!post) return Promise.reject(new Error('This only works in the Scope Reader iPhone app.'));
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    post({ id, op, args });
  });
}

// ---------- bytes ----------

export function fromBase64(text) {
  const bin = atob(text);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function toBase64(bytes) {
  let bin = '';
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

/** Text <-> bytes, one byte per character (protocol headers are plain ASCII). */
export function toBytes(text) {
  const out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i) & 0xff;
  return out;
}

export function toText(bytes, max = bytes.length) {
  let s = '';
  for (let i = 0; i < Math.min(max, bytes.length); i++) s += String.fromCharCode(bytes[i]);
  return s;
}

// ---------- sockets ----------

class Socket {
  constructor(id) {
    this.id = id;
    this.closed = false;
    this.error = null;
    this._queue = []; // data that arrived before anyone listened
    this._onData = null;
    this.onClose = null;
    sockets.set(id, this);
  }

  set onData(fn) {
    this._onData = fn;
    if (fn) while (this._queue.length) fn(this._queue.shift());
  }

  get onData() { return this._onData; }

  _data(bytes) {
    if (this._onData) this._onData(bytes);
    else if (this._queue.length < 256) this._queue.push(bytes);
  }

  _closed(error) {
    if (this.closed) return;
    this.closed = true;
    this.error = error || null;
    sockets.delete(this.id);
    if (this.onClose) this.onClose(this.error);
  }

  send(data) {
    if (this.closed) return Promise.reject(new Error('That connection is closed'));
    const bytes = typeof data === 'string' ? toBytes(data) : data;
    return call('send', { sock: this.id, b64: toBase64(bytes) });
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    sockets.delete(this.id);
    call('close', { sock: this.id }).catch(() => {});
  }
}

/**
 * Open a TCP connection. `ethernet: true` forces it over the wired link the
 * scope is on, so it still reaches the scope when Wi-Fi uses the same address range.
 */
export async function tcp(host, port, { timeout = 3000, ethernet = false } = {}) {
  const { sock } = await call('tcpOpen', { host, port, timeout, ethernet });
  return new Socket(sock);
}

export async function udp(host, port, { timeout = 3000, ethernet = false, localPort } = {}) {
  const args = { host, port, timeout, ethernet };
  if (localPort) args.localPort = localPort;
  const { sock } = await call('udpOpen', args);
  return new Socket(sock);
}

/**
 * Receive UDP packets sent to a local port from any sender. Each sender shows
 * up through onAccept(socket, from).
 */
export async function udpListen(port, { ethernet = false } = {}) {
  const { listener } = await call('udpListen', { port, ethernet });
  const handle = {
    id: listener,
    onAccept: null,
    close() {
      listeners.delete(listener);
      call('close', { sock: listener }).catch(() => {});
    },
  };
  listeners.set(listener, handle);
  return handle;
}

/** Forget every connection (the page has just loaded: nothing from before is ours). */
export function resetConnections() {
  sockets.clear();
  listeners.clear();
  return call('reset').catch(() => {});
}

/**
 * Hand a file to the phone's share sheet (Mail, Files, AirDrop, ...). In a
 * browser the file is shared if the browser can, otherwise downloaded.
 */
export async function shareFile(name, bytes, type = 'application/octet-stream') {
  if (native.available) {
    try {
      await call('fileBegin', { name });
    } catch (err) {
      if (!/Unknown request/.test(err.message || '')) throw err;
      throw new Error('Sharing files needs the newer app (0.5.0 or later). Install the latest ScopeReader.ipa, then try again.');
    }
    // In pieces: one very large message could stall the app.
    for (let i = 0; i < bytes.length; i += 480000) await call('fileChunk', { b64: toBase64(bytes.subarray(i, i + 480000)) });
    await call('fileShare', {});
    return;
  }
  const file = new File([bytes], name, { type });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    await navigator.share({ files: [file] });
    return;
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}

export async function copyText(text) {
  if (native.available) {
    await call('copy', { text });
    return;
  }
  await navigator.clipboard.writeText(text);
}
