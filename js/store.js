// Saves the map and the word votes on the device (IndexedDB), so closing the
// app or re-scanning later continues the same scan.

const DB = 'scope-reader';
const STORE = 'sessions';
const KEY = 'current';

function open() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function run(mode, fn) {
  const db = await open();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = fn(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(req.result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

export const loadSession = () => run('readonly', (s) => s.get(KEY));
export const saveSession = (data) => run('readwrite', (s) => s.put(data, KEY));
export const clearSession = () => run('readwrite', (s) => s.clear());

// The pictures behind the stitched page picture, one per patch of the map.
const PICS = IDBKeyRange.bound('pic:', 'pic:￿');

export async function savePicture(view, slot = 0) {
  const p = view.pics ? view.pics[slot] : view.pic;
  const bytes = await p.blob.arrayBuffer();
  const pic = { bytes, sharp: p.sharp, w: p.w, h: p.h, H: p.H, s: p.s, rel: p.rel, tie: p.tie, at: p.at, focus: p.focus };
  // A view's further pictures are kept beside it, one record each.
  if (slot) return run('readwrite', (s) => s.put({ id: view.id, slot, pic }, `pic:${view.id}:${slot}`));
  const { id, part, H, S, links, rel, n, pts, desc, w, h } = view;
  return run('readwrite', (s) => s.put({ id, part, H, S, links, rel, n, pts, desc, w, h, pic }, `pic:${id}`));
}

export const loadPictures = () => run('readonly', (s) => s.getAll(PICS));
