// Thin wrapper around a Tesseract.js worker (runs OCR off the main thread).

let worker = null;
let loading = null;

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error('Failed to load ' + src));
    document.head.appendChild(s);
  });
}

export function initOCR() {
  if (!loading) {
    loading = (async () => {
      const base = new URL('../vendor/tesseract/', import.meta.url).href;
      await loadScript(base + 'tesseract.min.js');
      const w = await window.Tesseract.createWorker('eng', 1, {
        workerPath: base + 'worker.min.js',
        corePath: base + 'core',
        langPath: base + 'lang',
        workerBlobURL: false,
        gzip: true,
      });
      // Frames show fragments of lines, not laid-out pages: treat each frame
      // as one block of text rather than running page layout analysis.
      await w.setParameters({ tessedit_pageseg_mode: '6', preserve_interword_spaces: '0' });
      worker = w;
    })();
  }
  return loading;
}

/** Returns [{ text, conf, x0, y0, x1, y1, syms }] in the canvas's pixel coordinates (syms = per-character boxes). */
export async function recognize(canvas) {
  await initOCR();
  const { data } = await worker.recognize(canvas, {}, { text: false, blocks: true });
  const words = [];
  for (const block of data.blocks || []) {
    for (const para of block.paragraphs || []) {
      for (const line of para.lines || []) {
        for (const w of line.words || []) {
          const text = (w.text || '').trim();
          if (!text) continue;
          const syms = (w.symbols || []).map((s) => ({ t: s.text, x0: s.bbox.x0, y0: s.bbox.y0, x1: s.bbox.x1, y1: s.bbox.y1 }));
          words.push({ text, conf: w.confidence, x0: w.bbox.x0, y0: w.bbox.y0, x1: w.bbox.x1, y1: w.bbox.y1, syms });
        }
      }
    }
  }
  return words;
}
