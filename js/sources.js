// Where frames come from: imported photos/videos, or a live camera.
// Each source calls feed(drawable, width, height, options) once per frame.

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function once(target, event, timeoutMs) {
  return new Promise((resolve, reject) => {
    let timer = null;
    const done = () => {
      target.removeEventListener(event, done);
      target.removeEventListener('error', fail);
      clearTimeout(timer);
      resolve();
    };
    const fail = () => {
      target.removeEventListener(event, done);
      target.removeEventListener('error', fail);
      clearTimeout(timer);
      reject(new Error('Could not read this file'));
    };
    target.addEventListener(event, done);
    target.addEventListener('error', fail);
    if (timeoutMs) timer = setTimeout(done, timeoutMs);
  });
}

async function loadImage(file) {
  if ('createImageBitmap' in window) {
    try {
      return await createImageBitmap(file, { imageOrientation: 'from-image' });
    } catch {
      /* fall through to <img> */
    }
  }
  const img = new Image();
  const url = URL.createObjectURL(file);
  try {
    img.src = url;
    await img.decode();
  } finally {
    URL.revokeObjectURL(url);
  }
  return img;
}

async function playVideoFile(file, video, feed, token, onProgress, fps) {
  const url = URL.createObjectURL(file);
  try {
    video.srcObject = null;
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.src = url;
    await once(video, 'loadedmetadata', 15000);
    // iOS only paints video frames to a canvas once playback has started.
    try {
      await video.play();
      video.pause();
    } catch {
      /* not fatal: seeking usually still works */
    }
    if (!Number.isFinite(video.duration)) {
      // Some recordings do not state their length up front; seeking far past
      // the end makes the browser work it out.
      const known = once(video, 'durationchange', 4000);
      video.currentTime = 1e9;
      await known;
    }
    const duration = video.duration;
    if (!Number.isFinite(duration) || duration <= 0) throw new Error('Could not read the length of this video');
    const step = 1 / fps;
    for (let t = 0; t < duration && !token.cancelled; t += step) {
      const seeked = once(video, 'seeked', 2500);
      video.currentTime = Math.min(t, Math.max(0, duration - 0.05));
      await seeked;
      await feed(video, video.videoWidth, video.videoHeight, { live: false });
      onProgress(Math.min(1, (t + step) / duration));
    }
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}

/** Run every selected photo and video through the scanner, in order. */
export async function processFiles(files, video, feed, token, onProgress, fps = 5) {
  const list = Array.from(files);
  for (let i = 0; i < list.length && !token.cancelled; i++) {
    const file = list[i];
    const report = (p) => onProgress((i + p) / list.length, file.name);
    report(0);
    if (file.type.startsWith('video/') || /\.(mp4|mov|m4v|webm|avi)$/i.test(file.name)) {
      await playVideoFile(file, video, feed, token, report, fps);
    } else {
      const img = await loadImage(file);
      await feed(img, img.naturalWidth || img.width, img.naturalHeight || img.height, { still: true });
      if (img.close) img.close();
    }
    report(1);
  }
}

export async function listCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter((d) => d.kind === 'videoinput');
}

/** Stream a camera into the scanner until token.cancelled is set. */
export async function runCamera(deviceId, video, feed, token) {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser cannot open a camera here (HTTPS is required).');
  const size = { width: { ideal: 1920 }, height: { ideal: 1080 } };
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: deviceId ? { deviceId: { exact: deviceId }, ...size } : { facingMode: { ideal: 'environment' }, ...size },
  });
  try {
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    while (!token.cancelled) {
      if (video.readyState >= 2 && video.videoWidth) {
        await feed(video, video.videoWidth, video.videoHeight, { live: true });
      }
      await sleep(60);
    }
  } finally {
    stream.getTracks().forEach((t) => t.stop());
    video.srcObject = null;
  }
}
